//! The standby's loop: the lag it writes, its waits between two streams,
//! what it says of a streak of streams that applied nothing, when the next
//! snapshot may be asked, and its streams with a scripted leader.

use std::sync::atomic::{AtomicBool, Ordering::Relaxed};

use tokio::sync::mpsc;
use tokio_stream::wrappers::ReceiverStream;
use tonic::metadata::{AsciiMetadataValue, BinaryMetadataValue};

use super::{
    lag::{standby_reading_stream, take},
    takes::take_of,
    *,
};
use crate::service::{
    controller::{replication::election::tests::Said, service::names_successor, Controller},
    elector::MemoryLease,
};

#[test]
fn a_streak_says_a_reason_once_and_starts_again_after_a_stream_that_applied() {
    let mut streak = Streak::default();
    let waits = |streak: &mut Streak| [streak.wait("a"), streak.wait("a"), streak.wait("a")];
    let first = waits(&mut streak);
    assert_eq!(first, [backoff(0, "a"), backoff(1, "a"), backoff(2, "a")]);
    // A reason is said once while it stays, and another one is said.
    let refused = || Some("refused".to_owned());
    assert_eq!(streak.ended(false, refused()), Some("refused"));
    assert_eq!(streak.ended(false, refused()), None);
    assert_eq!(streak.ended(false, None), None);
    assert_eq!(
        streak.ended(false, Some("silent".to_owned())),
        Some("silent")
    );
    assert_eq!(streak.wait("a"), backoff(3, "a"));
    // A stream that applied ends the streak: its reason is said anew
    // and the waits start again.
    assert_eq!(
        streak.ended(true, Some("silent".to_owned())),
        Some("silent")
    );
    assert_eq!(waits(&mut streak), first);
}

#[tokio::test(start_paused = true)]
async fn a_streaks_wait_ends_at_the_step_that_names_another_holder() {
    let stands = |holder: &str, term| ElectionObservation {
        holder: holder.to_owned(),
        term,
        looked: true,
        takeovers: [0; 2],
    };
    let (standing, mut steps) = watch::channel(stands("a@h:1", 1));
    // A step that names the same holder: the wait runs out.
    let began = tokio::time::Instant::now();
    let same = async { standing.send_replace(stands("a@h:1", 1)) };
    tokio::join!(pause(&mut steps, false, MOST), same);
    assert_eq!(began.elapsed(), MOST);
    // A step that names another holder ends it, and any step ends a
    // wait for the lease.
    let began = tokio::time::Instant::now();
    let other = async { standing.send_replace(stands("b@h:1", 2)) };
    tokio::join!(pause(&mut steps, false, MOST), other);
    let again = async { standing.send_replace(stands("b@h:1", 2)) };
    tokio::join!(pause(&mut steps, true, MOST), again);
    assert_eq!(began.elapsed(), Duration::ZERO);
}

#[test]
fn a_streaks_wait_doubles_to_its_bound_and_half_of_it_is_the_replicas_own() {
    let replicas = ["controller-0@10.0.0.7:30100", "controller-1@10.0.0.8:30100"];
    for tries in 0..40 {
        let whole = FIRST.saturating_mul(1 << tries.min(8)).min(MOST);
        for identity in replicas {
            let wait = backoff(tries, identity);
            assert!(whole / 2 <= wait && wait <= whole, "{tries}: {wait:?}");
            assert_eq!(wait, backoff(tries, identity));
        }
    }
    assert_eq!(
        backoff(0, replicas[0]).as_millis() / 50,
        1,
        "the first wait"
    );
    assert!(backoff(39, replicas[0]) >= MOST / 2);
    // Two standbys of one leader do not wait alike along a streak.
    assert!((0..8).any(|tries| backoff(tries, replicas[0]) != backoff(tries, replicas[1])));
}

#[test]
fn a_refusals_code_says_which_wait_follows() {
    for (status, next) in [
        (
            Status::unavailable("not yet written under term 4"),
            Next::Wait,
        ),
        (Status::resource_exhausted("over its budget"), Next::Wait),
        (Status::unauthenticated("no principal"), Next::Wait),
        (Status::failed_precondition("not the leader"), Next::Lease),
        (Status::aborted("the fence closed"), Next::Lease),
    ] {
        let ended = Ended::refused(&status, true);
        assert_eq!((ended.next, ended.applied), (next, true), "{status}");
        let why = ended.why.expect("a refusal is said");
        assert!(why.contains(status.message()), "{why}");
    }
}

#[test]
fn a_tls_alert_on_the_first_rpc_keeps_its_cause_in_the_warning() {
    #[derive(Debug, thiserror::Error)]
    #[error("transport error")]
    struct TransportError(#[source] io::Error);

    let mut status = Status::unavailable("connection closed");
    status.set_source(Arc::new(TransportError(io::Error::other(
        "received fatal alert: BadCertificate",
    ))));
    let ended = Ended::refused(&status, false);
    assert_eq!(ended.next, Next::Wait);
    assert_eq!(
        ended.why.as_deref(),
        Some(
            "Unavailable: connection closed: transport error: received fatal alert: BadCertificate"
        )
    );
}

#[test]
fn a_standby_is_synced_under_one_load_poll_interval_and_never_under_two_beats() {
    assert_eq!(
        synced_within(Duration::from_secs(10)),
        Duration::from_secs(10)
    );
    assert_eq!(synced_within(Duration::from_secs(1)), 2 * BEAT);
    assert_eq!(synced_within(Duration::ZERO), 2 * BEAT);
}

#[tokio::test(start_paused = true)]
async fn a_snapshot_is_asked_a_beat_after_the_last_at_the_soonest() {
    let pace = Pace::new(RESYNC);
    let began = tokio::time::Instant::now();
    pace.wait().await;
    assert_eq!(began.elapsed(), Duration::ZERO, "the first at once");
    // A second and a third in a row: a beat each.
    pace.wait().await;
    assert_eq!(began.elapsed(), BEAT);
    pace.wait().await;
    assert_eq!(began.elapsed(), 2 * RESYNC);
    // One asked later than a beat after the last waits for nothing.
    tokio::time::sleep(3 * RESYNC).await;
    let late = tokio::time::Instant::now();
    pace.wait().await;
    assert_eq!(late.elapsed(), Duration::ZERO);
    // The one right after it waits a beat from then: the late ask is
    // the last asked, not the instant it was due.
    pace.wait().await;
    assert_eq!(late.elapsed(), RESYNC);
}

pub(super) const FIVE: Duration = Duration::from_secs(5);

/// One `Replicate` stream as the scripted leader holds it: the
/// standby's frames, and where the case puts the batches it answers.
pub(super) struct Opened {
    request: Request<Streaming<proto::ReplicaFrame>>,
    batches: mpsc::Sender<Result<proto::ReplicationBatch, Status>>,
}

impl Opened {
    pub(super) fn spending(&self) -> Option<&BinaryMetadataValue> {
        self.request.metadata().get_bin(RATE_LIMIT_THROUGH)
    }

    /// The standby's next frame; `None` once it left the stream.
    pub(super) async fn frame(&mut self) -> Option<Frame> {
        let next = timeout(FIVE, self.request.get_mut().message()).await;
        let next = next.expect("a frame, or the stream's end, in five seconds");
        next.ok().flatten().and_then(|frame| frame.frame)
    }

    pub(super) async fn says(&self, batch: proto::ReplicationBatch) {
        let sent = self.batches.send(Ok(batch)).await;
        assert!(sent.is_ok(), "the stream stands");
    }

    pub(super) async fn refuses(&self, status: Status) {
        let sent = self.batches.send(Err(status)).await;
        assert!(sent.is_ok(), "the stream stands");
    }
}

/// The stream of a call the scripted leader does not serve.
type Unscripted<T> = ReceiverStream<Result<T, Status>>;

/// A leader that says what the case tells it: each stream a standby
/// opens is handed to the case, with the name the call stated. While
/// `mute`, it opens no stream; while `copies`, it confirms the hello's ask.
#[derive(Clone)]
struct Scripted {
    streams: mpsc::UnboundedSender<Opened>,
    names: Arc<Mutex<Vec<String>>>,
    mute: Arc<AtomicBool>,
    copies: Arc<AtomicBool>,
}

impl Scripted {
    fn named<T>(&self, request: &Request<T>) {
        let name = request.metadata().get(ENTRY);
        let name = name.and_then(|name| name.to_str().ok()).unwrap_or_default();
        self.names.lock().push(name.to_owned());
    }
}

macro_rules! scripted {
    ($($call:ident($asked:ty) -> $answer:ty;)*) => {
        #[tonic::async_trait]
        impl GrandCentral for Scripted {
            type SessionStream = Unscripted<proto::ControllerFrame>;
            type DecideStream = Unscripted<proto::DecideAnswer>;
            type WatchWorkersStream = Unscripted<proto::WorkerEvent>;
            type WatchRegimeStream = Unscripted<proto::Regime>;
            type ReplicateStream = Unscripted<proto::ReplicationBatch>;

            $(async fn $call(
                &self,
                _: Request<$asked>,
            ) -> Result<Response<$answer>, Status> {
                Err(Status::unimplemented("not scripted"))
            })*

            async fn replicate(
                &self,
                request: Request<Streaming<proto::ReplicaFrame>>,
            ) -> Result<Response<Self::ReplicateStream>, Status> {
                self.named(&request);
                if self.mute.load(Relaxed) {
                    pending::<()>().await;
                }
                let (batches, sent) = mpsc::channel(16);
                let _ = self.streams.send(Opened { request, batches });
                let mut response = Response::new(ReceiverStream::new(sent));
                if self.copies.load(Relaxed) {
                    let confirmed = AsciiMetadataValue::from_static("1");
                    response.metadata_mut().insert(RATE_LIMIT_COPIES, confirmed);
                }
                Ok(response)
            }
        }
    };
}

scripted! {
    session(Streaming<proto::GatewayFrame>) -> Unscripted<proto::ControllerFrame>;
    decide(Streaming<proto::DecideRequest>) -> Unscripted<proto::DecideAnswer>;
    watch_workers(proto::WatchWorkersRequest) -> Unscripted<proto::WorkerEvent>;
    register_worker(proto::RegisterWorkerRequest) -> proto::WorkerEvent;
    patch_worker(proto::PatchWorkerRequest) -> proto::WorkerEvent;
    deregister_worker(proto::DeregisterWorkerRequest) -> proto::WorkerEvent;
    get_snapshot(proto::SnapshotRequest) -> proto::Snapshot;
    explain(proto::ExplainRequest) -> proto::DecisionRecord;
    apply_policy_spec(proto::ApplyRequest) -> proto::ApplyResult;
    get_policy_spec(proto::GetPolicySpecRequest) -> proto::PolicySpecDocument;
    rollback_policy_spec(proto::RollbackRequest) -> proto::ApplyResult;
    leader(proto::LeaderRequest) -> proto::LeaderInfo;
    step_down(proto::StepDownRequest) -> proto::Ack;
    watch_regime(proto::RegimeRequest) -> Unscripted<proto::Regime>;
}

/// The scripted leader on a loopback port, and what it hands the case.
pub(super) struct Bed {
    streams: mpsc::UnboundedReceiver<Opened>,
    names: Arc<Mutex<Vec<String>>>,
    mute: Arc<AtomicBool>,
    copies: Arc<AtomicBool>,
    pub(super) addr: SocketAddr,
    _serving: JoinSet<Result<(), Transport>>,
}

impl Bed {
    pub(super) async fn new() -> Self {
        let listener = TcpListener::bind("127.0.0.1:0").await;
        let listener = listener.expect("a loopback port");
        let addr = listener.local_addr().expect("the bound address");
        let (streams, opened) = mpsc::unbounded_channel();
        let names = Arc::new(Mutex::new(Vec::new()));
        let mute = Arc::new(AtomicBool::new(false));
        let copies = Arc::new(AtomicBool::new(false));
        let leader = Scripted {
            streams,
            names: Arc::clone(&names),
            mute: Arc::clone(&mute),
            copies: Arc::clone(&copies),
        };
        let mut serving = JoinSet::new();
        serving.spawn(
            Server::builder()
                .add_service(GrandCentralServer::new(leader))
                .serve_with_incoming(TcpIncoming::from(listener)),
        );
        Self {
            streams: opened,
            names,
            mute,
            copies,
            addr,
            _serving: serving,
        }
    }

    pub(super) fn confirm_copies(&self) {
        self.copies.store(true, Relaxed);
    }

    /// The next stream the standby opens.
    pub(super) async fn opened(&mut self) -> Opened {
        let opened = timeout(FIVE, self.streams.recv()).await;
        opened
            .expect("a stream in five seconds")
            .expect("the leader stands")
    }

    /// What the election saw: this leader holds the lease as `id`
    /// under `term`.
    pub(super) fn holds(&self, id: &str, term: u64) -> ElectionObservation {
        ElectionObservation {
            holder: format!("{id}@{}", self.addr),
            term,
            looked: true,
            takeovers: [0; 2],
        }
    }
}

const OWN: &str = "standby-0@127.0.0.1:1";

/// The standby's election as a case drives it: each sight it sends, with
/// the take the lease records told to the lag as an elector tells it. The
/// stamp told is none: a frame of no stamp counts for its holder.
pub(super) struct Standing {
    sender: watch::Sender<ElectionObservation>,
    lag: Arc<Lag>,
}

impl Standing {
    pub(super) fn send_replace(&self, seen: ElectionObservation) {
        let named = (!seen.holder.is_empty()).then(|| take(&seen.holder, 0));
        self.lag.tell(named.as_ref().map(|take| (take, seen.term)));
        self.sender.send_replace(seen);
    }

    /// The same sight, where the lease records `take` under its term.
    pub(super) fn send_take(&self, seen: ElectionObservation, take: &Take) {
        self.lag.tell(Some((take, seen.term)));
        self.sender.send_replace(seen);
    }
}

/// A replica that follows: its candidate, its election's writer and
/// its loop, which dials the port of `bed` and holds a stream quiet
/// for `quiet` at most.
pub(super) fn standing_by(bed: &Bed, quiet: Duration) -> (Elector, Standing, Standby) {
    let (elector, standing, standby, _) = standing_by_over(bed, quiet);
    (elector, standing, standby)
}

/// The same, with the store and the log the replica's own journal made:
/// the two its shared state is built over.
fn standing_by_over(bed: &Bed, quiet: Duration) -> (Elector, Standing, Standby, Replica) {
    let elector = Elector::alone(OWN, ElectionSettings::default())
        .expect("the default settings are in order");
    let (standing, stood) = watch::channel(ElectionObservation::default());
    // One place for the log and for the document door: a standby's
    // lease is one another replica can take.
    let place = LeasePlace::File("shared".into());
    let journal = journaled(&place, 1);
    let own = (Arc::clone(&journal.0), Arc::clone(&journal.1));
    let (id, address) = ("standby-0".to_owned(), "127.0.0.1:1".to_owned());
    let catalog = Controller::served_catalog(registry::StageRegistry::builtin());
    let journal = followed(journal);
    let source = (Arc::new(catalog), &place);
    // The standby writes the lag its shared state reads: one pair.
    let (side, writer) = written(stood);
    let shared =
        Shared::new(id, address, &elector, side, journal, source, 1).expect("the deciders start");
    let mut standby = Standby::new(Arc::new(shared), bed.addr.port(), None, writer);
    // The build says that a standby writes the lag.
    assert!(standby.lag.lag().follows());
    // The bound a replica runs with: three of its leader's heartbeats,
    // so one late beat is not a silent leader.
    assert_eq!(standby.quiet, 3 * BEAT);
    standby.quiet = quiet;
    let lag = Arc::clone(standby.lag.lag());
    (
        elector,
        Standing {
            sender: standing,
            lag,
        },
        standby,
        own,
    )
}

pub(super) fn resync() -> proto::ReplicationBatch {
    proto::ReplicationBatch {
        resync_required: true,
        ..proto::ReplicationBatch::default()
    }
}

/// What `carries` holds, a part or events, in a batch that says the word
/// too: no leader's code makes one.
pub(super) fn worded(carries: &proto::ReplicationBatch) -> proto::ReplicationBatch {
    proto::ReplicationBatch {
        resync_required: true,
        ..carries.clone()
    }
}

/// A leader's heartbeat to a standby that stands at `place`, the leader's
/// head: the position after it, its term, and the head.
pub(super) fn heartbeat(place: Position) -> proto::ReplicationBatch {
    proto::ReplicationBatch {
        first_seq: place.seq + 1,
        term: place.term,
        head_seq: place.seq,
        ..proto::ReplicationBatch::default()
    }
}

#[tokio::test]
async fn a_tls_standby_dials_the_replication_port_without_stating_a_principal() {
    let bed = Bed::new().await;
    let (_elector, _standing, mut standby) = standing_by(&bed, FIVE);
    standby.tls = Some(ClientTlsConfig::new());
    assert_eq!(
        standby.target("[2001:db8::1]:30100"),
        format!("https://[2001:db8::1]:{}", bed.addr.port())
    );
    assert!(standby.request(()).metadata().get(ENTRY).is_none());
}

#[tokio::test]
async fn the_hello_names_the_standbys_place_and_each_batch_of_events_is_acknowledged_there() {
    let mut bed = Bed::new().await;
    let (_elector, standing, standby) = standing_by(&bed, FIVE);
    // The standby stands past a leader's first writes, under term 1,
    // and the lease names the leader under term 7.
    let leader = led();
    let now = Instant::now();
    follow(&standby.follower, &leader.1, now);
    let place = standby.follower.place();
    assert!(place.seq > 0 && place.term == 1, "{place:?}");
    standing.send_replace(bed.holds("leader-1", 7));
    let named = standby.shared.leader_elsewhere();
    let applied = AtomicBool::new(false);
    let script = async {
        let mut opened = bed.opened().await;
        let hello = proto::ReplicaHello {
            replica_id: "standby-0".to_owned(),
            last_applied_seq: place.seq,
            term_seen: 7,
            max_backlog: 0,
            last_applied_term: 1,
            settings_digest: standby.shared.replica_digest(place.seq),
            rate_limit_copies: true,
        };
        assert_eq!(opened.frame().await, Some(Frame::Hello(hello)));
        // The leader's beat draws no acknowledgement; a batch of
        // events draws one, at the place the standby reached.
        opened.says(proto::ReplicationBatch::default()).await;
        leader.0.upsert(facts("http://b:8000", 1));
        leader.0.upsert(facts("http://c:8000", 1));
        for entry in entries(&leader.1, place) {
            opened.says(batch(&entry)).await;
            let seq = entry.at.seq;
            let ack = Frame::Ack(proto::ReplicationAck { seq });
            assert_eq!(opened.frame().await, Some(ack));
        }
        opened.refuses(Status::aborted("deposed")).await;
    };
    let (ended, ()) = tokio::join!(standby.stream(&named, &applied), script);
    assert_eq!((ended.next, ended.applied), (Next::Lease, true));
    assert_eq!(ended.why.as_deref(), Some("Aborted: deposed"));
    assert_eq!(standby.follower.place(), leader.1.head());
    assert_eq!(*bed.names.lock(), ["standby-0"]);
}

#[tokio::test]
async fn a_standby_reads_synced_at_the_frame_that_leaves_it_at_its_leaders_head() {
    // A leader that states its head, and one of a build before the
    // field, which states none.
    for stated in [true, false] {
        let mut bed = Bed::new().await;
        let (_elector, standing, standby) = standing_by(&bed, FIVE);
        // The standby stands past a leader's first writes, and the
        // leader wrote three rows since: a replay of two frames.
        let leader = led();
        let now = Instant::now();
        follow(&standby.follower, &leader.1, now);
        let place = standby.follower.place();
        for key in ["http://b:8000", "http://c:8000", "http://d:8000"] {
            leader.0.upsert(facts(key, 1));
        }
        let tail = entries(&leader.1, place);
        let head = if stated { leader.1.head().seq } else { 0 };
        standing.send_replace(bed.holds("leader-1", 1));
        let named = standby.shared.leader_elsewhere();
        let applied = AtomicBool::new(false);
        let held = || standby.shared.sync(Instant::now()).is_some();
        let script = async {
            let mut opened = bed.opened().await;
            assert!(matches!(opened.frame().await, Some(Frame::Hello(_))));
            assert!(!held(), "before any frame");
            let ack = |entry: &Entry| {
                let seq = entry.at.seq;
                Some(Frame::Ack(proto::ReplicationAck { seq }))
            };
            // The replay's first frame ends short of the head it
            // states: the standby applied it and stands behind.
            opened.says(batch_of(&tail[..1], head)).await;
            assert_eq!(opened.frame().await, ack(&tail[0]));
            assert_eq!(held(), !stated, "a frame short of the head");
            // The frame that ends there leaves it at the head.
            opened.says(batch_of(&tail[1..], head)).await;
            assert_eq!(opened.frame().await, ack(&tail[2]));
            assert!(held(), "the frame that reached the head");
            opened.refuses(Status::aborted("deposed")).await;
        };
        let (ended, ()) = tokio::join!(standby.stream(&named, &applied), script);
        assert_eq!((ended.next, ended.applied), (Next::Lease, true));
    }
}

#[tokio::test]
async fn a_head_stated_at_the_number_of_the_standbys_own_row_moves_no_sync() {
    let mut bed = Bed::new().await;
    let (_elector, standing, standby) = standing_by(&bed, FIVE);
    // A log's places start where its run drew, and a row of the
    // store's own stands past every place its log drew: it takes the
    // next number where the leader's places lie above the standby's
    // own. This leader's start there.
    let drawn = standby.follower.log.head();
    let above = journaled_from(&LeasePlace::File("shared".into()), drawn.seq + 1);
    let leader: Replica = (above.0, above.1);
    leader.0.set_term(1);
    leader.0.upsert(facts("http://a:8000", 1));
    let now = Instant::now();
    leader.0.upsert(facts("http://b:8000", 1));
    follow(&standby.follower, &leader.1, now);
    let followed = standby.follower.place();
    // A write of the standby's own lands at the next number, under no
    // term.
    standby.follower.store.upsert(facts("http://own:8000", 1));
    let own = standby.follower.place();
    assert_eq!((own.seq, own.term), (followed.seq + 1, 0));
    standing.send_replace(bed.holds("leader-1", 1));
    let named = standby.shared.leader_elsewhere();
    let applied = AtomicBool::new(false);
    let script = async {
        let mut opened = bed.opened().await;
        assert!(matches!(opened.frame().await, Some(Frame::Hello(_))));
        // The leader wrote one event since, and its heartbeat states
        // that head: the number of the standby's own row.
        let beat = proto::ReplicationBatch {
            first_seq: followed.seq + 1,
            term: followed.term,
            head_seq: own.seq,
            ..proto::ReplicationBatch::default()
        };
        opened.says(beat).await;
        opened.refuses(Status::aborted("deposed")).await;
    };
    let (ended, ()) = tokio::join!(standby.stream(&named, &applied), script);
    assert_eq!((ended.next, ended.applied), (Next::Lease, true));
    assert!(
        standby.lag.lag().heard().is_none(),
        "an own row never reached the head"
    );
}

#[tokio::test]
async fn a_restored_standby_reads_synced_once_it_applied_what_was_written_during_the_send() {
    for tail in [false, true] {
        let mut bed = Bed::new().await;
        let (_elector, standing, standby) = standing_by(&bed, FIVE);
        let leader = led();
        let now = Instant::now();
        let parts = snapshot(&leader, now);
        let place = leader.1.head();
        let lag = standby.lag.lag();
        follow(&standby.follower, &leader.1, now);
        // A row written while the snapshot was sent: the last part
        // states a head one past the snapshot's place.
        leader.0.upsert(facts("http://b:8000", 1));
        let written = entries(&leader.1, place);
        let head = leader.1.head().seq;
        standing.send_replace(bed.holds("leader-1", 1));
        let named = standby.shared.leader_elsewhere();
        let mut syncs = lag.syncs();
        let applied = AtomicBool::new(false);
        let script = async {
            let mut opened = bed.opened().await;
            assert!(matches!(opened.frame().await, Some(Frame::Hello(_))));
            opened.says(heartbeat(place)).await;
            timeout(FIVE, syncs.changed())
                .await
                .expect("initial sync")
                .expect("live lag");
            assert!(lag.synced(now));
            opened.says(resync()).await;
            for part in &parts {
                let mut part = part.clone();
                part.head_seq = head;
                opened.says(part).await;
            }
            // The standby acknowledges the restore, at the snapshot's
            // place.
            let restored = Frame::Ack(proto::ReplicationAck { seq: place.seq });
            assert_eq!(opened.frame().await, Some(restored));
            assert!(
                standby.shared.sync(now).is_none(),
                "the snapshot is behind the head"
            );
            if tail {
                opened.says(batch_of(&written, head)).await;
                let ack = Frame::Ack(proto::ReplicationAck { seq: head });
                assert_eq!(opened.frame().await, Some(ack));
            } else {
                opened.says(heartbeat(place)).await;
                opened.says(proto::ReplicationBatch::default()).await;
            }
            assert_eq!(
                standby.shared.sync(now).is_some(),
                tail,
                "tail applied: {tail}"
            );
            opened.refuses(Status::aborted("deposed")).await;
        };
        let (ended, ()) = tokio::join!(standby.stream(&named, &applied), script);
        assert_eq!((ended.next, ended.applied), (Next::Lease, true));
        let kept = standby.shared.sync(now).is_some();
        assert_eq!(kept, tail, "the end keeps the frame at the head");
        assert_eq!(*syncs.borrow(), 1 + u64::from(tail));
    }
}

#[tokio::test]
async fn a_standby_that_applied_nothing_says_so_and_joins_at_its_leaders_first_write() {
    let mut bed = Bed::new().await;
    let (_elector, standing, standby, own) = standing_by_over(&bed, FIVE);
    let leader = led();
    standing.send_replace(bed.holds("leader-1", 1));
    let named = standby.shared.leader_elsewhere();
    let applied = AtomicBool::new(false);
    let script = async {
        let mut opened = bed.opened().await;
        // No place of any run: zero for both, wherever its log stands.
        let hello = proto::ReplicaHello {
            replica_id: "standby-0".to_owned(),
            last_applied_seq: 0,
            term_seen: 1,
            max_backlog: 0,
            last_applied_term: 0,
            settings_digest: standby.shared.replica_digest(0),
            rate_limit_copies: true,
        };
        assert_eq!(hello.settings_digest.len(), 32);
        assert_eq!(opened.frame().await, Some(Frame::Hello(hello)));
        // The leader's log from its first write, a term's start at the
        // position after the place the leader's run drew.
        for entry in entries(&leader.1, start(&leader.1)) {
            opened.says(batch(&entry)).await;
            let seq = entry.at.seq;
            let ack = Frame::Ack(proto::ReplicationAck { seq });
            assert_eq!(opened.frame().await, Some(ack));
        }
        opened.refuses(Status::aborted("deposed")).await;
    };
    let (ended, ()) = tokio::join!(standby.stream(&named, &applied), script);
    assert_eq!((ended.next, ended.applied), (Next::Lease, true));
    assert_eq!(standby.follower.place(), leader.1.head());
    assert_eq!(start(&own.1), start(&leader.1));
}

#[tokio::test]
async fn a_resync_is_the_leaders_snapshot_in_parts_on_the_stream_it_holds() {
    let mut bed = Bed::new().await;
    let (_elector, standing, standby, _own) = standing_by_over(&bed, FIVE);
    let leader = led();
    let now = Instant::now();
    a_page_and_one(&leader.0);
    let parts = snapshot(&leader, now);
    assert_eq!(parts.len(), 2, "two parts of rows");
    let place = leader.1.head();
    standing.send_replace(bed.holds("leader-1", 1));
    let named = standby.shared.leader_elsewhere();
    let applied = AtomicBool::new(false);
    let script = async {
        let mut opened = bed.opened().await;
        assert!(matches!(opened.frame().await, Some(Frame::Hello(_))));
        // The leader's word, then its snapshot, a part a batch.
        opened.says(resync()).await;
        for part in &parts {
            opened.says(part.clone()).await;
        }
        // The standby acknowledges the restore, at the snapshot's place.
        let restored = Frame::Ack(proto::ReplicationAck { seq: place.seq });
        assert_eq!(opened.frame().await, Some(restored));
        assert!(standby.shared.sync(now).is_some(), "restored at the head");
        // The log from the snapshot's place, on the same stream: the
        // standby applies it there and acknowledges it.
        leader.0.upsert(facts("http://c:8000", 1));
        for entry in entries(&leader.1, place) {
            opened.says(batch(&entry)).await;
            let seq = entry.at.seq;
            let ack = Frame::Ack(proto::ReplicationAck { seq });
            assert_eq!(opened.frame().await, Some(ack));
        }
        opened.refuses(Status::aborted("deposed")).await;
    };
    let (ended, ()) = tokio::join!(standby.stream(&named, &applied), script);
    assert_eq!((ended.next, ended.applied), (Next::Lease, true));
    assert_eq!(standby.follower.place(), leader.1.head());
    assert_eq!(held_by(&standby.follower), held(&leader.0));
    // The holder the replica decides over counts an object for each
    // row its leader holds.
    assert_eq!(standby.shared.objects.len(), leader.0.all_rows().1.len());
    assert!(
        standby.shared.sync(now).is_some(),
        "the end keeps the frame"
    );
    // One stream and no other call: the snapshot rode it. The leader's
    // word is no ask of the standby's.
    assert_eq!(*bed.names.lock(), ["standby-0"]);
    assert_eq!(standby.lag.lag().asks(), 0);
}

#[tokio::test]
async fn a_standby_that_takes_copies_refuses_a_copy_page_its_snapshot_cannot_hold() {
    use crate::service::controller::replication::tests::{standby_policies, successor_snapshot};

    fn part(batch: &mut proto::ReplicationBatch) -> &mut proto::ReplicationSnapshot {
        batch.snapshot.as_mut().expect("a part")
    }

    let mut bed = Bed::new().await;
    bed.confirm_copies();
    let mut whole = successor_snapshot();
    let seq = whole[0].first_seq - 1;
    let policy = part(&mut whole[0]).generation.take().expect("the policy");
    let page = part(&mut whole[1]).rate_limits.take().expect("a page");
    let workers = std::mem::take(&mut part(&mut whole[3]).workers);
    assert_eq!(workers.len(), 1);
    for (at, mixed, matching) in [
        (1, false, true),
        (0, false, true),
        (1, true, true),
        (0, true, true),
        (1, false, false),
    ] {
        let (_elector, standing, mut standby, (store, _)) = standing_by_over(&bed, FIVE);
        let door = standby_policies(&store, matching.then_some(policy.as_ref()));
        standby.follower = standby.follower.through(door);
        let before = held_by(&standby.follower);
        standing.send_replace(bed.holds("leader-1", whole[0].term));
        let named = standby.shared.leader_elsewhere();
        let mut parts = whole.clone();
        part(&mut parts[at]).rate_limits = Some(page.clone());
        let rows = if mixed { at } else { 3 };
        part(&mut parts[rows]).workers.clone_from(&workers);
        let valid = at == 1 && !mixed && matching;
        let applied = AtomicBool::new(false);
        let script = async {
            let mut opened = bed.opened().await;
            assert!(matches!(opened.frame().await, Some(Frame::Hello(h)) if h.rate_limit_copies));
            opened.says(resync()).await;
            for batch in parts {
                opened.says(batch).await;
            }
            let ack = Frame::Ack(proto::ReplicationAck { seq });
            assert_eq!(opened.frame().await, valid.then_some(ack));
            if valid {
                opened.refuses(Status::aborted("deposed")).await;
            }
        };
        let (ended, ()) = tokio::join!(standby.stream(&named, &applied), script);
        if valid {
            assert_eq!((ended.next, ended.applied), (Next::Lease, true));
            assert_eq!(standby.follower.place().seq, seq);
            continue;
        }
        assert_eq!((ended.next, ended.applied), (Next::Wait, false));
        let why = ended.why.expect("the standby refused the copy");
        let page = "rate_limits is an invalid or incomplete copy of the snapshot's rate limits";
        assert!(why.contains(page), "{why}");
        assert_eq!(held_by(&standby.follower), before);
        let lag = standby.lag.lag();
        assert!(lag.unsynced_at(lag.origin));
    }
}

/// The generation a snapshot's first part states rides the stream to the
/// restore: once the last part is in, the standby's door holds its
/// leader's document beside its leader's rows.
#[tokio::test]
async fn a_resync_lands_the_generation_its_snapshots_first_part_states() {
    use crate::service::controller::{
        policy::generations::{tests::LEAST_LOAD, Format},
        wire::spec_document,
    };

    let mut bed = Bed::new().await;
    let (_elector, standing, standby, _own) = standing_by_over(&bed, FIVE);
    let leader = led();
    let leading = door(&leader);
    leading
        .apply(LEAST_LOAD.into(), Format::Yaml)
        .expect("a valid document");
    a_page_and_one(&leader.0);
    let mut parts = snapshot(&leader, Instant::now());
    assert_eq!(parts.len(), 2, "two parts of rows");
    let told = leading.standing_sent().map(Box::new);
    parts[0].snapshot.as_mut().expect("a part").generation = told;
    standing.send_replace(bed.holds("leader-1", 1));
    let named = standby.shared.leader_elsewhere();
    let applied = AtomicBool::new(false);
    let script = async {
        let mut opened = bed.opened().await;
        assert!(matches!(opened.frame().await, Some(Frame::Hello(_))));
        opened.says(resync()).await;
        for part in &parts {
            opened.says(part.clone()).await;
        }
        opened.refuses(Status::aborted("deposed")).await;
    };
    let (ended, ()) = tokio::join!(standby.stream(&named, &applied), script);
    assert_eq!((ended.next, ended.applied), (Next::Lease, true));
    assert_eq!(held_by(&standby.follower), held(&leader.0));
    let following = &standby.shared.generations;
    assert_eq!(
        spec_document(following.document(0).expect("held")),
        spec_document(leading.document(0).expect("held"))
    );
}

#[tokio::test]
async fn a_stream_that_ends_inside_a_snapshot_leaves_the_store_as_it_was() {
    use crate::service::controller::{
        policy::generations::{tests::LEAST_LOAD, Format},
        wire::spec_document,
    };

    let mut bed = Bed::new().await;
    let (_elector, standing, mut standby, _own) = standing_by_over(&bed, FIVE);
    standby.pace = Pace::new(Duration::ZERO);
    // The standby follows a leader's first writes.
    let leader = led();
    let now = Instant::now();
    follow(&standby.follower, &leader.1, now);
    let place = standby.follower.place();
    let before = held_by(&standby.follower);
    // The leader moves on and takes a document. Its snapshot is two parts,
    // and the first states its generation, as a leader's first part does.
    a_page_and_one(&leader.0);
    let leading = door(&leader);
    leading
        .apply(LEAST_LOAD.into(), Format::Yaml)
        .expect("a valid document");
    let told = leading.standing_sent().map(Box::new);
    let mut parts = snapshot(&leader, now);
    assert_eq!(parts.len(), 2);
    parts[0].snapshot.as_mut().expect("a part").generation = told.clone();
    let elsewhere = proto::ReplicationBatch {
        first_seq: parts[1].first_seq + 1,
        ..parts[1].clone()
    };
    let event = entries(&leader.1, place).remove(0);
    // The second part again, as it states the generation once more: the
    // first part alone states one.
    let mut again = parts[1].clone();
    again.snapshot.as_mut().expect("a part").generation = told;
    // That part once more, in a batch that says the word a second time.
    let again_beside = worded(&again);
    // After the first part: the stream's end, the same part again, a
    // part at another place, a batch of events, a part that states a
    // generation, that part beside a second word, the plain next part
    // beside one, and the batch of events beside one. Each with the words
    // the stream's reason holds: a stream left for its silence says none
    // of them.
    let cut_short = [
        ("the stream ends", Err(Status::unavailable("gone")), "gone"),
        (
            "a part out of its order",
            Ok(parts[0].clone()),
            "a part out of its snapshot's order",
        ),
        (
            "a part at another place",
            Ok(elsewhere),
            "a part at another place than its snapshot's",
        ),
        (
            "a batch of events",
            Ok(batch(&event)),
            "no part of the snapshot the leader announced",
        ),
        (
            "a generation past the first part",
            Ok(again),
            "a generation past its snapshot's first part",
        ),
        (
            "a generation past the first part, beside the word",
            Ok(again_beside),
            "a part in a batch that says resync_required",
        ),
        (
            "the next part, beside the word",
            Ok(worded(&parts[1])),
            "a part in a batch that says resync_required",
        ),
        (
            "a batch of events, beside the word",
            Ok(worded(&batch(&event))),
            "an event in a batch that says resync_required",
        ),
    ];
    standing.send_replace(bed.holds("leader-1", 1));
    let named = standby.shared.leader_elsewhere();
    let following = &standby.shared.generations;
    for (what, next, said) in cut_short {
        let applied = AtomicBool::new(false);
        let script = async {
            let opened = bed.opened().await;
            opened.says(resync()).await;
            opened.says(parts[0].clone()).await;
            let sent = opened.batches.send(next).await;
            assert!(sent.is_ok(), "the stream stands");
            opened
        };
        let (ended, _opened) = tokio::join!(standby.stream(&named, &applied), script);
        assert_eq!((ended.next, ended.applied), (Next::Wait, false), "{what}");
        let why = ended.why.unwrap_or_default();
        assert!(why.contains(said), "{what}: {why}");
        assert_eq!(standby.follower.place(), place, "{what}");
        assert_eq!(held_by(&standby.follower), before, "{what}");
        // The first part stated a generation: none of it is held.
        assert_eq!(following.standing_sent(), None, "{what}");
    }
    // The whole snapshot on the next stream restores it, its leader's
    // document with its rows. The word said again starts the staging
    // over: the parts after it are a snapshot's from its first.
    let applied = AtomicBool::new(false);
    let script = async {
        let opened = bed.opened().await;
        opened.says(resync()).await;
        opened.says(parts[0].clone()).await;
        opened.says(resync()).await;
        for part in &parts {
            opened.says(part.clone()).await;
        }
        opened.refuses(Status::aborted("deposed")).await;
    };
    let (ended, ()) = tokio::join!(standby.stream(&named, &applied), script);
    assert_eq!((ended.next, ended.applied), (Next::Lease, true));
    assert_eq!(held_by(&standby.follower), held(&leader.0));
    assert_eq!(
        spec_document(following.document(0).expect("held")),
        spec_document(leading.document(0).expect("held"))
    );
}

/// A part or an event in a batch that says the word is refused by its
/// path, wherever the batch comes: as a stream's first, behind an applied
/// frame, and inside a snapshot. The leader's snapshot follows its word, a
/// part a batch, and its log follows the snapshot: nothing stages a part
/// or applies an event that rides the word's own batch.
#[tokio::test]
async fn a_part_or_an_event_in_a_batch_that_says_the_word_is_refused_by_its_path() {
    let mut bed = Bed::new().await;
    let leader = led();
    let now = Instant::now();
    let place = leader.1.head();
    let initial = entries(&leader.1, start(&leader.1));
    a_page_and_one(&leader.0);
    let parts = snapshot(&leader, now);
    assert_eq!(parts.len(), 2);
    let tail = entries(&leader.1, place);
    let next = batch_of(&tail[..2], tail[1].at.seq);
    // The first part with those events beside it: the part's refusal is
    // the one said.
    let both = proto::ReplicationBatch {
        events: next.events.clone(),
        ..parts[0].clone()
    };
    // Each refusal as the stream's reason says it, whole.
    let part = "the leader's batch.snapshot is a part in a batch that says resync_required: \
                this build does not follow that leader";
    let events = "the leader's batch.events is an event in a batch that says resync_required: \
                  this build does not follow that leader";
    // What the leader says ahead of the batch, the batch, its refusal, and
    // whether a frame of the stream was applied by then: a heartbeat is one.
    let streams = [
        (
            "a part, a stream's first batch",
            vec![],
            worded(&parts[0]),
            part,
            false,
        ),
        (
            "a part behind a heartbeat",
            vec![heartbeat(place)],
            worded(&parts[0]),
            part,
            true,
        ),
        (
            "a part behind the word and the first part",
            vec![resync(), parts[0].clone()],
            worded(&parts[1]),
            part,
            false,
        ),
        (
            "events, a stream's first batch",
            vec![],
            worded(&next),
            events,
            false,
        ),
        (
            "events behind a heartbeat",
            vec![heartbeat(place)],
            worded(&next),
            events,
            true,
        ),
        (
            "events behind the word and the first part",
            vec![resync(), parts[0].clone()],
            worded(&next),
            events,
            false,
        ),
        (
            "a part and events, a stream's first batch",
            vec![],
            worded(&both),
            part,
            false,
        ),
    ];
    for (what, ahead, beside, said, landed) in streams {
        let (_elector, standing, standby) = standing_by(&bed, FIVE);
        for entry in &initial {
            assert_eq!(standby.follower.apply(&batch(entry), now), Ok(()));
        }
        let before = held_by(&standby.follower);
        standing.send_replace(bed.holds("leader-1", 1));
        let named = standby.shared.leader_elsewhere();
        let applied = AtomicBool::new(false);
        let script = async {
            let opened = bed.opened().await;
            for earlier in ahead {
                opened.says(earlier).await;
            }
            opened.says(beside).await;
            opened
        };
        let (ended, _opened) = tokio::join!(standby.stream(&named, &applied), script);
        assert_eq!((ended.next, ended.applied), (Next::Wait, landed), "{what}");
        assert_eq!(ended.why.as_deref(), Some(said), "{what}");
        assert_eq!(standby.follower.place(), place, "{what}");
        assert_eq!(held_by(&standby.follower), before, "{what}");
    }
}

#[tokio::test]
async fn an_event_that_does_not_land_asks_a_restore_and_two_in_a_row_wait_a_streak_apart() {
    let mut bed = Bed::new().await;
    let (_elector, standing, standby) = standing_by(&bed, FIVE);
    let leader = led();
    let now = Instant::now();
    follow(&standby.follower, &leader.1, now);
    let place = standby.follower.place();
    // The leader's event after the next: past a gap, it does not land.
    let gap = |leader: &Replica, after: Position| {
        leader
            .0
            .upsert(facts(&format!("http://g{}:8000", after.seq), 1));
        leader
            .0
            .upsert(facts(&format!("http://h{}:8000", after.seq), 1));
        let past = entries(&leader.1, after).pop().expect("the leader wrote");
        batch(&past)
    };
    standing.send_replace(bed.holds("leader-1", 7));
    let named = standby.shared.leader_elsewhere();
    let hello = |seq, term| {
        Some(Frame::Hello(proto::ReplicaHello {
            replica_id: "standby-0".to_owned(),
            last_applied_seq: seq,
            term_seen: 7,
            max_backlog: 0,
            last_applied_term: term,
            settings_digest: standby.shared.replica_digest(seq),
            rate_limit_copies: true,
        }))
    };

    // The first: the stream is left, the ask is counted, and the next
    // stream opens at once.
    let lost = gap(&leader, place);
    let applied = AtomicBool::new(false);
    let script = async {
        let mut opened = bed.opened().await;
        assert_eq!(opened.frame().await, hello(place.seq, place.term));
        opened.says(lost).await;
        opened
    };
    let (ended, _opened) = tokio::join!(standby.stream(&named, &applied), script);
    assert_eq!((ended.next, ended.applied), (Next::Join, false));
    assert!(ended.why.is_none());
    assert_eq!(standby.lag.lag().asks(), 1);

    // The next hello asks: its head's number under no term, the term
    // it saw as it is. The leader answers its snapshot, and the event
    // after it again does not land: a streak's wait, not a stream.
    let parts = snapshot(&leader, now);
    let restored = leader.1.head();
    let lost = gap(&leader, restored);
    let applied = AtomicBool::new(false);
    let script = async {
        let mut opened = bed.opened().await;
        assert_eq!(opened.frame().await, hello(place.seq, 0));
        opened.says(resync()).await;
        for part in &parts {
            opened.says(part.clone()).await;
        }
        opened.says(lost).await;
        opened
    };
    let (ended, _opened) = tokio::join!(standby.stream(&named, &applied), script);
    assert_eq!((ended.next, ended.applied), (Next::Wait, false));
    let why = "restored twice with no event landed between";
    assert_eq!(ended.why.as_deref(), Some(why));
    assert_eq!(standby.follower.place(), restored);
    assert_eq!(standby.lag.lag().asks(), 2);
    let first = standby.pace.due.lock().expect("a restore was asked");

    // It asks again, a beat after its last ask at the soonest.
    let applied = AtomicBool::new(false);
    let script = async {
        let mut opened = bed.opened().await;
        assert_eq!(opened.frame().await, hello(restored.seq, 0));
        opened.refuses(Status::aborted("deposed")).await;
    };
    let (ended, ()) = tokio::join!(standby.stream(&named, &applied), script);
    assert_eq!((ended.next, ended.applied), (Next::Lease, false));
    let second = standby.pace.due.lock().expect("a restore was asked");
    assert!(second >= first + RESYNC, "{first:?} then {second:?}");
    // A restore, an event that lands, then one that does not: the pair
    // is over, and the next stream opens at once.
    let parts = snapshot(&leader, now);
    let restored = leader.1.head();
    leader.0.upsert(facts("http://landed:8000", 1));
    let lands = entries(&leader.1, restored).remove(0);
    let lost = gap(&leader, lands.at);
    let applied = AtomicBool::new(false);
    let script = async {
        let mut opened = bed.opened().await;
        assert!(matches!(opened.frame().await, Some(Frame::Hello(_))));
        opened.says(resync()).await;
        for part in &parts {
            opened.says(part.clone()).await;
        }
        opened.says(batch(&lands)).await;
        opened.says(lost).await;
        opened
    };
    let (ended, _opened) = tokio::join!(standby.stream(&named, &applied), script);
    assert_eq!((ended.next, ended.applied), (Next::Join, true));
    assert_eq!(standby.follower.place(), lands.at);
    assert_eq!(standby.lag.lag().asks(), 3);
    assert_eq!(*bed.names.lock(), ["standby-0"; 4]);
    // A restore, then one batch whose first event lands and whose
    // second does not: an event landed since the restore all the same.
    let parts = snapshot(&leader, now);
    let restored = leader.1.head();
    leader.0.upsert(facts("http://halved:8000", 1));
    let lands = entries(&leader.1, restored).remove(0);
    let halved = proto::ReplicationBatch {
        events: vec![worker_wire::replication(&lands); 2],
        ..batch(&lands)
    };
    let applied = AtomicBool::new(false);
    let script = async {
        let mut opened = bed.opened().await;
        assert!(matches!(opened.frame().await, Some(Frame::Hello(_))));
        opened.says(resync()).await;
        for part in &parts {
            opened.says(part.clone()).await;
        }
        opened.says(halved).await;
        opened
    };
    let (ended, _opened) = tokio::join!(standby.stream(&named, &applied), script);
    assert_eq!((ended.next, ended.applied), (Next::Join, true));
    assert!(ended.why.is_none(), "{:?}", ended.why);
    assert_eq!(standby.follower.place(), lands.at);
    assert_eq!(standby.lag.lag().asks(), 4);
    assert_eq!(*bed.names.lock(), ["standby-0"; 5]);
}

/// A stream's first batch that lands in part: the event that landed is
/// the stream's first, and the stream ends as one that applied, so the
/// next opens at once and a streak of empty streams ends there.
#[tokio::test]
async fn a_first_batch_that_lands_in_part_ends_its_stream_as_one_that_applied() {
    let mut bed = Bed::new().await;
    let (_elector, standing, standby) = standing_by(&bed, FIVE);
    let leader = led();
    let now = Instant::now();
    follow(&standby.follower, &leader.1, now);
    let place = standby.follower.place();
    standing.send_replace(bed.holds("leader-1", 7));
    let named = standby.shared.leader_elsewhere();
    // One batch of the leader's next event twice: the first lands and
    // the second, at a number the log has passed, does not.
    leader.0.upsert(facts("http://halved:8000", 1));
    let lands = entries(&leader.1, place).remove(0);
    let halved = proto::ReplicationBatch {
        events: vec![worker_wire::replication(&lands); 2],
        ..batch(&lands)
    };
    let applied = AtomicBool::new(false);
    let script = async {
        let mut opened = bed.opened().await;
        assert!(matches!(opened.frame().await, Some(Frame::Hello(_))));
        opened.says(halved).await;
        opened
    };
    let (ended, _opened) = tokio::join!(standby.stream(&named, &applied), script);
    assert_eq!((ended.next, ended.applied), (Next::Join, true));
    assert!(ended.why.is_none(), "{:?}", ended.why);
    assert!(!applied.load(Relaxed), "no whole frame landed");
    assert_eq!(standby.follower.place(), lands.at);
    assert_eq!(standby.lag.lag().asks(), 1);
}

#[tokio::test]
async fn an_ask_states_the_floor_its_place_no_longer_names() {
    let mut bed = Bed::new().await;
    let (_elector, standing, standby) = standing_by(&bed, FIVE);
    // The standby followed a leader into term 9, and the lease it reads
    // names a leader of term 7.
    let leader = led();
    leader.0.set_term(9);
    follow(&standby.follower, &leader.1, Instant::now());
    let place = standby.follower.place();
    assert_eq!(place.term, 9);
    standing.send_replace(bed.holds("leader-1", 7));
    let named = standby.shared.leader_elsewhere();
    standby.asks.store(true, Relaxed);
    let applied = AtomicBool::new(false);
    let script = async {
        let mut opened = bed.opened().await;
        let hello = proto::ReplicaHello {
            replica_id: "standby-0".to_owned(),
            last_applied_seq: place.seq,
            term_seen: 9,
            max_backlog: 0,
            last_applied_term: 0,
            settings_digest: standby.shared.replica_digest(place.seq),
            rate_limit_copies: true,
        };
        assert_eq!(opened.frame().await, Some(Frame::Hello(hello)));
        opened.refuses(Status::failed_precondition("deposed")).await;
    };
    let (ended, ()) = tokio::join!(standby.stream(&named, &applied), script);
    assert_eq!((ended.next, ended.applied), (Next::Lease, false));
}

#[tokio::test]
async fn a_stream_that_ends_after_a_restore_resumes_from_the_restored_place() {
    let mut bed = Bed::new().await;
    let (_elector, standing, standby) = standing_by(&bed, FIVE);
    let leader = led();
    let now = Instant::now();
    let parts = snapshot(&leader, now);
    let restored = leader.1.head();
    standing.send_replace(bed.holds("leader-1", 1));
    let named = standby.shared.leader_elsewhere();
    let hello = |place: Position| {
        Some(Frame::Hello(proto::ReplicaHello {
            replica_id: "standby-0".to_owned(),
            last_applied_seq: place.seq,
            term_seen: 1,
            max_backlog: 0,
            last_applied_term: place.term,
            settings_digest: standby.shared.replica_digest(place.seq),
            rate_limit_copies: true,
        }))
    };
    // An event did not land: the hello asks, and the snapshot answers.
    standby.asks.store(true, Relaxed);
    let asking = standby.follower.asking();
    assert!(asking.seq > 0 && asking.term == 0, "{asking:?}");
    let applied = AtomicBool::new(false);
    let script = async {
        let mut opened = bed.opened().await;
        assert_eq!(opened.frame().await, hello(asking));
        opened.says(resync()).await;
        for part in &parts {
            opened.says(part.clone()).await;
        }
        opened.refuses(Status::unavailable("gone")).await;
    };
    let (ended, ()) = tokio::join!(standby.stream(&named, &applied), script);
    assert_eq!((ended.next, ended.applied), (Next::Wait, true));
    // The restore landed: the next stream resumes from its place.
    let applied = AtomicBool::new(false);
    let script = async {
        let mut opened = bed.opened().await;
        assert_eq!(opened.frame().await, hello(restored));
        opened.refuses(Status::aborted("deposed")).await;
    };
    let (ended, ()) = tokio::join!(standby.stream(&named, &applied), script);
    assert_eq!((ended.next, ended.applied), (Next::Lease, false));
}

#[tokio::test]
async fn a_snapshot_the_log_does_not_follow_is_left_and_the_lease_read_again() {
    let mut bed = Bed::new().await;
    let (_elector, standing, standby, _own) = standing_by_over(&bed, FIVE);
    // The standby followed a leader into term 9.
    let leader = led();
    leader.0.set_term(9);
    let now = Instant::now();
    follow(&standby.follower, &leader.1, now);
    let place = standby.follower.place();
    let before = held_by(&standby.follower);
    // A replica that still believes it leads term 1 restores it.
    let parts = snapshot(&led(), now);
    standing.send_replace(bed.holds("leader-1", 9));
    let named = standby.shared.leader_elsewhere();
    let applied = AtomicBool::new(false);
    let script = async {
        let opened = bed.opened().await;
        opened.says(resync()).await;
        for part in &parts {
            opened.says(part.clone()).await;
        }
        opened
    };
    let (ended, _opened) = tokio::join!(standby.stream(&named, &applied), script);
    assert_eq!((ended.next, ended.applied), (Next::Lease, false));
    let why = ended.why.expect("a reason");
    assert!(
        why.ends_with("which this replica's log does not follow"),
        "{why}"
    );
    assert_eq!(standby.follower.place(), place);
    assert_eq!(held_by(&standby.follower), before);
}

#[tokio::test]
async fn a_replica_that_leads_by_now_asks_no_restore() {
    let mut bed = Bed::new().await;
    let (mut elector, standing, standby) = standing_by(&bed, FIVE);
    standing.send_replace(bed.holds("leader-1", 1));
    let named = standby.shared.leader_elsewhere();
    // An event did not land, and the replica took its own lease since.
    standby.asks.store(true, Relaxed);
    let took = elector.tick(Instant::now());
    assert!(matches!(took, Ok(TickOutcome::Acquired { .. })), "{took:?}");
    let applied = AtomicBool::new(false);
    let ended = standby.stream(&named, &applied).await;
    assert_eq!((ended.next, ended.applied), (Next::Lease, false));
    assert!(ended.why.is_none());
    assert!(bed.streams.try_recv().is_err(), "no stream was opened");
}

#[tokio::test]
async fn the_loop_leaves_a_stream_once_the_lease_names_another_leader_or_this_replica() {
    let mut bed = Bed::new().await;
    let (mut elector, standing, standby) = standing_by(&bed, FIVE);
    let (stop, stopped) = watch::channel(false);
    standing.send_replace(bed.holds("leader-1", 1));
    let mut running = JoinSet::new();
    running.spawn(standby.run(stopped));
    let seen = |frame: Option<Frame>| match frame {
        Some(Frame::Hello(hello)) => Some(hello.term_seen),
        _ => None,
    };
    let mut first = bed.opened().await;
    assert_eq!(seen(first.frame().await), Some(1));
    // The lease names another leader. The first one's stream stands
    // and says nothing: it is left, and the leader named is joined.
    standing.send_replace(bed.holds("leader-2", 2));
    let mut second = bed.opened().await;
    assert_eq!(seen(second.frame().await), Some(2));
    assert_eq!(first.frame().await, None, "the first stream is left");
    // The same leader under its next term, the lease lost and taken
    // again: the stream of its last term is left too.
    standing.send_replace(bed.holds("leader-2", 3));
    let mut third = bed.opened().await;
    assert_eq!(seen(third.frame().await), Some(3));
    assert_eq!(second.frame().await, None, "the last term's stream");
    // This replica takes the lease: it leaves the stream, and at the
    // election's next step it dials nobody.
    let took = elector.tick(Instant::now());
    assert!(matches!(took, Ok(TickOutcome::Acquired { .. })), "{took:?}");
    let own = ElectionObservation {
        holder: OWN.to_owned(),
        term: 4,
        looked: true,
        takeovers: [0; 2],
    };
    standing.send_replace(own.clone());
    assert_eq!(third.frame().await, None, "a leader follows nobody");
    standing.send_replace(own);
    let dialed = timeout(Duration::from_millis(300), bed.streams.recv()).await;
    assert!(dialed.is_err(), "a leader dials nobody");
    stop.send_replace(true);
    let ended = timeout(FIVE, running.join_next()).await;
    assert!(matches!(ended, Ok(Some(Ok(())))), "the stop ends the loop");
}

/// What the election saw: nobody named, under `term`.
pub(super) fn nobody(term: u64) -> ElectionObservation {
    ElectionObservation {
        holder: String::new(),
        term,
        looked: true,
        takeovers: [0; 2],
    }
}

/// A lease that names nobody under the stream's own term ends no stream:
/// the leader does. The election's standing reads four sights so: the
/// leader's release, a record gone, a look of this replica that failed and
/// a term read under the highest. A frame of the leader lands behind the
/// sight. The name of the successor it left for is read at the stream's
/// end: a step of the election can read the release ahead of that end.
///
/// The election's own cases hold the other half: a real thread leaves
/// that standing at each sight. They are
/// `a_look_that_fails_names_nobody_until_one_lands`,
/// `a_lease_whose_term_fell_names_nobody_under_the_highest_term_seen` and
/// `a_record_lost_under_a_live_holder_is_taken_only_after_its_duration`.
#[tokio::test]
async fn a_stream_stands_where_the_lease_names_nobody_under_its_term_and_reads_its_leaders_end() {
    let mut bed = Bed::new().await;
    let (_elector, standing, standby) = standing_by(&bed, FIVE);
    let (door, said) = Said::door();
    standby.shared.told_through(door);
    // The standby stands past a leader's first writes, under term 1.
    let leader = led();
    follow(&standby.follower, &leader.1, Instant::now());
    let place = standby.follower.place();
    let (stop, stopped) = watch::channel(false);
    standing.send_replace(bed.holds("leader-1", 1));
    let mut running = JoinSet::new();
    running.spawn(standby.run(stopped));
    let mut opened = bed.opened().await;
    assert!(matches!(opened.frame().await, Some(Frame::Hello(_))));
    // A matching release keeps the take the elector last read held.
    standing.sender.send_replace(nobody(1));
    // The stream stands: an event of the leader lands behind that sight
    // and is acknowledged.
    leader.0.upsert(facts("http://b:8000", 1));
    let written = entries(&leader.1, place);
    opened.says(batch(&written[0])).await;
    let seq = written[0].at.seq;
    let ack = Frame::Ack(proto::ReplicationAck { seq });
    assert_eq!(opened.frame().await, Some(ack));
    // The leader ends the stream behind its release's write, with the
    // name: the election is told.
    let left = Status::aborted("this replica no longer leads term 1");
    let end = names_successor(&left, "standby-0".to_owned(), None);
    opened.refuses(end).await;
    assert_eq!(opened.frame().await, None, "the leader's end is read");
    assert_eq!(said.names(), [true]);
    stop.send_replace(true);
    let ended = timeout(FIVE, running.join_next()).await;
    assert!(matches!(ended, Ok(Some(Ok(())))), "the stop ends the loop");
}

#[tokio::test]
async fn a_standby_keeps_its_sync_through_its_leaders_release_and_takes_at_its_next_look() {
    let far = Duration::from_secs(60);
    let mut bed = Bed::new().await;
    let (_elector, standing, standby) = standing_by(&bed, FIVE);
    let lag = Arc::clone(standby.lag.lag());
    let lease = MemoryLease::new();
    let holds = bed.holds("leader-1", 1);
    let settings = ElectionSettings::default();
    let mut a =
        Elector::new(Box::new(lease.clone()), &holds.holder, settings).expect("valid settings");
    let (mut b, start) = standby_reading_stream(&lease, &lag);
    a.lead_at(start);
    let mut turns = lag.turns();
    let (stop, stopped) = watch::channel(false);
    standing.send_replace(holds);
    let mut running = JoinSet::new();
    running.spawn(standby.run(stopped));
    let mut opened = bed.opened().await;
    assert!(matches!(opened.frame().await, Some(Frame::Hello(_))));
    let _ = turns.borrow_and_update();
    // The frame states a's take, as a's stream would.
    let (term, held) = take_of(&lease);
    opened
        .says(proto::ReplicationBatch {
            acquired_at_micros: held.stamp,
            acquired_by: held.holder,
            acquired_term: term,
            ..proto::ReplicationBatch::default()
        })
        .await;
    let turned = timeout(far, turns.changed()).await;
    assert!(matches!(turned, Ok(Ok(()))), "the frame at the head");
    // A release with a half-period wait lets b read it before the stream ends.
    let held = b.tick(start).expect("a look");
    assert!(matches!(held, TickOutcome::Following { term: 1, .. }));
    assert!(a.names_a_successor());
    assert!(a.release().expect("the release"));
    let period = settings.renew_period;
    let look = start + period;
    assert_eq!(
        b.tick(look).expect("release"),
        TickOutcome::Gone { term: 1 }
    );
    standing.sender.send_replace(nobody(1));
    assert!(lag.synced(lag.origin + period), "the release alone");
    let left = Status::aborted("this replica no longer leads term 1");
    opened.refuses(left).await;
    assert_eq!(opened.frame().await, None, "the leader's end is read");
    assert!(
        lag.synced(lag.origin + period),
        "the stream's end kept the frame"
    );
    let next = look + period / 2;
    assert_eq!(
        b.tick(next - Duration::from_micros(1)).expect("wait"),
        TickOutcome::Gone { term: 1 }
    );
    assert_eq!(
        b.tick(next).expect("the take"),
        TickOutcome::Acquired { term: 2 }
    );
    assert!(!b.took_unsynced());
    stop.send_replace(true);
    let ended = timeout(FIVE, running.join_next()).await;
    assert!(matches!(ended, Ok(Some(Ok(())))), "the stop ends the loop");
}

/// The second dial still names term 1, but its feed restores the standby from term 2.
#[tokio::test]
async fn a_standby_redialed_across_its_leaders_retake_is_synced_with_the_new_take() {
    use crate::service::controller::{
        decision_slots::tests::holder,
        floor::Floors,
        principal::ReplicaIdentity,
        replication::{election::taken, Feed, Replication, Step, Wakes, BEAT},
    };
    let far = Duration::from_secs(60);
    let mut bed = Bed::new().await;
    let (_elector, standing, standby) = standing_by(&bed, FIVE);
    let lag = Arc::clone(standby.lag.lag());
    let lease = MemoryLease::new();
    let holds = bed.holds("leader-1", 1);
    let settings = ElectionSettings::default();
    let p = settings.renew_period;
    let mut a =
        Elector::new(Box::new(lease.clone()), &holds.holder, settings).expect("valid settings");
    let leader = replica();
    // The take whose term the log starts, and its renewals to its lead.
    let (mut b, t0) = standby_reading_stream(&lease, &lag);
    let took = a.tick_taking(t0 - 2 * p, |term| taken(&leader.0, term));
    assert_eq!(took.expect("the take"), TickOutcome::Acquired { term: 1 });
    for at in [t0 - p, t0] {
        assert_eq!(
            a.tick(at).expect("a renewal"),
            TickOutcome::Renewed { term: 1 }
        );
    }
    leader.0.upsert(facts("http://a:8000", 1));
    let objects = holder(&leader.0);
    lay_standing(&objects, &leader.0);
    let replication = Replication::new(
        Arc::clone(&leader.0),
        Arc::clone(&leader.1),
        a.fence(),
        objects,
        Wakes::none(),
    );
    follow(&standby.follower, &leader.1, lag.origin);
    let floors = Floors::default();
    let peer = ReplicaIdentity::Stated("standby-0".to_owned());
    let admit = |term, at, hello: proto::ReplicaHello| -> Feed {
        replication.serves(term).expect("the log leads the term");
        replication
            .joins(&floors, term, &peer, &hello, None, || at)
            .expect("the hello is admitted")
    };
    let next = |feed: &mut Feed, at| match feed.look(at) {
        Step::Batch(batch) => batch,
        step => panic!("expected a batch, got {step:?}"),
    };
    let mut turns = lag.turns();
    let (stop, stopped) = watch::channel(false);
    standing.send_replace(holds.clone());
    let mut running = JoinSet::new();
    running.spawn(standby.run(stopped));
    // Term 1's feed: its heartbeat leaves the standby at the head.
    let mut first = bed.opened().await;
    let Some(Frame::Hello(hello)) = first.frame().await else {
        panic!("the first hello");
    };
    let mut feed = admit(1, t0, hello);
    b.tick(t0).expect("read term 1");
    let take = feed.take.clone();
    let _ = turns.borrow_and_update();
    first.says(next(&mut feed, t0 + BEAT)).await;
    let turned = timeout(far, turns.changed()).await;
    assert!(matches!(turned, Ok(Ok(()))), "term 1's frame");
    assert!(lag.synced(lag.origin));
    let retake = t0 + BEAT + BEAT / 2;
    assert!(a.release().expect("the release"));
    let took = a.tick_taking(retake, |term| taken(&leader.0, term));
    assert_eq!(took.expect("the take"), TickOutcome::Acquired { term: 2 });
    assert!(
        !matches!(feed.look(retake), Step::Batch(_)),
        "term 1's feed"
    );
    first
        .refuses(Status::aborted("this replica no longer leads term 1"))
        .await;
    assert_eq!(first.frame().await, None, "the leader's end is read");
    assert!(
        lag.synced(lag.origin),
        "the leader's end keeps term 1's frame"
    );
    // b reads term 2's take held: term 1's frame does not count for it.
    let held = b.tick(retake).expect("a look");
    assert!(matches!(held, TickOutcome::Following { term: 2, .. }));
    assert!(lag.unsynced_at(lag.origin), "no frame of term 2");
    // The dial still names term 1. Its new stream resumes from its place.
    standing.sender.send_replace(holds);
    let mut second = bed.opened().await;
    let Some(Frame::Hello(hello)) = second.frame().await else {
        panic!("the second hello");
    };
    assert_eq!((hello.term_seen, hello.last_applied_term), (1, 1));
    let mut feed = admit(2, retake, hello);
    assert_ne!(feed.take, take);
    let mut syncs = lag.syncs();
    second.says(next(&mut feed, retake)).await;
    let synced = timeout(far, syncs.changed()).await;
    assert!(matches!(synced, Ok(Ok(()))), "term 2's frame");
    assert!(lag.synced(lag.origin), "term 2's frame");
    let look = retake + p / 10;
    assert!(matches!(
        b.tick(look).expect("a look"),
        TickOutcome::Following { term: 2, .. }
    ));
    assert!(a.release().expect("the release"));
    assert_eq!(
        b.tick(look + p / 10).expect("the take"),
        TickOutcome::Acquired { term: 3 }
    );
    assert!(!b.took_unsynced());
    stop.send_replace(true);
    let ended = timeout(FIVE, running.join_next()).await;
    assert!(matches!(ended, Ok(Some(Ok(())))), "the stop ends the loop");
}

/// Nobody named under another term is no sight of the stream's leader
/// under its own: a release a candidate raised, or a term said above the
/// record. The stream is left at once, as at another holder's name.
#[tokio::test]
async fn a_lease_that_names_nobody_under_another_term_ends_the_stream() {
    let mut bed = Bed::new().await;
    let (_elector, standing, standby) = standing_by(&bed, FIVE);
    let (stop, stopped) = watch::channel(false);
    standing.send_replace(bed.holds("leader-1", 1));
    let mut running = JoinSet::new();
    running.spawn(standby.run(stopped));
    let mut opened = bed.opened().await;
    assert!(matches!(opened.frame().await, Some(Frame::Hello(_))));
    standing.send_replace(nobody(2));
    assert_eq!(opened.frame().await, None, "the stream is left");
    stop.send_replace(true);
    let ended = timeout(FIVE, running.join_next()).await;
    assert!(matches!(ended, Ok(Some(Ok(())))), "the stop ends the loop");
}

/// Another controller now serves the address the standby dialed: the
/// frame states that controller's take whole, and the standby keeps that
/// take, never the dialed holder beside the served stamp.
#[tokio::test]
async fn a_frame_from_another_holder_at_the_dialed_address_counts_for_that_holders_take() {
    let far = Duration::from_secs(60);
    let mut bed = Bed::new().await;
    let (_elector, standing, standby) = standing_by(&bed, FIVE);
    let lag = Arc::clone(standby.lag.lag());
    let mut turns = lag.turns();
    let (stop, stopped) = watch::channel(false);
    let mut running = JoinSet::new();
    running.spawn(standby.run(stopped));
    standing.send_replace(bed.holds("leader-1", 1));
    let mut opened = bed.opened().await;
    assert!(matches!(opened.frame().await, Some(Frame::Hello(_))));
    let served = take(&format!("leader-2@{}", bed.addr), 33);
    let _ = turns.borrow_and_update();
    opened
        .says(proto::ReplicationBatch {
            acquired_at_micros: served.stamp,
            acquired_by: served.holder.clone(),
            acquired_term: 1,
            ..proto::ReplicationBatch::default()
        })
        .await;
    let turned = timeout(far, turns.changed()).await;
    assert!(matches!(turned, Ok(Ok(()))), "the frame");
    lag.tell(Some((&served, 1)));
    assert!(
        !lag.unsynced_at(Instant::now()),
        "leader-2's frame, read at its take"
    );
    let dialed = take(&format!("leader-1@{}", bed.addr), 33);
    lag.tell(Some((&dialed, 1)));
    assert!(
        lag.unsynced_at(Instant::now()),
        "no take of the dialed holder's"
    );
    stop.send_replace(true);
    let ended = timeout(FIVE, running.join_next()).await;
    assert!(matches!(ended, Ok(Some(Ok(())))), "the stop ends the loop");
}

#[tokio::test]
async fn a_later_take_that_matches_a_live_stream_keeps_it() {
    let mut bed = Bed::new().await;
    let (_elector, standing, standby) = standing_by(&bed, FIVE);
    let lag = Arc::clone(standby.lag.lag());
    let (stop, stopped) = watch::channel(false);
    let mut running = JoinSet::new();
    standing.send_replace(bed.holds("leader-2", 2));
    let holder = format!("leader-2@{}", bed.addr);
    lag.tell(Some((&take(&holder, 22), 2)));
    running.spawn(standby.run(stopped));
    let mut opened = bed.opened().await;
    assert!(matches!(opened.frame().await, Some(Frame::Hello(_))));
    let mut turns = lag.turns();
    opened
        .says(proto::ReplicationBatch {
            acquired_at_micros: 33,
            acquired_by: holder.clone(),
            acquired_term: 3,
            ..proto::ReplicationBatch::default()
        })
        .await;
    timeout(FIVE, turns.changed())
        .await
        .expect("term 3's frame")
        .expect("live lag");
    assert!(lag.unsynced_at(lag.origin), "the lease still names term 2");
    lag.tell(Some((&take(&holder, 33), 3)));
    assert!(
        lag.synced(lag.origin),
        "the lease now agrees with the stream"
    );
    standing.sender.send_replace(bed.holds("leader-2", 3));
    assert!(lag.synced(lag.origin), "the sight of its own take");
    stop.send_replace(true);
    let ended = timeout(FIVE, running.join_next()).await;
    assert!(matches!(ended, Ok(Some(Ok(())))), "the stop ends the loop");
    assert_eq!(opened.frame().await, None, "the stop left the stream");
    assert_eq!(bed.names.lock().len(), 1, "one stream, never redialed");
}

#[tokio::test]
async fn a_redial_under_the_same_term_resumes_from_its_place_and_keeps_its_frame() {
    let mut bed = Bed::new().await;
    let (_elector, standing, standby) = standing_by(&bed, FIVE);
    let leader = led();
    let lag = Arc::clone(standby.lag.lag());
    follow(&standby.follower, &leader.1, lag.origin);
    let place = standby.follower.place();
    let (stop, stopped) = watch::channel(false);
    standing.send_replace(bed.holds("leader-1", 1));
    let mut turns = lag.turns();
    let mut running = JoinSet::new();
    running.spawn(standby.run(stopped));
    let mut first = bed.opened().await;
    assert!(matches!(first.frame().await, Some(Frame::Hello(_))));
    first.says(heartbeat(place)).await;
    timeout(FIVE, turns.changed())
        .await
        .expect("the first stream's frame")
        .expect("live lag");
    assert!(lag.synced(lag.origin));
    first.refuses(Status::unavailable("gone")).await;
    let mut second = bed.opened().await;
    let Some(Frame::Hello(hello)) = second.frame().await else {
        panic!("the next hello");
    };
    assert_eq!(
        (hello.last_applied_term, hello.last_applied_seq),
        (place.term, place.seq)
    );
    assert!(lag.synced(lag.origin), "the frame outlived the stream");
    let syncs = lag.syncs();
    second.says(heartbeat(place)).await;
    leader.0.upsert(facts("http://b:8000", 1));
    let entry = entries(&leader.1, place).remove(0);
    second.says(batch(&entry)).await;
    let ack = Frame::Ack(proto::ReplicationAck { seq: entry.at.seq });
    assert_eq!(second.frame().await, Some(ack), "the same stream goes on");
    assert!(
        !syncs.has_changed().expect("live lag"),
        "the sync never ended"
    );
    assert_eq!(lag.asks(), 0, "no rejected event");
    assert!(lag.synced(lag.origin));
    stop.send_replace(true);
    let ended = timeout(FIVE, running.join_next()).await;
    assert!(matches!(ended, Ok(Some(Ok(())))), "the stop ends the loop");
}

#[tokio::test]
async fn a_replica_that_led_is_not_synced_before_a_frame_of_its_present_leader() {
    let mut bed = Bed::new().await;
    let (mut elector, standing, standby) = standing_by(&bed, FIVE);
    let shared = Arc::clone(&standby.shared);
    let held = || shared.sync(Instant::now()).is_some();
    let hello = |frame: Option<Frame>| matches!(frame, Some(Frame::Hello(_)));
    let (stop, stopped) = watch::channel(false);
    let leader = led();
    standing.send_replace(bed.holds("leader-1", 1));
    let mut running = JoinSet::new();
    running.spawn(standby.run(stopped));
    // The leader's events, acknowledged: the lag holds a frame.
    let mut first = bed.opened().await;
    assert!(hello(first.frame().await));
    let mut place = start(&leader.1);
    for entry in entries(&leader.1, place) {
        first.says(batch(&entry)).await;
        place = entry.at;
        let ack = Frame::Ack(proto::ReplicationAck { seq: place.seq });
        assert_eq!(first.frame().await, Some(ack));
    }
    assert!(held());

    // The lease names another leader: the last one's frame says
    // nothing of it, though this replica held no lease between the
    // two. It is synced again at a frame of the leader named.
    standing.send_replace(bed.holds("leader-2", 2));
    let mut second = bed.opened().await;
    assert!(hello(second.frame().await));
    assert_eq!(first.frame().await, None, "the first stream is left");
    assert!(!held(), "no frame of its present leader yet");
    leader.0.upsert(facts("http://b:8000", 1));
    for entry in entries(&leader.1, place) {
        second.says(batch(&entry)).await;
        place = entry.at;
        let ack = Frame::Ack(proto::ReplicationAck { seq: place.seq });
        assert_eq!(second.frame().await, Some(ack));
    }
    assert!(held());

    // This replica takes the lease: the frame it applied before its
    // lead is forgotten.
    let took = elector.tick(Instant::now());
    assert!(matches!(took, Ok(TickOutcome::Acquired { .. })), "{took:?}");
    standing.send_replace(ElectionObservation {
        holder: OWN.to_owned(),
        term: 3,
        looked: true,
        takeovers: [0; 2],
    });
    assert_eq!(second.frame().await, None, "a leader follows nobody");
    assert!(!held(), "a replica that led holds no frame");

    // It leaves the lease and follows the next holder: not synced
    // before a frame of that leader, synced at it.
    assert!(elector.release().expect("the release"));
    standing.send_replace(bed.holds("leader-3", 4));
    let mut third = bed.opened().await;
    assert!(hello(third.frame().await));
    assert!(!held(), "no frame of its present leader yet");
    leader.0.upsert(facts("http://c:8000", 1));
    for entry in entries(&leader.1, place) {
        third.says(batch(&entry)).await;
        let ack = Frame::Ack(proto::ReplicationAck { seq: entry.at.seq });
        assert_eq!(third.frame().await, Some(ack));
    }
    assert!(held());
    stop.send_replace(true);
    let ended = timeout(FIVE, running.join_next()).await;
    assert!(matches!(ended, Ok(Some(Ok(())))), "the stop ends the loop");
}

/// One stream of a standby driven to its end, while the scripted
/// leader says `first` on every stream it sees open. A stream the host
/// held past the standby's bound reaches the leader late, or never: a
/// late one is said the same frame, which nobody reads, and none is
/// waited for. The streams are returned held, so none ends from the
/// leader's side first.
async fn leaving<T>(
    bed: &mut Bed,
    stream: impl std::future::Future<Output = T>,
    first: &proto::ReplicationBatch,
) -> (T, Vec<Opened>) {
    tokio::pin!(stream);
    let mut opened = Vec::new();
    loop {
        tokio::select! {
            ended = &mut stream => return (ended, opened),
            Some(next) = bed.streams.recv() => {
                // The standby may have left this stream already.
                let _ = next.batches.send(Ok(first.clone())).await;
                opened.push(next);
            }
        }
    }
}

/// The bound past which a step of the quiet case is not taken again:
/// far past any stall of a loaded host.
const WIDEST: Duration = Duration::from_secs(10);

#[tokio::test]
async fn a_leader_that_says_nothing_is_left_at_the_quiet_bound() {
    let mut bed = Bed::new().await;
    let (_elector, standing, mut standby) = standing_by(&bed, Duration::from_millis(100));
    standing.send_replace(bed.holds("leader-1", 1));
    let named = standby.shared.leader_elsewhere();
    // A stream that stands and brings no frame after its first. The
    // bound runs on the host's clock, from the dial to the stream's
    // opening and from there to the first frame, and a held host runs
    // either past it: the stream is then left with nothing applied.
    // The step is taken again under twice the bound until a first
    // frame was applied inside it.
    let first = proto::ReplicationBatch::default();
    loop {
        let quiet = standby.quiet;
        let applied = AtomicBool::new(false);
        let left = leaving(&mut bed, standby.stream(&named, &applied), &first);
        let left = timeout(FIVE + 3 * quiet, left).await;
        let (ended, opened) = left.expect("the stream is left");
        drop(opened);
        assert_eq!(ended.next, Next::Wait);
        if ended.applied {
            let why = format!("the leader sent no frame for {quiet:?}");
            assert_eq!(ended.why.as_deref(), Some(why.as_str()));
            let lag = standby.lag.lag();
            assert!(lag.heard().is_some());
            assert!(
                lag.synced(lag.origin),
                "a quiet stream's end keeps the frame"
            );
            break;
        }
        assert!(quiet < WIDEST, "no first frame inside {quiet:?}");
        standby.quiet = 2 * quiet;
    }
    // A snapshot whose next part does not arrive: the same bound. A
    // stream the host held unopened past the bound is taken again the
    // same way.
    let word = resync();
    loop {
        let quiet = standby.quiet;
        let applied = AtomicBool::new(false);
        let left = leaving(&mut bed, standby.stream(&named, &applied), &word);
        let left = timeout(FIVE + 3 * quiet, left).await;
        let (ended, held) = left.expect("the stream is left");
        drop(held);
        assert_eq!((ended.next, ended.applied), (Next::Wait, false));
        let unopened = format!("the leader opened no stream for {quiet:?}");
        if ended.why.as_deref() != Some(unopened.as_str()) {
            let why = format!("the leader sent no frame for {quiet:?}");
            assert_eq!(ended.why.as_deref(), Some(why.as_str()));
            break;
        }
        assert!(quiet < WIDEST, "no stream opened inside {quiet:?}");
        standby.quiet = 2 * quiet;
    }
    // A leader that opens no stream.
    bed.mute.store(true, Relaxed);
    let quiet = standby.quiet;
    let applied = AtomicBool::new(false);
    let left = standby.stream(&named, &applied);
    let ended = timeout(FIVE + quiet, left).await;
    let ended = ended.expect("the stream is left");
    assert_eq!((ended.next, ended.applied), (Next::Wait, false));
    let why = format!("the leader opened no stream for {quiet:?}");
    assert_eq!(ended.why.as_deref(), Some(why.as_str()));
}

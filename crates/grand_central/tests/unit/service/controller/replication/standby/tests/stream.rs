//! The standby's loop: the lag it writes, its waits between two streams,
//! what it says of a streak of streams that applied nothing, when the next
//! snapshot may be asked, and its streams with a scripted leader.

use std::sync::atomic::{AtomicBool, Ordering::Relaxed};

use super::*;
use crate::service::{
    controller::{
        replication::election::tests::Said,
        service::{names_successor, not_leader},
    },
    elector::{ConditionalWriteOutcome, ElectError, LeaseBackend, LeaseRecord, MemoryLease},
};

#[test]
fn the_lag_is_the_age_of_the_last_applied_frame() {
    let (writer, lag) = Lag::new(Duration::from_secs(1));
    let at = Instant::now();
    let millis = |now| lag.age(now).map(|age| age.as_millis());
    assert_eq!(millis(at), None);
    writer.applied(at);
    assert_eq!(millis(at), Some(0));
    assert_eq!(millis(at + Duration::from_millis(250)), Some(250));
    writer.applied(at + Duration::from_millis(200));
    assert_eq!(millis(at + Duration::from_millis(250)), Some(50));
}

/// The take of `holder` stamped `stamp`.
fn take(holder: &str, stamp: u64) -> Take {
    Take {
        holder: holder.to_owned(),
        stamp,
    }
}

/// Every reader's one rule, over the frame's take, the take the lease
/// records and the frame's age: the frame counts where the holders and the
/// stamps agree, or it states no stamp and the holders agree, and it is
/// within the bound.
#[test]
fn a_kept_frame_counts_only_for_its_own_take_and_inside_the_bound() {
    let within = Duration::from_secs(10);
    let (a1, a2, c1) = (take("a", 11), take("a", 22), take("c", 11));
    let frames = [Some(a1.clone()), Some(take("a", 0)), None];
    let leases = [Some(a1.clone()), Some(a2), Some(c1), None];
    for (f, frame) in frames.iter().enumerate() {
        for (l, lease) in leases.iter().enumerate() {
            for (age, fresh) in [(9, true), (30, false)] {
                let (writer, lag) = Lag::new(within);
                let at = Instant::now();
                writer.follow();
                if let Some(frame) = frame {
                    writer.follow_take(frame.clone());
                    writer.applied(at);
                }
                lag.tell(lease.as_ref());
                let read = lag.read(at + Duration::from_secs(age));
                let synced = read.is_some_and(|(_, lapse)| lapse.synced());
                // One holder, and its stamp or none: a's frame of stamp 11
                // counts for a1 alone, a's frame of no stamp for a1 and a2.
                let counts = fresh && matches!((f, l), (0, 0) | (1, 0 | 1));
                assert_eq!(synced, counts, "frame {f}, lease {l}, {age} s");
                assert_eq!(lag.unsynced_at(at + Duration::from_secs(age)), !counts);
            }
        }
    }
    let (_, lag) = Lag::new(within);
    assert!(!lag.unsynced_at(Instant::now()), "no standby runs");
}

/// A standby over `lease` that reads its sync from `lag`, as the bind hands it.
fn standby_reading(lease: &MemoryLease, lag: &Arc<Lag>) -> Elector {
    let settings = ElectionSettings::default();
    let mut standby =
        Elector::new(Box::new(lease.clone()), "b@host:2", settings).expect("valid settings");
    elect_synced_first(&mut standby, lag);
    standby
}

#[test]
fn a_standby_at_its_leaders_head_takes_a_release_at_its_next_look_and_a_named_one_at_once() {
    let settings = ElectionSettings::default();
    let t0 = Instant::now() + Duration::from_secs(3_600);
    let word = t0 + Duration::from_millis(500);
    let look = word + Duration::from_millis(1);
    // Synced: the leader's last frame reached the head as it left.
    // Unsynced: no frame ever did, and only a named standby takes at once.
    for (synced, named) in [(true, false), (true, true), (false, true)] {
        let lease = MemoryLease::new();
        let mut a =
            Elector::new(Box::new(lease.clone()), "a@host:1", settings).expect("valid settings");
        a.lead_at(t0);
        let (writer, lag) = Lag::new(synced_within(Duration::from_secs(10)));
        writer.follow();
        writer.follow_take(take_of(&lease).1);
        let mut b = standby_reading(&lease, &lag);
        let following = b.tick(t0).expect("a look");
        assert!(matches!(following, TickOutcome::Following { term: 1, .. }));
        if synced {
            writer.applied(word);
        }
        assert_eq!(lag.unsynced_at(look), !synced);
        if named {
            assert!(a.names_a_successor());
            assert!(a.step_down(None, word).expect("the leave"));
            b.named_successor_under(1);
        } else {
            assert!(a.release().expect("the release"));
        }
        assert_eq!(
            b.tick(look).expect("the take"),
            TickOutcome::Acquired { term: 2 },
            "synced: {synced}, named: {named}"
        );
        assert!(!b.took_unsynced());
    }
}

#[test]
fn the_sync_holds_under_the_bound_and_turns_by_the_clock_of_the_write() {
    let bound = Duration::from_secs(1);
    let (writer, lag) = Lag::new(bound);
    writer.of_one_take();
    assert_eq!(lag.within(), bound);
    let turns = lag.turns();
    let turned = || *turns.borrow();
    // A frame dated `at`, written when the clock reads `wrote`.
    let write = |at, wrote| writer.turn(writer.store(at), wrote);
    let start = Instant::now();
    // Before any frame: not synced, nothing to lapse, no turn told.
    assert!(!lag.synced(start));
    assert_eq!((lag.read(start), turned()), (None, 0));

    // The first frame turns the sync.
    write(start, start);
    // The lag holds the frame's instant at a whole microsecond.
    let frame = start - lag.age(start).expect("a frame applied");
    assert_eq!(turned(), 1);
    let under = bound - Duration::from_micros(1);
    assert!(lag.synced(frame + under));
    assert_eq!(
        lag.read(frame + under),
        Some((under, Lapse::At(frame + bound)))
    );
    // At the bound it is gone, and there is nothing left to lapse.
    assert!(!lag.synced(frame + bound));
    assert_eq!(lag.read(frame + bound), Some((bound, Lapse::Lapsed)));

    // A frame written inside the bound keeps the sync and tells no
    // turn.
    let last = frame + under;
    write(last, last);
    assert_eq!(turned(), 1);
    // An apply that straddles the lapse: its frame is dated inside the
    // bound and written at it, after a reader read the sync gone.
    write(last + under, last + bound);
    assert_eq!(turned(), 2);
    assert!(lag.synced(last + bound));

    // A replica follows from the word of its standby's build alone.
    assert!(!lag.follows());
    writer.follow();
    assert!(lag.follows());
}

#[test]
fn a_bound_the_clock_cannot_add_to_a_frame_never_lapses() {
    // The longest bound there is: no clock holds a frame's instant plus
    // it.
    let (writer, lag) = Lag::new(Duration::MAX);
    writer.of_one_take();
    let turns = lag.turns();
    let at = Instant::now();
    writer.applied(at);
    // The read says the frame's age, and that the sync does not lapse.
    let (age, lapse) = lag.read(at).expect("a frame applied");
    assert_eq!(lapse, Lapse::Never);
    // The lag holds the frame's instant at a whole microsecond.
    let frame = at - age;
    // A day on with no further frame it says the same, and reads synced.
    let day = Duration::from_secs(86_400);
    assert_eq!(lag.read(frame + day), Some((day, Lapse::Never)));
    assert!(lag.synced(frame + day));
    // No reader read such a sync gone: the next frame tells no turn.
    writer.turn(writer.store(frame + day), frame + day);
    assert_eq!(*turns.borrow(), 1);
}

#[test]
fn a_bound_the_clock_adds_to_the_lags_origin_and_not_to_its_frame_never_lapses() {
    // The most whole seconds the clock adds to a lag's own origin. It adds
    // one and not every count of them: halving finds the last it adds, and
    // a second more is past what it holds.
    let (_, made) = Lag::new(Duration::ZERO);
    let origin = made.origin;
    let adds = |secs| origin.checked_add(Duration::from_secs(secs)).is_some();
    let (mut most, mut over) = (1, u64::MAX);
    assert!(adds(most) && !adds(over));
    while over - most > 1 {
        let half = most + (over - most) / 2;
        if adds(half) {
            most = half;
        } else {
            over = half;
        }
    }
    // The same lag under that bound, and a frame one second past its
    // origin. The clock adds the bound to the origin and not to the
    // frame's instant: the sum the read checks is the frame's.
    let lag = Arc::new(Lag {
        within: Duration::from_secs(most),
        ..Arc::into_inner(made).expect("its writer is dropped")
    });
    let writer = LagWriter {
        lag: Arc::clone(&lag),
    };
    writer.of_one_take();
    let at = origin + Duration::from_secs(1);
    writer.applied(at);
    assert_eq!(lag.read(at), Some((Duration::ZERO, Lapse::Never)));
}

#[test]
fn a_frame_at_or_past_the_most_microseconds_the_lag_counts_is_kept_at_them() {
    let bound = Duration::from_secs(1);
    // A frame at the most microseconds the lag counts, one a microsecond
    // on, whose count is the most 64 bits hold, and one a millisecond on,
    // whose count they do not hold: each on a lag that holds no frame.
    for past in [0, 1, 1_000].map(Duration::from_micros) {
        let (writer, lag) = Lag::new(bound);
        writer.of_one_take();
        // The frame's word is its count of microseconds past the origin,
        // plus one: the most the lag counts is one under the most the word
        // holds.
        let kept = lag.origin + Duration::from_micros(u64::MAX - 1);
        let at = kept + past;
        writer.applied(at);
        // The lag keeps the frame at that count, and its age is the rest.
        assert_eq!(
            lag.read(at),
            Some((past, Lapse::At(kept + bound))),
            "{past:?}"
        );
    }
}

#[test]
fn an_applied_frame_dated_before_the_lapse_and_written_after_it_tells_a_turn() {
    // The loop reads its instant, applies the batch, then writes the
    // lag: the clock of that write says whether a reader saw the sync
    // gone, not the instant the frame carries.
    let bound = Duration::from_millis(50);
    let (writer, lag) = Lag::new(bound);
    writer.of_one_take();
    let turns = lag.turns();
    let first = Instant::now();
    writer.applied(first);
    assert_eq!(*turns.borrow(), 1);
    // The bound passes with no frame.
    std::thread::sleep(bound + Duration::from_millis(10));
    // A frame dated inside the bound, written now.
    writer.applied(first + bound - Duration::from_millis(1));
    assert_eq!(*turns.borrow(), 2);
}

#[test]
fn a_forgotten_frame_reads_as_none_and_tells_a_turn() {
    let (writer, lag) = Lag::new(Duration::from_secs(1));
    writer.of_one_take();
    let turns = lag.turns();
    let now = Instant::now();
    // Nothing to forget: no turn told.
    writer.forget();
    assert_eq!(*turns.borrow(), 0);
    writer.applied(now);
    assert!(lag.synced(now));
    // The frame is gone, and a reader that read it looks again.
    writer.forget();
    assert_eq!((lag.read(now), *turns.borrow()), (None, 2));
    writer.forget();
    assert_eq!(*turns.borrow(), 2);
    // The next frame is a first frame.
    writer.applied(now);
    assert_eq!(*turns.borrow(), 3);
}

/// A forget keeps the instant it takes for its one reader: the seed of this
/// replica's probes at a take, which runs ahead of that take's forget or
/// behind it. The sync reads none of it.
#[test]
fn a_forgotten_frame_still_says_when_a_leader_was_last_heard() {
    let (writer, lag) = Lag::new(Duration::from_secs(1));
    writer.of_one_take();
    assert_eq!(lag.heard(), None, "no frame yet");
    // Whole microseconds past the lag's origin: the lag keeps no less.
    let first = lag.origin + Duration::from_secs(5);
    writer.applied(first);
    assert_eq!(lag.heard(), Some(first), "ahead of the forget");
    writer.forget();
    assert_eq!(
        (lag.read(first), lag.heard()),
        (None, Some(first)),
        "behind the forget the sync reads no frame, and the seed reads its instant"
    );
    // The next leader's frame is the later word, and stays it behind its
    // own forget. A forget of nothing takes nothing.
    let next = first + Duration::from_secs(2);
    writer.applied(next);
    assert_eq!(lag.heard(), Some(next));
    writer.forget();
    writer.forget();
    assert_eq!(lag.heard(), Some(next));
}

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

const FIVE: Duration = Duration::from_secs(5);

/// One `Replicate` stream as the scripted leader holds it: the
/// standby's frames, and where the case puts the batches it answers.
struct Opened {
    frames: Streaming<proto::ReplicaFrame>,
    batches: mpsc::Sender<Result<proto::ReplicationBatch, Status>>,
}

impl Opened {
    /// The standby's next frame; `None` once it left the stream.
    async fn frame(&mut self) -> Option<Frame> {
        let next = timeout(FIVE, self.frames.message()).await;
        let next = next.expect("a frame, or the stream's end, in five seconds");
        next.ok().flatten().and_then(|frame| frame.frame)
    }

    async fn says(&self, batch: proto::ReplicationBatch) {
        let sent = self.batches.send(Ok(batch)).await;
        assert!(sent.is_ok(), "the stream stands");
    }

    async fn refuses(&self, status: Status) {
        let sent = self.batches.send(Err(status)).await;
        assert!(sent.is_ok(), "the stream stands");
    }
}

/// The stream of a call the scripted leader does not serve.
type Unscripted<T> = ReceiverStream<Result<T, Status>>;

/// A leader that says what the case tells it: each stream a standby
/// opens is handed to the case, with the name the call stated. While
/// `mute`, it opens no stream.
#[derive(Clone)]
struct Scripted {
    streams: mpsc::UnboundedSender<Opened>,
    names: Arc<Mutex<Vec<String>>>,
    mute: Arc<AtomicBool>,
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
                let frames = request.into_inner();
                let _ = self.streams.send(Opened { frames, batches });
                Ok(Response::new(ReceiverStream::new(sent)))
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
struct Bed {
    streams: mpsc::UnboundedReceiver<Opened>,
    names: Arc<Mutex<Vec<String>>>,
    mute: Arc<AtomicBool>,
    addr: SocketAddr,
    _serving: JoinSet<Result<(), Transport>>,
}

impl Bed {
    async fn new() -> Self {
        let listener = TcpListener::bind("127.0.0.1:0").await;
        let listener = listener.expect("a loopback port");
        let addr = listener.local_addr().expect("the bound address");
        let (streams, opened) = mpsc::unbounded_channel();
        let names = Arc::new(Mutex::new(Vec::new()));
        let mute = Arc::new(AtomicBool::new(false));
        let leader = Scripted {
            streams,
            names: Arc::clone(&names),
            mute: Arc::clone(&mute),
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
            addr,
            _serving: serving,
        }
    }

    /// The next stream the standby opens.
    async fn opened(&mut self) -> Opened {
        let opened = timeout(FIVE, self.streams.recv()).await;
        opened
            .expect("a stream in five seconds")
            .expect("the leader stands")
    }

    /// What the election saw: this leader holds the lease as `id`
    /// under `term`.
    fn holds(&self, id: &str, term: u64) -> ElectionObservation {
        ElectionObservation {
            holder: format!("{id}@{}", self.addr),
            term,
            looked: true,
        }
    }
}

const OWN: &str = "standby-0@127.0.0.1:1";

/// The standby's election as a case drives it: each sight it sends, with
/// the take the lease records told to the lag as an elector tells it. The
/// stamp told is none: a frame of no stamp counts for its holder.
struct Standing {
    sender: watch::Sender<ElectionObservation>,
    lag: Arc<Lag>,
}

impl Standing {
    fn send_replace(&self, seen: ElectionObservation) {
        let named = (!seen.holder.is_empty()).then(|| take(&seen.holder, 0));
        self.lag.tell(named.as_ref());
        self.sender.send_replace(seen);
    }
}

/// A replica that follows: its candidate, its election's writer and
/// its loop, which dials the port of `bed` and holds a stream quiet
/// for `quiet` at most.
fn standing_by(bed: &Bed, quiet: Duration) -> (Elector, Standing, Standby) {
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
    let catalog = Arc::new(crate::stages::StageRegistry::builtin());
    let journal = followed(journal);
    let source = (catalog, &place);
    // The standby writes the lag its shared state reads: one pair.
    let (side, writer) = written(stood);
    let shared =
        Shared::new(id, address, &elector, side, journal, source, 1).expect("the deciders start");
    let mut standby = Standby::new(Arc::new(shared), bed.addr.port(), writer);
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

fn resync() -> proto::ReplicationBatch {
    proto::ReplicationBatch {
        resync_required: true,
        ..proto::ReplicationBatch::default()
    }
}

/// What `carries` holds, a part or events, in a batch that says the word
/// too: no leader's code makes one.
fn worded(carries: &proto::ReplicationBatch) -> proto::ReplicationBatch {
    proto::ReplicationBatch {
        resync_required: true,
        ..carries.clone()
    }
}

/// A leader's heartbeat to a standby that stands at `place`, the leader's
/// head: the position after it, its term, and the head.
fn heartbeat(place: Position) -> proto::ReplicationBatch {
    proto::ReplicationBatch {
        first_seq: place.seq + 1,
        term: place.term,
        head_seq: place.seq,
        ..proto::ReplicationBatch::default()
    }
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
    let age = standby.shared.sync(Instant::now()).map(|(age, _)| age);
    assert!(age.is_none(), "synced by a head at an own row's number");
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
        // A row written while the snapshot was sent: the last part
        // states a head one past the snapshot's place.
        leader.0.upsert(facts("http://b:8000", 1));
        let written = entries(&leader.1, place);
        let head = leader.1.head().seq;
        standing.send_replace(bed.holds("leader-1", 1));
        let named = standby.shared.leader_elsewhere();
        let applied = AtomicBool::new(false);
        let script = async {
            let mut opened = bed.opened().await;
            assert!(matches!(opened.frame().await, Some(Frame::Hello(_))));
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
            if tail {
                opened.says(batch_of(&written, head)).await;
                let ack = Frame::Ack(proto::ReplicationAck { seq: head });
                assert_eq!(opened.frame().await, Some(ack));
            }
            opened.refuses(Status::aborted("deposed")).await;
        };
        let (ended, ()) = tokio::join!(standby.stream(&named, &applied), script);
        assert_eq!((ended.next, ended.applied), (Next::Lease, true));
        // Restored and behind what was written since, it is not synced:
        // the frame that brings that tail leaves it at the head.
        let held = standby.shared.sync(Instant::now()).is_some();
        assert_eq!(held, tail, "the tail applied: {tail}");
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
        };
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
    let lag = standby.shared.sync(Instant::now()).map(|(age, _)| age);
    assert!(lag.is_some(), "a restore is a frame applied");
    // One stream and no other call: the snapshot rode it. The leader's
    // word is no ask of the standby's.
    assert_eq!(*bed.names.lock(), ["standby-0"]);
    assert_eq!(standby.lag.lag().asks(), 0);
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
    let (_elector, standing, standby, _own) = standing_by_over(&bed, FIVE);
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
    let (_elector, standing, standby, _own) = standing_by_over(&bed, FIVE);
    // The standby follows a leader's first writes, and the leader moves
    // on: its snapshot is two parts, and the first two events its log
    // holds past the standby's place are ones that land there.
    let leader = led();
    let now = Instant::now();
    follow(&standby.follower, &leader.1, now);
    let place = standby.follower.place();
    let before = held_by(&standby.follower);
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
    standing.send_replace(bed.holds("leader-1", 1));
    let named = standby.shared.leader_elsewhere();
    for (what, ahead, beside, said, landed) in streams {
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
async fn a_standby_whose_event_did_not_land_reads_not_synced() {
    let mut bed = Bed::new().await;
    let (_elector, standing, standby) = standing_by(&bed, FIVE);
    let leader = led();
    let now = Instant::now();
    follow(&standby.follower, &leader.1, now);
    let place = standby.follower.place();
    // The leader's event after the next: past a gap, it does not land.
    leader.0.upsert(facts("http://b:8000", 1));
    leader.0.upsert(facts("http://c:8000", 1));
    let past = entries(&leader.1, place).pop().expect("the leader wrote");
    standing.send_replace(bed.holds("leader-1", 1));
    let named = standby.shared.leader_elsewhere();
    let applied = AtomicBool::new(false);
    let mut turns = standby.lag.lag().turns();
    let held = || standby.shared.sync(Instant::now()).is_some();
    let script = async {
        let mut opened = bed.opened().await;
        assert!(matches!(opened.frame().await, Some(Frame::Hello(_))));
        // A heartbeat that states no head: the standby reads synced.
        let _ = turns.borrow_and_update();
        opened.says(proto::ReplicationBatch::default()).await;
        let turned = timeout(FIVE, turns.changed()).await;
        assert!(matches!(turned, Ok(Ok(()))), "the heartbeat's turn");
        assert!(held(), "at the heartbeat");
        opened.says(batch(&past)).await;
        opened
    };
    let (ended, _opened) = tokio::join!(standby.stream(&named, &applied), script);
    assert_eq!(ended.next, Next::Join);
    assert!(!held(), "the sync outlived an event that did not land");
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
        };
        assert_eq!(opened.frame().await, Some(Frame::Hello(hello)));
        opened.refuses(Status::failed_precondition("deposed")).await;
    };
    let (ended, ()) = tokio::join!(standby.stream(&named, &applied), script);
    assert_eq!((ended.next, ended.applied), (Next::Lease, false));
}

#[tokio::test]
async fn a_restore_ends_the_ask_and_the_next_hello_names_the_place_restored() {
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
    // Restored, it names its place under its term again.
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
fn nobody(term: u64) -> ElectionObservation {
    ElectionObservation {
        holder: String::new(),
        term,
        looked: true,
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
    standing.send_replace(nobody(1));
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
    let end = names_successor(&left, "standby-0".to_owned());
    opened.refuses(end).await;
    assert_eq!(opened.frame().await, None, "the leader's end is read");
    assert_eq!(said.names(), [true]);
    stop.send_replace(true);
    let ended = timeout(FIVE, running.join_next()).await;
    assert!(matches!(ended, Ok(Some(Ok(())))), "the stop ends the loop");
}

/// Guards that a leader's release forgets no sync: the standby that
/// followed it to its head takes the lease at its next look.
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
    a.lead_at(Instant::now() + Duration::from_secs(3));
    let mut b = standby_reading(&lease, &lag);
    let mut turns = lag.turns();
    let (stop, stopped) = watch::channel(false);
    standing.send_replace(holds);
    let mut running = JoinSet::new();
    running.spawn(standby.run(stopped));
    let mut opened = bed.opened().await;
    assert!(matches!(opened.frame().await, Some(Frame::Hello(_))));
    let _ = turns.borrow_and_update();
    // The frame states a's take, as a's stream would.
    opened
        .says(proto::ReplicationBatch {
            acquired_at_micros: take_of(&lease).1.stamp,
            ..proto::ReplicationBatch::default()
        })
        .await;
    let turned = timeout(far, turns.changed()).await;
    assert!(matches!(turned, Ok(Ok(()))), "the frame at the head");
    // b reads a's take held, then its release.
    let held = b.tick(Instant::now()).expect("a look");
    assert!(matches!(held, TickOutcome::Following { term: 1, .. }));
    assert!(a.release().expect("the release"));
    standing.send_replace(nobody(1));
    let left = Status::aborted("this replica no longer leads term 1");
    opened.refuses(left).await;
    assert_eq!(opened.frame().await, None, "the leader's end is read");
    let look = Instant::now();
    assert_eq!(
        b.tick(look).expect("the take"),
        TickOutcome::Acquired { term: 2 }
    );
    assert!(!b.took_unsynced());
    stop.send_replace(true);
    let ended = timeout(FIVE, running.join_next()).await;
    assert!(matches!(ended, Ok(Some(Ok(())))), "the stop ends the loop");
}

/// A leader's own feed, admitted as production admits a hello and relayed
/// to the standby's loop, to the standby's election (#11615). The stream is
/// dialed under term 1 and lands on the leader's take of term 2: that
/// take's frame makes the standby synced with its release, though no frame
/// states the term the dial named.
#[tokio::test]
async fn a_standby_redialed_across_its_leaders_retake_is_synced_with_the_new_take() {
    use crate::service::controller::{
        decision_slots::tests::holder,
        floor::Floors,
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
    let t0 = Instant::now() + Duration::from_secs(3);
    let took = a.tick_taking(t0 - 2 * p, |term| taken(&leader.0, term));
    assert_eq!(took.expect("the take"), TickOutcome::Acquired { term: 1 });
    for at in [t0 - p, t0] {
        assert_eq!(
            a.tick(at).expect("a renewal"),
            TickOutcome::Renewed { term: 1 }
        );
    }
    leader.0.upsert(facts("http://a:8000", 1));
    let replication = Replication::new(
        Arc::clone(&leader.0),
        Arc::clone(&leader.1),
        a.fence(),
        holder(&leader.0),
        Wakes::none(),
    );
    follow(&standby.follower, &leader.1, Instant::now());
    let place = standby.follower.place();
    let floors = Floors::default();
    let admit = |term, at| -> Feed {
        replication.serves(term).expect("the log leads the term");
        let hello = proto::ReplicaHello {
            replica_id: "standby-0".to_owned(),
            last_applied_seq: place.seq,
            last_applied_term: place.term,
            ..proto::ReplicaHello::default()
        };
        replication
            .joins(&floors, term, "standby-0", &hello, at)
            .expect("the hello is admitted")
    };
    let heartbeat = |feed: &mut Feed, at| match feed.look(at) {
        Step::Batch(batch) => batch,
        step => panic!("a heartbeat, not {step:?}"),
    };
    let mut b = standby_reading(&lease, &lag);
    let mut turns = lag.turns();
    let (stop, stopped) = watch::channel(false);
    standing.send_replace(holds.clone());
    let mut running = JoinSet::new();
    running.spawn(standby.run(stopped));
    // Term 1's feed: its heartbeat leaves the standby at the head.
    let mut first = bed.opened().await;
    assert!(matches!(first.frame().await, Some(Frame::Hello(_))));
    let mut feed = admit(1, t0);
    let take = feed.take;
    let _ = turns.borrow_and_update();
    first.says(heartbeat(&mut feed, t0 + BEAT)).await;
    let turned = timeout(far, turns.changed()).await;
    assert!(matches!(turned, Ok(Ok(()))), "term 1's frame");
    // The leader leaves and takes term 2; term 1's feed ends.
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
    let mut feed = admit(2, retake);
    assert_ne!(feed.take, take);
    // b reads term 2's take held: term 1's frame does not count for it.
    let held = b.tick(Instant::now()).expect("a look");
    assert!(matches!(held, TickOutcome::Following { term: 2, .. }));
    assert!(lag.unsynced_at(Instant::now()), "no frame of term 2");
    // The standby dials again under the term it read, 1.
    standing.send_replace(holds);
    let mut second = bed.opened().await;
    assert!(matches!(second.frame().await, Some(Frame::Hello(_))));
    // Its frame is applied once the lag holds a frame younger than the send.
    let sent = Instant::now();
    second.says(heartbeat(&mut feed, retake + BEAT)).await;
    let applied = async {
        while lag
            .age(Instant::now())
            .and_then(|age| Instant::now().checked_sub(age))
            .is_none_or(|at| at < sent)
        {
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
    };
    assert!(timeout(far, applied).await.is_ok(), "term 2's frame");
    let look = Instant::now();
    assert!(matches!(
        b.tick(look).expect("a look"),
        TickOutcome::Following { term: 2, .. }
    ));
    assert!(a.release().expect("the release"));
    assert_eq!(
        b.tick(Instant::now()).expect("the take"),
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

/// A frame counts for the take whose stamp it states, never for the term
/// a stream was dialed under. A stream dialed under term 2 that lands on
/// term 3's take stays synced once the lease is read at term 3: a dial
/// under another term of one holder forgets nothing.
#[tokio::test]
async fn a_standby_is_synced_by_the_take_its_frame_states_not_the_term_it_dialed() {
    let far = Duration::from_secs(60);
    let mut bed = Bed::new().await;
    let (_elector, standing, standby) = standing_by(&bed, FIVE);
    let lag = Arc::clone(standby.lag.lag());
    let mut turns = lag.turns();
    let (stop, stopped) = watch::channel(false);
    let mut running = JoinSet::new();
    running.spawn(standby.run(stopped));
    let addr = bed.addr;
    // Whether the kept frame counts once the lease is read naming `leader`'s
    // take stamped `stamp`.
    let synced = |leader: &str, stamp| {
        lag.tell(Some(&take(&format!("{leader}@{addr}"), stamp)));
        !lag.unsynced_at(Instant::now())
    };
    let stamped = |take| proto::ReplicationBatch {
        acquired_at_micros: take,
        ..proto::ReplicationBatch::default()
    };
    // Term 1's take, then a dial under term 2 that lands on term 3's.
    for (leader, term, take) in [("leader-1", 1, 11), ("leader-2", 2, 33)] {
        standing.send_replace(bed.holds(leader, term));
        let mut opened = bed.opened().await;
        assert!(matches!(opened.frame().await, Some(Frame::Hello(_))));
        // No frame of this take came: the last take's counts for no other.
        assert!(!synced(leader, take), "take {take}, before its frame");
        let _ = turns.borrow_and_update();
        opened.says(stamped(take)).await;
        let turned = timeout(far, turns.changed()).await;
        assert!(matches!(turned, Ok(Ok(()))), "take {take}");
        assert!(synced(leader, take), "take {take}, at its frame");
        assert!(!synced(leader, 22), "term 2's take sent no frame");
    }
    // The lease is read at term 3, the take the frame came from: the
    // stream is dialed again and the frame still counts.
    standing.send_replace(bed.holds("leader-2", 3));
    let mut again = bed.opened().await;
    assert!(matches!(again.frame().await, Some(Frame::Hello(_))));
    assert!(
        synced("leader-2", 33),
        "the read of term 3 forgot term 3's frame"
    );
    stop.send_replace(true);
    let ended = timeout(FIVE, running.join_next()).await;
    assert!(matches!(ended, Ok(Some(Ok(())))), "the stop ends the loop");
}

/// A stream that ends and is dialed again under one term keeps the
/// instant its last frame left.
#[tokio::test]
async fn a_standby_keeps_its_sync_across_a_dial_under_one_term() {
    let far = Duration::from_secs(60);
    let mut bed = Bed::new().await;
    let (_elector, standing, standby) = standing_by(&bed, FIVE);
    let shared = Arc::clone(&standby.shared);
    let mut turns = standby.lag.lag().turns();
    let (stop, stopped) = watch::channel(false);
    let mut running = JoinSet::new();
    running.spawn(standby.run(stopped));
    standing.send_replace(bed.holds("leader-1", 1));
    let mut first = bed.opened().await;
    assert!(matches!(first.frame().await, Some(Frame::Hello(_))));
    // A heartbeat that states no head: the frame is at the head.
    let _ = turns.borrow_and_update();
    first.says(proto::ReplicationBatch::default()).await;
    let turned = timeout(far, turns.changed()).await;
    assert!(matches!(turned, Ok(Ok(()))), "the first stream's frame");
    let held = shared.sync(Instant::now()).map(|(age, _)| age);
    assert!(held.is_some(), "synced at the first stream's frame");
    // The leader ends the stream, and the lease names it still: the
    // standby dials it again under the same term.
    first.refuses(Status::unavailable("not yet")).await;
    let mut second = bed.opened().await;
    assert!(matches!(second.frame().await, Some(Frame::Hello(_))));
    // No frame of the second stream came, and the first's still stands.
    let kept = shared.sync(Instant::now()).map(|(age, _)| age);
    assert!(
        kept >= held,
        "the dial forgot the sync: {kept:?} after {held:?}"
    );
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

/// The lines a case's subscriber kept.
#[derive(Clone, Default)]
struct Logged(Arc<Mutex<Vec<u8>>>);

impl io::Write for Logged {
    fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
        self.0.lock().extend_from_slice(bytes);
        Ok(bytes.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

#[tokio::test]
async fn a_streak_of_streams_that_applied_nothing_is_said_once_and_again_after_one_that_did() {
    let lines = Logged::default();
    let writer = lines.clone();
    let subscriber = tracing_subscriber::fmt()
        .with_ansi(false)
        .with_writer(move || writer.clone())
        .finish();
    // A second subscriber stays registered beside it: with one alone a
    // line is on or off by the thread that reaches it first.
    let _beside = tracing::Dispatch::new(tracing::subscriber::NoSubscriber::default());
    let _kept = tracing::subscriber::set_default(subscriber);
    // The message between the mark that ends the line's head and the name
    // of its first field: a word more behind its last is no match.
    let line = ": this standby does not follow its leader; it reads synced only \
                while its lag is under its bound controller_id=";
    let said = || {
        let kept = lines.0.lock();
        let text = String::from_utf8_lossy(&kept);
        text.matches(line).count()
    };
    let mut bed = Bed::new().await;
    let (_elector, standing, standby) = standing_by(&bed, FIVE);
    let (stop, stopped) = watch::channel(false);
    standing.send_replace(bed.holds("leader-1", 1));
    let mut running = JoinSet::new();
    running.spawn(standby.run(stopped));
    // Three streams the leader refuses: one line.
    for _ in 0..3 {
        let opened = bed.opened().await;
        opened.refuses(Status::unavailable("not yet")).await;
    }
    // A stream that applies a frame ends the streak: the reason of the
    // next one is said anew.
    let opened = bed.opened().await;
    assert_eq!(said(), 1);
    opened.says(proto::ReplicationBatch::default()).await;
    opened.refuses(Status::unavailable("not yet")).await;
    let _next = bed.opened().await;
    assert_eq!(said(), 2);
    stop.send_replace(true);
    let ended = timeout(FIVE, running.join_next()).await;
    assert!(matches!(ended, Ok(Some(Ok(())))), "the stop ends the loop");
}

/// A leader that left for a named successor says the name at the end of a
/// stream that stood. The standby tells its election whether the name is
/// its own. An end with no detail says nothing, as the end a leader of an
/// earlier build sends, and neither does a detail that names nobody.
#[tokio::test]
async fn a_stream_that_ends_with_a_successors_name_says_it_to_the_election() {
    let mut bed = Bed::new().await;
    let (_elector, standing, standby) = standing_by(&bed, FIVE);
    let (door, said) = Said::door();
    standby.shared.told_through(door);
    standing.send_replace(bed.holds("leader-1", 7));
    let leader = standby.shared.leader_elsewhere();
    let words = "this replica no longer leads term 7";
    let left = Status::aborted(words);
    for (end, says) in [
        (names_successor(&left, "standby-0".to_owned()), vec![true]),
        (names_successor(&left, "standby-1".to_owned()), vec![false]),
        (left.clone(), Vec::new()),
        (not_leader(Code::Aborted, words, String::new()), Vec::new()),
    ] {
        let applied = AtomicBool::new(false);
        let script = async {
            let mut opened = bed.opened().await;
            assert!(matches!(opened.frame().await, Some(Frame::Hello(_))));
            opened.says(proto::ReplicationBatch::default()).await;
            opened.refuses(end).await;
        };
        let (ended, ()) = tokio::join!(standby.stream(&leader, &applied), script);
        assert_eq!(ended.next, Next::Lease);
        let why = format!("Aborted: {words}");
        assert_eq!(ended.why.as_deref(), Some(why.as_str()));
        assert_eq!(said.names(), says);
    }
}

/// What a standby's lag holds when the lease's record changes.
#[derive(Clone, Copy, Debug)]
enum LagHolds {
    /// A recent frame of the take the record names.
    ThisHolder,
    /// A recent frame of the take before it.
    EarlierHolder,
    /// No frame.
    Never,
    /// No standby runs: replication is off.
    Off,
}

/// How the record the standby reads came to change.
#[derive(Clone, Copy, Debug)]
enum Change {
    ReleaseNamingMe,
    ReleaseNamingAnother,
    ReleaseNamingNone,
    /// The holder's release under a higher term it was told.
    ReleaseUnderHigherTerm,
    SilentExpiry,
    CameAndWent,
    RecordLost,
    /// The holder leaves and takes again while the standby dials it.
    ReconnectToReacquired,
    /// The record is lost and another holder takes its term again.
    ReusedTerm,
}

/// Whether the lag's kept frame counts now, for every reader.
/// Whether the lag's kept frame counts at `at`, for every reader.
fn counts(lag: &Lag, at: Instant) -> bool {
    lag.read(at).is_some_and(|(_, lapse)| lapse.synced())
}

/// The same holder takes the lease again: its first take's frame counts
/// for no reader once the lease records the second, and the second take's
/// frame counts, come before the read of that take or after it.
#[test]
fn a_frame_of_a_holders_last_take_counts_for_no_read_of_its_next() {
    let p = Duration::from_secs(1);
    let lease = MemoryLease::new();
    let settings = ElectionSettings::default();
    let mut a = Elector::new(Box::new(lease.clone()), "a@host:1", settings).expect("valid");
    let t0 = Instant::now() + Duration::from_secs(3_600);
    a.lead_at(t0);
    let (writer, lag) = Lag::new(synced_within(Duration::from_secs(10)));
    writer.follow();
    let mut b = standby_reading(&lease, &lag);
    let look = |b: &mut Elector, at, term| {
        let seen = b.tick(at).expect("a look");
        assert!(matches!(seen, TickOutcome::Following { term: t, .. } if t == term));
    };
    let retake = |a: &mut Elector, at, term| {
        assert!(a.release().expect("the release"));
        assert_eq!(
            a.tick(at).expect("the take"),
            TickOutcome::Acquired { term }
        );
        take_of(&lease).1
    };
    writer.follow_take(take_of(&lease).1);
    writer.applied(t0);
    look(&mut b, t0, 1);
    assert!(counts(&lag, t0), "a frame of the take the lease records");
    let second = retake(&mut a, t0 + p, 2);
    let at = t0 + p + p / 10;
    look(&mut b, at, 2);
    assert!(
        !counts(&lag, at),
        "the first take's frame, read at the second"
    );
    writer.follow_take(second);
    writer.applied(at);
    assert!(counts(&lag, at), "the second take's frame");
    // A frame of a third take, applied before the lease is read at it.
    let third = retake(&mut a, t0 + 2 * p, 3);
    let at = t0 + 2 * p;
    writer.follow_take(third);
    writer.applied(at);
    assert!(!counts(&lag, at), "the lease still read at the second take");
    let at = t0 + 2 * p + p / 10;
    look(&mut b, at, 3);
    assert!(
        counts(&lag, at),
        "a frame that came before the read of its take"
    );
}

/// The gap a frame of no stamp leaves: a leader of an older build states
/// no take, so its frame is matched by holder alone, and one of its takes'
/// frame counts for its next take until the sync bound lapses. It closes
/// once no leader of an older build is left.
#[test]
fn an_older_builds_frame_counts_for_its_holders_next_take_until_the_bound() {
    let p = Duration::from_secs(1);
    let stamp = 1_000_000;
    let lease = MemoryLease::new();
    let (writer, lag) = Lag::new(synced_within(Duration::from_secs(10)));
    writer.follow();
    let mut b = standby_reading(&lease, &lag);
    let t0 = Instant::now() + Duration::from_secs(3_600);
    write(&lease, "a@host:1", 1, stamp);
    assert!(matches!(
        b.tick(t0).expect("a look"),
        TickOutcome::Following { .. }
    ));
    writer.follow_take(take("a@host:1", 0));
    writer.applied(t0);
    // a restarts and takes again under a later stamp; no frame of it came.
    write(&lease, "", 1, stamp);
    write(&lease, "a@host:1", 2, stamp + 1);
    let at = t0 + p;
    assert!(matches!(
        b.tick(at).expect("a look"),
        TickOutcome::Following { term: 2, .. }
    ));
    assert!(
        counts(&lag, at),
        "the first take's frame, read at the second"
    );
}

/// A lease whose reads fail while `fails` is set.
struct FailsReads {
    lease: MemoryLease,
    fails: Arc<AtomicBool>,
}

impl LeaseBackend for FailsReads {
    fn read(&mut self) -> Result<Option<LeaseRecord>, ElectError> {
        if self.fails.load(Relaxed) {
            return Err(ElectError::Io {
                place: self.place(),
                source: io::Error::other("the lease is away"),
            });
        }
        self.lease.read()
    }

    fn write(
        &mut self,
        expected: Option<&LeaseRecord>,
        record: &LeaseRecord,
    ) -> Result<ConditionalWriteOutcome, ElectError> {
        self.lease.write(expected, record)
    }

    fn place(&self) -> String {
        "fails-reads".to_owned()
    }
}

/// A standby whose last lease read failed does not lead first on the
/// release it reads next: the take it last read held may have been
/// replaced unseen, so its frame counts for no release.
#[test]
fn a_release_read_after_a_failed_lease_read_counts_no_frame() {
    let p = Duration::from_secs(1);
    let lease = MemoryLease::new();
    let settings = ElectionSettings::default();
    let mut a = Elector::new(Box::new(lease.clone()), "a@host:1", settings).expect("valid");
    let t0 = Instant::now() + Duration::from_secs(3_600);
    a.lead_at(t0);
    let (writer, lag) = Lag::new(synced_within(Duration::from_secs(10)));
    writer.follow();
    let fails = Arc::new(AtomicBool::new(false));
    let backend = FailsReads {
        lease: lease.clone(),
        fails: Arc::clone(&fails),
    };
    let mut b = Elector::new(Box::new(backend), "b@host:2", settings).expect("valid");
    elect_synced_first(&mut b, &lag);
    writer.follow_take(take_of(&lease).1);
    writer.applied(t0);
    assert!(matches!(
        b.tick(t0).expect("a look"),
        TickOutcome::Following { .. }
    ));
    fails.store(true, Relaxed);
    assert!(b.tick(t0 + p).is_err(), "the read fails");
    fails.store(false, Relaxed);
    assert!(a.release().expect("the release"));
    let sight = t0 + 2 * p;
    let took = (0..10).find(|&k| {
        matches!(
            b.tick(sight + p * k).expect("a step"),
            TickOutcome::Acquired { .. }
        )
    });
    assert_eq!((took, b.took_unsynced()), (Some(2), true));
}

/// A record written straight to the lease.
fn write(lease: &MemoryLease, holder: &str, term: u64, stamp: u64) {
    let mut backend = lease.clone();
    let current = backend.read().expect("read");
    let record = LeaseRecord {
        holder: holder.to_owned(),
        term,
        acquired_at_micros: stamp,
        renewed_at_micros: stamp + term,
        duration_ms: if holder.is_empty() { 0 } else { 3_000 },
    };
    backend.write(current.as_ref(), &record).expect("the write");
}

/// a's take, then after a lost record c's take of the same stamp, then
/// its release; the standby holds a's frame and reads c's take held or
/// not. The renew periods from its first sight of the release to its take,
/// and whether the take waited for its sync.
fn takes_after_equal_stamps(sees_c: bool) -> (u32, bool) {
    let p = Duration::from_secs(1);
    let stamp = 1_000_000;
    let lease = MemoryLease::new();
    let (writer, lag) = Lag::new(synced_within(Duration::from_secs(10)));
    writer.follow();
    let mut b = standby_reading(&lease, &lag);
    let t0 = Instant::now() + Duration::from_secs(3_600);
    write(&lease, "a@host:1", 1, stamp);
    assert!(matches!(
        b.tick(t0).expect("a look"),
        TickOutcome::Following { .. }
    ));
    writer.follow_take(take("a@host:1", stamp));
    writer.applied(t0 + p / 2);
    lease.lose();
    write(&lease, "c@host:3", 2, stamp);
    if sees_c {
        let seen = b.tick(t0 + p).expect("a look");
        assert!(matches!(seen, TickOutcome::Following { term: 2, .. }));
    }
    write(&lease, "", 2, stamp);
    let sight = t0 + 2 * p;
    for k in 0..10 {
        if let TickOutcome::Acquired { .. } = b.tick(sight + p * k).expect("a step") {
            return (k, b.took_unsynced());
        }
    }
    panic!("no take in ten periods");
}

/// A take read held between the frame's take and the release ends the
/// frame's count: c's release of a's stamp counts no frame of a's.
#[test]
fn a_take_read_held_since_the_frames_take_ends_its_count_for_a_release() {
    assert_eq!(takes_after_equal_stamps(true), (2, true));
}

/// The gap a release leaves, naming no holder: c's take of a's stamp, never
/// read held, lets a's frame count for c's release. A unique id per take
/// turns this around (#11642).
#[test]
fn an_unseen_take_of_an_equal_stamp_lets_another_holders_frame_count_until_11642() {
    assert_eq!(takes_after_equal_stamps(false), (0, false));
}

/// The term of the lease's record now, and the take it names.
fn take_of(lease: &MemoryLease) -> (u64, Take) {
    let record = lease.clone().read().expect("read").expect("a record");
    (record.term, take(&record.holder, record.acquired_at_micros))
}

/// The record's stamps moved an hour ahead.
fn ahead_an_hour(lease: &MemoryLease) {
    let mut backend = lease.clone();
    let record = backend.read().expect("read").expect("a record");
    let hour = 3_600_000_000;
    let ahead = LeaseRecord {
        acquired_at_micros: record.acquired_at_micros + hour,
        renewed_at_micros: record.renewed_at_micros + hour,
        ..record.clone()
    };
    backend.write(Some(&record), &ahead).expect("the write");
}

/// One cell: the renew periods from the standby's first sight of the
/// changed record to its take, and whether the take waited for its sync.
fn takes(held: LagHolds, event: Change) -> (u32, bool) {
    let p = Duration::from_secs(1);
    let lease = MemoryLease::new();
    let leader = |id: &str| {
        Elector::new(Box::new(lease.clone()), id, ElectionSettings::default())
            .expect("valid settings")
    };
    // z leads term 1 and leaves; a leads term 2.
    let t0 = Instant::now() + Duration::from_secs(3_600);
    let mut z = leader("z@host:9");
    z.lead_at(t0);
    let zs = take_of(&lease);
    assert!(z.release().expect("the release"));
    // z's clock ran an hour ahead: a seeds its stamp above z's, d never saw
    // either, so the reused term's two takes differ with the clock still.
    ahead_an_hour(&lease);
    let t1 = t0 + 10 * p;
    let mut a = leader("a@host:1");
    // A holder's release is taken at once, and the take leads at once.
    let took = a.tick(t1).expect("the take");
    assert_eq!(took, TickOutcome::Acquired { term: 2 });
    let first = take_of(&lease);
    let (writer, lag) = Lag::new(synced_within(Duration::from_secs(10)));
    let mut b = standby_reading(&lease, &lag);
    let looked = t1 + p / 10;
    assert!(matches!(
        b.tick(looked).expect("a look"),
        TickOutcome::Following { term: 2, .. }
    ));
    let word = t1 + p / 2;
    // The instant b first sees the record, the take it names and the take
    // before, and when the standby's frame of either came.
    let (sight, this, before, framed) = match event {
        Change::ReleaseNamingMe | Change::ReleaseNamingAnother => {
            assert!(a.names_a_successor());
            assert!(a.step_down(None, word).expect("the leave"));
            if matches!(event, Change::ReleaseNamingMe) {
                b.named_successor_under(2);
                (word, first, zs, looked)
            } else {
                // The election steps one renew period after another's name.
                b.named_under(2);
                (word + p, first, zs, looked)
            }
        }
        Change::ReleaseNamingNone => {
            assert!(a.release().expect("the release"));
            (word, first, zs, looked)
        }
        Change::ReleaseUnderHigherTerm => {
            assert!(a.step_down(Some(7), word).expect("the leave"));
            let (term, released) = take_of(&lease);
            assert_eq!(
                (term, released.stamp),
                (7, first.1.stamp),
                "the take's stamp"
            );
            (word, first, zs, looked)
        }
        Change::SilentExpiry => (looked, first, zs, looked),
        Change::CameAndWent => {
            // c takes, leads and leaves between two of b's looks.
            assert!(a.release().expect("the release"));
            let mut c = leader("c@host:3");
            let took = c.tick(word + p).expect("the take");
            assert_eq!(took, TickOutcome::Acquired { term: 3 });
            let cs = take_of(&lease);
            assert!(c.release().expect("the release"));
            (word + 2 * p + p / 10, cs, first, word + p)
        }
        Change::ReconnectToReacquired => {
            // a leaves and takes again; the standby's stream lands on the
            // second take, whose frame comes before its release.
            assert!(a.release().expect("the release"));
            let took = a.tick(word + p).expect("the take again");
            assert_eq!(took, TickOutcome::Acquired { term: 3 });
            let second = take_of(&lease);
            // b reads the second take held before its release.
            let seen = b.tick(word + p + p / 2).expect("a look");
            assert!(matches!(seen, TickOutcome::Following { term: 3, .. }));
            assert!(a.release().expect("the release"));
            (word + 2 * p + p / 10, second, first, word + p)
        }
        Change::RecordLost => {
            lease.lose();
            (word, first, zs, looked)
        }
        Change::ReusedTerm => {
            // d never saw term 2: once the record is lost it takes term 2
            // again under its own stamp, leads and leaves.
            let mut d = leader("d@host:4");
            assert!(!d.step_down(Some(1), t0).expect("no holder is known"));
            lease.lose();
            d.lead_at(word + 2 * p);
            let ds = take_of(&lease);
            assert_eq!(ds.0, first.0, "the term taken again");
            // b reads d's take held before its release.
            let seen = b.tick(word + 2 * p + p / 20).expect("a look");
            assert!(matches!(seen, TickOutcome::Following { term: 2, .. }));
            assert!(d.release().expect("the release"));
            (word + 2 * p + p / 10, ds, first, word + 2 * p)
        }
    };
    if !matches!(held, LagHolds::Off) {
        writer.follow();
    }
    match held {
        LagHolds::ThisHolder => writer.follow_take(this.1),
        LagHolds::EarlierHolder => writer.follow_take(before.1),
        LagHolds::Never | LagHolds::Off => {}
    }
    if matches!(held, LagHolds::ThisHolder | LagHolds::EarlierHolder) {
        writer.applied(framed);
    }
    let start = u32::from(matches!(event, Change::SilentExpiry));
    for k in start..10 {
        let tick = b.tick(sight + p * k).expect("a step");
        if matches!(tick, TickOutcome::Acquired { .. }) {
            return (k, b.took_unsynced());
        }
    }
    panic!("{held:?} x {event:?}: no take in ten periods");
}

#[test]
fn when_a_standby_takes_by_what_its_lag_holds_and_how_the_record_changed() {
    use Change::*;
    use LagHolds::*;
    // Synced with the take the record names, or replication off: the
    // usual time. Otherwise two renew periods more, but a named successor.
    let late = [(0, false), (2, true), (2, true), (0, false)];
    let cells = [
        (ReleaseNamingMe, [(0, false); 4]),
        (ReleaseNamingAnother, late),
        (ReleaseNamingNone, late),
        (ReleaseUnderHigherTerm, late),
        (SilentExpiry, [(3, false), (5, true), (5, true), (3, false)]),
        // c's take was never read held: its release counts for no take.
        (CameAndWent, [(2, true), (2, true), (2, true), (0, false)]),
        (RecordLost, [(3, false), (5, true), (5, true), (3, false)]),
        (ReconnectToReacquired, late),
        (ReusedTerm, late),
    ];
    let mut wrong = Vec::new();
    for (event, row) in cells {
        for (held, want) in [ThisHolder, EarlierHolder, Never, Off].into_iter().zip(row) {
            let got = takes(held, event);
            if got != want {
                wrong.push(format!("{held:?} x {event:?}: {got:?}, want {want:?}"));
            }
        }
    }
    assert!(wrong.is_empty(), "{wrong:#?}");
}

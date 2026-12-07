use std::{
    convert::Infallible,
    future::{self, Future},
    mem,
    sync::{
        atomic::{AtomicBool, AtomicUsize, Ordering::Relaxed},
        Arc,
    },
    time::{Duration, Instant},
};

use parking_lot::Mutex;
use smg_service_discovery::{DiscoveryConfig, FileDiscoveryConfig, Roles, RuntimeDiscoveryConfig};
use smg_worker::{
    common_proto::{kv_cache_event::Data, KvBlock, KvBlocksStored, KvCacheEvent, KvEventBatch},
    identity::{basic::Worker, builder::rank_url},
    kv_events::{
        port::{BatchFacts, BatchOutcome, KvEventSink, ResyncReason, SnapshotChunk},
        KvEventHost,
    },
};
use tokio::{
    sync::watch,
    time::{self, sleep, timeout},
};
use tonic::Status;
use tracing::{
    subscriber::{DefaultGuard, NoSubscriber},
    Dispatch,
};

use super::{
    super::{host::Host, Discovery, Started},
    EventSignals, Passed,
};
use crate::{
    document::operator::test_support::Logged,
    engine::view::{WireModes, WorkerId},
    service::{
        controller::{
            decision_slots::tests::{holder, preset},
            principal::Principal,
            replication::{
                election::{ElectionObservation, LeasePlace},
                tests::journaled_from,
            },
            workers::membership::{MembershipCalls, ReplicaMembershipWriter},
        },
        elector::{ElectionSettings, Elector},
        replication::{Event, Log},
    },
    store::{MemoryStore, Position, Registrant, WorkerFacts, WorkerRow},
    worker_host::{
        KvFeed, KvHost, Members, MembershipWriteOutcome, MembershipWriteRefused, MembershipWriter,
        Objects, Over, Precondition, Remover, RowRevision, DISCOVERY,
    },
};

const TERM: u64 = 3;
const STREAMS: &str = "grpc://10.0.0.1:9000";
const OTHER: &str = "grpc://10.0.0.2:9000";
const CALLED: &str = "grpc://10.0.0.3:9000";
const PLAIN: &str = "http://10.0.0.4:8000";
/// A data-parallel engine of two ranks.
const RANKED: &str = "grpc://10.0.0.5:9000";
/// The one model a case's rows serve.
const MODEL: &str = "served";
const WAIT: Duration = Duration::from_secs(5);
const POLL: Duration = Duration::from_millis(1);
/// The pause between a wake's two passes: the check interval's default. No
/// case's clock reaches it but one that moves a paused clock there.
const PAUSE: Duration = Duration::from_secs(30);
/// The check interval of a case's own provider ([`leading`]).
const INTERVAL: Duration = Duration::from_secs(1);
/// The workers one model's index holds at once: the worker host's own
/// ceiling of its KV tables.
const BOUND: usize = 1_024;

/// What another writer does ahead of a turn of the door: it is handed the
/// turn's number, from one.
type Ahead = Box<dyn FnMut(usize) + Send>;

/// What a case does behind a turn of the door that wrote a row: it is
/// handed the row's URL.
type Behind = Box<dyn FnMut(&str) + Send>;

/// The replica's door behind a count of the turns a pass asks of it. A case
/// sets what another writer does ahead of each ([`Ahead`]), and what it
/// does itself behind each that wrote a row ([`Behind`]).
struct Asked {
    door: ReplicaMembershipWriter,
    turns: AtomicUsize,
    ahead: Mutex<Option<Ahead>>,
    behind: Mutex<Option<Behind>>,
}

impl MembershipWriter for Asked {
    fn found(
        &self,
        maker: &Registrant,
        expect: Precondition,
        url: &str,
        state: &dyn Fn(Option<&WorkerFacts>) -> WorkerFacts,
    ) -> Result<MembershipWriteOutcome, MembershipWriteRefused> {
        let turn = self.turns.fetch_add(1, Relaxed) + 1;
        if let Some(ahead) = self.ahead.lock().as_mut() {
            ahead(turn);
        }
        let wrote = self.door.found(maker, expect, url, state);
        let laid = !matches!(wrote, Err(_) | Ok(MembershipWriteOutcome::Unmoved(_)));
        if let Some(behind) = self.behind.lock().as_mut().filter(|_| laid) {
            behind(url);
        }
        wrote
    }

    fn found_rows(
        &self,
        maker: &Registrant,
        expect: Precondition,
        built: &[Arc<dyn Worker>],
        over: Option<Over<'_>>,
    ) -> Result<Vec<MembershipWriteOutcome>, MembershipWriteRefused> {
        self.door.found_rows(maker, expect, built, over)
    }

    fn drained(
        &self,
        by: Remover<'_>,
        url: &str,
        seen: RowRevision,
    ) -> Result<MembershipWriteOutcome, MembershipWriteRefused> {
        self.door.drained(by, url, seen)
    }

    fn gone(
        &self,
        by: Remover<'_>,
        url: &str,
        seen: RowRevision,
    ) -> Result<MembershipWriteOutcome, MembershipWriteRefused> {
        self.door.gone(by, url, seen)
    }
}

/// What a case stands on: a leader's store in [`TERM`] with its log, the
/// holder of its worker objects, the replica's own door over both and the
/// signals' pass at that door.
struct Bed {
    store: Arc<MemoryStore>,
    objects: Arc<Objects<Members>>,
    log: Arc<Log>,
    door: Arc<Asked>,
    /// Whether the door leads [`TERM`]: a case turns it.
    leads: Arc<AtomicBool>,
    signals: EventSignals,
}

impl Bed {
    fn new() -> Self {
        let (store, log, _) = journaled_from(&LeasePlace::Process, 0);
        MemoryStore::set_term(store.as_ref(), TERM);
        let objects = holder(&store);
        let calls = MembershipCalls::based(
            Arc::clone(&store),
            Arc::clone(&log),
            0,
            Arc::clone(&objects),
        );
        let leads = Arc::new(AtomicBool::new(true));
        let leading = {
            let leads = Arc::clone(&leads);
            move || {
                if leads.load(Relaxed) {
                    Ok(TERM)
                } else {
                    Err(Status::failed_precondition("this replica does not lead"))
                }
            }
        };
        let door = Arc::new(Asked {
            door: ReplicaMembershipWriter::new(
                Arc::new(calls),
                Principal::replica("controller-a"),
                leading,
            ),
            turns: AtomicUsize::new(0),
            ahead: Mutex::new(None),
            behind: Mutex::new(None),
        });
        let signals = EventSignals::new(&objects, &store, Arc::<Asked>::clone(&door));
        Self {
            store,
            objects,
            log,
            door,
            leads,
            signals,
        }
    }

    /// Lays a row of one served model under `url` on `wire`, made by
    /// `maker`, at the holder: no door states its event signal, so it
    /// stands as the facts' default, off.
    fn lay(&self, url: &str, wire: WireModes, maker: Registrant) {
        let facts = WorkerFacts {
            key: url.to_owned(),
            engine: url.to_owned(),
            models: vec![MODEL.to_owned()],
            wire_modes: wire,
            ..WorkerFacts::default()
        };
        let laid = self.objects.upsert(&self.store, facts, maker);
        assert!(laid.is_some(), "the store takes the row under {url}");
    }

    /// Lays the two rows of a data-parallel engine of two ranks at
    /// `engine`, as [`Self::lay`] lays a row: each under its rank's own
    /// URL, on the gRPC wire, made by the discovery.
    fn lay_ranks(&self, engine: &str) {
        for rank in 0..2_u16 {
            let facts = WorkerFacts {
                key: rank_url(engine, usize::from(rank)),
                engine: engine.to_owned(),
                models: vec![MODEL.to_owned()],
                wire_modes: WireModes::GRPC,
                dp_rank: rank,
                dp_size: 2,
                ..WorkerFacts::default()
            };
            let laid = self.objects.upsert(&self.store, facts, discovery(engine));
            assert!(laid.is_some(), "the store takes rank {rank} of {engine}");
        }
    }

    /// Whether the registry lists the engine's rank 0 row's object ahead
    /// of its rank 1 row's: the order a pass meets the two rows in.
    fn lists_rank_0_first(&self, engine: &str) -> bool {
        let listed = self.objects.registry().get_all_with_ids();
        let place = |rank| {
            let url = rank_url(engine, rank);
            let place = listed.iter().position(|(_, worker)| worker.url() == url);
            place.expect("the rank's object is listed")
        };
        place(0) < place(1)
    }

    /// Engines of two ranks, laid until the registry lists one's rank 0
    /// row first and another's rank 1 row first: no case chooses the
    /// registry's order, and a pass must hold in both.
    fn engines_listed_both_ways(&self) -> Vec<String> {
        let mut engines = Vec::new();
        loop {
            let engine = format!("grpc://10.2.0.{}:9000", engines.len());
            self.lay_ranks(&engine);
            engines.push(engine);
            let first = |engine: &String| self.lists_rank_0_first(engine);
            if engines.iter().any(first) && !engines.iter().all(first) {
                return engines;
            }
            assert!(
                engines.len() < 64,
                "the registry lists every engine one way"
            );
        }
    }

    /// Whether the row of rank `rank` of the engine at `engine` asks for
    /// its engine's cache events.
    fn rank_asks(&self, engine: &str, rank: usize) -> bool {
        self.asks(&rank_url(engine, rank))
    }

    /// Another writer's patch of the row under `url`, in place: the label
    /// `tier` takes `value`.
    fn relabel(&self, url: &str, value: &str) {
        relabel(&self.objects, &self.store, url, value);
    }

    fn row(&self, url: &str) -> WorkerRow {
        self.objects.read_row_under(url).expect("the row stands")
    }

    /// Whether the row under `url` asks for its engine's cache events.
    fn asks(&self, url: &str) -> bool {
        self.row(url).facts.signals.events
    }

    /// How many turns the passes asked of the door.
    fn turns(&self) -> usize {
        self.door.turns.load(Relaxed)
    }

    /// The worker object that stands for the row under `url`.
    fn object(&self, url: &str) -> Arc<dyn Worker> {
        let registry = self.objects.registry();
        registry.get_by_url(url).expect("the row's object")
    }

    /// What a pass can move, counted: the turns asked of the door, the
    /// store's epoch, and the number of the last write in the leader's
    /// log, which a watcher and a standby are told each write of.
    fn counted(&self) -> (usize, u64, u64) {
        (self.turns(), self.store.epoch(), self.log.head().seq)
    }

    /// Sets what another writer does ahead of each turn of the door.
    fn ahead(&self, writer: impl FnMut(usize) + Send + 'static) {
        *self.door.ahead.lock() = Some(Box::new(writer));
    }

    /// Sets what the case does behind each turn of the door that wrote a
    /// row.
    fn behind(&self, case: impl FnMut(&str) + Send + 'static) {
        *self.door.behind.lock() = Some(Box::new(case));
    }

    /// Enters the preset `name` as generation `generation`, by the store's
    /// own entry.
    fn enter(&self, name: &str, generation: u64) {
        enter(&self.store, name, generation);
    }

    /// Hands `follower` each membership write the leader's log holds after
    /// `after`, as a standby's applier lays it. Returns the place of the
    /// last entry read.
    fn hand(&self, follower: &Follower, after: Position) -> Position {
        self.hand_each(follower, after, &mut |_| {})
    }

    /// [`Self::hand`], with `behind` run behind each write the follower
    /// took that states a row: it is handed the row.
    fn hand_each(
        &self,
        follower: &Follower,
        after: Position,
        behind: &mut dyn FnMut(&WorkerRow),
    ) -> Position {
        let mut at = after;
        let mut entries = Vec::new();
        loop {
            self.log
                .read(at, usize::MAX, &mut entries)
                .expect("the log holds the follower's place");
            if entries.is_empty() {
                return at;
            }
            for entry in entries.drain(..) {
                at = entry.at;
                if let Event::Member {
                    epoch, change, row, ..
                } = entry.event
                {
                    let row = row.map(Arc::unwrap_or_clone);
                    let stated = row.clone();
                    let took = follower
                        .objects
                        .follow_at(&follower.store, at, epoch, change, row);
                    assert!(took, "the follower takes the leader's write");
                    if let Some(stated) = &stated {
                        behind(stated);
                    }
                }
            }
        }
    }
}

/// A replica that follows the leader's log: its store, the holder of its
/// worker objects and the cache-event follow over them. No monitor says
/// whose loads are wanted here, so a worker whose row is not indexed gets
/// no stream. Under a controller, whose monitor wants every worker's loads,
/// such a worker's stream starts again with its load records alone.
struct Follower {
    store: Arc<MemoryStore>,
    objects: Arc<Objects<Members>>,
    feed: KvFeed<Members>,
}

impl Follower {
    fn new() -> Self {
        let store = Arc::new(MemoryStore::new());
        let objects = holder(&store);
        let feed = KvFeed::new(Arc::clone(&objects));
        Self {
            store,
            objects,
            feed,
        }
    }

    /// Whether the follow holds a stream of the worker at `url`.
    async fn streams(&self, url: &str) -> bool {
        self.feed.collector().slot_ids(url).await.0.is_some()
    }

    /// Runs the follow beside `case`, to the case's end.
    async fn following(&self, case: impl Future<Output = ()>) {
        let (stop, stopped) = watch::channel(false);
        let both = async {
            tokio::join!(biased; self.feed.run(stopped), async {
                case.await;
                stop.send_replace(true);
            });
        };
        timeout(WAIT, both).await.expect("the case ends in time");
    }
}

/// A replica's side of its workers' event streams, with no stream: the
/// host its cache-event follow hands a collector, over the replica's worker
/// objects. A case hands it what an engine answers a stream's start with
/// ([`Self::snapshot`]).
struct Streams {
    objects: Arc<Objects<Members>>,
    host: KvHost<Members>,
}

impl Streams {
    fn over(objects: &Arc<Objects<Members>>) -> Self {
        Self {
            objects: Arc::clone(objects),
            host: KvHost::new(Arc::clone(objects)),
        }
    }

    /// The engine at `engine` answers the start of its events stream,
    /// which its rank 0 row's object opens: the snapshot's start, then one
    /// chunk a rank of one stored block each, as a collector hands them.
    /// Returns what the replica's sink made of rank 0's chunk and of rank
    /// 1's.
    fn snapshot(&self, engine: &str) -> [BatchOutcome; 2] {
        let lowest = self.objects.registry().get_by_url(&rank_url(engine, 0));
        let lowest = lowest.expect("the rank 0 row's object");
        let ticket = self.host.enroll(&lowest, MODEL);
        let opened = self.host.open(ticket, &lowest, MODEL);
        let (sink, row) = opened.expect("the rank 0 row's feed");
        sink.resync(row, None, ResyncReason::Snapshot);
        [0, 1].map(|rank| sink.admit(row, rank, chunk(), &stored(rank)))
    }

    /// The blocks the replica's index holds of the row `row` at `rank`.
    fn blocks(&self, row: WorkerId, rank: u16) -> usize {
        let tables = self.objects.kv_tables().expect("the holder's tables");
        tables.indexed_blocks(row, rank)
    }
}

/// The engine whose events stream starts where `row` is laid: `row` stands
/// at rank 0 of a data-parallel engine and holds the signal.
fn starts(row: &WorkerRow) -> Option<&str> {
    let facts = &row.facts;
    let starts = facts.dp_size > 1 && facts.dp_rank == 0 && facts.signals.events;
    starts.then_some(facts.engine.as_str())
}

/// The header of one chunk of a snapshot, as a collector reads it.
fn chunk() -> BatchFacts {
    BatchFacts {
        sequence: 1,
        snapshot: Some(SnapshotChunk::default()),
        ..BatchFacts::default()
    }
}

/// One stored block of `rank`, alone in its batch.
fn stored(rank: u16) -> KvEventBatch {
    let block = KvBlock {
        block_hash: i64::from(rank) + 1,
        token_ids: vec![7, u32::from(rank) + 1],
        block_size: 16,
        ..KvBlock::default()
    };
    let stored = KvBlocksStored {
        blocks: vec![block],
        ..KvBlocksStored::default()
    };
    KvEventBatch {
        events: vec![KvCacheEvent {
            data: Some(Data::Stored(stored)),
            ..KvCacheEvent::default()
        }],
        ..KvEventBatch::default()
    }
}

fn enter(store: &MemoryStore, name: &str, generation: u64) {
    store
        .apply(preset(name, generation))
        .expect("the generation enters");
}

fn relabel(objects: &Objects<Members>, store: &MemoryStore, url: &str, value: &str) {
    let standing = objects.read_row_under(url).expect("the row stands");
    let mut facts = standing.facts;
    facts.labels.insert("tier".to_owned(), value.to_owned());
    let patched = objects.upsert(store, facts, standing.maker);
    assert!(patched.is_some(), "the store takes the patch");
}

/// The provider `discovery` as the maker of the row under `url`.
fn discovery(url: &str) -> Registrant {
    Registrant::provider(DISCOVERY, url).expect("a provider's key")
}

/// What a pass that moved `moved` rows and skipped none counts.
fn moved(moved: usize) -> Passed {
    Passed {
        moved,
        ..Passed::default()
    }
}

/// Polls `running` `times` times: it ends at none of them.
async fn polled(mut running: impl Future<Output = Infallible> + Unpin, times: usize) {
    for _ in 0..times {
        tokio::select! {
            biased;
            never = &mut running => match never {},
            () = future::ready(()) => {}
        }
    }
}

/// Polls `serving`, a discovery's task, `times` times: it ends at none of
/// them.
async fn served(mut serving: impl Future<Output = ()> + Unpin, times: usize) {
    for _ in 0..times {
        tokio::select! {
            biased;
            () = &mut serving => panic!("the task ended"),
            () = future::ready(()) => {}
        }
    }
}

/// The lines this thread says while it stands, by a subscriber of the
/// case's own. A second dispatcher stays registered beside it: with one
/// alone a line is on or off by the thread that reaches it first, and a
/// case beside this one reaches it under none.
struct Lines {
    written: Logged,
    _beside: Dispatch,
    _kept: DefaultGuard,
}

impl Lines {
    fn kept() -> Self {
        let written = Logged::default();
        let writer = written.clone();
        let subscriber = tracing_subscriber::fmt()
            .with_ansi(false)
            .with_writer(move || writer.clone())
            .finish();
        Self {
            written,
            _beside: Dispatch::new(NoSubscriber::default()),
            _kept: tracing::subscriber::set_default(subscriber),
        }
    }

    /// The lines the passes said since the last read.
    fn passes(&self) -> Vec<String> {
        let said = mem::take(&mut *self.written.0.lock());
        let said = String::from_utf8(said).expect("a line is text");
        said.lines()
            .filter(|line| line.contains("state their cache-event signal again"))
            .map(str::to_owned)
            .collect()
    }
}

/// A discovery's task under a lead of its own, over the bed's rows: a file
/// source that is never read, with a check interval of [`INTERVAL`], and
/// the signals' passes at the bed's door beside the watch `told`. The
/// elector is handed back: its fence reads the lead until a case leaves it.
fn leading(bed: &Bed, told: watch::Receiver<u64>) -> (Discovery, Elector) {
    let lease = ElectionSettings {
        duration: Duration::from_secs(60),
        renew_deadline: Duration::from_secs(30),
        ..ElectionSettings::default()
    };
    let mut elector = Elector::alone("controller", lease).expect("a candidate");
    elector.tick(Instant::now()).expect("the lead");
    let source = DiscoveryConfig::File(FileDiscoveryConfig {
        path: "unread.json".into(),
        check_interval_secs: INTERVAL.as_secs(),
    });
    let settings = RuntimeDiscoveryConfig::from_config(&source, Some(Roles::Regular));
    let signals = EventSignals::new(&bed.objects, &bed.store, Arc::<Asked>::clone(&bed.door));
    let task = Discovery {
        settings: settings.expect("a file source"),
        host: Arc::new(Host::new(Arc::clone(bed.objects.registry()), None)),
        fence: elector.fence(),
        _jobs: None,
        signals: Some((signals, told)),
    };
    (task, elector)
}

/// A provider's start: its task ends at no word.
async fn started() -> Started {
    #[expect(
        clippy::disallowed_methods,
        reason = "the runner holds the handle of the case's provider"
    )]
    let provider = tokio::spawn(future::pending::<()>());
    Ok(provider)
}

/// An apply that turns the index on: a pass turns the word of each row a
/// discovery made, in one write of the row in place, under the row's own
/// maker. The row keeps its id and its life, and steps one revision. A
/// follower that is handed the leader's log lays the row's object again
/// in place, and its follow opens the worker's stream. A pass that finds
/// each word as the spec asks it takes no turn of the door and writes
/// nothing.
#[tokio::test]
async fn an_apply_that_reads_the_index_turns_each_found_rows_word() {
    let bed = Bed::new();
    let follower = Follower::new();
    for url in [STREAMS, OTHER] {
        bed.lay(url, WireModes::GRPC, discovery(url));
    }
    let first = bed.row(STREAMS);
    assert!(!first.facts.signals.events);
    let place = bed.log.first().expect("the log is its store's history");
    let place = bed.hand(&follower, place);
    let object = follower.objects.object(first.id).expect("its object");

    // The spec a store starts with reads no index: no turn, no write.
    let written = bed.store.epoch();
    assert_eq!(bed.signals.pass().await, Ok(moved(0)));
    assert_eq!((bed.turns(), bed.store.epoch()), (0, written));

    bed.enter("cache_aware", 1);
    assert_eq!(bed.signals.pass().await, Ok(moved(2)));
    assert_eq!(bed.turns(), 2);
    let asking = bed.row(STREAMS);
    assert!(asking.facts.signals.events && bed.asks(OTHER));
    assert_eq!(
        (asking.id, asking.facts.incarnation, &asking.maker),
        (first.id, first.facts.incarnation, &first.maker)
    );
    assert_eq!(asking.revision, first.revision + 1);

    follower
        .following(async {
            assert!(
                !follower.streams(STREAMS).await,
                "no stream of an unasked row"
            );
            bed.hand(&follower, place);
            let laid = follower.objects.row_of(&object).expect("the object's row");
            assert!(
                laid.facts.signals.events,
                "the object is laid again, in place"
            );
            while !follower.streams(STREAMS).await {
                sleep(POLL).await;
            }
        })
        .await;

    // Each word stands: the next pass takes no turn and writes nothing.
    let written = bed.store.epoch();
    assert_eq!(bed.signals.pass().await, Ok(moved(0)));
    assert_eq!((bed.turns(), bed.store.epoch()), (2, written));
}

/// An apply that turns the index off: a pass turns the word back, and a
/// follower's stream of the worker ends behind the leader's write.
#[tokio::test]
async fn an_apply_that_reads_no_index_turns_the_word_back_and_the_stream_ends() {
    let bed = Bed::new();
    let follower = Follower::new();
    bed.lay(STREAMS, WireModes::GRPC, discovery(STREAMS));
    bed.enter("cache_aware", 1);
    assert_eq!(bed.signals.pass().await, Ok(moved(1)));
    let place = bed.log.first().expect("the log is its store's history");

    follower
        .following(async {
            let place = bed.hand(&follower, place);
            while !follower.streams(STREAMS).await {
                sleep(POLL).await;
            }

            bed.enter("least_load", 2);
            assert_eq!(bed.signals.pass().await, Ok(moved(1)));
            assert!(!bed.asks(STREAMS));
            bed.hand(&follower, place);
            while follower.feed.collector().slot_ids(STREAMS).await != (None, None) {
                sleep(POLL).await;
            }
        })
        .await;
}

/// A control call's row states its own signal, and a worker on another
/// wire streams none: under a spec that reads the index a pass takes no
/// turn of the door for either, and both stand as they were.
#[tokio::test]
async fn a_control_calls_row_and_a_row_on_another_wire_take_no_turn() {
    let bed = Bed::new();
    bed.lay(CALLED, WireModes::GRPC, Registrant::Control);
    bed.lay(PLAIN, WireModes::HTTP, discovery(PLAIN));
    bed.enter("cache_aware", 1);
    let written = bed.store.epoch();

    assert_eq!(bed.signals.pass().await, Ok(moved(0)));
    assert_eq!((bed.turns(), bed.store.epoch()), (0, written));
    assert!(!bed.asks(CALLED) && !bed.asks(PLAIN));
}

/// A draining row leaves: a pass takes no turn of the door for it, and
/// its word stands.
#[tokio::test]
async fn a_draining_row_is_left() {
    let bed = Bed::new();
    bed.lay(STREAMS, WireModes::GRPC, discovery(STREAMS));
    let leaving = bed.row(STREAMS);
    let seen = RowRevision {
        row: leaving.id,
        revision: leaving.revision,
    };
    bed.door
        .drained(Remover::Provider(DISCOVERY), STREAMS, seen)
        .expect("the drain");
    bed.enter("cache_aware", 1);
    let written = bed.store.epoch();

    assert_eq!(bed.signals.pass().await, Ok(moved(0)));
    assert_eq!((bed.turns(), bed.store.epoch()), (0, written));
    assert!(!bed.asks(STREAMS));
}

/// The passes of a term. The first runs where the task starts, and
/// settles a spec that entered before it. A spec that enters with no word
/// of the document door asks none. A generation told while a pass runs
/// asks one more behind it, and the words that stand are the last
/// generation's.
#[tokio::test]
async fn a_generation_told_during_a_pass_asks_one_more_pass() {
    let bed = Bed::new();
    for url in [STREAMS, OTHER] {
        bed.lay(url, WireModes::GRPC, discovery(url));
    }
    bed.enter("cache_aware", 1);
    let (entered, told) = watch::channel(1_u64);
    let running = bed.signals.run(told, PAUSE);
    tokio::pin!(running);

    // The task's first pass: the spec entered ahead of it.
    polled(&mut running, 8).await;
    assert!(
        bed.asks(STREAMS) && bed.asks(OTHER),
        "the term's first pass"
    );
    assert_eq!(bed.turns(), 2);

    // A spec that enters with no word of the door: no pass.
    bed.enter("least_load", 2);
    polled(&mut running, 8).await;
    assert!(bed.asks(STREAMS) && bed.asks(OTHER), "a pass with no word");

    // The door tells that generation, and the next enters and is told
    // ahead of the pass's second turn.
    entered.send(2).expect("the task holds the watch");
    let store = Arc::clone(&bed.store);
    bed.ahead(move |turn| {
        if turn == 4 {
            enter(&store, "cache_aware", 3);
            entered.send(3).expect("the task holds the watch");
        }
    });
    polled(&mut running, 16).await;
    // The pass under generation 2 turned one word off before generation 3
    // entered, and the pass behind it turned that word on again.
    assert!(
        bed.asks(STREAMS) && bed.asks(OTHER),
        "the last generation's"
    );
    assert_eq!(bed.turns(), 5);
}

/// A lead lost in a pass ends it at that row, with the door's reason, and
/// the rows behind it keep their word. The next lead's first pass settles
/// them.
#[tokio::test]
async fn a_lead_lost_in_a_pass_ends_it_and_the_next_lead_settles_the_rest() {
    let bed = Bed::new();
    for url in [STREAMS, OTHER] {
        bed.lay(url, WireModes::GRPC, discovery(url));
    }
    bed.enter("cache_aware", 1);
    let leads = Arc::clone(&bed.leads);
    bed.ahead(move |turn| leads.store(turn < 2, Relaxed));

    let ended = bed.signals.pass().await;
    assert!(
        matches!(&ended, Err(why) if why.contains("does not lead")),
        "{ended:?}"
    );
    assert_eq!(bed.turns(), 2);
    assert!(bed.asks(STREAMS) != bed.asks(OTHER), "one row was written");

    let leads = Arc::clone(&bed.leads);
    bed.ahead(move |_| leads.store(true, Relaxed));
    bed.leads.store(true, Relaxed);
    let (_entered, told) = watch::channel(1_u64);
    let running = bed.signals.run(told, PAUSE);
    tokio::pin!(running);
    polled(&mut running, 8).await;
    assert!(bed.asks(STREAMS) && bed.asks(OTHER));
    assert_eq!(bed.turns(), 3);
}

/// A pass states the facts that stand on the row, and reads nothing of the
/// row's source again: a row patched in place since its registration
/// keeps the patch, and its word alone moves.
#[tokio::test]
async fn a_row_patched_since_its_registration_keeps_the_patch() {
    let bed = Bed::new();
    bed.lay(STREAMS, WireModes::GRPC, discovery(STREAMS));
    bed.relabel(STREAMS, "gold");
    let patched = bed.row(STREAMS);
    bed.enter("cache_aware", 1);

    assert_eq!(bed.signals.pass().await, Ok(moved(1)));
    let asking = bed.row(STREAMS);
    let mut expected = patched.facts.clone();
    expected.signals.events = true;
    assert_eq!(asking.facts, expected);
    assert_eq!(
        asking.facts.labels.get("tier").map(String::as_str),
        Some("gold")
    );
    assert_eq!(
        (asking.id, asking.revision),
        (patched.id, patched.revision + 1)
    );
}

/// A row another writer moved between a pass's read and the door's turn
/// is read and asked once more: it takes the word, and keeps what that
/// writer laid. A row moved under both asks is left to the next pass, and
/// the pass counts it.
#[tokio::test]
async fn a_row_another_writer_moved_under_the_pass_is_asked_once_more() {
    let bed = Bed::new();
    bed.lay(STREAMS, WireModes::GRPC, discovery(STREAMS));
    bed.enter("cache_aware", 1);
    let (objects, store) = (Arc::clone(&bed.objects), Arc::clone(&bed.store));
    bed.ahead(move |turn| {
        if turn == 1 {
            relabel(&objects, &store, STREAMS, "gold");
        }
    });

    assert_eq!(bed.signals.pass().await, Ok(moved(1)));
    assert_eq!(bed.turns(), 2);
    let asking = bed.row(STREAMS);
    assert!(asking.facts.signals.events);
    assert_eq!(
        asking.facts.labels.get("tier").map(String::as_str),
        Some("gold")
    );

    // Moved under both asks: two turns and no more, and the word stands.
    bed.enter("least_load", 2);
    let (objects, store) = (Arc::clone(&bed.objects), Arc::clone(&bed.store));
    bed.ahead(move |turn| relabel(&objects, &store, STREAMS, &format!("turn-{turn}")));
    let left = Passed {
        moving: 1,
        ..Passed::default()
    };
    assert_eq!(bed.signals.pass().await, Ok(left));
    assert_eq!(bed.turns(), 4);
    assert!(bed.asks(STREAMS), "the next pass states it");
}

/// A pass over as many found rows as one model's index holds workers
/// ([`BOUND`]), counted. Where no word moves it asks the door no turn, and
/// neither the store nor the leader's log is written. Where every word
/// moves it asks one turn a row, and each turn is one write of the store,
/// one write of the log and one object laid again in its place.
#[tokio::test]
async fn a_pass_at_the_indexs_bound_asks_one_turn_and_one_write_a_moved_word() {
    let bed = Bed::new();
    let urls: Vec<_> = (0..BOUND)
        .map(|row| format!("grpc://10.1.{}.{}:9000", row / 256, row % 256))
        .collect();
    for url in &urls {
        bed.lay(url, WireModes::GRPC, discovery(url));
    }
    let standing: Vec<_> = urls.iter().map(|url| bed.object(url)).collect();

    // The spec a store starts with reads no index: no word moves.
    let before = bed.counted();
    assert_eq!(bed.signals.pass().await, Ok(moved(0)));
    assert_eq!(bed.counted(), before);

    bed.enter("cache_aware", 1);
    let (turns, epoch, logged) = bed.counted();
    assert_eq!(bed.signals.pass().await, Ok(moved(BOUND)));
    let rows = u64::try_from(BOUND).expect("a count of rows");
    assert_eq!(bed.counted(), (turns + BOUND, epoch + rows, logged + rows));
    let laid_again = urls
        .iter()
        .zip(&standing)
        .filter(|(url, before)| !Arc::ptr_eq(&bed.object(url), before))
        .count();
    assert_eq!(laid_again, BOUND);
}

/// A data-parallel engine stands as one row a rank, and the object of its
/// rank 0 row alone opens its events stream. An apply that turns the index
/// on: a pass writes each engine's row above rank 0 ahead of its rank 0
/// row, whichever the registry lists first. So where an engine answers its
/// stream's start with a snapshot, the higher rank's row holds its lane:
/// its chunk is taken and its block stands in the index, on the leader and
/// on a follower that lays the leader's log. An apply that turns the index
/// off: a pass writes each engine's rank 0 row first.
#[tokio::test]
async fn an_engines_rank_0_row_takes_the_signal_last_and_loses_it_first() {
    let bed = Bed::new();
    let follower = Follower::new();
    let engines = bed.engines_listed_both_ways();
    let place = bed.log.first().expect("the log is its store's history");
    let place = bed.hand(&follower, place);
    let taken = vec![[BatchOutcome::Applied; 2]; engines.len()];
    let upper = |engine: &String| bed.row(&rank_url(engine, 1)).id;

    // An engine answers where its rank 0 row is written with the signal.
    bed.enter("cache_aware", 1);
    let leader = Arc::new(Streams::over(&bed.objects));
    let written = Arc::new(Mutex::new(Vec::new()));
    let answered = Arc::new(Mutex::new(Vec::new()));
    bed.behind({
        let leader = Arc::clone(&leader);
        let (written, answered) = (Arc::clone(&written), Arc::clone(&answered));
        move |url| {
            written.lock().push(url.to_owned());
            let row = leader.objects.read_row_under(url).expect("the row");
            if let Some(engine) = starts(&row) {
                answered.lock().push(leader.snapshot(engine));
            }
        }
    });
    assert_eq!(bed.signals.pass().await, Ok(moved(2 * engines.len())));
    assert_eq!(*answered.lock(), taken, "the leader's lanes");
    let order = mem::take(&mut *written.lock());
    for engine in &engines {
        let at = |rank| order.iter().position(|url| *url == rank_url(engine, rank));
        let (lower, higher) = (at(0).expect("written"), at(1).expect("written"));
        assert!(higher < lower, "rank 1 of {engine} takes the signal first");
        assert_eq!(leader.blocks(upper(engine), 1), 1, "{engine} on the leader");
    }

    // A follower lays the leader's log, and each engine answers it there.
    let streams = Streams::over(&follower.objects);
    let mut answered = Vec::new();
    bed.hand_each(&follower, place, &mut |row| {
        if let Some(engine) = starts(row) {
            answered.push(streams.snapshot(engine));
        }
    });
    assert_eq!(answered, taken, "the follower's lanes");
    for engine in &engines {
        assert_eq!(streams.blocks(upper(engine), 1), 1, "{engine} followed");
    }

    bed.enter("least_load", 2);
    assert_eq!(bed.signals.pass().await, Ok(moved(2 * engines.len())));
    let order = mem::take(&mut *written.lock());
    for engine in &engines {
        let at = |rank| order.iter().position(|url| *url == rank_url(engine, rank));
        let (lower, higher) = (at(0).expect("written"), at(1).expect("written"));
        assert!(lower < higher, "rank 0 of {engine} loses the signal first");
    }
}

/// A pass that ends between the two rows of an engine leaves its rank 0
/// row without the signal, whichever way the signal turns: no events
/// stream of the engine stands between that pass and the next. The next
/// lead's pass writes the row that is left.
#[tokio::test]
async fn a_pass_that_ends_between_an_engines_rows_leaves_rank_0_without_the_signal() {
    let bed = Bed::new();
    bed.lay_ranks(RANKED);
    let lost = |ended: Result<Passed, String>| {
        assert!(
            matches!(&ended, Err(why) if why.contains("does not lead")),
            "{ended:?}"
        );
    };

    // The lead is lost ahead of the pass's second turn.
    bed.enter("cache_aware", 1);
    let leads = Arc::clone(&bed.leads);
    bed.ahead(move |turn| leads.store(turn != 2, Relaxed));
    lost(bed.signals.pass().await);
    assert!(
        bed.rank_asks(RANKED, 1) && !bed.rank_asks(RANKED, 0),
        "rank 1 alone took the signal"
    );
    assert_eq!(bed.signals.pass().await, Ok(moved(1)));
    assert!(bed.rank_asks(RANKED, 0));

    bed.enter("least_load", 2);
    let leads = Arc::clone(&bed.leads);
    bed.ahead(move |turn| leads.store(turn != 5, Relaxed));
    lost(bed.signals.pass().await);
    assert!(
        !bed.rank_asks(RANKED, 0) && bed.rank_asks(RANKED, 1),
        "rank 0 alone lost the signal"
    );
    assert_eq!(bed.signals.pass().await, Ok(moved(1)));
    assert!(!bed.rank_asks(RANKED, 1));
    assert_eq!(bed.turns(), 6);
}

/// A rank 0 row takes the signal only behind every row of its engine that
/// takes it. Where another writer moves the higher rank's row under both
/// asks of a pass, the pass holds the rank 0 row back: it asks the door no
/// turn for it, and counts it. The next pass writes both. The other way, a
/// row above rank 0 loses the signal only behind its engine's rank 0 row.
#[tokio::test]
async fn a_row_is_held_back_while_a_row_of_its_engine_waits_for_its_write() {
    let bed = Bed::new();
    bed.lay_ranks(RANKED);
    let (lower, upper) = (rank_url(RANKED, 0), rank_url(RANKED, 1));
    let waits = Passed {
        moving: 1,
        held: 1,
        ..Passed::default()
    };
    // Another writer's patch of the row under `url`, ahead of each turn.
    let moving = |url: &str| {
        let (objects, store) = (Arc::clone(&bed.objects), Arc::clone(&bed.store));
        let url = url.to_owned();
        move |turn: usize| relabel(&objects, &store, &url, &format!("turn-{turn}"))
    };

    bed.enter("cache_aware", 1);
    bed.ahead(moving(&upper));
    assert_eq!(bed.signals.pass().await, Ok(waits));
    assert_eq!(bed.turns(), 2, "no turn for the rank 0 row");
    assert!(!bed.asks(&lower) && !bed.asks(&upper));

    bed.ahead(|_| {});
    assert_eq!(bed.signals.pass().await, Ok(moved(2)));
    assert!(bed.asks(&lower) && bed.asks(&upper));

    bed.enter("least_load", 2);
    bed.ahead(moving(&lower));
    assert_eq!(bed.signals.pass().await, Ok(waits));
    assert_eq!(bed.turns(), 6, "no turn for the rank 1 row");
    assert!(bed.asks(&lower) && bed.asks(&upper));
}

/// The discovery's task polls the rows' passes beside its provider, for as
/// long as the replica leads under a term: one pass runs while the
/// provider starts, and one behind a generation told while the provider
/// runs.
#[tokio::test]
async fn a_term_passes_while_its_provider_starts_and_while_it_runs() {
    let bed = Bed::new();
    bed.lay(STREAMS, WireModes::GRPC, discovery(STREAMS));
    bed.enter("cache_aware", 1);
    let (entered, told) = watch::channel(1_u64);
    let (task, _elector) = leading(&bed, told);
    let (standing, _) = watch::channel(ElectionObservation::default());
    let (stop, _) = watch::channel(false);
    // The provider's start waits for the case's word.
    let (go, gone) = watch::channel(false);
    let start = || {
        let mut gone = gone.clone();
        async move {
            let _ = gone.wait_for(|go| *go).await;
            started().await
        }
    };
    let serve = task.run_with(standing.subscribe(), stop.subscribe(), start);
    let case = async {
        // The term's first pass, while its provider starts.
        while !bed.asks(STREAMS) {
            sleep(POLL).await;
        }
        go.send_replace(true);
        // A generation the door tells, while the provider runs.
        bed.enter("least_load", 2);
        entered.send(2).expect("the task holds the watch");
        while bed.asks(STREAMS) {
            sleep(POLL).await;
        }
        stop.send_replace(true);
    };
    let both = async { tokio::join!(serve, case) };
    timeout(WAIT, both).await.expect("the case ends in time");
}

/// A wake passes twice. The first pass leaves an engine's two rows: another
/// writer moves the higher rank's row under both asks, and the rank 0 row is
/// held back. Its line says one more pass follows. No pass runs ahead of the
/// check interval. At the interval the second pass writes both rows, and its
/// line says none follows. None does: at two intervals a row whose signal a
/// spec moved with no word of the document door keeps it.
#[tokio::test(start_paused = true)]
async fn a_row_a_pass_left_is_written_one_check_interval_later_and_no_pass_follows() {
    let lines = Lines::kept();
    let bed = Bed::new();
    bed.lay_ranks(RANKED);
    let (lower, upper) = (rank_url(RANKED, 0), rank_url(RANKED, 1));
    bed.enter("cache_aware", 1);
    // Another writer's patch of the higher rank's row, ahead of both asks
    // of the first pass.
    let (objects, store) = (Arc::clone(&bed.objects), Arc::clone(&bed.store));
    let patched = upper.clone();
    bed.ahead(move |turn| {
        if turn <= 2 {
            relabel(&objects, &store, &patched, &format!("turn-{turn}"));
        }
    });
    let (_entered, told) = watch::channel(1_u64);
    let running = bed.signals.run(told, PAUSE);
    tokio::pin!(running);

    polled(&mut running, 8).await;
    assert_eq!(
        bed.turns(),
        2,
        "two asks for the moved row, none for rank 0"
    );
    assert!(!bed.asks(&lower) && !bed.asks(&upper), "both rows are left");
    let said = lines.passes();
    let [first] = said.as_slice() else {
        panic!("one line of the first pass: {said:?}");
    };
    for word in ["moving=1", "held=1", "once_more=true"] {
        assert!(first.contains(word), "{word} in {first}");
    }

    time::advance(PAUSE - POLL).await;
    polled(&mut running, 8).await;
    assert_eq!(bed.turns(), 2, "no pass ahead of the interval");

    time::advance(POLL).await;
    polled(&mut running, 8).await;
    assert!(bed.asks(&lower) && bed.asks(&upper), "the second pass");
    assert_eq!(bed.turns(), 4);
    let said = lines.passes();
    let [second] = said.as_slice() else {
        panic!("one line of the second pass: {said:?}");
    };
    for word in ["moved=2", "held=0", "once_more=false"] {
        assert!(second.contains(word), "{word} in {second}");
    }

    // A spec that moves the signal with no word of the door: no third pass.
    bed.enter("least_load", 2);
    for _ in 0..2 {
        time::advance(PAUSE).await;
        polled(&mut running, 8).await;
    }
    assert!(
        bed.asks(&lower) && bed.asks(&upper),
        "no pass at two intervals"
    );
    assert_eq!(bed.turns(), 4);
}

/// A generation told during a wake's wait takes the second pass's place: it
/// passes at once, as a wake of its own, and the wait it took over ends with
/// no pass. Its own second pass comes one interval behind its first.
#[tokio::test(start_paused = true)]
async fn a_generation_told_in_the_wait_passes_at_once_and_once_more_behind_it() {
    let bed = Bed::new();
    bed.lay(STREAMS, WireModes::GRPC, discovery(STREAMS));
    bed.enter("cache_aware", 1);
    let (entered, told) = watch::channel(1_u64);
    let running = bed.signals.run(told, PAUSE);
    tokio::pin!(running);
    polled(&mut running, 8).await;
    assert_eq!(
        (bed.asks(STREAMS), bed.turns()),
        (true, 1),
        "the first pass"
    );

    // One millisecond short of the interval, the door tells a generation.
    time::advance(PAUSE - POLL).await;
    bed.enter("least_load", 2);
    entered.send(2).expect("the task holds the watch");
    polled(&mut running, 8).await;
    assert_eq!((bed.asks(STREAMS), bed.turns()), (false, 2), "at once");

    // The first wake's interval ends. A spec that entered with no word of
    // the door moved the signal, and no pass reads it.
    bed.enter("cache_aware", 3);
    time::advance(POLL).await;
    polled(&mut running, 8).await;
    assert_eq!((bed.asks(STREAMS), bed.turns()), (false, 2), "no pass");

    // One interval behind the generation's first pass.
    time::advance(PAUSE - POLL - POLL).await;
    polled(&mut running, 8).await;
    assert_eq!((bed.asks(STREAMS), bed.turns()), (false, 2), "not yet");
    time::advance(POLL).await;
    polled(&mut running, 8).await;
    assert_eq!((bed.asks(STREAMS), bed.turns()), (true, 3), "its second");
}

/// A second pass that finds each signal as the spec asks it takes no turn
/// of the door, writes neither the store nor the leader's log, and says no
/// line. Neither does a first pass that finds the same.
#[tokio::test(start_paused = true)]
async fn a_second_pass_that_finds_each_signal_standing_asks_nothing_and_says_no_line() {
    let lines = Lines::kept();
    let bed = Bed::new();
    for url in [STREAMS, OTHER] {
        bed.lay(url, WireModes::GRPC, discovery(url));
    }
    bed.enter("cache_aware", 1);
    let (entered, told) = watch::channel(1_u64);
    let running = bed.signals.run(told, PAUSE);
    tokio::pin!(running);
    polled(&mut running, 8).await;
    assert_eq!(lines.passes().len(), 1, "the first pass wrote two rows");
    let written = bed.counted();
    assert_eq!(written.0, 2);

    time::advance(PAUSE).await;
    polled(&mut running, 8).await;
    assert_eq!(bed.counted(), written, "the second pass");

    // A generation that moves no signal: two passes, and nothing of either.
    bed.enter("cache_aware", 2);
    let entered_at = bed.counted();
    entered.send(2).expect("the task holds the watch");
    polled(&mut running, 8).await;
    time::advance(PAUSE).await;
    polled(&mut running, 8).await;
    assert_eq!(bed.counted(), entered_at, "a wake that moves no signal");
    assert_eq!(lines.passes(), Vec::<String>::new());
}

/// A row the first pass did not read: a registration whose turn stood
/// astride the generation's entry states the earlier generation's signal,
/// and its object is laid behind the pass's listing. That pass found no
/// signal to move and counted nothing. The wake's second pass reads the row
/// and writes it all the same.
#[tokio::test(start_paused = true)]
async fn a_row_the_first_pass_did_not_read_is_written_by_the_second() {
    let bed = Bed::new();
    bed.enter("cache_aware", 1);
    let (_entered, told) = watch::channel(1_u64);
    let running = bed.signals.run(told, PAUSE);
    tokio::pin!(running);
    polled(&mut running, 8).await;

    // Laid at the holder behind the first pass, with the signal off.
    bed.lay(STREAMS, WireModes::GRPC, discovery(STREAMS));
    time::advance(PAUSE - POLL).await;
    polled(&mut running, 8).await;
    assert_eq!((bed.asks(STREAMS), bed.turns()), (false, 0));

    time::advance(POLL).await;
    polled(&mut running, 8).await;
    assert_eq!((bed.asks(STREAMS), bed.turns()), (true, 1));
}

/// The discovery's task hands the passes its provider's check interval. A
/// row laid behind the term's first pass with the earlier signal is a row
/// that pass did not read. With no generation told, the term's second pass
/// writes it one check interval behind the first, and not before.
#[tokio::test(start_paused = true)]
async fn a_term_passes_once_more_its_check_interval_behind_a_pass() {
    let bed = Bed::new();
    bed.lay(STREAMS, WireModes::GRPC, discovery(STREAMS));
    bed.enter("cache_aware", 1);
    let (_entered, told) = watch::channel(1_u64);
    let (task, _elector) = leading(&bed, told);
    let (standing, _) = watch::channel(ElectionObservation::default());
    let (stop, _) = watch::channel(false);
    let serve = task.run_with(standing.subscribe(), stop.subscribe(), started);
    tokio::pin!(serve);

    served(&mut serve, 16).await;
    assert_eq!(
        (bed.asks(STREAMS), bed.turns()),
        (true, 1),
        "the first pass"
    );
    bed.lay(OTHER, WireModes::GRPC, discovery(OTHER));

    time::advance(INTERVAL - POLL).await;
    served(&mut serve, 16).await;
    assert_eq!((bed.asks(OTHER), bed.turns()), (false, 1), "not yet");

    time::advance(POLL).await;
    served(&mut serve, 16).await;
    assert_eq!((bed.asks(OTHER), bed.turns()), (true, 2), "the second pass");
}

/// A term that ends during a wake's wait passes no more: the task drops
/// the passes with the term's provider. A row the first pass did not read
/// keeps its signal past the interval, and the door is asked nothing.
#[tokio::test(start_paused = true)]
async fn a_term_that_ends_in_the_wait_passes_no_more() {
    let bed = Bed::new();
    bed.lay(STREAMS, WireModes::GRPC, discovery(STREAMS));
    bed.enter("cache_aware", 1);
    let (_entered, told) = watch::channel(1_u64);
    let (task, mut elector) = leading(&bed, told);
    let (standing, _) = watch::channel(ElectionObservation::default());
    let (stop, _) = watch::channel(false);
    let serve = task.run_with(standing.subscribe(), stop.subscribe(), started);
    tokio::pin!(serve);

    served(&mut serve, 16).await;
    assert_eq!(
        (bed.asks(STREAMS), bed.turns()),
        (true, 1),
        "the first pass"
    );
    bed.lay(OTHER, WireModes::GRPC, discovery(OTHER));

    // The replica leaves the lead in the wait, and the election says so.
    elector
        .step_down(None, Instant::now())
        .expect("the lead is left");
    standing.send_replace(ElectionObservation::default());
    served(&mut serve, 16).await;

    time::advance(INTERVAL).await;
    served(&mut serve, 16).await;
    assert_eq!((bed.asks(OTHER), bed.turns()), (false, 1), "no pass");
}

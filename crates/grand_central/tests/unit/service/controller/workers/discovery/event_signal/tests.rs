use std::{
    collections::HashSet,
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
    document::{operator::test_support::Logged, spec::PolicySpec, AppliedSpec},
    engine::view::{Role, WireModes, WorkerId},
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
const RANKED: &str = "grpc://10.0.0.5:9000";
const MODEL: &str = "served";
const WAIT: Duration = Duration::from_secs(5);
const POLL: Duration = Duration::from_millis(1);
const PAUSE: Duration = Duration::from_secs(30);
const INTERVAL: Duration = Duration::from_secs(1);
const BOUND: usize = 1_024;

type Ahead = Box<dyn FnMut(usize) + Send>;

type Behind = Box<dyn FnMut(&str) + Send>;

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

struct Bed {
    store: Arc<MemoryStore>,
    objects: Arc<Objects<Members>>,
    log: Arc<Log>,
    door: Arc<Asked>,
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

    /// Bypass the door so the event signal keeps its default of off.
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

    fn lay_ranks(&self, engine: &str) {
        self.lay_ranks_of(engine, 2, Role::Single, false);
    }

    fn lay_ranks_of(&self, engine: &str, ranks: u16, role: Role, events: bool) {
        for rank in 0..ranks {
            let mut facts = WorkerFacts {
                key: rank_url(engine, usize::from(rank)),
                engine: engine.to_owned(),
                models: vec![MODEL.to_owned()],
                wire_modes: WireModes::GRPC,
                role,
                dp_rank: rank,
                dp_size: ranks,
                ..WorkerFacts::default()
            };
            facts.signals.events = events;
            let laid = self.objects.upsert(&self.store, facts, discovery(engine));
            assert!(laid.is_some(), "the store takes rank {rank} of {engine}");
        }
    }

    fn lists_rank_0_first(&self, engine: &str) -> bool {
        let listed = self.objects.registry().get_all_with_ids();
        let place = |rank| {
            let url = rank_url(engine, rank);
            let place = listed.iter().position(|(_, worker)| worker.url() == url);
            place.expect("the rank's object is listed")
        };
        place(0) < place(1)
    }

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

    fn rank_asks(&self, engine: &str, rank: usize) -> bool {
        self.asks(&rank_url(engine, rank))
    }

    fn relabel(&self, url: &str, value: &str) {
        relabel(&self.objects, &self.store, url, value);
    }

    fn row(&self, url: &str) -> WorkerRow {
        self.objects.read_row_under(url).expect("the row stands")
    }

    fn asks(&self, url: &str) -> bool {
        self.row(url).facts.signals.events
    }

    fn turns(&self) -> usize {
        self.door.turns.load(Relaxed)
    }

    fn object(&self, url: &str) -> Arc<dyn Worker> {
        let registry = self.objects.registry();
        registry.get_by_url(url).expect("the row's object")
    }

    fn counted(&self) -> (usize, u64, u64) {
        (self.turns(), self.store.epoch(), self.log.head().seq)
    }

    fn ahead(&self, writer: impl FnMut(usize) + Send + 'static) {
        *self.door.ahead.lock() = Some(Box::new(writer));
    }

    fn behind(&self, case: impl FnMut(&str) + Send + 'static) {
        *self.door.behind.lock() = Some(Box::new(case));
    }

    fn enter(&self, name: &str, generation: u64) {
        enter(&self.store, name, generation);
    }

    fn hand(&self, follower: &Follower, after: Position) -> Position {
        self.hand_each(follower, after, &mut |_| {})
    }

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

    async fn streams(&self, url: &str) -> bool {
        self.feed.collector().slot_ids(url).await.0.is_some()
    }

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

    fn snapshot(&self, engine: &str) -> [BatchOutcome; 2] {
        let lowest = self.objects.registry().get_by_url(&rank_url(engine, 0));
        let lowest = lowest.expect("the rank 0 row's object");
        let ticket = self.host.enroll(&lowest, MODEL);
        let opened = self.host.open(ticket, &lowest, MODEL);
        let (sink, row) = opened.expect("the rank 0 row's feed");
        sink.resync(row, None, ResyncReason::Snapshot);
        [0, 1].map(|rank| sink.admit(row, rank, chunk(), &stored(rank)))
    }

    fn blocks(&self, row: WorkerId, rank: u16) -> usize {
        let tables = self.objects.kv_tables().expect("the holder's tables");
        tables.indexed_blocks(row, rank)
    }
}

fn starts(row: &WorkerRow) -> Option<&str> {
    let facts = &row.facts;
    let starts = facts.dp_size > 1 && facts.dp_rank == 0 && facts.signals.events;
    starts.then_some(facts.engine.as_str())
}

fn chunk() -> BatchFacts {
    BatchFacts {
        sequence: 1,
        snapshot: Some(SnapshotChunk::default()),
        ..BatchFacts::default()
    }
}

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

fn discovery(url: &str) -> Registrant {
    Registrant::provider(DISCOVERY, url).expect("a provider's key")
}

fn moved(moved: usize) -> Passed {
    Passed {
        moved,
        ..Passed::default()
    }
}

async fn polled(mut running: impl Future<Output = Infallible> + Unpin, times: usize) {
    for _ in 0..times {
        tokio::select! {
            biased;
            never = &mut running => match never {},
            () = future::ready(()) => {}
        }
    }
}

async fn served(mut serving: impl Future<Output = ()> + Unpin, times: usize) {
    for _ in 0..times {
        tokio::select! {
            biased;
            () = &mut serving => panic!("the task ended"),
            () = future::ready(()) => {}
        }
    }
}

struct Lines {
    written: Logged,
    /// A second dispatcher keeps callsite interest per thread, whoever reaches the line first.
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

    fn passes(&self) -> Vec<String> {
        let said = mem::take(&mut *self.written.0.lock());
        let said = String::from_utf8(said).expect("a line is text");
        said.lines()
            .filter(|line| line.contains("state their cache-event signal again"))
            .map(str::to_owned)
            .collect()
    }
}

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
        host: Arc::new(Host::new(Arc::clone(&bed.objects), None)),
        fence: elector.fence(),
        _jobs: None,
        signals: Some((signals, told)),
    };
    (task, elector)
}

async fn started() -> Started {
    #[expect(
        clippy::disallowed_methods,
        reason = "the runner holds the handle of the case's provider"
    )]
    let provider = tokio::spawn(future::pending::<()>());
    Ok(provider)
}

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

    let written = bed.store.epoch();
    assert_eq!(bed.signals.pass().await, Ok(moved(0)));
    assert_eq!((bed.turns(), bed.store.epoch()), (2, written));
}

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

    polled(&mut running, 8).await;
    assert!(
        bed.asks(STREAMS) && bed.asks(OTHER),
        "the term's first pass"
    );
    assert_eq!(bed.turns(), 2);

    bed.enter("least_load", 2);
    polled(&mut running, 8).await;
    assert!(bed.asks(STREAMS) && bed.asks(OTHER), "a pass with no word");

    entered.send(2).expect("the task holds the watch");
    let store = Arc::clone(&bed.store);
    bed.ahead(move |turn| {
        if turn == 4 {
            enter(&store, "cache_aware", 3);
            entered.send(3).expect("the task holds the watch");
        }
    });
    polled(&mut running, 16).await;
    // Five turns mean generation 2 wrote one row before generation 3 restored it.
    assert!(
        bed.asks(STREAMS) && bed.asks(OTHER),
        "the last generation's"
    );
    assert_eq!(bed.turns(), 5);
}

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

#[tokio::test]
async fn a_switch_at_the_indexs_bound_leaves_every_enabled_rank_a_lane() {
    const RANKS: u16 = 16;
    let bed = Bed::new();
    let lay = |net: usize, engines: usize, role: Role, events: bool| -> HashSet<WorkerId> {
        let mut rows = HashSet::new();
        for host in 0..engines {
            let engine = format!("grpc://10.{net}.0.{host}:9000");
            bed.lay_ranks_of(&engine, RANKS, role, events);
            rows.extend((0..usize::from(RANKS)).map(|rank| bed.row(&rank_url(&engine, rank)).id));
        }
        rows
    };
    let prefill = lay(4, BOUND / usize::from(RANKS), Role::Prefill, true);
    let decode = lay(5, 8, Role::Decode, false);
    let tables = bed.objects.kv_tables().expect("the holder's tables");
    let lanes = || -> HashSet<WorkerId> { tables.lane_metrics().into_keys().collect() };
    assert_eq!((prefill.len(), lanes()), (BOUND, prefill));

    let document = serde_json::json!({
        "apiVersion": "smg.policy/v1",
        "generation": 1,
        "profiles": {
            "reads": { "filter": ["healthy"], "score": ["prefix-affinity"], "pick": "best" },
            "plain": { "filter": ["healthy"], "score": ["least-load"], "pick": "best" },
        },
        "bindings": [{
            "plan": "pd-pair",
            "profile": { "prefill": "plain", "decode": "reads" },
        }],
    });
    let document: PolicySpec = serde_json::from_value(document).expect("a policy document");
    let spec = AppliedSpec::validate(&document).expect("the document validates");
    bed.store.apply(spec).expect("a newer policy");
    assert_eq!(bed.signals.pass().await, Ok(moved(BOUND + decode.len())));
    let without = decode.difference(&lanes()).count();
    assert_eq!(without, 0, "enabled ranks without a lane");
    assert_eq!(lanes(), decode);
}

#[tokio::test]
async fn an_engines_rank_0_row_takes_the_signal_last_and_loses_it_first() {
    let bed = Bed::new();
    let follower = Follower::new();
    let engines = bed.engines_listed_both_ways();
    let place = bed.log.first().expect("the log is its store's history");
    let place = bed.hand(&follower, place);
    let taken = vec![[BatchOutcome::Applied; 2]; engines.len()];
    let upper = |engine: &String| bed.row(&rank_url(engine, 1)).id;

    // Offer the initial snapshot at the rank 0 write so later writes cannot hide an ordering bug.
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

#[tokio::test]
async fn a_term_passes_while_its_provider_starts_and_while_it_runs() {
    let bed = Bed::new();
    bed.lay(STREAMS, WireModes::GRPC, discovery(STREAMS));
    bed.enter("cache_aware", 1);
    let (entered, told) = watch::channel(1_u64);
    let (task, _elector) = leading(&bed, told);
    let (standing, _) = watch::channel(ElectionObservation::default());
    let (stop, _) = watch::channel(false);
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
        while !bed.asks(STREAMS) {
            sleep(POLL).await;
        }
        go.send_replace(true);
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

#[tokio::test(start_paused = true)]
async fn a_row_a_pass_left_is_written_one_check_interval_later_and_no_pass_follows() {
    let lines = Lines::kept();
    let bed = Bed::new();
    bed.lay_ranks(RANKED);
    let (lower, upper) = (rank_url(RANKED, 0), rank_url(RANKED, 1));
    bed.enter("cache_aware", 1);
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

    // Apply silently so a stray third pass would visibly flip the signals.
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

    time::advance(PAUSE - POLL).await;
    bed.enter("least_load", 2);
    entered.send(2).expect("the task holds the watch");
    polled(&mut running, 8).await;
    assert_eq!((bed.asks(STREAMS), bed.turns()), (false, 2), "at once");

    // Change the spec silently so a pass at the superseded deadline would be visible.
    bed.enter("cache_aware", 3);
    time::advance(POLL).await;
    polled(&mut running, 8).await;
    assert_eq!((bed.asks(STREAMS), bed.turns()), (false, 2), "no pass");

    time::advance(PAUSE - POLL - POLL).await;
    polled(&mut running, 8).await;
    assert_eq!((bed.asks(STREAMS), bed.turns()), (false, 2), "not yet");
    time::advance(POLL).await;
    polled(&mut running, 8).await;
    assert_eq!((bed.asks(STREAMS), bed.turns()), (true, 3), "its second");
}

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

    bed.enter("cache_aware", 2);
    let entered_at = bed.counted();
    entered.send(2).expect("the task holds the watch");
    polled(&mut running, 8).await;
    time::advance(PAUSE).await;
    polled(&mut running, 8).await;
    assert_eq!(bed.counted(), entered_at, "a wake that moves no signal");
    assert_eq!(lines.passes(), Vec::<String>::new());
}

#[tokio::test(start_paused = true)]
async fn a_row_the_first_pass_did_not_read_is_written_by_the_second() {
    let bed = Bed::new();
    bed.enter("cache_aware", 1);
    let (_entered, told) = watch::channel(1_u64);
    let running = bed.signals.run(told, PAUSE);
    tokio::pin!(running);
    polled(&mut running, 8).await;

    bed.lay(STREAMS, WireModes::GRPC, discovery(STREAMS));
    time::advance(PAUSE - POLL).await;
    polled(&mut running, 8).await;
    assert_eq!((bed.asks(STREAMS), bed.turns()), (false, 0));

    time::advance(POLL).await;
    polled(&mut running, 8).await;
    assert_eq!((bed.asks(STREAMS), bed.turns()), (true, 1));
}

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

    elector
        .step_down(None, Instant::now())
        .expect("the lead is left");
    standing.send_replace(ElectionObservation::default());
    served(&mut serve, 16).await;

    time::advance(INTERVAL).await;
    served(&mut serve, 16).await;
    assert_eq!((bed.asks(OTHER), bed.turns()), (false, 1), "no pass");
}

#[tokio::test]
async fn an_uncached_tokens_match_turns_the_event_signal_and_stream_on() {
    use smg_worker::kv_events::SubscriptionKind;

    use crate::{
        document::spec::{AppliedSpec, PolicySpec},
        service::controller::Controller,
        stages::registry::StageRegistry,
    };

    let bed = Bed::new();
    bed.lay(STREAMS, WireModes::GRPC, discovery(STREAMS));
    assert!(!bed.asks(STREAMS));

    let text = format!(
        r#"{{
          "apiVersion": "smg.policy/v1",
          "generation": 1,
          "profiles": {{
            "warm": {{ "filter": ["healthy"], "score": ["least-load"], "pick": "best" }},
            "cold": {{ "filter": ["healthy"], "pick": "round-robin" }}
          }},
          "bindings": [
            {{ "match": {{ "model": "{MODEL}", "uncached_tokens": {{ "max": 32 }} }}, "profile": "warm" }},
            {{ "match": {{ "model": "{MODEL}" }}, "profile": "cold" }}
          ]
        }}"#
    );
    let document: PolicySpec = serde_json::from_str(&text).expect("a well-formed document");
    let catalog = Controller::served_catalog(StageRegistry::builtin());
    let spec = AppliedSpec::validate_in(&document, &catalog, &[]).expect("the controller takes it");
    bed.store.apply(spec).expect("the generation enters");

    let passed = bed.signals.pass().await.expect("the pass completes");
    assert_eq!(passed.moved, 1);
    assert!(bed.asks(STREAMS));

    let feed = KvFeed::new(Arc::clone(&bed.objects));
    let (id, worker) = bed
        .objects
        .registry()
        .get_all_with_ids()
        .into_iter()
        .find(|(_, w)| w.url() == STREAMS)
        .expect("the worker's object");
    assert_eq!(feed.stream_of(&id, &worker), Some(SubscriptionKind::Events));
}

#[tokio::test]
async fn generations_reload_at_512_workers_restates_signals_in_place_without_replacing_objects() {
    use crate::{
        document::spec::PolicySpec,
        service::controller::{
            policy::generations::{Format, Generations},
            replication::standby::Lag,
        },
        stages::registry::StageRegistry,
    };

    const FLEET: usize = 512;
    let bed = Bed::new();
    let urls: Vec<String> = (0..FLEET)
        .map(|row| format!("grpc://10.3.{}.{}:9000", row / 256, row % 256))
        .collect();
    for url in &urls {
        bed.lay(url, WireModes::GRPC, discovery(url));
    }
    let standing: Vec<_> = urls.iter().map(|url| bed.object(url)).collect();
    let rev_before: Vec<u64> = urls.iter().map(|url| bed.row(url).revision).collect();
    let lag = Lag::new(Duration::ZERO).1;
    let generations = Generations::stating(
        Arc::clone(&bed.store),
        Arc::new(StageRegistry::builtin()),
        Arc::clone(&bed.objects),
        None,
        lag,
        None,
    );
    let mut cache_spec = PolicySpec::preset("cache_aware").expect("preset");
    cache_spec.generation = 0;
    let cache_aware = serde_yaml::to_string(&cache_spec)
        .expect("yaml")
        .into_bytes();
    let mut least_spec = PolicySpec::preset("least_load").expect("preset");
    least_spec.generation = 0;
    let least_load = serde_yaml::to_string(&least_spec)
        .expect("yaml")
        .into_bytes();
    let tables = bed.objects.kv_tables().expect("tables");

    let epoch_before = bed.store.epoch();
    let seq_before = bed.log.head().seq;
    #[cfg(feature = "test-util")]
    let builds_before = bed.objects.registry().fleet_builds();

    generations
        .apply(cache_aware, Format::Yaml)
        .expect("apply cache_aware");
    let first_pass = bed.signals.pass().await;

    let rows = u64::try_from(FLEET).expect("fleet count");
    assert_eq!(bed.store.epoch() - epoch_before, rows);
    assert_eq!(bed.log.head().seq - seq_before, rows + 1);
    #[cfg(feature = "test-util")]
    assert_eq!(bed.objects.registry().fleet_builds() - builds_before, 1);
    let replaced = urls
        .iter()
        .zip(&standing)
        .filter(|(url, before)| !Arc::ptr_eq(&bed.object(url), before))
        .count();
    assert_eq!(replaced, 0);
    assert!(urls
        .iter()
        .zip(&rev_before)
        .all(|(url, rev)| bed.asks(url) && bed.row(url).revision == rev + 1));
    assert_eq!(tables.lane_metrics().len(), FLEET);
    assert_eq!(first_pass, Ok(moved(0)));
    assert_eq!(bed.turns(), 0);

    let epoch_off = bed.store.epoch();
    let seq_off = bed.log.head().seq;
    generations
        .apply(least_load, Format::Yaml)
        .expect("apply least_load");

    assert_eq!(bed.store.epoch() - epoch_off, rows);
    assert_eq!(bed.log.head().seq - seq_off, rows + 1);
    assert!(urls
        .iter()
        .zip(&rev_before)
        .all(|(url, rev)| !bed.asks(url) && bed.row(url).revision == rev + 2));
    assert_eq!(tables.lane_metrics().len(), 0);
    assert_eq!(bed.signals.pass().await, Ok(moved(0)));
    assert_eq!(bed.turns(), 0);
}

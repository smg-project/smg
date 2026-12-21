use std::{
    convert::Infallible,
    future::{self, Future},
    mem,
    sync::{
        atomic::{AtomicUsize, Ordering::Relaxed},
        Arc,
    },
    time::{Duration, Instant},
};

use smg_service_discovery::{DiscoveryConfig, FileDiscoveryConfig, Roles, RuntimeDiscoveryConfig};
use smg_worker::{
    common_proto::{kv_cache_event::Data, KvBlock, KvBlocksStored, KvCacheEvent, KvEventBatch},
    identity::{basic::Worker, builder::rank_url},
    kv_events::{
        port::{BatchFacts, BatchOutcome, KvEventSink, ResyncReason, SnapshotChunk},
        KvEventHost,
    },
    load::monitor::WorkerMonitor,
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
    document::{operator::test_support::Logged, PolicySpec},
    engine::view::{WireModes, WorkerId},
    service::{
        controller::{
            decision_slots::tests::{holder, preset},
            policy::generations::{Format, Generations},
            principal::Principal,
            replication::{
                election::{ElectionObservation, LeasePlace},
                standby::Lag,
                tests::journaled_from,
            },
            workers::membership::{MembershipCalls, ReplicaMembershipWriter},
        },
        elector::{ElectionSettings, Elector},
        replication::{Event, Log},
    },
    stages::registry::StageRegistry,
    store::{MemoryStore, Position, Registrant, WorkerFacts, WorkerRow},
    worker_host::{
        load_monitor, KvFeed, KvHost, Members, MembershipWriteOutcome, MembershipWriteRefused,
        MembershipWriter, Objects, Over, Precondition, Remover, RowRevision, DISCOVERY,
    },
};

const TERM: u64 = 3;
const STREAMS: &str = "grpc://10.0.0.1:9000";
const OTHER: &str = "grpc://10.0.0.2:9000";
const CALLED: &str = "grpc://10.0.0.3:9000";
const PLAIN: &str = "http://10.0.0.4:8000";
const MODEL: &str = "served";
const WAIT: Duration = Duration::from_secs(5);
const POLL: Duration = Duration::from_millis(1);
const PAUSE: Duration = Duration::from_secs(30);
const INTERVAL: Duration = Duration::from_secs(1);
const BOUND: usize = 1_024;
const FLEET: usize = 512;

struct Asked {
    door: ReplicaMembershipWriter,
    turns: AtomicUsize,
}

impl MembershipWriter for Asked {
    fn found(
        &self,
        maker: &Registrant,
        expect: Precondition,
        url: &str,
        state: &dyn Fn(Option<&WorkerFacts>) -> WorkerFacts,
    ) -> Result<MembershipWriteOutcome, MembershipWriteRefused> {
        self.turns.fetch_add(1, Relaxed);
        self.door.found(maker, expect, url, state)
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
        let door = Arc::new(Asked {
            door: ReplicaMembershipWriter::new(
                Arc::new(calls),
                Principal::replica("controller-a"),
                || Ok::<u64, Status>(TERM),
            ),
            turns: AtomicUsize::new(0),
        });
        let signals = EventSignals::new(&objects, &store);
        Self {
            store,
            objects,
            log,
            door,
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

    fn enter(&self, name: &str, generation: u64) {
        enter(&self.store, name, generation);
    }

    fn hand(&self, follower: &Follower, after: Position) -> Position {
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
                    let took = follower
                        .objects
                        .follow_at(&follower.store, at, epoch, change, row);
                    assert!(took, "the follower takes the leader's write");
                }
            }
        }
    }
}

struct Follower {
    store: Arc<MemoryStore>,
    objects: Arc<Objects<Members>>,
    feed: KvFeed<Members>,
    _monitor: Option<Arc<WorkerMonitor<Members>>>,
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
            _monitor: None,
        }
    }

    fn with_loads() -> Self {
        let store = Arc::new(MemoryStore::new());
        let objects = holder(&store);
        let feed = KvFeed::new(Arc::clone(&objects));
        let monitor = load_monitor(&objects, Duration::from_secs(60));
        feed.set_loads_wanted(&monitor);
        Self {
            store,
            objects,
            feed,
            _monitor: Some(monitor),
        }
    }

    fn enter(&self, name: &str, generation: u64) {
        enter(&self.store, name, generation);
        self.objects.restate_event_signals(&self.store);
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
    Passed { moved }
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

    fn text(&self) -> String {
        String::from_utf8(self.written.0.lock().clone()).expect("a line is text")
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
    let signals = EventSignals::new(&bed.objects, &bed.store);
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
    bed.hand(&follower, place);
    let object = follower.objects.object(first.id).expect("its object");
    let before_obj = bed.object(STREAMS);

    let written = bed.store.epoch();
    assert_eq!(bed.signals.pass(), moved(0));
    assert_eq!((bed.turns(), bed.store.epoch()), (0, written));

    bed.enter("cache_aware", 1);
    assert_eq!(bed.signals.pass(), moved(2));
    assert_eq!((bed.turns(), bed.store.epoch()), (0, written));
    let asking = bed.row(STREAMS);
    assert!(asking.facts.signals.events && bed.asks(OTHER));
    assert!(Arc::ptr_eq(&bed.object(STREAMS), &before_obj));
    assert_eq!(
        (
            asking.id,
            asking.facts.incarnation,
            &asking.maker,
            asking.revision
        ),
        (
            first.id,
            first.facts.incarnation,
            &first.maker,
            first.revision
        )
    );

    follower
        .following(async {
            assert!(
                !follower.streams(STREAMS).await,
                "no stream of an unasked row"
            );
            follower.enter("cache_aware", 1);
            let laid = follower.objects.row_of(&object).expect("the object's row");
            assert!(laid.facts.signals.events, "the row's signal turned on");
            while !follower.streams(STREAMS).await {
                sleep(POLL).await;
            }
        })
        .await;

    let written = bed.store.epoch();
    assert_eq!(bed.signals.pass(), moved(0));
    assert_eq!((bed.turns(), bed.store.epoch()), (0, written));
}

#[tokio::test]
async fn an_apply_that_reads_no_index_turns_the_word_back_and_the_stream_ends() {
    let bed = Bed::new();
    let follower = Follower::new();
    bed.lay(STREAMS, WireModes::GRPC, discovery(STREAMS));
    let place = bed.log.first().expect("the log is its store's history");
    bed.hand(&follower, place);

    follower
        .following(async {
            follower.enter("cache_aware", 1);
            while !follower.streams(STREAMS).await {
                sleep(POLL).await;
            }

            follower.enter("least_load", 2);
            assert!(
                !follower
                    .objects
                    .read_row_under(STREAMS)
                    .expect("the row")
                    .facts
                    .signals
                    .events
            );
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

    assert_eq!(bed.signals.pass(), moved(0));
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

    assert_eq!(bed.signals.pass(), moved(0));
    assert_eq!((bed.turns(), bed.store.epoch()), (0, written));
    assert!(!bed.asks(STREAMS));
}

#[tokio::test]
async fn a_row_patched_since_its_registration_keeps_the_patch() {
    let bed = Bed::new();
    bed.lay(STREAMS, WireModes::GRPC, discovery(STREAMS));
    bed.relabel(STREAMS, "gold");
    let patched = bed.row(STREAMS);
    let written = bed.store.epoch();
    bed.enter("cache_aware", 1);

    assert_eq!(bed.signals.pass(), moved(1));
    assert_eq!(bed.store.epoch(), written);
    let asking = bed.row(STREAMS);
    let mut expected = patched.facts.clone();
    expected.signals.events = true;
    assert_eq!(asking.facts, expected);
    assert_eq!(
        asking.facts.labels.get("tier").map(String::as_str),
        Some("gold")
    );
    assert_eq!((asking.id, asking.revision), (patched.id, patched.revision));
}

#[tokio::test]
async fn a_pass_at_the_indexs_bound_reconciles_all_rows_without_membership_epochs() {
    let bed = Bed::new();
    let urls: Vec<_> = (0..BOUND)
        .map(|row| format!("grpc://10.1.{}.{}:9000", row / 256, row % 256))
        .collect();
    for url in &urls {
        bed.lay(url, WireModes::GRPC, discovery(url));
    }
    let standing: Vec<_> = urls.iter().map(|url| bed.object(url)).collect();

    let before = bed.counted();
    assert_eq!(bed.signals.pass(), moved(0));
    assert_eq!(bed.counted(), before);

    bed.enter("cache_aware", 1);
    let after_enter = bed.counted();
    assert_eq!(bed.signals.pass(), moved(BOUND));
    assert_eq!(bed.counted(), after_enter);
    let laid_again = urls
        .iter()
        .zip(&standing)
        .filter(|(url, before)| !Arc::ptr_eq(&bed.object(url), before))
        .count();
    assert_eq!(laid_again, 0);
    assert!(urls.iter().all(|url| bed.asks(url)));
}

#[tokio::test]
async fn an_engines_rank_0_row_takes_the_signal_last_and_loses_it_first() {
    let bed = Bed::new();
    let follower = Follower::new();
    let engines = bed.engines_listed_both_ways();
    let place = bed.log.first().expect("the log is its store's history");
    bed.hand(&follower, place);
    let taken = vec![[BatchOutcome::Applied; 2]; engines.len()];
    let upper = |engine: &String| bed.row(&rank_url(engine, 1)).id;

    bed.enter("cache_aware", 1);
    assert_eq!(bed.signals.pass(), moved(2 * engines.len()));
    let leader = Streams::over(&bed.objects);
    let answered: Vec<_> = engines.iter().map(|e| leader.snapshot(e)).collect();
    assert_eq!(answered, taken, "the leader's lanes");
    for engine in &engines {
        assert_eq!(leader.blocks(upper(engine), 1), 1, "{engine} on the leader");
    }

    follower.enter("cache_aware", 1);
    let streams = Streams::over(&follower.objects);
    let answered: Vec<_> = engines.iter().map(|e| streams.snapshot(e)).collect();
    assert_eq!(answered, taken, "the follower's lanes");
    for engine in &engines {
        assert_eq!(streams.blocks(upper(engine), 1), 1, "{engine} followed");
    }

    bed.enter("least_load", 2);
    assert_eq!(bed.signals.pass(), moved(2 * engines.len()));
    for engine in &engines {
        assert_eq!(leader.blocks(upper(engine), 1), 0, "{engine} cleared");
    }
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
async fn a_generation_told_in_the_wait_passes_at_once_and_once_more_behind_it() {
    let bed = Bed::new();
    bed.lay(STREAMS, WireModes::GRPC, discovery(STREAMS));
    bed.enter("cache_aware", 1);
    let (entered, told) = watch::channel(1_u64);
    let running = bed.signals.run(told, PAUSE);
    tokio::pin!(running);
    polled(&mut running, 8).await;
    assert!(bed.asks(STREAMS), "the first pass");

    time::advance(PAUSE - POLL).await;
    bed.enter("least_load", 2);
    entered.send(2).expect("the task holds the watch");
    polled(&mut running, 8).await;
    assert!(!bed.asks(STREAMS), "at once");

    // Change the spec silently so a pass at the superseded deadline would be visible.
    bed.enter("cache_aware", 3);
    time::advance(POLL).await;
    polled(&mut running, 8).await;
    assert!(!bed.asks(STREAMS), "no pass");

    time::advance(PAUSE - POLL - POLL).await;
    polled(&mut running, 8).await;
    assert!(!bed.asks(STREAMS), "not yet");
    time::advance(POLL).await;
    polled(&mut running, 8).await;
    assert!(bed.asks(STREAMS), "its second");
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
    let said = lines.passes();
    assert_eq!(said.len(), 1, "the first pass moved two rows");
    assert!(said[0].contains("moved=2") && said[0].contains("once_more=true"));
    let written = bed.counted();
    assert_eq!(written.0, 0);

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
    assert!(!bed.asks(STREAMS));

    time::advance(POLL).await;
    polled(&mut running, 8).await;
    assert!(bed.asks(STREAMS));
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
    assert!(bed.asks(STREAMS), "the first pass");
    bed.lay(OTHER, WireModes::GRPC, discovery(OTHER));

    time::advance(INTERVAL - POLL).await;
    served(&mut serve, 16).await;
    assert!(!bed.asks(OTHER), "not yet");

    time::advance(POLL).await;
    served(&mut serve, 16).await;
    assert!(bed.asks(OTHER), "the second pass");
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
    assert!(bed.asks(STREAMS), "the first pass");
    bed.lay(OTHER, WireModes::GRPC, discovery(OTHER));

    elector
        .step_down(None, Instant::now())
        .expect("the lead is left");
    standing.send_replace(ElectionObservation::default());
    served(&mut serve, 16).await;

    time::advance(INTERVAL).await;
    served(&mut serve, 16).await;
    assert!(!bed.asks(OTHER), "no pass");
}

#[tokio::test]
async fn reload_into_cache_aware_at_512_workers_does_not_emit_n_membership_epochs() {
    let bed = Bed::new();
    let urls: Vec<_> = (0..FLEET)
        .map(|row| format!("grpc://10.3.{}.{}:9000", row / 256, row % 256))
        .collect();
    for url in &urls {
        bed.lay(url, WireModes::GRPC, discovery(url));
    }
    let standing: Vec<_> = urls.iter().map(|url| bed.object(url)).collect();

    bed.enter("cache_aware", 1);
    let epoch_before = bed.store.epoch();
    let seq_before = bed.log.head().seq;
    #[cfg(feature = "test-util")]
    let builds_before = bed.objects.registry().fleet_builds();

    let started = Instant::now();
    assert_eq!(bed.signals.pass(), moved(FLEET));
    let elapsed = started.elapsed();

    let epoch_delta = bed.store.epoch() - epoch_before;
    let seq_delta = bed.log.head().seq - seq_before;
    #[cfg(feature = "test-util")]
    let builds_delta = bed.objects.registry().fleet_builds() - builds_before;
    let replaced = urls
        .iter()
        .zip(&standing)
        .filter(|(url, before)| !Arc::ptr_eq(&bed.object(url), before))
        .count();

    assert!(urls.iter().all(|url| bed.asks(url)));
    #[cfg(feature = "test-util")]
    assert!(
        epoch_delta <= 1 && seq_delta <= 1 && builds_delta <= 1 && replaced == 0,
        "expected <= 1 epoch/log/build and 0 replacements at {FLEET} workers, got epoch_delta={epoch_delta}, seq_delta={seq_delta}, builds_delta={builds_delta}, replaced={replaced}, elapsed={elapsed:?}"
    );
    #[cfg(not(feature = "test-util"))]
    assert!(
        epoch_delta <= 1 && seq_delta <= 1 && replaced == 0,
        "expected <= 1 epoch/log and 0 replacements at {FLEET} workers, got epoch_delta={epoch_delta}, seq_delta={seq_delta}, replaced={replaced}, elapsed={elapsed:?}"
    );

    bed.enter("least_load", 2);
    let epoch_before_off = bed.store.epoch();
    let seq_before_off = bed.log.head().seq;
    assert_eq!(bed.signals.pass(), moved(FLEET));
    assert_eq!(bed.store.epoch(), epoch_before_off);
    assert_eq!(bed.log.head().seq, seq_before_off);
    assert!(urls.iter().all(|url| !bed.asks(url)));
}

#[tokio::test]
async fn generations_reload_at_512_workers_publishes_once_with_zero_membership_epochs() {
    let bed = Bed::new();
    let urls: Vec<_> = (0..FLEET)
        .map(|row| format!("grpc://10.4.{}.{}:9000", row / 256, row % 256))
        .collect();
    for url in &urls {
        bed.lay(url, WireModes::GRPC, discovery(url));
    }
    let lag = Lag::new(Duration::ZERO).1;
    let generations = Generations::stating(
        Arc::clone(&bed.store),
        Arc::new(StageRegistry::builtin()),
        Arc::clone(&bed.objects),
        None,
        lag,
    );
    let yaml = serde_yaml::to_string(&PolicySpec::preset("cache_aware").expect("preset"))
        .expect("serialize preset");

    let epoch_before = bed.store.epoch();
    let seq_before = bed.log.head().seq;
    #[cfg(feature = "test-util")]
    let builds_before = bed.objects.registry().fleet_builds();

    generations
        .apply(yaml.into_bytes(), Format::Yaml)
        .expect("apply cache_aware");

    assert_eq!(bed.store.epoch() - epoch_before, 0);
    assert_eq!(bed.log.head().seq - seq_before, 1);
    #[cfg(feature = "test-util")]
    assert_eq!(bed.objects.registry().fleet_builds() - builds_before, 1);
    assert!(urls.iter().all(|url| bed.asks(url)));
    assert_eq!(bed.signals.pass(), moved(0));
}

#[tokio::test]
async fn kv_feed_switches_same_worker_between_loads_and_events_and_restarts_on_flap() {
    let bed = Bed::new();
    let follower = Follower::with_loads();
    bed.lay(STREAMS, WireModes::GRPC, discovery(STREAMS));
    let place = bed.log.first().expect("log start");
    bed.hand(&follower, place);
    let before = follower
        .objects
        .registry()
        .get_by_url(STREAMS)
        .expect("worker");

    follower
        .following(async {
            while !follower.streams(STREAMS).await {
                sleep(POLL).await;
            }
            let loads_slot = follower
                .feed
                .collector()
                .slot_ids(STREAMS)
                .await
                .0
                .expect("loads slot");

            follower.enter("cache_aware", 1);
            let mut events_slot = loads_slot;
            while events_slot == loads_slot {
                sleep(POLL).await;
                if let (Some(id), None) = follower.feed.collector().slot_ids(STREAMS).await {
                    events_slot = id;
                }
            }
            assert!(Arc::ptr_eq(
                &follower
                    .objects
                    .registry()
                    .get_by_url(STREAMS)
                    .expect("worker"),
                &before
            ));

            // Rapidly toggle off then back on before KvFeed wakes to prove the stream restarts for the new lane.
            follower.enter("least_load", 2);
            follower.enter("cache_aware", 3);
            let mut restarted = events_slot;
            while restarted == events_slot {
                sleep(POLL).await;
                if let (Some(id), None) = follower.feed.collector().slot_ids(STREAMS).await {
                    restarted = id;
                }
            }

            follower.enter("least_load", 4);
            let mut back_to_loads = restarted;
            while back_to_loads == restarted {
                sleep(POLL).await;
                if let (Some(id), None) = follower.feed.collector().slot_ids(STREAMS).await {
                    back_to_loads = id;
                }
            }
        })
        .await;
}

#[tokio::test]
async fn leader_write_after_generation_carries_active_spec_event_signal() {
    let bed = Bed::new();
    bed.enter("cache_aware", 1);
    let place = bed.log.head();
    let facts = WorkerFacts {
        key: STREAMS.to_owned(),
        engine: STREAMS.to_owned(),
        models: vec![MODEL.to_owned()],
        wire_modes: WireModes::GRPC,
        ..WorkerFacts::default()
    };
    let wrote = bed
        .objects
        .upsert_under(&bed.store, facts, discovery(STREAMS), Some(TERM));
    assert!(wrote.is_some());
    assert!(bed.asks(STREAMS));

    let mut entries = Vec::new();
    bed.log
        .read(place, usize::MAX, &mut entries)
        .expect("read log");
    let logged = entries.iter().find_map(|entry| match &entry.event {
        Event::Member { row: Some(row), .. } if row.facts.key == STREAMS => Some(row),
        _ => None,
    });
    assert!(
        logged.expect("logged member").facts.signals.events,
        "journaled row matches active generation"
    );
}

#[tokio::test]
async fn dp_engine_with_loads_keeps_rank_1_stream_intact_across_reloads() {
    let bed = Bed::new();
    let follower = Follower::with_loads();
    let engine = "grpc://10.5.0.1:9000";
    bed.lay_ranks(engine);
    let place = bed.log.first().expect("log start");
    bed.hand(&follower, place);
    let r0 = rank_url(engine, 0);
    let r1 = rank_url(engine, 1);

    follower
        .following(async {
            while !follower.streams(&r0).await || !follower.streams(&r1).await {
                sleep(POLL).await;
            }
            let initial_r0 = follower.feed.collector().slot_ids(&r0).await.0;
            follower.enter("cache_aware", 1);
            while follower.feed.collector().slot_ids(&r0).await.0 == initial_r0
                || follower.feed.collector().slot_ids(&r0).await.0.is_none()
                || follower.feed.collector().slot_ids(&r1).await.0.is_none()
            {
                sleep(POLL).await;
            }
            let r1_slot = follower
                .feed
                .collector()
                .slot_ids(&r1)
                .await
                .0
                .expect("rank 1 loads slot");

            // Lay another worker and trigger a signal reconcile while rank 1 stays on Loads.
            let extra = WorkerFacts {
                key: OTHER.to_owned(),
                engine: OTHER.to_owned(),
                models: vec![MODEL.to_owned()],
                wire_modes: WireModes::GRPC,
                ..WorkerFacts::default()
            };
            follower
                .objects
                .upsert(&follower.store, extra, discovery(OTHER));
            assert_eq!(follower.objects.restate_event_signals(&follower.store), 1);
            while !follower.streams(OTHER).await {
                sleep(POLL).await;
            }
            assert_eq!(
                follower.feed.collector().slot_ids(&r1).await.0,
                Some(r1_slot),
                "rank 1 loads stream is not spuriously restarted"
            );
        })
        .await;
}

#[tokio::test]
async fn reconcile_signals_records_url_so_lag_stops_removed_worker() {
    use std::collections::HashSet;

    use tokio::task::JoinSet;

    timeout(WAIT, async {
        let follower = Follower::new();
        enter(&follower.store, "cache_aware", 1);

        let target = "grpc://10.6.0.1:9000";
        let mut target_facts = WorkerFacts {
            key: target.to_owned(),
            engine: target.to_owned(),
            models: vec![MODEL.to_owned()],
            wire_modes: WireModes::GRPC,
            ..WorkerFacts::default()
        };
        target_facts.signals.events = true;
        follower
            .objects
            .upsert(&follower.store, target_facts, discovery(target))
            .expect("target worker");

        let mut told = HashSet::new();
        follower.feed.reconcile_signals_for_test(&mut told).await;
        assert!(
            follower.streams(target).await,
            "reconcile_signals opens target's stream"
        );

        let row = follower.objects.read_row_under(target).expect("target row");
        follower
            .objects
            .remove(&follower.store, row.id, row.revision)
            .expect("remove target");

        let mut removals = JoinSet::new();
        follower
            .feed
            .reconcile_for_test(&mut told, &mut removals)
            .await;
        while let Some(res) = removals.join_next().await {
            res.expect("removal task");
        }
        assert_eq!(
            follower.feed.collector().slot_ids(target).await,
            (None, None),
            "lag reconciliation must stop stream opened during reconcile_signals"
        );
        follower.feed.collector().stop().await;
    })
    .await
    .expect("test ends in time");
}

#[tokio::test]
async fn late_upper_rank_lane_restarts_rank_0_events_stream() {
    use crate::store::WorkerPatch;

    let logs = Lines::kept();
    let bed = Bed::new();
    let feed = KvFeed::new(Arc::clone(&bed.objects));
    let engine_a = "grpc://10.7.0.1:9000";
    let engine_b = "grpc://10.7.0.2:9000";
    bed.lay_ranks(engine_a);
    bed.lay_ranks(engine_b);
    let r0_a = rank_url(engine_a, 0);
    let r0_b = rank_url(engine_b, 0);
    let r1_b = rank_url(engine_b, 1);

    let (stop, stopped) = watch::channel(false);
    let both = async {
        tokio::join!(biased; feed.run(stopped), async {
            bed.enter("cache_aware", 1);

            let row_a0 = bed.row(&r0_a);
            bed.objects
                .patch_under(
                    &bed.store,
                    row_a0.id,
                    WorkerPatch::default(),
                    row_a0.revision,
                    Some(TERM),
                )
                .expect("rank 0 patch");
            let slot_a0_before = loop {
                if let Some(id) = feed.collector().slot_ids(&r0_a).await.0 {
                    break id;
                }
                sleep(POLL).await;
            };
            let streams = Streams::over(&bed.objects);
            assert_eq!(
                streams.snapshot(engine_a),
                [BatchOutcome::Applied, BatchOutcome::Skipped],
                "rank 1 has no lane yet"
            );

            let row_b0 = bed.row(&r0_b);
            bed.objects
                .patch_under(
                    &bed.store,
                    row_b0.id,
                    WorkerPatch::default(),
                    row_b0.revision,
                    Some(TERM),
                )
                .expect("engine_b rank 0 patch");
            let slot_b0_before = loop {
                if let Some(id) = feed.collector().slot_ids(&r0_b).await.0 {
                    break id;
                }
                sleep(POLL).await;
            };
            let row_b1 = bed.row(&r1_b);
            bed.objects
                .patch_under(
                    &bed.store,
                    row_b1.id,
                    WorkerPatch::default(),
                    row_b1.revision,
                    Some(TERM),
                )
                .expect("engine_b rank 1 patch");

            timeout(Duration::from_secs(2), async {
                loop {
                    if feed
                        .collector()
                        .slot_ids(&r0_b)
                        .await
                        .0
                        .is_some_and(|id| id != slot_b0_before)
                    {
                        break;
                    }
                    sleep(POLL).await;
                }
            })
            .await
            .expect("engine_b rank 1 patch alone must wake and restart rank 0");
            assert_eq!(streams.snapshot(engine_b), [BatchOutcome::Applied; 2]);
            assert_eq!(
                feed.collector().slot_ids(&r0_a).await.0,
                Some(slot_a0_before),
                "engine_a has not restated yet"
            );

            assert_eq!(bed.objects.restate_event_signals(&bed.store), 1);

            timeout(Duration::from_secs(2), async {
                loop {
                    if feed
                        .collector()
                        .slot_ids(&r0_a)
                        .await
                        .0
                        .is_some_and(|id| id != slot_a0_before)
                    {
                        break;
                    }
                    sleep(POLL).await;
                }
            })
            .await
            .expect("restate_event_signals must restart engine_a rank 0");
            assert_eq!(streams.snapshot(engine_a), [BatchOutcome::Applied; 2]);
            stop.send_replace(true);
        });
    };
    timeout(WAIT, both).await.expect("test ends in time");
    let said = logs.text();
    assert!(
        said.contains("Restarting KV event subscription for a fresh snapshot"),
        "expected fresh-snapshot restart log, got: {said}"
    );
    assert!(
        !said.contains("whose stream was turned off"),
        "rank 0 restart must not log turned-off shutdown: {said}"
    );
}

#[tokio::test]
async fn plain_to_dp_transition_restarts_ranked_rank_0_events_stream() {
    let bed = Bed::new();
    let (feed, host) = KvFeed::with_host(Arc::clone(&bed.objects));
    let sink = host.sink();
    let tables = bed.objects.kv_tables().expect("tables");
    let engine_a = "grpc://10.8.0.1:9000";
    let engine_b = "grpc://10.8.0.2:9000";
    let engine_c = "grpc://10.8.0.3:9000";
    bed.enter("cache_aware", 1);

    let lay_plain = |engine: &str, dp_size: u16, events: bool| {
        let mut facts = WorkerFacts {
            key: engine.to_owned(),
            engine: engine.to_owned(),
            models: vec![MODEL.to_owned()],
            wire_modes: WireModes::GRPC,
            dp_size,
            ..WorkerFacts::default()
        };
        facts.signals.events = events;
        bed.objects
            .upsert(&bed.store, facts, discovery(engine))
            .expect("plain worker")
    };
    let lay_rank = |engine: &str, rank: u16| {
        let mut facts = WorkerFacts {
            key: rank_url(engine, usize::from(rank)),
            engine: engine.to_owned(),
            models: vec![MODEL.to_owned()],
            wire_modes: WireModes::GRPC,
            dp_rank: rank,
            dp_size: 2,
            ..WorkerFacts::default()
        };
        facts.signals.events = true;
        bed.objects
            .upsert(&bed.store, facts, discovery(engine))
            .expect("ranked worker")
    };

    lay_plain(engine_a, 1, true);
    lay_plain(engine_b, 2, true);
    lay_plain(engine_c, 1, false);

    let (stop, stopped) = watch::channel(false);
    let both = async {
        tokio::join!(biased; feed.run(stopped), async {
            let collector = feed.collector();
            let wait_feed = |row: WorkerId| async move {
                while !sink.has_feed(row) {
                    sleep(POLL).await;
                }
            };
            let wait_slot = |url: &str| {
                let url = url.to_owned();
                async move {
                    loop {
                        if let Some(id) = collector.slot_ids(&url).await.0 {
                            return id;
                        }
                        sleep(POLL).await;
                    }
                }
            };
            let plain_delta = BatchFacts {
                sequence: 2,
                ..BatchFacts::default()
            };

            // Cases 1 & 2: plain (dp_size=1) and whole-engine (dp_size=2) streams are fenced from
            // ranked upper ranks, and @0 restarts immediately even if leadership loss leaves plain standing.
            for engine in [engine_a, engine_b] {
                let plain = bed.row(engine);
                wait_feed(plain.id).await;
                let r0 = rank_url(engine, 0);
                lay_rank(engine, 0);
                let r0_row = bed.row(&r0);
                let slot_before = wait_slot(&r0).await;
                wait_feed(r0_row.id).await;
                assert_eq!(
                    [0, 1].map(|r| sink.admit(r0_row.id, r, chunk(), &stored(r))),
                    [BatchOutcome::Applied, BatchOutcome::Skipped],
                    "rank 1 is not laid yet for {engine}"
                );
                lay_rank(engine, 1);
                let r1_row = bed.row(&rank_url(engine, 1));
                assert_eq!(
                    bed.objects.rank_row(plain.id, 1),
                    None,
                    "plain row must be fenced from ranked upper ranks for {engine}"
                );
                assert_eq!(bed.objects.rank_rows(plain.id), vec![plain.id]);
                assert_eq!(
                    sink.admit(plain.id, 1, plain_delta, &stored(1)),
                    BatchOutcome::Skipped,
                    "fenced plain stream must not claim rank 1 for {engine}"
                );
                timeout(Duration::from_secs(2), async {
                    loop {
                        if feed
                            .collector()
                            .slot_ids(&r0)
                            .await
                            .0
                            .is_some_and(|id| id != slot_before)
                        {
                            break;
                        }
                        sleep(POLL).await;
                    }
                })
                .await
                .expect("laying rank 1 must restart ranked @0 even while plain remains registered");
                wait_feed(r0_row.id).await;
                sink.resync(r0_row.id, None, ResyncReason::Snapshot);
                assert_eq!(
                    [0, 1].map(|r| sink.admit(r0_row.id, r, chunk(), &stored(r))),
                    [BatchOutcome::Applied; 2]
                );
                assert_eq!(tables.indexed_blocks(r1_row.id, 1), 1);
                assert_eq!(
                    sink.admit(plain.id, 1, plain_delta, &stored(1)),
                    BatchOutcome::Skipped,
                    "live plain stream must stay fenced from rank 1 for {engine}"
                );
                bed.objects
                    .remove(&bed.store, plain.id, plain.revision)
                    .expect("remove plain");
                timeout(Duration::from_secs(2), async {
                    while collector.slot_ids(engine).await != (None, None) {
                        sleep(POLL).await;
                    }
                })
                .await
                .expect("removed plain stream drains");
                assert_eq!(
                    tables.indexed_blocks(r1_row.id, 1),
                    1,
                    "plain cleanup must not clear rank 1's lane for {engine}"
                );
            }

            // Case 3: non-streaming plain row does not delay @0 restart.
            let r0_c = rank_url(engine_c, 0);
            lay_rank(engine_c, 0);
            let r0_c_row = bed.row(&r0_c);
            let slot_c = wait_slot(&r0_c).await;
            wait_feed(r0_c_row.id).await;
            lay_rank(engine_c, 1);
            timeout(Duration::from_secs(2), async {
                loop {
                    if feed
                        .collector()
                        .slot_ids(&r0_c)
                        .await
                        .0
                        .is_some_and(|id| id != slot_c)
                    {
                        break;
                    }
                    sleep(POLL).await;
                }
            })
            .await
            .expect("plain-to-DP transition must restart ranked @0 Events stream");
            wait_feed(r0_c_row.id).await;
            sink.resync(r0_c_row.id, None, ResyncReason::Snapshot);
            assert_eq!(
                [0, 1].map(|r| sink.admit(r0_c_row.id, r, chunk(), &stored(r))),
                [BatchOutcome::Applied; 2]
            );
            stop.send_replace(true);
        });
    };
    timeout(WAIT, both).await.expect("test ends in time");
}

#[tokio::test]
async fn dp_to_plain_transition_does_not_restart_plain_events_stream() {
    let bed = Bed::new();
    let (feed, host) = KvFeed::with_host(Arc::clone(&bed.objects));
    let sink = host.sink();
    let engine = "grpc://10.8.1.1:9000";
    bed.enter("cache_aware", 1);

    let lay_rank = |rank: u16| {
        let mut facts = WorkerFacts {
            key: rank_url(engine, usize::from(rank)),
            engine: engine.to_owned(),
            models: vec![MODEL.to_owned()],
            wire_modes: WireModes::GRPC,
            dp_rank: rank,
            dp_size: 2,
            ..WorkerFacts::default()
        };
        facts.signals.events = true;
        bed.objects
            .upsert(&bed.store, facts, discovery(engine))
            .expect("ranked worker")
    };
    lay_rank(0);
    lay_rank(1);

    let (stop, stopped) = watch::channel(false);
    let both = async {
        tokio::join!(biased; feed.run(stopped), async {
            let r0_row = bed.row(&rank_url(engine, 0));
            while !sink.has_feed(r0_row.id) {
                sleep(POLL).await;
            }
            let mut plain_facts = WorkerFacts {
                key: engine.to_owned(),
                engine: engine.to_owned(),
                models: vec![MODEL.to_owned()],
                wire_modes: WireModes::GRPC,
                dp_size: 1,
                ..WorkerFacts::default()
            };
            plain_facts.signals.events = true;
            bed.objects
                .upsert(&bed.store, plain_facts, discovery(engine))
                .expect("plain worker");
            let plain_row = bed.row(engine);
            let slot_plain = loop {
                if let Some(id) = feed.collector().slot_ids(engine).await.0 {
                    break id;
                }
                sleep(POLL).await;
            };
            while !sink.has_feed(plain_row.id) {
                sleep(POLL).await;
            }

            bed.objects
                .remove(&bed.store, r0_row.id, r0_row.revision)
                .expect("remove @0");
            while sink.has_feed(r0_row.id) {
                sleep(POLL).await;
            }
            sleep(Duration::from_millis(50)).await;
            assert_eq!(
                feed.collector().slot_ids(engine).await.0,
                Some(slot_plain),
                "removing @0 during DP-to-plain must not restart the plain stream"
            );
            assert_eq!(bed.objects.rank_row(plain_row.id, 1), None);
            let r1_row = bed.row(&rank_url(engine, 1));
            bed.objects
                .remove(&bed.store, r1_row.id, r1_row.revision)
                .expect("remove @1");
            stop.send_replace(true);
        });
    };
    timeout(WAIT, both).await.expect("test ends in time");
}

#[tokio::test]
async fn slow_removal_does_not_block_unrelated_signal_reconcile() {
    use crate::store::{GatewayId, Reachability};

    let bed = Bed::new();
    bed.objects.follow_as(GatewayId(1));
    let (feed, host) = KvFeed::with_host(Arc::clone(&bed.objects));
    let sink = host.sink();
    let engine_a = "grpc://10.8.2.1:9000";
    let engine_x = "grpc://10.8.2.2:9000";
    let engine_c = "grpc://10.8.2.3:9000";
    let engine_b = "grpc://10.8.2.4:9000";
    bed.enter("cache_aware", 1);

    let lay = |url: &str, engine: &str, dp_rank: u16, dp_size: u16, reach: Reachability, maker| {
        let mut facts = WorkerFacts {
            key: url.to_owned(),
            engine: engine.to_owned(),
            models: vec![MODEL.to_owned()],
            wire_modes: WireModes::GRPC,
            dp_rank,
            dp_size,
            reachable_from: reach,
            ..WorkerFacts::default()
        };
        facts.signals.events = true;
        bed.objects
            .upsert(&bed.store, facts, maker)
            .expect("worker")
    };
    lay(
        engine_a,
        engine_a,
        0,
        1,
        Reachability::Any,
        discovery(engine_a),
    );
    lay(
        engine_x,
        engine_x,
        0,
        1,
        Reachability::Gateway(GatewayId(2)),
        discovery(engine_x),
    );

    let (stop, stopped) = watch::channel(false);
    let both = async {
        tokio::join!(biased; feed.run(stopped), async {
            let row_a = bed.row(engine_a);
            let slot_a = loop {
                if let Some(id) = feed.collector().slot_ids(engine_a).await.0 {
                    break id;
                }
                sleep(POLL).await;
            };
            while !sink.has_feed(row_a.id) {
                sleep(POLL).await;
            }
            let permits = smg_worker::kv_events::SINK_REMOVAL_PERMITS
                .acquire_many(smg_worker::kv_events::MAX_CONCURRENT_SINK_REMOVALS as u32)
                .await
                .expect("removal semaphore");
            bed.objects
                .remove(&bed.store, row_a.id, row_a.revision)
                .expect("remove engine_a");
            while feed.collector().slot_ids(engine_a).await != (None, Some(slot_a)) {
                sleep(POLL).await;
            }

            bed.enter("round_robin", 2);
            assert_eq!(bed.objects.restate_event_signals(&bed.store), 1);
            sleep(Duration::from_millis(20)).await;

            lay(
                engine_c,
                engine_c,
                0,
                1,
                Reachability::Any,
                Registrant::Control,
            );
            timeout(Duration::from_secs(2), async {
                while feed.collector().slot_ids(engine_c).await.0.is_none() {
                    sleep(POLL).await;
                }
            })
            .await
            .expect("unrelated registration must not block behind a slow removal on signal reset");
            assert_eq!(
                feed.collector().slot_ids(engine_a).await,
                (None, Some(slot_a)),
                "engine_a must still be parked on the held removal permits"
            );

            let r0_b = rank_url(engine_b, 0);
            lay(
                &r0_b,
                engine_b,
                0,
                2,
                Reachability::Any,
                Registrant::Control,
            );
            lay(
                &rank_url(engine_b, 1),
                engine_b,
                1,
                2,
                Reachability::Any,
                Registrant::Control,
            );
            timeout(Duration::from_secs(2), async {
                while feed.collector().slot_ids(&r0_b).await == (None, None) {
                    sleep(POLL).await;
                }
            })
            .await
            .expect("ranked @0's first subscription must start while engine_a is removing");

            drop(permits);
            timeout(Duration::from_secs(2), async {
                while feed.collector().slot_ids(engine_a).await != (None, None)
                    || feed.collector().slot_ids(&r0_b).await.0.is_none()
                {
                    sleep(POLL).await;
                }
            })
            .await
            .expect("parked removal drains once permits release");
            stop.send_replace(true);
        });
    };
    timeout(WAIT, both).await.expect("test ends in time");
}

#[tokio::test]
async fn sole_width_capable_base_row_routes_ranked_upper_and_transfers_on_ranked_r0() {
    let bed = Bed::new();
    let (feed, host) = KvFeed::with_host(Arc::clone(&bed.objects));
    let sink = host.sink();
    let tables = bed.objects.kv_tables().expect("tables");
    let engine = "grpc://10.8.3.1:9000";
    bed.enter("cache_aware", 1);

    let lay = |key: &str, dp_rank: u16, dp_size: u16| {
        let mut facts = WorkerFacts {
            key: key.to_owned(),
            engine: engine.to_owned(),
            models: vec![MODEL.to_owned()],
            wire_modes: WireModes::GRPC,
            dp_rank,
            dp_size,
            ..WorkerFacts::default()
        };
        facts.signals.events = true;
        bed.objects
            .upsert(&bed.store, facts, Registrant::Control)
            .expect("worker")
    };
    let r1_url = rank_url(engine, 1);
    let r0_url = rank_url(engine, 0);
    lay(engine, 0, 2);
    lay(&r1_url, 1, 2);
    let plain = bed.row(engine);
    let r1 = bed.row(&r1_url);

    let (stop, stopped) = watch::channel(false);
    let both = async {
        tokio::join!(biased; feed.run(stopped), async {
            let collector = feed.collector();
            while !sink.has_feed(plain.id) {
                sleep(POLL).await;
            }
            assert_eq!(
                bed.objects.rank_row(plain.id, 1),
                Some(r1.id),
                "sole width-capable base row must route ranked upper row"
            );
            assert_eq!(bed.objects.rank_rows(plain.id), vec![plain.id, r1.id]);
            assert_eq!(
                sink.admit(plain.id, 1, chunk(), &stored(1)),
                BatchOutcome::Applied
            );
            assert_eq!(tables.indexed_blocks(r1.id, 1), 1);

            lay(&r0_url, 0, 2);
            let r0 = bed.row(&r0_url);
            assert_eq!(
                bed.objects.rank_row(plain.id, 1),
                None,
                "base row must be fenced once ranked @0 appears"
            );
            assert_eq!(bed.objects.rank_row(r0.id, 1), Some(r1.id));
            while !sink.has_feed(r0.id) {
                sleep(POLL).await;
            }
            assert_eq!(
                sink.admit(
                    plain.id,
                    1,
                    BatchFacts {
                        sequence: 2,
                        ..BatchFacts::default()
                    },
                    &stored(1),
                ),
                BatchOutcome::Skipped
            );

            bed.objects
                .remove(&bed.store, plain.id, plain.revision)
                .expect("remove base row");
            sink.resync(r0.id, None, ResyncReason::Snapshot);
            assert_eq!(
                sink.admit(r0.id, 1, chunk(), &stored(1)),
                BatchOutcome::Applied
            );
            timeout(Duration::from_secs(2), async {
                while collector.slot_ids(engine).await != (None, None) {
                    sleep(POLL).await;
                }
            })
            .await
            .expect("base stream drains");
            assert_eq!(
                tables.indexed_blocks(r1.id, 1),
                1,
                "retiring base row cleanup must not clear @1 after @0 took ownership"
            );
            stop.send_replace(true);
        });
    };
    timeout(WAIT, both).await.expect("test ends in time");
}

#[tokio::test]
async fn competing_unfenced_rank0_streams_do_not_restart_and_drop_owned_upper_lane() {
    let bed = Bed::new();
    let (feed, host) = KvFeed::with_host(Arc::clone(&bed.objects));
    let sink = host.sink();
    let tables = bed.objects.kv_tables().expect("tables");
    let engine = "grpc://10.8.4.1:9000";
    let r0_url = format!("{engine}#0");
    let r1_url = format!("{engine}#1");
    let r2_url = format!("{engine}#2");
    bed.enter("cache_aware", 1);

    let lay = |key: &str, dp_rank: u16| {
        let mut facts = WorkerFacts {
            key: key.to_owned(),
            engine: engine.to_owned(),
            models: vec![MODEL.to_owned()],
            wire_modes: WireModes::GRPC,
            dp_rank,
            dp_size: 3,
            ..WorkerFacts::default()
        };
        facts.signals.events = true;
        bed.objects
            .upsert(&bed.store, facts, Registrant::Control)
            .expect("worker")
    };
    lay(engine, 0);
    lay(&r0_url, 0);
    lay(&r1_url, 1);
    let plain = bed.row(engine);
    let r0 = bed.row(&r0_url);
    let r1 = bed.row(&r1_url);

    let (stop, stopped) = watch::channel(false);
    let both = async {
        tokio::join!(biased; feed.run(stopped), async {
            let collector = feed.collector();
            while !sink.has_feed(plain.id) || !sink.has_feed(r0.id) {
                sleep(POLL).await;
            }
            let slot_r0 = loop {
                if let Some(id) = collector.slot_ids(&r0_url).await.0 {
                    break id;
                }
                sleep(POLL).await;
            };
            assert_eq!(
                sink.admit(r0.id, 1, chunk(), &stored(1)),
                BatchOutcome::Applied
            );
            assert_eq!(tables.indexed_blocks(r1.id, 1), 1);

            lay(&r2_url, 2);
            sleep(Duration::from_millis(50)).await;
            assert_eq!(
                collector.slot_ids(&r0_url).await.0,
                Some(slot_r0),
                "adding #2 must not restart #0 while an unfenced competing rank-0 stream stands"
            );
            assert_eq!(
                tables.indexed_blocks(r1.id, 1),
                1,
                "#1 lane must stay intact when #2 joins beside competing rank-0 streams"
            );
            assert_eq!(
                sink.admit(
                    plain.id,
                    1,
                    BatchFacts {
                        sequence: 2,
                        ..BatchFacts::default()
                    },
                    &stored(1),
                ),
                BatchOutcome::Skipped,
                "competing base stream must not steal #1 from #0"
            );
            stop.send_replace(true);
        });
    };
    timeout(WAIT, both).await.expect("test ends in time");
}

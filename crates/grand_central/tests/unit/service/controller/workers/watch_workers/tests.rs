use std::{
    collections::BTreeMap,
    future::Future,
    pin::{pin, Pin},
    sync::{
        atomic::{AtomicUsize, Ordering},
        mpsc, Arc,
    },
    task::{Context, Poll, Wake, Waker},
    thread,
    time::{Duration, Instant},
};

use parking_lot::Mutex;
use prost::encoding::message;
use tokio::{
    runtime::Builder,
    sync::{watch, Notify},
    task::JoinSet,
    time,
};
use tonic::{
    codegen::tokio_stream::{Stream, StreamExt},
    Code, Status,
};

use super::{
    fill, open, start, Feed, Looks, Readers, Source, Start, Watching, HELD, LOOK, PAGE, PAGE_BYTES,
    SETTLE, STALL, WATCHES_MAX,
};
use crate::{
    document::operator::SerialTurn,
    engine::view::WorkerId,
    service::{
        controller::{
            decision_slots::tests::holder,
            gateways::tests::PATIENT,
            principal::{tests::told, Principal},
            readiness::{tests::detached, Phase},
            replication::{
                election::{ElectionObservation, Leadership, LeasePlace},
                journaled,
                standby::{Follower, Lag, LagWriter},
                tests::journaled_from,
                FIRST_PLACES, WATCHED_EVENTS,
            },
            service::Follows,
            tell_role,
            workers::{membership::tests::Logged, worker_wire},
        },
        elector::{Elector, TickOutcome},
        proto::{self, worker_event::Event},
        replication::{Entry, Event as Written, Log},
    },
    store::{
        Journal, MembershipChange, MemoryStore, Position, Registrant, StoreCheckpoint, WorkerFacts,
        WorkerPatch, WorkerRow, WorkerStatus,
    },
    worker_host::{tests::stand, Members, Objects},
};

mod feed_task;
mod held_watches;
mod standby_watches;

impl Feed {
    pub(in crate::service::controller) fn kept(&self) -> Option<Arc<StoreCheckpoint>> {
        self.rows.lock().as_ref().map(|(_, cut)| Arc::clone(cut))
    }
}

impl Readers {
    pub(in crate::service::controller) fn snapshots(&self) -> &SerialTurn {
        &self.snapshots
    }

    fn open_of(&self, by: &Principal) -> usize {
        self.held.lock().get(&by.gateway()).copied().unwrap_or(0)
    }
}

struct Leader {
    store: Arc<MemoryStore>,
    objects: Arc<Objects<Members>>,
    feed: Feed,
    elector: Elector,
    role: watch::Sender<Option<u64>>,
    readers: Arc<Readers>,
    sync: Arc<Follows>,
}

const LEADER: &str = "controller-0@127.0.0.1:1";
const STANDBY: &str = "controller-1@127.0.0.1:2";

struct Sight {
    standing: watch::Sender<ElectionObservation>,
    lag: LagWriter,
    lagged: Arc<Lag>,
    sync: Arc<Follows>,
}

fn sight(elector: &Elector, feed: &Feed, within: Duration) -> Sight {
    let (standing, stood) = watch::channel(ElectionObservation::default());
    let (id, address) = elector
        .identity()
        .split_once('@')
        .expect("an identity is an id at an address");
    let lead = Leadership::new(
        id.to_owned(),
        address.to_owned(),
        elector,
        stood,
        Arc::clone(&feed.log),
    );
    let (lag, lagged) = Lag::new(within);
    lag.of_one_take();
    let sync = Follows::of(lead, Arc::clone(&lagged));
    Sight {
        standing,
        lag,
        lagged,
        sync,
    }
}

fn lease_names(holder: &str, term: u64) -> ElectionObservation {
    ElectionObservation {
        holder: holder.to_owned(),
        term,
        looked: true,
        takeovers: [0; 2],
    }
}

fn leader() -> Leader {
    leading(journaled_from(&LeasePlace::Process, 0))
}

fn leading((store, _, feed): (Arc<MemoryStore>, Arc<Log>, Feed)) -> Leader {
    // Use a long lease so the test controls fence closure even on a busy host.
    let mut elector = Elector::alone(LEADER, PATIENT).expect("the settings are in order");
    assert_eq!(
        elector.tick(Instant::now()).expect("a tick"),
        TickOutcome::Acquired { term: 1 }
    );
    store.set_term(1);
    let (role, _) = watch::channel(Some(1));
    Leader {
        objects: holder(&store),
        sync: sight(&elector, &feed, Duration::ZERO).sync,
        store,
        readers: Arc::new(Readers::of(feed.clone(), 2, 0)),
        feed,
        elector,
        role,
    }
}

fn key(n: usize) -> String {
    format!("grpc://10.0.{}.{}:8000", n / 250, n % 250)
}

impl Leader {
    fn watch(&self, start: Start, models: &[&str]) -> Watching {
        self.watch_as("gateway-a", start, models)
            .expect("a seat for the watch")
    }

    fn watch_as(&self, by: &str, start: Start, models: &[&str]) -> Result<Watching, Status> {
        let source = Source {
            store: Arc::clone(&self.store),
            objects: Arc::clone(&self.objects),
            feed: self.feed.clone(),
            fence: self.elector.fence(),
            role: self.role.subscribe(),
            term: Some(1),
            follows: Arc::clone(&self.sync),
        };
        let models = models.iter().map(|model| (*model).to_owned()).collect();
        open(source, &self.readers, &told(by), start, models)
    }

    fn holds(&self, by: &str, want: usize) {
        assert_eq!(self.readers.open_of(&told(by)), want, "{by}'s watches");
    }

    fn lays(&self, facts: WorkerFacts) -> WorkerId {
        let laid = self.objects.upsert(&self.store, facts, Registrant::Control);
        laid.expect("a registration").id()
    }

    fn register(&self, n: usize, incarnation: u64, model: &str) -> WorkerId {
        self.lays(WorkerFacts {
            key: key(n),
            engine: key(n),
            incarnation,
            models: vec![model.to_owned()],
            dp_size: 1,
            ..WorkerFacts::default()
        })
    }

    /// Encoding the URL as both key and URL takes over half a page, so two such rows cannot fit.
    fn register_wide(&self, n: usize) -> WorkerId {
        let url = format!("grpc://{n:03}.{}:8000", "u".repeat(PAGE_BYTES / 4));
        self.lays(WorkerFacts {
            key: url.clone(),
            engine: url,
            incarnation: 1,
            models: vec!["model-a".to_owned()],
            dp_size: 1,
            ..WorkerFacts::default()
        })
    }

    fn head(&self) -> Position {
        self.feed.log.head()
    }
}

struct Standby {
    store: Arc<MemoryStore>,
    objects: Arc<Objects<Members>>,
    feed: Feed,
    follower: Follower,
    elector: Elector,
    role: watch::Sender<Option<u64>>,
    readers: Arc<Readers>,
    standing: watch::Sender<ElectionObservation>,
    lag: LagWriter,
    lagged: Arc<Lag>,
    sync: Arc<Follows>,
}

const SYNCED: Duration = Duration::from_secs(3600);

fn standby() -> Standby {
    standby_within(SYNCED)
}

fn standby_within(within: Duration) -> Standby {
    let (store, _, feed) = journaled(&LeasePlace::File("shared".into()), 1);
    let objects = holder(&store);
    let mut elector = Elector::alone(STANDBY, PATIENT).expect("the settings are in order");
    assert_eq!(
        elector.tick(Instant::now()).expect("a tick"),
        TickOutcome::Acquired { term: 1 }
    );
    assert!(elector.release().expect("a release"));
    let Sight {
        standing,
        lag,
        lagged,
        sync,
    } = sight(&elector, &feed, within);
    standing.send_replace(lease_names(LEADER, 1));
    lag.applied(Instant::now());
    Standby {
        follower: Follower::new(
            Arc::clone(&store),
            Arc::clone(&feed.log),
            Arc::clone(&objects),
        ),
        readers: Arc::new(Readers::of(feed.clone(), 2, 0)),
        role: watch::channel(None).0,
        standing,
        lag,
        lagged,
        sync,
        store,
        objects,
        feed,
        elector,
    }
}

impl Standby {
    fn follows(&self, leader: &Leader) {
        let log = &leader.feed.log;
        let mut place = match self.follower.place() {
            nothing if nothing == Position::default() => log.first().expect("every write"),
            place => place,
        };
        let mut entries = Vec::new();
        loop {
            log.read(place, HELD, &mut entries).expect("a held place");
            let Some(last) = entries.last() else {
                return;
            };
            place = last.at;
            for entry in &entries {
                self.lands(entry);
            }
        }
    }

    fn lands(&self, entry: &Entry) {
        let batch = proto::ReplicationBatch {
            first_seq: entry.at.seq,
            term: entry.at.term,
            events: vec![worker_wire::replication(entry)],
            head_seq: entry.at.seq,
            ..Default::default()
        };
        let applied = self.follower.apply(&batch, Instant::now());
        assert_eq!(applied, Ok(()), "{entry:?}");
    }

    fn watch(&self, start: Start, models: &[&str]) -> Watching {
        let opened = self.opens(self.role.subscribe(), start, models);
        opened.expect("a seat for the watch")
    }

    fn opens(
        &self,
        role: watch::Receiver<Option<u64>>,
        start: Start,
        models: &[&str],
    ) -> Result<Watching, Status> {
        let source = Source {
            store: Arc::clone(&self.store),
            objects: Arc::clone(&self.objects),
            feed: self.feed.clone(),
            fence: self.elector.fence(),
            role,
            term: None,
            follows: Arc::clone(&self.sync),
        };
        let models = models.iter().map(|model| (*model).to_owned()).collect();
        open(source, &self.readers, &told("gateway-a"), start, models)
    }

    fn lapse(&self) -> Option<Instant> {
        let read = self.lagged.read(Instant::now());
        read.and_then(|(_, lapse)| lapse.instant())
    }
}

#[derive(Default)]
pub(crate) struct Woken(AtomicUsize);

impl Wake for Woken {
    fn wake(self: Arc<Self>) {
        self.0.fetch_add(1, Ordering::SeqCst);
    }
}

impl Woken {
    pub(crate) fn waker() -> (Arc<Self>, Waker) {
        let woken = Arc::new(Self::default());
        (Arc::clone(&woken), Waker::from(woken))
    }

    pub(crate) fn wakes(&self) -> usize {
        self.0.load(Ordering::SeqCst)
    }

    async fn reads(&self, want: usize) {
        for _ in 0..10_000 {
            if self.wakes() == want {
                return;
            }
            tokio::task::yield_now().await;
        }
        assert_eq!(self.wakes(), want, "the wakes of the parked stream");
    }

    async fn passes(&self, seen: usize) {
        let woken = time::timeout(Duration::from_secs(5), async {
            while self.wakes() == seen {
                time::sleep(Duration::from_millis(1)).await;
            }
        });
        assert!(
            woken.await.is_ok(),
            "no wake of the parked stream within five seconds"
        );
    }
}

fn poll(stream: &mut Watching, waker: &Waker) -> Poll<Option<Result<proto::WorkerEvent, Status>>> {
    Pin::new(stream).poll_next(&mut Context::from_waker(waker))
}

async fn turns() {
    for _ in 0..100 {
        tokio::task::yield_now().await;
    }
}

fn parks(stream: &mut Watching, waker: &Waker) {
    assert!(
        poll(stream, waker).is_pending(),
        "the stream had something for its watcher"
    );
}

async fn next(stream: &mut Watching) -> proto::WorkerEvent {
    time::timeout(Duration::from_secs(5), stream.next())
        .await
        .expect("an event within five seconds")
        .expect("the stream is open")
        .expect("an event, not a status")
}

async fn last_word(stream: &mut Watching) -> Status {
    time::timeout(Duration::from_secs(5), stream.next())
        .await
        .expect("a last word within five seconds")
        .expect("the stream is open")
        .expect_err("a status ends the stream")
}

#[test]
fn a_request_names_its_start_or_is_refused_by_the_field() {
    let request = |resume_seq, resume_term, with_needs| proto::WatchWorkersRequest {
        models: Vec::new(),
        resume_seq,
        with_needs,
        resume_term,
    };
    assert_eq!(start(&request(0, 0, false)).ok(), Some(Start::Snapshot));
    assert_eq!(
        start(&request(7, 2, false)).ok(),
        Some(Start::After(Position { seq: 7, term: 2 }))
    );
    assert_eq!(
        start(&request(7, 0, false)).ok(),
        Some(Start::After(Position { seq: 7, term: 0 }))
    );
    for (refused, field) in [
        (request(0, 2, false), "resume_term: "),
        (request(0, 0, true), "with_needs: "),
    ] {
        let status = start(&refused).expect_err("refused");
        assert_eq!(status.code(), Code::InvalidArgument);
        assert!(status.message().starts_with(field), "{}", status.message());
    }
}

#[test]
fn a_page_is_cut_at_its_bytes_as_well_as_at_its_rows() {
    fn row(bytes: usize) -> WorkerRow {
        WorkerRow {
            id: WorkerId(7),
            facts: WorkerFacts {
                key: "u".repeat(bytes),
                ..WorkerFacts::default()
            },
            status: WorkerStatus::Ready,
            overloaded: false,
            revision: 1,
            admitted_at: Instant::now(),
            maker: Default::default(),
        }
    }
    fn paged(fleet: &[WorkerRow]) -> Vec<usize> {
        let rows: Vec<&WorkerRow> = fleet.iter().collect();
        let (mut told, mut pages) = (0, Vec::new());
        loop {
            let page = fill(rows[told..].iter().copied(), worker_wire::row);
            assert!(told == rows.len() || !page.is_empty(), "a page takes a row");
            told += page.len();
            pages.push(page.len());
            if told == rows.len() {
                break pages;
            }
        }
    }
    assert_eq!(paged(&[]), [0], "an empty fleet is one empty page");
    assert_eq!(paged(&vec![row(16); PAGE + 2]), [PAGE, 2]);
    // The row limit is 16,384 bytes. Larger rows exercise the page byte limit.
    let fat = row(8_192);
    let framed = message::encoded_len(1, &worker_wire::row(&fat));
    assert!(framed > 16_384 && PAGE * framed > PAGE_BYTES);
    let held = PAGE_BYTES / framed;
    assert_eq!(paged(&vec![fat; PAGE]), [held, PAGE - held]);
    assert_eq!(paged(&[row(16), row(PAGE_BYTES), row(16)]), [1, 1, 1]);
}

#[tokio::test]
async fn a_snapshot_is_paged_at_one_place_and_its_last_page_is_marked() {
    let leader = leader();
    let mut stream = leader.watch(Start::Snapshot, &[]);
    let page = next(&mut stream).await;
    assert_eq!((page.seq, page.term, page.membership_epoch), (1, 1, 0));
    assert_eq!(
        page.event,
        Some(Event::Snapshot(proto::WorkerSnapshot {
            workers: Vec::new(),
            last: true,
        }))
    );
    drop(stream);

    for n in 0..PAGE + 2 {
        leader.register(n, 1, "model-a");
    }
    let at = leader.head();
    let mut stream = leader.watch(Start::Snapshot, &[]);
    let (first, second) = (next(&mut stream).await, next(&mut stream).await);
    for page in [&first, &second] {
        assert_eq!(
            (page.seq, page.term, page.membership_epoch),
            (at.seq, at.term, leader.store.epoch())
        );
    }
    let (Some(Event::Snapshot(first)), Some(Event::Snapshot(second))) = (first.event, second.event)
    else {
        panic!("a snapshot is pages");
    };
    assert_eq!((first.workers.len(), first.last), (PAGE, false));
    assert_eq!((second.workers.len(), second.last), (2, true));
    let (_, rows) = leader.objects.all_rows(&leader.store);
    let mut keys: Vec<String> = rows.into_iter().map(|row| row.facts.key).collect();
    keys.sort();
    let paged: Vec<String> = first
        .workers
        .into_iter()
        .chain(second.workers)
        .map(|row| row.url)
        .collect();
    assert_eq!(paged, keys);
}

#[tokio::test]
async fn the_tail_tells_every_write_after_the_cut_in_the_logs_order() {
    let leader = leader();
    let mut stream = leader.watch(Start::Snapshot, &[]);
    let cut = next(&mut stream).await;

    let id = leader.register(0, 1, "model-a");
    let registered = next(&mut stream).await;
    let Some(Event::Registered(row)) = &registered.event else {
        panic!("a registration: {registered:?}");
    };
    assert_eq!(
        (row.id, row.revision, row.status),
        (id.0, 1, proto::WorkerStatus::Pending as i32)
    );

    stand(&leader.objects, &leader.store, id, WorkerStatus::Ready);
    let ready = next(&mut stream).await;
    assert_eq!(
        ready.event,
        Some(Event::Status(proto::StatusChanged {
            worker_id: id.0,
            old: proto::WorkerStatus::Pending as i32,
            new: proto::WorkerStatus::Ready as i32,
            health: proto::HealthFlag::Healthy as u32,
        }))
    );

    let labels = BTreeMap::from([("tier".to_owned(), "gold".to_owned())]);
    let patch = WorkerPatch {
        labels: Some(labels),
        ..WorkerPatch::default()
    };
    let patched = leader.objects.patch(&leader.store, id, patch, 1);
    patched.expect("patched");
    let relabelled = next(&mut stream).await;
    let Some(Event::Relabelled(row)) = &relabelled.event else {
        panic!("a change in place: {relabelled:?}");
    };
    assert_eq!(
        (row.revision, row.labels.get("tier").map(String::as_str)),
        (2, Some("gold"))
    );

    let gone = leader.objects.remove(&leader.store, id, 2);
    gone.expect("removed");
    let removed = next(&mut stream).await;
    assert_eq!(
        removed.event,
        Some(Event::Removed(proto::Removed {
            worker_id: id.0,
            registration_key: key(0),
            revision: 2,
            draining: false,
        }))
    );

    let told = [&cut, &registered, &ready, &relabelled, &removed];
    assert!(told.windows(2).all(|pair| pair[1].seq == pair[0].seq + 1));
    assert!(told.iter().all(|event| event.term == 1));
    assert_eq!(
        told.map(|event| event.membership_epoch),
        [0, 1, 2, 3, 4],
        "an epoch a write"
    );
}

#[tokio::test]
async fn a_membership_entry_with_no_wire_form_is_logged_once_and_told_to_no_watch() {
    let lines = Logged::default();
    let writer = lines.clone();
    let subscriber = tracing_subscriber::fmt()
        .with_ansi(false)
        .with_writer(move || writer.clone())
        .finish();
    let _beside = tracing::Dispatch::new(tracing::subscriber::NoSubscriber::default());
    let _kept = tracing::subscriber::set_default(subscriber);

    let leader = leader();
    let id = leader.register(0, 1, "model-a");
    let row = leader.objects.read_row(id).expect("the row");
    let mut streams = [
        leader.watch(Start::Snapshot, &[]),
        leader.watch(Start::Snapshot, &[]),
    ];
    for stream in &mut streams {
        next(stream).await;
    }
    let journal: &dyn Journal = leader.feed.log.as_ref();
    let logged = || {
        let text = String::from_utf8(lines.0.lock().clone()).expect("the lines as text");
        text.matches("has no wire form").count()
    };
    let removed = MembershipChange::Removed { id };
    assert!(journal.member(None, None, 2, removed, None, None));
    let replaced = MembershipChange::Replaced { old: id, new: id };
    assert!(journal.member(None, None, 3, replaced, Some(&row), None));
    journal.released();
    let unwired = leader.head();
    leader.register(1, 1, "model-a");
    for stream in &mut streams {
        let told = next(stream).await;
        assert_eq!(told.seq, unwired.seq + 1, "the write after the two entries");
    }
    assert_eq!(logged(), 2, "one line an entry, whatever the streams");

    leader
        .feed
        .log
        .restart(Position { seq: 1, term: 2 })
        .expect("a place the log takes");
    leader.store.set_term(3);
    let mut later = leader.watch(Start::Snapshot, &[]);
    next(&mut later).await;
    assert!(journal.member(None, None, 4, removed, None, None));
    journal.released();
    let again = leader.head();
    assert!(again.seq < unwired.seq && again.term == 3, "{again:?}");
    leader.register(2, 1, "model-a");
    let told = next(&mut later).await;
    assert_eq!(told.seq, again.seq + 1, "the write after the entry");
    assert_eq!(logged(), 3, "the entry of the later term");
}

#[tokio::test]
async fn a_place_of_the_run_before_is_told_to_start_again() {
    for (earlier, later) in [(1_000, 9_000), (9_000, 1_000)] {
        let before = leading(journaled_from(&LeasePlace::Process, earlier));
        before.register(0, 1, "model-a");
        let held = before.head();
        let run = leading(journaled_from(&LeasePlace::Process, later));
        run.register(1, 1, "model-a");
        run.register(2, 1, "model-a");
        assert_eq!(held.term, run.head().term, "one term, two runs");
        let floor = run.feed.log.floor();
        let mut stream = run.watch(Start::After(held), &[]);
        let word = next(&mut stream).await;
        assert_eq!(
            word.event,
            Some(Event::SnapshotRequired(proto::SnapshotRequired {
                oldest_seq: floor.seq + 1,
            })),
            "a run that starts after {later}, a place of one that started after {earlier}"
        );
        assert!(stream.next().await.is_none(), "one word, then the end");
    }
}

fn fresh(first: u64) -> Leader {
    let (store, log, feed) = journaled_from(&LeasePlace::Process, first);
    // The store must hear about the take before the term change and before the opening.
    store.lead_taken(1, true);
    store.lead_opened(clock());
    leading((store, log, feed))
}

fn clock() -> Instant {
    time::Instant::now().into_std()
}

/// Offset reads and writes by a quarter of `LOOK` to avoid the feed's timer ticks.
const QUARTER: Duration = Duration::from_millis(250);

#[tokio::test(start_paused = true)]
async fn veto_changes_replicate_without_restarting_the_list_settle_time() {
    use crate::store::LeadWord;

    for (relabel, change_status, held) in [
        (false, false, false),
        (true, false, true),
        (false, true, true),
    ] {
        let run = fresh(9_000);
        let mut moved = run.feed.moved();
        let id = run.register(0, 1, "model-a");
        stand(&run.objects, &run.store, id, WorkerStatus::Ready);
        let lost = Position {
            seq: 1_000,
            term: 1,
        };
        let mut stream = run.watch(Start::After(lost), &[]);
        parks(&mut stream, Waker::noop());
        time::timeout(LOOK, moved.changed())
            .await
            .expect("the feed saw the registration")
            .expect("the feed is live");
        assert!(run.store.decides_nothing(clock()));
        let mut revision = 1;
        let mut veto = false;
        let start = clock();
        time::advance(QUARTER).await;
        while clock() < start + SETTLE + 2 * LOOK {
            time::advance(LOOK / 2).await;
            if clock() == start + 3 * LOOK + QUARTER {
                if relabel {
                    run.objects
                        .patch(&run.store, id, WorkerPatch::default(), revision)
                        .expect("a relabel");
                    revision += 1;
                }
                if change_status {
                    stand(&run.objects, &run.store, id, WorkerStatus::NotReady);
                }
            }
            let at = run.head();
            let epoch = run.store.epoch();
            let proof = run.store.list_proof().expect("no pending worker");
            let report = |value| {
                run.store
                    .overload_told(id, revision, Some(value), LeadWord::FREE, || {
                        Arc::from(["model-a".to_owned()])
                    })
            };
            veto = !veto;
            if !veto {
                assert!(report(false));
            }
            assert!(report(veto));
            time::timeout(LOOK, moved.changed())
                .await
                .expect("the feed saw the veto change")
                .expect("the feed is live");
            assert_eq!(run.head().seq, at.seq + 1);
            assert_eq!(run.store.epoch(), epoch + 1);
            assert_eq!(run.store.list_proof(), Some(proof));
            if clock() < start + SETTLE {
                assert!(run.store.decides_nothing(clock()));
            }
        }
        assert_eq!(run.store.decides_nothing(clock()), held);
        assert!(matches!(
            next(&mut stream).await.event,
            Some(Event::SnapshotRequired(_))
        ));
    }
}

#[test]
fn a_watchs_models_are_held_to_a_rows_bounds() {
    let asked = |models: Vec<String>| proto::WatchWorkersRequest {
        models,
        ..Default::default()
    };
    let names = |n: usize| (0..n).map(|i| format!("model-{i}")).collect::<Vec<_>>();
    let unnamed = "models: a model id is not empty and holds no blank and no control character";
    assert_eq!(
        start(&asked(names(128))).expect("at the bound"),
        Start::Snapshot
    );
    assert_eq!(
        start(&asked(vec!["m".repeat(256)])).expect("at the bound"),
        Start::Snapshot
    );
    for (models, why) in [
        (names(129), "models: a watch names at most 128 model ids"),
        (
            vec!["m".repeat(257)],
            "models: a model id is at most 256 bytes",
        ),
        (vec![String::new()], unnamed),
        (vec!["model a".to_owned()], unnamed),
    ] {
        let refused = start(&asked(models)).expect_err("refused");
        assert_eq!(
            (refused.code(), refused.message()),
            (Code::InvalidArgument, why)
        );
    }
}

#[tokio::test]
async fn a_resume_at_a_held_place_gets_the_tail_alone_and_any_other_starts_again() {
    let leader = leader();
    leader.register(0, 1, "model-a");
    let held = leader.head();
    let second = leader.register(1, 1, "model-a");

    let mut stream = leader.watch(Start::After(held), &[]);
    let event = next(&mut stream).await;
    let Some(Event::Registered(row)) = &event.event else {
        panic!("the write after the held place: {event:?}");
    };
    assert_eq!((row.id, event.seq), (second.0, held.seq + 1));
    drop(stream);

    let floor = leader.feed.log.floor();
    let lost = [
        Position {
            term: held.term + 1,
            ..held
        },
        Position {
            seq: leader.head().seq + 5,
            term: held.term,
        },
        Position { term: 0, ..held },
    ];
    for place in lost {
        let mut stream = leader.watch(Start::After(place), &[]);
        let word = next(&mut stream).await;
        assert_eq!(
            word.event,
            Some(Event::SnapshotRequired(proto::SnapshotRequired {
                oldest_seq: floor.seq + 1,
            })),
            "{place:?}"
        );
        assert!(stream.next().await.is_none(), "one word, then the end");
    }

    let (store, log, feed) = journaled_from(&LeasePlace::Process, 0);
    let facts = |n: usize| WorkerFacts {
        key: key(n),
        engine: key(n),
        incarnation: 1,
        models: vec!["model-a".to_owned()],
        dp_size: 1,
        ..WorkerFacts::default()
    };
    assert_ne!(store.upsert(facts(0)).id(), store.upsert(facts(1)).id());
    let leader = leading((store, log, feed));
    assert_eq!(leader.head(), Position { seq: 3, term: 1 });
    let mut stream = leader.watch(Start::After(Position { seq: 1, term: 0 }), &[]);
    let word = next(&mut stream).await;
    assert!(
        matches!(word.event, Some(Event::SnapshotRequired(_))),
        "{word:?}"
    );
}

#[tokio::test]
async fn a_watcher_the_ring_let_go_is_told_to_start_again() {
    let leader = leader();
    let id = leader.register(0, 1, "model-a");
    let mut stream = leader.watch(Start::Snapshot, &[]);
    next(&mut stream).await;
    for flip in 0..WATCHED_EVENTS + 2 * HELD {
        let status = if flip % 2 == 0 {
            WorkerStatus::Ready
        } else {
            WorkerStatus::NotReady
        };
        stand(&leader.objects, &leader.store, id, status);
    }
    let word = loop {
        let event = next(&mut stream).await;
        if !matches!(event.event, Some(Event::Status(_))) {
            break event;
        }
    };
    assert!(
        matches!(word.event, Some(Event::SnapshotRequired(_))),
        "{word:?}"
    );
    assert!(stream.next().await.is_none(), "one word, then the end");
}

#[tokio::test]
async fn the_word_that_its_replica_left_ends_a_stream_before_the_fence_closes() {
    let leader = leader();
    let mut stream = leader.watch(Start::Snapshot, &[]);
    next(&mut stream).await;
    leader.role.send_replace(None);
    assert_eq!(last_word(&mut stream).await.code(), Code::Aborted);
    assert!(stream.next().await.is_none(), "the end");
}

#[tokio::test]
async fn a_write_that_lands_after_the_fence_closed_is_not_told() {
    let mut leader = leader();
    let mut stream = leader.watch(Start::Snapshot, &[]);
    next(&mut stream).await;
    assert!(leader.elector.release().expect("a release"));
    leader.register(0, 1, "model-a");
    assert_eq!(last_word(&mut stream).await.code(), Code::Aborted);
    assert!(stream.next().await.is_none(), "the end");
}

#[tokio::test]
async fn a_stream_of_an_earlier_term_is_ended_under_a_later_lead() {
    let mut leader = leader();
    let mut stream = leader.watch(Start::Snapshot, &[]);
    next(&mut stream).await;
    assert!(leader.elector.release().expect("a release"));
    assert_eq!(
        leader.elector.tick(Instant::now()).expect("a tick"),
        TickOutcome::Acquired { term: 2 }
    );
    leader.store.set_term(2);
    leader.register(0, 1, "model-a");
    assert_eq!(last_word(&mut stream).await.code(), Code::Aborted);
    assert!(stream.next().await.is_none(), "the end");
}

#[tokio::test]
async fn a_watch_of_one_model_is_told_the_rows_that_serve_it() {
    let leader = leader();
    let mine = leader.register(0, 1, "model-a");
    let other = leader.register(1, 1, "model-b");
    let mut stream = leader.watch(Start::Snapshot, &["model-a"]);
    let page = next(&mut stream).await;
    let Some(Event::Snapshot(page)) = page.event else {
        panic!("a snapshot: {page:?}");
    };
    assert_eq!(
        page.workers.iter().map(|row| row.id).collect::<Vec<_>>(),
        [mine.0]
    );

    for id in [other, mine] {
        stand(&leader.objects, &leader.store, id, WorkerStatus::Ready);
    }
    let status = next(&mut stream).await;
    let Some(Event::Status(status)) = status.event else {
        panic!("a status: {status:?}");
    };
    assert_eq!(status.worker_id, mine.0);

    let moved = leader.register(0, 2, "model-b");
    let replaced = next(&mut stream).await;
    let Some(Event::Replaced(replaced)) = replaced.event else {
        panic!("a replacement: {replaced:?}");
    };
    assert_eq!(replaced.old.map(|row| row.id), Some(mine.0));
    assert_eq!(
        replaced.new.map(|row| row.models),
        Some(vec!["model-b".to_owned()])
    );
    let gone = leader.objects.remove(&leader.store, moved, 1);
    gone.expect("removed");
    let again = leader.register(2, 1, "model-a");
    let registered = next(&mut stream).await;
    let Some(Event::Registered(row)) = registered.event else {
        panic!("the next write of the watcher's model: {registered:?}");
    };
    assert_eq!(row.id, again.0);
}

#[tokio::test]
async fn a_watch_of_a_rows_second_model_is_told_its_status() {
    let leader = leader();
    let both = leader.lays(WorkerFacts {
        key: key(0),
        engine: key(0),
        incarnation: 1,
        models: vec!["model-a".to_owned(), "model-b".to_owned()],
        dp_size: 1,
        ..WorkerFacts::default()
    });
    let mut stream = leader.watch(Start::Snapshot, &["model-b"]);
    let page = next(&mut stream).await;
    assert!(matches!(page.event, Some(Event::Snapshot(_))), "{page:?}");
    stand(&leader.objects, &leader.store, both, WorkerStatus::Ready);
    let status = next(&mut stream).await;
    let Some(Event::Status(status)) = status.event else {
        panic!("a status: {status:?}");
    };
    assert_eq!(status.worker_id, both.0);
}

#[tokio::test]
async fn a_stream_that_is_gone_gives_its_slot_to_the_next() {
    let leader = leader();
    for _ in 0..3 {
        let streams: Vec<Watching> = (0..WATCHES_MAX)
            .map(|_| leader.watch(Start::Snapshot, &[]))
            .collect();
        drop(streams);
    }
    assert_eq!(leader.feed.parked.lock().wakers.len(), WATCHES_MAX);
}

#[tokio::test]
async fn a_stream_that_is_gone_is_woken_no_more_and_leaves_one_slot() {
    let leader = leader();
    let id = leader.register(0, 1, "model-a");
    let mut stays = leader.watch(Start::Snapshot, &[]);
    let mut goes = leader.watch(Start::Snapshot, &[]);
    for stream in [&mut stays, &mut goes] {
        next(stream).await;
    }
    turns().await;
    let (stayed, waker) = Woken::waker();
    let (gone, left) = Woken::waker();
    parks(&mut stays, &waker);
    parks(&mut goes, &left);
    drop(goes);
    stand(&leader.objects, &leader.store, id, WorkerStatus::Ready);
    stayed.reads(1).await;
    assert_eq!(gone.wakes(), 0, "a stream that is gone was woken");
    next(&mut stays).await;

    let mut streams = vec![stays];
    streams.extend((0..2).map(|_| leader.watch(Start::Snapshot, &[])));
    for stream in &mut streams[1..] {
        next(stream).await;
    }
    turns().await;
    let wakers: Vec<_> = (0..3).map(|_| Woken::waker()).collect();
    for (stream, (_, waker)) in streams.iter_mut().zip(&wakers) {
        parks(stream, waker);
    }
    leader.register(1, 1, "model-a");
    for (woken, _) in &wakers {
        woken.reads(1).await;
    }
}

#[tokio::test]
async fn a_burst_beside_a_slow_watcher_ends_no_watch_and_loses_no_event() {
    let leader = leader();
    let mut stream = leader.watch(Start::Snapshot, &[]);
    let cut = next(&mut stream).await;
    let burst = 3 * HELD + 7;
    for n in 0..burst {
        leader.register(n, 1, "model-a");
    }
    let mut last = cut.seq;
    for _ in 0..burst {
        let told = next(&mut stream).await;
        assert!(
            matches!(told.event, Some(Event::Registered(_))),
            "a registration: {told:?}"
        );
        assert_eq!(told.seq, last + 1, "an event skipped or told twice");
        last = told.seq;
    }
    parks(&mut stream, Waker::noop());
}

#[tokio::test]
async fn the_word_that_its_replica_left_wakes_a_parked_stream_ahead_of_its_next_entry() {
    let leader = leader();
    let mut stream = leader.watch(Start::Snapshot, &[]);
    next(&mut stream).await;
    turns().await;
    let (woken, waker) = Woken::waker();
    parks(&mut stream, &waker);
    leader.role.send_replace(None);
    woken.reads(1).await;
    leader.register(0, 1, "model-a");
    assert_eq!(last_word(&mut stream).await.code(), Code::Aborted);
    assert!(stream.next().await.is_none(), "the end");
}

#[tokio::test(start_paused = true)]
async fn a_stream_that_waits_on_the_log_is_not_ended_at_the_bound() {
    let leader = leader();
    let mut stream = leader.watch(Start::Snapshot, &[]);
    next(&mut stream).await;
    parks(&mut stream, Waker::noop());
    time::sleep(10 * STALL).await;
    leader.register(0, 1, "model-a");
    let told = next(&mut stream).await;
    assert!(
        matches!(told.event, Some(Event::Registered(_))),
        "a registration: {told:?}"
    );
    leader.register(1, 1, "model-a");
    time::sleep(STALL - Duration::from_secs(1)).await;
    next(&mut stream).await;
}

#[tokio::test]
async fn watches_that_start_at_one_place_share_one_cut_and_a_write_ends_it() {
    let leader = leader();
    leader.register(0, 1, "model-a");
    let kept = || leader.feed.kept().expect("a cut is kept");
    let mut first = leader.watch(Start::Snapshot, &[]);
    let page = next(&mut first).await;
    let cut = kept();
    assert_eq!(cut.at, leader.head());
    assert_eq!((page.seq, page.term), (cut.at.seq, cut.at.term));
    let mut second = leader.watch(Start::Snapshot, &[]);
    assert_eq!(next(&mut second).await, page);
    assert!(Arc::ptr_eq(&cut, &kept()), "the cut is shared");
    leader.feed.let_go();
    assert!(Arc::ptr_eq(&cut, &kept()), "a cut at the head is kept");
    leader.register(1, 1, "model-a");
    next(&mut first).await;
    assert!(leader.feed.rows.lock().is_none(), "a passed cut is let go");
    let mut third = leader.watch(Start::Snapshot, &[]);
    let later = next(&mut third).await;
    assert_eq!(later.seq, leader.head().seq);
    let Some(Event::Snapshot(rows)) = later.event else {
        panic!("a snapshot first");
    };
    assert_eq!(rows.workers.len(), 2);
    assert!(!Arc::ptr_eq(&cut, &kept()), "a cut of the later place");
}

#[tokio::test]
async fn the_last_watch_to_leave_lets_the_kept_cut_go() {
    let leader = leader();
    leader.register(0, 1, "model-a");
    let mut first = leader.watch(Start::Snapshot, &[]);
    let mut second = leader
        .watch_as("gateway-b", Start::Snapshot, &[])
        .expect("another principal's seat");
    next(&mut first).await;
    next(&mut second).await;
    drop(first);
    leader.holds("gateway-a", 0);
    assert!(leader.feed.rows.lock().is_some(), "a watch is open");
    drop(second);
    leader.holds("gateway-b", 0);
    assert!(leader.feed.rows.lock().is_none(), "the last watch left");
}

#[tokio::test]
async fn the_last_watch_to_leave_waits_for_the_kept_cuts_lock() {
    let leader = leader();
    leader.register(0, 1, "model-a");
    let mut stream = leader.watch(Start::Snapshot, &[]);
    next(&mut stream).await;
    let (left, leaves) = mpsc::channel();
    let (going, goes) = mpsc::channel();
    thread::scope(|scope| {
        let held = leader.feed.rows.lock();
        assert!(held.is_some(), "a watch is open");
        scope.spawn(|| {
            let _ = going.send(());
            drop(stream);
            let _ = left.send(());
        });
        // Signal just before drop so the timeout tests whether drop waits for the lock.
        assert_eq!(goes.recv_timeout(Duration::from_secs(10)), Ok(()));
        let early = leaves.recv_timeout(Duration::from_millis(200));
        drop(held);
        assert!(early.is_err(), "the leave did not wait for the lock");
    });
    assert_eq!(leaves.recv_timeout(Duration::from_secs(10)), Ok(()));
    assert!(leader.feed.rows.lock().is_none(), "the last watch left");
}

#[cfg(debug_assertions)]
#[tokio::test]
#[should_panic(expected = "the feed its readers were built over")]
async fn a_source_over_another_feed_than_its_readers_stops_a_debug_build() {
    let (leader, other) = (leader(), leader());
    let source = Source {
        store: Arc::clone(&other.store),
        objects: Arc::clone(&other.objects),
        feed: other.feed.clone(),
        fence: other.elector.fence(),
        role: other.role.subscribe(),
        term: Some(1),
        follows: Arc::clone(&other.sync),
    };
    let _ = open(
        source,
        &leader.readers,
        &told("gateway-a"),
        Start::Snapshot,
        Vec::new(),
    );
}

#[tokio::test]
async fn a_kept_cut_is_named_by_its_place_with_its_term() {
    let leader = leader();
    leader.register(0, 1, "model-a");
    let mut first = leader.watch(Start::Snapshot, &[]);
    let page = next(&mut first).await;
    let kept = leader.head();
    assert_eq!((page.seq, page.term), (kept.seq, kept.term));
    // A restore can reuse the sequence for different rows under another term.
    leader.register(1, 1, "model-a");
    let restored = Position {
        seq: kept.seq,
        term: kept.term + 1,
    };
    leader
        .feed
        .log
        .restart(restored)
        .expect("a place the log takes");
    let mut second = leader.watch(Start::Snapshot, &[]);
    let later = next(&mut second).await;
    assert_eq!((later.seq, later.term), (restored.seq, restored.term));
    let Some(Event::Snapshot(rows)) = later.event else {
        panic!("a snapshot first");
    };
    assert_eq!(rows.workers.len(), 2);
}

#[tokio::test]
async fn a_principal_holds_its_ceiling_of_watches_and_a_dropped_one_gives_its_seat_back() {
    let leader = leader();
    let mut streams: Vec<Watching> = (0..WATCHES_MAX)
        .map(|_| leader.watch(Start::Snapshot, &[]))
        .collect();
    let refused = leader
        .watch_as("gateway-a", Start::Snapshot, &[])
        .expect_err("one watch past the ceiling");
    assert_eq!(
        (refused.code(), refused.message()),
        (
            Code::ResourceExhausted,
            "this principal holds its ceiling of 4 open watches: end one, then watch again"
        )
    );
    let other = leader
        .watch_as("gateway-b", Start::Snapshot, &[])
        .expect("another principal's seat");
    drop(streams.pop());
    leader.holds("gateway-a", WATCHES_MAX - 1);
    let mut again = leader
        .watch_as("gateway-a", Start::Snapshot, &[])
        .expect("the seat given back");
    next(&mut again).await;
    drop((streams, other, again));
    leader.holds("gateway-a", 0);
    leader.holds("gateway-b", 0);
}

#[tokio::test]
async fn the_table_holds_its_ceiling_of_watching_principals() {
    let leader = leader();
    let first = leader
        .watch_as("gateway-a", Start::Snapshot, &[])
        .expect("a seat");
    let _second = leader
        .watch_as("gateway-b", Start::Snapshot, &[])
        .expect("a seat");
    let refused = leader
        .watch_as("gateway-c", Start::Snapshot, &[])
        .expect_err("a third principal");
    assert_eq!(
        (refused.code(), refused.message()),
        (
            Code::ResourceExhausted,
            "this replica holds its ceiling of 2 watching principals: watch again later"
        )
    );
    let again = leader
        .watch_as("gateway-a", Start::Snapshot, &[])
        .expect("a seat in a standing row");
    drop(first);
    leader.holds("gateway-a", 1);
    leader
        .watch_as("gateway-c", Start::Snapshot, &[])
        .expect_err("the row stands while one watch does");
    drop(again);
    leader.holds("gateway-a", 0);
    leader
        .watch_as("gateway-c", Start::Snapshot, &[])
        .expect("the row given back");
}

#[tokio::test(start_paused = true)]
async fn a_watcher_that_takes_nothing_is_ended_at_its_bound_and_no_writer_waits() {
    let leader = leader();
    let mut stream = leader.watch(Start::Snapshot, &[]);
    next(&mut stream).await;
    for n in 0..2 * HELD {
        leader.register(n, 1, "model-a");
    }
    assert_eq!(
        leader.head().seq,
        1 + 2 * u64::try_from(HELD).expect("a count")
    );
    time::sleep(STALL + Duration::from_secs(1)).await;
    assert!(
        stream.next().await.is_none(),
        "the stream ended at its bound, with no error"
    );
    leader.holds("gateway-a", 1);
    drop(stream);
    leader.holds("gateway-a", 0);
}

async fn to_the_last_word(stream: &mut Watching, most: usize) -> (usize, Status) {
    for taken in 0..=most {
        let told = time::timeout(Duration::from_secs(5), stream.next())
            .await
            .expect("an answer within five seconds")
            .expect("the stream is open");
        if let Err(status) = told {
            return (taken, status);
        }
    }
    panic!("more than {most} events ahead of the last word");
}

#[tokio::test(start_paused = true)]
async fn a_stream_left_unread_holds_its_seat_until_its_watcher_lets_it_go() {
    let leader = leader();
    let mut streams: Vec<Watching> = (0..WATCHES_MAX)
        .map(|_| leader.watch(Start::Snapshot, &[]))
        .collect();
    for stream in &mut streams {
        next(stream).await;
    }
    for n in 0..2 * HELD {
        leader.register(n, 1, "model-a");
    }
    time::sleep(STALL + Duration::from_secs(1)).await;
    let refused = leader
        .watch_as("gateway-a", Start::Snapshot, &[])
        .expect_err("a watch past four streams left unread");
    assert_eq!(refused.code(), Code::ResourceExhausted);
    drop(streams.pop());
    leader.holds("gateway-a", WATCHES_MAX - 1);
    leader
        .watch_as("gateway-a", Start::Snapshot, &[])
        .expect("the seat given back");
}

#[tokio::test]
async fn a_batchs_next_entry_is_not_told_after_the_fence_closed() {
    let mut leader = leader();
    let mut stream = leader.watch(Start::Snapshot, &[]);
    next(&mut stream).await;
    let written = 8;
    for n in 0..written {
        leader.register(n, 1, "model-a");
    }
    for _ in 0..3 {
        next(&mut stream).await;
    }
    assert!(leader.elector.release().expect("a release"));
    let (taken, word) = to_the_last_word(&mut stream, written).await;
    assert_eq!(word.code(), Code::Aborted);
    assert_eq!(taken, 0, "an entry in hand told after the fence closed");
    assert!(stream.next().await.is_none(), "the end");
}

#[tokio::test]
async fn a_snapshots_next_page_is_not_handed_after_the_fence_closed() {
    let mut leader = leader();
    let pages = 4;
    for n in 0..pages {
        leader.register_wide(n);
    }
    let mut stream = leader.watch(Start::Snapshot, &[]);
    next(&mut stream).await;
    assert!(leader.elector.release().expect("a release"));
    let (taken, word) = to_the_last_word(&mut stream, pages).await;
    assert_eq!(word.code(), Code::Aborted);
    assert_eq!(taken, 0, "a page handed after the fence closed");
    assert!(stream.next().await.is_none(), "the end");
}

#[tokio::test]
async fn a_watch_whose_term_ended_before_its_start_is_sent_no_snapshot() {
    let mut leader = leader();
    leader.register(0, 1, "model-a");
    assert!(leader.elector.release().expect("a release"));
    let mut stream = leader.watch(Start::Snapshot, &[]);
    assert_eq!(last_word(&mut stream).await.code(), Code::Aborted);
    assert!(stream.next().await.is_none(), "the end");
    assert!(leader.feed.rows.lock().is_none(), "no cut was taken for it");
}

#[tokio::test]
async fn the_word_that_its_replica_left_is_told_ahead_of_an_entry_in_hand() {
    let leader = leader();
    let mut stream = leader.watch(Start::Snapshot, &[]);
    next(&mut stream).await;
    let written = 8;
    for n in 0..written {
        leader.register(n, 1, "model-a");
    }
    next(&mut stream).await;
    leader.role.send_replace(None);
    let (taken, word) = to_the_last_word(&mut stream, written).await;
    assert_eq!(word.code(), Code::Aborted);
    assert_eq!(taken, 0, "an entry in hand told after the word");
    assert!(stream.next().await.is_none(), "the end");
}

#[tokio::test(start_paused = true)]
async fn the_last_word_waits_on_a_watcher_that_takes_nothing_to_its_bound_and_no_longer() {
    let leader = leader();
    let mut stream = leader.watch(Start::Snapshot, &[]);
    next(&mut stream).await;
    leader.register(0, 1, "model-a");
    leader.role.send_replace(None);
    time::sleep(STALL + Duration::from_secs(1)).await;
    assert!(
        stream.next().await.is_none(),
        "the stream ended at its bound, with no word"
    );
}

#[tokio::test(start_paused = true)]
async fn the_last_word_is_told_to_a_watcher_that_comes_back_inside_its_bound() {
    let leader = leader();
    let mut stream = leader.watch(Start::Snapshot, &[]);
    next(&mut stream).await;
    let written = HELD + 8;
    for n in 0..written {
        leader.register(n, 1, "model-a");
    }
    leader.role.send_replace(None);
    time::sleep(STALL / 2).await;
    let (taken, word) = to_the_last_word(&mut stream, written).await;
    assert_eq!(word.code(), Code::Aborted);
    assert_eq!(taken, 0, "an entry told after the word");
    assert!(stream.next().await.is_none(), "the end");
}

#[test]
fn a_tail_waits_behind_no_watch_that_takes_its_cut() {
    let leader = leader();
    let cutting = leader.feed.rows.lock();
    let (done, came_back) = mpsc::channel();
    let feed = leader.feed.clone();
    let tail = thread::spawn(move || {
        feed.let_go();
        done.send(()).ok();
    });
    came_back
        .recv_timeout(Duration::from_secs(5))
        .expect("the tail came back while a watch held the lock");
    drop(cutting);
    tail.join().expect("the tail's thread");
}

#[test]
fn the_draw_is_made_wherever_the_lease_lives() {
    for place in [LeasePlace::Process, LeasePlace::File("lease".into())] {
        let first = journaled(&place, 1).1.head();
        assert!(
            first.seq != 0 && first.term == 0,
            "a drawn start: {first:?}"
        );
    }
}

#[tokio::test]
async fn a_write_of_another_model_ends_a_stream_after_the_fence_closed() {
    let mut leader = leader();
    let mut stream = leader.watch(Start::Snapshot, &["model-b"]);
    next(&mut stream).await;
    assert!(leader.elector.release().expect("a release"));
    leader.register(0, 1, "model-a");
    assert_eq!(last_word(&mut stream).await.code(), Code::Aborted);
    assert!(stream.next().await.is_none(), "the end");
}

#[tokio::test]
async fn the_word_told_before_a_streams_first_turn_ends_it() {
    let leader = leader();
    let mut stream = leader.watch(Start::Snapshot, &[]);
    leader.role.send_replace(None);
    assert_eq!(last_word(&mut stream).await.code(), Code::Aborted);
    assert!(stream.next().await.is_none(), "the end");
}

#[tokio::test]
async fn the_word_told_again_ends_a_stream_that_started_under_it() {
    let leader = leader();
    leader.role.send_replace(None);
    let mut stream = leader.watch(Start::Snapshot, &[]);
    let page = next(&mut stream).await;
    assert!(matches!(page.event, Some(Event::Snapshot(_))), "{page:?}");
    leader.role.send_replace(None);
    assert_eq!(last_word(&mut stream).await.code(), Code::Aborted);
    assert!(stream.next().await.is_none(), "the end");
}

#[tokio::test]
async fn a_write_that_lands_while_a_snapshot_is_handed_over_is_told_after_it() {
    let leader = leader();
    let pages = 4;
    for n in 0..pages {
        leader.register_wide(n);
    }
    let mut stream = leader.watch(Start::Snapshot, &[]);
    let first = next(&mut stream).await;
    assert!(
        matches!(first.event, Some(Event::Snapshot(_))),
        "a page of the snapshot"
    );
    let id = leader.register(0, 1, "model-a");
    for _ in 1..pages {
        let page = next(&mut stream).await;
        assert!(
            matches!(page.event, Some(Event::Snapshot(_))),
            "a page of the snapshot"
        );
    }
    let told = next(&mut stream).await;
    let Some(Event::Registered(row)) = &told.event else {
        panic!("the write after the cut: {told:?}");
    };
    assert_eq!(row.id, id.0);
}

#[tokio::test(start_paused = true)]
async fn a_resumed_watch_reports_caught_up_only_when_held_with_no_pending_events() {
    let leader = leader();
    leader.register(0, 1, "model-a");
    let held = leader.head();

    assert!(!leader.watch(Start::Snapshot, &[]).caught_up());
    assert!(leader.watch(Start::After(held), &[]).caught_up());

    leader.feed.log.generation(None, 1);
    assert!(
        leader.watch(Start::After(held), &[]).caught_up(),
        "non-worker log entries after held position keep resumed watch caught up"
    );

    leader.register(1, 1, "model-a");
    assert!(
        !leader.watch(Start::After(held), &[]).caught_up(),
        "pending worker event after held position is not caught up"
    );
    assert!(leader.watch(Start::After(leader.head()), &[]).caught_up());

    let unheld = Position {
        term: held.term + 1,
        ..held
    };
    assert!(!leader.watch(Start::After(unheld), &[]).caught_up());

    let restarted = fresh(9_000);
    assert!(
        !restarted.watch(Start::After(held), &[]).caught_up(),
        "restarted controller with unproven list must not report caught up"
    );
}

#[tokio::test(start_paused = true)]
async fn a_resumed_watch_reports_caught_up_before_the_role_notification_lands() {
    let mut leader = leader();
    leader.register(0, 1, "model-a");
    let held = leader.head();

    leader.role.send_replace(None);
    let mut stream = leader.watch(Start::After(held), &[]);
    assert!(
        stream.caught_up(),
        "delayed leadership role notification must not withhold caught-up while the fence leads"
    );

    leader.role.send_replace(None);
    assert!(
        !stream.caught_up(),
        "post-open role loss must withhold caught-up"
    );
    assert_eq!(last_word(&mut stream).await.code(), Code::Aborted);
    assert!(stream.next().await.is_none());

    leader.role.send_replace(Some(1));
    let closed = leader.watch(Start::After(held), &[]);
    assert!(leader.elector.release().expect("release"));
    assert!(
        !closed.caught_up(),
        "closed fence must withhold caught-up even before role updates"
    );
}

#[tokio::test]
async fn policy_reload_tells_live_watch_and_replays_to_resumed_watch_on_signal_change() {
    use tokio::time::timeout;

    use crate::{
        document::spec::PolicySpec,
        engine::view::WireModes,
        service::controller::policy::generations::{Format, Generations},
        stages::registry::StageRegistry,
        worker_host::DISCOVERY,
    };

    let leader = leader();
    let url = key(1);
    let facts = WorkerFacts {
        key: url.clone(),
        engine: url.clone(),
        models: vec!["model-a".to_owned()],
        wire_modes: WireModes::GRPC,
        ..WorkerFacts::default()
    };
    let maker = Registrant::provider(DISCOVERY, &url).expect("provider");
    leader
        .objects
        .upsert(&leader.store, facts, maker)
        .expect("worker registered");
    let before_rev = leader.objects.read_row_under(&url).expect("row").revision;

    let mut live = leader.watch(Start::Snapshot, &[]);
    let snap = next(&mut live).await;
    let before_reload = Position {
        seq: snap.seq,
        term: snap.term,
    };
    let Event::Snapshot(page) = snap.event.expect("snapshot event") else {
        panic!("expected snapshot page");
    };
    assert!(page.last && page.workers.len() == 1);
    assert!(!page.workers[0].signals.as_ref().expect("signals").events);

    let lag = Lag::new(Duration::ZERO).1;
    let generations = Generations::stating(
        Arc::clone(&leader.store),
        Arc::new(StageRegistry::builtin()),
        Arc::clone(&leader.objects),
        Some(leader.elector.fence()),
        lag,
        None,
    );
    let mut spec = PolicySpec::preset("cache_aware").expect("preset");
    spec.generation = 0;
    let yaml = serde_yaml::to_string(&spec).expect("yaml").into_bytes();
    generations.apply(yaml, Format::Yaml).expect("apply");

    let told = timeout(Duration::from_secs(5), next(&mut live))
        .await
        .expect("live watch must receive signal change");
    let Event::Relabelled(row) = told.event.expect("relabelled event") else {
        panic!("expected Relabelled on live watch");
    };
    assert_eq!(row.url, url);
    assert_eq!(row.revision, before_rev + 1);
    assert!(row.signals.expect("signals").events);

    let mut resumed = leader.watch(Start::After(before_reload), &[]);
    assert!(
        !resumed.caught_up(),
        "resumed watch from before reload must not report caught up"
    );
    let replayed = timeout(Duration::from_secs(5), next(&mut resumed))
        .await
        .expect("resumed watch must replay signal change");
    let Event::Relabelled(replayed_row) = replayed.event.expect("replayed event") else {
        panic!("expected Relabelled on resumed watch");
    };
    assert_eq!(replayed_row.url, url);
    assert_eq!(replayed_row.revision, before_rev + 1);
    assert!(replayed_row.signals.expect("signals").events);
}

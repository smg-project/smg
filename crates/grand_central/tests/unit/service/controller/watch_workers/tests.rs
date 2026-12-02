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
            election::{ElectionObservation, Leadership, LeasePlace},
            gateways::tests::PATIENT,
            membership::tests::Logged,
            principal::{tests::told, Principal},
            readiness::{tests::detached, Phase},
            replication::{journaled, tests::journaled_from, FIRST_PLACES, WATCHED_EVENTS},
            service::Follows,
            standby::{Follower, Lag, LagWriter},
            tell_role, worker_wire,
        },
        elector::{Elector, TickOutcome},
        proto::{self, worker_event::Event},
        replication::{Entry, Event as Written},
    },
    store::{
        Journal, MembershipChange, MemoryStore, Position, Registrant, StoreCheckpoint, WorkerFacts,
        WorkerPatch, WorkerRow, WorkerStatus,
    },
    worker_host::{tests::stand, Members, Objects},
};

impl Feed {
    /// The kept cut, for a case.
    pub(in crate::service::controller) fn kept(&self) -> Option<Arc<StoreCheckpoint>> {
        self.rows.lock().clone()
    }
}

impl Readers {
    /// The snapshots' turn, for a case that fills it or holds it.
    pub(in crate::service::controller) fn snapshots(&self) -> &SerialTurn {
        &self.snapshots
    }

    /// The watches `by` holds open.
    fn open_of(&self, by: &Principal) -> usize {
        self.held.lock().get(&by.gateway()).copied().unwrap_or(0)
    }
}

/// A replica that leads under term 1, its store standing in that term.
struct Leader {
    store: Arc<MemoryStore>,
    /// The holder a watch's first copy is cut from. A case writes its
    /// rows through it, as a registration call does.
    objects: Arc<Objects<Members>>,
    feed: Feed,
    elector: Elector,
    role: watch::Sender<Option<u64>>,
    /// Who reads it: a table of two principals, and a snapshots' turn
    /// that no case of this module takes.
    readers: Arc<Readers>,
    /// What a watch under no term would ask. This replica follows nobody
    /// and its lag holds no frame, so the answer is the refusal: a watch
    /// under a term never asks.
    sync: Arc<Follows>,
}

/// The identities the kit's two replicas elect under.
const LEADER: &str = "controller-0@127.0.0.1:1";
const STANDBY: &str = "controller-1@127.0.0.1:2";

/// What a kit's replica knows of who leads and of its own sync, with
/// the two writers a case says them through.
struct Sight {
    /// The election's sight of the lease, as a case says it.
    standing: watch::Sender<ElectionObservation>,
    /// The lag's one writer: a case says that a frame of the leader's
    /// landed at the head, or forgets it as the standby's loop does.
    lag: LagWriter,
    /// That lag's reader, for a readiness over it.
    lagged: Arc<Lag>,
    /// Whether the replica follows its leader in sync, as its watches
    /// under no term ask at each step.
    sync: Arc<Follows>,
}

/// The sight of the replica `elector` stands for, over `feed`'s log. Its
/// lag reads synced for `within` behind a frame, and holds none until
/// its writer says one.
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
    let sync = Follows::of(lead, Arc::clone(&lagged));
    Sight {
        standing,
        lag,
        lagged,
        sync,
    }
}

/// The election's sight of a lease that `holder` holds under `term`.
fn lease_names(holder: &str, term: u64) -> ElectionObservation {
    ElectionObservation {
        holder: holder.to_owned(),
        term,
        looked: true,
    }
}

fn leader() -> Leader {
    leading(journaled_from(&LeasePlace::Process, 0))
}

/// A replica over a store that takes the lease now: the store enters
/// term 1 after whatever was written to it before. The candidate is
/// alone over its lease, so each take of the kit leads at once.
fn leading((store, feed): (Arc<MemoryStore>, Feed)) -> Leader {
    // A lease no case outlasts: the fence closes when a case lets the
    // lease go, never by the clock of a held host.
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

    /// `by`'s open watches read `want` at this instant: a stream's seat
    /// goes back at its drop itself, with no turn of the runtime.
    fn holds(&self, by: &str, want: usize) {
        assert_eq!(self.readers.open_of(&told(by)), want, "{by}'s watches");
    }

    /// A registration of `facts` through the holder: the row's id.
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

    /// A row whose URL alone passes half a page's bytes: it goes alone
    /// in a snapshot's page.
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

/// A replica that does not lead, over a lease another replica can take:
/// its applier lands a leader's events on its own store, log and worker
/// objects. Its candidate held term 1 once and let it go, so its fence is
/// closed and its next take is term 2, above the term of the kit's leader.
/// It is synced at its start: its lease names the kit's leader, and a
/// frame of that leader stands at its head.
struct Standby {
    store: Arc<MemoryStore>,
    objects: Arc<Objects<Members>>,
    feed: Feed,
    follower: Follower,
    elector: Elector,
    role: watch::Sender<Option<u64>>,
    readers: Arc<Readers>,
    /// The election's sight of the lease, as a case says it.
    standing: watch::Sender<ElectionObservation>,
    /// The lag's one writer: a case says that a frame of the leader's
    /// landed at the head, or forgets it as the standby's loop does.
    lag: LagWriter,
    /// That lag's reader, for a readiness over it.
    lagged: Arc<Lag>,
    /// Whether this replica follows its leader in sync, as its watches
    /// ask at each step.
    sync: Arc<Follows>,
}

/// The bound a kit's standby reads synced under. No case outlasts it:
/// the sync ends when a case forgets the frame, never by the clock of a
/// held host.
const SYNCED: Duration = Duration::from_secs(3600);

/// A bound a case waits out: short, and long against a host that is held
/// between a frame and the poll behind it.
const BRIEF: Duration = Duration::from_millis(200);

fn standby() -> Standby {
    standby_within(SYNCED)
}

/// A standby whose sync lapses `within` behind its last frame at the head.
fn standby_within(within: Duration) -> Standby {
    let (store, feed) = journaled(&LeasePlace::File("shared".into()), 1);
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
    /// Applies what `leader`'s log holds after this replica's place, an
    /// event a batch, as a standby's stream hands them to its applier. A
    /// standby that applied nothing starts at the leader's first write.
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

    /// Applies one entry of a leader's log, in a batch of its own that
    /// states it as the leader's head.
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

    /// A watch as a standby admits it: under no term.
    fn watch(&self, start: Start, models: &[&str]) -> Watching {
        let opened = self.opens(self.role.subscribe(), start, models);
        opened.expect("a seat for the watch")
    }

    /// The same, told its replica's role by `role`: the kit's own word,
    /// or the word of a teller that a case runs. A principal past its
    /// ceiling of watches is refused.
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

    /// When this standby's sync lapses with no further frame, by one read
    /// of its lag: none once it has lapsed.
    fn lapse(&self) -> Option<Instant> {
        let read = self.lagged.read(Instant::now());
        read.and_then(|(_, lapse)| lapse.instant())
    }
}

/// A waker that counts its wakes.
#[derive(Default)]
pub(crate) struct Woken(AtomicUsize);

impl Wake for Woken {
    fn wake(self: Arc<Self>) {
        self.0.fetch_add(1, Ordering::SeqCst);
    }
}

impl Woken {
    /// A counting waker, and its count.
    pub(crate) fn waker() -> (Arc<Self>, Waker) {
        let woken = Arc::new(Self::default());
        (Arc::clone(&woken), Waker::from(woken))
    }

    pub(crate) fn wakes(&self) -> usize {
        self.0.load(Ordering::SeqCst)
    }

    /// The count reads `want` within a bound of the runtime's turns:
    /// the feed's task wakes the parked streams at its next one.
    async fn reads(&self, want: usize) {
        for _ in 0..10_000 {
            if self.wakes() == want {
                return;
            }
            tokio::task::yield_now().await;
        }
        assert_eq!(self.wakes(), want, "the wakes of the parked stream");
    }

    /// The count passes `seen` within five seconds of the clock: a word
    /// told at an instant of the clock wakes the parked stream there.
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

/// One poll of `stream` under `waker`: what it has for its watcher at
/// this instant, with no turn of the runtime.
fn poll(stream: &mut Watching, waker: &Waker) -> Poll<Option<Result<proto::WorkerEvent, Status>>> {
    Pin::new(stream).poll_next(&mut Context::from_waker(waker))
}

/// A hundred turns of the runtime: every task that could run has run.
/// A feed's task starts with one wake kept from the writes before its
/// first watch, and spends it here.
async fn turns() {
    for _ in 0..100 {
        tokio::task::yield_now().await;
    }
}

/// `stream` has nothing for its watcher at this instant: it parks
/// `waker` with its feed.
fn parks(stream: &mut Watching, waker: &Waker) {
    assert!(
        poll(stream, waker).is_pending(),
        "the stream had something for its watcher"
    );
}

/// The stream's next event, which the case expects within five seconds.
async fn next(stream: &mut Watching) -> proto::WorkerEvent {
    time::timeout(Duration::from_secs(5), stream.next())
        .await
        .expect("an event within five seconds")
        .expect("the stream is open")
        .expect("an event, not a status")
}

/// The status that ends the stream, which the case expects within five
/// seconds.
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
    // A place under no term is asked of the log, which holds none.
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
    // A row whose URL holds `bytes`: the wire tells a URL twice.
    fn row(bytes: usize) -> WorkerRow {
        WorkerRow {
            id: WorkerId(7),
            facts: WorkerFacts {
                key: "u".repeat(bytes),
                ..WorkerFacts::default()
            },
            status: WorkerStatus::Ready,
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
    // Rows past the door's bound of 16,384 bytes: a full page of them
    // would pass a page's bytes, so the page ends where they fit.
    let fat = row(8_192);
    let framed = message::encoded_len(1, &worker_wire::row(&fat));
    assert!(framed > 16_384 && PAGE * framed > PAGE_BYTES);
    let held = PAGE_BYTES / framed;
    assert_eq!(paged(&vec![fat; PAGE]), [held, PAGE - held]);
    // A row past a page's bytes goes alone.
    assert_eq!(paged(&[row(16), row(PAGE_BYTES), row(16)]), [1, 1, 1]);
}

#[tokio::test]
async fn a_snapshot_is_paged_at_one_place_and_its_last_page_is_marked() {
    let leader = leader();
    // An empty fleet is one empty page, marked last, at the term's start.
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
    // Every row of the store once, by registration key.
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
    // The status change moved no revision: the patch names the one the
    // registration gave.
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

    // One position a write, in the store's order, under the term; the
    // epochs are the store's.
    let told = [&cut, &registered, &ready, &relabelled, &removed];
    assert!(told.windows(2).all(|pair| pair[1].seq == pair[0].seq + 1));
    assert!(told.iter().all(|event| event.term == 1));
    assert_eq!(
        told.map(|event| event.membership_epoch),
        [0, 1, 2, 3, 4],
        "an epoch a write"
    );
}

/// A membership entry the wire has no form for is told to no watch. The
/// store writes none; one that lands is logged once a replica, whatever
/// the count of streams that read it, and the tail goes on with the
/// write after it. One that names no row is logged as one that names
/// one is, and so is one of a later term whose number a restart of the
/// log left under the last one logged.
#[tokio::test]
async fn a_membership_entry_with_no_wire_form_is_logged_once_and_told_to_no_watch() {
    // The case's own subscriber keeps this thread's lines, a second one
    // registered beside it, as in the door's audit case.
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
    // Two shapes the store never tells, written here by the journal's
    // own calls: a removal that names no row at all, and a replacement
    // that names no row it took out.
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

    // The log starts again at a lower number and the store takes a
    // later term: an entry there is under the last one logged by its
    // number and past it by its term.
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

/// Where the lease lives in the process a term is taken again at each
/// start, and each run's log starts at a place of its own. A watcher
/// that resumes at a place of the run before is no reader of this
/// run's log, whether that place lies under this run's first or ahead
/// of its head: it is told to start again, and no place holds it. The
/// kit's leader leads a list that is not unproven. A fresh run's is, and
/// holds such a watcher for the list's sake: the cases that follow.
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

/// A leader as a controller's fresh run stands, its log starting after
/// `first`: the replica took its first lead over a store with no row,
/// which leaves its list unproven.
fn fresh(first: u64) -> Leader {
    let (store, feed) = journaled_from(&LeasePlace::Process, first);
    // The election's report tells the store a take ahead of its term.
    store.lead_taken(clock());
    leading((store, feed))
}

/// The place a watcher holds of the run before: one this run's log, which
/// starts after 9,000, does not hold.
fn place_of_the_run_before() -> Position {
    let before = leading(journaled_from(&LeasePlace::Process, 1_000));
    before.register(0, 1, "model-a");
    before.head()
}

/// The case's clock, as a stream's step and the feed's task read it.
fn clock() -> Instant {
    time::Instant::now().into_std()
}

/// A quarter of the time between two looks of the feed's task. A case
/// writes and reads at quarters, so that none of its instants is one of
/// that task's looks.
const QUARTER: Duration = Duration::from_millis(250);

/// A fresh run leads a list nobody has proven, and a watcher that
/// resumes there from a place of the run before holds a proven one. Its
/// stream is held, open and silent, while no row stands and while a row
/// waits for its verdict. It is told to start again once the rows have
/// read proven for the settle time, and not before. From its first held
/// step to that word the leader decides nothing, whether a held stream
/// stands or was cut.
#[tokio::test(start_paused = true)]
async fn a_fresh_leader_holds_a_watch_of_the_run_before_until_its_rows_are_proven_and_settled() {
    let held = place_of_the_run_before();
    let run = fresh(9_000);
    assert!(!run.store.decides_nothing(clock()), "no watch is held yet");
    let mut stream = run.watch(Start::After(held), &[]);
    parks(&mut stream, Waker::noop());
    assert!(run.store.decides_nothing(clock()));
    // The held stream is cut and its watcher dials again: the word stood
    // through the gap, and the next stream is held as the first was.
    drop(stream);
    assert!(run.store.decides_nothing(clock()));
    let mut stream = run.watch(Start::After(held), &[]);
    parks(&mut stream, Waker::noop());

    // The run's first registration lands and waits for its verdict,
    // longer than the settle time.
    time::sleep(QUARTER).await;
    let id = run.register(1, 1, "model-a");
    time::sleep(SETTLE + LOOK + 2 * QUARTER).await;
    parks(&mut stream, Waker::noop());
    // The verdict lands. The rows read proven, and have not for the
    // settle time: the first look behind a write is one look behind it.
    stand(&run.objects, &run.store, id, WorkerStatus::Ready);
    time::sleep(SETTLE + 2 * QUARTER).await;
    parks(&mut stream, Waker::noop());
    assert!(run.store.decides_nothing(clock()));
    // The next look finds them settled.
    time::sleep(LOOK).await;
    let floor = run.feed.log.floor();
    let word = next(&mut stream).await;
    assert_eq!(
        word.event,
        Some(Event::SnapshotRequired(proto::SnapshotRequired {
            oldest_seq: floor.seq + 1,
        }))
    );
    assert!(stream.next().await.is_none(), "one word, then the end");
    assert!(!run.store.decides_nothing(clock()));
}

/// The word's bound ends the hold whatever the rows read. A watcher held
/// while a row still waits for its verdict, or while no row stands, is
/// told to start again at the bound, and the leader decides from there.
#[tokio::test(start_paused = true)]
async fn a_held_watch_is_told_to_start_again_at_the_bound_whatever_the_rows_read() {
    for registers in [true, false] {
        let held = place_of_the_run_before();
        let run = fresh(9_000);
        let mut stream = run.watch(Start::After(held), &[]);
        parks(&mut stream, Waker::noop());
        time::sleep(QUARTER).await;
        if registers {
            run.register(1, 1, "model-a");
        }
        // Inside the bound by more than a look: held.
        time::sleep(MemoryStore::UNPROVEN_FOR - LOOK - 2 * QUARTER).await;
        parks(&mut stream, Waker::noop());
        assert!(run.store.decides_nothing(clock()), "{registers}");
        // Past it by a look: the look at the bound woke the stream.
        time::sleep(2 * LOOK).await;
        let word = next(&mut stream).await;
        assert!(
            matches!(word.event, Some(Event::SnapshotRequired(_))),
            "{registers}: {word:?}"
        );
        assert!(stream.next().await.is_none(), "one word, then the end");
        assert_eq!(run.store.list_proof(), None, "the rows proved nothing");
        assert!(!run.store.decides_nothing(clock()), "{registers}");
    }
}

/// A watcher's waker that polls its stream again inside the wake, as a
/// runtime's other thread may while the feed's task still passes its
/// wakes. It keeps what the stream told. Once, at its first wake at or
/// behind the instant of `leap`, it moves the clock on by `leap`'s time
/// behind that poll: the stream then stands parked ahead of the task's
/// next line.
struct PollsAgain {
    stream: Mutex<Watching>,
    leap: Mutex<Option<(time::Instant, Duration)>>,
    told: Mutex<Vec<Option<Result<proto::WorkerEvent, Status>>>>,
    heard: Notify,
}

impl Wake for PollsAgain {
    fn wake(self: Arc<Self>) {
        let waker = Waker::from(Arc::clone(&self));
        if let Poll::Ready(told) = poll(&mut self.stream.lock(), &waker) {
            self.told.lock().push(told);
            self.heard.notify_one();
            return;
        }
        let now = time::Instant::now();
        let due = self.leap.lock().take_if(|(at, _)| now >= *at);
        if let Some((_, by)) = due {
            // Nothing can wait inside a wake. `advance` moves the paused
            // clock at its first poll, and waits only to let timers run.
            let _ = Future::poll(
                pin!(time::advance(by)),
                &mut Context::from_waker(Waker::noop()),
            );
            assert_eq!(now.elapsed(), by, "the clock moved");
        }
    }
}

/// The look that finds the bound passed is made whatever the clock reads
/// when the feed's task turns. A held stream is woken by the last look
/// ahead of the bound and polled inside that wake, as on a runtime's
/// other thread: it reads the hold and parks behind the task's wake. The
/// bound passes ahead of the task's next turn, which finds the word no
/// longer unproven by the clock. The task looks all the same, turns the
/// word and wakes the stream: its watcher is told to start again by that
/// wake alone, with no write and no poll of the case's.
#[tokio::test(start_paused = true)]
async fn a_stream_that_parks_behind_the_last_wake_ahead_of_the_bound_is_woken_behind_it() {
    let held = place_of_the_run_before();
    let run = fresh(9_000);
    let taken = time::Instant::now();
    // The task's looks fall a quarter behind each second of the word.
    time::sleep(QUARTER).await;
    let polls = Arc::new(PollsAgain {
        stream: Mutex::new(run.watch(Start::After(held), &[])),
        leap: Mutex::new(Some((taken + MemoryStore::UNPROVEN_FOR - LOOK, LOOK))),
        told: Mutex::default(),
        heard: Notify::new(),
    });
    let waker = Waker::from(Arc::clone(&polls));
    parks(&mut polls.stream.lock(), &waker);
    let heard = time::timeout(2 * MemoryStore::UNPROVEN_FOR, polls.heard.notified());
    heard
        .await
        .expect("a held stream is woken behind the bound with no write");
    assert!(polls.leap.lock().is_none(), "the clock leapt in a wake");
    let told = std::mem::take(&mut *polls.told.lock());
    let [Some(Ok(word))] = told.as_slice() else {
        panic!("one word: {told:?}");
    };
    assert!(
        matches!(word.event, Some(Event::SnapshotRequired(_))),
        "{word:?}"
    );
}

/// The feed's task reads the word's bound at every turn, whatever woke it.
/// A list written more often than a look puts every look off, so the task
/// makes none. The first write behind the bound turns the word all the
/// same: its wake tells a held watch to start again, and the task owes no
/// look from there.
#[tokio::test(start_paused = true)]
async fn a_list_written_more_often_than_a_look_is_proven_at_the_first_write_behind_its_bound() {
    let held = place_of_the_run_before();
    let run = fresh(9_000);
    let taken = time::Instant::now();
    let polls = Arc::new(PollsAgain {
        stream: Mutex::new(run.watch(Start::After(held), &[])),
        leap: Mutex::default(),
        told: Mutex::default(),
        heard: Notify::new(),
    });
    parks(&mut polls.stream.lock(), &Waker::from(Arc::clone(&polls)));
    // A verdict lands twice a look, at quarters: none at the bound itself.
    time::sleep(QUARTER).await;
    let id = run.register(1, 1, "model-a");
    let mut ready = false;
    let mut write = || {
        ready = !ready;
        let to = [WorkerStatus::NotReady, WorkerStatus::Ready][usize::from(ready)];
        stand(&run.objects, &run.store, id, to);
    };
    while taken.elapsed() + LOOK / 2 < MemoryStore::UNPROVEN_FOR {
        time::sleep(LOOK / 2).await;
        write();
    }
    // The last write ahead of the bound had its turn: no look was made.
    turns().await;
    let last = time::Instant::now();
    assert!(run.store.list_owes_a_look(), "each write put the look off");
    assert!(polls.told.lock().is_empty(), "held ahead of the bound");

    time::sleep(LOOK / 2).await;
    write();
    turns().await;
    assert!(
        last.elapsed() < LOOK,
        "no look's time passed since that write"
    );
    assert!(
        taken.elapsed() > MemoryStore::UNPROVEN_FOR,
        "behind the bound"
    );
    let told = std::mem::take(&mut *polls.told.lock());
    let [Some(Ok(word))] = told.as_slice() else {
        panic!("one word: {told:?}");
    };
    assert!(
        matches!(word.event, Some(Event::SnapshotRequired(_))),
        "{word:?}"
    );
    assert!(
        !run.store.list_owes_a_look(),
        "the write's turn read the bound and turned the word"
    );
}

/// A watch that asks for a snapshot is never held, and neither is one
/// that resumes at a place this run's log holds. Under an unproven list
/// each is answered as ever, and turns no word: the leader decides.
#[tokio::test(start_paused = true)]
async fn a_snapshots_start_and_a_resume_this_log_holds_are_not_held_under_an_unproven_list() {
    let run = fresh(9_000);
    run.register(0, 1, "model-a");
    let held = run.head();
    let mut first = run.watch(Start::Snapshot, &[]);
    let page = next(&mut first).await;
    let Some(Event::Snapshot(rows)) = page.event else {
        panic!("a snapshot first: {page:?}");
    };
    assert_eq!(rows.workers.len(), 1);
    let second = run.register(1, 1, "model-a");
    let mut resumed = run.watch(Start::After(held), &[]);
    let event = next(&mut resumed).await;
    let Some(Event::Registered(row)) = &event.event else {
        panic!("the write after the held place: {event:?}");
    };
    assert_eq!((row.id, event.seq), (second.0, held.seq + 1));
    let now = clock();
    assert!(run.store.list_unproven(now) && !run.store.decides_nothing(now));
}

/// The hold is for a place of another history alone. A watcher of this
/// run that the ring let go while the list is unproven holds this run's
/// list, an older copy. It is told to start again at once, as ever, and
/// turns no word: the leader decides. A place the log cannot tell is
/// held as another history's: one before the place its line started at,
/// one past its head, one under no term. The first of them turns the
/// word, and a watcher of this run is told at once beside it still.
#[tokio::test(start_paused = true)]
async fn a_watcher_of_this_run_that_the_ring_let_go_is_not_held_under_an_unproven_list() {
    /// `run` tells a watcher that resumes from `held` to start again at
    /// its first step.
    async fn told_at_once(run: &Leader, held: Position) {
        let floor = run.feed.log.floor();
        let mut stream = run.watch(Start::After(held), &[]);
        let word = next(&mut stream).await;
        assert_eq!(
            word.event,
            Some(Event::SnapshotRequired(proto::SnapshotRequired {
                oldest_seq: floor.seq + 1,
            }))
        );
        assert!(stream.next().await.is_none(), "one word, then the end");
    }

    let run = fresh(9_000);
    let id = run.register(0, 1, "model-a");
    let held = run.head();
    // The ring turns over: more writes than it retains.
    for flip in 0..WATCHED_EVENTS + 2 {
        let status = if flip % 2 == 0 {
            WorkerStatus::Ready
        } else {
            WorkerStatus::NotReady
        };
        stand(&run.objects, &run.store, id, status);
    }
    assert!(
        held.seq < run.feed.log.floor().seq,
        "the ring let the place go"
    );
    let now = clock();
    assert!(run.store.list_unproven(now), "the list is unproven still");
    told_at_once(&run, held).await;
    assert!(run.store.list_unproven(now) && !run.store.decides_nothing(now));

    let term = held.term;
    let before_the_start = Position { seq: 8_999, term };
    let past_the_head = Position {
        seq: run.head().seq + 1,
        term,
    };
    let under_no_term = Position {
        seq: held.seq,
        term: 0,
    };
    for lost in [before_the_start, past_the_head, under_no_term] {
        let mut stream = run.watch(Start::After(lost), &[]);
        parks(&mut stream, Waker::noop());
        assert!(run.store.decides_nothing(clock()), "{lost:?}");
    }
    told_at_once(&run, held).await;
}

/// The feed's task looks from its start, held watch or none. A list that
/// was proven and settled before a watcher of the run before resumed
/// holds no stream: the watcher is told to start again at once, and the
/// leader decided throughout.
#[tokio::test(start_paused = true)]
async fn a_list_proven_before_a_watcher_resumes_holds_no_watch() {
    let held = place_of_the_run_before();
    let run = fresh(9_000);
    let id = run.register(1, 1, "model-a");
    stand(&run.objects, &run.store, id, WorkerStatus::Ready);
    // A watch that asks for a snapshot starts the feed's task.
    let mut first = run.watch(Start::Snapshot, &[]);
    next(&mut first).await;
    time::sleep(SETTLE + LOOK + QUARTER).await;
    assert!(!run.store.list_unproven(clock()));
    let mut stream = run.watch(Start::After(held), &[]);
    let word = next(&mut stream).await;
    assert!(
        matches!(word.event, Some(Event::SnapshotRequired(_))),
        "{word:?}"
    );
    assert!(!run.store.decides_nothing(clock()));
}

/// A lead that ends under the hold ends the held stream as it ends any
/// other: the role's word wakes it, and it is told that its replica no
/// longer leads.
#[tokio::test(start_paused = true)]
async fn a_lead_that_ends_under_the_hold_ends_the_held_stream() {
    let held = place_of_the_run_before();
    let run = fresh(9_000);
    let mut stream = run.watch(Start::After(held), &[]);
    turns().await;
    let (woken, waker) = Woken::waker();
    parks(&mut stream, &waker);
    run.role.send_replace(None);
    woken.reads(1).await;
    let ended = last_word(&mut stream).await;
    assert_eq!(
        (ended.code(), ended.message()),
        (
            Code::Aborted,
            "this replica no longer leads under the watch's term"
        )
    );
}

/// A standby that takes the lead holds its leader's rows, so its list is
/// proven at the take, a row that waits for its verdict and all. A
/// watcher that resumes there from a place its log does not hold is told
/// to start again at once, as ever, and the new leader decides.
#[tokio::test]
async fn a_standby_that_takes_the_lead_over_its_leaders_rows_holds_no_watch() {
    let leader = leader();
    leader.register(0, 1, "model-a");
    let mut standby = standby();
    standby.follows(&leader);
    assert_eq!(
        standby.elector.tick(Instant::now()).expect("a tick"),
        TickOutcome::Acquired { term: 2 }
    );
    // The election's report tells the store a take ahead of its term.
    let taken = clock();
    standby.store.lead_taken(taken);
    standby.store.set_term(2);
    standby.lag.forget();
    standby.role.send_replace(Some(2));
    let source = Source {
        store: Arc::clone(&standby.store),
        objects: Arc::clone(&standby.objects),
        feed: standby.feed.clone(),
        fence: standby.elector.fence(),
        role: standby.role.subscribe(),
        term: Some(2),
        follows: Arc::clone(&standby.sync),
    };
    let lost = Position {
        seq: standby.feed.log.head().seq + 5,
        term: 2,
    };
    let start = Start::After(lost);
    let opened = open(
        source,
        &standby.readers,
        &told("gateway-a"),
        start,
        Vec::new(),
    );
    let mut stream = opened.expect("a seat for the watch");
    let word = next(&mut stream).await;
    assert!(
        matches!(word.event, Some(Event::SnapshotRequired(_))),
        "{word:?}"
    );
    assert!(!standby.store.list_unproven(taken) && !standby.store.decides_nothing(taken));
}

/// The rows are settled once they have read proven at one epoch for the
/// settle time. An epoch that moved starts the time again, and so does a
/// look that finds no proof.
#[test]
fn the_rows_are_settled_once_they_read_proven_at_one_epoch_for_the_settle_time() {
    let start = Instant::now();
    let at = |looks: u32| start + looks * LOOK;
    let short = SETTLE - Duration::from_millis(1);
    let mut looks = Looks::default();
    assert!(!looks.settled(None, at(0)), "no proof");
    assert!(!looks.settled(Some(7), at(1)), "the first sight of it");
    assert!(!looks.settled(Some(7), at(1) + short));
    // A row or a status was written: the time starts again.
    assert!(!looks.settled(Some(8), at(1) + SETTLE));
    assert!(!looks.settled(Some(8), at(1) + SETTLE + short));
    // A row waits for its verdict: what was seen is forgotten.
    assert!(!looks.settled(None, at(20)));
    assert!(!looks.settled(Some(8), at(21)));
    assert!(looks.settled(Some(8), at(21) + SETTLE));
}

#[test]
fn a_runs_log_starts_at_a_place_drawn_below_the_bound_and_apart_from_another_runs() {
    let starts: Vec<u64> = (0..64)
        .map(|_| journaled(&LeasePlace::Process, 1).1.log.head().seq)
        .collect();
    assert!(
        starts.iter().all(|&first| first < FIRST_PLACES),
        "{starts:?}"
    );
    let mut apart = starts.clone();
    apart.sort_unstable();
    apart.dedup();
    assert_eq!(apart.len(), starts.len(), "{starts:?}");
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
        // Another term at the position.
        Position {
            term: held.term + 1,
            ..held
        },
        // Past the head.
        Position {
            seq: leader.head().seq + 5,
            term: held.term,
        },
        // No term names a history.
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

    // A place written under no term names no history, though the log
    // has a position there: a store written before its first lease.
    let (store, feed) = journaled_from(&LeasePlace::Process, 0);
    let facts = |n: usize| WorkerFacts {
        key: key(n),
        engine: key(n),
        incarnation: 1,
        models: vec!["model-a".to_owned()],
        dp_size: 1,
        ..WorkerFacts::default()
    };
    assert_ne!(store.upsert(facts(0)).id(), store.upsert(facts(1)).id());
    let leader = leading((store, feed));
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
    // The watcher takes nothing while the log turns over more writes
    // than it retains beyond all the stream can hold.
    for flip in 0..WATCHED_EVENTS + 2 * HELD {
        let status = if flip % 2 == 0 {
            WorkerStatus::Ready
        } else {
            WorkerStatus::NotReady
        };
        stand(&leader.objects, &leader.store, id, status);
    }
    // It takes again: what its channel held, the word, the end.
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
    // The fence is open still: the word alone ends the stream.
    leader.role.send_replace(None);
    assert_eq!(last_word(&mut stream).await.code(), Code::Aborted);
    assert!(stream.next().await.is_none(), "the end");
}

#[tokio::test]
async fn a_write_that_lands_after_the_fence_closed_is_not_told() {
    let mut leader = leader();
    let mut stream = leader.watch(Start::Snapshot, &[]);
    next(&mut stream).await;
    // The fence closes and nobody says so. The next write wakes the
    // stream, which reads the fence before it reads the log.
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
    // The lease is let go and taken again, and nobody says so: the fence
    // is open, under term 2. The next write wakes the stream, which
    // reads the fence for its own term and tells nothing of a later one.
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

    // A write about a row of another model is not told; the next about
    // its own is.
    for id in [other, mine] {
        stand(&leader.objects, &leader.store, id, WorkerStatus::Ready);
    }
    let status = next(&mut stream).await;
    let Some(Event::Status(status)) = status.event else {
        panic!("a status: {status:?}");
    };
    assert_eq!(status.worker_id, mine.0);

    // A replacement that takes the row out of the watcher's models
    // names both rows, and the new incarnation's later writes are not
    // told.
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

/// A status entry names every model its row serves: a watch that asked
/// for the second of a row's two models is told the row's status.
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

/// A watched write wakes no watch itself. Once its store has let its
/// locks go it wakes the feed's one task, and that task wakes the
/// parked streams: a write pays one wake however many watch.
#[tokio::test]
async fn a_watched_write_wakes_the_feeds_one_task_and_that_task_the_watches() {
    let leader = leader();
    let id = leader.register(0, 1, "model-a");
    let mut stream = leader.watch(Start::Snapshot, &[]);
    next(&mut stream).await;
    turns().await;
    let (woken, waker) = Woken::waker();
    parks(&mut stream, &waker);
    stand(&leader.objects, &leader.store, id, WorkerStatus::Ready);
    // The write is over, and on this one thread no task has had a turn
    // since: the stream is parked still.
    assert_eq!(woken.wakes(), 0, "the write woke the watch itself");
    woken.reads(1).await;
    // One wake a park: the task took the stream's waker out, and a
    // write beside a stream that has not parked again wakes nothing.
    leader.register(1, 1, "model-a");
    turns().await;
    assert_eq!(woken.wakes(), 1, "a stream woken that had not parked");
    let told = next(&mut stream).await;
    assert!(
        matches!(told.event, Some(Event::Status(_))),
        "the status write: {told:?}"
    );
}

/// Each watch parks in a slot of its own: a watched write wakes every
/// parked stream, not the last to park alone.
#[tokio::test]
async fn a_watched_write_wakes_every_stream_that_parked() {
    let leader = leader();
    let id = leader.register(0, 1, "model-a");
    let mut streams: Vec<Watching> = (0..2).map(|_| leader.watch(Start::Snapshot, &[])).collect();
    for stream in &mut streams {
        next(stream).await;
    }
    turns().await;
    let wakers: Vec<_> = (0..2).map(|_| Woken::waker()).collect();
    for (stream, (_, waker)) in streams.iter_mut().zip(&wakers) {
        parks(stream, waker);
    }
    stand(&leader.objects, &leader.store, id, WorkerStatus::Ready);
    // The write is over, and on this one thread no task has had a turn
    // since: both streams are parked still.
    for (woken, _) in &wakers {
        assert_eq!(woken.wakes(), 0, "a park or the write woke a watch");
    }
    for (woken, _) in &wakers {
        woken.reads(1).await;
    }
}

/// A write that lands before the feed's task first parks is kept for
/// it, once: the task wakes the parked streams at its first turn. A
/// wake of a parked task alone would lose that write's telling.
#[tokio::test]
async fn a_write_before_the_feeds_task_parks_is_told_at_its_first_turn() {
    let leader = leader();
    // The first watch starts the task, and on this one thread the task
    // has no turn before the write: its stream parks first.
    let mut stream = leader.watch(Start::Snapshot, &[]);
    let (woken, waker) = Woken::waker();
    assert!(poll(&mut stream, &waker).is_ready(), "the snapshot");
    parks(&mut stream, &waker);
    assert_eq!(leader.feed.teller.lock().len(), 1);
    leader.register(0, 1, "model-a");
    assert_eq!(woken.wakes(), 0, "the write woke the watch itself");
    // The task's first turn takes the kept wake.
    woken.reads(1).await;
    let told = next(&mut stream).await;
    assert!(
        matches!(told.event, Some(Event::Registered(_))),
        "the registration: {told:?}"
    );
}

/// The watches of one feed share its one task, started with the first
/// of them, and the task ends with the last feed: what it held of the
/// feed is given back.
#[tokio::test]
async fn a_feeds_watches_share_its_one_task_and_the_last_feed_ends_it() {
    let leader = leader();
    assert!(leader.feed.teller.lock().is_empty(), "before any watch");
    let streams: Vec<Watching> = (0..3).map(|_| leader.watch(Start::Snapshot, &[])).collect();
    assert_eq!(leader.feed.teller.lock().len(), 1);
    let parked = Arc::clone(&leader.feed.parked);
    drop((streams, leader));
    // Turns and no clock: the last feed went with the streams, and its
    // task, which held the list of parked streams, ends at the
    // runtime's next turn.
    for _ in 0..10_000 {
        if Arc::strong_count(&parked) == 1 {
            return;
        }
        tokio::task::yield_now().await;
    }
    panic!("{} still hold the list", Arc::strong_count(&parked) - 1);
}

/// A feed counts a live task alone. One whose runtime went away has
/// ended, though the feed's set still holds it: the feed's next watch
/// starts another, which wakes that watch at a write.
#[test]
fn a_feed_whose_task_ended_with_its_runtime_starts_another_at_its_next_watch() {
    let leader = leader();
    let runtime = || {
        Builder::new_current_thread()
            .enable_all()
            .build()
            .expect("a runtime")
    };
    // The feed's first watch, and its task with it, on a runtime that
    // goes away.
    let first = runtime();
    first.block_on(async {
        let mut stream = leader.watch(Start::Snapshot, &[]);
        next(&mut stream).await;
    });
    drop(first);
    runtime().block_on(async {
        let mut stream = leader.watch(Start::Snapshot, &[]);
        next(&mut stream).await;
        turns().await;
        // Parked ahead of the write: a stream that polls reads a write
        // with no task, and a live task alone wakes one that waits.
        let (woken, waker) = Woken::waker();
        parks(&mut stream, &waker);
        leader.register(0, 1, "model-a");
        woken.reads(1).await;
        let told = next(&mut stream).await;
        assert!(
            matches!(told.event, Some(Event::Registered(_))),
            "the registration: {told:?}"
        );
    });
}

/// A write that lands between a stream's read and its park is told by
/// that poll: the stream steps once more after it parked. The feed's
/// task took the parked wakers before the park here, the order that
/// would leave a stream parked beside its entry.
#[tokio::test]
async fn a_write_between_a_streams_read_and_its_park_is_told_by_that_poll() {
    let leader = leader();
    let mut stream = leader.watch(Start::Snapshot, &[]);
    next(&mut stream).await;
    let now = time::Instant::now();
    assert!(stream.step(now).is_pending(), "the log holds nothing yet");
    // The write lands and the feed's task has its turn: nobody is
    // parked for it to wake.
    leader.register(0, 1, "model-a");
    turns().await;
    let (woken, waker) = Woken::waker();
    let told = stream.park(&waker, now);
    assert!(
        matches!(told, Poll::Ready(Some(Ok(_)))),
        "the stream parked beside its entry: {told:?}"
    );
    assert_eq!(woken.wakes(), 0);
}

/// A stream that comes back to a log that stands as its last read left
/// it takes no lock of the log: its poll after an event does not wait
/// for a lock another holds.
#[tokio::test]
async fn a_stream_takes_no_lock_of_a_log_that_has_not_moved() {
    let leader = leader();
    let mut stream = leader.watch(Start::Snapshot, &[]);
    next(&mut stream).await;
    leader.register(0, 1, "model-a");
    next(&mut stream).await;
    let (polled, parked) = mpsc::channel();
    let parked = thread::scope(|scope| {
        let held = leader.feed.log.held();
        scope.spawn(|| {
            let _ = polled.send(poll(&mut stream, Waker::noop()).is_pending());
        });
        let parked = parked.recv_timeout(Duration::from_secs(10));
        drop(held);
        parked
    });
    assert_eq!(parked, Ok(true), "the poll waited for the log's lock");
}

/// A stream that is gone gives its slot among the parked streams to
/// the next: the list is as long as the most watches open at once.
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

/// A stream that is gone takes its waker with it, and the slot it gives
/// back is one stream's: a write behind its leave wakes it no more, and
/// the two streams that open behind it park apart, from each other and
/// from the stream that stayed.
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

/// A burst past what a read takes, beside a watcher that takes nothing
/// meanwhile, ends no watch and loses no event: what a stream has not
/// read waits in the log, and the stream reads on from its place.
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

/// The word that its replica left reaches a parked stream with no
/// write to wake it, and is told ahead of an entry that landed since.
#[tokio::test]
async fn the_word_that_its_replica_left_wakes_a_parked_stream_ahead_of_its_next_entry() {
    let leader = leader();
    let mut stream = leader.watch(Start::Snapshot, &[]);
    next(&mut stream).await;
    turns().await;
    let (woken, waker) = Woken::waker();
    parks(&mut stream, &waker);
    // The fence is open still, and nothing was written: the word alone
    // wakes the stream, by the feed's task.
    leader.role.send_replace(None);
    woken.reads(1).await;
    leader.register(0, 1, "model-a");
    assert_eq!(last_word(&mut stream).await.code(), Code::Aborted);
    assert!(stream.next().await.is_none(), "the end");
}

/// The bound runs from an event the transport took, never from a park:
/// a stream that waits on the log is its watcher's fault at no time.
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
    // And an event taken just under the bound after the last is told.
    leader.register(1, 1, "model-a");
    time::sleep(STALL - Duration::from_secs(1)).await;
    next(&mut stream).await;
}

#[tokio::test]
async fn watches_that_start_at_one_place_share_one_cut_and_a_write_ends_it() {
    let leader = leader();
    leader.register(0, 1, "model-a");
    let kept = || leader.feed.rows.lock().clone().expect("a cut is kept");
    let mut first = leader.watch(Start::Snapshot, &[]);
    let page = next(&mut first).await;
    let cut = kept();
    assert_eq!(cut.at, leader.head());
    assert_eq!((page.seq, page.term), (cut.at.seq, cut.at.term));
    // A second watch at the same place takes no cut of its own.
    let mut second = leader.watch(Start::Snapshot, &[]);
    assert_eq!(next(&mut second).await, page);
    assert!(Arc::ptr_eq(&cut, &kept()), "the cut is shared");
    // A cut at the log's head is kept: a watch that starts now shares it.
    leader.feed.let_go();
    assert!(Arc::ptr_eq(&cut, &kept()), "a cut at the head is kept");
    // A write moves the place, and the tail that tells it lets the
    // passed cut go: no watch that starts now shares it.
    leader.register(1, 1, "model-a");
    next(&mut first).await;
    assert!(leader.feed.rows.lock().is_none(), "a passed cut is let go");
    // The next watch starts from the rows that write left, at its place.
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
    // A watch is still open: the cut stays for one that starts here.
    drop(first);
    leader.holds("gateway-a", 0);
    assert!(leader.feed.rows.lock().is_some(), "a watch is open");
    drop(second);
    leader.holds("gateway-b", 0);
    assert!(leader.feed.rows.lock().is_none(), "the last watch left");
}

/// The last watch to leave waits for the kept cut's lock, where a stream
/// that reads behind a write only tries it: the cut goes whoever holds
/// the lock at that moment.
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
        // The thread stands at its drop: a leave that only tried the lock
        // would be over within the wait that follows.
        assert_eq!(goes.recv_timeout(Duration::from_secs(10)), Ok(()));
        let early = leaves.recv_timeout(Duration::from_millis(200));
        drop(held);
        assert!(early.is_err(), "the leave did not wait for the lock");
    });
    assert_eq!(leaves.recv_timeout(Duration::from_secs(10)), Ok(()));
    assert!(leader.feed.rows.lock().is_none(), "the last watch left");
}

/// A source over another feed than its readers' would keep a cut that
/// no seat lets go, and a snapshot beside its watch would share none: a
/// debug build stops at the open.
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
    // A restore leaves the log at the same sequence under another term,
    // over other rows: the kept cut is not that place's.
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
    // Another principal's watches are its own.
    let other = leader
        .watch_as("gateway-b", Start::Snapshot, &[])
        .expect("another principal's seat");
    // A watcher that leaves gives its seat back, and the next is seated.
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
    // The bed's table holds two principals.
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
    // A principal that watches already takes no new row.
    let again = leader
        .watch_as("gateway-a", Start::Snapshot, &[])
        .expect("a seat in a standing row");
    // A principal's last watch takes its row out with it.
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

/// A watcher that takes nothing for the bound after an event is ended
/// with no error, at its stream's next poll, and no writer waited for
/// it. The seat stays the stream's until its watcher lets it go.
#[tokio::test(start_paused = true)]
async fn a_watcher_that_takes_nothing_is_ended_at_its_bound_and_no_writer_waits() {
    let leader = leader();
    let mut stream = leader.watch(Start::Snapshot, &[]);
    next(&mut stream).await;
    // Twice what a read takes, each write made and done while the
    // watcher takes nothing.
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
    // The stream let go gives the seat back.
    drop(stream);
    leader.holds("gateway-a", 0);
}

/// The events `stream` tells ahead of its last word, counted, and the
/// word. A stream that tells more than `most` events fails here.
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

/// A watcher that takes nothing keeps its stream, and the seat with it,
/// for as long as it keeps its end: a principal's ceiling of watches is
/// the ceiling of the streams it leaves unread.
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
    // Past the bound and unread still: each stream holds its seat.
    let refused = leader
        .watch_as("gateway-a", Start::Snapshot, &[])
        .expect_err("a watch past four streams left unread");
    assert_eq!(refused.code(), Code::ResourceExhausted);
    // A stream let go gives its seat back.
    drop(streams.pop());
    leader.holds("gateway-a", WATCHES_MAX - 1);
    leader
        .watch_as("gateway-a", Start::Snapshot, &[])
        .expect("the seat given back");
}

/// The fence is read before each hand-over. A watcher inside a read of
/// the log is told that its replica stopped leading ahead of the read's
/// next entry, though that entry was written before the fence closed.
#[tokio::test]
async fn a_batchs_next_entry_is_not_told_after_the_fence_closed() {
    let mut leader = leader();
    let mut stream = leader.watch(Start::Snapshot, &[]);
    next(&mut stream).await;
    let written = 8;
    for n in 0..written {
        leader.register(n, 1, "model-a");
    }
    // One read took the eight, and the watcher takes three of them.
    for _ in 0..3 {
        next(&mut stream).await;
    }
    // The fence closes and nobody says so.
    assert!(leader.elector.release().expect("a release"));
    let (taken, word) = to_the_last_word(&mut stream, written).await;
    assert_eq!(word.code(), Code::Aborted);
    assert_eq!(taken, 0, "an entry in hand told after the fence closed");
    assert!(stream.next().await.is_none(), "the end");
}

/// And before each page of a snapshot. A row past half a page of bytes
/// goes alone, so a few rows make as many pages.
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

/// A watch whose term ended between its admission and its stream's
/// first poll is sent no snapshot, and no cut is taken for it.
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

/// The word that its replica left is told ahead of an entry in hand:
/// the read's next entry is not told.
#[tokio::test]
async fn the_word_that_its_replica_left_is_told_ahead_of_an_entry_in_hand() {
    let leader = leader();
    let mut stream = leader.watch(Start::Snapshot, &[]);
    next(&mut stream).await;
    let written = 8;
    for n in 0..written {
        leader.register(n, 1, "model-a");
    }
    // One of the eight is taken: seven are in hand.
    next(&mut stream).await;
    // The fence is open still: the word alone ends the stream.
    leader.role.send_replace(None);
    let (taken, word) = to_the_last_word(&mut stream, written).await;
    assert_eq!(word.code(), Code::Aborted);
    assert_eq!(taken, 0, "an entry in hand told after the word");
    assert!(stream.next().await.is_none(), "the end");
}

/// The last word waits on its watcher as an event does, and no longer:
/// a watcher that takes nothing for [`STALL`] is ended with no error at
/// its next poll, though the word that its replica left was told
/// meanwhile. The bound is read ahead of the word, and the word is not
/// told.
#[tokio::test(start_paused = true)]
async fn the_last_word_waits_on_a_watcher_that_takes_nothing_to_its_bound_and_no_longer() {
    let leader = leader();
    let mut stream = leader.watch(Start::Snapshot, &[]);
    next(&mut stream).await;
    leader.register(0, 1, "model-a");
    // The word is told while the watcher takes nothing, the fence open
    // still.
    leader.role.send_replace(None);
    time::sleep(STALL + Duration::from_secs(1)).await;
    assert!(
        stream.next().await.is_none(),
        "the stream ended at its bound, with no word"
    );
}

/// A watcher that comes back inside [`STALL`] is told the word that its
/// replica left at that poll, ahead of every entry the log holds for
/// it: the word waits behind nothing.
#[tokio::test(start_paused = true)]
async fn the_last_word_is_told_to_a_watcher_that_comes_back_inside_its_bound() {
    let leader = leader();
    let mut stream = leader.watch(Start::Snapshot, &[]);
    next(&mut stream).await;
    let written = HELD + 8;
    for n in 0..written {
        leader.register(n, 1, "model-a");
    }
    // The word is told while the watcher takes nothing, the fence open
    // still.
    leader.role.send_replace(None);
    time::sleep(STALL / 2).await;
    let (taken, word) = to_the_last_word(&mut stream, written).await;
    assert_eq!(word.code(), Code::Aborted);
    assert_eq!(taken, 0, "an entry told after the word");
    assert!(stream.next().await.is_none(), "the end");
}

/// A tail that lets the kept cut go waits behind no watch that holds
/// the lock for its cut: the lock is tried.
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

/// The draw is made wherever the lease lives. A later run takes a term
/// again at each start where the lease lives in the process, and where
/// a shared lease's record was lost.
#[test]
fn the_draw_is_made_wherever_the_lease_lives() {
    for place in [LeasePlace::Process, LeasePlace::File("lease".into())] {
        let first = journaled(&place, 1).1.log.head();
        assert!(
            first.seq != 0 && first.term == 0,
            "a drawn start: {first:?}"
        );
    }
}

/// The fence is read at each turn of the tail, before the log: once it
/// closed, a write that is none of the watcher's ends its stream too.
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

/// The word that its replica left, told between a watch's open and its
/// task's first turn, is not lost: the stream ends at it.
#[tokio::test]
async fn the_word_told_before_a_streams_first_turn_ends_it() {
    let leader = leader();
    let mut stream = leader.watch(Start::Snapshot, &[]);
    // The task has not run yet, and the fence is open still.
    leader.role.send_replace(None);
    assert_eq!(last_word(&mut stream).await.code(), Code::Aborted);
    assert!(stream.next().await.is_none(), "the end");
}

/// A stream may find at its start the word of the time before the lead
/// it was admitted under: that its replica does not lead. That word told
/// again ends the stream, though it changes nothing.
#[tokio::test]
async fn the_word_told_again_ends_a_stream_that_started_under_it() {
    let leader = leader();
    leader.role.send_replace(None);
    let mut stream = leader.watch(Start::Snapshot, &[]);
    // The fence is open: the stream is served under the word it found.
    let page = next(&mut stream).await;
    assert!(matches!(page.event, Some(Event::Snapshot(_))), "{page:?}");
    leader.role.send_replace(None);
    assert_eq!(last_word(&mut stream).await.code(), Code::Aborted);
    assert!(stream.next().await.is_none(), "the end");
}

/// The tail starts at the snapshot's place, not where the log stands
/// when the last page is handed over: a write that lands while the
/// pages wait on the watcher is told after them.
#[tokio::test]
async fn a_write_that_lands_while_a_snapshot_is_handed_over_is_told_after_it() {
    let leader = leader();
    let pages = 4;
    for n in 0..pages {
        leader.register_wide(n);
    }
    let mut stream = leader.watch(Start::Snapshot, &[]);
    // The stream stands inside its snapshot, past its cut.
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

/// A standby's watch reads the standby's own log: the snapshot is its
/// leader's rows at the leader's place, and each event its applier lands
/// is told at the leader's place and term. The word that nobody leads
/// here is told at every move of a standby's serve, and ends no such
/// watch.
#[tokio::test]
async fn a_standbys_watch_is_told_what_its_applier_lands_at_the_leaders_places() {
    let leader = leader();
    let first = leader.register(0, 1, "model-a");
    let standby = standby();
    standby.follows(&leader);
    let mut stream = standby.watch(Start::Snapshot, &[]);
    let page = next(&mut stream).await;
    let at = leader.head();
    assert_eq!(
        (page.seq, page.term, page.membership_epoch),
        (at.seq, at.term, leader.store.epoch())
    );
    let Some(Event::Snapshot(rows)) = page.event else {
        panic!("a snapshot first");
    };
    let ids: Vec<u64> = rows.workers.iter().map(|row| row.id).collect();
    assert_eq!((ids, rows.last), (vec![first.0], true));

    standby.role.send_replace(None);
    let second = leader.register(1, 1, "model-a");
    stand(&leader.objects, &leader.store, second, WorkerStatus::Ready);
    standby.follows(&leader);
    let registered = next(&mut stream).await;
    let Some(Event::Registered(row)) = &registered.event else {
        panic!("a registration: {registered:?}");
    };
    assert_eq!(row.id, second.0);
    let ready = next(&mut stream).await;
    assert_eq!(
        ready.event,
        Some(Event::Status(proto::StatusChanged {
            worker_id: second.0,
            old: proto::WorkerStatus::Pending as i32,
            new: proto::WorkerStatus::Ready as i32,
            health: proto::HealthFlag::Healthy as u32,
        }))
    );
    let head = leader.head();
    assert_eq!(
        [registered, ready].map(|told| (told.seq, told.term, told.membership_epoch)),
        [
            (head.seq - 1, head.term, leader.store.epoch() - 1),
            (head.seq, head.term, leader.store.epoch())
        ]
    );
}

/// A standby that is restored from its leader's snapshot drops the log
/// its watches stood in: an open tail is told to start again, and a watch
/// that starts again reads the restored rows at the snapshot's place.
#[tokio::test]
async fn a_standby_that_is_restored_tells_its_watch_to_start_again() {
    let leader = leader();
    leader.register(0, 1, "model-a");
    let standby = standby();
    standby.follows(&leader);
    let mut stream = standby.watch(Start::Snapshot, &[]);
    next(&mut stream).await;

    leader.register(1, 1, "model-a");
    let cut = leader.objects.checkpoint(&leader.store);
    let restored = standby.follower.restore(cut, None);
    assert!(matches!(restored, Ok(true)), "{restored:?}");
    let word = next(&mut stream).await;
    assert!(
        matches!(word.event, Some(Event::SnapshotRequired(_))),
        "{word:?}"
    );
    assert!(stream.next().await.is_none(), "one word, then the end");

    let mut again = standby.watch(Start::Snapshot, &[]);
    let page = next(&mut again).await;
    let at = leader.head();
    assert_eq!((page.seq, page.term), (at.seq, at.term));
    let Some(Event::Snapshot(rows)) = page.event else {
        panic!("a snapshot first");
    };
    assert_eq!(rows.workers.len(), 2);
}

/// A standby's watch stands through its own replica's take where its next
/// step finds the fence leading. The log it reads goes on under the term
/// taken, and the replica's own writes are told there. The standby's loop
/// forgets its frame once the replica holds the lease, and a watch under
/// a term reads no sync. From then the watch stands under that term, and
/// the word that its replica does not lead ends it.
#[tokio::test]
async fn a_standbys_watch_stands_through_its_replicas_take_and_ends_with_that_lead() {
    let leader = leader();
    leader.register(0, 1, "model-a");
    let mut standby = standby();
    standby.follows(&leader);
    let mut stream = standby.watch(Start::Snapshot, &[]);
    let page = next(&mut stream).await;

    assert_eq!(
        standby.elector.tick(Instant::now()).expect("a tick"),
        TickOutcome::Acquired { term: 2 }
    );
    standby.store.set_term(2);
    standby.lag.forget();
    standby.role.send_replace(Some(2));
    let facts = WorkerFacts {
        key: key(1),
        engine: key(1),
        incarnation: 1,
        models: vec!["model-a".to_owned()],
        dp_size: 1,
        ..WorkerFacts::default()
    };
    let laid = standby
        .objects
        .upsert(&standby.store, facts, Registrant::Control);
    let id = laid.expect("a registration").id();
    let told = next(&mut stream).await;
    let Some(Event::Registered(row)) = &told.event else {
        panic!("the promoted replica's own write: {told:?}");
    };
    // The term's start took the place after the leader's last event.
    assert_eq!((row.id, told.seq, told.term), (id.0, page.seq + 2, 2));

    standby.role.send_replace(None);
    let ended = last_word(&mut stream).await;
    assert_eq!(
        (ended.code(), ended.message()),
        (
            Code::Aborted,
            "this replica no longer leads under the watch's term"
        )
    );
}

/// A standby's watch ends where nobody is left to tell its replica's
/// role: the serve is over.
#[tokio::test]
async fn a_standbys_watch_ends_where_its_replicas_serve_is_over() {
    let leader = leader();
    let standby = standby();
    standby.follows(&leader);
    let mut stream = standby.watch(Start::Snapshot, &[]);
    next(&mut stream).await;
    drop(standby.role);
    let ended = last_word(&mut stream).await;
    assert_eq!(
        (ended.code(), ended.message()),
        (Code::Aborted, "this replica is stopping")
    );
    assert!(stream.next().await.is_none(), "the end");
}

/// A standby's applier hands a status the models its row serves, so a
/// watch of one model at a standby is told that model's rows and their
/// statuses alone.
#[tokio::test]
async fn a_standbys_watch_of_one_model_is_told_the_rows_that_serve_it() {
    let leader = leader();
    let mine = leader.register(0, 1, "model-a");
    let other = leader.register(1, 1, "model-b");
    let standby = standby();
    standby.follows(&leader);
    let mut stream = standby.watch(Start::Snapshot, &["model-a"]);
    let page = next(&mut stream).await;
    let Some(Event::Snapshot(page)) = page.event else {
        panic!("a snapshot: {page:?}");
    };
    assert_eq!(
        page.workers.iter().map(|row| row.id).collect::<Vec<_>>(),
        [mine.0]
    );

    // A status of the other model's row is not told; the next, of its
    // own, is.
    for id in [other, mine] {
        stand(&leader.objects, &leader.store, id, WorkerStatus::Ready);
    }
    standby.follows(&leader);
    let status = next(&mut stream).await;
    let Some(Event::Status(status)) = status.event else {
        panic!("a status: {status:?}");
    };
    assert_eq!(status.worker_id, mine.0);
}

/// A watcher that took its leader's last event resumes at a standby that
/// has not applied it yet: the standby's log is the leader's, a write
/// behind. The stream is held, not told to start again, and tells the
/// tail after its place once the applier lands that place.
#[tokio::test]
async fn a_standbys_watch_resumed_ahead_of_its_log_is_held_until_its_applier_lands_the_place() {
    let leader = leader();
    leader.register(0, 1, "model-a");
    let standby = standby();
    standby.follows(&leader);
    leader.register(1, 1, "model-a");
    let taken = leader.head();
    let third = leader.register(2, 1, "model-a");

    let mut stream = standby.watch(Start::After(taken), &[]);
    turns().await;
    let (woken, waker) = Woken::waker();
    parks(&mut stream, &waker);
    standby.follows(&leader);
    woken.reads(1).await;
    let told = next(&mut stream).await;
    let Some(Event::Registered(row)) = &told.event else {
        panic!("the write after the place it took: {told:?}");
    };
    assert_eq!(
        (row.id, told.seq, told.term),
        (third.0, taken.seq + 1, taken.term)
    );
}

/// A place a standby's log cannot come to holds no stream: each is told
/// to start again at once. The furthest place the log may come to, and a
/// place under a later term than its head's, are held.
#[tokio::test]
async fn a_standbys_watch_resumed_where_its_log_cannot_come_is_told_to_start_again() {
    let leader = leader();
    leader.register(0, 1, "model-a");
    // The leader's store enters a later term: its head stands under it,
    // and so does the head of the standby that follows it.
    leader.store.set_term(3);
    let (standby, unled) = (standby(), standby());
    standby.follows(&leader);
    let head = standby.feed.log.head();
    assert_eq!((head, head.term), (leader.head(), 3));
    let floor = standby.feed.log.floor();
    let retained = u64::try_from(WATCHED_EVENTS).expect("a count of events");
    let lost = [
        // Further past the head than the log retains: a leader that held
        // it restores this standby, and its log restarts.
        Position {
            seq: head.seq + retained + 1,
            term: head.term,
        },
        // Past the head under a term below the head's: no leader's terms
        // fall.
        Position {
            seq: head.seq + 1,
            term: head.term - 1,
        },
    ];
    for place in lost {
        let mut stream = standby.watch(Start::After(place), &[]);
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
    let held = [
        Position {
            seq: head.seq + retained,
            term: head.term,
        },
        Position {
            seq: head.seq + 1,
            term: head.term + 1,
        },
    ];
    for place in held {
        let mut stream = standby.watch(Start::After(place), &[]);
        let (_, waker) = Woken::waker();
        parks(&mut stream, &waker);
    }

    // No term names a history, at a standby whose head names none either.
    let head = unled.feed.log.head();
    assert_eq!(head.term, 0);
    let place = Position {
        seq: head.seq + 1,
        term: 0,
    };
    let mut stream = unled.watch(Start::After(place), &[]);
    let word = next(&mut stream).await;
    assert!(
        matches!(word.event, Some(Event::SnapshotRequired(_))),
        "{word:?}"
    );
}

/// A held place of a leader that died is never landed: the later leader's
/// term starts before it. The hold ends where the head's term passes the
/// place's, and the stream is told to start again.
#[tokio::test]
async fn a_standbys_held_watch_is_told_to_start_again_where_a_later_term_starts_before_its_place() {
    let leader = leader();
    leader.register(0, 1, "model-a");
    let standby = standby();
    standby.follows(&leader);
    // Two writes the leader told a watcher and no standby.
    leader.register(1, 1, "model-a");
    leader.register(2, 1, "model-a");
    let lost = leader.head();
    let mut stream = standby.watch(Start::After(lost), &[]);
    turns().await;
    let (woken, waker) = Woken::waker();
    parks(&mut stream, &waker);

    // The later leader's term starts at the place after the standby's
    // head: the held place is past the head still, under a lower term.
    standby.lands(&Entry {
        at: Position {
            seq: lost.seq - 1,
            term: lost.term + 1,
        },
        event: Written::Term,
    });
    woken.reads(1).await;
    let word = next(&mut stream).await;
    assert!(
        matches!(word.event, Some(Event::SnapshotRequired(_))),
        "{word:?}"
    );
    assert!(stream.next().await.is_none(), "one word, then the end");
}

/// A watcher held ahead of its standby's log is not held through that
/// standby's own take of the lead. The place it holds is a write of the
/// leader that left, which this replica never applied. The take wakes the
/// parked stream with no row written. Its step finds its own replica
/// leading, and a replica that leads holds no place past its own head. So
/// the stream is told to start again at the take, and does not wait for
/// that replica's first write. The standby holds a row of its leader, so
/// the list it leads is proven at the take.
#[tokio::test]
async fn a_standbys_held_watch_is_told_to_start_again_at_its_own_replicas_take() {
    let leader = leader();
    leader.register(0, 1, "model-a");
    let mut standby = standby();
    standby.follows(&leader);
    // Two writes the leader told a watcher and no standby.
    leader.register(1, 1, "model-a");
    leader.register(2, 1, "model-a");
    let lost = leader.head();
    let mut stream = standby.watch(Start::After(lost), &[]);
    turns().await;
    let (woken, waker) = Woken::waker();
    parks(&mut stream, &waker);

    // The take, as the serve makes it: the lease, the list's word, the
    // term's start, the forgotten frame, then the role's word. No row is
    // written.
    assert_eq!(
        standby.elector.tick(Instant::now()).expect("a tick"),
        TickOutcome::Acquired { term: 2 }
    );
    standby.store.lead_taken(clock());
    standby.store.set_term(2);
    standby.lag.forget();
    standby.role.send_replace(Some(2));
    // The new term started one place past the standby's head: the held
    // place is past the head still.
    let head = standby.feed.log.head();
    assert_eq!((head.seq, head.term), (lost.seq - 1, 2));
    woken.reads(1).await;
    let word = next(&mut stream).await;
    assert!(
        matches!(word.event, Some(Event::SnapshotRequired(_))),
        "{word:?}"
    );
    assert!(stream.next().await.is_none(), "one word, then the end");
}

/// A standby that holds no row leads an unproven list from its take. A
/// watcher it held ahead of its log is then held on, as a leader holds a
/// watcher of another run: the place it holds is another history's, and
/// the list it holds is a proven one. It is told to start again where
/// the word ends: here at the bound, since no row was registered.
#[tokio::test(start_paused = true)]
async fn a_standby_that_takes_the_lead_over_no_row_holds_its_held_watch_on() {
    let leader = leader();
    let mut standby = standby();
    // The standby follows its leader's term and no row: the leader told
    // its two registrations to a watcher and to no standby.
    standby.follows(&leader);
    leader.register(1, 1, "model-a");
    leader.register(2, 1, "model-a");
    let lost = leader.head();
    let mut stream = standby.watch(Start::After(lost), &[]);
    parks(&mut stream, Waker::noop());

    assert_eq!(
        standby.elector.tick(Instant::now()).expect("a tick"),
        TickOutcome::Acquired { term: 2 }
    );
    standby.store.lead_taken(clock());
    standby.store.set_term(2);
    standby.lag.forget();
    standby.role.send_replace(Some(2));
    parks(&mut stream, Waker::noop());
    assert!(standby.store.decides_nothing(clock()));
    time::sleep(MemoryStore::UNPROVEN_FOR + LOOK + QUARTER).await;
    let word = next(&mut stream).await;
    assert!(
        matches!(word.event, Some(Event::SnapshotRequired(_))),
        "{word:?}"
    );
    assert!(stream.next().await.is_none(), "one word, then the end");
}

/// A standby's watch stands while its standby is synced and ends at the
/// lapse of that sync: no sooner, and at the first step behind it. Frames
/// that land inside the bound keep the watch open past the lapse of the
/// frame it was opened under: a stream notes no instant of its own. The
/// end is the refusal of a watch's open by a standby that is not synced,
/// with the leader its lease names.
///
/// Each poll is held to the lapse that stood before it: a poll that
/// stands began ahead of that lapse, and the watch ends no sooner than
/// it. A host that is held makes the case less sharp and never red.
#[tokio::test]
async fn a_standbys_watch_ends_at_the_lapse_of_its_standbys_sync_and_not_before() {
    let leader = leader();
    leader.register(0, 1, "model-a");
    let standby = standby_within(BRIEF);
    standby.follows(&leader);
    // Frames land until half a bound past the lapse of the first.
    let fed_until = standby.lapse().map(|first| first + BRIEF / 2);
    let mut stream = standby.watch(Start::Snapshot, &[]);
    let (_, waker) = Woken::waker();
    let ended = loop {
        if fed_until.is_some_and(|until| Instant::now() < until) {
            standby.lag.applied(Instant::now());
        }
        let lapse = standby.lapse();
        let began = Instant::now();
        match poll(&mut stream, &waker) {
            Poll::Ready(Some(Err(ended))) => {
                assert!(
                    lapse.is_none_or(|lapse| Instant::now() >= lapse),
                    "the watch ended ahead of its standby's lapse"
                );
                break ended;
            }
            stood => assert!(
                lapse.is_some_and(|lapse| began < lapse),
                "the watch stood past its standby's lapse: {stood:?}"
            ),
        }
        time::sleep(BRIEF / 16).await;
    };
    assert_eq!(Follows::named_by(&ended), "127.0.0.1:1");
    assert!(stream.next().await.is_none(), "the end");
}

/// A watcher whose watch a standby ended resumes at the leader that end
/// names, from the place of the last event it took. It is told every
/// event since, the ones its standby never applied among them, and none
/// twice.
#[tokio::test]
async fn a_watcher_its_standby_ended_resumes_at_the_leader_and_misses_no_event() {
    let leader = leader();
    leader.register(0, 1, "model-a");
    let standby = standby();
    standby.follows(&leader);
    let mut stream = standby.watch(Start::Snapshot, &[]);
    next(&mut stream).await;
    let second = leader.register(1, 1, "model-a");
    standby.follows(&leader);
    let taken = next(&mut stream).await;
    let Some(Event::Registered(row)) = &taken.event else {
        panic!("a registration: {taken:?}");
    };
    assert_eq!(row.id, second.0);

    // The standby is cut off: its leader's next write does not reach it,
    // and its sync goes.
    let third = leader.register(2, 1, "model-a");
    standby.lag.forget();
    let ended = last_word(&mut stream).await;
    assert_eq!(Follows::named_by(&ended), "127.0.0.1:1");
    assert!(stream.next().await.is_none(), "the end");

    let place = Position {
        seq: taken.seq,
        term: taken.term,
    };
    let mut resumed = leader.watch(Start::After(place), &[]);
    let told = next(&mut resumed).await;
    let Some(Event::Registered(row)) = &told.event else {
        panic!("the write its standby never applied: {told:?}");
    };
    assert_eq!(
        (row.id, told.seq, told.term),
        (third.0, taken.seq + 1, taken.term)
    );
    let (_, waker) = Woken::waker();
    parks(&mut resumed, &waker);
}

/// A standby's loop forgets its frame where its lease names another
/// leader's term, and once its own replica holds the lease. Either ends
/// that standby's watches at their next step, ahead of any bound: a
/// change of leader does not wait for the sync's lapse. The end names the
/// leader that lease names: the new one, or nobody where the lease names
/// this replica and its fence does not lead yet.
#[tokio::test]
async fn a_standbys_watch_ends_at_once_where_its_standbys_frame_is_forgotten() {
    for (holder, named) in [("controller-2@127.0.0.1:3", "127.0.0.1:3"), (STANDBY, "")] {
        let leader = leader();
        leader.register(0, 1, "model-a");
        let standby = standby();
        standby.follows(&leader);
        let mut stream = standby.watch(Start::Snapshot, &[]);
        next(&mut stream).await;
        turns().await;
        let (woken, waker) = Woken::waker();
        parks(&mut stream, &waker);

        // The election's sight of the take, the loop's forgetting, and
        // the role's word that the serve tells at that turn of the lag.
        standby.standing.send_replace(lease_names(holder, 2));
        standby.lag.forget();
        standby.role.send_replace(None);
        woken.reads(1).await;
        let ended = last_word(&mut stream).await;
        assert_eq!(Follows::named_by(&ended), named, "{holder}");
        assert!(stream.next().await.is_none(), "the end");
    }
}

/// A watcher that resumes ahead of its standby's log is held for the
/// applier. Where that standby is no longer synced the hold ends as its
/// other watches do. A standby cut off from its leader never lands the
/// place, so the watcher is sent on to the leader.
#[tokio::test]
async fn a_standbys_held_watch_ends_where_its_standby_is_no_longer_synced() {
    let leader = leader();
    leader.register(0, 1, "model-a");
    let standby = standby();
    standby.follows(&leader);
    leader.register(1, 1, "model-a");
    let taken = leader.head();

    let mut stream = standby.watch(Start::After(taken), &[]);
    turns().await;
    let (woken, waker) = Woken::waker();
    parks(&mut stream, &waker);
    standby.lag.forget();
    standby.role.send_replace(None);
    woken.reads(1).await;
    let ended = last_word(&mut stream).await;
    assert_eq!(Follows::named_by(&ended), "127.0.0.1:1");
    assert!(stream.next().await.is_none(), "the end");
}

/// A standby's sync is read where the fence is: before the cut is taken,
/// before each page of a snapshot and before each entry of a read is
/// handed over. A watch at any of the three ends there, though its next
/// page and its next entry were ready before the sync was gone.
#[tokio::test]
async fn a_standbys_sync_is_read_before_the_cut_and_before_each_page_and_each_entry() {
    let leader = leader();
    leader.register(0, 1, "model-a");
    let standby = standby();
    standby.follows(&leader);
    // One watch inside a read of its tail: the read took three entries,
    // and the watcher one of them.
    let mut tailing = standby.watch(Start::Snapshot, &[]);
    next(&mut tailing).await;
    let wide = 3;
    for n in 1..=wide {
        leader.register_wide(n);
    }
    standby.follows(&leader);
    next(&mut tailing).await;
    // One inside its snapshot's pages, a wide row a page: one page taken.
    let mut paging = standby.watch(Start::Snapshot, &[]);
    let page = next(&mut paging).await;
    assert!(
        matches!(&page.event, Some(Event::Snapshot(rows)) if !rows.last),
        "a first page of several"
    );
    // And one not started.
    let mut unstarted = standby.watch(Start::Snapshot, &[]);

    standby.lag.forget();
    for stream in [&mut tailing, &mut paging, &mut unstarted] {
        let (taken, ended) = to_the_last_word(stream, wide).await;
        assert_eq!(taken, 0, "handed over after the sync was gone");
        assert_eq!(Follows::named_by(&ended), "127.0.0.1:1");
        assert!(stream.next().await.is_none(), "the end");
    }
}

/// A watch its standby ended gives its seat back when the transport lets
/// the stream go, as every watch does. The watcher's next open is not
/// refused for the watches that ended.
#[tokio::test]
async fn a_watch_its_standby_ended_gives_its_seat_back() {
    let standby = standby();
    let open = || standby.opens(standby.role.subscribe(), Start::Snapshot, &[]);
    let mut streams: Vec<Watching> = (0..WATCHES_MAX)
        .map(|_| open().expect("a seat for the watch"))
        .collect();
    let refused = open().expect_err("a watch past the principal's ceiling");
    assert_eq!(refused.code(), Code::ResourceExhausted);

    standby.lag.forget();
    for stream in &mut streams {
        assert_eq!(last_word(stream).await.code(), Code::Unavailable);
        assert!(stream.next().await.is_none(), "the end");
    }
    // Ended and not let go yet: the seats are the streams'.
    assert_eq!(standby.readers.open_of(&told("gateway-a")), WATCHES_MAX);
    drop(streams);
    assert_eq!(standby.readers.open_of(&told("gateway-a")), 0);
    open().expect("a seat given back");
}

/// A watch under a term reads no sync. A leader follows nobody and its
/// lag holds no frame: asked, it would refuse as a standby that is not
/// synced. Its watch is cut, told its tail and parked all the same.
#[tokio::test]
async fn a_watch_under_a_term_reads_no_sync() {
    let leader = leader();
    assert!(
        leader.sync.at(Instant::now()).is_err(),
        "the kit's leader holds no frame of a leader's"
    );
    leader.register(0, 1, "model-a");
    let mut stream = leader.watch(Start::Snapshot, &[]);
    next(&mut stream).await;
    let second = leader.register(1, 1, "model-a");
    let told = next(&mut stream).await;
    let Some(Event::Registered(row)) = &told.event else {
        panic!("a registration: {told:?}");
    };
    assert_eq!(row.id, second.0);
    let (_, waker) = Woken::waker();
    parks(&mut stream, &waker);
}

/// The role's word wakes a standby's parked watch, and the step it wakes
/// finds the sync standing: nothing ends. The serve tells that word at
/// every move while its replica does not lead, so such a watch pays one
/// read of the lag a move and parks again.
#[tokio::test]
async fn a_word_of_the_role_that_finds_the_sync_standing_ends_no_standbys_watch() {
    let leader = leader();
    leader.register(0, 1, "model-a");
    let standby = standby();
    standby.follows(&leader);
    let mut stream = standby.watch(Start::Snapshot, &[]);
    next(&mut stream).await;
    turns().await;
    let (woken, waker) = Woken::waker();
    for wakes in 1..=3 {
        parks(&mut stream, &waker);
        standby.role.send_replace(None);
        woken.reads(wakes).await;
    }
    parks(&mut stream, &waker);

    // The watch is whole: the next event its applier lands is told.
    let second = leader.register(1, 1, "model-a");
    standby.follows(&leader);
    let told = next(&mut stream).await;
    let Some(Event::Registered(row)) = &told.event else {
        panic!("a registration: {told:?}");
    };
    assert_eq!(row.id, second.0);
}

/// The serve's own teller ends a standby's parked watch at the lapse of
/// its sync, with no poll of its transport and no write to its log. The
/// teller's loop moves at that lapse and tells there, as at every move,
/// that this replica does not lead. The word wakes the parked stream,
/// and the step it wakes reads the sync gone. Told at its change alone,
/// the word would not be told there, and the watch would stay parked at
/// a standby cut off from its leader.
#[tokio::test]
async fn a_standbys_parked_watch_is_ended_at_the_lapse_by_the_serves_teller_of_the_role() {
    let leader = leader();
    leader.register(0, 1, "model-a");
    let standby = standby_within(BRIEF);
    standby.follows(&leader);
    // The teller as the serve runs it: over this replica's fence, its
    // election's sights and its lag. Its first words are told ahead of
    // the watch.
    let (phase, readiness) = detached(
        standby.elector.fence(),
        standby.standing.subscribe(),
        Arc::clone(&standby.lagged),
    );
    phase.send_replace(Phase::Serving);
    let (_stop, stopped) = watch::channel(false);
    let (word, role) = watch::channel(None);
    let mut teller = JoinSet::new();
    teller.spawn(tell_role(readiness, stopped, Vec::new(), word));
    turns().await;

    let lapse = standby.lapse();
    let mut stream = standby
        .opens(role, Start::Snapshot, &[])
        .expect("a seat for the watch");
    turns().await;
    let (woken, waker) = Woken::waker();
    // The transport takes the page and comes back for more: the stream
    // parks. A host held past the bound ends the watch here, at its
    // lapse, and the case has nothing to show.
    while let Poll::Ready(told) = poll(&mut stream, &waker) {
        if !matches!(told, Some(Ok(_))) {
            assert!(
                lapse.is_none_or(|lapse| Instant::now() >= lapse),
                "the watch ended ahead of its standby's lapse: {told:?}"
            );
            return;
        }
    }
    // From here the stream is polled behind a wake alone. The first wake
    // is the teller's word at the lapse, and the watch ends there.
    woken.passes(0).await;
    let Poll::Ready(Some(Err(ended))) = poll(&mut stream, &waker) else {
        panic!("the word at the lapse found the watch standing");
    };
    assert_eq!(Follows::named_by(&ended), "127.0.0.1:1");
    assert!(stream.next().await.is_none(), "the end");
}

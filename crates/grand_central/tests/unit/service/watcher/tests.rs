//! These cases write the rows a controller tells: a build that holds the
//! controller runs them.
#![cfg(feature = "controller")]

use std::{
    collections::BTreeMap,
    iter,
    pin::pin,
    sync::Arc,
    time::{Duration, Instant},
};

use smg_worker::{
    health::circuit_breaker::CircuitState,
    identity::basic::Worker,
    load::inflight::WorkerLoadGuard,
    registry::{event::WorkerEvent as RegistryEvent, WorkerRegistry},
};
use tokio::time;
use tokio_stream::StreamExt as _;

use super::{WatchPositionLost, Watcher, Wrote};
use crate::{
    document::{AppliedSpec, OverloadSpec, PolicySpec},
    engine::{
        view::{fingerprint, WorkerId},
        InProcess, PlaceRequest, PublishedList, ShedReason, Unplaced, WorkerLists,
    },
    service::{
        client::{
            tests::{key_of, poll, Peer},
            DecisionUnavailable, Link,
        },
        controller::workers::worker_wire,
        proto::{self, gateway_frame, gateway_veto, worker_event::Event},
        replication::Log,
    },
    store::{
        GatewayId, LeaseRecord, LeaseState, MembershipChange, MemoryStore, PickRecord, Position,
        Reachability, WorkerFacts, WorkerPatch, WorkerRow, WorkerStatus,
    },
    tracking::lease::{Lease, LeaseId},
    worker_host::{wire_number, Members, Objects},
};

const TERM: u64 = 1;

fn facts(key: &str, incarnation: u64) -> WorkerFacts {
    WorkerFacts {
        key: key.to_owned(),
        engine: key.to_owned(),
        incarnation,
        models: vec!["m".to_owned()],
        dp_size: 1,
        ..WorkerFacts::default()
    }
}

/// A controller's side of a watch: its store, and the place of the last
/// event it told.
struct Told {
    store: MemoryStore,
    seq: u64,
}

impl Told {
    fn new() -> Self {
        Self {
            store: MemoryStore::new(),
            seq: 100,
        }
    }

    fn row(&self, id: WorkerId) -> WorkerRow {
        self.store.row(id).expect("the row")
    }

    /// The watch's event for the write the store just took. `before` is
    /// the row the write replaced or took out.
    fn event(
        &mut self,
        change: MembershipChange,
        before: Option<&WorkerRow>,
    ) -> proto::WorkerEvent {
        // Writes a watch is not told take places between two of its
        // events: the places a watcher is told skip.
        self.seq += 3;
        let event = match change {
            MembershipChange::Registered { id } => worker_wire::registered(&self.row(id)),
            MembershipChange::Relabelled { id } | MembershipChange::Resized { id } => {
                worker_wire::relabelled(&self.row(id))
            }
            MembershipChange::Replaced { new, .. } => {
                worker_wire::replaced(before.expect("the old row"), &self.row(new), false)
            }
            MembershipChange::Removed { .. } => worker_wire::removed(before.expect("the last row")),
            MembershipChange::StatusChanged {
                id,
                from,
                to,
                overloaded,
            } => worker_wire::status_changed(id, from, to, overloaded),
        };
        worker_wire::event(event, self.seq, MemoryStore::epoch(&self.store), TERM)
    }

    /// The snapshot of the store as it stands, `rows` a page.
    fn pages(&self, rows: usize) -> Vec<proto::WorkerEvent> {
        let cut = self.store.checkpoint();
        let mut chunks: Vec<&[WorkerRow]> = cut.rows.chunks(rows).collect();
        if chunks.is_empty() {
            chunks.push(&[]);
        }
        let last = chunks.len() - 1;
        chunks
            .iter()
            .enumerate()
            .map(|(n, chunk)| {
                let page = proto::WorkerSnapshot {
                    workers: chunk.iter().map(worker_wire::row).collect(),
                    last: n == last,
                };
                worker_wire::event(Event::Snapshot(page), self.seq, cut.epoch, TERM)
            })
            .collect()
    }
}

/// What a controller's side and a watcher must agree on: the epoch,
/// and each row's id, facts, status and revision. An admission instant
/// crosses as an age.
type Held = (u64, Vec<(WorkerId, WorkerFacts, WorkerStatus, u64)>);

fn plain((epoch, mut rows): (u64, Vec<WorkerRow>)) -> Held {
    rows.sort_by_key(|row| row.id.0);
    let rows = rows.into_iter();
    let rows = rows.map(|row| (row.id, row.facts, row.status, row.revision));
    (epoch, rows.collect())
}

/// What the controller's side of these cases holds, as its watch tells
/// it. Its rows are written through its store's own entries, which keep
/// them. Each bears the controller's number of its runtime over its
/// transport: the store's row keeps none, the watch tells it, and a
/// followed row keeps what it was told.
fn held(store: &MemoryStore) -> Held {
    let (epoch, mut rows) = plain(store.all_rows());
    for (_, facts, _, _) in &mut rows {
        facts.wire_number = wire_number(&facts.engine_kind, facts.wire_modes);
    }
    (epoch, rows)
}

/// What a watcher holds. Its store keeps no row the watch told: the
/// holder the watcher writes through states each.
fn watched(watcher: &Watcher<Members>) -> Held {
    plain(watcher.objects().all_rows(watcher.store()))
}

/// A watcher of `store` over a holder of its own, which copies no
/// status from the store: it lays each status the watch tells.
fn over(store: Arc<MemoryStore>) -> Watcher<Members> {
    let objects = Objects::new(Arc::new(WorkerRegistry::new()));
    Watcher::new(store, Arc::new(objects))
}

/// The watcher's worker objects state the rows its holder cuts, each
/// read back from its object in the status the watch told, and no
/// other object stands. Nothing follows the store here: the watcher's
/// own writes laid them.
#[track_caller]
fn laid(watcher: &Watcher<Members>) {
    let (_, mut rows) = watcher.objects().all_rows(watcher.store());
    rows.sort_by_key(|row| row.id.0);
    let objects = watcher.objects();
    let read = |row: &WorkerRow| {
        let object = objects.object(row.id)?;
        objects.row_of(&object)
    };
    let stated: Vec<_> = rows.iter().map(read).collect();
    let rows: Vec<_> = rows.into_iter().map(Some).collect();
    assert_eq!(stated, rows, "each row's object states it");
    assert_eq!(objects.len(), rows.len(), "no other object stands");
}

fn watching(told: &Told, rows: usize) -> Watcher<Members> {
    let mut watcher = over(Arc::new(MemoryStore::new()));
    let request = watcher.request();
    assert_eq!((request.resume_seq, request.resume_term), (0, 0));
    assert!(request.models.is_empty(), "every model");
    assert!(!request.with_needs, "no generation's needs");
    for page in told.pages(rows) {
        assert_eq!(watcher.take(&page, Instant::now()), Ok(()));
    }
    assert_eq!(watched(&watcher), held(&told.store));
    laid(&watcher);
    watcher
}

/// A watcher holds the controller's rows after a snapshot in pages and
/// after each kind of change the tail tells, and its next request asks
/// for the tail after the last place it took. Its worker objects state
/// the same rows when the snapshot's last page and each change return.
#[test]
fn a_watcher_follows_a_fleet_from_a_snapshot_through_every_kind_of_change() {
    let mut told = Told::new();
    let a = told.store.upsert(facts("grpc://10.0.0.1:8000", 1)).id();
    let b = told.store.upsert(facts("grpc://10.0.0.2:8000", 1)).id();
    let mut watcher = watching(&told, 1);
    let now = Instant::now();
    let mut follows = |told: &mut Told, change: MembershipChange, before: Option<&WorkerRow>| {
        let event = told.event(change, before);
        assert_eq!(watcher.take(&event, now), Ok(()), "{change:?}");
        assert_eq!(watched(&watcher), held(&told.store), "{change:?}");
        laid(&watcher);
    };

    let change = told.store.upsert(facts("grpc://10.0.0.3:8000", 1));
    follows(&mut told, change, None);

    let revision = told.row(a).revision;
    let change = told.store.set_status(a, WorkerStatus::Ready, revision);
    follows(&mut told, change.expect("a status change"), None);

    let patch = WorkerPatch {
        labels: Some(BTreeMap::from([("zone".to_owned(), "a".to_owned())])),
        priority: None,
        overload: None,
    };
    let revision = told.row(b).revision;
    let change = told.store.patch(b, patch, revision);
    follows(&mut told, change.expect("a patch"), None);

    let old = told.row(a);
    let change = told.store.upsert(facts("grpc://10.0.0.1:8000", 2));
    assert!(matches!(change, MembershipChange::Replaced { .. }));
    follows(&mut told, change, Some(&old));

    let last = told.row(b);
    let change = told.store.remove(b, last.revision);
    follows(&mut told, change.expect("a removal"), Some(&last));

    // A generation's needs write no row, and their place is taken.
    told.seq += 2;
    let needs = Event::Needs(proto::NeedsSummary::default());
    let needs = worker_wire::event(needs, told.seq, MemoryStore::epoch(&told.store), TERM);
    assert_eq!(watcher.take(&needs, now), Ok(()));
    assert_eq!(watched(&watcher), held(&told.store));

    assert_eq!(watcher.snapshots(), 1, "the tail alone behind one snapshot");
    let request = watcher.request();
    assert_eq!((request.resume_seq, request.resume_term), (told.seq, TERM));
    assert!(request.models.is_empty(), "every model");
}

/// A watcher lays a told next life in the place of the object that stands
/// at its address. A gateway counts a request on its worker's object, by a
/// guard, from the request's placing to its end. Its controller tells the
/// worker's next life while the request runs. The object that stands for
/// the address behind the event reads that request, under the id the
/// registry gave the address: the registry replaced one object and removed
/// none. The guard's drop frees the request there.
#[test]
fn a_told_next_life_takes_the_place_of_the_object_a_request_runs_on() {
    const URL: &str = "grpc://10.0.0.1:8000";
    let mut told = Told::new();
    let first = told.store.upsert(facts(URL, 1)).id();
    let mut watcher = watching(&told, 1);
    let registry = Arc::clone(watcher.objects().registry());
    let before = registry.get_by_url(URL).expect("an object");
    let named = registry.get_id_by_url_or_reservation(URL);
    let in_flight = WorkerLoadGuard::with_key(Arc::clone(&before), None);
    assert_eq!(before.load(), 1, "the request the guard counts");
    let mut events = registry.subscribe_events();
    let old = told.row(first);
    let change = told.store.upsert(facts(URL, 2));
    assert!(matches!(change, MembershipChange::Replaced { .. }));
    let event = told.event(change, Some(&old));
    assert_eq!(watcher.take(&event, Instant::now()), Ok(()));
    assert_eq!(watched(&watcher), held(&told.store));
    laid(&watcher);
    let after = registry.get_by_url(URL).expect("an object");
    assert!(!Arc::ptr_eq(&before, &after), "another object");
    let renamed = registry.get_id_by_url_or_reservation(URL);
    assert_eq!(renamed, named, "the registry's id of the address");
    assert_eq!(after.load(), 1, "the request in flight");
    let heard: Vec<&str> = iter::from_fn(|| events.try_recv().ok())
        .map(|event| match event {
            RegistryEvent::Registered { .. } => "registered",
            RegistryEvent::Replaced { .. } => "replaced",
            RegistryEvent::Removed { .. } => "removed",
            RegistryEvent::StatusChanged { .. } => "status",
        })
        .collect();
    assert_eq!(heard, ["replaced"]);
    drop(in_flight);
    assert_eq!((after.load(), before.load()), (0, 0), "its end");
}

/// An event that does not land where the store stands loses the
/// watcher its place, and the next snapshot restores it. The event
/// lays no object, and the snapshot keeps the object of a row that
/// stands through it.
#[test]
fn a_change_that_does_not_land_loses_the_place_and_a_snapshot_restores_it() {
    let mut told = Told::new();
    let first = told.store.upsert(facts("grpc://10.0.0.1:8000", 1)).id();
    let mut watcher = watching(&told, 8);
    let object = |watcher: &Watcher<Members>| {
        let objects = watcher.objects();
        let id = objects.object(first).expect("the first row's object");
        objects.registry().get(&id).expect("it stands")
    };
    let stood = object(&watcher);
    let now = Instant::now();
    // The watcher is not told this one.
    let change = told.store.upsert(facts("grpc://10.0.0.2:8000", 1));
    let _untold = told.event(change, None);
    let change = told.store.upsert(facts("grpc://10.0.0.3:8000", 1));
    let event = told.event(change, None);
    assert_eq!(watcher.take(&event, now), Err(WatchPositionLost::Apart));
    assert_eq!(watcher.at(), None);
    laid(&watcher);
    assert_eq!(watcher.request().resume_seq, 0);
    for page in told.pages(2) {
        assert_eq!(watcher.take(&page, now), Ok(()));
    }
    assert_eq!(watched(&watcher), held(&told.store));
    laid(&watcher);
    assert!(
        Arc::ptr_eq(&stood, &object(&watcher)),
        "the object that stood"
    );
    assert_eq!(watcher.request().resume_seq, told.seq);
    assert_eq!(watcher.snapshots(), 2);
}

#[test]
fn a_lease_filed_between_watch_snapshots_stays_on_file() {
    let told = Told::new();
    let id = told.store.upsert(facts("grpc://10.0.0.1:8000", 1)).id();
    let mut watcher = watching(&told, 8);
    let store = Arc::clone(watcher.store());
    let leases: &MemoryStore = &store;
    let (gateway, now) = (GatewayId(1), Instant::now());
    let lease = LeaseId(1);
    leases
        .issue(LeaseRecord {
            lease: Lease {
                id: lease,
                ..Lease::default()
            },
            gateway,
            request: 1,
            target: id,
            picked: PickRecord::default(),
            decode: None,
            untold: false,
            term: 0,
            issued_at: now,
            dispatch_deadline: now + Duration::from_secs(1),
            state: LeaseState::ISSUED,
        })
        .expect("filed");
    assert_eq!(leases.live(gateway), 1);

    let word = worker_wire::start_again(Position::default());
    assert_eq!(watcher.take(&word, now), Err(WatchPositionLost::Required));
    assert_eq!(watcher.request().resume_seq, 0);
    assert_eq!(watcher.take(&told.pages(8)[0], now), Ok(()));
    assert_eq!(watcher.snapshots(), 2);
    assert_eq!(leases.live(gateway), 1);
    assert!(leases.get(gateway, lease).is_some());
}

/// The controller's word, an event of the tail with no snapshot behind
/// it or inside one, a page of another snapshot or at a place held, and
/// an event of no known kind each lose the place.
#[test]
fn the_controllers_word_and_an_event_out_of_its_order_lose_the_place() {
    let mut told = Told::new();
    told.store.upsert(facts("grpc://10.0.0.1:8000", 1));
    told.store.upsert(facts("grpc://10.0.0.2:8000", 1));
    let now = Instant::now();
    let pages = told.pages(1);
    let change = told.store.upsert(facts("grpc://10.0.0.3:8000", 1));
    let event = told.event(change, None);

    let mut watcher = over(Arc::new(MemoryStore::new()));
    assert_eq!(
        watcher.take(&event, now),
        Err(WatchPositionLost::Order),
        "no snapshot"
    );
    assert_eq!(watcher.request().resume_seq, 0);
    assert_eq!(watcher.take(&pages[0], now), Ok(()));
    assert_eq!(
        watcher.take(&event, now),
        Err(WatchPositionLost::Order),
        "inside one"
    );
    // A page of a snapshot at another place, and one of another epoch.
    let (seq, epoch) = (pages[0].seq, pages[0].membership_epoch);
    for (seq, epoch) in [(seq + 1, epoch), (seq, epoch + 1)] {
        assert_eq!(watcher.request().resume_seq, 0);
        assert_eq!(watcher.take(&pages[0], now), Ok(()));
        let page = proto::WorkerSnapshot {
            workers: Vec::new(),
            last: true,
        };
        let other = worker_wire::event(Event::Snapshot(page), seq, epoch, TERM);
        assert_eq!(
            watcher.take(&other, now),
            Err(WatchPositionLost::Order),
            "another's"
        );
    }
    // A page at a place held.
    let mut watcher = watching(&told, 8);
    let again = told.pages(8);
    assert_eq!(
        watcher.take(&again[0], now),
        Err(WatchPositionLost::Order),
        "held"
    );
    // An event of a kind this build does not know.
    let mut watcher = watching(&told, 8);
    let unknown = proto::WorkerEvent {
        seq: told.seq + 1,
        term: TERM,
        ..proto::WorkerEvent::default()
    };
    let lost = watcher.take(&unknown, now);
    assert!(
        matches!(lost, Err(WatchPositionLost::Unread { path: "event", .. })),
        "{lost:?}"
    );

    // The answer of a registration that states several ranks rides no
    // watch: a watcher that meets it lets the stream go by its name.
    let mut watcher = watching(&told, 8);
    let ranks = worker_wire::event(
        Event::Ranks(proto::RankRows::default()),
        told.seq + 1,
        MemoryStore::epoch(&told.store),
        TERM,
    );
    assert_eq!(
        watcher.take(&ranks, now),
        Err(WatchPositionLost::Unread {
            path: "membership.ranks",
            why: "a registration's answer rides no watch",
        })
    );
    assert_eq!(watcher.at(), None);

    let mut watcher = watching(&told, 8);
    let word = worker_wire::start_again(Position::default());
    assert_eq!(watcher.take(&word, now), Err(WatchPositionLost::Required));
    assert_eq!(watcher.at(), None);
    assert_eq!(watched(&watcher), held(&told.store), "the rows stand");
}

/// A stream cut inside a snapshot starts the snapshot again, and a row
/// or a change the conversion refuses loses the place.
#[test]
fn a_cut_snapshot_starts_again_and_a_refused_row_loses_the_place() {
    let mut told = Told::new();
    told.store.upsert(facts("grpc://10.0.0.1:8000", 1));
    told.store.upsert(facts("grpc://10.0.0.2:8000", 1));
    let now = Instant::now();
    let mut watcher = over(Arc::new(MemoryStore::new()));
    assert_eq!(watcher.take(&told.pages(1)[0], now), Ok(()));
    assert_eq!(watcher.request().resume_seq, 0);
    let change = told.store.upsert(facts("grpc://10.0.0.3:8000", 1));
    let _told_to_others = told.event(change, None);
    for page in told.pages(2) {
        assert_eq!(watcher.take(&page, now), Ok(()));
    }
    assert_eq!(watched(&watcher), held(&told.store));

    let blank = proto::WorkerSnapshot {
        workers: vec![proto::WorkerRow::default()],
        last: true,
    };
    let page = worker_wire::event(Event::Snapshot(blank), told.seq + 1, 9, TERM);
    let mut watcher = watching(&told, 8);
    let word = worker_wire::start_again(Position::default());
    assert_eq!(watcher.take(&word, now), Err(WatchPositionLost::Required));
    assert_eq!(watcher.request().resume_seq, 0);
    let lost = watcher.take(&page, now);
    assert!(
        matches!(lost, Err(WatchPositionLost::Unread { .. })),
        "{lost:?}"
    );
    assert_eq!(watched(&watcher), held(&told.store), "the rows stand");
    let later = told.pages(8);
    assert_eq!(
        watcher.take(&later[0], now),
        Err(WatchPositionLost::Order),
        "let go"
    );

    let mut watcher = watching(&told, 8);
    let blank = Event::Registered(proto::WorkerRow::default());
    let blank = worker_wire::event(blank, told.seq + 1, 9, TERM);
    let lost = watcher.take(&blank, now);
    assert!(
        matches!(lost, Err(WatchPositionLost::Unread { .. })),
        "{lost:?}"
    );
    assert_eq!(watcher.at(), None);
    assert_eq!(watched(&watcher), held(&told.store), "the rows stand");
}

/// A stream that lost the place is let go: the pages it goes on to
/// tell are refused, so no part of a snapshot changes the store, and
/// the stream the next request opens is taken from its first page.
#[test]
fn a_stream_that_lost_the_place_tells_nothing_more() {
    let told = Told::new();
    for n in 1..=3 {
        told.store
            .upsert(facts(&format!("grpc://10.0.0.{n}:8000"), 1));
    }
    let now = Instant::now();
    let mut watcher = over(Arc::new(MemoryStore::new()));
    told.store.upsert(facts("grpc://10.0.0.4:8000", 1));
    let before = watched(&watcher);
    let pages = told.pages(1);
    let blank = proto::WorkerSnapshot {
        workers: vec![proto::WorkerRow::default()],
        last: false,
    };
    let (seq, epoch) = (pages[0].seq, pages[0].membership_epoch);
    let blank = worker_wire::event(Event::Snapshot(blank), seq, epoch, TERM);
    assert_eq!(watcher.take(&pages[0], now), Ok(()));
    let lost = watcher.take(&blank, now);
    assert!(
        matches!(lost, Err(WatchPositionLost::Unread { .. })),
        "{lost:?}"
    );
    for page in &pages[2..] {
        assert_eq!(watcher.take(page, now), Err(WatchPositionLost::Order));
    }
    assert_eq!(watcher.at(), None);
    assert_eq!(watched(&watcher), before, "the rows stand");

    assert_eq!(watcher.request().resume_seq, 0);
    for page in &pages {
        assert_eq!(watcher.take(page, now), Ok(()));
    }
    assert_eq!(watched(&watcher), held(&told.store));
}

/// The watcher loses its place when the store's journal refuses a
/// snapshot. The store keeps its rows.
#[test]
fn a_snapshot_a_stores_journal_refuses_loses_the_place() {
    let told = Told::new();
    told.store.upsert(facts("grpc://10.0.0.1:8000", 1));
    let store = Arc::new(MemoryStore::journaled(Arc::new(Log::new(8))));
    let mut watcher = over(Arc::clone(&store));
    // A place under no term, which a log takes from nobody.
    let mut page = told.pages(8).remove(0);
    page.term = 0;
    assert_eq!(
        watcher.take(&page, Instant::now()),
        Err(WatchPositionLost::Apart)
    );
    assert_eq!(watcher.at(), None);
    assert_eq!(watched(&watcher).1, Vec::new(), "no row stands");
    assert!(watcher.objects().is_empty(), "and no object is laid");
}

/// A watcher that followed one registration behind its snapshot, with
/// the controller's side and that event.
fn followed() -> (Told, Watcher<Members>, proto::WorkerEvent) {
    let mut told = Told::new();
    told.store.upsert(facts("grpc://10.0.0.1:8000", 1));
    let mut watcher = watching(&told, 8);
    let change = told.store.upsert(facts("grpc://10.0.0.2:8000", 1));
    let event = told.event(change, None);
    assert_eq!(watcher.take(&event, Instant::now()), Ok(()));
    (told, watcher, event)
}

/// An event of the tail at a place not past the last loses the place:
/// the last event told again, a generation's needs behind it, and an
/// event under a term below the place's. So does a change at a new
/// place stamped with the epoch the store holds already: it moves no
/// epoch, so it did not land.
#[test]
fn a_place_not_past_the_last_and_an_epoch_held_already_lose_the_place() {
    let now = Instant::now();
    let lost =
        |watcher: &mut Watcher<Members>, event: &proto::WorkerEvent, by: WatchPositionLost| {
            let rows = watched(watcher);
            assert_eq!(watcher.take(event, now), Err(by));
            assert_eq!(watcher.at(), None);
            assert_eq!(watched(watcher), rows, "the rows stand");
            laid(watcher);
            assert_eq!(watcher.request().resume_seq, 0);
        };

    let (_, mut watcher, event) = followed();
    lost(&mut watcher, &event, WatchPositionLost::Order);

    let (told, mut watcher, _) = followed();
    let epoch = MemoryStore::epoch(&told.store);
    let needs = Event::Needs(proto::NeedsSummary::default());
    let needs = worker_wire::event(needs, told.seq - 1, epoch, TERM);
    lost(&mut watcher, &needs, WatchPositionLost::Order);

    let (mut told, mut watcher, _) = followed();
    let change = told.store.upsert(facts("grpc://10.0.0.3:8000", 1));
    let mut older = told.event(change, None);
    older.term = TERM - 1;
    lost(&mut watcher, &older, WatchPositionLost::Order);

    let (_, mut watcher, event) = followed();
    let mut again = event;
    again.seq += 1;
    lost(&mut watcher, &again, WatchPositionLost::Apart);
}

/// The gateway the hosts of the cases below are at their controller, and
/// another gateway of that controller.
const OWN: GatewayId = GatewayId(9);
const ANOTHER: GatewayId = GatewayId(7);
/// A worker that another gateway alone reaches, and one every gateway
/// reaches, in the order a sort of their addresses leaves them.
const THEIRS: &str = "grpc://10.0.0.1:8000";
const ANYONES: &str = "grpc://10.0.0.2:8000";

/// `facts` as a row that `only` alone reaches.
fn reached_by(only: GatewayId, facts: WorkerFacts) -> WorkerFacts {
    WorkerFacts {
        reachable_from: Reachability::Gateway(only),
        ..facts
    }
}

/// [`watching`] for a host that is the gateway `own` at its controller:
/// its holder is told so ahead of the snapshot, as a watcher that opens
/// on a link tells it.
fn watching_as(told: &Told, rows: usize, own: GatewayId) -> Watcher<Members> {
    let mut watcher = over(Arc::new(MemoryStore::new()));
    watcher.objects().follow_as(own);
    for page in told.pages(rows) {
        assert_eq!(watcher.take(&page, Instant::now()), Ok(()));
    }
    assert_eq!(watched(&watcher), held(&told.store));
    laid(&watcher);
    watcher
}

/// The addresses of the workers the watcher's host holds an object of
/// for the cases' model, sorted: the list a route of that host reads.
fn dialed(watcher: &Watcher<Members>) -> Vec<String> {
    let list = watcher.objects().registry().get_by_model("m");
    let mut urls: Vec<_> = list.iter().map(|worker| worker.url().to_owned()).collect();
    urls.sort_unstable();
    urls
}

/// A row that one gateway alone reaches is a place for that gateway and
/// for no other. A watch tells the row to every host, and the controller
/// answers that worker to its own gateway alone. A host that is another
/// gateway keeps the row in its copy and holds no object of it. So its
/// own engine, which decides a request where the controller gave no
/// answer, sends none there: the socket is another gateway's.
#[test]
fn a_hosts_own_engine_places_no_request_on_a_row_another_gateway_alone_reaches() {
    use crate::{
        document::spec::{AppliedSpec, PolicySpec},
        engine::{
            in_process::{lists::PublishedList, WorkerLists},
            InProcess, PlaceRequest,
        },
    };

    let told = Told::new();
    let mut theirs = None;
    for facts in [reached_by(ANOTHER, facts(THEIRS, 1)), facts(ANYONES, 1)] {
        let id = told.store.upsert(facts).id();
        let revision = told.row(id).revision;
        let ready = told.store.set_status(id, WorkerStatus::Ready, revision);
        ready.expect("a status change");
        theirs.get_or_insert(id);
    }
    let watcher = watching_as(&told, 2, OWN);

    // The row stands in the copy under the id the registry reserved for
    // its address, and the registry holds no worker under that id.
    let objects = watcher.objects();
    let reserved = objects.object(theirs.expect("the first row"));
    let reserved = reserved.expect("the row's entry stands");
    assert!(objects.registry().get(&reserved).is_none(), "no object");
    assert_eq!(dialed(&watcher), [ANYONES]);

    // The list a host's route reads for the model: the one worker its
    // host dials, told ready.
    let list = objects.registry().get_by_model("m");
    assert!(list.iter().all(|worker| worker.is_healthy()), "told ready");
    let mut document = PolicySpec::preset("random").expect("a built-in preset");
    document.generation = 1;
    let spec = AppliedSpec::validate(&document).expect("the document validates");
    let engine: &'static InProcess = Box::leak(Box::new(InProcess::new(spec)));
    let members = PublishedList::new(list);
    let request = PlaceRequest::of("m", WorkerLists::Single(members.lent()));
    for _ in 0..64 {
        let placed = engine.place(&request);
        let placed = placed.expect("a worker every gateway reaches is ready");
        assert_eq!(
            placed.worker.url(),
            ANYONES,
            "the one worker this host dials"
        );
    }
}

/// The row of a worker another gateway alone reaches follows its
/// controller's word as every row does. A status, a change in place, a
/// next life and a removal each land, and the copy holds what the
/// controller holds. No object of the worker stands at any of them, and
/// its removal leaves no id reserved for its address.
#[test]
fn a_row_another_gateway_alone_reaches_follows_each_change_with_no_object() {
    let mut told = Told::new();
    let theirs = told.store.upsert(reached_by(ANOTHER, facts(THEIRS, 1)));
    let theirs = theirs.id();
    told.store.upsert(facts(ANYONES, 1));
    let mut watcher = watching_as(&told, 2, OWN);
    let now = Instant::now();
    let mut follows = |told: &mut Told, change: MembershipChange, before: Option<&WorkerRow>| {
        let event = told.event(change, before);
        assert_eq!(watcher.take(&event, now), Ok(()), "{change:?}");
        assert_eq!(watched(&watcher), held(&told.store), "{change:?}");
        laid(&watcher);
        assert_eq!(dialed(&watcher), [ANYONES], "{change:?}");
    };

    let revision = told.row(theirs).revision;
    let change = told.store.set_status(theirs, WorkerStatus::Ready, revision);
    follows(&mut told, change.expect("a status change"), None);

    let patch = WorkerPatch {
        labels: Some(BTreeMap::from([("zone".to_owned(), "a".to_owned())])),
        priority: None,
        overload: None,
    };
    let revision = told.row(theirs).revision;
    let change = told.store.patch(theirs, patch, revision);
    follows(&mut told, change.expect("a patch"), None);

    let old = told.row(theirs);
    let change = told.store.upsert(reached_by(ANOTHER, facts(THEIRS, 2)));
    let MembershipChange::Replaced { new: theirs, .. } = change else {
        panic!("a next life replaces the row: {change:?}");
    };
    follows(&mut told, change, Some(&old));

    let last = told.row(theirs);
    let change = told.store.remove(theirs, last.revision);
    follows(&mut told, change.expect("a removal"), Some(&last));
    let registry = watcher.objects().registry();
    let reserved = registry.get_id_by_url_or_reservation(THEIRS);
    assert_eq!(reserved, None, "the removal leaves no id reserved");
}

/// A row's reach turns with its next life. One that turns to name its
/// host, or every gateway, takes its object there and stands in the
/// host's lists. One that turns to name another gateway loses its object
/// there, and its row stays in the copy.
#[test]
fn a_row_that_turns_to_its_host_takes_its_object_and_one_that_turns_away_loses_it() {
    let mut told = Told::new();
    let theirs = told.store.upsert(reached_by(ANOTHER, facts(THEIRS, 1)));
    let anyones = told.store.upsert(facts(ANYONES, 1)).id();
    let mut watcher = watching_as(&told, 2, OWN);
    let now = Instant::now();
    let mut turns = |told: &mut Told, old: WorkerId, next: WorkerFacts, dials: &[&str]| {
        let old = told.row(old);
        let change = told.store.upsert(next);
        let MembershipChange::Replaced { new, .. } = change else {
            panic!("a next life replaces the row: {change:?}");
        };
        let event = told.event(change, Some(&old));
        assert_eq!(watcher.take(&event, now), Ok(()), "{change:?}");
        assert_eq!(watched(&watcher), held(&told.store), "{change:?}");
        laid(&watcher);
        assert_eq!(dialed(&watcher), dials, "{change:?}");
        new
    };

    let own = reached_by(OWN, facts(THEIRS, 2));
    let theirs = turns(&mut told, theirs.id(), own, &[THEIRS, ANYONES]);
    let away = reached_by(ANOTHER, facts(ANYONES, 2));
    let anyones = turns(&mut told, anyones, away, &[THEIRS]);
    let away = reached_by(ANOTHER, facts(THEIRS, 3));
    turns(&mut told, theirs, away, &[]);
    turns(&mut told, anyones, facts(ANYONES, 3), &[ANYONES]);
}

/// The gateway a row names holds the row's object, and so does a host
/// whose holder was told no gateway: a watcher that opened on no link.
/// A snapshot behind a lost place keeps the entry of a row another
/// gateway reaches as it stood, with no object.
#[test]
fn a_row_that_names_its_host_gets_its_object_and_a_snapshot_keeps_an_entry_alone() {
    let mut told = Told::new();
    told.store.upsert(reached_by(ANOTHER, facts(THEIRS, 1)));
    told.store.upsert(facts(ANYONES, 1));
    assert_eq!(dialed(&watching_as(&told, 2, ANOTHER)), [THEIRS, ANYONES]);
    assert_eq!(dialed(&watching(&told, 2)), [THEIRS, ANYONES]);

    let mut watcher = watching_as(&told, 2, OWN);
    let now = Instant::now();
    // The watcher is not told the first of two changes: the second does
    // not land, and the next stream starts from a snapshot.
    const THIRD: &str = "grpc://10.0.0.3:8000";
    const FOURTH: &str = "grpc://10.0.0.4:8000";
    let change = told.store.upsert(facts(THIRD, 1));
    let _untold = told.event(change, None);
    let change = told.store.upsert(facts(FOURTH, 1));
    let event = told.event(change, None);
    assert_eq!(watcher.take(&event, now), Err(WatchPositionLost::Apart));
    assert_eq!(watcher.request().resume_seq, 0);
    for page in told.pages(8) {
        assert_eq!(watcher.take(&page, now), Ok(()));
    }
    assert_eq!(watched(&watcher), held(&told.store));
    laid(&watcher);
    assert_eq!(dialed(&watcher), [ANYONES, THIRD, FOURTH]);
}

const WAIT: Duration = Duration::from_secs(5);
const BREAKER: gateway_veto::Kind = gateway_veto::Kind::Breaker;
const HALF_MINUTE: Duration = Duration::from_secs(30);

/// A watcher over two workers the controller told ready, the link its
/// keeper would hold, and that link's peer behind its hello. The host
/// turned the saying of its breaker vetoes on where `says`.
async fn lifting(says: bool) -> (Told, Watcher<Members>, Peer, [WorkerId; 2]) {
    let told = Told::new();
    let rows = ["grpc://10.0.0.1:8000", "grpc://10.0.0.2:8000"].map(|key| {
        let id = told.store.upsert(facts(key, 1)).id();
        let ready = told
            .store
            .set_status(id, WorkerStatus::Ready, told.row(id).revision);
        ready.expect("the row turns ready");
        id
    });
    let watcher = watching(&told, 8);
    let mut peer = Peer::new(2);
    peer.read_hello().await;
    if says {
        peer.link.say_breaker_vetoes();
    }
    (told, watcher, peer, rows)
}

/// The object the watcher holds for `row`.
fn object_of(watcher: &Watcher<Members>, row: WorkerId) -> Arc<dyn Worker> {
    watcher.objects().object_of(row).expect("the row's object")
}

fn ready_with(watcher: &mut Watcher<Members>, row: WorkerId, health: u32) {
    let ready = proto::WorkerStatus::Ready as i32;
    let status = Event::Status(proto::StatusChanged {
        worker_id: row.0,
        old: ready,
        new: ready,
        health,
    });
    let seq = watcher.at().expect("a snapshot").seq + 1;
    let event = worker_wire::event(status, seq, watcher.store().epoch() + 1, TERM);
    watcher
        .take(&event, time::Instant::now().into_std())
        .expect("a status");
}

#[tokio::test(start_paused = true)]
async fn a_watched_relabel_keeps_the_veto_until_the_row_clears_it() {
    let veto = proto::HealthFlag::Healthy as u32 | proto::HealthFlag::Overloaded as u32;
    for (model, keep) in [("m", true), ("n", true), ("m", false), ("n", false)] {
        let (told, mut watcher, _, [id, _]) = lifting(false).await;
        ready_with(&mut watcher, id, veto);
        let registry = Arc::clone(watcher.objects().registry());
        let before = registry.overload_edges();
        let old = object_of(&watcher, id);
        assert!(old.is_overloaded());
        let mut row = told.row(id);
        row.revision += 1;
        row.facts.priority += 1;
        row.facts.models = vec![model.to_owned()];
        row.overloaded = keep;
        let event = worker_wire::event(
            worker_wire::relabelled(&row),
            watcher.at().expect("the veto").seq + 1,
            watcher.store().epoch() + 1,
            TERM,
        );
        watcher
            .take(&event, time::Instant::now().into_std())
            .expect("a relabel");
        let new = object_of(&watcher, id);
        assert!(!Arc::ptr_eq(&new, &old));
        assert_eq!(new.is_overloaded(), keep);
        assert_eq!(registry.overload_edges() - before, u64::from(!keep));
        for name in ["m", "n"] {
            assert_eq!(
                registry.overloaded_worker_count(name),
                usize::from(keep && model == name)
            );
        }
    }
}

#[tokio::test(start_paused = true)]
async fn a_snapshot_restores_a_veto_and_an_older_controllers_status_leaves_none() {
    let (told, mut watcher, _, [first, second]) = lifting(false).await;
    let worker = object_of(&watcher, first);
    assert!(!worker.is_overloaded());
    let now = time::Instant::now().into_std();
    let mut floor = watcher.at().expect("the first snapshot");
    floor.seq += 1;
    let again = worker_wire::start_again(floor);
    assert_eq!(watcher.take(&again, now), Err(WatchPositionLost::Required));
    assert_eq!(watcher.request().resume_seq, 0);
    let mut page = told.pages(8).remove(0);
    page.seq = floor.seq;
    page.membership_epoch += 1;
    let Some(Event::Snapshot(snapshot)) = &mut page.event else {
        panic!("the snapshot");
    };
    let row = snapshot
        .workers
        .iter_mut()
        .find(|row| row.id == first.0)
        .expect("the first row");
    row.health |= proto::HealthFlag::Overloaded as u32;
    watcher.take(&page, now).expect("the new snapshot");
    assert!(worker.is_overloaded());
    assert!(!object_of(&watcher, second).is_overloaded());
    ready_with(&mut watcher, first, proto::HealthFlag::Healthy as u32);
    assert!(!worker.is_overloaded());
    assert!(Arc::ptr_eq(&worker, &object_of(&watcher, first)));
}

fn round_robin(shed_when_all_vetoed: bool) -> &'static InProcess {
    let mut spec = PolicySpec::preset("round_robin").expect("a preset");
    spec.generation = 1;
    spec.bindings[0].overload = Some(OverloadSpec {
        shed_when_all_vetoed,
        ..OverloadSpec::default()
    });
    let spec = AppliedSpec::validate(&spec).expect("a valid profile");
    Box::leak(Box::new(InProcess::new(spec)))
}

#[tokio::test(start_paused = true)]
async fn a_late_controller_leaves_its_overload_veto_in_force() {
    let (_, mut watcher, peer, [first, second]) = lifting(false).await;
    let workers = [first, second].map(|id| object_of(&watcher, id));
    let list = PublishedList::new(workers.clone().into());
    let engine = round_robin(true);
    let request = PlaceRequest::of("m", WorkerLists::Single(list.lent()));
    let veto = proto::HealthFlag::Healthy as u32 | proto::HealthFlag::Overloaded as u32;
    ready_with(&mut watcher, first, veto);
    for _ in 0..workers.len() {
        let asked = engine
            .place_asked(&peer.link, watcher.objects(), &request, WAIT)
            .await;
        assert!(matches!(
            asked.unavailable(),
            Some(DecisionUnavailable::Late)
        ));
        let placed = asked.place(&request).expect("one worker has room");
        assert!(Arc::ptr_eq(&placed.worker, &workers[1]));
    }

    ready_with(&mut watcher, second, veto);
    let asked = engine
        .place_asked(&peer.link, watcher.objects(), &request, Duration::ZERO)
        .await;
    assert!(matches!(
        asked.place(&request),
        Err(Unplaced::Shed {
            reason: ShedReason::Saturated,
            emptied_by: "not-overloaded",
            ..
        })
    ));
    let steering = round_robin(false)
        .place_asked(&peer.link, watcher.objects(), &request, Duration::ZERO)
        .await;
    assert!(
        steering.place(&request).is_ok(),
        "the profile allows a pick"
    );

    let healthy = proto::HealthFlag::Healthy as u32;
    for (cleared, available) in [(first, 0), (second, 1)] {
        ready_with(&mut watcher, cleared, healthy);
        let asked = engine
            .place_asked(&peer.link, watcher.objects(), &request, Duration::ZERO)
            .await;
        let placed = asked.place(&request).expect("the watch lifted one veto");
        assert!(Arc::ptr_eq(&placed.worker, &workers[available]));
        ready_with(&mut watcher, cleared, veto);
    }
}

/// Fails the object the watcher holds for `row` until its breaker opens:
/// five failures in a row, by the worker crate's default.
fn opens(watcher: &Watcher<Members>, row: WorkerId) {
    let object = object_of(watcher, row);
    for _ in 0..5 {
        object.record_circuit_breaker_outcome(false);
    }
    assert_eq!(object.circuit_breaker_state(), CircuitState::Open);
}

/// The controller writes `status` on `row`, the watcher lays the event
/// that tells it, and the lift is said behind that lay over `link`: what
/// a keeper's loop does with each event of its watch.
fn tells(
    told: &mut Told,
    watcher: &mut Watcher<Members>,
    link: &Link,
    row: WorkerId,
    status: WorkerStatus,
) {
    let revision = told.row(row).revision;
    let change = told.store.set_status(row, status, revision);
    let event = told.event(change.expect("a status change"), None);
    let wrote = watcher.lay(&event, Instant::now());
    assert_eq!(wrote, Ok(Wrote::Row(row)));
    watcher.lift(link, Wrote::Row(row));
}

/// A veto frame of the breaker's kind on `row`, as the link says it: a
/// length of zero is a lift.
fn veto_of(row: WorkerId, for_micros: u32) -> gateway_frame::Frame {
    gateway_frame::Frame::Veto(proto::GatewayVeto {
        worker_id: row.0,
        kind: BREAKER.into(),
        for_micros,
        clear: for_micros == 0,
    })
}

/// The next frame the link said, inside the wait.
async fn said(peer: &mut Peer) -> gateway_frame::Frame {
    let next = time::timeout(WAIT, peer.reports.next()).await;
    let said = next.expect("a frame in time").expect("a frame");
    said.frame.expect("the frame's body")
}

/// Whether the link said nothing more.
fn silent(peer: &mut Peer) -> bool {
    poll(pin!(peer.reports.next())).is_pending()
}

/// A status the watch tells lifts the link's veto of the breaker's kind
/// where it puts the worker's breaker on trial. The breaker of the host's
/// own object opens, and its window's veto is said. A status that turns
/// away leaves the breaker open: nothing is said, and the veto stands. The
/// status that turns ready puts the breaker on trial, and the lift is said
/// behind that lay. A trial that fails opens the breaker again, and the
/// veto of its new window is said again.
#[tokio::test]
async fn a_told_status_that_puts_the_breaker_on_trial_lifts_the_links_veto() {
    let (mut told, mut watcher, mut peer, [refused, other]) = lifting(true).await;
    let link = peer.link.clone();
    let (session, _) = link.standing_session().expect("a session stands");
    opens(&watcher, refused);
    link.veto_window(refused, HALF_MINUTE, &[other], session);
    assert_eq!(said(&mut peer).await, veto_of(refused, 30_000_000));

    tells(
        &mut told,
        &mut watcher,
        &link,
        refused,
        WorkerStatus::NotReady,
    );
    let object = object_of(&watcher, refused);
    assert_eq!(object.circuit_breaker_state(), CircuitState::Open);
    assert!(silent(&mut peer) && link.breaker_vetoes().contains(&refused));

    tells(&mut told, &mut watcher, &link, refused, WorkerStatus::Ready);
    let object = object_of(&watcher, refused);
    assert_eq!(object.circuit_breaker_state(), CircuitState::HalfOpen);
    assert_eq!(said(&mut peer).await, veto_of(refused, 0));
    assert!(silent(&mut peer) && !link.breaker_vetoes().contains(&refused));

    object.record_circuit_breaker_outcome(false);
    assert_eq!(object.circuit_breaker_state(), CircuitState::Open);
    link.veto_window(refused, HALF_MINUTE, &[other], session);
    assert_eq!(said(&mut peer).await, veto_of(refused, 30_000_000));
}

/// A lay lifts the veto of the worker whose status it wrote and of no
/// other, and says no frame where the link holds none. Both workers'
/// breakers open, and the link holds the second worker's veto alone. The
/// second worker's breaker is then closed by its host's hand, with
/// nothing told of that worker. The first worker's status turns away and
/// back: its breaker goes on trial, nothing is said, and the second
/// worker's veto stands. A status told of the second worker, whichever
/// way it turns, lifts that veto behind its lay.
#[tokio::test]
async fn a_lay_lifts_no_veto_of_another_worker_and_says_none_the_link_does_not_hold() {
    let (mut told, mut watcher, mut peer, [first, second]) = lifting(true).await;
    let link = peer.link.clone();
    let (session, _) = link.standing_session().expect("a session stands");
    opens(&watcher, first);
    opens(&watcher, second);
    link.veto_window(second, HALF_MINUTE, &[first], session);
    assert_eq!(said(&mut peer).await, veto_of(second, 30_000_000));
    object_of(&watcher, second).reset_circuit_breaker();

    tells(
        &mut told,
        &mut watcher,
        &link,
        first,
        WorkerStatus::NotReady,
    );
    tells(&mut told, &mut watcher, &link, first, WorkerStatus::Ready);
    let trial = object_of(&watcher, first).circuit_breaker_state();
    let closed = object_of(&watcher, second).circuit_breaker_state();
    assert_eq!(
        (trial, closed),
        (CircuitState::HalfOpen, CircuitState::Closed)
    );
    assert!(silent(&mut peer) && link.breaker_vetoes().contains(&second));

    tells(
        &mut told,
        &mut watcher,
        &link,
        second,
        WorkerStatus::NotReady,
    );
    assert_eq!(said(&mut peer).await, veto_of(second, 0));
    assert!(silent(&mut peer) && !link.breaker_vetoes().contains(&second));
}

/// A link whose host did not turn the saying on lifts nothing. The veto is
/// the host's own, said by `Link::veto`, and it stands where the worker's
/// breaker goes on trial.
#[tokio::test]
async fn a_link_that_was_not_told_lifts_no_veto() {
    let (mut told, mut watcher, mut peer, [refused, _]) = lifting(false).await;
    let link = peer.link.clone();
    opens(&watcher, refused);
    link.veto(refused, BREAKER, HALF_MINUTE).expect("a veto");
    assert_eq!(said(&mut peer).await, veto_of(refused, 30_000_000));

    tells(
        &mut told,
        &mut watcher,
        &link,
        refused,
        WorkerStatus::NotReady,
    );
    tells(&mut told, &mut watcher, &link, refused, WorkerStatus::Ready);
    let trial = object_of(&watcher, refused).circuit_breaker_state();
    assert_eq!(trial, CircuitState::HalfOpen);
    assert!(silent(&mut peer) && link.breaker_vetoes().contains(&refused));
}

/// A snapshot's last page lays every worker's status, and lifts the veto
/// of a worker whose breaker it puts on trial. The watcher is told the
/// worker away and loses its place, and the controller turns the worker
/// ready where no event reaches the watcher. Of the next snapshot's two
/// pages the first writes no status and says nothing, and the last says
/// the lift.
#[tokio::test]
async fn a_snapshots_last_page_lifts_the_veto_of_a_worker_it_puts_on_trial() {
    let (mut told, mut watcher, mut peer, [refused, other]) = lifting(true).await;
    let link = peer.link.clone();
    let (session, _) = link.standing_session().expect("a session stands");
    opens(&watcher, refused);
    link.veto_window(refused, HALF_MINUTE, &[other], session);
    assert_eq!(said(&mut peer).await, veto_of(refused, 30_000_000));
    tells(
        &mut told,
        &mut watcher,
        &link,
        refused,
        WorkerStatus::NotReady,
    );

    let now = Instant::now();
    let word = worker_wire::start_again(Position::default());
    assert_eq!(watcher.lay(&word, now), Err(WatchPositionLost::Required));
    let revision = told.row(refused).revision;
    let back = told
        .store
        .set_status(refused, WorkerStatus::Ready, revision);
    back.expect("the row turns ready");
    told.seq += 3;
    assert_eq!(watcher.request().resume_seq, 0);
    let pages = told.pages(1);
    let [first, last] = pages.as_slice() else {
        panic!("two pages of one row each");
    };
    assert_eq!(watcher.lay(first, now), Ok(Wrote::Nothing));
    watcher.lift(&link, Wrote::Nothing);
    assert!(silent(&mut peer) && link.breaker_vetoes().contains(&refused));

    assert_eq!(watcher.lay(last, now), Ok(Wrote::Every));
    watcher.lift(&link, Wrote::Every);
    let trial = object_of(&watcher, refused).circuit_breaker_state();
    assert_eq!(trial, CircuitState::HalfOpen);
    assert_eq!(said(&mut peer).await, veto_of(refused, 0));
    assert!(silent(&mut peer) && !link.breaker_vetoes().contains(&refused));
}

/// Behind each lay the link is told the key of the row that entered the
/// list, by the fingerprint of the key that row states, and the row that
/// left it: what a keeper's loop does with each event of its watch. A
/// registration tells its row's key. A replacement tells the new row's,
/// and the old row keeps its own, as a removed row does: a lease or a pin
/// can name either still. A status tells nothing. A snapshot tells the
/// list whole at its last page, and nothing at a page before it.
#[tokio::test]
async fn a_lay_tells_the_link_the_key_of_each_row_that_enters_the_list_or_leaves_it() {
    let (mut told, mut watcher, peer, [first, second]) = lifting(false).await;
    let link = peer.link.clone();
    let key = |key: &str| fingerprint(key.as_bytes());
    let stated = |rows: &[WorkerId]| {
        rows.iter()
            .map(|row| key_of(&link, *row))
            .collect::<Vec<_>>()
    };
    let now = Instant::now();
    let lays = |watcher: &mut Watcher<Members>, event: &proto::WorkerEvent| {
        let wrote = watcher.lay(event, now).expect("the event lands");
        watcher.key(&link, event, wrote);
        wrote
    };
    // The snapshot behind `lifting` was laid with no link in hand.
    assert_eq!(stated(&[first, second]), [0, 0]);

    let third = "grpc://10.0.0.3:8000";
    let change = told.store.upsert(facts(third, 1));
    let registered = change.id();
    lays(&mut watcher, &told.event(change, None));
    assert_eq!(stated(&[registered, first]), [key(third), 0]);

    let revision = told.row(first).revision;
    let away = told
        .store
        .set_status(first, WorkerStatus::NotReady, revision);
    lays(
        &mut watcher,
        &told.event(away.expect("a status change"), None),
    );
    assert_eq!(stated(&[first]), [0], "a status tells no key");

    let old = told.row(registered);
    let change = told.store.upsert(facts(third, 2));
    let replaced = change.id();
    assert!(matches!(change, MembershipChange::Replaced { .. }) && replaced != registered);
    lays(&mut watcher, &told.event(change, Some(&old)));
    assert_eq!(stated(&[registered, replaced]), [key(third); 2]);

    let last = told.row(replaced);
    let change = told.store.remove(replaced, last.revision);
    lays(
        &mut watcher,
        &told.event(change.expect("a removal"), Some(&last)),
    );
    assert_eq!(stated(&[registered, replaced]), [key(third); 2]);

    // The watcher loses its place, and the next snapshot comes in two
    // pages of one row each.
    let word = worker_wire::start_again(Position::default());
    assert_eq!(watcher.lay(&word, now), Err(WatchPositionLost::Required));
    told.seq += 3;
    assert_eq!(watcher.request().resume_seq, 0);
    let pages = told.pages(1);
    let [page, last] = pages.as_slice() else {
        panic!("two pages of one row each");
    };
    assert_eq!(lays(&mut watcher, page), Wrote::Nothing);
    assert_eq!(stated(&[first, second]), [0, 0], "ahead of the last page");
    assert_eq!(lays(&mut watcher, last), Wrote::Every);
    let keys = ["grpc://10.0.0.1:8000", "grpc://10.0.0.2:8000"].map(key);
    assert_eq!(stated(&[first, second]), keys);
    assert_eq!(stated(&[registered, replaced]), [key(third); 2]);
}

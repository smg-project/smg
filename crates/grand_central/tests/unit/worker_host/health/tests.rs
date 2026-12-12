use parking_lot::Mutex;
use smg_worker::{
    identity::basic::Worker,
    registry::{event::WorkerEvent, WorkerRegistry},
    runtime::StallReason,
};
use tokio::sync::broadcast::error::TryRecvError;

use super::*;
use crate::{
    engine::view::WorkerId,
    store::{
        membership::life, HealthPolicy, Registrant, WorkerFacts, WorkerPatch,
        WorkerStatus as RowStatus,
    },
    worker_host::{
        object,
        objects::tests::{keep_rows, lay_standing},
        Members, SoleLead,
    },
};

const URL: &str = "http://a:8000";
const MODEL: &str = "m";

struct Replica {
    store: Arc<MemoryStore>,
    objects: Arc<Objects<Members>>,
    id: ObjectId,
    revision: u64,
}

impl Replica {
    fn new(success_threshold: u32, probes: bool) -> Option<Self> {
        let store = Arc::new(MemoryStore::new());
        let objects = Arc::new(Objects::new(Arc::new(WorkerRegistry::new())));
        let facts = WorkerFacts {
            key: URL.to_string(),
            models: vec![MODEL.to_string()],
            health: HealthPolicy {
                success_threshold,
                probes,
                ..HealthPolicy::default()
            },
            ..WorkerFacts::default()
        };
        let row = objects.upsert(&store, facts, Registrant::Control)?.id();
        let id = objects.object(row)?;
        let revision = objects.registry().get(&id)?.revision();
        Some(Self {
            store,
            objects,
            id,
            revision,
        })
    }

    fn adapter(&self) -> HealthAdapter<Members> {
        HealthAdapter::new(
            Arc::clone(&self.objects),
            Arc::clone(&self.store),
            Arc::new(SoleLead),
            SoleLead::TERM,
        )
    }

    fn object(&self) -> Arc<dyn Worker> {
        let registry = self.objects.registry();
        registry.get(&self.id).expect("a worker")
    }

    #[track_caller]
    /// The two statuses where the case wrote the store around the holder: the
    /// status the store holds for the member `id`, for the holder holds
    /// another row or none.
    fn assert_statuses_around(&self, id: WorkerId, row: Option<RowStatus>, object: ObjectStatus) {
        assert_eq!(self.store.told().status(id), row);
        let stated = self.objects.registry().get(&self.id).map(|w| w.status());
        assert_eq!(stated, Some(object));
    }

    #[track_caller]
    fn assert_statuses(&self, row: Option<RowStatus>, object: ObjectStatus) {
        assert_eq!(
            self.objects
                .told_row_under(&self.store, URL)
                .map(|row| row.status),
            row
        );
        assert_eq!(
            self.objects.registry().get(&self.id).map(|w| w.status()),
            Some(object)
        );
    }
}

struct TestLead(Mutex<Option<u64>>);

impl Lead for TestLead {
    fn term(&self) -> Option<u64> {
        *self.0.lock()
    }
}

/// A lead whose term ends behind a count of its readings. The adapter
/// reads it before it hands a verdict on. A told status reads it under
/// the object's lock, and the store reads it under its own.
struct TurningLead {
    readings: Mutex<u32>,
    leads_for: u32,
}

impl TurningLead {
    fn after(leads_for: u32) -> Arc<Self> {
        Arc::new(Self {
            readings: Mutex::new(0),
            leads_for,
        })
    }
}

impl Lead for TurningLead {
    fn term(&self) -> Option<u64> {
        let mut readings = self.readings.lock();
        *readings += 1;
        Some(if *readings <= self.leads_for { 1 } else { 2 })
    }
}

#[test]
fn a_probe_that_moves_the_object_answers_moved_and_tells_the_row() {
    let replica = Replica::new(1, true).expect("a laid worker");
    let adapter = replica.adapter();
    assert_eq!(
        adapter.probe_outcome(&replica.id, true, replica.revision, ObjectStatus::Pending),
        ProbeAnswer::Moved {
            old: ObjectStatus::Pending,
            new: ObjectStatus::Ready,
        }
    );
    replica.assert_statuses(Some(RowStatus::Ready), ObjectStatus::Ready);
}

#[test]
fn a_probe_short_of_its_threshold_answers_the_status_that_stands() {
    let replica = Replica::new(2, true).expect("a laid worker");
    let adapter = replica.adapter();
    assert_eq!(
        adapter.probe_outcome(&replica.id, false, replica.revision, ObjectStatus::Pending),
        ProbeAnswer::Stood(ObjectStatus::Pending)
    );
    replica.assert_statuses(Some(RowStatus::Pending), ObjectStatus::Pending);
    assert_eq!(
        adapter.probe_outcome(&replica.id, true, replica.revision, ObjectStatus::Ready),
        ProbeAnswer::Stood(ObjectStatus::Pending)
    );
    replica.assert_statuses(Some(RowStatus::Pending), ObjectStatus::Pending);
    assert_eq!(
        adapter.probe_outcome(&replica.id, true, replica.revision, ObjectStatus::Pending),
        ProbeAnswer::Moved {
            old: ObjectStatus::Pending,
            new: ObjectStatus::Ready,
        }
    );
    replica.assert_statuses(Some(RowStatus::Ready), ObjectStatus::Ready);
}

/// A probe's move is one status event of the registry and one told
/// status of the store: the registry's state machine moves the object,
/// and the row is told the status that stands.
#[test]
fn a_probes_move_is_one_status_event_and_one_told_status() {
    let replica = Replica::new(1, true).expect("a laid worker");
    let mut events = replica.objects.registry().subscribe_events();
    let epoch = replica.store.epoch();
    assert_eq!(
        replica
            .adapter()
            .probe_outcome(&replica.id, true, replica.revision, ObjectStatus::Pending),
        ProbeAnswer::Moved {
            old: ObjectStatus::Pending,
            new: ObjectStatus::Ready,
        }
    );
    replica.assert_statuses(Some(RowStatus::Ready), ObjectStatus::Ready);
    assert_eq!(replica.store.epoch(), epoch + 1, "one told status");
    let WorkerEvent::StatusChanged {
        worker_id,
        old_status,
        new_status,
        ..
    } = events.try_recv().expect("a status change")
    else {
        panic!("expected a status change");
    };
    assert_eq!(
        (worker_id, old_status, new_status),
        (replica.id, ObjectStatus::Pending, ObjectStatus::Ready)
    );
    assert!(matches!(events.try_recv(), Err(TryRecvError::Empty)));
}

#[test]
fn an_object_laid_for_a_rows_next_revision_carries_the_veto() {
    let replica = Replica::new(1, true).expect("a laid worker");
    let row = replica.objects.read_row_under(URL).expect("a row");
    let patch = WorkerPatch {
        priority: Some(1),
        ..WorkerPatch::default()
    };
    assert!(replica.object().set_stall(Some(StallReason::Wedged)));
    // The holder lays the row's next revision in the object's place.
    // The replacement takes its running state, the veto with the rest.
    let (store, objects) = (&replica.store, &replica.objects);
    assert!(objects.patch(store, row.id, patch, row.revision).is_some());
    assert_ne!(replica.object().revision(), replica.revision);
    assert_eq!(replica.object().stall_reason(), Some(StallReason::Wedged));
}

/// The store has the term's last word at a told status. A probe's move
/// and a connect signal pass the adapter's reading and the one under
/// the object's lock, and wait at the store's lock through their
/// term's end. They write nothing there: no status moves, the journal
/// is told nothing, and the object takes the status its row holds.
#[test]
fn a_status_whose_term_ended_at_the_stores_lock_writes_nothing() {
    let replica = Replica::new(2, true).expect("a laid worker");
    let turning = || {
        HealthAdapter::new(
            Arc::clone(&replica.objects),
            Arc::clone(&replica.store),
            TurningLead::after(2),
            1,
        )
    };
    let pass = |adapter: &HealthAdapter<Members>| {
        adapter.probe_outcome(&replica.id, true, replica.revision, ObjectStatus::Pending)
    };
    // One pass of the two the policy asks, under a term that stands.
    let standing = replica.adapter();
    assert_eq!(pass(&standing), ProbeAnswer::Stood(ObjectStatus::Pending));
    let epoch = replica.store.epoch();
    // The second moves the object, and its term ends at the store's
    // lock.
    assert_eq!(pass(&turning()), ProbeAnswer::Stale);
    assert_eq!(turning().connected(&replica.id, replica.revision), None);
    replica.assert_statuses(Some(RowStatus::Pending), ObjectStatus::Pending);
    assert_eq!(
        replica.store.epoch(),
        epoch,
        "a refused status moved the store"
    );
    // The move that was taken back owes its two passes again.
    assert_eq!(pass(&standing), ProbeAnswer::Stood(ObjectStatus::Pending));
    assert_eq!(
        pass(&standing),
        ProbeAnswer::Moved {
            old: ObjectStatus::Pending,
            new: ObjectStatus::Ready,
        }
    );
    replica.assert_statuses(Some(RowStatus::Ready), ObjectStatus::Ready);
}

/// A lead that names its term at two readings: the adapter's, and the
/// one under the object's lock. Behind the second it runs `then`, and
/// its term is over.
struct LeadUntil<F>(Mutex<u32>, F);

impl<F: Fn() + Send + Sync + 'static> Lead for LeadUntil<F> {
    fn term(&self) -> Option<u64> {
        let mut readings = self.0.lock();
        *readings += 1;
        match *readings {
            1 => Some(1),
            2 => {
                (self.1)();
                Some(1)
            }
            _ => Some(2),
        }
    }
}

/// A status that waits at the store's lock while a restore lays
/// another leader's snapshot is not written onto the restored table.
/// The row stands there under the same id and revision, so the
/// revision's guard takes the status: the term's word refuses it. The
/// object then takes the status the restored row holds, the new
/// leader's word, not the one the probe saw it leave.
#[test]
fn a_status_that_waited_through_a_restore_is_not_written_on_the_restored_table() {
    let replica = Replica::new(1, true).expect("a laid worker");
    let stated = replica.objects.read_row_under(URL).expect("a row");
    // Another leader's store: the same row, not ready there.
    let other = MemoryStore::new();
    let row = other.upsert(stated.facts).id();
    assert_eq!(row, stated.id, "the same row");
    other
        .set_status(row, RowStatus::NotReady, 1)
        .expect("a status");
    let store = Arc::clone(&replica.store);
    let restore = move || assert!(store.restore_from(other.checkpoint()));
    let adapter = HealthAdapter::new(
        Arc::clone(&replica.objects),
        Arc::clone(&replica.store),
        Arc::new(LeadUntil(Mutex::new(0), restore)),
        1,
    );
    assert_eq!(
        adapter.probe_outcome(&replica.id, true, replica.revision, ObjectStatus::Pending),
        ProbeAnswer::Stale
    );
    let restored = replica.store.by_key(URL).expect("the restored row");
    assert_eq!(
        (restored.id, restored.revision, restored.status),
        (row, 1, RowStatus::NotReady)
    );
    replica.assert_statuses_around(row, Some(RowStatus::NotReady), ObjectStatus::NotReady);
}

#[test]
fn an_outcome_at_a_revision_the_object_left_is_stale() {
    let replica = Replica::new(1, true).expect("a laid worker");
    let adapter = replica.adapter();
    let row = replica.objects.read_row_under(URL).expect("a row");
    // The store keeps its rows from here: the patch around the holder is
    // decided over the row it kept, and the holder's pass reads it back.
    keep_rows(&replica.objects, &replica.store);
    let patch = WorkerPatch {
        priority: Some(1),
        ..WorkerPatch::default()
    };
    assert!(replica.store.patch(row.id, patch, row.revision).is_some());
    let later = replica.store.by_key(URL).expect("a row");
    assert_ne!(later.revision, row.revision);

    // The object still names the row's earlier revision.
    assert_eq!(
        adapter.probe_outcome(&replica.id, true, replica.revision, ObjectStatus::Pending),
        ProbeAnswer::Stale
    );
    assert_eq!(adapter.connected(&replica.id, replica.revision), None);
    replica.assert_statuses_around(row.id, Some(RowStatus::Pending), ObjectStatus::Pending);

    lay_standing(&replica.objects, &replica.store);
    let object = replica
        .objects
        .registry()
        .get(&replica.id)
        .expect("a worker");
    assert_ne!(object.revision(), replica.revision);
    assert_eq!(
        adapter.probe_outcome(&replica.id, true, replica.revision, ObjectStatus::Pending),
        ProbeAnswer::Stale
    );
    assert_eq!(adapter.connected(&replica.id, replica.revision), None);
    replica.assert_statuses_around(row.id, Some(RowStatus::Pending), ObjectStatus::Pending);
}

#[test]
fn an_outcome_of_an_object_the_holder_did_not_lay_is_stale() {
    let replica = Replica::new(1, true).expect("a laid worker");
    let row = replica.objects.read_row_under(URL).expect("a row");
    let foreign = object(&row);
    let registry = replica.objects.registry();
    assert!(registry.replace(&replica.id, Arc::clone(&foreign)));
    let revision = foreign.revision();
    let adapter = replica.adapter();
    assert_eq!(
        adapter.probe_outcome(&replica.id, true, revision, ObjectStatus::Pending),
        ProbeAnswer::Stale
    );
    assert_eq!(adapter.connected(&replica.id, revision), None);
    replica.assert_statuses(Some(RowStatus::Pending), ObjectStatus::Pending);
}

#[test]
fn a_row_that_went_answers_stale() {
    let replica = Replica::new(1, true).expect("a laid worker");
    let row = replica.objects.read_row_under(URL).expect("a row");
    assert!(replica.store.remove_handed(row).is_some());
    let adapter = replica.adapter();
    assert_eq!(
        adapter.probe_outcome(&replica.id, true, replica.revision, ObjectStatus::Pending),
        ProbeAnswer::Stale
    );
    assert_eq!(adapter.connected(&replica.id, replica.revision), None);
    replica.assert_statuses(None, ObjectStatus::Pending);
}

/// A URL's next life, numbered as a registration door numbers one, is
/// another row under another id. An outcome of the earlier life's
/// object, which the holder has not ended yet, finds no row under the id
/// it names and writes nothing on the new one.
#[test]
fn an_outcome_of_a_urls_earlier_life_writes_nothing_on_its_next() {
    let replica = Replica::new(1, true).expect("a laid worker");
    let adapter = replica.adapter();
    let earlier = replica.objects.read_row_under(URL).expect("a row");
    assert!(replica.store.remove_handed(earlier.clone()).is_some());
    let next = replica
        .store
        .upsert(WorkerFacts {
            incarnation: life(1, 0, replica.store.epoch()),
            ..earlier.facts.clone()
        })
        .id();
    assert_ne!(next, earlier.id, "another life takes another id");

    // The holder read neither write: its object is the earlier life's.
    assert_eq!(
        adapter.probe_outcome(&replica.id, true, replica.revision, ObjectStatus::Pending),
        ProbeAnswer::Stale
    );
    assert_eq!(adapter.connected(&replica.id, replica.revision), None);
    replica.assert_statuses_around(next, Some(RowStatus::Pending), ObjectStatus::Pending);
}

#[test]
fn a_connect_signal_readies_a_pending_row_and_its_object() {
    let replica = Replica::new(2, false).expect("a laid worker");
    assert_eq!(
        replica.adapter().connected(&replica.id, replica.revision),
        Some((ObjectStatus::Pending, ObjectStatus::Ready))
    );
    replica.assert_statuses(Some(RowStatus::Ready), ObjectStatus::Ready);
}

#[test]
fn a_connect_signal_on_a_ready_object_moves_nothing() {
    let replica = Replica::new(2, false).expect("a laid worker");
    let adapter = replica.adapter();
    assert!(adapter.connected(&replica.id, replica.revision).is_some());
    let epoch = replica.store.epoch();
    assert_eq!(adapter.connected(&replica.id, replica.revision), None);
    replica.assert_statuses(Some(RowStatus::Ready), ObjectStatus::Ready);
    assert_eq!(replica.store.epoch(), epoch, "no status is told");
}

/// A replica that follows hands no probe to the registry's state
/// machine: the object does not move and come back, so the registry's
/// subscribers hear nothing.
#[test]
fn a_replica_that_follows_writes_nothing() {
    let replica = Replica::new(1, true).expect("a laid worker");
    let adapter = HealthAdapter::new(
        Arc::clone(&replica.objects),
        Arc::clone(&replica.store),
        Arc::new(TestLead(Mutex::new(None))),
        SoleLead::TERM,
    );
    let mut events = replica.objects.registry().subscribe_events();
    assert_eq!(
        adapter.probe_outcome(&replica.id, true, replica.revision, ObjectStatus::Pending),
        ProbeAnswer::Stale
    );
    assert_eq!(adapter.connected(&replica.id, replica.revision), None);
    replica.assert_statuses(Some(RowStatus::Pending), ObjectStatus::Pending);
    assert!(matches!(events.try_recv(), Err(TryRecvError::Empty)));
}

#[test]
fn a_call_whose_term_ended_while_it_waited_for_the_object_writes_nothing() {
    let replica = Replica::new(1, true).expect("a laid worker");
    let under_term_one = || {
        HealthAdapter::new(
            Arc::clone(&replica.objects),
            Arc::clone(&replica.store),
            TurningLead::after(1),
            1,
        )
    };
    assert_eq!(
        under_term_one().probe_outcome(&replica.id, true, replica.revision, ObjectStatus::Pending),
        ProbeAnswer::Stale
    );
    assert_eq!(
        under_term_one().connected(&replica.id, replica.revision),
        None
    );
    replica.assert_statuses(Some(RowStatus::Pending), ObjectStatus::Pending);
}

#[test]
fn an_adapter_of_an_earlier_term_writes_nothing() {
    let replica = Replica::new(1, true).expect("a laid worker");
    let lead = Arc::new(TestLead(Mutex::new(Some(1))));
    let adapter = HealthAdapter::new(
        Arc::clone(&replica.objects),
        Arc::clone(&replica.store),
        lead.clone(),
        1,
    );
    *lead.0.lock() = Some(2);
    assert_eq!(
        adapter.probe_outcome(&replica.id, true, replica.revision, ObjectStatus::Pending),
        ProbeAnswer::Stale
    );
    assert_eq!(adapter.connected(&replica.id, replica.revision), None);
    replica.assert_statuses(Some(RowStatus::Pending), ObjectStatus::Pending);
}

/// A probe that passes behind an engine id that moved writes the row
/// again, ahead of the status it gives: the health loop reads the id of an
/// engine that came back onto the object, and the adapter lays the id in
/// force under the row's label. The registry hears the object laid with
/// the id, then that object's move, and the row holds the id and the
/// status. A probe behind an id that stands writes nothing. Neither does
/// a replica that leads no term, nor an outcome of the object that stood
/// before a write. An id that moves on a ready object writes the row
/// alone, once.
#[test]
fn a_probe_behind_an_engine_id_that_moved_writes_the_row_again() {
    let replica = Replica::new(1, true).expect("a laid worker");
    // The store keeps no row of a member its holder wrote. The id a row
    // states is the one its object was built with, and the revision a
    // write left is the one the member stands at.
    let stated = replica.objects.read_row_under(URL).expect("a row");
    let id_label = || replica.object().metadata().spec.kv_engine_id.clone();
    let stands_at = |revision: u64| {
        let told = replica.store.told_status(stated.id, revision);
        told.is_some()
    };
    let read = |id: &str| replica.object().refresh_kv_engine_id(Some(id.to_string()));
    let pass = |adapter: &HealthAdapter<Members>, launched: ObjectStatus| {
        let revision = replica.object().revision();
        adapter.probe_outcome(&replica.id, true, revision, launched)
    };
    let (pending, ready) = (ObjectStatus::Pending, ObjectStatus::Ready);

    // The row states the id its registration read.
    let labels = [("kv_engine_id".to_string(), "engine-1".to_string())];
    let patch = WorkerPatch {
        labels: Some(labels.into_iter().collect()),
        ..WorkerPatch::default()
    };
    let patched = replica
        .objects
        .patch(&replica.store, stated.id, patch, stated.revision);
    assert!(patched.is_some());
    assert_eq!(replica.object().kv_engine_id().as_deref(), Some("engine-1"));

    // The engine came back as another process: the health loop's read
    // behind a probe that passes leaves its id in force on the object.
    assert!(read("engine-2"));
    assert_eq!(id_label().as_deref(), Some("engine-1"));
    let before = replica.objects.read_row_under(URL).expect("a row").revision;
    let probed = replica.object().revision();
    assert!(stands_at(before));

    // A replica that leads no term writes nothing.
    let follower = HealthAdapter::new(
        Arc::clone(&replica.objects),
        Arc::clone(&replica.store),
        Arc::new(TestLead(Mutex::new(None))),
        SoleLead::TERM,
    );
    assert_eq!(pass(&follower, pending), ProbeAnswer::Stale);
    assert!(stands_at(before));

    // The leader's probe writes the row, then tells the status. The
    // registry hears the object laid with the id, then that object's move.
    let adapter = replica.adapter();
    let mut events = replica.objects.registry().subscribe_events();
    let moved = ProbeAnswer::Moved {
        old: pending,
        new: ready,
    };
    assert_eq!(pass(&adapter, pending), moved);
    let first = events.try_recv().expect("the laid object's event");
    assert!(
        matches!(first, WorkerEvent::Replaced { .. }),
        "the object laid with the id is heard first"
    );
    let WorkerEvent::StatusChanged {
        old_status,
        new_status,
        ..
    } = events.try_recv().expect("the status's event")
    else {
        panic!("expected the laid object's move behind it");
    };
    assert_eq!((old_status, new_status), (pending, ready));
    assert!(matches!(events.try_recv(), Err(TryRecvError::Empty)));
    let written = before + 1;
    assert!(stands_at(written));
    assert_eq!(id_label().as_deref(), Some("engine-2"));
    let laid = replica.object();
    let built_with = laid.metadata().spec.kv_engine_id.clone();
    assert_eq!(built_with.as_deref(), Some("engine-2"));
    assert_eq!(laid.kv_engine_id().as_deref(), Some("engine-2"));
    replica.assert_statuses(Some(RowStatus::Ready), ready);

    // The id stands: the probe behind it writes nothing more.
    assert_eq!(pass(&adapter, ready), ProbeAnswer::Stood(ready));
    assert!(stands_at(written));

    // The id moves on the ready object. An outcome of the object that
    // stood before the first write is stale, and writes nothing.
    assert!(read("engine-3"));
    let stale = adapter.probe_outcome(&replica.id, true, probed, ready);
    assert_eq!(stale, ProbeAnswer::Stale);
    assert!(stands_at(written));

    // The standing object's probe writes the row alone, once.
    for _ in 0..2 {
        assert_eq!(pass(&adapter, ready), ProbeAnswer::Stood(ready));
        assert_eq!(id_label().as_deref(), Some("engine-3"));
        assert!(stands_at(written + 1));
    }
    replica.assert_statuses(Some(RowStatus::Ready), ready);
}

/// An object the holder did not lay has no row the adapter writes, as a
/// host's own registered worker has none. A probe behind an engine id that
/// moved on it answers stale, and the registry hears no move of it. Asked
/// outright, the holder writes no row for it and lays no object built of a
/// row in its place.
#[test]
fn a_probe_behind_an_engine_id_on_an_object_the_holder_did_not_lay_writes_nothing() {
    let replica = Replica::new(1, true).expect("a laid worker");
    let row = replica.objects.read_row_under(URL).expect("a row");
    let foreign = object(&row);
    let registry = replica.objects.registry();
    assert!(registry.replace(&replica.id, Arc::clone(&foreign)));
    assert!(foreign.refresh_kv_engine_id(Some("engine-9".to_string())));

    let adapter = replica.adapter();
    let revision = foreign.revision();
    let mut events = registry.subscribe_events();
    let answer = adapter.probe_outcome(&replica.id, true, revision, ObjectStatus::Pending);
    assert_eq!(answer, ProbeAnswer::Stale);
    assert!(matches!(events.try_recv(), Err(TryRecvError::Empty)));
    let asked =
        replica
            .objects
            .tell_engine_id(&replica.store, &replica.id, revision, SoleLead::TERM);
    assert_eq!(asked, None);

    let after = replica.objects.read_row_under(URL).expect("a row");
    assert_eq!(after.revision, row.revision);
    assert!(!after.facts.labels.contains_key("kv_engine_id"));
    assert!(Arc::ptr_eq(&replica.object(), &foreign));
    replica.assert_statuses(Some(RowStatus::Pending), ObjectStatus::Pending);
}

/// A row at its bound of labels that holds no engine id label takes the
/// adapter's write. The store measures no row at a holder's write, so the
/// row passes its bound of labels by one, and the probe readies the
/// worker: no worker stays unready for a label. A door holds a
/// registration and a patch to the bound.
#[test]
fn a_probe_writes_the_engine_id_onto_a_row_at_its_bound_of_labels() {
    use crate::store::membership::FactPastBound;

    let replica = Replica::new(1, true).expect("a laid worker");
    let stated = replica.objects.read_row_under(URL).expect("a row");
    let full = (0..WorkerFacts::LABELS).map(|at| (format!("label-{at}"), "x".to_string()));
    let patch = WorkerPatch {
        labels: Some(full.collect()),
        ..WorkerPatch::default()
    };
    let patched = replica
        .objects
        .patch(&replica.store, stated.id, patch, stated.revision);
    assert!(patched.is_some());
    let at_bound = replica.objects.read_row_under(URL).expect("a row");
    assert_eq!(at_bound.facts.labels.len(), WorkerFacts::LABELS);
    assert_eq!(at_bound.facts.bounded(&Registrant::Control), Ok(()));

    // The engine reports an id: the health loop's read leaves it in force.
    assert!(replica
        .object()
        .refresh_kv_engine_id(Some("engine-1".to_string())));
    let revision = replica.object().revision();
    let answer =
        replica
            .adapter()
            .probe_outcome(&replica.id, true, revision, ObjectStatus::Pending);
    let readied = ProbeAnswer::Moved {
        old: ObjectStatus::Pending,
        new: ObjectStatus::Ready,
    };
    assert_eq!(answer, readied);
    replica.assert_statuses(Some(RowStatus::Ready), ObjectStatus::Ready);

    let written = replica.objects.read_row_under(URL).expect("a row");
    let id = written.facts.labels.get("kv_engine_id");
    assert_eq!(id.map(String::as_str), Some("engine-1"));
    assert_eq!(written.facts.labels.len(), WorkerFacts::LABELS + 1);
    let past = FactPastBound {
        fact: "labels",
        why: "a row holds at most 128 labels",
    };
    assert_eq!(written.facts.bounded(&Registrant::Control), Err(past));
}

#[tokio::test(start_paused = true)]
async fn a_probe_publishes_the_latest_window_when_it_takes_the_worker_lock() {
    use std::time::Duration;

    use smg_worker::common_proto::EngineLoad;
    use tokio::time::timeout;

    use crate::worker_host::load_monitor;

    let replica = Replica::new(1, true).expect("registered worker");
    let adapter = replica.adapter();
    let worker = replica.object();
    let state = worker.runtime_state().expect("runtime");
    state.request_engine_window();
    let row = || {
        replica
            .objects
            .told_row_under(&replica.store, URL)
            .expect("row")
    };
    let before = row();
    let monitor = load_monitor(&replica.objects, Duration::from_secs(1));
    let report = |max_running_requests| {
        let load = EngineLoad {
            max_running_requests,
            ..Default::default()
        };
        monitor.apply_pushed_load(&worker, 0, &load, before.admitted_at);
    };
    let registry = replica.objects.registry();
    let mut events = registry.subscribe_events();
    report(8);
    let verdict = registry.with_another_write_before_the_lock(
        |_| adapter.probe_outcome(&replica.id, true, replica.revision, ObjectStatus::Pending),
        |_| report(2),
    );
    assert_eq!(
        verdict,
        ProbeAnswer::Moved {
            old: ObjectStatus::Pending,
            new: ObjectStatus::Ready,
        }
    );
    assert!(Arc::ptr_eq(&worker, &replica.object()));
    assert!(matches!(
        timeout(Duration::from_secs(1), events.recv()).await,
        Ok(Ok(WorkerEvent::StatusChanged {
            new_status: ObjectStatus::Ready,
            ..
        }))
    ));
    assert!(matches!(events.try_recv(), Err(TryRecvError::Empty)));
    let ready = row();
    assert_eq!(ready.revision, before.revision + 1);
    assert_eq!(ready.status, RowStatus::Ready);
    assert_eq!(ready.facts.max_running, Some(2));
    assert_eq!(object(&ready).max_running_requests(), Some(2));
}

#[test]
fn a_changed_window_and_engine_id_reach_followers_in_one_revision_before_ready() {
    use std::num::NonZeroU32;

    let replica = Replica::new(1, true).expect("a registered worker");
    let adapter = replica.adapter();
    let row = || {
        replica
            .objects
            .told_row_under(&replica.store, URL)
            .expect("the worker")
    };
    let before = row();
    let worker = replica.object();
    let runtime = worker.runtime_state().expect("worker runtime");
    runtime.report_window_for_test(NonZeroU32::new(8).expect("positive window"));
    assert!(worker.refresh_kv_engine_id(Some("engine-2".to_owned())));
    let mut events = replica.objects.registry().subscribe_events();
    let pass = || adapter.probe_outcome(&replica.id, true, replica.revision, ObjectStatus::Pending);
    assert_eq!(
        pass(),
        ProbeAnswer::Moved {
            old: ObjectStatus::Pending,
            new: ObjectStatus::Ready,
        }
    );
    let WorkerEvent::Replaced { new, .. } = events.try_recv().expect("the window") else {
        panic!("expected the window before readiness");
    };
    assert_eq!(new.max_running_requests(), Some(8));
    assert_eq!(new.kv_engine_id().as_deref(), Some("engine-2"));
    assert!(matches!(
        events.try_recv(),
        Ok(WorkerEvent::StatusChanged {
            new_status: ObjectStatus::Ready,
            ..
        })
    ));
    let published = row();
    assert_eq!(published.status, RowStatus::Ready);
    assert_eq!(published.revision, before.revision + 1);
    assert_eq!(published.facts.max_running, Some(8));
    assert_eq!(published.facts.labels.len(), 1);
    let followed = object(&published);
    assert_eq!(followed.max_running_requests(), Some(8));
    assert!(!followed
        .metadata()
        .spec
        .labels
        .contains_key("max_running_requests"));
    assert_eq!(followed.kv_engine_id().as_deref(), Some("engine-2"));

    assert_eq!(pass(), ProbeAnswer::Stale);
    assert!(matches!(events.try_recv(), Err(TryRecvError::Empty)));
    assert_eq!(row().revision, published.revision);
    replica.assert_statuses(Some(RowStatus::Ready), ObjectStatus::Ready);
}

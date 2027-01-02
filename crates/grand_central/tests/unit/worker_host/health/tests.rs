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

/// The adapter checks the term before forwarding a verdict. For a status write, the next checks
/// run under the object lock and then under the store lock.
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
fn a_nixl_push_metadata_hold_is_replicated_only_under_the_current_term() {
    let replica = Replica::new(1, true).expect("a laid worker");
    let adapter = replica.adapter();
    adapter.probe_outcome(&replica.id, true, replica.revision, ObjectStatus::Pending);
    replica.assert_statuses(Some(RowStatus::Ready), ObjectStatus::Ready);
    let expired = HealthAdapter::new(
        Arc::clone(&replica.objects),
        Arc::clone(&replica.store),
        TurningLead::after(2),
        1,
    );
    assert_eq!(
        expired.hold_for_kv_refresh(&replica.id, replica.revision),
        Some(ProbeAnswer::Stale)
    );
    replica.assert_statuses(Some(RowStatus::Ready), ObjectStatus::Ready);
    assert_eq!(
        adapter.hold_for_kv_refresh(&replica.id, replica.revision),
        Some(ProbeAnswer::Moved {
            old: ObjectStatus::Ready,
            new: ObjectStatus::NotReady
        }),
    );
    replica.assert_statuses(Some(RowStatus::NotReady), ObjectStatus::NotReady);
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
        adapter.probe_outcome(&replica.id, true, replica.revision, ObjectStatus::Pending),
        ProbeAnswer::Moved {
            old: ObjectStatus::Pending,
            new: ObjectStatus::Ready,
        }
    );
    replica.assert_statuses(Some(RowStatus::Ready), ObjectStatus::Ready);
    for _ in 0..2 {
        assert_eq!(
            adapter.probe_outcome(&replica.id, false, replica.revision, ObjectStatus::Ready),
            ProbeAnswer::Stood(ObjectStatus::Ready)
        );
    }
    assert_eq!(
        adapter.probe_outcome(&replica.id, false, replica.revision, ObjectStatus::Ready),
        ProbeAnswer::Moved {
            old: ObjectStatus::Ready,
            new: ObjectStatus::NotReady,
        }
    );
    replica.assert_statuses(Some(RowStatus::NotReady), ObjectStatus::NotReady);
    assert_eq!(
        adapter.probe_outcome(&replica.id, true, replica.revision, ObjectStatus::Ready),
        ProbeAnswer::Stood(ObjectStatus::NotReady)
    );
    replica.assert_statuses(Some(RowStatus::NotReady), ObjectStatus::NotReady);
    assert_eq!(
        adapter.probe_outcome(&replica.id, true, replica.revision, ObjectStatus::NotReady),
        ProbeAnswer::Moved {
            old: ObjectStatus::NotReady,
            new: ObjectStatus::Ready,
        }
    );
    replica.assert_statuses(Some(RowStatus::Ready), ObjectStatus::Ready);
}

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
    let (store, objects) = (&replica.store, &replica.objects);
    assert!(objects.patch(store, row.id, patch, row.revision).is_some());
    assert_ne!(replica.object().revision(), replica.revision);
    assert_eq!(replica.object().stall_reason(), Some(StallReason::Wedged));
}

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
    let standing = replica.adapter();
    assert_eq!(
        standing.probe_outcome(&replica.id, true, replica.revision, ObjectStatus::Pending),
        ProbeAnswer::Moved {
            old: ObjectStatus::Pending,
            new: ObjectStatus::Ready,
        }
    );
    for _ in 0..3 {
        let _ = standing.probe_outcome(&replica.id, false, replica.revision, ObjectStatus::Ready);
    }
    replica.assert_statuses(Some(RowStatus::NotReady), ObjectStatus::NotReady);
    let pass = |adapter: &HealthAdapter<Members>| {
        adapter.probe_outcome(&replica.id, true, replica.revision, ObjectStatus::NotReady)
    };
    assert_eq!(pass(&standing), ProbeAnswer::Stood(ObjectStatus::NotReady));
    let epoch = replica.store.epoch();
    assert_eq!(pass(&turning()), ProbeAnswer::Stale);
    assert_eq!(turning().connected(&replica.id, replica.revision), None);
    replica.assert_statuses(Some(RowStatus::NotReady), ObjectStatus::NotReady);
    assert_eq!(
        replica.store.epoch(),
        epoch,
        "a refused status moved the store"
    );
    assert_eq!(pass(&standing), ProbeAnswer::Stood(ObjectStatus::NotReady));
    assert_eq!(
        pass(&standing),
        ProbeAnswer::Moved {
            old: ObjectStatus::NotReady,
            new: ObjectStatus::Ready,
        }
    );
    replica.assert_statuses(Some(RowStatus::Ready), ObjectStatus::Ready);
}

/// The callback runs under the object lock on the last check of term 1. The store sees term 2.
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

#[test]
fn a_status_that_waited_through_a_restore_is_not_written_on_the_restored_table() {
    let replica = Replica::new(1, true).expect("a laid worker");
    let stated = replica.objects.read_row_under(URL).expect("a row");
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
    keep_rows(&replica.objects, &replica.store);
    let patch = WorkerPatch {
        priority: Some(1),
        ..WorkerPatch::default()
    };
    assert!(replica.store.patch(row.id, patch, row.revision).is_some());
    let later = replica.store.by_key(URL).expect("a row");
    assert_ne!(later.revision, row.revision);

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

#[test]
fn a_probe_behind_an_engine_id_that_moved_writes_the_row_again() {
    let replica = Replica::new(1, true).expect("a laid worker");
    // Check the id in the build spec because row readback can already show the new live id.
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

    assert!(read("engine-2"));
    assert_eq!(id_label().as_deref(), Some("engine-1"));
    let before = replica.objects.read_row_under(URL).expect("a row").revision;
    let probed = replica.object().revision();
    assert!(stands_at(before));

    let follower = HealthAdapter::new(
        Arc::clone(&replica.objects),
        Arc::clone(&replica.store),
        Arc::new(TestLead(Mutex::new(None))),
        SoleLead::TERM,
    );
    assert_eq!(pass(&follower, pending), ProbeAnswer::Stale);
    assert!(stands_at(before));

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

    assert_eq!(pass(&adapter, ready), ProbeAnswer::Stood(ready));
    assert!(stands_at(written));

    assert!(read("engine-3"));
    let stale = adapter.probe_outcome(&replica.id, true, probed, ready);
    assert_eq!(stale, ProbeAnswer::Stale);
    assert!(stands_at(written));

    for _ in 0..2 {
        assert_eq!(pass(&adapter, ready), ProbeAnswer::Stood(ready));
        assert_eq!(id_label().as_deref(), Some("engine-3"));
        assert!(stands_at(written + 1));
    }
    replica.assert_statuses(Some(RowStatus::Ready), ready);
}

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

/// Registration and patch enforce the label limit. A holder's engine id write can exceed it by
/// one label so a full row can still become ready.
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

#[test]
fn http2_probe_client_returns_none_when_adapter_no_longer_leads() {
    use smg_worker::connection::http_client::{WorkerHttpClientCache, WorkerHttpClientSettings};

    use crate::{store::HttpVersion, worker_host::DISCOVERY};

    let store = Arc::new(MemoryStore::new());
    let clients = Arc::new(WorkerHttpClientCache::new(WorkerHttpClientSettings {
        client_identity: None,
        ca_certificates: Vec::new(),
        upstream_http2: false,
        request_timeout_secs: 30,
        pool_idle_timeout_secs: 0,
    }));
    let objects = Arc::new(
        Objects::new(Arc::new(WorkerRegistry::<Members>::new()))
            .with_http_clients(Arc::clone(&clients)),
    );
    let facts = WorkerFacts {
        key: URL.to_string(),
        models: vec![MODEL.to_string()],
        http_version: HttpVersion::Http2,
        ..WorkerFacts::default()
    };
    let maker = Registrant::provider(DISCOVERY, URL).expect("discovery maker");
    let row = objects
        .upsert(&store, facts, maker)
        .expect("discovered row written")
        .id();
    let id = objects.object(row).expect("object id");

    let lead = Arc::new(TestLead(Mutex::new(Some(1))));
    let adapter = HealthAdapter::new(Arc::clone(&objects), Arc::clone(&store), lead.clone(), 1);
    assert!(adapter.http2_probe_client(&id).is_some());

    *lead.0.lock() = Some(2);
    assert!(adapter.http2_probe_client(&id).is_none());
}

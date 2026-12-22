use std::sync::Arc;

use smg_worker::{registry::WorkerRegistry, worker::WorkerStatus as ObjectStatus};

use super::{
    super::write::tests::{facts, lay_standing, Replica, A},
    *,
};
use crate::{
    store::{identity, Registrant, WorkerFacts, WorkerPatch, WorkerStatus},
    worker_host::Members,
};

fn read(replica: &Replica, id: WorkerId) -> Option<WorkerRow> {
    let objects = &replica.objects;
    let by_id = objects.read_row(id);
    let by_key = objects.read_row_under(A).filter(|row| row.id == id);
    assert_eq!(by_id, by_key, "by id against by key");
    by_id
}

#[test]
fn a_door_reads_the_row_each_write_left() {
    let replica = Replica::new();
    let (store, objects) = (&replica.store, &replica.objects);
    let (first, second) = (identity(A, 1), identity(A, 2));
    replica.upsert(facts(1, "gold"));
    assert_eq!(read(&replica, first).map(|row| row.revision), Some(1));
    replica.upsert(facts(1, "iron"));
    assert_eq!(read(&replica, first).map(|row| row.revision), Some(2));
    let patch = WorkerPatch {
        priority: Some(7),
        ..WorkerPatch::default()
    };
    objects.patch(store, first, patch, 2).expect("a patch");
    assert_eq!(read(&replica, first).map(|row| row.facts.priority), Some(7));
    replica.upsert(facts(2, "iron"));
    assert_eq!(read(&replica, first), None, "the old life left");
    assert_eq!(read(&replica, second).map(|row| row.revision), Some(1));
    objects.remove(store, second, 1).expect("a removal");
    assert_eq!(read(&replica, second), None);
}

/// Direct store writes bypass the holder's turn. These reads need an object in the holder.
#[test]
fn a_row_written_around_the_holder_is_read_once_the_holder_lays_it() {
    type Read = fn(&Replica) -> Option<WorkerRow>;
    let reads: [(&str, Read); 5] = [
        ("a first copy", |replica| {
            replica.objects.checkpoint(&replica.store).rows.pop()
        }),
        ("a lone read", |replica| {
            let (store, objects) = (&replica.store, &replica.objects);
            objects.rows_serving(store, &[], 1).0.pop()
        }),
        ("by id", |replica| replica.objects.read_row(identity(A, 1))),
        ("by key", |replica| replica.objects.read_row_under(A)),
        ("by engine", |replica| replica.objects.records_of(A).pop()),
    ];
    for (name, read) in reads {
        let replica = Replica::new();
        replica
            .store
            .upsert_by(facts(1, "gold"), Registrant::Control);
        assert_eq!(read(&replica), None, "{name}: no object, so no row");
        lay_standing(&replica.objects, &replica.store);
        let row = read(&replica);
        assert!(row.is_some(), "{name}");
        assert_eq!(row, replica.store.by_key(A), "{name}");
    }
}

#[test]
fn an_engines_rows_are_the_rows_that_name_it() {
    const E: &str = "http://e:8000";
    let replica = Replica::new();
    let (store, objects) = (&replica.store, &replica.objects);
    let stated = |key: String, engine: &str, rank: u16, width: u16| WorkerFacts {
        key,
        engine: engine.to_owned(),
        dp_rank: rank,
        dp_size: width,
        ..facts(1, "gold")
    };
    replica.upsert(stated(E.to_owned(), E, 0, 1));
    replica.upsert(stated(format!("{E}@0"), E, 0, 2));
    replica.upsert(stated(format!("{E}@1"), E, 1, 2));
    replica.upsert(stated(A.to_owned(), "", 0, 1));
    let by_key = |mut rows: Vec<WorkerRow>| {
        rows.sort_by(|a, b| a.facts.key.cmp(&b.facts.key));
        rows
    };
    let pass = |engine: &str| {
        let (_, mut rows) = objects.all_rows(store);
        rows.retain(|row| row.facts.engine == engine);
        by_key(rows)
    };
    let read = |engine: &str| by_key(objects.records_of(engine));
    assert_eq!(read(E), pass(E));
    assert_eq!(read(E).len(), 3, "the plain row and two ranks");
    assert_eq!(read(A), pass(A));
    assert!(read(A).is_empty(), "the row under it names no engine");
}

#[test]
fn a_record_carries_the_status_its_object_states() {
    let store = MemoryStore::default();
    let objects: Objects<Members> = Objects::new(Arc::new(WorkerRegistry::new()));
    let change = objects.upsert(&store, facts(1, "gold"), Registrant::Control);
    let id = change.expect("registered").id();
    objects.connect_row(&store, id, 1);
    let read = || {
        let by_id = objects.read_row(id);
        let by_key = objects.read_row_under(A);
        let by_engine = objects.records_of(A).pop();
        [by_id, by_key, by_engine].map(|row| row.map(|row| row.status))
    };
    assert_eq!(read(), [Some(WorkerStatus::Ready); 3]);
    let told = objects.told_row(&store, id).map(|row| row.status);
    assert_eq!(told, Some(WorkerStatus::Ready), "the table is told");
    store
        .set_status(id, WorkerStatus::NotReady, 1)
        .expect("a status");
    assert_eq!(read(), [Some(WorkerStatus::Ready); 3]);
}

#[test]
fn a_first_copy_states_a_row_a_member_and_the_store_keeps_none() {
    const B: &str = "http://b:8000";
    let replica = Replica::new();
    let (store, objects) = (&replica.store, &replica.objects);
    let (first, second, other) = (identity(A, 1), identity(A, 2), identity(B, 1));
    let same = |what: &str, members: &[WorkerId]| {
        let (cut, table) = (objects.checkpoint(store), store.checkpoint());
        assert_eq!((cut.at, cut.epoch), (table.at, table.epoch), "{what}");
        let stated: Vec<WorkerId> = cut.rows.iter().map(|row| row.id).collect();
        assert_eq!(stated, members, "{what}");
        assert!(table.rows.is_empty(), "{what}: the store's cut");
        assert!(store.all_rows().1.is_empty(), "{what}: every row");
        for row in &cut.rows {
            assert!(store.holds(row.id), "{what}: {:?} is a member", row.id);
            let kept = (store.row(row.id), store.by_key(&row.facts.key));
            assert_eq!(kept, (None, None), "{what}: {:?}", row.id);
        }
    };
    same("an empty store", &[]);
    replica.upsert(facts(1, "gold"));
    same("a registration", &[first]);
    replica.upsert(facts(1, "iron"));
    same("a change in place", &[first]);
    let patch = WorkerPatch {
        priority: Some(7),
        ..WorkerPatch::default()
    };
    objects.patch(store, first, patch, 2).expect("a patch");
    same("a patch", &[first]);
    objects.connect_row(store, first, 3);
    same("a told status", &[first]);
    replica.upsert(facts(2, "iron"));
    same("a key's next life", &[second]);
    replica.upsert(WorkerFacts {
        key: B.to_owned(),
        engine: B.to_owned(),
        ..facts(1, "gold")
    });
    same("a second key", &[second, other]);
    objects.remove(store, second, 1).expect("a removal");
    same("a removal", &[other]);
}

/// If a driver change precedes its journal entry, full and lone copies still use journaled status.
#[test]
fn a_first_copy_carries_the_status_the_journal_told() {
    let replica = Replica::new();
    let (store, objects) = (&replica.store, &replica.objects);
    replica.upsert(facts(1, "gold"));
    let id = identity(A, 1);
    objects.connect_row(store, id, 1);
    let copies = || {
        let cut = objects.checkpoint(store).rows;
        let (lone, serving) = objects.rows_serving(store, &["m".to_owned()], 1);
        assert_eq!(serving, 1);
        [cut, lone].map(|rows| rows.first().map(|row| row.status))
    };
    assert_eq!(copies(), [Some(WorkerStatus::Ready); 2]);
    let object = replica.object(A).expect("the row's object");
    let object = objects.registry().get(&object).expect("it stands");
    object.set_status(ObjectStatus::NotReady);
    let door = objects.read_row(id).map(|row| row.status);
    assert_eq!(door, Some(WorkerStatus::NotReady), "the object's");
    assert_eq!(copies(), [Some(WorkerStatus::Ready); 2], "the journal's");
}

#[cfg(feature = "discovery")]
#[test]
fn discovery_endpoint_index_prunes_removed_ranks_and_empty_buckets() {
    use smg_worker::identity::endpoint::endpoint_key;

    use crate::worker_host::DISCOVERY;

    let other = "http://other:8000";
    let key_other = endpoint_key(other).expect("other key");
    let other_maker = Registrant::provider(DISCOVERY, other).expect("other discovery registrant");

    for base in ["http://a:8000", "http://a:8000/"] {
        let replica = Replica::new();
        let (store, objects) = (&replica.store, &replica.objects);
        let key = endpoint_key(base).expect("canonical key");
        let maker = Registrant::provider(DISCOVERY, base).expect("discovery registrant");
        let rank_facts = |rank: u16| WorkerFacts {
            key: format!("{base}@{rank}"),
            engine: base.to_owned(),
            dp_rank: rank,
            dp_size: 2,
            ..facts(1, "gold")
        };

        let row0 = objects
            .upsert(store, rank_facts(0), maker.clone())
            .expect("rank 0")
            .id();
        let row1 = objects
            .upsert(store, rank_facts(1), maker)
            .expect("rank 1")
            .id();
        let other_row = objects
            .upsert(
                store,
                WorkerFacts {
                    key: other.to_owned(),
                    engine: other.to_owned(),
                    ..facts(1, "gold")
                },
                other_maker.clone(),
            )
            .expect("other row")
            .id();
        objects
            .upsert(
                store,
                WorkerFacts {
                    key: "http://control:8000".to_owned(),
                    engine: "http://control:8000".to_owned(),
                    ..facts(1, "gold")
                },
                Registrant::Control,
            )
            .expect("control row");

        {
            let held = objects.held.read();
            assert_eq!(held.by_endpoint.get(&key), Some(&vec![row0, row1]));
            assert_eq!(held.by_endpoint.get(&key_other), Some(&vec![other_row]));
            assert_eq!(held.by_endpoint.len(), 2);
        }

        let mut visited = Vec::new();
        objects.with_discovery_workers(
            &HashSet::from([key.clone()]),
            Vec::new(),
            |urls, k, w| {
                assert_eq!(k, &key);
                urls.push(w.url().to_owned());
            },
            |urls| visited = urls,
        );
        visited.sort();
        assert_eq!(visited, vec![format!("{base}@0"), format!("{base}@1")]);

        objects.remove(store, row0, 1).expect("remove rank 0");
        {
            let held = objects.held.read();
            assert_eq!(
                held.by_endpoint.get(&key),
                Some(&vec![row1]),
                "{base}: only rank 1 must remain indexed after removing rank 0"
            );
            assert_eq!(held.by_endpoint.get(&key_other), Some(&vec![other_row]));
        }

        objects.remove(store, row1, 1).expect("remove rank 1");
        {
            let held = objects.held.read();
            assert!(
                !held.by_endpoint.contains_key(&key),
                "{base}: endpoint bucket must be removed once its last rank leaves"
            );
            assert_eq!(held.by_endpoint.get(&key_other), Some(&vec![other_row]));
            assert_eq!(held.by_endpoint.len(), 1);
        }
    }
}

#[test]
#[ignore = "a measurement for the Numbers table, run by name"]
fn the_two_holds_of_a_first_copy_measured() {
    use std::{hint::black_box, io::Write as _, time::Instant};

    const ROWS: usize = 512;
    const RUNS: u32 = 2_000;
    let replica = Replica::new();
    let (store, objects) = (&replica.store, &replica.objects);
    for n in 0..ROWS {
        let key = format!("http://w{n}:8000");
        replica.upsert(WorkerFacts {
            key: key.clone(),
            engine: key,
            ..facts(1, "gold")
        });
    }
    assert_eq!(objects.checkpoint(store).rows.len(), ROWS);
    let mut out = std::io::stdout();
    let mut timed = |what: &str, run: &dyn Fn()| {
        let since = Instant::now();
        for _ in 0..RUNS {
            run();
        }
        let micros = since.elapsed().as_micros() / u128::from(RUNS);
        writeln!(out, "{ROWS} rows, {what}: {micros} us a call").expect("stdout");
    };
    timed("the told read", &|| {
        black_box(store.told());
    });
    timed("the holder's cut", &|| {
        black_box(objects.checkpoint(store));
    });
}

impl<G: Generation> Objects<G> {
    pub(crate) fn told_row(&self, store: &MemoryStore, id: WorkerId) -> Option<WorkerRow> {
        let rows = self.checkpoint(store).rows;
        rows.into_iter().find(|row| row.id == id)
    }

    pub(crate) fn told_row_under(&self, store: &MemoryStore, key: &str) -> Option<WorkerRow> {
        let rows = self.checkpoint(store).rows;
        rows.into_iter().find(|row| row.facts.key == key)
    }

    pub(crate) fn all_rows(&self, store: &MemoryStore) -> (u64, Vec<WorkerRow>) {
        let cut = self.checkpoint(store);
        (cut.epoch, cut.rows)
    }
}

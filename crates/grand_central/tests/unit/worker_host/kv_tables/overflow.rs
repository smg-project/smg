use smg_worker::kv_events::port::BatchOutcome;

use super::{
    super::{AdmitFacts, AdmitNote},
    admitted, batch, chain, publisher, stored, Drive, Kept, Signals, WorkerFacts, WorkerId,
    INDEX_WORKERS, MODEL,
};

const URL: &str = "grpc://overflow:9000";

fn publishing(priority: i32, events: bool) -> WorkerFacts {
    WorkerFacts {
        priority,
        signals: Signals {
            events,
            ..Signals::default()
        },
        ..publisher(URL, &[MODEL])
    }
}

/// States `facts` past [`Kept::upsert`], which drops the answer: `first` of a refusal, `None`
/// where the row was not refused.
fn stated(store: &Kept, facts: WorkerFacts) -> (WorkerId, Option<bool>) {
    let id = store.store.upsert(facts).id();
    let row = store.row(id).expect("the row");
    let refusal = store.kv().member(&row);
    (id, refusal.map(|refusal| refusal.first))
}

fn asked(store: &Kept, id: WorkerId, rank: u16) -> (BatchOutcome, AdmitNote) {
    let facts = AdmitFacts {
        batch: batch(1),
        clears_cache: false,
        starts_lane: &|| true,
    };
    store
        .kv()
        .admit_noted_cached(id, rank, &mut None, facts, &mut |_| {})
}

fn refused(store: &Kept, id: WorkerId, rank: u16) -> bool {
    let (outcome, note) = asked(store, id, rank);
    assert!(!note.overflowed || outcome == BatchOutcome::Skipped);
    note.overflowed
}

fn full(store: &Kept, model: &str) -> Vec<WorkerId> {
    (0..INDEX_WORKERS)
        .map(|n| store.upsert(publisher(&format!("{model}-{n}"), &[model])))
        .map(|change| change.id())
        .collect()
}

fn leave(store: &Kept, id: WorkerId) {
    let revision = store.row(id).expect("the row").revision;
    store.remove(id, revision).expect("removed");
}

/// The row's `(stands, count)`, which no lane of the row stands beside while it stands.
#[cfg(feature = "controller")]
fn refusals(store: &Kept, id: WorkerId) -> Option<(bool, u64)> {
    let row = store.kv().refused_rows().get(&id).copied();
    let laned = store.kv().lane_metrics().contains_key(&id);
    assert!(!(laned && row.is_some_and(|(stands, _)| stands)));
    row
}

#[test]
fn churned_workers_beyond_the_ceiling_reuse_freed_slots() {
    let store = Kept::new();
    let blocks = chain(&[1]);
    let kept = admitted(&store, "kept");
    for n in 0..(INDEX_WORKERS + 16) {
        let id = admitted(&store, &format!("churn-{n}"));
        assert_eq!(store.unindexed_rows(), 0);
        assert_eq!(
            store.drive(id, 0, batch(1), &stored(None, &blocks)),
            BatchOutcome::Applied
        );
        leave(&store, id);
        assert_eq!((store.kv().indexes(), store.kv().lanes()), (1, 1));
    }
    leave(&store, kept);
    assert_eq!((store.kv().indexes(), store.kv().lanes()), (0, 0));
}

#[test]
fn a_refusal_is_first_until_the_row_is_restated_unchanged() {
    let store = Kept::new();
    let ids = full(&store, MODEL);
    let ranked = |model: &str, priority: i32| WorkerFacts {
        priority,
        dp_rank: 1,
        dp_size: 2,
        ..publisher(URL, &[model])
    };

    let (over, first) = stated(&store, publishing(0, true));
    assert_eq!(first, Some(true));
    assert_eq!(stated(&store, publishing(1, true)), (over, Some(false)));
    assert!(refused(&store, over, 0));
    assert!(!refused(&store, over, 1));

    assert_eq!(stated(&store, publishing(1, false)), (over, None));
    assert!(!refused(&store, over, 0));
    assert_eq!(stated(&store, publishing(1, true)), (over, Some(true)));

    assert_eq!(stated(&store, ranked(MODEL, 1)), (over, Some(true)));
    assert_eq!(stated(&store, ranked(MODEL, 2)), (over, Some(false)));
    assert!(refused(&store, over, 1));
    assert!(!refused(&store, over, 0));

    full(&store, "m2");
    assert_eq!(stated(&store, ranked("m2", 2)), (over, Some(true)));
    assert_eq!(stated(&store, ranked("m2", 3)), (over, Some(false)));

    leave(&store, ids[0]);
    assert_eq!(stated(&store, ranked(MODEL, 3)), (over, None));
    assert!(!refused(&store, over, 0));
    assert_eq!(asked(&store, over, 1).0, BatchOutcome::Applied);

    // Its lane goes back with the change of model, and a refusal it stood under before is new.
    assert_eq!(stated(&store, ranked("m2", 3)), (over, Some(true)));
    assert_eq!(store.kv().lanes(), 2 * INDEX_WORKERS - 1);
    assert!(refused(&store, over, 1));
}

#[cfg(feature = "controller")]
#[test]
fn a_refused_rows_count_never_falls_until_the_row_leaves() {
    let store = Kept::new();
    let ids = full(&store, MODEL);

    let (over, _) = stated(&store, publishing(0, true));
    assert_eq!(refusals(&store, over), Some((true, 1)));
    assert_eq!(refusals(&store, ids[0]), None);
    assert_eq!(store.kv().lane_metrics().get(&ids[0]), Some(&(0, false)));
    let summary = store.kv().summary(&[]);
    let lanes = u32::try_from(INDEX_WORKERS).expect("fits u32");
    assert_eq!((summary.lanes, summary.resyncing), (lanes, 0));

    stated(&store, publishing(1, true));
    assert_eq!(refusals(&store, over), Some((true, 2)));

    assert_eq!(stated(&store, publishing(1, false)), (over, None));
    assert_eq!(refusals(&store, over), Some((false, 2)));
    assert!(!refused(&store, over, 0));
    assert_eq!(stated(&store, publishing(1, true)), (over, Some(true)));
    assert_eq!(refusals(&store, over), Some((true, 3)));

    leave(&store, ids[0]);
    assert_eq!(stated(&store, publishing(2, true)), (over, None));
    assert_eq!(refusals(&store, over), Some((false, 3)));
    assert_eq!(store.kv().lane_metrics().get(&over), Some(&(0, false)));

    let taken = admitted(&store, "grpc://second:9000");
    assert_eq!(refusals(&store, taken), Some((true, 1)));
    leave(&store, taken);
    assert_eq!(refusals(&store, taken), None);
    assert!(!refused(&store, taken, 0));

    // The row leaves its lane for a full model, and its count goes on.
    full(&store, "m2");
    let moved = WorkerFacts {
        priority: 2,
        ..publisher(URL, &["m2"])
    };
    assert_eq!(stated(&store, moved), (over, Some(true)));
    assert_eq!(refusals(&store, over), Some((true, 4)));
    leave(&store, over);
    assert_eq!(refusals(&store, over), None);
}

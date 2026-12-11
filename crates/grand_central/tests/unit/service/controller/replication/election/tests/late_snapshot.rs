//! A snapshot of the old leader that reaches a standby while it takes the
//! lease: the store refuses it before any reader finds the take's term on
//! the fence.

use super::*;
use crate::{
    document::{
        operator::{
            test_support::{stock, LEAST_LOAD, RANDOM},
            Format,
        },
        spec::AppliedSpec,
    },
    service::{
        controller::{
            policy::generations::Generations, replication::standby::Follower,
            workers::worker_objects::WorkerObjects,
        },
        replication::Log,
    },
    store::StoreCheckpoint,
};

/// A standby's store that followed term 1, and a candidate over a lease
/// its holder of term 1 released: the take writes term 2 and its fence
/// opens at once.
fn standby_at_a_released_lease() -> (Arc<MemoryStore>, Arc<Log>, Elector) {
    let (store, log, _) = journaled_from(&LeasePlace::Process, 0);
    let at = Position { seq: 1, term: 1 };
    {
        let _place = log.adopt(at).expect("a place the log takes");
        store.follow_term(at);
    }
    let mut lease = MemoryLease::new();
    let released = LeaseRecord {
        term: 1,
        ..LeaseRecord::default()
    };
    assert_eq!(
        lease.write(None, &released).expect("a write"),
        ConditionalWriteOutcome::Done
    );
    let elector =
        Elector::new(Box::new(lease), "b@127.0.0.1:2", brisk()).expect("the settings are in order");
    (store, log, elector)
}

/// The old leader's cut, one write past the standby's head under term 1.
fn old_leaders_cut() -> StoreCheckpoint {
    StoreCheckpoint {
        at: Position { seq: 2, term: 1 },
        epoch: 1,
        rows: Vec::new(),
    }
}

#[test]
fn a_snapshot_of_the_old_leader_is_refused_once_the_fence_shows_the_take() {
    let (store, _log, mut elector) = standby_at_a_released_lease();
    let fence = elector.fence();
    let late = Arc::new(Mutex::new(None));
    let seen = Arc::clone(&late);
    let restoring = Arc::clone(&store);
    elector.at_take(move || {
        let shown = fence.leader_term(Instant::now());
        let restored = restoring.restore_from(old_leaders_cut());
        seen.lock().get_or_insert((shown, restored));
    });
    let (standing, _stood) = watch::channel(ElectionObservation::default());
    let looping = looping_over(elector, Arc::clone(&store), standing);
    until("the take's step", || late.lock().is_some());
    looping.stopped_with("");
    assert_eq!(*late.lock(), Some((Some(2), false)));
    assert_eq!((store.term(), store.followed()), (2, None));
}

#[test]
fn the_old_leaders_snapshot_does_not_replace_the_document_a_take_applied() {
    let (store, log, mut elector) = standby_at_a_released_lease();
    let objects = WorkerObjects::new(Arc::clone(&store)).holder();
    let door = Arc::new(Generations::validating(
        Arc::clone(&store),
        stock(),
        AppliedSpec::validate_digested,
        Some(elector.fence()),
    ));
    door.start_with(LEAST_LOAD.as_bytes().to_vec(), Format::Yaml)
        .expect("a document that runs");
    // The old leader runs another document, under a number above the one
    // the take applies the standby's own under.
    let leader = Generations::new(Arc::new(MemoryStore::new()), stock());
    for document in [LEAST_LOAD, RANDOM] {
        leader
            .apply(document.as_bytes().to_vec(), Format::Yaml)
            .expect("a document that runs");
    }
    let told = leader.standing_sent().expect("a held document");
    let follower = Follower::new(Arc::clone(&store), log, objects).through(Arc::clone(&door));
    let late = Arc::new(Mutex::new(None));
    let seen = Arc::clone(&late);
    let taking = Arc::clone(&door);
    elector.at_take(move || {
        taking.at_take();
        let restored = follower.restore(old_leaders_cut(), Some(&told));
        seen.lock().get_or_insert(restored);
    });
    let (standing, _stood) = watch::channel(ElectionObservation::default());
    let looping = looping_over(elector, Arc::clone(&store), standing);
    until("the take's step", || late.lock().is_some());
    looping.stopped_with("");
    let standing = door.document(0).expect("a held document");
    let document = String::from_utf8(standing.document).expect("the document is text");
    assert_eq!((standing.generation, document.as_str()), (1, LEAST_LOAD));
    assert_eq!(*late.lock(), Some(Ok(false)));
}

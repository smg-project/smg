//! The step a take hands its term to, ahead of the fence's stamp: the old
//! leader's late snapshot, a step that unwinds, and a term the store's log
//! did not start.

use std::panic::{catch_unwind, AssertUnwindSafe};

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

/// A standby whose store followed the start of `term`, and a candidate over
/// a lease its holder of term 1 released: the take writes term 2, and its
/// fence opens at once where the log starts that term. The renew deadline
/// is two minutes, past every case's own time.
fn standby_following(term: u64) -> (Arc<MemoryStore>, Arc<Log>, MemoryLease, Elector) {
    let (store, log, _) = journaled_from(&LeasePlace::Process, 0);
    let at = Position { seq: 1, term };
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
    let elector = Elector::new(Box::new(lease.clone()), "b@127.0.0.1:2", unhurried())
        .expect("the settings are in order");
    (store, log, lease, elector)
}

/// A leader's cut under `term`, one write past the standby's head.
fn cut_under(term: u64) -> StoreCheckpoint {
    StoreCheckpoint {
        at: Position { seq: 2, term },
        epoch: 1,
        rows: Vec::new(),
    }
}

/// The policy door of `store` under `elector`'s fence, its start's
/// document deferred to the first lead.
fn deferring(store: &Arc<MemoryStore>, elector: &Elector) -> Arc<Generations> {
    let door = Arc::new(Generations::validating(
        Arc::clone(store),
        stock(),
        AppliedSpec::validate_digested,
        Some(elector.fence()),
    ));
    door.start_with(LEAST_LOAD.as_bytes().to_vec(), Format::Yaml)
        .expect("a document that runs");
    door
}

#[test]
fn the_take_raises_the_stores_term_before_the_fence_shows_it() {
    let (store, _log, _lease, mut elector) = standby_following(1);
    let fence = elector.fence();
    let now = Instant::now();
    let mut shown = None;
    let tick = elector.tick_taking(now, |term| {
        shown = Some(fence.leader_term(now));
        super::super::taken(&store, term)
    });
    assert_eq!(tick.expect("the take"), TickOutcome::Acquired { term: 2 });
    assert_eq!(shown, Some(None), "the step ran behind the stamp");
    assert_eq!(fence.leader_term(now), Some(2));
    assert!(
        !store.restore_from(cut_under(1)),
        "the old leader's cut landed"
    );
    assert_eq!((store.term(), store.followed()), (2, None));
}

#[test]
fn the_old_leaders_snapshot_does_not_replace_the_document_a_take_applied() {
    let (store, log, _lease, mut elector) = standby_following(1);
    let objects = WorkerObjects::new(Arc::clone(&store)).holder();
    let door = deferring(&store, &elector);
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
        let restored = follower.restore(cut_under(1), Some(&told), Default::default());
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

#[test]
fn a_take_whose_step_unwinds_is_released_by_the_election() {
    let (_store, _log, mut lease, mut elector) = standby_following(1);
    let unwound = catch_unwind(AssertUnwindSafe(|| {
        elector.tick_taking(Instant::now(), |_| panic!("the take's step unwinds"))
    }));
    assert!(unwound.is_err());
    give_up(&mut elector);
    let record = lease.read().expect("a read").expect("a record");
    assert_eq!((record.is_released(), record.term), (true, 2));
}

#[test]
fn a_take_whose_term_the_log_followed_shows_no_lead_and_applies_no_document() {
    let (store, _log, _lease, mut elector) = standby_following(2);
    let door = deferring(&store, &elector);
    let taking = Arc::clone(&door);
    elector.at_take(move || taking.at_take());
    let fence = elector.fence();
    let now = Instant::now();
    let tick = elector.tick_taking(now, |term| super::super::taken(&store, term));
    assert_eq!(tick.expect("the take"), TickOutcome::Acquired { term: 2 });
    assert_eq!((fence.term(), fence.leader_term(now)), (2, None));
    assert_eq!(door.generation(), 0, "the start's document was applied");
    // A renewal of the take leaves the fence closed too.
    let later = now + unhurried().renew_period;
    let tick = elector.tick_taking(later, |_| panic!("a renewal is no take"));
    assert_eq!(tick.expect("a renewal"), TickOutcome::Renewed { term: 2 });
    assert_eq!((fence.term(), fence.leader_term(later)), (2, None));
    // The store follows term 2 still: its leader's cut lands.
    assert_eq!(store.followed(), Some(2));
    assert!(store.restore_from(cut_under(2)));
}

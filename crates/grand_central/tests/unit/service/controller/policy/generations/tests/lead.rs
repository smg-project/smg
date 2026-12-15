//! A shared lease fences source writes. Replication can still write while the replica follows.

use std::{
    cell::{Cell, RefCell},
    sync::Arc,
    thread,
    time::{Duration, Instant},
};

use super::{
    super::{Generations, Leading},
    applied, election, election_under, followed, generations, generations_under, sent, yaml,
};
use crate::{
    document::{
        operator::{
            test_support::{bound_to, standing, stock, LEAST_LOAD, RANDOM},
            ApplyOutcome,
        },
        spec::{AppliedSpec, Digest, PolicySpec, SpecError},
    },
    service::elector::Elector,
    stages::registry::StageRegistry,
    store::MemoryStore,
};

/// Without leadership at entry, the source skips validation and counting whatever the watch saw.
#[test]
fn under_a_shared_lease_the_source_writes_while_its_replica_leads() {
    let mut elector = election();
    let (store, door) = generations_under(elector.fence());
    assert!(!door.source_writes(), "it has not led yet");
    assert_eq!(yaml(&door, RANDOM), Ok(ApplyOutcome::Waits(0)));
    assert_eq!(standing(&store), (0, None));
    elector.tick(Instant::now()).expect("a take");
    assert!(door.source_writes());
    assert_eq!(yaml(&door, RANDOM), Ok(ApplyOutcome::Generation(1)));
    assert!(elector.release().expect("a release"), "it held the lease");
    assert_eq!(yaml(&door, LEAST_LOAD), Ok(ApplyOutcome::Waits(1)));
    assert_eq!(standing(&store).0, 1);
    assert_eq!(door.apply_counts(), applied(1, 0));
    let unrun = LEAST_LOAD.replace("healthy", "no-such-stage");
    assert_eq!(yaml(&door, unrun), Ok(ApplyOutcome::Waits(1)));
    assert_eq!(door.apply_counts(), applied(1, 0));
    let (_, leader) = generations();
    yaml(&leader, LEAST_LOAD).expect("a valid document");
    yaml(&leader, bound_to(1)).expect("a changed document");
    followed(&door, &sent(&leader)).expect("above its own");
    assert_eq!(standing(&store).0, 2);
    let (_, alone) = generations();
    assert!(alone.source_writes());
}

/// Recheck the fence after validation, as a decision does before handing over its answer.
#[test]
fn a_lead_that_ends_under_a_documents_pass_applies_nothing() {
    thread_local! {
        static LEAD: RefCell<Option<Elector>> = const { RefCell::new(None) };
    }
    fn ending(
        document: &PolicySpec,
        digest: Digest,
        catalog: &StageRegistry,
        denied_headers: &[&str],
    ) -> Result<AppliedSpec, SpecError> {
        let left = LEAD.with_borrow_mut(|lead| lead.as_mut().map(Elector::release));
        assert!(
            matches!(left, Some(Ok(true))),
            "it held the lease: {left:?}"
        );
        AppliedSpec::validate_digested(document, digest, catalog, denied_headers)
    }
    let store = Arc::new(MemoryStore::new());
    let mut elector = election();
    let fence = Some(elector.fence());
    let door = Generations::validating(Arc::clone(&store), stock(), ending, fence);
    elector.tick(Instant::now()).expect("a take");
    assert!(door.source_writes());
    LEAD.set(Some(elector));
    assert_eq!(yaml(&door, RANDOM), Ok(ApplyOutcome::Waits(0)));
    assert_eq!(standing(&store), (0, None));
    assert_eq!(door.apply_counts(), applied(0, 0));
}

enum Locked {
    /// The entry has passed both fence checks at the door before it waits for the held bytes.
    Held,
    /// A membership write can hold the store's last lock.
    Loads,
}

/// The store must recheck the fence once it holds all the locks needed for publication.
fn a_fence_closes_behind(locked: Locked) {
    let deadline = Duration::from_millis(800);
    let mut elector = election_under(deadline);
    let (store, door) = generations_under(elector.fence());
    elector.tick(Instant::now()).expect("a take");
    assert!(door.source_writes());
    let (held, loads) = match locked {
        Locked::Held => (Some(door.held_lock().lock()), None),
        Locked::Loads => (None, Some(store.holding_loads())),
    };
    let outcome = thread::scope(|scope| {
        let entering = scope.spawn(|| yaml(&door, RANDOM));
        thread::sleep(deadline + Duration::from_millis(400));
        assert!(!door.source_writes(), "the fence closed by the clock");
        drop((held, loads));
        entering.join().expect("the entry's thread")
    });
    assert_eq!(outcome, Ok(ApplyOutcome::Waits(0)));
    assert_eq!(standing(&store), (0, None));
    assert_eq!(door.apply_counts(), applied(0, 0));
    assert!(!door.holds(), "no bytes are kept");
}

#[test]
fn a_fence_that_closes_while_the_entry_waits_for_a_lock_publishes_nothing() {
    a_fence_closes_behind(Locked::Held);
}

#[test]
fn a_fence_that_closes_while_the_store_waits_for_its_last_lock_publishes_nothing() {
    a_fence_closes_behind(Locked::Loads);
}

/// The post-validation fence check also covers an unchanged document.
#[test]
fn the_standing_document_passed_under_a_lead_that_ends_waits() {
    thread_local! {
        static LEAD: RefCell<Option<Elector>> = const { RefCell::new(None) };
        static PASSES: Cell<u32> = const { Cell::new(0) };
    }
    fn ending(
        document: &PolicySpec,
        digest: Digest,
        catalog: &StageRegistry,
        denied_headers: &[&str],
    ) -> Result<AppliedSpec, SpecError> {
        if PASSES.with(|passes| passes.replace(passes.get() + 1)) == 1 {
            let left = LEAD.with_borrow_mut(|lead| lead.as_mut().map(Elector::release));
            assert!(
                matches!(left, Some(Ok(true))),
                "it held the lease: {left:?}"
            );
        }
        AppliedSpec::validate_digested(document, digest, catalog, denied_headers)
    }
    let store = Arc::new(MemoryStore::new());
    let mut elector = election();
    let fence = Some(elector.fence());
    let door = Generations::validating(Arc::clone(&store), stock(), ending, fence);
    elector.tick(Instant::now()).expect("a take");
    LEAD.set(Some(elector));
    assert_eq!(yaml(&door, RANDOM), Ok(ApplyOutcome::Generation(1)));
    assert_eq!(yaml(&door, RANDOM), Ok(ApplyOutcome::Waits(1)));
    assert_eq!(door.apply_counts(), applied(1, 0));
}

/// The source takes its lead before reading and must read again if the term changes.
#[test]
fn bytes_read_under_one_term_are_not_applied_under_the_next() {
    thread_local! {
        static LEAD: RefCell<Option<Elector>> = const { RefCell::new(None) };
        static PASSES: Cell<u32> = const { Cell::new(0) };
    }
    fn retaking(
        document: &PolicySpec,
        digest: Digest,
        catalog: &StageRegistry,
        denied_headers: &[&str],
    ) -> Result<AppliedSpec, SpecError> {
        if PASSES.with(|passes| passes.replace(passes.get() + 1)) == 0 {
            LEAD.with_borrow_mut(|lead| {
                let lead = lead.as_mut().expect("an elector");
                assert!(matches!(lead.release(), Ok(true)), "it held the lease");
                lead.tick(Instant::now()).expect("a second take");
            });
        }
        AppliedSpec::validate_digested(document, digest, catalog, denied_headers)
    }
    let store = Arc::new(MemoryStore::new());
    let mut elector = election();
    let fence = Some(elector.fence());
    let door = Generations::validating(Arc::clone(&store), stock(), retaking, fence);
    elector.tick(Instant::now()).expect("a take");
    assert_eq!(door.lead(), Some(Leading::Term(1)));
    LEAD.set(Some(elector));
    assert_eq!(yaml(&door, RANDOM), Ok(ApplyOutcome::Waits(0)));
    assert_eq!(standing(&store), (0, None));
    assert_eq!(door.lead(), Some(Leading::Term(2)), "it leads again");
    assert_eq!(yaml(&door, RANDOM), Ok(ApplyOutcome::Generation(1)));
    assert_eq!(door.apply_counts(), applied(1, 0));
}

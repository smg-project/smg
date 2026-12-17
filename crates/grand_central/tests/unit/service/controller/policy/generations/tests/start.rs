//! A deferred file counts as the sole source even before the first generation stands.

use std::{
    cell::{Cell, RefCell},
    sync::{
        atomic::{AtomicU32, Ordering},
        Arc,
    },
    thread,
    time::{Duration, Instant},
};

use super::{
    super::Generations, applied, candidate_under, election, followed, generations,
    generations_under, sent, stored, yaml,
};
use crate::{
    document::{
        operator::{
            test_support::{standing, stock, LEAST_LOAD, RANDOM},
            ApplyOutcome, DocumentManager, Format, SpecRejected,
        },
        spec::{AppliedSpec, Digest, PolicySpec, SpecError},
    },
    service::controller::spec_store::{SpecStore, StoreRefused},
    stages::registry::StageRegistry,
    store::MemoryStore,
};

#[test]
fn a_door_takes_one_source() {
    let (_dir, _store, generations) = stored();
    let other = tempfile::tempdir().expect("a temp dir");
    let open = || SpecStore::open(other.path().to_owned()).expect("the directory opens");
    assert_eq!(
        generations.bind_store(open()),
        Err(StoreRefused::SecondSource)
    );

    let (_store, filed) = self::generations();
    assert_eq!(yaml(&filed, LEAST_LOAD), Ok(ApplyOutcome::Generation(1)));
    assert_eq!(filed.bind_store(open()), Err(StoreRefused::SecondSource));
    assert!(!filed.writable());

    let (_store, deferred) = self::generations();
    deferred
        .defer(LEAST_LOAD.into(), Format::Yaml)
        .expect("a valid document");
    assert!(deferred.bound(), "a source, with nothing applied yet");
    assert_eq!(deferred.bind_store(open()), Err(StoreRefused::SecondSource));

    assert_eq!(
        yaml(&generations, LEAST_LOAD),
        Err(SpecRejected::SecondSource)
    );
    assert_eq!(generations.apply_counts(), applied(0, 0));
    assert_eq!(
        generations.defer(LEAST_LOAD.into(), Format::Yaml),
        Err(SpecRejected::SecondSource)
    );
    assert!(generations.deferred.lock().is_none(), "nothing is kept");
}

#[test]
fn a_deferred_document_runs_at_the_first_take_and_at_no_later_one() {
    let (store, door) = generations();
    assert_eq!(door.applied_or_file_digest(), None);
    door.defer(RANDOM.into(), Format::Yaml)
        .expect("a valid document");
    let before = door
        .applied_or_file_digest()
        .expect("the validated startup file");
    assert_eq!(standing(&store), (0, None), "passed, not applied");
    assert_eq!(door.apply_counts().applied, 0);
    door.at_take();
    assert_eq!(standing(&store).0, 1);
    assert_eq!(door.applied_or_file_digest(), Some(before));
    assert_eq!(standing(&store).1, Some(before));
    assert_eq!(door.document(0).expect("held").document, RANDOM.as_bytes());
    assert!(
        door.deferred.lock().is_none(),
        "the start's bytes are let go"
    );
    yaml(&door, LEAST_LOAD).expect("a changed document");
    door.at_take();
    assert_eq!(standing(&store).0, 2);
    assert_ne!(door.applied_or_file_digest(), Some(before));
    assert_eq!(door.applied_or_file_digest(), standing(&store).1);
    assert_eq!(door.apply_counts().applied, 2);
}

#[test]
fn a_deferred_document_that_does_not_run_refuses_the_start() {
    let (store, door) = generations();
    let unrun = LEAST_LOAD.replace("healthy", "no-such-stage");
    door.defer(unrun.into_bytes(), Format::Yaml)
        .expect_err("a stage this build lacks");
    assert!(!door.bound());
    door.at_take();
    assert_eq!(standing(&store), (0, None));
    let counts = door.apply_counts();
    assert_eq!((counts.applied, counts.rejected), (0, 0));
}

#[test]
fn a_replica_that_deferred_its_document_follows_a_leader_under_any_number() {
    // Applying at startup would prevent following a different generation 1.
    let (_, leader) = generations();
    yaml(&leader, RANDOM).expect("a valid document");
    let (store, standby) = generations();
    standby
        .defer(LEAST_LOAD.into(), Format::Yaml)
        .expect("a valid document");
    followed(&standby, &sent(&leader)).expect("above no generation");
    assert_eq!(standing(&store).0, 1);
    assert_eq!(
        standby.document(0).expect("held").document,
        RANDOM.as_bytes()
    );
    // After following, skip the possibly stale startup bytes. The watch reads the current file.
    standby.at_take();
    assert_eq!(standing(&store).0, 1);
    assert_eq!(standby.apply_counts().applied, 1);
    assert_eq!(
        standby.document(0).expect("held").document,
        RANDOM.as_bytes()
    );
}

/// The validation notice runs between the caller's checks, before the file stands.
#[test]
fn a_sources_apply_tells_its_pass_between_its_callers_two_checks() {
    let (_, replica) = generations();
    let admissions = Cell::new(0);
    let applied = replica.apply_where(
        replica.lead(),
        LEAST_LOAD.into(),
        Format::Yaml,
        true,
        |_| {
            assert_eq!(
                replica.source_stood(),
                admissions.get() == 0,
                "nothing handed at the first asking, passed and not stood at the second"
            );
            admissions.set(admissions.get() + 1);
            None
        },
    );
    assert_eq!(applied, Ok(ApplyOutcome::Generation(1)));
    assert_eq!(admissions.get(), 2, "asked ahead of the pass and behind it");
    assert!(replica.source_stood(), "the source's document stands");
}

#[test]
fn a_local_start_serves_its_document_with_no_replica() {
    let door = DocumentManager::new(Arc::new(MemoryStore::new()), stock(), Vec::new());
    assert_eq!(
        door.apply(RANDOM.into(), Format::Yaml),
        Ok(ApplyOutcome::Generation(1))
    );
    let held = door.document(0).expect("the start's document");
    let status = door.status().expect("the start's status");
    assert_eq!(
        (held.generation, held.document.as_slice()),
        (1, RANDOM.as_bytes())
    );
    assert_eq!((status.generation, status.digest), (1, Some(held.digest)));
}

/// The apply lock excludes a second source between validation and marking the file as the source.
#[test]
fn a_deferred_start_passes_its_document_under_the_doors_lock() {
    thread_local! {
        static DOOR: RefCell<Option<Arc<Generations>>> = const { RefCell::new(None) };
        static LOCKED: Cell<Option<bool>> = const { Cell::new(None) };
    }
    fn looking(
        document: &PolicySpec,
        digest: Digest,
        catalog: &StageRegistry,
        denied_headers: &[&str],
    ) -> Result<AppliedSpec, SpecError> {
        let locked = DOOR.with_borrow(|door| {
            let door = door.as_ref().expect("the case's door");
            door.applying_lock().try_lock().is_none()
        });
        LOCKED.set(Some(locked));
        AppliedSpec::validate_digested(document, digest, catalog, denied_headers)
    }
    let store = Arc::new(MemoryStore::new());
    let door = Arc::new(Generations::validating(store, stock(), looking, None));
    DOOR.set(Some(Arc::clone(&door)));
    let deferred = door.defer(RANDOM.into(), Format::Yaml);
    DOOR.set(None);
    deferred.expect("a valid document");
    assert_eq!(LOCKED.get(), Some(true), "the pass ran under the lock");
    assert!(
        door.applying_lock().try_lock().is_some(),
        "let go behind the start"
    );
}

/// The controller makes no decision until the first publication supplies a digest.
#[test]
fn a_store_runs_the_unbound_start_until_its_first_publication() {
    let unbound = |store: &MemoryStore| store.snapshot().spec().digest().is_none();
    let (store, alone) = generations();
    assert!(unbound(&store), "no source");
    yaml(&alone, RANDOM).expect("a valid document");
    assert!(!unbound(&store), "a replica alone applied its file");

    let (store, door) = generations();
    door.defer(RANDOM.into(), Format::Yaml)
        .expect("a valid document");
    assert!(unbound(&store), "the start's document waits");
    door.at_take();
    assert_eq!(standing(&store).0, 1);
    assert!(!unbound(&store), "it landed at the take");

    let (_, leader) = generations();
    yaml(&leader, LEAST_LOAD).expect("a valid document");
    let (store, standby) = generations();
    standby
        .defer(RANDOM.into(), Format::Yaml)
        .expect("a valid document");
    assert!(unbound(&store));
    followed(&standby, &sent(&leader)).expect("above no generation");
    assert!(!unbound(&store), "a followed generation stands");
}

/// With a deferred file, cap sleep at a known fence opening and skip sleep if already open.
#[test]
fn the_watch_sleeps_no_longer_than_to_the_opening_a_starts_document_waits_for() {
    let most = Duration::from_secs(3_600);
    let deadline = Duration::from_secs(600);
    let (_, alone) = generations();
    assert_eq!(alone.nap(most), most);

    // The first renewal reveals the opening time for this take.
    let mut elector = candidate_under(deadline);
    let (store, door) = generations_under(elector.fence());
    assert_eq!(door.nap(most), most, "no document waits");
    door.defer(RANDOM.into(), Format::Yaml)
        .expect("a valid document");
    assert_eq!(door.nap(most), most, "no lead is in sight");
    elector.tick(Instant::now()).expect("a take");
    elector.tick(Instant::now()).expect("a renewal");
    let nap = door.nap(most);
    assert!(
        nap <= deadline && deadline - nap < Duration::from_secs(60),
        "to the opening: {nap:?}"
    );
    assert_eq!(standing(&store), (0, None), "the lead is not open");

    let mut elector = election();
    let (store, door) = generations_under(elector.fence());
    door.defer(RANDOM.into(), Format::Yaml)
        .expect("a valid document");
    elector.tick(Instant::now()).expect("a take");
    assert_eq!(door.nap(most), Duration::ZERO);
    door.deferred_now();
    assert_eq!(standing(&store).0, 1);
    assert_eq!(door.nap(most), most);
}

/// Keeping the source bound lets the controller continue serving spec calls.
#[test]
fn a_starts_document_refused_at_its_take_leaves_the_door_its_source() {
    thread_local! {
        static PASSES: Cell<u32> = const { Cell::new(0) };
    }
    fn faulting_again(
        document: &PolicySpec,
        digest: Digest,
        catalog: &StageRegistry,
        denied_headers: &[&str],
    ) -> Result<AppliedSpec, SpecError> {
        let passed = PASSES.with(|passes| passes.replace(passes.get() + 1));
        assert_eq!(passed, 0, "a fault of the validator");
        AppliedSpec::validate_digested(document, digest, catalog, denied_headers)
    }
    let store = Arc::new(MemoryStore::new());
    let door = Generations::validating(Arc::clone(&store), stock(), faulting_again, None);
    door.defer(RANDOM.into(), Format::Yaml)
        .expect("a valid document");
    door.at_take();
    assert_eq!(standing(&store), (0, None));
    assert_eq!(door.apply_counts(), applied(0, 1));
    assert!(door.deferred.lock().is_none(), "the bytes are let go");
    assert!(door.bound(), "a source all the same");
}

/// The elector and file watch can race. The second caller must wait for the first pass to finish.
#[test]
fn a_starts_document_handed_by_two_at_once_is_refused_once() {
    static PASSES: AtomicU32 = AtomicU32::new(0);
    // Delay the failure so the second caller can arrive during validation.
    fn faulting_slowly(
        document: &PolicySpec,
        digest: Digest,
        catalog: &StageRegistry,
        denied_headers: &[&str],
    ) -> Result<AppliedSpec, SpecError> {
        let passed = PASSES.fetch_add(1, Ordering::SeqCst);
        if passed > 0 {
            thread::sleep(Duration::from_millis(300));
        }
        assert_eq!(passed, 0, "a fault of the validator");
        AppliedSpec::validate_digested(document, digest, catalog, denied_headers)
    }
    let store = Arc::new(MemoryStore::new());
    let door = Generations::validating(Arc::clone(&store), stock(), faulting_slowly, None);
    door.defer(RANDOM.into(), Format::Yaml)
        .expect("a valid document");
    thread::scope(|scope| {
        scope.spawn(|| door.deferred_now());
        let waited = Instant::now();
        while PASSES.load(Ordering::SeqCst) < 2 {
            assert!(
                waited.elapsed() < Duration::from_secs(10),
                "the first hand-over made no pass of the validator"
            );
            thread::yield_now();
        }
        scope.spawn(|| door.deferred_now());
    });
    assert_eq!(
        PASSES.load(Ordering::SeqCst),
        2,
        "the start's pass and one of the hand-over"
    );
    assert_eq!(standing(&store), (0, None));
    assert_eq!(door.apply_counts(), applied(0, 1));
    assert!(door.deferred.lock().is_none(), "the bytes are let go");
}

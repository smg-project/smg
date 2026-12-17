//! A file audit adds an in-memory shadow. The audited profile serves no requests.

use std::{
    cell::{Cell, RefCell},
    sync::Arc,
    time::Instant,
};

use super::{
    super::{Generations, Unanswered},
    applied, election, enforce, followed, generations, generations_under, sent, stored, yaml,
};
use crate::{
    document::{
        operator::{
            test_support::{standing, stock, with_line, LEAST_LOAD, RANDOM},
            ApplyOutcome, EnforceRefused, Format, SpecRejected,
        },
        spec::{AppliedSpec, Digest, PolicySpec, SpecError},
    },
    service::elector::Elector,
    stages::registry::StageRegistry,
    store::MemoryStore,
};

/// A guard mismatch or a missing standing document gets the same response as with a spec store.
#[test]
fn an_audit_under_a_file_is_entered_beside_it_and_written_nowhere() {
    let (store, door) = generations();
    door.defer(LEAST_LOAD.into(), Format::Yaml)
        .expect("a file that runs");
    let none = door.audited("", RANDOM.into(), Format::Yaml);
    assert!(
        matches!(
            &none,
            Err(Unanswered::Manager(EnforceRefused::NotHeld(not_held))) if not_held.asked == 0
        ),
        "{none:?}"
    );
    door.deferred_now();
    let file = standing(&store).1.expect("a digest");

    let (number, digest) = door.audit_now(RANDOM).expect("the audit runs");
    assert_eq!(number, 2);
    assert_ne!(digest, file);
    assert_eq!(standing(&store), (2, Some(digest)));
    assert_eq!(door.apply_counts(), applied(2, 0));
    let status = door.status().expect("a source");
    assert!(status.audit && !status.writable, "{status:?}");
    let document = door.document(0).expect("the standing document");
    assert!(document.audit, "the read call's document is an audit's");
    assert_eq!(
        (document.generation, document.digest, document.format),
        (2, digest, Format::Yaml)
    );
    let composed = String::from_utf8(document.document).expect("a YAML document");
    assert!(composed.contains("shadow: audit/default"), "{composed}");
    assert!(door.source_stood(), "the file's document stood before it");

    assert_eq!(door.audit_now(RANDOM), Ok((2, digest)));
    assert_eq!(door.apply_counts(), applied(2, 0));

    let refused = door.audit_now(LEAST_LOAD).expect_err("nothing to shadow");
    assert_eq!(refused.field_path(), "bindings");
    assert_eq!(door.apply_counts(), applied(2, 1));
    let guarded = door.audited("sha256:another", RANDOM.into(), Format::Yaml);
    assert!(
        matches!(
            guarded,
            Err(Unanswered::Manager(EnforceRefused::Guarded(2, Some(stands)))) if stands == digest
        ),
        "{guarded:?}"
    );
    assert_eq!(standing(&store), (2, Some(digest)));
    assert_eq!(door.apply_counts(), applied(2, 1));

    // Applying the file replaces the audit even if the file bytes are unchanged.
    assert_eq!(yaml(&door, LEAST_LOAD), Ok(ApplyOutcome::Generation(3)));
    assert_eq!(standing(&store), (3, Some(file)));
    assert!(!door.status().expect("a source").audit);
}

/// Check leadership before the guard and again under the store locks before publication.
#[test]
fn an_audit_under_a_file_is_entered_while_its_replica_leads() {
    thread_local! {
        static LEAD: RefCell<Option<Elector>> = const { RefCell::new(None) };
        static PASSES: Cell<u32> = const { Cell::new(0) };
    }
    // Release during validation of the audit candidate, after the file's own pass.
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
    let unled = |answer: Result<_, Unanswered>| {
        assert!(matches!(answer, Err(Unanswered::Unled)), "{answer:?}");
    };

    let waiting = election();
    let (store, door) = generations_under(waiting.fence());
    door.defer(LEAST_LOAD.into(), Format::Yaml)
        .expect("a file that runs");
    unled(door.audited("", RANDOM.into(), Format::Yaml));
    unled(door.audited("sha256:another", RANDOM.into(), Format::Yaml));
    assert_eq!(standing(&store), (0, None));
    assert_eq!(door.apply_counts(), applied(0, 0));

    let store = Arc::new(MemoryStore::new());
    let mut elector = election();
    let fence = Some(elector.fence());
    let door = Generations::validating(Arc::clone(&store), stock(), ending, fence);
    elector.tick(Instant::now()).expect("a take");
    assert_eq!(yaml(&door, LEAST_LOAD), Ok(ApplyOutcome::Generation(1)));
    let file = standing(&store);
    LEAD.set(Some(elector));
    unled(door.audited("", RANDOM.into(), Format::Yaml));
    assert_eq!(PASSES.with(Cell::get), 3, "the file's, the audit's two");
    assert_eq!(standing(&store), file, "nothing was published");
    assert_eq!(door.apply_counts(), applied(1, 0));
    assert!(!door.status().expect("a source").audit);
    assert_eq!(
        door.document(0).expect("held").document,
        LEAST_LOAD.as_bytes(),
        "the bytes held are the file's"
    );
}

/// A spec store persists audits, so an unwritten audit would be a second source.
#[test]
fn a_door_with_a_spec_store_enters_no_audit_beside_it() {
    let (_dir, store, door) = stored();
    enforce(&door, LEAST_LOAD).expect("it runs");
    let entered = door.audit_unwritten(
        "",
        RANDOM.as_bytes(),
        Format::Yaml,
        || true,
        |_, _, _| panic!("nothing enters"),
    );
    let outcome = entered.expect("no guard").expect("it leads");
    assert_eq!(outcome.ran, Err(SpecRejected::SecondSource));
    assert_eq!(standing(&store).0, 1);
    assert_eq!(door.apply_counts(), applied(1, 1));
    assert!(!door.status().expect("a source").audit);
}

/// In either arrival order, `source_stood` accepts the base with no number or a lower one.
#[test]
fn a_file_is_held_to_the_base_of_the_audit_its_replica_follows() {
    // A file check rejects the base at the audit's number as changed. A higher number
    // makes it newer, even with the same contents.
    let (_, leader) = generations();
    yaml(&leader, LEAST_LOAD).expect("the file's document");
    assert_eq!(leader.audit_now(RANDOM).map(|ran| ran.0), Ok(2));
    let told = sent(&leader);
    let written = format!("{LEAST_LOAD}bindings:\n  - profile: default\n");
    let files: [(Vec<u8>, bool, &str); 6] = [
        (LEAST_LOAD.into(), true, "the base, under no line"),
        (
            written.into(),
            true,
            "the base, its one binding written out",
        ),
        (
            with_line(LEAST_LOAD, 1),
            true,
            "the base, under a lower number",
        ),
        (
            with_line(LEAST_LOAD, 2),
            false,
            "the base, under the audit's own",
        ),
        (
            with_line(LEAST_LOAD, 9),
            false,
            "the base, under a higher number",
        ),
        (RANDOM.into(), false, "another document"),
    ];
    for (file, stood, what) in files {
        let (store, door) = generations();
        door.defer(file.clone(), Format::Yaml)
            .expect("a file that runs");
        assert!(!door.source_stood(), "passed, never applied: {what}");
        followed(&door, &told).expect("above no generation");
        assert_eq!(door.source_stood(), stood, "at the entry: {what}");
        assert_eq!(standing(&store).0, 2);
        assert!(door.status().expect("a source").audit, "a standby says it");

        let (store, door) = generations();
        followed(&door, &told).expect("above no generation");
        door.shown(None, Format::Yaml);
        assert!(!door.source_stood(), "a file no look could read");
        let before = (door.status(), door.apply_counts());
        door.shown(Some(file.as_slice()), Format::Yaml);
        assert_eq!(door.source_stood(), stood, "at a showing: {what}");
        assert_eq!((door.status(), door.apply_counts()), before, "{what}");
        assert_eq!(standing(&store).0, 2, "a hand applies nothing");
    }
}

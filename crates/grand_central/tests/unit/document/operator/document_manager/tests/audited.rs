//! Rollback and restart recover the stored audit mark. Enforcing a different live spec clears it.

use super::*;
use crate::document::{operator::spec_store::tests::names, spec::ShadowSpec};

fn audit(
    generations: &DocumentManager,
    document: impl Into<Vec<u8>>,
) -> Result<(u64, Digest), SpecRejected> {
    generations
        .audit("", document.into(), Format::Yaml)
        .expect("no guard, and a standing document")
        .ran
}

fn standing_document(generations: &DocumentManager) -> (Document, PolicySpec) {
    let document = generations.document(0).expect("the standing document");
    let read = document
        .format
        .read(&document.document)
        .expect("a document");
    (document, read)
}

fn audited(generations: &DocumentManager) -> bool {
    generations.status().expect("a source").audit
}

/// The audit digest covers the composition, including the shadow.
#[test]
fn an_audit_runs_the_standing_document_with_the_audited_profile_as_a_shadow() {
    let (dir, store, generations) = stored();
    let (_, least_load) = enforce(&generations, LEAST_LOAD).expect("it runs");
    assert!(!audited(&generations));

    let (number, digest) = audit(&generations, RANDOM).expect("the audit runs");
    assert_eq!(number, 2);
    assert_eq!(standing(&store), (2, Some(digest)));
    assert_eq!(names(dir.path()).len(), 2);
    assert_eq!(generations.apply_counts(), applied(2, 0));
    assert!(audited(&generations));
    let (document, composed) = standing_document(&generations);
    assert!(document.audit, "the read call's document is an audit's");
    assert_eq!((document.generation, document.digest), (2, digest));
    assert_eq!(document.format, Format::Yaml);
    assert_eq!((composed.generation, composed.digest()), (2, Ok(digest)));
    let least_load_spec = Format::Yaml
        .read(LEAST_LOAD.as_bytes())
        .expect("a document");
    let random = Format::Yaml.read(RANDOM.as_bytes()).expect("a document");
    assert_eq!(
        composed.profiles["default"],
        least_load_spec.profiles["default"]
    );
    assert_eq!(
        composed.profiles["audit/default"],
        random.profiles["default"]
    );
    let [binding] = composed.bindings.as_slice() else {
        panic!("one binding: {:?}", composed.bindings)
    };
    assert_eq!(binding.profile, Some("default".into()));
    assert_eq!(
        binding.shadow,
        Some(ShadowSpec::Profile("audit/default".to_owned()))
    );
    let world = store.snapshot();
    assert_eq!(world.spec().engine().profiles().len(), 2);

    let (number, _) = enforce(&generations, LEAST_LOAD).expect("it runs");
    assert_eq!(number, 3);
    assert_eq!(standing(&store).1, Some(least_load));
    assert!(!audited(&generations));
    assert!(!standing_document(&generations).0.audit);

    let rolled = generations.roll_back(2).expect("on file").ran;
    assert_eq!(rolled, Ok((4, digest)));
    assert!(audited(&generations));

    drop(generations);
    let (_store, started) = super::generations();
    bind(&started, dir.path());
    assert_eq!(started.standing(), (4, Some(digest)));
    assert!(audited(&started));
    assert!(standing_document(&started).0.audit);
    #[cfg(feature = "controller")]
    {
        let on_file = |generation| {
            let read = started.retained(generation).expect("on file");
            let Ok(Stored::Read(document)) = read() else {
                panic!("generation {generation} is read")
            };
            document.audit
        };
        assert_eq!([on_file(1), on_file(2), on_file(3)], [false, true, false]);
    }
}

#[test]
fn an_audit_over_a_standing_audit_replaces_it_and_the_same_audit_is_no_change() {
    let (dir, store, generations) = stored();
    enforce(&generations, LEAST_LOAD).expect("it runs");
    let renamed = |name: &str, pick: &str| {
        format!("apiVersion: smg.policy/v1\nprofiles:\n  {name}:\n    filter: [healthy]\n    pick: {pick}\n")
    };

    let first = audit(&generations, renamed("one", "random")).expect("the audit runs");
    assert_eq!(first.0, 2);
    let again = audit(&generations, renamed("one", "random")).expect("no change");
    assert_eq!(again, first);
    assert_eq!(names(dir.path()).len(), 2);
    assert_eq!(generations.apply_counts(), applied(2, 0));

    let second = audit(&generations, renamed("two", "round-robin")).expect("the audit runs");
    assert_eq!(second.0, 3);
    assert_eq!(standing(&store), (3, Some(second.1)));
    let (_, composed) = standing_document(&generations);
    let profiles: Vec<_> = composed.profiles.keys().map(String::as_str).collect();
    assert_eq!(profiles, ["audit/two", "default"]);
    assert_eq!(
        composed.bindings[0].shadow,
        Some(ShadowSpec::Profile("audit/two".to_owned()))
    );
}

/// Under the standing or next number, a matching composed digest makes a repeat audit a no-op.
#[test]
fn an_audit_that_writes_its_line_is_no_change_when_it_is_sent_again() {
    let (dir, store, generations) = stored();
    let (_, least_load) = enforce(&generations, LEAST_LOAD).expect("it runs");
    let changed = |refused: SpecRejected, line: u64, stood: Digest| match refused {
        SpecRejected::ChangedUnderItsLine {
            generation,
            offered,
            standing,
        } => {
            assert_eq!((generation, standing), (line, stood));
            assert_ne!(offered, stood);
        }
        other => panic!("{other:?}"),
    };
    let under_one = audit(&generations, with_line(RANDOM, 1)).expect_err("line 1 stands");
    changed(under_one, 1, least_load);

    let first = audit(&generations, with_line(RANDOM, 2)).expect("the audit runs");
    assert_eq!(first.0, 2);
    let again = audit(&generations, with_line(RANDOM, 2)).expect("no change");
    assert_eq!(again, first);
    let under_the_next = audit(&generations, with_line(RANDOM, 3)).expect("no change");
    assert_eq!(under_the_next, first);
    assert_eq!(names(dir.path()).len(), 2);
    assert_eq!(standing(&store), (2, Some(first.1)));

    let other = RANDOM.replace("pick: random", "pick: round-robin");
    let under_two = audit(&generations, with_line(&other, 2)).expect_err("line 2 stands");
    changed(under_two, 2, first.1);
    assert_eq!(standing(&store), (2, Some(first.1)));
    assert_eq!(generations.apply_counts(), applied(2, 2));
}

#[test]
fn an_audit_that_cannot_run_is_refused_with_the_running_generation_kept() {
    let (_store, unstored) = generations();
    yaml(&unstored, LEAST_LOAD).expect("a valid document");
    let refused = audit(&unstored, RANDOM).expect_err("no store");
    assert_eq!(
        refused,
        SpecRejected::Unpersisted("no spec store is bound".to_owned())
    );
    assert_eq!(unstored.apply_counts(), applied(1, 1));

    let (dir, store, generations) = stored();
    let none = generations.audit("", RANDOM.into(), Format::Yaml);
    assert!(
        matches!(&none, Err(EnforceRefused::NotHeld(not_held)) if not_held.asked == 0),
        "{none:?}"
    );
    assert_eq!(generations.apply_counts(), applied(0, 0));

    let (_, stands) = enforce(&generations, LEAST_LOAD).expect("it runs");
    let guarded = generations.audit("sha256:another", RANDOM.into(), Format::Yaml);
    assert!(
        matches!(guarded, Err(EnforceRefused::Guarded(1, Some(digest))) if digest == stands),
        "{guarded:?}"
    );

    let unknown =
        "apiVersion: smg.policy/v1\nprofiles:\n  default:\n    filter: [nowhere]\n    pick: random\n";
    let refused = audit(&generations, unknown).expect_err("no such filter");
    assert!(
        matches!(
            refused,
            SpecRejected::Invalid(SpecError::UnknownFilter { .. })
        ),
        "{refused:?}"
    );
    let refused = audit(&generations, with_line(RANDOM, 9)).expect_err("a line");
    assert!(
        matches!(refused, SpecRejected::NotTheNext { offered: 9, .. }),
        "{refused:?}"
    );

    let refused = audit(&generations, LEAST_LOAD).expect_err("nothing to shadow");
    assert_eq!(refused.field_path(), "bindings");
    assert_eq!(
        refused.to_string(),
        "bindings: an audit whose profiles are the standing spec's shadows nothing"
    );
    let bound = format!("{RANDOM}bindings:\n  - match: {{ model: \"m\" }}\n    profile: default\n");
    let refused = audit(&generations, bound).expect_err("another match");
    assert_eq!(refused.field_path(), "bindings[0].match");

    assert_eq!(names(dir.path()).len(), 1);
    assert_eq!(standing(&store), (1, Some(stands)));
    assert_eq!(generations.apply_counts(), applied(1, 4));
    assert!(!audited(&generations));
}

/// For its own `audit/` names, the manager treats a digest mismatch on readback as a writer fault.
#[test]
fn a_profile_under_the_audits_prefix_is_refused_in_every_document_an_operator_hands_over() {
    let kept = "apiVersion: smg.policy/v1\nprofiles:\n  audit/default:\n    filter: [healthy]\n    pick: random\n";
    let named = |refused: SpecRejected| {
        assert_eq!(refused.field_path(), "profiles.audit/default");
        assert_eq!(
            refused.to_string(),
            "profiles.audit/default: a profile name under `audit/` is kept for the profiles an audit adds: write another name"
        );
    };

    let (_store, file) = generations();
    named(yaml(&file, kept).expect_err("a file's document"));
    let dry = file.dry_run("", kept.as_bytes(), Format::Yaml);
    named(dry.expect("no guard").would_run.expect_err("a dry run"));

    let (_dir, store, generations) = stored();
    named(enforce(&generations, kept).expect_err("an enforce"));
    enforce(&generations, LEAST_LOAD).expect("it runs");
    named(enforce(&generations, kept).expect_err("an enforce"));
    named(audit(&generations, kept).expect_err("an audit"));
    let dry = generations.dry_run("", kept.as_bytes(), Format::Yaml);
    named(dry.expect("no guard").would_run.expect_err("a dry run"));

    let stands = standing(&store);
    let pass =
        |digest| generations.pass(stands, kept.as_bytes(), Format::Yaml, Line::Audit(digest));
    let own = Format::Yaml
        .read(kept.as_bytes())
        .and_then(|spec| Ok(spec.digest()?))
        .expect("a digest");
    let passed = pass(own).expect("the door's own document");
    assert_eq!(passed.next.map(|next| next.generation()), Some(2));
    let other = stands.1.expect("a standing digest");
    assert_eq!(
        pass(other).err(),
        Some(SpecRejected::Faulted(
            "an audit's document does not read back as the document that was composed".to_owned()
        ))
    );
}

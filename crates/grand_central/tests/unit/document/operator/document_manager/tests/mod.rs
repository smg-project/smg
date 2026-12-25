use std::{
    fmt::Write as _,
    io::Write as _,
    path::Path,
    sync::{atomic::AtomicBool, Weak},
    thread,
    time::{Duration, Instant},
};

use super::*;
use crate::{
    document::operator::{test_support::*, MAX_DOCUMENT_BYTES},
    engine::{Candidate, Constraints, Filter, RequestFacts},
    tests::logs::CapturedLogs,
};

mod audited;
mod on_file;
#[cfg(target_os = "linux")]
mod search;

impl DocumentManager {
    fn bound(&self) -> bool {
        self.writable() || self.held.lock().is_some()
    }
}

#[cfg(feature = "controller")]
impl DocumentManager {
    pub(crate) fn applying_lock(&self) -> &Mutex<Option<SpecStore>> {
        &self.applying
    }

    pub(crate) fn held_lock(&self) -> &Mutex<Option<Held>> {
        &self.held
    }
}

const PAST_BUILT: &str = "builds more than 80 bytes for each byte of the size bound (131072)";
const PAST_TEXT: &str =
    "reads as more than 2 bytes of text for each byte of the size bound (131072)";

fn applied(applied: u64, rejected: u64) -> ApplyCounts {
    ApplyCounts { applied, rejected }
}

fn enforce(
    generations: &DocumentManager,
    document: impl Into<Vec<u8>>,
) -> Result<(u64, Digest), SpecRejected> {
    generations
        .enforce("", document.into(), Format::Yaml)
        .expect("no guard")
        .ran
}

fn stored() -> (tempfile::TempDir, Arc<MemoryStore>, Arc<DocumentManager>) {
    let dir = tempfile::tempdir().expect("a temp dir");
    let (store, generations) = generations();
    bind(&generations, dir.path());
    (dir, store, Arc::new(generations))
}

fn bind(generations: &DocumentManager, dir: &Path) {
    let opened = SpecStore::open(dir.to_owned()).expect("the directory opens");
    generations
        .bind_store(opened, || false)
        .expect("the store binds");
}

fn yaml(
    generations: &DocumentManager,
    document: impl Into<Vec<u8>>,
) -> Result<ApplyOutcome, SpecRejected> {
    generations.apply(document.into(), Format::Yaml)
}

fn generations() -> (Arc<MemoryStore>, DocumentManager) {
    let store = Arc::new(MemoryStore::new());
    (
        Arc::clone(&store),
        DocumentManager::new(store, stock(), Vec::new()),
    )
}

#[test]
fn a_document_applied_through_the_door_stands_with_its_lists() {
    let (store, generations) = generations();
    let document = format!("{RANDOM}view:\n  runtimes: [alpha]\n");
    yaml(&generations, document).expect("a valid document");
    let outside =
        |family: &str| store.deciding(|world| world.spec().lists().outside(family, Some("west")));
    assert_eq!(outside("alpha"), (false, false));
    assert_eq!(outside("beta"), (true, false));
}

#[test]
fn a_document_with_no_line_starts_as_generation_one_and_a_changed_one_is_the_next() {
    let (store, generations) = generations();
    assert!(!generations.bound());
    assert_eq!(
        yaml(&generations, LEAST_LOAD),
        Ok(ApplyOutcome::Generation(1))
    );
    assert!(generations.bound());
    assert_eq!(standing(&store).0, 1);
    assert_eq!(yaml(&generations, RANDOM), Ok(ApplyOutcome::Generation(2)));
    assert_eq!((standing(&store).0, generations.generation()), (2, 2));
}

#[test]
fn a_written_line_is_a_claim_the_entry_checks() {
    let (store, generations) = generations();
    let first = yaml(&generations, with_line(LEAST_LOAD, 5));
    assert_eq!(first, Ok(ApplyOutcome::Generation(5)));
    let second = yaml(&generations, with_line(RANDOM, 9));
    assert_eq!(second, Ok(ApplyOutcome::Generation(9)));
    let random = standing(&store);

    let lower = yaml(&generations, with_line(LEAST_LOAD, 4)).expect_err("a number under 9");
    let stale = StaleGeneration {
        standing: 9,
        offered: 4,
    };
    assert_eq!(lower, SpecRejected::Stale(stale));
    assert_eq!(
        lower.to_string(),
        "generation: generation 4 is not above the standing generation 9"
    );
    assert_eq!(standing(&store), random, "the running generation stays");

    let again = yaml(&generations, with_line(RANDOM, 12));
    assert_eq!(again, Ok(ApplyOutcome::Generation(12)));
    assert_eq!(
        standing(&store),
        (12, random.1),
        "the standing document under a higher line runs under that line"
    );
}

#[test]
fn a_changed_document_under_the_standing_line_is_refused_by_name_and_the_running_one_stays() {
    let (store, generations) = generations();
    let first = with_line(LEAST_LOAD, 3);
    assert_eq!(
        yaml(&generations, first.clone()),
        Ok(ApplyOutcome::Generation(3))
    );
    let running = standing(&store);
    let (_, Some(running_digest)) = running else {
        panic!("an applied generation has a digest");
    };

    let refused = yaml(&generations, with_line(RANDOM, 3)).expect_err("another document");
    let SpecRejected::ChangedUnderItsLine {
        generation: 3,
        offered,
        standing: named,
    } = refused
    else {
        panic!("refused as {refused:?}");
    };
    assert_eq!(named, running_digest);
    assert_ne!(offered, running_digest);
    assert!(
        refused
            .to_string()
            .starts_with("generation 3: the document changed under the standing line"),
        "{refused}"
    );

    assert_eq!(standing(&store), running, "the running generation stays");
    let answer = generations.document(0).expect("the standing document");
    assert_eq!((answer.generation, answer.document), (3, first));
}

#[test]
fn a_document_that_only_changed_its_form_is_no_change() {
    let (store, generations) = generations();
    assert_eq!(
        yaml(&generations, LEAST_LOAD),
        Ok(ApplyOutcome::Generation(1))
    );
    let running = standing(&store);

    let json = br#"{"profiles":{"default":{"pick":"best","score":["least-load"],"filter":["healthy"]}},"apiVersion":"smg.policy/v1"}"#;
    let commented = format!("# the same document\n{LEAST_LOAD}");
    for (document, format) in [
        (json.to_vec(), Format::Json),
        (commented.into_bytes(), Format::Yaml),
        (with_line(LEAST_LOAD, 1), Format::Yaml),
    ] {
        let outcome = generations.apply(document, format);
        assert_eq!(outcome, Ok(ApplyOutcome::Unchanged(1)));
    }
    assert_eq!(standing(&store), running);
    let answer = generations.document(0).expect("the standing document");
    assert_eq!(answer.document, LEAST_LOAD.as_bytes());
}

#[test]
fn the_counts_follow_the_outcomes() {
    let (_store, generations) = generations();
    let counts = |applied, rejected| ApplyCounts { applied, rejected };
    assert_eq!(generations.apply_counts(), counts(0, 0));
    assert_eq!(
        yaml(&generations, LEAST_LOAD),
        Ok(ApplyOutcome::Generation(1))
    );
    assert_eq!(
        yaml(&generations, LEAST_LOAD),
        Ok(ApplyOutcome::Unchanged(1))
    );
    assert_eq!(generations.apply_counts(), counts(1, 0));

    let refused = yaml(&generations, with_line(RANDOM, 1));
    assert!(matches!(
        refused,
        Err(SpecRejected::ChangedUnderItsLine { .. })
    ));
    assert_eq!(generations.apply_counts(), counts(1, 1));
    assert_eq!(yaml(&generations, RANDOM), Ok(ApplyOutcome::Generation(2)));
    assert_eq!(generations.apply_counts(), counts(2, 1));
}

#[test]
fn a_source_that_finds_its_document_running_holds_its_bytes() {
    let (store, generations) = generations();
    let mut running: PolicySpec = serde_yaml::from_str(LEAST_LOAD).expect("a document");
    running.generation = 5;
    store
        .apply(AppliedSpec::validate(&running).expect("a valid document"))
        .expect("above the unbound start");
    assert!(!generations.bound());

    assert_eq!(
        yaml(&generations, LEAST_LOAD),
        Ok(ApplyOutcome::Unchanged(5))
    );
    assert!(generations.bound());
    let answer = generations.document(0).expect("the standing document");
    assert_eq!((answer.generation, answer.document), (5, LEAST_LOAD.into()));

    let mut next: PolicySpec = serde_yaml::from_str(RANDOM).expect("a document");
    next.generation = 6;
    store
        .apply(AppliedSpec::validate(&next).expect("a valid document"))
        .expect("above the standing one");
    assert_eq!(yaml(&generations, RANDOM), Ok(ApplyOutcome::Unchanged(6)));
    let answer = generations.document(0).expect("the standing document");
    assert_eq!((answer.generation, answer.document), (6, RANDOM.into()));
}

#[test]
fn a_mint_at_the_last_number_is_refused_by_name_and_the_held_bytes_stay() {
    let (store, generations) = generations();
    let last = with_line(LEAST_LOAD, u64::MAX);
    assert_eq!(
        yaml(&generations, last.clone()),
        Ok(ApplyOutcome::Generation(u64::MAX))
    );
    let none_left = SpecRejected::NoNumberLeft { taken: u64::MAX };
    assert_eq!(yaml(&generations, RANDOM), Err(none_left));
    let stale = StaleGeneration {
        standing: u64::MAX,
        offered: 3,
    };
    assert_eq!(
        yaml(&generations, with_line(RANDOM, 3)),
        Err(SpecRejected::Stale(stale))
    );
    assert_eq!(standing(&store).0, u64::MAX);
    let answer = generations.document(0).expect("the standing document");
    assert_eq!(answer.document, last);
}

#[test]
fn at_the_last_number_only_a_document_that_runs_under_a_new_one_is_refused() {
    let catalog = stock();
    let validator: (Validate, &StageRegistry, &[&str]) =
        (AppliedSpec::validate_digested, catalog.as_ref(), &[]);
    let digest_of = |document: &str| {
        digested(document.as_bytes(), Format::Yaml)
            .expect("a document")
            .1
    };
    let (stands, other) = (digest_of(RANDOM), digest_of(LEAST_LOAD));
    let none_left = || Err(SpecRejected::NoNumberLeft { taken: u64::MAX });
    let (run, read) = (Purpose::Run, Purpose::Read);
    let cases = [
        (u64::MAX, RANDOM, Line::Next, run, Ok(None)),
        (u64::MAX, LEAST_LOAD, Line::Next, run, none_left()),
        (u64::MAX, LEAST_LOAD, Line::Claim, run, none_left()),
        (u64::MAX, LEAST_LOAD, Line::Rollback, run, none_left()),
        (u64::MAX, LEAST_LOAD, Line::Audit(other), run, none_left()),
        (u64::MAX, LEAST_LOAD, Line::Next, read, Ok(Some(other))),
        (u64::MAX, LEAST_LOAD, Line::Claim, read, Ok(Some(other))),
        (4, RANDOM, Line::Next, run, Ok(None)),
        (4, LEAST_LOAD, Line::Next, run, none_left()),
        (4, LEAST_LOAD, Line::Next, read, Ok(Some(other))),
    ];
    for (standing, document, rule, purpose, expected) in cases {
        let passed = check_keeping(
            validator,
            (standing, Some(stands)),
            u64::MAX,
            document.as_bytes(),
            Format::Yaml,
            rule,
            purpose,
        )
        .map(|(checked, _)| checked.next.map(|_| checked.digest));
        assert_eq!(passed, expected, "{standing} {rule:?} {purpose:?}");
    }
}

#[test]
fn a_held_document_is_answered_only_while_its_generation_stands() {
    let (store, generations) = generations();
    assert_eq!(
        yaml(&generations, LEAST_LOAD),
        Ok(ApplyOutcome::Generation(1))
    );
    let mut next: PolicySpec = serde_yaml::from_str(RANDOM).expect("a document");
    next.generation = 2;
    store
        .apply(AppliedSpec::validate(&next).expect("a valid document"))
        .expect("above the standing one");
    for (wanted, asked) in [(0, 2), (1, 1), (2, 2)] {
        let not_held = generations.document(wanted).expect_err("no document");
        let expected = NotHeld {
            asked,
            held: Some(1),
            standing: 2,
            on_file: None,
        };
        assert_eq!(not_held, expected, "asked for {wanted}");
    }
}

#[test]
fn a_document_that_faults_its_pass_is_refused_by_name() {
    let store = Arc::new(MemoryStore::new());
    let generations =
        DocumentManager::validating(Arc::clone(&store), stock(), Vec::new(), faulting);
    assert_eq!(
        yaml(&generations, LEAST_LOAD),
        Ok(ApplyOutcome::Generation(1))
    );
    let running = standing(&store);

    assert_eq!(
        yaml(&generations, RANDOM),
        Err(SpecRejected::Faulted("a fault of the validator".to_owned()))
    );
    assert_eq!(standing(&store), running);
    let answer = generations.document(0).expect("the standing document");
    assert_eq!(answer.document, LEAST_LOAD.as_bytes());
    assert_eq!(
        yaml(&generations, with_line(LEAST_LOAD, 4)),
        Ok(ApplyOutcome::Generation(4))
    );
}

#[test]
fn a_fault_whose_payload_faults_at_its_drop_is_held() {
    struct Bomb;
    impl Drop for Bomb {
        fn drop(&mut self) {
            panic!("the payload's own drop");
        }
    }
    fn dropping(
        document: &PolicySpec,
        digest: Digest,
        catalog: &StageRegistry,
        denied_headers: &[&str],
    ) -> Result<AppliedSpec, SpecError> {
        let random = document
            .profiles
            .values()
            .any(|profile| profile.pick == "random".into());
        if random {
            panic::panic_any(Bomb);
        }
        AppliedSpec::validate_digested(document, digest, catalog, denied_headers)
    }
    let store = Arc::new(MemoryStore::new());
    let generations =
        DocumentManager::validating(Arc::clone(&store), stock(), Vec::new(), dropping);
    assert_eq!(
        yaml(&generations, LEAST_LOAD),
        Ok(ApplyOutcome::Generation(1))
    );

    assert_eq!(
        yaml(&generations, RANDOM),
        Err(SpecRejected::Faulted("a panic with no message".to_owned()))
    );
    assert_eq!(standing(&store).0, 1);
    assert_eq!(
        yaml(&generations, with_line(LEAST_LOAD, 4)),
        Ok(ApplyOutcome::Generation(4))
    );
}

#[test]
fn a_fault_is_told_by_its_message() {
    let told = |fault: Box<dyn Any + Send>| fault_text(fault.as_ref());
    assert_eq!(told(Box::new("a literal")), "a literal");
    assert_eq!(
        told(Box::new(String::from("a formatted one"))),
        "a formatted one"
    );
    assert_eq!(told(Box::new(7_u8)), "a panic with no message");
}

#[test]
fn a_read_during_an_apply_waits_on_no_validation() {
    static ENTERED: AtomicBool = AtomicBool::new(false);
    static RELEASED: AtomicBool = AtomicBool::new(false);
    fn until(flag: &AtomicBool, never: &str) {
        for _ in 0..10_000 {
            if flag.load(Ordering::SeqCst) {
                return;
            }
            thread::sleep(Duration::from_millis(1));
        }
        panic!("{never}");
    }
    fn stalling(
        document: &PolicySpec,
        digest: Digest,
        catalog: &StageRegistry,
        denied_headers: &[&str],
    ) -> Result<AppliedSpec, SpecError> {
        if document.generation == 2 {
            ENTERED.store(true, Ordering::SeqCst);
            until(&RELEASED, "the validator was never released");
        }
        AppliedSpec::validate_digested(document, digest, catalog, denied_headers)
    }

    let store = Arc::new(MemoryStore::new());
    let generations = Arc::new(DocumentManager::validating(
        store,
        stock(),
        Vec::new(),
        stalling,
    ));
    assert_eq!(
        yaml(&generations, LEAST_LOAD),
        Ok(ApplyOutcome::Generation(1))
    );
    let applying = {
        let generations = Arc::clone(&generations);
        thread::spawn(move || yaml(&generations, RANDOM))
    };
    until(&ENTERED, "the second document never reached the validator");
    let answer = generations.document(0).expect("the standing document");
    assert_eq!((answer.generation, answer.document), (1, LEAST_LOAD.into()));
    assert!(generations.bound());
    RELEASED.store(true, Ordering::SeqCst);
    assert_eq!(
        applying.join().expect("the apply's thread"),
        Ok(ApplyOutcome::Generation(2))
    );
}

/// An apply calls the store's entry with the document's lock held, so no reader finds the new
/// number beside the old document.
#[test]
fn the_stores_entry_is_called_under_the_documents_lock() {
    #[derive(Debug)]
    struct LetGo {
        door: Arc<OnceLock<Weak<DocumentManager>>>,
        found: Arc<Mutex<Vec<bool>>>,
    }

    impl Filter for LetGo {
        fn name(&self) -> &'static str {
            "let-go"
        }

        fn keep(&self, _: &RequestFacts<'_>, _: &Candidate, _: &Constraints<'_>) -> bool {
            true
        }
    }

    impl Drop for LetGo {
        fn drop(&mut self) {
            if let Some(door) = self.door.get().and_then(Weak::upgrade) {
                self.found.lock().push(door.held.try_lock().is_none());
            }
        }
    }

    let door = Arc::new(OnceLock::new());
    let found = Arc::new(Mutex::new(Vec::new()));
    let mut stages = StageRegistry::builtin();
    {
        let (door, found) = (Arc::clone(&door), Arc::clone(&found));
        let build = move || -> Box<dyn Filter> {
            Box::new(LetGo {
                door: Arc::clone(&door),
                found: Arc::clone(&found),
            })
        };
        stages.filter("let-go", build).expect("a free name");
    }
    let store = Arc::new(MemoryStore::new());
    let generations = Arc::new(DocumentManager::new(store, Arc::new(stages), Vec::new()));
    door.set(Arc::downgrade(&generations)).expect("set once");

    for (number, pick) in (1..).zip(["random", "round-robin", "best"]) {
        let document = format!(
            "apiVersion: smg.policy/v1\nprofiles:\n  default:\n    filter: [let-go]\n    pick: {pick}\n"
        );
        assert_eq!(
            yaml(&generations, document),
            Ok(ApplyOutcome::Generation(number))
        );
    }
    assert_eq!(*found.lock(), [true], "the first generation's end");
}

#[test]
fn a_document_the_validator_refuses_is_refused_though_its_digest_stands() {
    let kind = || SpecRejected::Invalid(SpecError::Kind("PolicySpec".to_owned()));
    let with_kind = format!("kind: PolicySpec\n{LEAST_LOAD}");

    {
        let (store, generations) = generations();
        assert_eq!(
            yaml(&generations, LEAST_LOAD),
            Ok(ApplyOutcome::Generation(1))
        );
        let running = standing(&store);
        assert_eq!(yaml(&generations, with_kind.as_str()), Err(kind()));
        assert_eq!(yaml(&generations, with_line(&with_kind, 1)), Err(kind()));
        assert_eq!(standing(&store), running);
        let answer = generations.document(0).expect("the standing document");
        assert_eq!(answer.document, LEAST_LOAD.as_bytes());
    }

    let (store, generations) = generations();
    let mut running: PolicySpec = serde_yaml::from_str(LEAST_LOAD).expect("a document");
    running.generation = 5;
    store
        .apply(AppliedSpec::validate(&running).expect("a valid document"))
        .expect("above the unbound start");
    assert_eq!(yaml(&generations, with_kind.as_str()), Err(kind()));
    assert!(!generations.bound());
}

#[test]
fn an_invalid_document_is_rejected_whole_and_the_running_generation_stays() {
    let (store, generations) = generations();
    assert_eq!(
        yaml(&generations, LEAST_LOAD),
        Ok(ApplyOutcome::Generation(1))
    );
    let running = standing(&store);

    let unknown_filter = SpecError::UnknownFilter {
        profile: "default".to_owned(),
        name: "nowhere".to_owned(),
    };
    assert_eq!(
        yaml(&generations, LEAST_LOAD.replace("[healthy]", "[nowhere]")),
        Err(SpecRejected::Invalid(unknown_filter))
    );
    match yaml(&generations, format!("{LEAST_LOAD}colour: blue\n")) {
        Err(SpecRejected::Unparsed {
            format: "yaml",
            message,
            ..
        }) => assert!(message.contains("colour"), "{message}"),
        other => panic!("applied as {other:?}"),
    }
    match generations.apply(b"{ profiles".to_vec(), Format::Json) {
        Err(SpecRejected::Unparsed { format: "json", .. }) => {}
        other => panic!("applied as {other:?}"),
    }
    assert_eq!(standing(&store), running);
}

#[test]
fn a_yaml_document_builds_no_more_than_the_size_bound_may() {
    let refused = |document: String, bound: &str| {
        let (store, generations) = generations();
        let bytes = document.len();
        match yaml(&generations, document) {
            Err(SpecRejected::Unparsed {
                format: "yaml",
                message,
                ..
            }) => assert!(message.contains(bound), "{message}"),
            other => panic!("{bytes} bytes applied as {other:?}"),
        }
        assert_eq!(standing(&store).0, 0);
    };
    let numbers = vec!["1"; 390].join(", ");
    let aliases = vec!["*numbers"; 390].join(", ");
    refused(
        format!("{LEAST_LOAD}x: &numbers [{numbers}]\ny: [{aliases}]\n"),
        PAST_BUILT,
    );
    refused(long_text_under_aliases(8_192, 2_048), PAST_TEXT);
    let nest = format!("{}x{}", "[".repeat(100), "]".repeat(100));
    let aliases = vec!["*nest"; 20_967].join(",");
    let nested = format!("{LEAST_LOAD}zz:\n  a: &nest {nest}\n  b: [{aliases}]\n");
    let bound = usize::try_from(MAX_DOCUMENT_BYTES).expect("the bound fits");
    let at_the_bound = String::from_utf8(padded(&nested, bound)).expect("text");
    refused(at_the_bound, PAST_BUILT);

    let shared = "apiVersion: smg.policy/v1\nprofiles:\n  default: {filter: &names [healthy, not-tried], pick: random}\n  p1: {filter: *names, pick: random}\n  p2: {filter: *names, pick: random}\n";
    let (_store, generations) = generations();
    assert_eq!(
        yaml(&generations, shared),
        Err(SpecRejected::Invalid(SpecError::NoBindings { profiles: 3 }))
    );
}

#[test]
fn a_small_file_that_shares_a_profile_by_alias_runs_as_written_out() {
    const FILTERS: [&str; 5] = [
        "healthy",
        "not-overloaded",
        "has-capacity",
        "has-room",
        "not-tried",
    ];
    let file = |filters: usize, names: usize, bound: bool, aliased: bool| {
        let filters: Vec<&str> = FILTERS.iter().take(filters).copied().collect();
        let body = format!(
            "\n    filter: [{}]\n    score: [least-load, least-requests, fewest-sessions]\n    pick: best\n",
            filters.join(", ")
        );
        let mut text = format!("apiVersion: smg.policy/v1\nprofiles:\n  default: &p{body}");
        for name in 0..names {
            if aliased {
                let _ = writeln!(text, "  tenant-{name:04}: *p");
            } else {
                let _ = write!(text, "  tenant-{name:04}:{body}");
            }
        }
        text.push_str("bindings:\n  - profile: default\n");
        if bound {
            for name in 0..names {
                let _ = writeln!(
                    text,
                    "  - match: {{model: \"tenant-{name:04}/*\"}}\n    profile: tenant-{name:04}"
                );
            }
        }
        text
    };
    for (filters, names, bound, bytes) in [(3, 4, false, 277), (5, 143, true, 11_523)] {
        let shared = file(filters, names, bound, true);
        assert_eq!(shared.len(), bytes);
        for (document, written) in [
            (shared, "by alias"),
            (file(filters, names, bound, false), "written out"),
        ] {
            let (_store, generations) = generations();
            assert_eq!(
                yaml(&generations, document),
                Ok(ApplyOutcome::Generation(1)),
                "{names} names {written}"
            );
        }
    }
}

#[test]
fn a_field_the_reader_refuses_is_named_by_its_path() {
    let (_store, generations) = generations();
    let unparsed = |document: String| match yaml(&generations, document) {
        Err(SpecRejected::Unparsed {
            format: "yaml",
            path,
            message,
        }) => (path, message),
        other => panic!("applied as {other:?}"),
    };
    let (path, message) = unparsed(LEAST_LOAD.replace("    pick: best\n", "    colour: blue\n"));
    assert_eq!(path, "profiles.default.colour");
    assert!(message.contains("colour"), "{message}");
    let (path, _) = unparsed(LEAST_LOAD.replace("pick: best", "pick: 1"));
    assert_eq!(path, "profiles.default.pick");
    assert_eq!(
        yaml(
            &generations,
            LEAST_LOAD.replace("[healthy]", "[\"healthy\"]")
        ),
        Ok(ApplyOutcome::Generation(1))
    );
}

#[test]
fn a_readers_refusal_names_the_field_it_refused() {
    let (_store, generations) = generations();
    let path = |document: &str, format| {
        generations
            .dry_run("", document.as_bytes(), format)
            .expect("no guard")
            .would_run
            .expect_err("refused")
            .field_path()
    };
    let yaml = LEAST_LOAD.replace("pick: best", "pick: [best]");
    assert_eq!(path(&yaml, Format::Yaml), "profiles.default.pick");
    let json = r#"{"apiVersion":"smg.policy/v1","profiles":{"default":{"pick":["best"]}}}"#;
    assert_eq!(path(json, Format::Json), "profiles.default.pick");
    assert_eq!(path("profiles: [", Format::Yaml), "");
    assert_eq!(path("7", Format::Json), "");
    assert_eq!(path("{", Format::Json), "");
    let twice = r#"{"apiVersion":"smg.policy/v1","profiles":{"p":{"pick":"random"},"p":{"pick":"random"}}}"#;
    assert_eq!(path(twice, Format::Json), "");
    let unknown = format!("{LEAST_LOAD}colour: blue\n");
    assert_eq!(path(&unknown, Format::Yaml), "colour");
    assert_eq!(path("profiles: {}\n", Format::Yaml), "apiVersion");
    let unknown = r#"{"apiVersion":"smg.policy/v1","profiles":{},"colour":1}"#;
    assert_eq!(path(unknown, Format::Json), "colour");
    let missing = r#"{"apiVersion":"smg.policy/v1"}"#;
    assert_eq!(path(missing, Format::Json), "profiles");
    let nested = r#"{"apiVersion":"smg.policy/v1","profiles":{"p":{}}}"#;
    assert_eq!(path(nested, Format::Json), "profiles.p.pick");
}

#[derive(Debug)]
struct Kept;

impl crate::stages::Lifecycle for Kept {
    fn needs_lifecycle(&self) -> bool {
        true
    }
}

impl crate::engine::Scorer for Kept {
    fn name(&self) -> &'static str {
        "kept"
    }

    fn score(
        &self,
        _: &RequestFacts<'_>,
        _: &[Candidate],
        _: &[u32],
        out: &mut [f32],
    ) -> crate::engine::TieBand {
        out.fill(1.0);
        crate::engine::TieBand::NORMALIZED
    }
}

#[test]
fn a_dry_run_answers_by_the_hosts_catalog_as_an_apply_does() {
    let mut stages = StageRegistry::builtin();
    stages
        .scorer("kept", || Box::new(Kept))
        .expect("a free name");
    let store = Arc::new(MemoryStore::new());
    let on_file = Arc::new(stages);
    let generations = DocumentManager::new(store, on_file, Vec::new());
    let canary: &[u8] = b"apiVersion: smg.policy/v1\ntenants: {acme: {}}\nprofiles:\n  \
        p:\n    pick: random\n  q:\n    pick: random\nbindings:\n  \
        - profile: p\n    canary:\n      profile: q\n      tenants: [acme]\n";
    let refused = generations
        .dry_run("", canary, Format::Yaml)
        .expect("no guard")
        .would_run
        .expect_err("refused");
    assert_eq!(
        refused.field_path(),
        "bindings[0].canary.tenants",
        "{refused}"
    );
    assert_eq!(yaml(&generations, canary), Err(refused));
    let kept: &[u8] =
        b"apiVersion: smg.policy/v1\nprofiles:\n  default:\n    score: [kept]\n    pick: best\n";
    let would = generations
        .dry_run("", kept, Format::Yaml)
        .expect("no guard")
        .would_run;
    let number = would
        .map(|(number, _)| number)
        .expect("every host makes the calls");
    assert_eq!(
        yaml(&generations, kept),
        Ok(ApplyOutcome::Generation(number))
    );
}

#[test]
fn a_hosts_judge_refuses_at_an_apply_and_at_a_dry_run_in_its_words() {
    fn refusal() -> SpecError {
        SpecError::BadField {
            path: "profiles.default.pick".to_owned(),
            value: "random".to_owned(),
            reason: "a picker this host runs",
        }
    }
    let judge = |document: &PolicySpec| {
        let mut profiles = document.profiles.values();
        if profiles.any(|profile| profile.pick == "random".into()) {
            return Err(refusal());
        }
        Ok(())
    };
    let store = Arc::new(MemoryStore::new());
    let judged = Arc::new(StageRegistry::builtin().judged_by(judge));
    let generations = DocumentManager::new(Arc::clone(&store), judged, Vec::new());
    assert_eq!(
        yaml(&generations, LEAST_LOAD),
        Ok(ApplyOutcome::Generation(1))
    );
    let running = standing(&store);

    let refused = SpecRejected::Invalid(refusal());
    assert_eq!(yaml(&generations, RANDOM), Err(refused));
    assert_eq!(generations.apply_counts(), applied(1, 1));
    let dry = generations.dry_run("", RANDOM.as_bytes(), Format::Yaml);
    let refused = Some(SpecRejected::Invalid(refusal()));
    assert_eq!(dry.expect("no guard").would_run.err(), refused);
    assert_eq!(generations.apply_counts(), applied(1, 1));
    assert_eq!(standing(&store), running);
}

#[test]
fn a_dry_run_refuses_what_an_apply_would_by_the_same_name() {
    let (_store, generations) = generations();
    assert_eq!(
        yaml(&generations, with_line(LEAST_LOAD, 5)),
        Ok(ApplyOutcome::Generation(5))
    );
    let over = usize::try_from(MAX_DOCUMENT_BYTES).expect("the bound fits") + 1;
    let rows = [
        (with_line(RANDOM, 5), "generation"),
        (with_line(RANDOM, 3), "generation"),
        (
            LEAST_LOAD.replace("[healthy]", "[nowhere]").into_bytes(),
            "profiles.default.filter",
        ),
        (b"profiles: [".to_vec(), ""),
        (vec![b'#'; over], ""),
    ];
    for (document, path) in rows {
        let before = generations.apply_counts();
        let refused = generations
            .dry_run("", &document, Format::Yaml)
            .expect("no guard")
            .would_run
            .expect_err("refused");
        assert_eq!(refused.field_path(), path, "{refused}");
        assert_eq!(
            generations.apply_counts(),
            before,
            "a dry run counts nothing"
        );
        assert_eq!(yaml(&generations, document), Err(refused));
        assert_eq!(generations.apply_counts(), applied(1, before.rejected + 1));
    }
    let before = generations.apply_counts();
    let lower = generations
        .dry_run("", &with_line(RANDOM, 3), Format::Yaml)
        .expect("no guard");
    let stale = StaleGeneration {
        standing: 5,
        offered: 3,
    };
    assert_eq!(lower.would_run, Err(SpecRejected::Stale(stale)));
    assert!(lower.needs.is_none(), "a refused document carries no diff");
    assert_eq!(
        generations.apply_counts(),
        before,
        "a dry run counts nothing"
    );
}

#[test]
fn a_document_over_the_bound_is_refused_by_its_size() {
    let (store, generations) = generations();
    let over = usize::try_from(MAX_DOCUMENT_BYTES).expect("the bound fits") + 1;
    let refused = generations.apply(vec![b'{'; over], Format::Json);
    assert_eq!(refused, Err(SpecRejected::TooLarge(MAX_DOCUMENT_BYTES + 1)));
    assert_eq!(
        refused.expect_err("refused").to_string(),
        "the document is 131073 bytes; at most 131072",
        "128 KiB and a byte"
    );
    assert_eq!(standing(&store), (0, None));
    assert!(!generations.bound());

    let bound = over - 1;
    assert_eq!(
        generations.apply(padded(LEAST_LOAD, bound), Format::Yaml),
        Ok(ApplyOutcome::Generation(1))
    );
}

#[test]
fn applies_from_several_threads_each_mint_a_number_of_their_own() {
    const WRITERS: u64 = 8;
    let (store, generations) = generations();
    let mut minted: Vec<u64> = thread::scope(|scope| {
        let writers: Vec<_> = (0..WRITERS)
            .map(|writer| {
                let generations = &generations;
                scope.spawn(move || {
                    let document = LEAST_LOAD.replace("default", &format!("profile-{writer}"));
                    match yaml(generations, document) {
                        Ok(ApplyOutcome::Generation(generation)) => generation,
                        other => panic!("writer {writer}: {other:?}"),
                    }
                })
            })
            .collect();
        writers
            .into_iter()
            .map(|writer| writer.join().expect("a writer"))
            .collect()
    });
    minted.sort_unstable();
    assert_eq!(minted, (1..=WRITERS).collect::<Vec<_>>());
    assert_eq!(standing(&store).0, WRITERS);
}

#[test]
fn an_enforce_with_no_store_bound_is_refused_and_nothing_applied() {
    let (store, generations) = generations();
    assert!(!generations.writable() && !generations.bound());
    let refused = enforce(&generations, LEAST_LOAD).expect_err("no store");
    assert_eq!(
        refused,
        SpecRejected::Unpersisted("no spec store is bound".to_owned())
    );
    assert_eq!(standing(&store), (0, None));
    assert_eq!(generations.apply_counts(), applied(0, 1));
}

#[test]
fn publication_runs_once_for_a_change_and_skips_the_standing_document() {
    use std::cell::Cell;

    let (store, door) = generations();
    let calls = Cell::new(0);
    let apply = || {
        door.apply_where(
            LEAST_LOAD.into(),
            Format::Yaml,
            |_| None,
            |published, spec| {
                calls.set(calls.get() + 1);
                assert!(std::ptr::eq(published, store.as_ref()));
                assert_eq!(spec.generation(), 1);
                published.apply(spec).map(|()| true)
            },
        )
    };
    assert_eq!(apply(), Ok(ApplyOutcome::Generation(1)));
    assert_eq!(apply(), Ok(ApplyOutcome::Unchanged(1)));
    assert_eq!(calls.get(), 1);
}

#[test]
fn a_publication_that_waits_keeps_the_document_counts_and_log_as_they_were() {
    let (store, door) = generations();
    yaml(&door, LEAST_LOAD).expect("the first document runs");
    let stood = door.document(0).expect("the standing document");
    let logs = CapturedLogs::start();

    let waited = door.apply_where(
        RANDOM.into(),
        Format::Yaml,
        |_| None,
        |_, spec| {
            assert_eq!(spec.generation(), 2);
            Ok(false)
        },
    );
    assert_eq!(waited, Ok(ApplyOutcome::Waits(1)));
    assert_eq!(standing(&store), (1, Some(stood.digest)));
    assert_eq!(door.document(0), Ok(stood));
    assert_eq!(door.apply_counts(), applied(1, 0));
    assert_eq!(logs.text(), "");
}

#[test]
fn an_applys_two_notices_run_under_the_doors_locks_in_their_order() {
    use std::cell::{Cell, RefCell};

    let (store, door) = generations();
    let admissions = Cell::new(0);
    let lands = Cell::new(true);
    let told = RefCell::new(Vec::new());
    // A standing notice also records the number it was handed (the published one), and whether
    // the digest it was handed is the store's.
    let found = |notice, handed: Option<(u64, Digest)>| {
        let locks = (
            door.applying.try_lock().is_none(),
            door.held.try_lock().is_none(),
        );
        let (number, stands) = standing(&store);
        let handed = handed.map(|(handed, digest)| (handed, Some(digest) == stands));
        told.borrow_mut()
            .push((notice, locks, admissions.get(), number, handed));
    };
    let apply = |document: &str, waits: u32| {
        admissions.set(0);
        door.apply_notifying(
            document.into(),
            Format::Yaml,
            |number| {
                admissions.set(admissions.get() + 1);
                (admissions.get() == waits).then_some(ApplyOutcome::Waits(number))
            },
            |published, spec| {
                if lands.get() {
                    publish_local(published, spec)
                } else {
                    Ok(false)
                }
            },
            |passed| found(if passed.is_ok() { "pass" } else { "no pass" }, None),
            |number, digest| found("standing", Some((number, digest))),
        )
    };

    assert_eq!(apply(LEAST_LOAD, 0), Ok(ApplyOutcome::Generation(1)));
    let first = [
        ("pass", (true, false), 1, 0, None),
        ("standing", (true, true), 2, 1, Some((1, true))),
    ];
    assert_eq!(told.take(), first);
    assert_eq!(apply(LEAST_LOAD, 0), Ok(ApplyOutcome::Unchanged(1)));
    let again = [
        ("pass", (true, false), 1, 1, None),
        ("standing", (true, true), 2, 1, Some((1, true))),
    ];
    assert_eq!(told.take(), again);

    assert!(apply("{ no policy", 0).is_err());
    assert_eq!(told.take(), [("no pass", (true, false), 1, 1, None)]);
    assert_eq!(apply(RANDOM, 1), Ok(ApplyOutcome::Waits(1)));
    assert!(told.take().is_empty(), "the first check answered");
    assert_eq!(apply(RANDOM, 2), Ok(ApplyOutcome::Waits(1)));
    assert_eq!(told.take(), [("pass", (true, false), 1, 1, None)]);
    lands.set(false);
    assert_eq!(apply(RANDOM, 0), Ok(ApplyOutcome::Waits(1)));
    assert_eq!(told.take(), [("pass", (true, false), 1, 1, None)]);
    assert_eq!(
        standing(&store).0,
        1,
        "none of the last three applies entered"
    );
    assert!(
        door.applying.try_lock().is_some(),
        "the apply lock is let go"
    );
}

#[cfg(feature = "controller")]
#[test]
fn a_followed_generations_entry_tells_its_number_under_both_locks() {
    use std::cell::RefCell;

    let (store, door) = generations();
    let turn = door.follower_turn();
    let checked = door.pass((0, None), RANDOM.as_bytes(), Format::Yaml, Line::Record(3));
    let Checked { digest, next, .. } = checked.expect("the document passes");
    let kept = Held {
        generation: 3,
        digest,
        document: RANDOM.into(),
        format: Format::Yaml,
        applied: SystemTime::now(),
        audit: None,
    };
    let told = RefCell::new(Vec::new());
    let entered = turn.enter(None, next.expect("above none"), kept, |number, stands| {
        let locks = (
            door.applying.try_lock().is_none(),
            door.held.try_lock().is_none(),
        );
        let seen = (number, stands == digest, locks, standing(&store).0);
        told.borrow_mut().push(seen);
    });
    entered.expect("a number above the standing one enters");
    assert_eq!(told.take(), [(3, true, (true, true), 3)]);
    assert!(door.applying.try_lock().is_some(), "the turn is over");
    assert_eq!(door.document(0).expect("held").document, RANDOM.as_bytes());
}

#[test]
fn the_same_document_is_refused_only_by_a_host_that_denies_its_header() {
    let document = format!("{LEAST_LOAD}view:\n  headers: [x-private]\n");
    let make = |denied_headers| {
        DocumentManager::new(Arc::new(MemoryStore::new()), stock(), denied_headers)
    };
    let denied = make(vec!["x-private".to_owned()]);
    let refused = denied
        .dry_run("", document.as_bytes(), Format::Yaml)
        .expect("no guard")
        .would_run
        .expect_err("the host denies the header");
    assert!(matches!(refused, SpecRejected::Invalid(_)), "{refused}");
    assert!(refused.to_string().contains("x-private"), "{refused}");
    assert_eq!(yaml(&denied, document.as_str()), Err(refused));
    assert_eq!(denied.standing(), (0, None));
    assert_eq!(
        yaml(&make(Vec::new()), document),
        Ok(ApplyOutcome::Generation(1))
    );
}

#[test]
fn a_dry_run_against_a_handed_generation_answers_as_a_door_with_no_spec_store() {
    let store = Arc::new(MemoryStore::new());
    let stages = stock();
    let door = DocumentManager::new(
        Arc::clone(&store),
        Arc::clone(&stages),
        vec!["x-private".to_owned()],
    );
    assert_eq!(
        yaml(&door, with_line(LEAST_LOAD, 5)),
        Ok(ApplyOutcome::Generation(5))
    );
    let world = store.snapshot();
    let standing = world.spec();
    let digest = standing.digest().expect("a document stands").to_string();
    let another = format!("sha256:{}", "0".repeat(64));
    let handed = |expected: &str, document: &[u8]| {
        let denied = ["x-private"];
        dry_run_against(standing, &stages, &denied, expected, document, Format::Yaml)
    };
    let over = usize::try_from(MAX_DOCUMENT_BYTES).expect("the bound fits") + 1;
    let documents = [
        LEAST_LOAD.as_bytes().to_vec(),
        with_line(LEAST_LOAD, 5),
        RANDOM.as_bytes().to_vec(),
        with_line(RANDOM, 5),
        with_line(RANDOM, 3),
        with_line(RANDOM, 9),
        LEAST_LOAD.replace("[healthy]", "[nowhere]").into_bytes(),
        format!("{RANDOM}view:\n  headers: [x-private]\n").into_bytes(),
        b"profiles: [".to_vec(),
        vec![b'#'; over],
    ];
    for document in &documents {
        for expected in ["", digest.as_str(), another.as_str()] {
            let by_door = door.dry_run(expected, document, Format::Yaml);
            assert_eq!(
                format!("{:?}", handed(expected, document)),
                format!("{by_door:?}"),
                "guard {expected:?}"
            );
        }
    }

    let again = handed(&digest, LEAST_LOAD.as_bytes()).expect("the standing digest");
    assert_eq!(again.would_run.map(|(number, _)| number), Ok(5));
    let next = handed("", RANDOM.as_bytes()).expect("no guard");
    assert_eq!(next.would_run.map(|(number, _)| number), Ok(6));
    assert!(
        next.needs.is_some(),
        "a document that would run tells its needs"
    );
    let claimed = handed("", &with_line(RANDOM, 9)).expect("no guard");
    assert_eq!(claimed.would_run.map(|(number, _)| number), Ok(9));
    let guarded = handed(&another, RANDOM.as_bytes());
    assert!(matches!(guarded, Err(EnforceRefused::Guarded(5, Some(_)))));
    assert_eq!(
        door.apply_counts(),
        applied(1, 0),
        "a dry run counts nothing"
    );
}

fn refused_json_of(bytes: usize) -> Vec<u8> {
    let mut text = String::from(
        r#"{"apiVersion":"smg.policy/v1","profiles":{"default":{"pick":"random"}},"bindings":["#,
    );
    let last = r#"{"match":{"model":"last"},"profile":["default"]}]}"#;
    let mut bindings = 0;
    while text.len() + 64 + last.len() < bytes {
        let _ = write!(
            text,
            r#"{{"match":{{"model":"tenant-{bindings:06}/model"}},"profile":"default"}},"#
        );
        bindings += 1;
    }
    text.push_str(last);
    text.into_bytes()
}

#[test]
#[ignore = "a measurement for the Numbers table, run by name"]
fn an_applys_time_by_the_documents_size() {
    const ROUNDS: usize = 15;
    let bound = usize::try_from(MAX_DOCUMENT_BYTES).expect("the bound fits");
    let mut out = std::io::stdout().lock();
    for size in [2 << 10, 64 << 10, bound - 128] {
        let (document, bindings) = document_of(size);
        let mut micros = Vec::with_capacity(ROUNDS);
        for _ in 0..ROUNDS {
            let (_store, generations) = generations();
            let document = document.clone();
            let began = Instant::now();
            let applied = yaml(&generations, document);
            micros.push(began.elapsed().as_micros());
            assert_eq!(applied, Ok(ApplyOutcome::Generation(1)));
        }
        micros.sort_unstable();
        writeln!(
            out,
            "APPLY bytes={} bindings={bindings} rounds={ROUNDS} median_us={} worst_us={}",
            document.len(),
            micros[ROUNDS / 2],
            micros[ROUNDS - 1]
        )
        .expect("stdout");
    }
    for (text, aliases) in [(2_048, 512), (8_192, 2_048), (65_536, 16_000)] {
        let document = long_text_under_aliases(text, aliases);
        let mut micros = Vec::with_capacity(ROUNDS);
        for _ in 0..ROUNDS {
            let (_store, generations) = generations();
            let document = document.clone();
            let began = Instant::now();
            let refused = yaml(&generations, document);
            micros.push(began.elapsed().as_micros());
            assert!(
                matches!(refused, Err(SpecRejected::Unparsed { .. })),
                "{refused:?}"
            );
        }
        micros.sort_unstable();
        writeln!(
            out,
            "REFUSED bytes={} text={text} aliases={aliases} rounds={ROUNDS} median_us={} worst_us={}",
            document.len(),
            micros[ROUNDS / 2],
            micros[ROUNDS - 1]
        )
        .expect("stdout");
    }
    for size in [2 << 10, 64 << 10, bound - 128] {
        let document = refused_json_of(size);
        let mut micros = Vec::with_capacity(ROUNDS);
        for _ in 0..ROUNDS {
            let (_store, generations) = generations();
            let document = document.clone();
            let began = Instant::now();
            let refused = generations.apply(document, Format::Json);
            micros.push(began.elapsed().as_micros());
            assert!(
                matches!(refused, Err(SpecRejected::Unparsed { format: "json", .. })),
                "{refused:?}"
            );
        }
        micros.sort_unstable();
        writeln!(
            out,
            "REFUSED_JSON bytes={} rounds={ROUNDS} median_us={} worst_us={}",
            document.len(),
            micros[ROUNDS / 2],
            micros[ROUNDS - 1]
        )
        .expect("stdout");
    }
    #[cfg(target_os = "linux")]
    {
        let (document, names) = search::heaviest_file();
        let mut micros = Vec::with_capacity(ROUNDS);
        for _ in 0..ROUNDS {
            let (_store, generations) = generations();
            let document = document.clone();
            let began = Instant::now();
            let refused = yaml(&generations, document);
            micros.push(began.elapsed().as_micros());
            assert!(
                matches!(refused, Err(SpecRejected::Invalid(_))),
                "{refused:?}"
            );
        }
        micros.sort_unstable();
        writeln!(
            out,
            "HEAVIEST bytes={} names={names} rounds={ROUNDS} median_us={} worst_us={}",
            document.len(),
            micros[ROUNDS / 2],
            micros[ROUNDS - 1]
        )
        .expect("stdout");
    }
}

#[test]
#[ignore = "a measurement for the Numbers table, run by name"]
fn an_enforces_time_by_the_documents_size() {
    const ROUNDS: usize = 15;
    let bound = usize::try_from(MAX_DOCUMENT_BYTES).expect("the bound fits");
    let mut out = std::io::stdout().lock();
    for size in [2 << 10, 64 << 10, bound - 128] {
        let (document, bindings) = document_of(size);
        let mut micros = Vec::with_capacity(ROUNDS);
        for _ in 0..ROUNDS {
            // The store sits in the temp directory: point TMPDIR at a disk for a row that syncs.
            let (_dir, _store, generations) = stored();
            let document = document.clone();
            let began = Instant::now();
            let ran = enforce(&generations, document);
            micros.push(began.elapsed().as_micros());
            assert_eq!(ran.map(|(number, _)| number), Ok(1));
        }
        micros.sort_unstable();
        writeln!(
            out,
            "ENFORCE bytes={} bindings={bindings} rounds={ROUNDS} median_us={} worst_us={}",
            document.len(),
            micros[ROUNDS / 2],
            micros[ROUNDS - 1]
        )
        .expect("stdout");
    }
}

#[cfg(feature = "controller")]
#[test]
fn a_panicking_on_standing_hook_still_drains_built_new_keepers() {
    use crate::{
        engine::{Scorer, TieBand},
        stages::Lifecycle,
        tracking::lease::Membership,
    };

    #[derive(Debug)]
    struct WatchingKeeper {
        snapshot_seen: Arc<AtomicBool>,
        unlocked_on_drain: Arc<AtomicBool>,
        prepare_lock: Arc<Mutex<()>>,
    }

    impl Lifecycle for WatchingKeeper {
        fn keeps_loads(&self) -> bool {
            true
        }

        fn on_membership(&self, change: &Membership<'_>) {
            if matches!(change, Membership::Snapshot(_)) {
                self.unlocked_on_drain
                    .store(self.prepare_lock.try_lock().is_some(), Ordering::Release);
                self.snapshot_seen.store(true, Ordering::Release);
            }
        }
    }

    impl Scorer for WatchingKeeper {
        fn name(&self) -> &'static str {
            "watching-keeper"
        }

        fn score(
            &self,
            _: &RequestFacts<'_>,
            _: &[Candidate],
            _: &[u32],
            out: &mut [f32],
        ) -> TieBand {
            out.fill(0.0);
            TieBand::NORMALIZED
        }
    }

    let snapshot_seen = Arc::new(AtomicBool::new(false));
    let unlocked_on_drain = Arc::new(AtomicBool::new(false));
    let prepare_lock = Arc::new(Mutex::new(()));
    let mut catalog = StageRegistry::builtin();
    let seen_ref = Arc::clone(&snapshot_seen);
    let unlocked_ref = Arc::clone(&unlocked_on_drain);
    let lock_ref = Arc::clone(&prepare_lock);
    catalog
        .scorer("watching-keeper", move || {
            Box::new(WatchingKeeper {
                snapshot_seen: Arc::clone(&seen_ref),
                unlocked_on_drain: Arc::clone(&unlocked_ref),
                prepare_lock: Arc::clone(&lock_ref),
            })
        })
        .expect("free scorer name");

    let store = Arc::new(MemoryStore::new());
    let prep_lock = Arc::clone(&prepare_lock);
    let door = DocumentManager::new(Arc::clone(&store), Arc::new(catalog), Vec::new()).preparing(
        Box::new(move |_, _, commit| {
            let _guard = prep_lock.lock();
            commit()
        }),
    );

    let document = br#"{
        "apiVersion": "smg.policy/v1",
        "generation": 1,
        "profiles": { "p": { "score": ["watching-keeper"], "pick": "best" } },
        "bindings": [{ "profile": "p" }]
    }"#;

    let caught = panic::catch_unwind(AssertUnwindSafe(|| {
        door.apply_notifying(
            document.to_vec(),
            Format::Json,
            |_| None,
            |published, spec| published.apply_admitted_deferred(spec, || true),
            |_| {},
            |_, _| panic!("on_standing hook panic"),
        )
    }));
    assert!(caught.is_err(), "on_standing panic must unwind");
    assert_eq!(
        store.with_snapshot(|world| world.spec().generation()),
        1,
        "generation stays in force after on_standing panics"
    );
    assert!(
        snapshot_seen.load(Ordering::Acquire),
        "BuiltNew keeper must receive Membership::Snapshot even when on_standing panics"
    );
    assert_eq!(
        *store.generations().borrow(),
        1,
        "generations watch must advance after on_standing panics so tell_keepers does not stall"
    );
    assert!(
        unlocked_on_drain.load(Ordering::Acquire),
        "preparing lock must be released before draining keepers during unwind"
    );
}

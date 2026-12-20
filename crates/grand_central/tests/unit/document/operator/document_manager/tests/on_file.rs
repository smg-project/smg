//! Binding looks for the newest valid generation. A storage fault halts that search.

#[cfg(unix)]
use std::os::unix::fs::symlink;
use std::{collections::BTreeSet, sync::mpsc};

use super::*;
use crate::document::operator::spec_store::{
    tests::{name_of, names},
    LINK_NOT_FOLLOWED, NOT_A_FILE, RETAINED,
};

const UNKNOWN_FILTER: &str =
    "apiVersion: smg.policy/v1\nprofiles:\n  default:\n    filter: [nowhere]\n    pick: random\n";

fn roll_back(generations: &DocumentManager, wanted: u64) -> Result<(u64, Digest), SpecRejected> {
    generations.roll_back(wanted).expect("on file").ran
}

fn bind_beside(generations: &DocumentManager, dir: &Path) {
    let opened = SpecStore::open_beside(dir.to_owned()).expect("the directory opens");
    generations
        .bind_store(opened, || false)
        .expect("the store binds");
}

/// The guard names the standing digest the caller read.
#[test]
fn an_enforce_is_refused_where_another_apply_landed_first() {
    let (dir, store, generations) = stored();
    let (_, first) = enforce(&generations, LEAST_LOAD).expect("it runs");
    let read = first.to_string();
    let second = generations
        .enforce(&read, RANDOM.into(), Format::Yaml)
        .expect("the digest stands");
    let (number, digest) = second.ran.expect("it runs");
    assert_eq!(number, 2);

    let late = generations.enforce(&read, bound_to(1).into(), Format::Yaml);
    assert!(
        matches!(late, Err(EnforceRefused::Guarded(2, Some(stands))) if stands == digest),
        "{late:?}"
    );
    assert_eq!(standing(&store), (2, Some(digest)));
    assert_eq!(names(dir.path()).len(), 2);

    // Before any generation no digest stands, so a guard names none.
    let (_dir, _store, empty) = stored();
    let guarded = empty.enforce(&read, LEAST_LOAD.into(), Format::Yaml);
    assert!(
        matches!(guarded, Err(EnforceRefused::Guarded(0, None))),
        "{guarded:?}"
    );
}

/// With a store, a new spec's nonzero claim must be the next number, even in a dry run.
#[test]
fn a_line_is_a_claim_of_the_next_number_under_a_store() {
    let (dir, store, generations) = stored();
    let ran = |document| enforce(&generations, document).map(|(number, _)| number);
    assert_eq!(ran(with_line(LEAST_LOAD, 1)), Ok(1));
    assert_eq!(ran(with_line(RANDOM, 2)), Ok(2));
    let stands = standing(&store).1.expect("a digest");

    for line in [1, 4, 9] {
        let refused = enforce(&generations, with_line(LEAST_LOAD, line)).expect_err("a line");
        let another = SpecRejected::NotTheNext {
            offered: line,
            standing: 2,
            next: 3,
        };
        assert_eq!(refused, another);
        assert_eq!(refused.field_path(), "generation");
        assert_eq!(
            refused.to_string(),
            format!("generation {line}: an apply writes generation 3, and the standing generation is 2; write that number, or none")
        );
    }
    let changed = enforce(&generations, with_line(LEAST_LOAD, 2)).expect_err("its line");
    assert!(
        matches!(changed, SpecRejected::ChangedUnderItsLine { generation: 2, standing, .. } if standing == stands),
        "{changed:?}"
    );
    assert_eq!(names(dir.path()).len(), 2);
    assert_eq!(standing(&store), (2, Some(stands)));
    assert_eq!(generations.apply_counts(), applied(2, 4));

    let dry = |line| {
        generations
            .dry_run("", &with_line(LEAST_LOAD, line), Format::Yaml)
            .expect("no guard")
            .would_run
            .map(|(number, _)| number)
    };
    let another = SpecRejected::NotTheNext {
        offered: 9,
        standing: 2,
        next: 3,
    };
    assert_eq!((dry(9), dry(3)), (Err(another), Ok(3)));
}

#[test]
fn a_document_that_does_not_run_is_refused_with_nothing_on_file() {
    let (dir, store, generations) = stored();
    let (_, stands) = enforce(&generations, LEAST_LOAD).expect("it runs");

    let refused = enforce(&generations, UNKNOWN_FILTER).expect_err("no such filter");
    assert!(
        matches!(
            refused,
            SpecRejected::Invalid(SpecError::UnknownFilter { .. })
        ),
        "{refused:?}"
    );
    let unread = enforce(&generations, "apiVersion: [").expect_err("no document");
    assert!(
        matches!(unread, SpecRejected::Unparsed { .. }),
        "{unread:?}"
    );

    assert_eq!(names(dir.path()), BTreeSet::from([name_of(1, "yaml")]));
    assert_eq!(standing(&store), (1, Some(stands)));
    assert_eq!(generations.apply_counts(), applied(1, 2));
}

#[test]
fn a_start_runs_the_newest_generation_on_file_under_its_number() {
    let (dir, _store, before) = stored();
    for document in [LEAST_LOAD, RANDOM, LEAST_LOAD] {
        enforce(&before, document).expect("it runs");
    }
    let (_, stood) = before.standing();
    drop(before);

    let (store, after) = generations();
    bind(&after, dir.path());
    assert_eq!(standing(&store), (3, stood));
    let read = after.document(0).expect("the standing document");
    assert_eq!(
        (read.generation, read.document.as_slice()),
        (3, LEAST_LOAD.as_bytes())
    );
    assert_eq!(after.apply_counts(), applied(1, 0));
    assert_eq!(enforce(&after, RANDOM).map(|(number, _)| number), Ok(4));
}

/// Matching digests skip the apply at the same number, but binding adopts a higher file number.
#[test]
fn a_start_takes_the_files_number_for_a_document_the_store_runs_under_a_lower_one() {
    let dir = tempfile::tempdir().expect("a temp dir");
    std::fs::write(dir.path().join(name_of(2, "yaml")), LEAST_LOAD).expect("the file");
    let (store, first) = generations();
    assert_eq!(yaml(&first, LEAST_LOAD), Ok(ApplyOutcome::Generation(1)));
    let (_, runs) = standing(&store);

    let bound = DocumentManager::new(Arc::clone(&store), stock(), Vec::new());
    bind(&bound, dir.path());
    assert_eq!(standing(&store), (2, runs));
    assert_eq!(enforce(&bound, RANDOM).map(|(number, _)| number), Ok(3));

    let same = tempfile::tempdir().expect("a temp dir");
    std::fs::write(same.path().join(name_of(3, "yaml")), RANDOM).expect("the file");
    let again = DocumentManager::new(Arc::clone(&store), stock(), Vec::new());
    bind(&again, same.path());
    assert_eq!(standing(&store).0, 3);
    assert_eq!(again.apply_counts(), applied(0, 0));
}

/// The binding lock keeps the dry run's generation and source rule on the same side of a bind.
#[test]
fn a_dry_run_reads_on_one_side_of_a_bind() {
    let dir = tempfile::tempdir().expect("a temp dir");
    std::fs::write(dir.path().join(name_of(4, "yaml")), LEAST_LOAD).expect("the file");
    let (store, generations) = generations();
    let opened = SpecStore::open(dir.path().to_owned()).expect("the directory opens");
    let next = with_line(RANDOM, 5);
    let (answer, answered) = mpsc::channel();
    thread::scope(|scope| {
        let side = generations.binding.lock();
        let (generations, next) = (&generations, &next);
        scope.spawn(move || {
            generations
                .bind_store(opened, || false)
                .expect("the store binds");
        });
        scope.spawn(move || {
            let _ = answer.send(generations.dry_run("", next, Format::Yaml));
        });
        let waited = answered.recv_timeout(Duration::from_millis(100));
        assert!(waited.is_err(), "the dry run waits");
        assert_eq!(standing(&store).0, 0, "the bind waits");
        drop(side);
    });
    let dry = answered.recv().expect("an answer").expect("no guard");
    // Line 5 passes on either side: as a claim before the bind, as the next number after it.
    assert_eq!(dry.would_run.map(|(number, _)| number), Ok(5));
}

#[test]
fn a_generation_on_file_runs_under_its_names_number_whatever_its_line() {
    let dir = tempfile::tempdir().expect("a temp dir");
    let lined = with_line(LEAST_LOAD, 2);
    std::fs::write(dir.path().join(name_of(7, "yaml")), lined).expect("the file");
    let (store, generations) = generations();
    bind(&generations, dir.path());
    assert_eq!(standing(&store).0, 7);
}

/// A crash between persistence and publication can leave a complete generation only on disk.
#[test]
fn a_generation_persisted_and_never_entered_runs_at_the_next_start() {
    let dir = tempfile::tempdir().expect("a temp dir");
    let mut on_file = SpecStore::open(dir.path().to_owned()).expect("an empty directory");
    let first = Persisted {
        generation: 1,
        format: Format::Yaml,
    };
    on_file
        .persist(first, LEAST_LOAD.as_bytes())
        .expect("it persists");
    drop(on_file);

    let (store, generations) = generations();
    bind(&generations, dir.path());
    assert_eq!(standing(&store).0, 1);
}

fn on_disk(runs: &[u64], refused: &[u64]) -> tempfile::TempDir {
    let dir = tempfile::tempdir().expect("a temp dir");
    let files = runs.iter().map(|number| (number, LEAST_LOAD));
    for (number, document) in files.chain(refused.iter().map(|number| (number, UNKNOWN_FILTER))) {
        std::fs::write(dir.path().join(name_of(*number, "yaml")), document).expect("the file");
    }
    dir
}

fn bound_logging(dir: &Path) -> (Arc<MemoryStore>, DocumentManager, String) {
    let lines = Logged::default();
    let writer = lines.clone();
    let subscriber = tracing_subscriber::fmt()
        .with_ansi(false)
        .with_writer(move || writer.clone())
        .finish();
    let (store, generations) = generations();
    tracing::subscriber::with_default(subscriber, || bind(&generations, dir));
    let log = String::from_utf8(lines.0.lock().clone()).expect("a log in UTF-8");
    (store, generations, log)
}

/// Keep files rejected above the restored generation. Count and log each once by number and reason.
#[test]
fn a_start_runs_the_newest_generation_that_validates() {
    for refused in [&[5][..], &[5, 6]] {
        let dir = on_disk(&[3, 4], refused);
        let (store, generations, log) = bound_logging(dir.path());
        assert_eq!(standing(&store).0, 4);
        let read = generations.document(0).expect("the standing document");
        assert_eq!(
            (read.generation, read.document.as_slice()),
            (4, LEAST_LOAD.as_bytes())
        );
        let count = u64::try_from(refused.len()).expect("a small count");
        assert_eq!(generations.apply_counts(), applied(1, count));
        for number in refused {
            let told = format!(
                r#"error=generation {number}: profile "default": unknown filter "nowhere""#
            );
            let lines = log.lines().filter(|line| line.contains(&told));
            let lines: Vec<_> = lines.collect();
            let [line] = lines.as_slice() else {
                panic!("one line for generation {number}: {log}")
            };
            assert!(line.contains("WARN"), "{line}");
            assert!(
                line.contains("policy spec rejected: the running generation stays generation=4"),
                "{line}"
            );
        }
        assert_eq!(names(dir.path()).len(), 2 + refused.len());
    }
}

/// Startup rejections reserve their numbers even for a dry run, an explicit claim or an audit.
#[test]
fn a_write_after_refused_generations_is_numbered_above_them() {
    let dir = on_disk(&[4], &[5, 6]);
    let (_, generations, _) = bound_logging(dir.path());
    let dry = generations
        .dry_run("", RANDOM.as_bytes(), Format::Yaml)
        .expect("no guard")
        .would_run
        .map(|(number, _)| number);
    assert_eq!(generations.refused_above_standing(), 2);
    assert_eq!(dry, Ok(7));
    let refused = enforce(&generations, with_line(RANDOM, 5)).expect_err("5 is on file");
    let not_the_next = SpecRejected::NotTheNext {
        offered: 5,
        standing: 4,
        next: 7,
    };
    assert_eq!(refused, not_the_next);
    assert_eq!(
        refused.to_string(),
        "generation 5: an apply writes generation 7, and the standing generation is 4; write that number, or none"
    );
    assert_eq!(
        enforce(&generations, RANDOM).map(|(number, _)| number),
        Ok(7)
    );
    assert_eq!(generations.refused_above_standing(), 0);

    let audited = generations
        .audit("", LEAST_LOAD.into(), Format::Yaml)
        .expect("no guard")
        .ran;
    assert_eq!(audited.map(|(number, _)| number), Ok(8));
    let read = generations.document(0).expect("the standing document");
    let composed = read.format.read(&read.document).expect("a document");
    assert_eq!(composed.generation, 8);
    let kept = [4, 5, 6, 7, 8].map(|number| name_of(number, "yaml"));
    assert_eq!(names(dir.path()), BTreeSet::from(kept));
}

/// Reads of listed files can return unparsed bytes up to the limit. Larger files get a size error.
#[test]
fn a_start_lists_a_refused_generation_this_build_does_not_read() {
    let bound = usize::try_from(MAX_DOCUMENT_BYTES).expect("a small bound");
    let unread = [
        (
            format!("{LEAST_LOAD}surprise: 1\n").into_bytes(),
            "not a policy spec in yaml",
        ),
        (
            b"apiVersion: smg.policy/v1\nprofiles: 3\n".to_vec(),
            "not a policy spec in yaml",
        ),
        (padded(LEAST_LOAD, bound + 1), "bytes; at most"),
    ];
    for (document, why) in unread {
        let dir = on_disk(&[4], &[]);
        std::fs::write(dir.path().join(name_of(5, "yaml")), &document).expect("the file");
        let (store, generations, log) = bound_logging(dir.path());
        assert_eq!(standing(&store).0, 4);
        assert_eq!(generations.apply_counts(), applied(1, 1));
        let told: Vec<_> = log
            .lines()
            .filter(|line| line.contains("policy spec rejected: the running generation stays"))
            .collect();
        let [line] = told.as_slice() else {
            panic!("one line: {log}")
        };
        assert!(
            line.contains("error=generation 5: ") && line.contains(why),
            "{line}"
        );
        assert_eq!(generations.status().expect("a source").retained, [5]);
        #[cfg(feature = "controller")]
        {
            let read = generations.retained(5).expect("listed");
            match (document.len() > bound, read()) {
                (
                    false,
                    Ok(Stored::Unread {
                        generation: 5,
                        document: stored,
                        format: Format::Yaml,
                        ..
                    }),
                ) => assert_eq!(stored, document),
                (true, Err(over)) => {
                    assert!(over.to_string().contains("over the size bound"), "{over}");
                }
                (_, other) => panic!("generation 5 as stored: {other:?}"),
            }
        }
        assert_eq!(
            enforce(&generations, RANDOM).map(|(number, _)| number),
            Ok(6)
        );
    }
}

/// A storage fault on the newest file leaves the rejection count unchanged.
#[cfg(unix)]
#[test]
fn a_newest_generation_whose_file_is_not_read_refuses_the_bind() {
    let outside = tempfile::NamedTempFile::new().expect("a file outside the store");
    std::fs::write(outside.path(), LEAST_LOAD).expect("the file");
    for (linked, why) in [(false, NOT_A_FILE), (true, LINK_NOT_FOLLOWED)] {
        let dir = on_disk(&[4], &[]);
        let newest = dir.path().join(name_of(5, "yaml"));
        if linked {
            symlink(outside.path(), &newest).expect("a link");
        } else {
            std::fs::create_dir(&newest).expect("a directory");
        }
        let (store, generations) = generations();
        let opened = SpecStore::open(dir.path().to_owned()).expect("the directory opens");
        let refused = generations.bind_store(opened, || false);
        let unread = StoreRefused::Rejected {
            generation: 5,
            source: SpecRejected::Unreadable(why.to_owned()),
        };
        assert_eq!(refused, Err(unread));
        assert_eq!(standing(&store), (0, None));
        assert_eq!(generations.apply_counts(), applied(0, 0));
    }
}

/// Even after skipping newer files, reject an older generation or a new spec at the running number.
#[test]
fn after_a_bind_the_standing_generation_is_the_file_it_applied() {
    for runs in [0, 3, 4, 6] {
        for matches in [true, false] {
            for refused in [false, true] {
                let case = format!("runs {runs}, matches {matches}, refused {refused}");
                let file = if matches { RANDOM } else { LEAST_LOAD };
                let dir = on_disk(&[], if refused { &[5] } else { &[] });
                std::fs::write(dir.path().join(name_of(4, "yaml")), file).expect("the file");
                let (store, before) = generations();
                if runs > 0 {
                    yaml(&before, with_line(RANDOM, runs)).expect("it runs");
                }
                let door = DocumentManager::new(Arc::clone(&store), stock(), Vec::new());
                let opened = SpecStore::open(dir.path().to_owned()).expect("the directory opens");
                let bound = door.bind_store(opened, || false);
                if runs < 4 || (runs == 4 && matches) {
                    assert_eq!(bound, Ok(()), "{case}");
                    let current = door.document(0).expect(&case);
                    assert_eq!(current.generation, 4, "{case}");
                    assert_eq!(current.document, file.as_bytes(), "{case}");
                    assert_eq!(standing(&store), (4, Some(current.digest)), "{case}");
                    let status = door.status().expect("a source");
                    assert_eq!(
                        (status.generation, status.digest),
                        (4, Some(current.digest)),
                        "{case}"
                    );
                } else {
                    let stale = StaleGeneration {
                        standing: runs,
                        offered: 4,
                    };
                    let halted = StoreRefused::Rejected {
                        generation: 4,
                        source: SpecRejected::Stale(stale),
                    };
                    assert_eq!(bound, Err(halted), "{case}");
                    assert_eq!(standing(&store).0, runs, "{case}");
                }
            }
        }
    }
}

/// Reapplying the standing spec without a generation number needs no free number.
#[test]
fn a_write_above_a_refused_last_number_is_refused_as_its_dry_run_is() {
    let dir = on_disk(&[4], &[u64::MAX]);
    std::fs::write(dir.path().join(name_of(3, "yaml")), RANDOM).expect("the file");
    let (_, generations, _) = bound_logging(dir.path());
    let on_file = names(dir.path());
    let none_left = || SpecRejected::NoNumberLeft { taken: u64::MAX };
    let dry = generations
        .dry_run("", RANDOM.as_bytes(), Format::Yaml)
        .expect("no guard");
    assert_eq!(dry.would_run, Err(none_left()));
    assert_eq!(enforce(&generations, RANDOM), Err(none_left()));
    assert_eq!(roll_back(&generations, 3), Err(none_left()));
    assert_eq!(
        enforce(&generations, LEAST_LOAD).map(|(number, _)| number),
        Ok(4)
    );
    assert_eq!(names(dir.path()), on_file);
}

/// The audit itself or a higher rejected file can occupy the last number.
#[test]
fn an_audit_again_at_the_last_number_is_no_change() {
    for standing_at_last in [false, true] {
        let dir = on_disk(&[4], &[]);
        let (_, first, _) = bound_logging(dir.path());
        enforce(&first, RANDOM).expect("it runs");
        let audit = |generations: &DocumentManager| {
            generations
                .audit("", LEAST_LOAD.into(), Format::Yaml)
                .expect("no guard")
                .ran
        };
        let (_, composed) = audit(&first).expect("it runs");
        drop(first);
        let last = dir.path().join(name_of(u64::MAX, "yaml"));
        let number = if standing_at_last {
            std::fs::rename(dir.path().join(name_of(6, "yaml")), &last).expect("renamed");
            u64::MAX
        } else {
            std::fs::write(&last, UNKNOWN_FILTER).expect("the file");
            6
        };
        let (store, generations, _) = bound_logging(dir.path());
        assert_eq!(standing(&store), (number, Some(composed)));
        assert_eq!(audit(&generations), Ok((number, composed)));
        let refused = u64::from(!standing_at_last);
        assert_eq!(generations.apply_counts(), applied(1, refused));
    }
}

/// A listing can omit a file whose timestamp became unreadable without clearing its rejection.
#[test]
fn the_refused_count_is_the_starts_until_a_write_runs_above_it() {
    let dir = on_disk(&[4], &[5, 6]);
    let (_, generations, _) = bound_logging(dir.path());
    generations
        .on_file
        .lock()
        .retain(|retained| retained.persisted.generation != 6);
    assert_eq!(generations.refused_above_standing(), 2);
    assert_eq!(
        enforce(&generations, RANDOM).map(|(number, _)| number),
        Ok(7)
    );
    assert_eq!(generations.refused_above_standing(), 0);
}

/// Count startup rejections above the running generation even after a direct store apply.
#[test]
fn the_refused_count_is_the_refused_generations_above_the_running_one() {
    let rows = [(None, 2), (Some(5), 1), (Some(6), 0), (Some(7), 0)];
    for (applied, count) in rows {
        let dir = on_disk(&[4], &[5, 6]);
        let (store, generations, _) = bound_logging(dir.path());
        if let Some(number) = applied {
            let mut document: PolicySpec = serde_yaml::from_str(LEAST_LOAD).expect("a document");
            document.generation = number;
            store
                .apply(AppliedSpec::validate(&document).expect("a valid document"))
                .expect("above the start");
        }
        assert_eq!(generations.refused_above_standing(), count, "{applied:?}");
    }
}

/// If a nonempty store has only invalid specs, report the newest refusal and bind no source.
#[test]
fn a_store_with_no_generation_that_validates_refuses_the_bind() {
    let dir = on_disk(&[], &[4, 5]);
    let (store, generations) = generations();
    let opened = SpecStore::open(dir.path().to_owned()).expect("the directory opens");

    let refused = generations
        .bind_store(opened, || false)
        .expect_err("it does not run");
    assert!(
        matches!(
            &refused,
            StoreRefused::Rejected {
                generation: 5,
                source: SpecRejected::Invalid(_)
            }
        ),
        "{refused:?}"
    );
    assert!(
        refused.to_string().starts_with("generation 5: "),
        "{refused}"
    );
    assert_eq!(standing(&store), (0, None));
    assert!(!generations.writable() && !generations.bound());
}

/// Rolling back to a still-invalid file counts its validation failure again.
#[test]
fn a_rollback_to_a_generation_a_start_refused_is_refused_with_its_reason() {
    let dir = on_disk(&[4], &[5]);
    let (store, generations, _) = bound_logging(dir.path());
    let status = generations.status().expect("a source");
    assert_eq!((status.generation, status.retained), (4, vec![5]));

    let refused = roll_back(&generations, 5).expect_err("no such filter");
    assert!(matches!(refused, SpecRejected::Invalid(_)), "{refused:?}");
    assert_eq!(standing(&store).0, 4);
    assert_eq!(generations.apply_counts(), applied(1, 2));
    assert_eq!(names(dir.path()).len(), 2);
}

const TAGGED_KEY: &str = "apiVersion: smg.policy/v1\nprofiles:\n  default: {!mine pick: random}\n";
const NO_TAG: &str = "apiVersion: smg.policy/v1\nprofiles:\n  default: {pick: random}\n";

fn start(dir: &Path) -> Result<u64, String> {
    let (store, generations) = generations();
    let opened = SpecStore::open(dir.to_owned()).expect("the directory opens");
    match generations.bind_store(opened, || false) {
        Ok(()) => Ok(standing(&store).0),
        Err(refused) => Err(refused.to_string()),
    }
}

/// The store preserves input bytes, including tags a more permissive parser may ignore.
#[test]
fn a_newest_generation_with_a_local_tag_on_a_key_refuses_the_start() {
    let dir = tempfile::tempdir().expect("a temp dir");
    let mut on_file = SpecStore::open(dir.path().to_owned()).expect("an empty directory");
    let first = Persisted {
        generation: 1,
        format: Format::Yaml,
    };
    on_file
        .persist(first, TAGGED_KEY.as_bytes())
        .expect("it persists");
    drop(on_file);

    let refused = "generation 1: not a policy spec in yaml: profiles.default: the tag `!mine` is none JSON writes: take the tag out at line 3 column 12";
    assert_eq!(start(dir.path()), Err(refused.to_owned()));
}

/// Before upgrading, write the untagged spec at the next number on the build that ignores the tag.
#[test]
fn a_store_with_a_tagged_key_starts_once_the_next_generation_writes_none() {
    let dir = tempfile::tempdir().expect("a temp dir");
    let first = dir.path().join(name_of(1, "yaml"));
    // Bind reads this file once. Restoring the tag simulates a parser that ignored it.
    let before = || {
        std::fs::write(&first, NO_TAG).expect("the file");
        let (_, door) = generations();
        bind(&door, dir.path());
        std::fs::write(&first, TAGGED_KEY).expect("the file as that build wrote it");
        door
    };
    let ran = |door: &DocumentManager, document: Vec<u8>| {
        enforce(door, document).map(|(number, _)| number)
    };

    let door = before();
    for again in [NO_TAG.as_bytes().to_vec(), with_line(NO_TAG, 1)] {
        assert_eq!(ran(&door, again), Ok(1));
    }
    drop(door);
    assert_eq!(names(dir.path()), BTreeSet::from([name_of(1, "yaml")]));
    let refused = start(dir.path()).expect_err("the newest file keeps its tag");
    assert!(refused.starts_with("generation 1: "), "{refused}");
    assert!(refused.contains("the tag `!mine`"), "{refused}");

    let door = before();
    assert_eq!(ran(&door, with_line(NO_TAG, 2)), Ok(2));
    drop(door);
    let second = dir.path().join(name_of(2, "yaml"));
    assert_eq!(
        std::fs::read(&second).expect("the new file"),
        with_line(NO_TAG, 2)
    );
    assert_eq!(start(dir.path()), Ok(2));
    assert_eq!(
        std::fs::read(&first).expect("the first file"),
        TAGGED_KEY.as_bytes()
    );
}

#[test]
fn a_generation_on_file_already_is_not_written_over() {
    let (dir, store, generations) = stored();
    enforce(&generations, LEAST_LOAD).expect("it runs");
    let theirs = dir.path().join(name_of(2, "json"));
    std::fs::write(&theirs, b"theirs").expect("the file");

    let refused = enforce(&generations, RANDOM).expect_err("the number is taken");
    let taken = "generation 2 is on file already".to_owned();
    assert_eq!(refused, SpecRejected::Unpersisted(taken));
    assert_eq!(standing(&store).0, 1);
    assert_eq!(std::fs::read(&theirs).expect("the file"), b"theirs");
    assert_eq!(generations.apply_counts(), applied(1, 1));
}

#[test]
fn a_document_the_directory_does_not_take_is_not_applied() {
    let outer = tempfile::tempdir().expect("a temp dir");
    let dir = outer.path().join("store");
    std::fs::create_dir(&dir).expect("the directory");
    let (store, generations) = generations();
    bind(&generations, &dir);
    let (_, stands) = enforce(&generations, LEAST_LOAD).expect("it runs");
    std::fs::remove_dir_all(&dir).expect("the directory goes");

    let refused = enforce(&generations, RANDOM).expect_err("nowhere to persist");
    assert!(
        matches!(refused, SpecRejected::Unpersisted(_)),
        "{refused:?}"
    );
    assert!(
        refused.to_string().starts_with("not persisted: "),
        "{refused}"
    );
    assert_eq!(refused.field_path(), "");
    assert_eq!(standing(&store), (1, Some(stands)));
    assert_eq!(generations.apply_counts(), applied(1, 1));
}

/// This validator takes the number first. Try to remove the rejected file before unlocking.
#[test]
fn a_generation_the_entry_refuses_goes_off_file_again() {
    static BEHIND: OnceLock<Arc<MemoryStore>> = OnceLock::new();
    fn racing(
        document: &PolicySpec,
        digest: Digest,
        catalog: &StageRegistry,
        denied_headers: &[&str],
    ) -> Result<AppliedSpec, SpecError> {
        if let Some(store) = BEHIND.get().filter(|_| document.generation == 2) {
            let taken = AppliedSpec::validate_digested(document, digest, catalog, denied_headers)?;
            store.apply(taken).expect("the number is free");
        }
        AppliedSpec::validate_digested(document, digest, catalog, denied_headers)
    }

    let dir = tempfile::tempdir().expect("a temp dir");
    let store = Arc::new(MemoryStore::new());
    let generations = DocumentManager::validating(Arc::clone(&store), stock(), Vec::new(), racing);
    bind(&generations, dir.path());
    enforce(&generations, LEAST_LOAD).expect("it runs");
    assert!(BEHIND.set(Arc::clone(&store)).is_ok(), "set once");

    let refused = enforce(&generations, RANDOM).expect_err("an equal number");
    let stale = StaleGeneration {
        standing: 2,
        offered: 2,
    };
    assert_eq!(refused, SpecRejected::Stale(stale));
    assert_eq!(names(dir.path()), BTreeSet::from([name_of(1, "yaml")]));
    assert_eq!(generations.apply_counts(), applied(1, 1));
}

/// Delist even if removal fails. Retry before the next write because startup may run the file.
#[test]
fn a_refused_generation_that_stays_on_file_is_told_and_goes_at_the_next_write() {
    let (dir, store, generations) = stored();
    enforce(&generations, LEAST_LOAD).expect("it runs");
    let name = dir.path().join(name_of(2, "yaml"));
    let refused = thread::scope(|scope| {
        // After persistence the writer needs this lock, so another manager can take the number.
        let documents = generations.held.lock();
        let write = scope.spawn(|| enforce(&generations, RANDOM));
        let began = Instant::now();
        while !name.exists() {
            assert!(
                began.elapsed() < Duration::from_secs(30),
                "the write persists"
            );
            thread::yield_now();
        }
        let behind = DocumentManager::new(Arc::clone(&store), stock(), Vec::new());
        let entered = yaml(&behind, with_line(&bound_to(0), 2));
        assert_eq!(entered, Ok(ApplyOutcome::Generation(2)));
        std::fs::remove_file(&name).expect("the persisted file");
        std::fs::create_dir(&name).expect("a directory in its place");
        drop(documents);
        write.join().expect("no panic")
    });
    let Err(SpecRejected::Unpersisted(told)) = refused else {
        panic!("{refused:?}");
    };
    let (stale, left) = told
        .split_once("; generation 2 was not taken off file again (")
        .expect("the entry's refusal, then the removal's");
    assert_eq!(stale, "generation 2 is not above the standing generation 2");
    assert!(
        left.ends_with(
            "): a start may run it, and beside the other form's name the two refuse a start"
        ),
        "{told}"
    );
    assert!(matches!(
        generations.roll_back(2),
        Err(EnforceRefused::NotHeld(_))
    ));

    std::fs::remove_dir(&name).expect("the directory goes");
    std::fs::write(&name, RANDOM).expect("a file again");
    assert_eq!(
        enforce(&generations, RANDOM).map(|(number, _)| number),
        Ok(3)
    );
    let on_file = BTreeSet::from([name_of(1, "yaml"), name_of(3, "yaml")]);
    assert_eq!(names(dir.path()), on_file);
    assert_eq!(generations.apply_counts(), applied(2, 1));
}

#[test]
fn enforces_under_one_guard_land_once() {
    const WRITERS: u64 = 8;
    let (dir, store, generations) = stored();
    let (_, first) = enforce(&generations, LEAST_LOAD).expect("it runs");
    let read = first.to_string();
    let landed: Vec<bool> = thread::scope(|scope| {
        let writers: Vec<_> = (0..WRITERS)
            .map(|n| {
                let (generations, read) = (&generations, &read);
                scope.spawn(move || {
                    let document = bound_to(n).into_bytes();
                    match generations.enforce(read, document, Format::Yaml) {
                        Ok(enforced) => {
                            enforced.ran.expect("the one the guard admits runs");
                            true
                        }
                        Err(EnforceRefused::Guarded(..)) => false,
                        Err(other) => panic!("{other:?}"),
                    }
                })
            })
            .collect();
        writers
            .into_iter()
            .map(|writer| writer.join().expect("no writer panics"))
            .collect()
    });
    assert_eq!(
        landed.iter().filter(|landed| **landed).count(),
        1,
        "{landed:?}"
    );
    assert_eq!(standing(&store).0, 2);
    assert_eq!(names(dir.path()).len(), 2);
}

#[test]
fn a_store_keeps_its_last_generations_on_file() {
    let (dir, _store, generations) = stored();
    let last = u64::try_from(RETAINED).expect("a small count") + 2;
    for number in 1..=last {
        let ran = enforce(&generations, bound_to(number)).map(|(number, _)| number);
        assert_eq!(ran, Ok(number));
        assert!(names(dir.path()).len() <= RETAINED);
    }
    let on_file = (3..=last).map(|number| name_of(number, "yaml")).collect();
    assert_eq!(names(dir.path()), on_file);
    // The number the flag's help states.
    assert_eq!(names(dir.path()).len(), 8);
}

/// Even if the lock admits two writers, restart must find the winner's complete document.
#[test]
fn two_doors_on_one_directory_do_not_both_run_one_number() {
    for round in 0..20 {
        let dir = tempfile::tempdir().expect("a temp dir");
        let binds = [bind as fn(&DocumentManager, &Path), bind_beside];
        let doors = [(LEAST_LOAD, binds[0]), (RANDOM, binds[1])].map(|(document, bind)| {
            let (store, generations) = generations();
            bind(&generations, dir.path());
            (store, generations, document)
        });
        let barrier = std::sync::Barrier::new(2);
        let [first, second] = thread::scope(|scope| {
            let calls = doors.each_ref().map(|(_, generations, document)| {
                let barrier = &barrier;
                scope.spawn(move || {
                    barrier.wait();
                    enforce(generations, *document)
                })
            });
            calls.map(|call| call.join().expect("no panic"))
        });
        let taken = SpecRejected::Unpersisted("generation 1 is on file already".to_owned());
        let ((won, ran), (lost, refused)) = match (first, second) {
            (Ok(ran), Err(refused)) => ((&doors[0], ran), (&doors[1], refused)),
            (Err(refused), Ok(ran)) => ((&doors[1], ran), (&doors[0], refused)),
            both => panic!("round {round}: one door runs generation 1: {both:?}"),
        };
        assert_eq!(refused, taken);
        let (number, digest) = ran;
        assert_eq!(number, 1);
        assert_eq!(standing(&won.0), (1, Some(digest)));
        assert_eq!(standing(&lost.0), (0, None));
        let on_file = std::fs::read(dir.path().join(name_of(1, "yaml"))).expect("the file");
        assert_eq!(on_file, won.2.as_bytes());

        drop(doors);
        let (store, again) = generations();
        bind(&again, dir.path());
        assert_eq!(standing(&store), (1, Some(digest)));
    }
}

/// A pipe with no writer fails restoration without blocking. Omit it when listing older files.
#[cfg(unix)]
#[test]
fn a_pipe_under_a_generations_name_holds_no_start() {
    let bound_in_time = |dir: &Path| {
        let (store, generations) = generations();
        let opened = SpecStore::open(dir.to_owned()).expect("the directory opens");
        let (answer, answered) = mpsc::channel();
        thread::spawn(move || {
            let bound = generations.bind_store(opened, || false);
            let listed = generations.status().map(|status| status.retained);
            let _ = answer.send((bound, listed));
        });
        let (bound, listed) = answered
            .recv_timeout(Duration::from_secs(5))
            .expect("the bind answers: its open does not wait");
        (bound, standing(&store).0, listed)
    };
    let dir = tempfile::tempdir().expect("a temp dir");
    pipe_at(&dir.path().join(name_of(1, "yaml")));

    let (bound, runs, listed) = bound_in_time(dir.path());
    let refused = bound.expect_err("no regular file");
    assert!(
        matches!(
            &refused,
            StoreRefused::Rejected {
                generation: 1,
                source: SpecRejected::Unreadable(told)
            } if told == "the path leads to no regular file"
        ),
        "{refused:?}"
    );
    assert_eq!((runs, listed), (0, None));

    std::fs::write(dir.path().join(name_of(2, "yaml")), LEAST_LOAD).expect("the file");
    let (bound, runs, listed) = bound_in_time(dir.path());
    bound.expect("the newest runs");
    assert_eq!((runs, listed), (2, Some(Vec::new())));
}

#[test]
fn a_write_at_the_last_number_is_refused_as_its_dry_run_is() {
    let dir = tempfile::tempdir().expect("a temp dir");
    let last = u64::MAX;
    std::fs::write(dir.path().join(name_of(last - 1, "yaml")), RANDOM).expect("the file");
    std::fs::write(dir.path().join(name_of(last, "yaml")), LEAST_LOAD).expect("the file");
    let (store, generations) = generations();
    bind(&generations, dir.path());
    assert_eq!(standing(&store).0, last);
    let on_file = names(dir.path());
    let stale = || SpecRejected::NoNumberLeft { taken: last };

    let dry = generations
        .dry_run("", RANDOM.as_bytes(), Format::Yaml)
        .expect("no guard");
    assert_eq!(dry.would_run, Err(stale()));
    assert_eq!(enforce(&generations, RANDOM), Err(stale()));
    assert_eq!(roll_back(&generations, last - 1), Err(stale()));
    assert_eq!(names(dir.path()), on_file);
    assert_eq!(generations.apply_counts(), applied(1, 2));
}

/// If the bound `SpecStore` has no entry, rollback returns `NotHeld` without counting a rejection.
#[test]
fn a_rollback_to_a_generation_not_on_file_is_not_held() {
    let (_dir, store, generations) = stored();
    let last = u64::try_from(RETAINED).expect("a small count") + 1;
    for number in 1..=last {
        enforce(&generations, bound_to(number)).expect("it runs");
    }
    for gone in [1, last + 1] {
        let Err(EnforceRefused::NotHeld(not_held)) = generations.roll_back(gone) else {
            panic!("generation {gone} is not on file");
        };
        let expected = NotHeld {
            asked: gone,
            held: Some(last),
            standing: last,
            on_file: Some(OnFile {
                count: RETAINED,
                span: (2, last),
            }),
        };
        assert_eq!(not_held, expected);
        assert_eq!(
            not_held.to_string(),
            format!("no document is held for generation {gone}: the spec store has 8 on file, from generation 2 to generation 9")
        );
    }
    assert_eq!(standing(&store).0, last);
    assert_eq!(generations.apply_counts(), applied(last, 0));
}

/// Rollback ignores the stored generation line. An invalid stored file is refused and counted.
#[test]
fn a_rollback_mints_its_number_and_refuses_a_document_that_does_not_run() {
    let (dir, store, generations) = stored();
    enforce(&generations, with_line(LEAST_LOAD, 1)).expect("it runs");
    enforce(&generations, RANDOM).expect("it runs");
    assert_eq!(roll_back(&generations, 1).map(|(number, _)| number), Ok(3));
    let on_file = std::fs::read(dir.path().join(name_of(3, "yaml"))).expect("the file");
    assert_eq!(on_file, with_line(LEAST_LOAD, 1));

    std::fs::write(dir.path().join(name_of(2, "yaml")), UNKNOWN_FILTER).expect("the file");
    let refused = roll_back(&generations, 2).expect_err("no such filter");
    assert!(matches!(refused, SpecRejected::Invalid(_)), "{refused:?}");
    assert_eq!(standing(&store).0, 3);
    assert_eq!(names(dir.path()).len(), 3);
    assert_eq!(generations.apply_counts(), applied(3, 1));
}

#[test]
fn the_standing_document_again_is_no_change_under_a_store() {
    let (dir, store, generations) = stored();
    let first = enforce(&generations, LEAST_LOAD).expect("it runs");
    let commented = format!("# the same\n{LEAST_LOAD}").into_bytes();
    for again in [LEAST_LOAD.into(), commented, with_line(LEAST_LOAD, 1)] {
        assert_eq!(enforce(&generations, again), Ok(first));
    }
    assert_eq!(standing(&store).0, 1);
    assert_eq!(names(dir.path()).len(), 1);
    assert_eq!(generations.apply_counts(), applied(1, 0));
}

/// Before the default hash cap rose from 256 to 4,096, a view with
/// `max_block_hashes: 256` and all other fields default was omitted from the
/// canonical JSON. After restoring a persisted `max_block_hashes: 4096`
/// document on the upgraded build, a stale unnumbered enforce carrying the
/// pre-upgrade `256` digest must be rejected by the guard rather than
/// overwriting 4,096 with 256.
#[test]
fn a_stale_pre_upgrade_256_digest_does_not_overwrite_a_restored_4096_cap() {
    use sha2::{Digest as _, Sha256};

    let canonical_v1_256 = r#"{"apiVersion":"smg.policy/v1","generation":0,"profiles":{"default":{"filter":["healthy"],"score":["least-load"],"pick":"best"}},"bindings":[]}"#;
    let hex: String = Sha256::digest(canonical_v1_256.as_bytes())
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect();
    let pre_upgrade_digest = format!("sha256:{hex}");

    let with_256 = format!("{LEAST_LOAD}view:\n  max_block_hashes: 256\n");
    let with_4096 = format!("{LEAST_LOAD}view:\n  max_block_hashes: 4096\n");

    let dir = tempfile::tempdir().expect("a temp dir");
    std::fs::write(dir.path().join(name_of(1, "yaml")), &with_256).expect("gen 1 written");
    std::fs::write(dir.path().join(name_of(2, "yaml")), &with_4096).expect("gen 2 written");

    let (store, generations) = generations();
    bind(&generations, dir.path());
    let (gen_number, restored_digest) = standing(&store);
    assert_eq!(gen_number, 2);
    let restored_digest = restored_digest.expect("restored digest");
    assert_ne!(
        restored_digest.to_string(),
        pre_upgrade_digest,
        "4,096 must not collide with the pre-upgrade 256 digest"
    );

    let stale = generations.enforce(&pre_upgrade_digest, with_256.into_bytes(), Format::Yaml);
    assert!(
        matches!(stale, Err(EnforceRefused::Guarded(2, Some(stands))) if stands == restored_digest),
        "stale 256 expected_digest must be guarded: {stale:?}"
    );
    assert_eq!(standing(&store), (2, Some(restored_digest)));
    assert_eq!(store.snapshot().spec().max_block_hashes(), 4_096);
    assert_eq!(names(dir.path()).len(), 2);
}

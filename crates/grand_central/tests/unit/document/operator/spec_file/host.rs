//! The cases of a host's watch of its spec file ([`SpecFileWatch`]): the
//! door that leads alone, over an engine of the case's own and a check of
//! the case's own. A case steps the watch a look at a time, as the loop
//! does a poll at a time, and the last case runs the loop itself.

use std::sync::atomic::{AtomicUsize, Ordering};

use tempfile::TempDir;

use super::*;
use crate::document::{
    operator::test_support::{stock, with_line, LEAST_LOAD, RANDOM},
    spec::Digest,
};

/// A document that does not read.
const HALF_WRITTEN: &str = "apiVersion: smg.policy/v1\nprofiles: [";
/// A document the stock stages refuse.
const NO_SUCH_PICKER: &str =
    "apiVersion: smg.policy/v1\nprofiles:\n  default:\n    filter: [healthy]\n    pick: no-such-picker\n";
/// `RANDOM` under a profile's name the case's host refuses.
const NOT_THIS_HOSTS: &str =
    "apiVersion: smg.policy/v1\nprofiles:\n  elsewhere:\n    filter: [healthy]\n    pick: random\nbindings:\n  - match: { model: \"*\" }\n    profile: elsewhere\n";
/// The words the case's host refuses that document in.
const REFUSAL: &str = "this host runs no profile named elsewhere";
/// `RANDOM` under a profile's name the case's host faults on.
const FAULTS_THIS_HOST: &str =
    "apiVersion: smg.policy/v1\nprofiles:\n  faulty:\n    filter: [healthy]\n    pick: random\nbindings:\n  - match: { model: \"*\" }\n    profile: faulty\n";
/// The words of that fault.
const FAULT: &str = "a fault of the host's check";

/// `document` as the stock stages validate it, under the line it writes.
fn validated(document: &PolicySpec) -> Result<AppliedSpec, String> {
    AppliedSpec::validate_in(document, &stock(), &[]).map_err(|refused| refused.to_string())
}

fn read(document: &str) -> PolicySpec {
    let read = Format::Yaml.read(document.as_bytes());
    read.expect("the fixture reads")
}

fn digest_of(document: &str) -> Digest {
    read(document).digest().expect("a digest")
}

/// The number and the digest of the document `engine` runs.
fn runs(engine: &InProcess) -> (u64, Digest) {
    let spec = engine.spec();
    let digest = spec.digest().expect("the engine runs a document");
    (spec.generation(), digest)
}

/// What `engine`'s page shows of its spec: the generation it runs, the
/// documents it put in force and the documents refused.
fn counted(engine: &InProcess) -> (u64, u64, u64) {
    let mut page = String::new();
    engine.render_series(&mut page);
    let row = |row: &str| {
        let shown = page
            .lines()
            .find_map(|line| line.strip_prefix(row)?.strip_prefix(' '));
        let shown = shown.unwrap_or_else(|| panic!("no row {row}: {page}"));
        shown.parse::<u64>().expect("a count")
    };
    (
        row("smg_policy_spec_generation"),
        row(r#"smg_policy_spec_apply_total{result="applied"}"#),
        row(r#"smg_policy_spec_apply_total{result="rejected"}"#),
    )
}

/// A host that started under a document: its file, its engine, the count of
/// its own checks, and its two hands for a watch.
struct Host {
    dir: TempDir,
    path: PathBuf,
    engine: &'static InProcess,
    checks: Arc<AtomicUsize>,
}

/// A host that read `started` at its start, with `file` in its file now:
/// the two are one document but for an edit ahead of the watch.
fn host_over(started: &str, file: &[u8]) -> Host {
    let dir = tempfile::tempdir().expect("a directory");
    let path = dir.path().join("policy.yaml");
    fs::write(&path, file).expect("the file");
    let spec = validated(&read(started)).expect("the stock stages hold it");
    Host {
        dir,
        path,
        engine: Box::leak(Box::new(InProcess::new(spec))),
        checks: Arc::new(AtomicUsize::new(0)),
    }
}

fn host(started: &str) -> Host {
    host_over(started, started.as_bytes())
}

impl Host {
    /// The host's own check: the stock stages' word, behind its refusal
    /// of a profile's name and its fault on another.
    fn check(&self) -> impl FnMut(PolicySpec) -> Result<Checked, String> + Send + 'static {
        let checks = Arc::clone(&self.checks);
        move |document| {
            checks.fetch_add(1, Ordering::SeqCst);
            if document.profiles.contains_key("elsewhere") {
                return Err(REFUSAL.to_owned());
            }
            assert!(!document.profiles.contains_key("faulty"), "{FAULT}");
            let spec = validated(&document)?;
            Ok(Some((document, spec)))
        }
    }

    /// The host's watch as a case steps it, with `put` to put a checked
    /// document in force.
    fn watching_with(
        &self,
        put: impl FnMut(PolicySpec, AppliedSpec) -> Result<(), StaleGeneration> + Send + 'static,
    ) -> SpecFile {
        let hands = Hands {
            check: Box::new(self.check()),
            put: Box::new(put),
            handed: false,
        };
        let door = HostDoor {
            engine: self.engine,
            hands: parking_lot::Mutex::new(hands),
        };
        SpecFile::watching(self.path.clone(), Arc::new(door))
    }

    /// The host's watch as a case steps it, over the engine's own apply.
    fn watching(&self) -> SpecFile {
        let engine = self.engine;
        self.watching_with(move |_, spec| engine.apply(spec))
    }

    fn checks(&self) -> usize {
        self.checks.load(Ordering::SeqCst)
    }

    /// Writes the file as a writer that renames a finished file over it.
    fn replace(&self, document: &[u8]) {
        let staged = self.path.with_extension("staged");
        fs::write(&staged, document).expect("the staged file");
        fs::rename(&staged, &self.path).expect("the rename");
    }
}

/// The two looks a moved file takes: the one that sees it moved, and the
/// one that finds it standing and reads it.
fn settled(file: &mut SpecFile) -> Result<ApplyOutcome, SpecRejected> {
    assert_eq!(file.poll_looking(look), Look::Settling);
    match file.poll_looking(look) {
        Look::Read(outcome) => outcome,
        other => panic!("the look read nothing: {other:?}"),
    }
}

/// The watch's first document is the file as the host's start read it: it
/// is taken as read. The host's check is not asked, nothing is applied and
/// nothing is counted, and the look behind it finds the file as it was.
#[test]
fn the_file_as_the_start_read_it_is_taken_as_read() {
    let host = host(LEAST_LOAD);
    let mut file = host.watching();
    assert_eq!(settled(&mut file), Ok(ApplyOutcome::Unchanged(0)));
    assert_eq!(host.checks(), 0, "the start checked it");
    assert_eq!(counted(host.engine), (0, 1, 0));
    assert_eq!(file.poll_looking(look), Look::Same);
}

/// An edit is checked by the host's own check and put in force under the
/// engine's next number, whatever line the file writes: with no line, and
/// with a line below the standing number.
#[test]
fn an_edit_the_check_takes_is_in_force_under_the_engines_next_number() {
    let host = host(LEAST_LOAD);
    let mut file = host.watching();
    assert_eq!(settled(&mut file), Ok(ApplyOutcome::Unchanged(0)));

    host.replace(RANDOM.as_bytes());
    assert_eq!(settled(&mut file), Ok(ApplyOutcome::Generation(1)));
    assert_eq!(runs(host.engine), (1, digest_of(RANDOM)));
    assert_eq!((host.checks(), counted(host.engine)), (1, (1, 2, 0)));

    host.replace(&with_line(LEAST_LOAD, 1));
    assert_eq!(settled(&mut file), Ok(ApplyOutcome::Generation(2)));
    assert_eq!(runs(host.engine), (2, digest_of(LEAST_LOAD)));
    assert_eq!((host.checks(), counted(host.engine)), (2, (2, 3, 0)));
}

/// An edit ahead of the watch, between the host's start and the watch's
/// first look, is taken as any later one: the first document is not the
/// one the engine runs, so it is checked and put in force.
#[test]
fn an_edit_ahead_of_the_watch_is_taken_at_its_first_read() {
    let host = host_over(LEAST_LOAD, RANDOM.as_bytes());
    let mut file = host.watching();
    assert_eq!(settled(&mut file), Ok(ApplyOutcome::Generation(1)));
    assert_eq!(runs(host.engine), (1, digest_of(RANDOM)));
    assert_eq!(host.checks(), 1);
}

/// A state that is not put in force is refused once: one count of the
/// engine's refused documents while it stands, and the document in force
/// stays. So it is for a file that does not read, for a document the
/// stages refuse and for one the host's own check refuses, in that
/// check's words. The edit that mends the file is put in force.
#[test]
fn a_bad_edit_is_refused_once_and_the_document_in_force_stays() {
    let host = host(LEAST_LOAD);
    let mut file = host.watching();
    assert_eq!(settled(&mut file), Ok(ApplyOutcome::Unchanged(0)));
    let standing = runs(host.engine);

    host.replace(HALF_WRITTEN.as_bytes());
    let refused = settled(&mut file).expect_err("it does not read");
    assert!(
        matches!(refused, SpecRejected::Unparsed { .. }),
        "{refused}"
    );
    assert_eq!((host.checks(), counted(host.engine)), (0, (0, 1, 1)));
    assert_eq!(file.poll_looking(look), Look::Same, "read once");
    assert_eq!(counted(host.engine), (0, 1, 1), "counted once");

    host.replace(NO_SUCH_PICKER.as_bytes());
    let refused = settled(&mut file).expect_err("no such picker");
    assert!(matches!(refused, SpecRejected::Refused(_)), "{refused}");
    assert_eq!((host.checks(), counted(host.engine)), (1, (0, 1, 2)));

    host.replace(NOT_THIS_HOSTS.as_bytes());
    let refused = settled(&mut file).expect_err("the host's own refusal");
    assert_eq!(refused, SpecRejected::Refused(REFUSAL.to_owned()));
    assert_eq!(refused.to_string(), REFUSAL, "in the check's words");
    assert_eq!((host.checks(), counted(host.engine)), (2, (0, 1, 3)));
    assert_eq!(runs(host.engine), standing, "the document in force stays");

    host.replace(RANDOM.as_bytes());
    assert_eq!(settled(&mut file), Ok(ApplyOutcome::Generation(1)));
    assert_eq!(counted(host.engine), (1, 2, 3));
}

/// A fault inside the host's check is a refused state like another, as it
/// is at a controller's door: one count while the state stands, the
/// document in force stays, and the watch looks on. The edit that mends the
/// file is put in force.
#[test]
fn a_fault_inside_the_hosts_check_is_a_refused_state_and_the_watch_looks_on() {
    let host = host(LEAST_LOAD);
    let mut file = host.watching();
    assert_eq!(settled(&mut file), Ok(ApplyOutcome::Unchanged(0)));
    let standing = runs(host.engine);

    host.replace(FAULTS_THIS_HOST.as_bytes());
    let refused = settled(&mut file).expect_err("the check faults");
    assert_eq!(refused, SpecRejected::Faulted(FAULT.to_owned()));
    assert_eq!((host.checks(), counted(host.engine)), (1, (0, 1, 1)));
    assert_eq!(file.poll_looking(look), Look::Same, "read once");
    assert_eq!(counted(host.engine), (0, 1, 1), "counted once");
    assert_eq!(runs(host.engine), standing, "the document in force stays");

    host.replace(RANDOM.as_bytes());
    assert_eq!(settled(&mut file), Ok(ApplyOutcome::Generation(1)));
    assert_eq!((host.checks(), counted(host.engine)), (2, (1, 2, 1)));
}

/// A file that cannot be read is a refused state too, told once, and the
/// file that comes back is read: the document the engine runs is no
/// change.
#[test]
fn a_file_that_went_away_is_refused_once_and_read_when_it_returns() {
    let host = host(LEAST_LOAD);
    let mut file = host.watching();
    assert_eq!(settled(&mut file), Ok(ApplyOutcome::Unchanged(0)));

    fs::remove_file(&host.path).expect("the file goes");
    let refused = settled(&mut file).expect_err("no file");
    assert!(matches!(refused, SpecRejected::Unreadable(_)), "{refused}");
    assert_eq!(counted(host.engine), (0, 1, 1));
    assert_eq!(file.poll_looking(look), Look::Same);

    host.replace(LEAST_LOAD.as_bytes());
    assert_eq!(settled(&mut file), Ok(ApplyOutcome::Unchanged(0)));
    assert_eq!((host.checks(), counted(host.engine)), (1, (0, 1, 1)));
}

/// A change of the file's `generation` line alone, behind the first read,
/// is checked and is no change: nothing is applied and nothing counted.
#[test]
fn a_change_of_the_line_alone_is_checked_and_is_no_change() {
    let host = host(LEAST_LOAD);
    let mut file = host.watching();
    assert_eq!(settled(&mut file), Ok(ApplyOutcome::Unchanged(0)));

    host.replace(&with_line(LEAST_LOAD, 9));
    assert_eq!(settled(&mut file), Ok(ApplyOutcome::Unchanged(0)));
    assert_eq!((host.checks(), counted(host.engine)), (1, (0, 1, 0)));
}

/// A number the host's `put` answers as stale is a refused state, and the
/// door counts nothing for it: the engine's own apply counts a number it
/// refuses.
#[test]
fn a_stale_number_from_the_hosts_put_is_refused_and_counted_by_the_engine_alone() {
    let host = host(LEAST_LOAD);
    let stale = |_: PolicySpec, spec: AppliedSpec| {
        Err(StaleGeneration {
            standing: spec.generation(),
            offered: spec.generation(),
        })
    };
    let mut file = host.watching_with(stale);
    assert_eq!(settled(&mut file), Ok(ApplyOutcome::Unchanged(0)));

    host.replace(RANDOM.as_bytes());
    let refused = settled(&mut file).expect_err("a stale number");
    assert!(matches!(refused, SpecRejected::Stale(_)), "{refused}");
    assert_eq!(counted(host.engine), (0, 1, 0), "the door counts none");
}

/// A file swapped as a mounted volume swaps it: the path is a link into a
/// version's directory, and an update turns one link to the next version.
/// The swap is a new identity at once, and the document behind it is put
/// in force.
#[cfg(unix)]
#[test]
fn a_file_swapped_as_a_mounted_volume_swaps_it_is_put_in_force() {
    use std::os::unix::fs::symlink;

    let host = host(LEAST_LOAD);
    let mount = host.dir.path().join("mount");
    for (version, document) in [("v1", LEAST_LOAD), ("v2", RANDOM)] {
        fs::create_dir_all(mount.join(version)).expect("a version's directory");
        fs::write(mount.join(version).join("policy.yaml"), document).expect("its file");
    }
    symlink("v1", mount.join("data")).expect("the data link");
    symlink("data/policy.yaml", mount.join("policy.yaml")).expect("the file's link");
    let mounted = Host {
        path: mount.join("policy.yaml"),
        ..host
    };
    let mut file = mounted.watching();
    assert_eq!(settled(&mut file), Ok(ApplyOutcome::Unchanged(0)));

    symlink("v2", mount.join("next")).expect("the next link");
    fs::rename(mount.join("next"), mount.join("data")).expect("the swap");
    assert_eq!(settled(&mut file), Ok(ApplyOutcome::Generation(1)));
    assert_eq!(runs(mounted.engine), (1, digest_of(RANDOM)));
}

/// The watch a host starts ([`SpecFileWatch::start`]) looks on its own
/// task: an edit is in force behind the two looks that settle it, and no
/// look is taken once the watch is dropped.
///
/// The clock is held, and the file system's notice of the edit comes by
/// the real one. So the case waits out the slow look, which takes the edit
/// where the notice has not: either way the edit is in force by then.
#[tokio::test(start_paused = true)]
async fn a_started_watch_takes_an_edit_and_ends_where_it_is_dropped() {
    let host = host(LEAST_LOAD);
    let engine = host.engine;
    let put = move |_: PolicySpec, spec: AppliedSpec| engine.apply(spec);
    let watch = SpecFileWatch::start(host.path.clone(), engine, host.check(), put);
    sleep(POLL * 5 / 2).await;
    assert_eq!(counted(engine), (0, 1, 0), "the start's document, read");

    host.replace(RANDOM.as_bytes());
    sleep(SLOW_LOOK + POLL * 9 / 4).await;
    assert_eq!(
        runs(engine),
        (1, digest_of(RANDOM)),
        "applied, unchanged, rejected: {:?}",
        counted(engine)
    );

    drop(watch);
    tokio::task::yield_now().await;
    host.replace(LEAST_LOAD.as_bytes());
    sleep(SLOW_LOOK + POLL * 4).await;
    assert_eq!(
        runs(engine),
        (1, digest_of(RANDOM)),
        "no look behind the drop"
    );
}

#[cfg(unix)]
use std::os::unix::fs::symlink;
use std::{collections::BTreeSet, sync::mpsc};

use super::*;
#[cfg(unix)]
use crate::document::operator::test_support::pipe_at;
use crate::document::operator::test_support::Logged;

impl SpecStore {
    /// Allow time for another test's child process to release an inherited lock file at exec.
    pub(crate) fn open(dir: PathBuf) -> Result<Self, StoreRefused> {
        Self::open_within(dir, Duration::from_secs(30))
    }

    /// Skip acquiring the second lock to simulate a filesystem that fails to exclude another host.
    pub(in crate::document::operator) fn open_beside(dir: PathBuf) -> Result<Self, StoreRefused> {
        let (dir, root) = Self::rooted(&dir)?;
        let unheld = Self::lock_file(&root)?;
        Self::read_under(dir, root, unheld)
    }
}

const YAML: Format = Format::Yaml;

fn at(generation: u64, format: Format) -> Persisted {
    Persisted { generation, format }
}

/// The names in `dir`, sorted, the store's own lock file apart.
pub(crate) fn names(dir: &Path) -> BTreeSet<String> {
    fs::read_dir(dir)
        .expect("the directory reads")
        .map(|entry| entry.expect("an entry").file_name())
        .map(|name| name.into_string().expect("a name in UTF-8"))
        .filter(|name| name != HELD)
        .collect()
}

pub(crate) fn name_of(generation: u64, form: &str) -> String {
    format!("{generation:020}.{form}")
}

#[test]
fn a_persisted_generation_is_one_whole_file_under_its_number() {
    let dir = tempfile::tempdir().expect("a temp dir");
    let mut store = SpecStore::open(dir.path().to_owned()).expect("an empty directory");
    assert_eq!(store.kept, []);

    store.persist(at(42, YAML), b"first").expect("it persists");
    store
        .persist(at(43, Format::Json), b"{}")
        .expect("it persists");
    let on_file = BTreeSet::from([name_of(42, "yaml"), name_of(43, "json")]);
    assert_eq!(names(dir.path()), on_file);
    assert_eq!(store.kept, [at(42, YAML), at(43, Format::Json)]);
    assert_eq!(store.read(at(42, YAML)).expect("it reads"), b"first");
    assert_eq!(store.read(at(43, Format::Json)).expect("it reads"), b"{}");
}

#[test]
fn a_start_reads_the_generations_on_file_and_removes_a_write_that_never_ended() {
    let dir = tempfile::tempdir().expect("a temp dir");
    let write = |name: &str| fs::write(dir.path().join(name), name).expect("the file");
    let unended = format!("{WRITING}7-3");
    let others = [
        "notes.txt",
        "3.yaml",
        &name_of(0, "yaml"),
        &name_of(5, "toml"),
    ];
    for name in [&name_of(10, "json"), &name_of(3, "yaml"), &unended] {
        write(name);
    }
    for name in others {
        write(name);
    }

    let store = SpecStore::open(dir.path().to_owned()).expect("it opens");
    // Directory order is arbitrary. Leave unrelated names alone.
    assert_eq!(store.kept, [at(3, YAML), at(10, Format::Json)]);
    let left = names(dir.path());
    assert!(!left.contains(&unended), "{left:?}");
    for name in others {
        assert!(left.contains(name), "{name} of {left:?}");
    }
}

#[test]
fn two_names_under_one_number_and_a_path_to_no_directory_refuse_by_name() {
    let dir = tempfile::tempdir().expect("a temp dir");
    let file = dir.path().join("a-file");
    fs::write(&file, "").expect("the file");
    let through = file.join("store");
    for path in [file, through, dir.path().join("nowhere")] {
        let refused = SpecStore::open(path).expect_err("no directory");
        assert_eq!(refused, StoreRefused::NotADirectory);
        assert_eq!(refused.to_string(), "the path leads to no directory");
    }

    for form in ["yaml", "json"] {
        fs::write(dir.path().join(name_of(7, form)), "").expect("the file");
    }
    let refused = SpecStore::open(dir.path().to_owned()).expect_err("two names");
    assert_eq!(refused, StoreRefused::TwoNames(7));
    assert_eq!(refused.to_string(), "generation 7 stands under two names");
}

/// Lock ownership depends on the open file. Create it empty and never truncate it on reopen.
#[test]
fn a_held_directory_refuses_a_second_store_until_its_holder_is_dropped() {
    let dir = tempfile::tempdir().expect("a temp dir");
    let open = |wait| SpecStore::open_within(dir.path().to_owned(), wait);
    let first = open(Duration::ZERO).expect("it opens");
    let lock = dir.path().join(HELD);
    assert_eq!(fs::read(&lock).expect("the lock file"), b"");

    let refused = open(Duration::ZERO).expect_err("it is held");
    assert_eq!(refused, StoreRefused::Held(Duration::ZERO));
    let wait = 3 * HELD_PACE;
    let asked = Instant::now();
    let refused = open(wait).expect_err("it is held");
    assert!(asked.elapsed() >= wait, "{:?}", asked.elapsed());
    assert_eq!(refused, StoreRefused::Held(wait));
    assert_eq!(
        refused.to_string(),
        "another controller holds the directory, waited on for 150ms: one controller holds a spec store"
    );

    fs::write(&lock, "a note").expect("the file");
    drop(first);
    let second = open(Duration::from_secs(30)).expect("the directory is free");
    assert_eq!(second.kept, []);
    assert_eq!(fs::read(&lock).expect("the lock file"), b"a note");
}

struct Waiter {
    start: thread::JoinHandle<Result<SpecStore, StoreRefused>>,
    lines: Logged,
    /// With just one subscriber, the first thread to reach a log site can decide if it logs.
    _beside: tracing::Dispatch,
}

impl Waiter {
    const ROOM: Duration = Duration::from_secs(30);

    /// Returns after the first wait message, with the directory open but no entries read.
    fn held_off(path: PathBuf) -> Self {
        let lines = Logged::default();
        let beside = tracing::Dispatch::new(tracing::subscriber::NoSubscriber::default());
        let writer = lines.clone();
        let start = thread::spawn(move || {
            let subscriber = tracing_subscriber::fmt()
                .with_ansi(false)
                .with_writer(move || writer.clone())
                .finish();
            tracing::subscriber::with_default(subscriber, || {
                SpecStore::open_within(path, Self::ROOM)
            })
        });
        let asked = Instant::now();
        while Self::said(&lines) == 0 {
            assert!(
                asked.elapsed() < Self::ROOM,
                "the waiter never said it waits"
            );
            thread::sleep(Duration::from_millis(5));
        }
        Self {
            start,
            lines,
            _beside: beside,
        }
    }

    fn said(lines: &Logged) -> usize {
        let text = String::from_utf8(lines.0.lock().clone()).expect("the lines are text");
        text.matches("held by another controller: waiting for it to stop")
            .count()
    }
}

/// Wait for the lock before listing so writes during the wait are visible.
#[test]
fn a_waiting_start_reads_the_directory_once_its_holder_let_go() {
    let dir = tempfile::tempdir().expect("a temp dir");
    let mut first = SpecStore::open(dir.path().to_owned()).expect("it opens");
    let waiter = Waiter::held_off(dir.path().to_owned());
    // Allow several retries so repeated logging would show up.
    thread::sleep(3 * HELD_PACE);
    first.persist(at(1, YAML), b"first").expect("it persists");
    drop(first);
    let second = waiter
        .start
        .join()
        .expect("the waiter's thread")
        .expect("the directory is free");
    assert_eq!(second.kept, [at(1, YAML)]);
    assert_eq!(Waiter::said(&waiter.lines), 1, "one line for the wait");
}

/// A new controller user may lack write access. Local locks can use a read-only descriptor.
#[cfg(unix)]
#[test]
#[expect(
    clippy::print_stdout,
    reason = "a run the bits do not hold in reports it on stdout under --nocapture"
)]
fn a_lock_file_its_user_may_not_write_locks_a_local_directory() {
    use std::os::unix::fs::PermissionsExt as _;

    let dir = tempfile::tempdir().expect("a temp dir");
    let lock = dir.path().join(HELD);
    fs::write(&lock, "").expect("the file");
    fs::set_permissions(&lock, fs::Permissions::from_mode(0o444)).expect("its bits");
    if fs::OpenOptions::new().write(true).open(&lock).is_ok() {
        println!(
            "a lock file its user may not write: this run asserted another lawful world: \
                 the file's bits do not hold for this user"
        );
        return;
    }
    let open = || SpecStore::open_within(dir.path().to_owned(), Duration::ZERO);
    let first = open().expect("the lock is taken on a file opened to read");
    assert_eq!(
        open().expect_err("it is held"),
        StoreRefused::Held(Duration::ZERO)
    );
    drop(first);
}

/// If the read-only fallback finds no lock file, report the original creation error.
#[cfg(unix)]
#[test]
#[expect(
    clippy::print_stdout,
    reason = "a run the bits do not hold in reports it on stdout under --nocapture"
)]
fn a_lock_file_that_may_not_be_made_refuses_the_start_in_the_makings_words() {
    use std::os::unix::fs::PermissionsExt as _;

    let dir = tempfile::tempdir().expect("a temp dir");
    fs::set_permissions(dir.path(), fs::Permissions::from_mode(0o555)).expect("its bits");
    if fs::File::create(dir.path().join("made")).is_ok() {
        println!(
            "a lock file that may not be made: this run asserted another lawful world: \
                 the directory's bits do not hold for this user"
        );
        return;
    }
    let refused = SpecStore::open_within(dir.path().to_owned(), Duration::ZERO);
    fs::set_permissions(dir.path(), fs::Permissions::from_mode(0o755)).expect("its bits");
    let refused = refused.expect_err("no lock");
    assert!(
        matches!(&refused, StoreRefused::Unmade(told) if told.contains("denied")),
        "{refused:?}"
    );
    let said = refused.to_string();
    assert!(
        said.ends_with("a store's first start needs a directory it may write"),
        "{said}"
    );
}

/// The read-only fallback must reject a pipe without waiting and preserve the permission error.
#[cfg(unix)]
#[test]
#[expect(
    clippy::print_stdout,
    reason = "a run the bits do not hold in reports it on stdout under --nocapture"
)]
fn a_pipe_its_user_may_not_write_under_the_locks_name_holds_no_start() {
    use std::os::unix::fs::PermissionsExt as _;

    let dir = tempfile::tempdir().expect("a temp dir");
    let lock = dir.path().join(HELD);
    pipe_at(&lock);
    fs::set_permissions(&lock, fs::Permissions::from_mode(0o444)).expect("its bits");
    // Probe with read-write access because a write-only open could block without a reader.
    if fs::OpenOptions::new()
        .read(true)
        .write(true)
        .open(&lock)
        .is_ok()
    {
        println!(
            "a pipe its user may not write: this run asserted another lawful world: \
                 the pipe's bits do not hold for this user"
        );
        return;
    }
    let path = dir.path().to_owned();
    let (answer, answered) = mpsc::channel();
    thread::spawn(move || {
        let _ = answer.send(SpecStore::open_within(path, Duration::ZERO));
    });
    let opened = answered
        .recv_timeout(Duration::from_secs(5))
        .expect("the open answers: it does not wait on the pipe");
    let refused = opened.expect_err("no lock on a pipe");
    assert!(
        matches!(&refused, StoreRefused::Unlocked(told) if told.contains("denied")),
        "{refused:?}"
    );
}

/// Only permission and read-only filesystem errors allow the read-only fallback.
#[cfg(unix)]
#[test]
fn a_write_refused_by_bits_or_a_read_only_mount_leaves_an_open_to_read() {
    use rustix::io::Errno;

    let refused = |errno: Errno| io::Error::from(errno);
    assert!(SpecStore::read_serves(&refused(Errno::ACCESS)));
    assert!(SpecStore::read_serves(&refused(Errno::ROFS)));
    assert!(!SpecStore::read_serves(&refused(Errno::ISDIR)));
    assert!(!SpecStore::read_serves(&refused(Errno::NOENT)));
}

/// Resolve the link once before waiting so a later swap cannot redirect the store.
#[cfg(unix)]
#[test]
fn a_link_turned_under_a_waiting_start_leaves_it_the_directory_it_locked() {
    let base = tempfile::tempdir().expect("a temp dir");
    let (first, second) = (base.path().join("first"), base.path().join("second"));
    let link = base.path().join("store");
    fs::create_dir(&first).expect("the first directory");
    fs::create_dir(&second).expect("the second directory");
    symlink(&first, &link).expect("the link");
    let mut holder = SpecStore::open(first.clone()).expect("the holder");
    let waiter = Waiter::held_off(link.clone());
    fs::remove_file(&link).expect("the link goes");
    symlink(&second, &link).expect("the link turns");
    holder
        .persist(at(1, YAML), b"one")
        .expect("the holder's write");
    drop(holder);
    let mut store = waiter
        .start
        .join()
        .expect("the waiter")
        .expect("the directory is taken");
    assert_eq!(store.dir(), fs::canonicalize(&first).expect("its path"));
    assert_eq!(store.kept, [at(1, YAML)], "the directory it locked");
    store.persist(at(2, YAML), b"two").expect("a write");
    let both = BTreeSet::from([name_of(1, "yaml"), name_of(2, "yaml")]);
    assert_eq!(names(&first), both);
    assert!(
        names(&second).is_empty(),
        "nothing lands where the link leads"
    );
}

#[cfg(unix)]
#[test]
fn a_write_under_a_path_that_leads_elsewhere_is_refused() {
    let base = tempfile::tempdir().expect("a temp dir");
    let (dir, moved) = (base.path().join("store"), base.path().join("moved"));
    fs::create_dir(&dir).expect("the directory");
    let mut store = SpecStore::open(dir.clone()).expect("the store");
    store.persist(at(1, YAML), b"one").expect("a write");
    fs::rename(&dir, &moved).expect("the directory moves");
    fs::create_dir(&dir).expect("another stands at its path");
    let refused = store
        .persist(at(2, YAML), b"two")
        .expect_err("the path leads elsewhere");
    assert_eq!(refused.to_string(), MOVED);
    assert!(names(&dir).is_empty(), "nothing lands in the other");
    assert_eq!(names(&moved), BTreeSet::from([name_of(1, "yaml")]));
}

#[cfg(unix)]
#[test]
fn a_write_under_a_path_that_leads_to_no_directory_is_refused_as_a_start_is() {
    let base = tempfile::tempdir().expect("a temp dir");
    let (dir, moved) = (base.path().join("store"), base.path().join("moved"));
    fs::create_dir(&dir).expect("the directory");
    let mut store = SpecStore::open(dir.clone()).expect("the store");
    store.persist(at(1, YAML), b"one").expect("a write");
    fs::rename(&dir, &moved).expect("the directory moves");
    let no_directory = StoreRefused::NotADirectory.to_string();
    fs::write(&dir, "a file").expect("a file stands at its path");
    let refused = store
        .persist(at(2, YAML), b"two")
        .expect_err("the path leads to a file");
    assert_eq!(refused.to_string(), no_directory);
    let start = SpecStore::open(dir.clone()).expect_err("a start there");
    assert_eq!(start, StoreRefused::NotADirectory);
    fs::remove_file(&dir).expect("the file goes");
    let refused = store
        .persist(at(2, YAML), b"two")
        .expect_err("the path leads nowhere");
    assert_eq!(refused.to_string(), no_directory);
    assert_eq!(names(&moved), BTreeSet::from([name_of(1, "yaml")]));
}

#[cfg(unix)]
#[test]
fn a_write_under_a_path_through_a_file_is_refused_as_a_start_is() {
    let base = tempfile::tempdir().expect("a temp dir");
    let (above, moved) = (base.path().join("above"), base.path().join("moved"));
    let dir = above.join("store");
    fs::create_dir_all(&dir).expect("the directory");
    let mut store = SpecStore::open(dir.clone()).expect("the store");
    store.persist(at(1, YAML), b"one").expect("a write");
    fs::rename(&above, &moved).expect("the directory above moves");
    fs::write(&above, "a file").expect("a file stands in the path's way");
    let refused = store
        .persist(at(2, YAML), b"two")
        .expect_err("the path leads through a file");
    assert_eq!(refused.to_string(), StoreRefused::NotADirectory.to_string());
    let start = SpecStore::open(dir).expect_err("a start there");
    assert_eq!(start, StoreRefused::NotADirectory);
    let held = names(&moved.join("store"));
    assert_eq!(held, BTreeSet::from([name_of(1, "yaml")]));
}

/// Read bytes and times from the locked directory. Refuse writes while its path names another.
#[cfg(unix)]
#[test]
fn a_directory_replaced_under_an_open_store_is_read_where_it_is_held() {
    let base = tempfile::tempdir().expect("a temp dir");
    let (dir, moved) = (base.path().join("store"), base.path().join("moved"));
    fs::create_dir(&dir).expect("the directory");
    let mut store = SpecStore::open(dir.clone()).expect("the store");
    store.persist(at(1, YAML), b"held").expect("a write");
    fs::rename(&dir, &moved).expect("the directory moves");
    fs::create_dir(&dir).expect("another stands at its path");
    let other = dir.join(name_of(1, "yaml"));
    fs::write(&other, "other").expect("the other's first");
    fs::write(dir.join(name_of(2, "yaml")), "newer").expect("the other's second");
    let apart = UNIX_EPOCH + Duration::from_secs(86_400);
    fs::File::options()
        .write(true)
        .open(&other)
        .and_then(|file| file.set_modified(apart))
        .expect("the other's time");
    assert_eq!(store.kept, [at(1, YAML)], "the directory it holds");
    assert_eq!(store.read(at(1, YAML)).expect("it reads"), b"held");
    let held = fs::metadata(moved.join(name_of(1, "yaml")))
        .and_then(|file| file.modified())
        .expect("the held file's time");
    assert_ne!(held, apart);
    assert_eq!(store.written(at(1, YAML)).expect("its time"), held);
    let refused = store
        .persist(at(2, YAML), b"two")
        .expect_err("the path leads elsewhere");
    assert_eq!(refused.to_string(), MOVED);
}

/// After acquiring the lock, verify the resolved path still names the locked directory.
#[cfg(unix)]
#[test]
fn a_directory_replaced_under_a_waiting_start_refuses_that_start() {
    let base = tempfile::tempdir().expect("a temp dir");
    let (dir, moved) = (base.path().join("store"), base.path().join("moved"));
    fs::create_dir(&dir).expect("the directory");
    let mut holder = SpecStore::open(dir.clone()).expect("the holder");
    holder
        .persist(at(1, YAML), b"held")
        .expect("the holder's write");
    let waiter = Waiter::held_off(dir.clone());
    fs::rename(&dir, &moved).expect("the directory moves");
    fs::create_dir(&dir).expect("another stands at its path");
    fs::write(dir.join(name_of(1, "yaml")), "other").expect("the other's first");
    fs::write(dir.join(name_of(2, "yaml")), "newer").expect("the other's second");
    drop(holder);
    let refused = waiter
        .start
        .join()
        .expect("the waiter")
        .expect_err("the directory moved under the wait");
    assert_eq!(refused, StoreRefused::Moved);
    let store = SpecStore::open(dir.clone()).expect("a new start");
    assert_eq!(store.kept, [at(1, YAML), at(2, YAML)]);
    assert_eq!(store.read(at(2, YAML)).expect("it reads"), b"newer");
    assert_eq!(names(&moved), BTreeSet::from([name_of(1, "yaml")]));
}

#[cfg(unix)]
#[test]
fn a_directory_gone_under_a_waiting_start_refuses_that_start() {
    let base = tempfile::tempdir().expect("a temp dir");
    let (dir, moved) = (base.path().join("store"), base.path().join("moved"));
    fs::create_dir(&dir).expect("the directory");
    let holder = SpecStore::open(dir.clone()).expect("the holder");
    let waiter = Waiter::held_off(dir.clone());
    fs::rename(&dir, &moved).expect("the directory moves");
    drop(holder);
    let refused = waiter
        .start
        .join()
        .expect("the waiter")
        .expect_err("the path leads nowhere");
    assert_eq!(refused, StoreRefused::NotADirectory);
}

#[cfg(unix)]
#[test]
fn a_file_laid_under_a_waiting_start_refuses_it_as_a_new_start_is() {
    let base = tempfile::tempdir().expect("a temp dir");
    let (dir, moved) = (base.path().join("store"), base.path().join("moved"));
    fs::create_dir(&dir).expect("the directory");
    let holder = SpecStore::open(dir.clone()).expect("the holder");
    let waiter = Waiter::held_off(dir.clone());
    fs::rename(&dir, &moved).expect("the directory moves");
    fs::write(&dir, "a file").expect("a file stands at its path");
    drop(holder);
    let refused = waiter
        .start
        .join()
        .expect("the waiter")
        .expect_err("no directory stands at the path");
    assert_eq!(refused, StoreRefused::NotADirectory);
    let new = SpecStore::open(dir).expect_err("a file is no store");
    assert_eq!(new, StoreRefused::NotADirectory);
}

/// Both pruning and removing refused generations must stay in the locked directory.
#[cfg(unix)]
#[test]
fn a_removal_under_a_path_that_leads_elsewhere_acts_on_the_directory_held() {
    let base = tempfile::tempdir().expect("a temp dir");
    let (dir, moved) = (base.path().join("store"), base.path().join("moved"));
    fs::create_dir(&dir).expect("the directory");
    let mut store = SpecStore::open(dir.clone()).expect("the store");
    let count = u64::try_from(RETAINED).expect("a count") + 2;
    for generation in 1..=count {
        store
            .persist(at(generation, YAML), b"one")
            .expect("a write");
    }
    fs::rename(&dir, &moved).expect("the directory moves");
    fs::create_dir(&dir).expect("another stands at its path");
    fs::write(dir.join(name_of(1, "yaml")), "other").expect("the other's own");
    store.forget().expect("the refused one goes off file");
    let pruned = store.prune();
    assert!(matches!(pruned.as_slice(), [(1, Ok(()))]), "{pruned:?}");
    assert_eq!(names(&dir), BTreeSet::from([name_of(1, "yaml")]));
    let held = names(&moved);
    assert_eq!(held.len(), RETAINED, "the retained ones stay: {held:?}");
    assert!(!held.contains(&name_of(count, "yaml")), "the refused one");
    assert!(!held.contains(&name_of(1, "yaml")), "the one under them");
}

/// After the path check, even collision checks and sync must use the locked directory.
#[cfg(unix)]
#[test]
fn a_write_whose_path_turns_behind_its_check_lands_in_the_directory_held() {
    use std::os::unix::fs::MetadataExt as _;

    let base = tempfile::tempdir().expect("a temp dir");
    let (dir, moved) = (base.path().join("store"), base.path().join("moved"));
    fs::create_dir(&dir).expect("the directory");
    let mut store = SpecStore::open(dir.clone()).expect("the store");
    store.persist(at(1, YAML), b"one").expect("a write");
    fs::rename(&dir, &moved).expect("the directory moves");
    fs::create_dir(&dir).expect("another stands at its path");
    let mut synced = Vec::new();
    store
        .write_held(at(2, YAML), b"two", |held| {
            synced.push(held.metadata()?.ino());
            Ok(())
        })
        .expect("the write lands");
    let both = BTreeSet::from([name_of(1, "yaml"), name_of(2, "yaml")]);
    assert_eq!(names(&moved), both, "where the lock is held");
    assert!(names(&dir).is_empty(), "nothing lands where the path leads");
    assert_eq!(store.read(at(2, YAML)).expect("it reads"), b"two");
    let held = fs::metadata(&moved).expect("the directory held").ino();
    assert_eq!(synced, [held], "the sync is the held directory's");
    let taken = store
        .write_held(at(1, Format::Json), b"{}", |_| Ok(()))
        .expect_err("generation 1 is on file where the lock is held");
    assert_eq!(taken.to_string(), "generation 1 is on file already");
}

/// Cleanup must spare the replacement directory's file with the same number.
#[cfg(unix)]
#[test]
fn a_back_out_under_a_path_that_turned_removes_the_writes_own_name() {
    let base = tempfile::tempdir().expect("a temp dir");
    let (dir, moved) = (base.path().join("store"), base.path().join("moved"));
    fs::create_dir(&dir).expect("the directory");
    let mut store = SpecStore::open(dir.clone()).expect("the store");
    store.persist(at(1, YAML), b"one").expect("a write");
    let mut syncs = 0;
    let refused = store
        .persist_synced(at(2, YAML), b"two", |_| {
            syncs += 1;
            if syncs > 1 {
                return Ok(());
            }
            fs::rename(&dir, &moved).expect("the directory moves");
            fs::create_dir(&dir).expect("another stands at its path");
            fs::write(dir.join(name_of(2, "yaml")), "other").expect("the other's own");
            Err(io::Error::other("the directory did not sync"))
        })
        .expect_err("no sync");
    assert_eq!(refused.to_string(), "the directory did not sync");
    assert_eq!(names(&dir), BTreeSet::from([name_of(2, "yaml")]));
    assert_eq!(names(&moved), BTreeSet::from([name_of(1, "yaml")]));
    assert_eq!(store.kept, [at(1, YAML)]);
}

/// Even a writable pipe must be rejected as a nonregular file without blocking.
#[cfg(unix)]
#[test]
fn a_pipe_under_the_locks_name_takes_no_lock() {
    let dir = tempfile::tempdir().expect("a temp dir");
    pipe_at(&dir.path().join(HELD));
    let refused = SpecStore::open_within(dir.path().to_owned(), Duration::ZERO)
        .expect_err("no lock on a pipe");
    assert_eq!(refused, StoreRefused::Unlocked(NOT_A_FILE.to_owned()));
}

#[cfg(unix)]
#[test]
#[expect(
    clippy::print_stdout,
    reason = "a run the bits do not hold in reports it on stdout under --nocapture"
)]
fn a_temporary_name_a_start_may_not_remove_is_left_in_place() {
    use std::os::unix::fs::PermissionsExt as _;

    let dir = tempfile::tempdir().expect("a temp dir");
    let mut store = SpecStore::open(dir.path().to_owned()).expect("the store");
    store.persist(at(1, YAML), b"one").expect("a write");
    drop(store);
    let left = dir.path().join(format!("{WRITING}left"));
    fs::write(&left, "half").expect("a write that never ended");
    fs::set_permissions(dir.path(), fs::Permissions::from_mode(0o555)).expect("its bits");
    if fs::File::create(dir.path().join("made")).is_ok() {
        println!(
            "a temporary name a start may not remove: this run asserted another lawful \
                 world: the directory's bits do not hold for this user"
        );
        return;
    }
    let opened = SpecStore::open(dir.path().to_owned());
    fs::set_permissions(dir.path(), fs::Permissions::from_mode(0o755)).expect("its bits");
    let store = opened.expect("the start goes on");
    assert_eq!(store.kept, [at(1, YAML)]);
    assert!(left.is_file(), "the name is left in place");
}

/// Startup may leave a temporary file only on permission or read-only filesystem errors.
#[test]
fn a_temporary_name_whose_removal_fails_otherwise_refuses_the_start() {
    let dir = tempfile::tempdir().expect("a temp dir");
    fs::create_dir(dir.path().join(format!("{WRITING}dir"))).expect("a directory");
    let refused = SpecStore::open_within(dir.path().to_owned(), Duration::ZERO)
        .expect_err("the name is not removed");
    assert!(
        matches!(refused, StoreRefused::Unreadable(_)),
        "{refused:?}"
    );
}

/// Where locks fail to exclude a second writer, that writer may unlink its temp file first.
#[test]
fn a_temporary_name_gone_before_its_removal_is_taken_as_removed() {
    let dir = tempfile::tempdir().expect("a temp dir");
    let (_, root) = SpecStore::rooted(dir.path()).expect("the directory");
    SpecStore::clear(&root, &format!("{WRITING}gone")).expect("taken as removed");
}

/// Permission errors can mask a directory under a temporary name. Check the entry's type.
#[cfg(unix)]
#[test]
fn a_directory_under_a_temporary_name_refuses_the_start_behind_the_stores_bits() {
    use std::os::unix::fs::PermissionsExt as _;

    let dir = tempfile::tempdir().expect("a temp dir");
    drop(SpecStore::open(dir.path().to_owned()).expect("the store"));
    fs::create_dir(dir.path().join(format!("{WRITING}dir"))).expect("a directory");
    fs::set_permissions(dir.path(), fs::Permissions::from_mode(0o555)).expect("its bits");
    let opened = SpecStore::open(dir.path().to_owned());
    fs::set_permissions(dir.path(), fs::Permissions::from_mode(0o755)).expect("its bits");
    let refused = opened.expect_err("a directory is no write that never ended");
    assert!(
        matches!(&refused, StoreRefused::Unreadable(told) if told.contains("directory")),
        "{refused:?}"
    );
}

/// Check the link itself even when its target is a directory.
#[cfg(unix)]
#[test]
fn a_link_to_a_directory_under_a_temporary_name_refuses_no_start() {
    use std::os::unix::fs::PermissionsExt as _;

    let dir = tempfile::tempdir().expect("a temp dir");
    drop(SpecStore::open(dir.path().to_owned()).expect("the store"));
    let led = tempfile::tempdir().expect("another directory");
    symlink(led.path(), dir.path().join(format!("{WRITING}link"))).expect("a link");
    fs::set_permissions(dir.path(), fs::Permissions::from_mode(0o555)).expect("its bits");
    let opened = SpecStore::open(dir.path().to_owned());
    fs::set_permissions(dir.path(), fs::Permissions::from_mode(0o755)).expect("its bits");
    drop(opened.expect("a link is no directory"));
}

#[test]
fn a_lock_the_system_does_not_give_refuses_the_start_in_its_words() {
    let dir = tempfile::tempdir().expect("a temp dir");
    fs::create_dir(dir.path().join(HELD)).expect("a directory");
    let refused = SpecStore::open(dir.path().to_owned()).expect_err("no lock");
    assert!(
        matches!(&refused, StoreRefused::Unlocked(told) if told.contains("directory")),
        "{refused:?}"
    );
    assert!(refused.to_string().starts_with("not locked: "), "{refused}");
}

#[test]
fn a_store_keeps_the_newest_generations_and_removes_the_ones_under_them() {
    let dir = tempfile::tempdir().expect("a temp dir");
    let mut store = SpecStore::open(dir.path().to_owned()).expect("an empty directory");
    let last = u64::try_from(RETAINED).expect("a small count") + 3;
    for generation in 1..=last {
        store
            .persist(at(generation, YAML), b"document")
            .expect("it persists");
        let pruned = store.prune();
        assert!(pruned.iter().all(|(_, removed)| removed.is_ok()));
        assert!(store.kept.len() <= RETAINED, "{:?}", store.kept);
        assert!(names(dir.path()).len() <= RETAINED);
        let oldest = generation.checked_sub(last - 3);
        let removed: Vec<u64> = pruned.iter().map(|(number, _)| *number).collect();
        assert_eq!(
            removed,
            oldest
                .filter(|&number| number > 0)
                .into_iter()
                .collect::<Vec<_>>()
        );
    }
    let kept: Vec<u64> = store.kept.iter().map(|kept| kept.generation).collect();
    assert_eq!(kept, (4..=last).collect::<Vec<_>>());
    let on_file = (4..=last).map(|number| name_of(number, "yaml")).collect();
    assert_eq!(names(dir.path()), on_file);
}

#[test]
fn a_number_on_file_is_not_written_over() {
    let dir = tempfile::tempdir().expect("a temp dir");
    let mut store = SpecStore::open(dir.path().to_owned()).expect("an empty directory");
    store.persist(at(1, YAML), b"one").expect("it persists");
    for format in [YAML, Format::Json] {
        let refused = store
            .persist(at(1, format), b"two")
            .expect_err("the number is taken");
        assert_eq!(refused.kind(), io::ErrorKind::AlreadyExists);
        assert_eq!(refused.to_string(), "generation 1 is on file already");
    }
    assert_eq!(names(dir.path()), BTreeSet::from([name_of(1, "yaml")]));
    assert_eq!(store.read(at(1, YAML)).expect("it reads"), b"one");
    assert_eq!(store.kept, [at(1, YAML)]);
}

/// The losing writer's cleanup must preserve the winner's complete file regardless of check order.
#[test]
fn two_stores_that_write_one_number_at_one_moment_land_one_file() {
    const ROUNDS: u64 = 100;
    let dir = tempfile::tempdir().expect("a temp dir");
    let mut first = SpecStore::open(dir.path().to_owned()).expect("it opens");
    let mut second = SpecStore::open_beside(dir.path().to_owned()).expect("it opens");
    // Two processes' temporary names differ, whatever the clock read.
    second.writes = 1 << 32;
    let barrier = std::sync::Barrier::new(2);
    for generation in 1..=ROUNDS {
        let write = |store: &mut SpecStore, bytes: &'static [u8]| {
            barrier.wait();
            store.persist(at(generation, YAML), bytes)
        };
        let (one, two) = thread::scope(|scope| {
            let one = scope.spawn(|| write(&mut first, b"first"));
            let two = scope.spawn(|| write(&mut second, b"second"));
            (one.join().expect("no panic"), two.join().expect("no panic"))
        });
        let (landed, refused) = match (one, two) {
            (Ok(()), Err(refused)) => (b"first".as_slice(), refused),
            (Err(refused), Ok(())) => (b"second".as_slice(), refused),
            both => panic!("round {generation}: one write lands: {both:?}"),
        };
        assert_eq!(refused.kind(), io::ErrorKind::AlreadyExists);
        let taken = format!("generation {generation} is on file already");
        assert_eq!(refused.to_string(), taken);
        let on_file = fs::read(dir.path().join(name_of(generation, "yaml")));
        assert_eq!(on_file.expect("the winner's file"), landed);
    }
    let all = (1..=ROUNDS).map(|number| name_of(number, "yaml")).collect();
    assert_eq!(names(dir.path()), all);
}

/// If directory sync fails after linking, try to remove the link and sync the removal.
#[test]
fn a_write_the_directory_does_not_sync_leaves_no_name_behind() {
    let dir = tempfile::tempdir().expect("a temp dir");
    let mut store = SpecStore::open(dir.path().to_owned()).expect("an empty directory");
    let mut syncs = 0;
    let unsynced = |_: &fs::File| {
        syncs += 1;
        if syncs == 1 {
            return Err(io::Error::other("the directory did not sync"));
        }
        Ok(())
    };
    let refused = store
        .persist_synced(at(1, YAML), b"one", unsynced)
        .expect_err("no sync");
    assert_eq!(refused.to_string(), "the directory did not sync");
    assert_eq!(syncs, 2, "the removal is synced as the link was");
    assert_eq!(names(dir.path()), BTreeSet::new());
    assert_eq!(store.kept, []);
    store
        .persist(at(1, YAML), b"one")
        .expect("the number is free");
}

/// Report cleanup failure alongside the write failure because startup may run a file left behind.
#[test]
fn a_refused_generation_that_stays_on_file_is_told() {
    let dir = tempfile::tempdir().expect("a temp dir");
    let mut store = SpecStore::open(dir.path().to_owned()).expect("an empty directory");
    let name = dir.path().join(name_of(1, "yaml"));
    let stuck = |_: &fs::File| {
        fs::remove_file(&name).expect("the linked name");
        fs::create_dir(&name).expect("a directory in its place");
        Err(io::Error::other("the directory did not sync"))
    };
    let refused = store
        .persist_synced(at(1, YAML), b"one", stuck)
        .expect_err("no sync");
    let told = refused.to_string();
    let (failed, left) = told
        .split_once("; generation 1 was not taken off file again (")
        .expect("the write's failure, then the removal's");
    assert_eq!(failed, "the directory did not sync");
    assert!(
        left.ends_with(
            "): a start may run it, and beside the other form's name the two refuse a start"
        ),
        "{told}"
    );
    assert_eq!(store.kept, []);
}

/// No caller receives the retry result. Log both failed removals and failed syncs after removal.
#[test]
fn a_second_try_that_fails_is_said_in_a_line() {
    let dir = tempfile::tempdir().expect("a temp dir");
    let mut store = SpecStore::open(dir.path().to_owned()).expect("an empty directory");
    store.persist(at(1, YAML), b"one").expect("it persists");
    let name = dir.path().join(name_of(1, "yaml"));
    fs::remove_file(&name).expect("the persisted file");
    fs::create_dir(&name).expect("a directory in its place");
    store
        .forget()
        .expect_err("no removal of a file takes a directory");

    let lines = Logged::default();
    let writer = lines.clone();
    let subscriber = tracing_subscriber::fmt()
        .with_ansi(false)
        .with_writer(move || writer.clone())
        .finish();
    // Keep a second subscriber alive as in `Waiter`.
    let _beside = tracing::Dispatch::new(tracing::subscriber::NoSubscriber::default());
    let _kept = tracing::subscriber::set_default(subscriber);
    let said = |words: &str| {
        let text = String::from_utf8(lines.0.lock().clone()).expect("the lines are text");
        text.lines().filter(|line| line.contains(words)).count()
    };

    store.persist(at(2, YAML), b"two").expect("it persists");
    let stayed = said("stays on file: a start may run it generation=1");

    fs::remove_dir(&name).expect("the directory goes");
    fs::write(&name, b"one").expect("a file again");
    let mut syncs = 0;
    let unsynced_once = |root: &fs::File| {
        syncs += 1;
        if syncs == 1 {
            return Err(io::Error::other("the directory did not sync"));
        }
        root.sync_all()
    };
    store
        .persist_synced(at(3, YAML), b"three", unsynced_once)
        .expect("the write's own syncs hold");
    let unsynced = said("a crash may bring its name back generations=[1]");
    assert_eq!((stayed, said("stays on file"), unsynced), (1, 1, 1));
    let on_file = BTreeSet::from([name_of(2, "yaml"), name_of(3, "yaml")]);
    assert_eq!(names(dir.path()), on_file);
}

/// If another writer removed the link, a successful cleanup sync leaves only the write error.
#[test]
fn a_back_out_whose_linked_name_is_gone_says_the_writes_own_failure() {
    let dir = tempfile::tempdir().expect("a temp dir");
    let mut store = SpecStore::open(dir.path().to_owned()).expect("an empty directory");
    let name = dir.path().join(name_of(1, "yaml"));
    let mut syncs = 0;
    let taken = |_: &fs::File| {
        syncs += 1;
        if syncs > 1 {
            return Ok(());
        }
        fs::remove_file(&name).expect("another hand takes the linked name");
        Err(io::Error::other("the directory did not sync"))
    };
    let refused = store
        .persist_synced(at(1, YAML), b"one", taken)
        .expect_err("no sync");
    assert_eq!(refused.to_string(), "the directory did not sync");
    assert_eq!(store.kept, []);
    assert!(!name.exists(), "the linked name is gone");
}

/// The other format's symlink resolves only after linking, simulating a concurrent write.
#[cfg(unix)]
#[test]
fn a_write_that_backs_out_is_told_so_and_its_next_write_lands() {
    let dir = tempfile::tempdir().expect("a temp dir");
    let mut store = SpecStore::open(dir.path().to_owned()).expect("an empty directory");
    let other = dir.path().join(name_of(1, "json"));
    symlink(name_of(1, "yaml"), &other).expect("a link");
    let refused = store
        .persist(at(1, YAML), b"one")
        .expect_err("the other form's name stands");
    assert_eq!(refused.kind(), io::ErrorKind::AlreadyExists);
    assert_eq!(
        refused.to_string(),
        "generation 1 was written in the other form as this write was: this write backs out"
    );
    assert_eq!(names(dir.path()), BTreeSet::from([name_of(1, "json")]));
    assert_eq!(store.kept, []);
    fs::remove_file(&other).expect("the other writer backed out too");
    store
        .persist(at(1, YAML), b"one")
        .expect("the number is free");
    assert_eq!(store.kept, [at(1, YAML)]);
}

/// If syncing the removal fails, the linked name is gone but a crash may restore it.
#[cfg(unix)]
#[test]
fn a_back_out_whose_removal_does_not_sync_is_told_so() {
    let dir = tempfile::tempdir().expect("a temp dir");
    let mut store = SpecStore::open(dir.path().to_owned()).expect("an empty directory");
    symlink(name_of(1, "yaml"), dir.path().join(name_of(1, "json"))).expect("a link");
    let never = |_: &fs::File| Err(io::Error::other("the directory did not sync"));
    let refused = store
        .persist_synced(at(1, YAML), b"one", never)
        .expect_err("the other form's name stands");
    assert_eq!(
        refused.to_string(),
        "generation 1 was written in the other form as this write was: this write backs out; \
             generation 1 was taken off file again, but the directory did not sync \
             (the directory did not sync): a crash may bring its name back"
    );
    assert_eq!(names(dir.path()), BTreeSet::from([name_of(1, "json")]));
    assert_eq!(store.kept, []);
}

/// If each writer sees the other format's link, both may back out and free the number.
#[test]
fn two_stores_that_write_one_number_in_the_two_forms_do_not_both_land() {
    const ROUNDS: u64 = 100;
    let dir = tempfile::tempdir().expect("a temp dir");
    let mut first = SpecStore::open(dir.path().to_owned()).expect("it opens");
    let mut second = SpecStore::open_beside(dir.path().to_owned()).expect("it opens");
    second.writes = 1 << 32;
    let barrier = std::sync::Barrier::new(2);
    for generation in 1..=ROUNDS {
        let write = |store: &mut SpecStore, format: Format| {
            barrier.wait();
            store.persist(at(generation, format), b"a document")
        };
        let (yaml, json) = thread::scope(|scope| {
            let yaml = scope.spawn(|| write(&mut first, YAML));
            let json = scope.spawn(|| write(&mut second, Format::Json));
            (
                yaml.join().expect("no panic"),
                json.join().expect("no panic"),
            )
        });
        match (yaml, json) {
            (Ok(()), Ok(())) => panic!("round {generation}: both forms landed"),
            (Err(yaml), Err(json)) => {
                for told in [yaml, json] {
                    assert!(
                        told.to_string().ends_with("this write backs out"),
                        "round {generation}: {told}"
                    );
                }
                first
                    .persist(at(generation, YAML), b"a document")
                    .expect("the number is free");
            }
            _ => {}
        }
    }
    let left = names(dir.path());
    let beside = SpecStore::open_beside(dir.path().to_owned()).expect("it opens");
    assert_eq!(left.len(), beside.kept.len());
}

/// Reject a pipe by type without reading it or waiting for a writer, as the spec file watch does.
#[cfg(unix)]
#[test]
fn a_pipe_under_a_generations_name_is_refused_unread() {
    let dir = tempfile::tempdir().expect("a temp dir");
    pipe_at(&dir.path().join(name_of(1, "yaml")));
    let store = SpecStore::open(dir.path().to_owned()).expect("a generation's name");
    assert_eq!(store.kept, [at(1, YAML)]);

    let (answer, answered) = mpsc::channel();
    thread::spawn(move || {
        let _ = answer.send(store.read(at(1, YAML)));
    });
    let read = answered
        .recv_timeout(Duration::from_secs(5))
        .expect("the read answers: its open does not wait");
    let refused = read.expect_err("no regular file");
    assert_eq!(refused.to_string(), "the path leads to no regular file");
}

/// Read content and timestamps only from regular files. Neither read may follow a symlink.
#[cfg(unix)]
#[test]
fn only_a_regular_file_under_a_generations_name_is_read() {
    let dir = tempfile::tempdir().expect("a temp dir");
    let outside = tempfile::NamedTempFile::new().expect("a file outside the store");
    fs::write(outside.path(), "outside the store").expect("the file");
    symlink(outside.path(), dir.path().join(name_of(1, "yaml"))).expect("a link");
    pipe_at(&dir.path().join(name_of(2, "yaml")));
    fs::create_dir(dir.path().join(name_of(3, "yaml"))).expect("a directory");
    let store = SpecStore::open(dir.path().to_owned()).expect("the directory opens");
    assert_eq!(store.kept, [at(1, YAML), at(2, YAML), at(3, YAML)]);

    for (generation, kind) in [(1, LINK_NOT_FOLLOWED), (2, NOT_A_FILE), (3, NOT_A_FILE)] {
        let read = store
            .read(at(generation, YAML))
            .expect_err("no regular file");
        let written = store
            .written(at(generation, YAML))
            .expect_err("no regular file");
        assert_eq!(
            (read.to_string(), written.to_string()),
            (kind.to_owned(), kind.to_owned())
        );
    }
}

#[test]
fn a_refused_generation_goes_off_file_again() {
    let dir = tempfile::tempdir().expect("a temp dir");
    let mut store = SpecStore::open(dir.path().to_owned()).expect("an empty directory");
    for generation in [1, 2] {
        store
            .persist(at(generation, YAML), b"document")
            .expect("it persists");
    }
    store.forget().expect("the newest is removed");
    assert_eq!(store.kept, [at(1, YAML)]);
    assert_eq!(names(dir.path()), BTreeSet::from([name_of(1, "yaml")]));
}

#[test]
fn a_refused_generation_gone_from_file_is_taken_as_removed() {
    let dir = tempfile::tempdir().expect("a temp dir");
    let mut store = SpecStore::open(dir.path().to_owned()).expect("an empty directory");
    for generation in [1, 2] {
        store
            .persist(at(generation, YAML), b"document")
            .expect("it persists");
    }
    fs::remove_file(dir.path().join(name_of(2, "yaml"))).expect("another hand");
    store.forget().expect("the newest is gone already");
    assert_eq!(store.kept, [at(1, YAML)]);
}

/// Pruning treats a missing file as removed, so later applies need no retry for that generation.
#[test]
fn a_generation_gone_from_file_under_the_retained_ones_is_not_tried_again() {
    let dir = tempfile::tempdir().expect("a temp dir");
    let mut store = SpecStore::open(dir.path().to_owned()).expect("an empty directory");
    let count = u64::try_from(RETAINED).expect("a small count") + 1;
    for generation in 1..=count {
        store
            .persist(at(generation, YAML), b"document")
            .expect("it persists");
    }
    fs::remove_file(dir.path().join(name_of(1, "yaml"))).expect("another hand");
    let pruned = store.prune();
    assert!(matches!(pruned.as_slice(), [(1, Ok(()))]), "{pruned:?}");
    assert!(store.prune().is_empty(), "nothing is tried again");
    assert_eq!(store.kept.len(), RETAINED);
}

#[test]
fn a_write_the_directory_does_not_take_leaves_no_generation_behind() {
    let dir = tempfile::tempdir().expect("a temp dir");
    let inner = dir.path().join("store");
    fs::create_dir(&inner).expect("the directory");
    let mut store = SpecStore::open(inner.clone()).expect("an empty directory");
    store.persist(at(1, YAML), b"one").expect("it persists");
    fs::remove_dir_all(&inner).expect("the directory goes");

    store
        .persist(at(2, YAML), b"two")
        .expect_err("no directory takes the write");
    assert_eq!(store.kept, [at(1, YAML)]);
}

#[test]
fn a_file_past_the_size_bound_is_read_one_byte_past_it_and_no_further() {
    let dir = tempfile::tempdir().expect("a temp dir");
    let bound = usize::try_from(MAX_DOCUMENT_BYTES).expect("the bound fits");
    fs::write(dir.path().join(name_of(1, "yaml")), vec![b'#'; bound + 64]).expect("the file");
    let store = SpecStore::open(dir.path().to_owned()).expect("it opens");
    assert_eq!(store.read(at(1, YAML)).expect("it reads").len(), bound + 1);
}

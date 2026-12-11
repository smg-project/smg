//! The loop with notices: its rest behind a look that left the file at
//! rest, the look that a notice wakes, the slow look, and the look each
//! poll where no watch stands. On a held clock the notices are the case's
//! own ([`ByHand`]). The last cases run the directory's own watch over real
//! files, on the real clock.

use std::sync::atomic::AtomicBool;

use tokio::sync::mpsc::{channel, Receiver, Sender};

use super::*;

/// How long a burst of notices settles, as the directory's watch lets one.
pub(super) const SETTLE: Duration = Duration::from_millis(200);

/// Notices that a case sends by hand, of a watch that stands while the
/// case says so.
pub(super) struct ByHand {
    stands: Arc<AtomicBool>,
    /// Whether the next keep of the watch is told a notice, once: the
    /// case's word for a watch that is lost at that instant.
    told_at_keep: Arc<AtomicBool>,
    /// What a case runs at each keep of the watch, where it set one.
    at_keep: AtKeep,
    wake: Sender<()>,
    woken: Receiver<()>,
}

/// A case's own step at each keep of the watch.
type AtKeep = Arc<parking_lot::Mutex<Option<Box<dyn FnMut() + Send>>>>;

impl Notices for ByHand {
    const SLOW: Duration = SLOW_LOOK;

    fn kept(&mut self) -> bool {
        if self.told_at_keep.swap(false, Ordering::SeqCst) {
            self.wake.try_send(()).expect("room for one notice");
        }
        if let Some(step) = self.at_keep.lock().as_mut() {
            step();
        }
        self.stands.load(Ordering::SeqCst)
    }

    async fn noticed(&mut self) {
        if self.woken.recv().await.is_some() {
            sleep(SETTLE).await;
            self.clear();
        }
    }

    fn clear(&mut self) {
        while self.woken.try_recv().is_ok() {}
    }
}

/// A watch of a bed's file that runs with a case's own notices.
pub(super) struct ByHandRun {
    /// The instant of each look, on the held clock, since the run began.
    seen: Arc<parking_lot::Mutex<Vec<Duration>>>,
    /// The end the case sends its notices on.
    wake: Sender<()>,
    /// Whether the watch stands: the case's word.
    stands: Arc<AtomicBool>,
    /// Whether the next keep of the watch is told a notice: the case's
    /// word.
    told_at_keep: Arc<AtomicBool>,
    at_keep: AtKeep,
    stop: watch::Sender<bool>,
    watching: JoinSet<Result<(), JoinError>>,
}

impl ByHandRun {
    /// Starts the watch of `bed`'s file, with a directory's watch that
    /// stands or not as `stands` says. A loop that looks without end fails
    /// at the look past the case's bound.
    fn of(bed: &Bed, stands: bool) -> Self {
        Self::running(bed.start(), stands, |by_hand| by_hand)
    }

    /// [`ByHandRun::of`] over a watch that a case started, with the notices
    /// that `wrap` makes of the case's own.
    pub(super) fn running<N: Notices>(
        file: SpecFile,
        stands: bool,
        wrap: impl FnOnce(ByHand) -> N,
    ) -> Self {
        let began = tokio::time::Instant::now();
        let seen = Arc::new(parking_lot::Mutex::new(Vec::new()));
        let timed = {
            let seen = Arc::clone(&seen);
            move |path: &Path| {
                let mut seen = seen.lock();
                assert!(seen.len() < 64, "the loop looks without end");
                seen.push(began.elapsed());
                look(path)
            }
        };
        let (wake, woken) = channel(1);
        let stands = Arc::new(AtomicBool::new(stands));
        let told_at_keep = Arc::new(AtomicBool::new(false));
        let at_keep = AtKeep::default();
        let notices = ByHand {
            stands: Arc::clone(&stands),
            told_at_keep: Arc::clone(&told_at_keep),
            at_keep: Arc::clone(&at_keep),
            wake: wake.clone(),
            woken,
        };
        let (stop, stopped) = watch::channel(false);
        let mut watching = JoinSet::new();
        watching.spawn(file.run_noticing(stopped, timed, wrap(notices)));
        Self {
            seen,
            wake,
            stands,
            told_at_keep,
            at_keep,
            stop,
            watching,
        }
    }

    /// Runs `step` at each keep of the watch from here on.
    pub(super) fn at_keep(&self, step: impl FnMut() + Send + 'static) {
        *self.at_keep.lock() = Some(Box::new(step));
    }

    pub(super) fn seen(&self) -> Vec<Duration> {
        self.seen.lock().clone()
    }

    pub(super) fn notice(&self) {
        self.wake.try_send(()).expect("room for one notice");
    }

    /// Marks the next keep of the watch. The mark stands until a keep
    /// takes it ([`ByHandRun::marked_at_keep`]).
    pub(super) fn mark_at_keep(&self) {
        self.told_at_keep.store(true, Ordering::SeqCst);
    }

    /// Whether the mark still stands: no keep of the watch came since.
    pub(super) fn marked_at_keep(&self) -> bool {
        self.told_at_keep.load(Ordering::SeqCst)
    }

    pub(super) async fn end(mut self) {
        self.stop.send_replace(true);
        ended(&mut self.watching)
            .await
            .expect("the loop's last join");
    }
}

/// A watch rests behind a look that found the file as it was last read: no
/// look comes, however many polls pass. An edit that no notice tells is
/// taken by the slow look, which comes its period behind the last look,
/// and by the look a poll behind that one, which reads the file.
#[tokio::test(start_paused = true)]
async fn a_watch_at_rest_takes_no_look_until_the_slow_look() {
    let bed = bed(LEAST_LOAD.as_bytes());
    let run = ByHandRun::of(&bed, true);
    sleep(POLL * 3 / 2).await;
    assert_eq!(
        run.seen(),
        [POLL],
        "the first look, a poll behind the start"
    );

    replace(&bed.path, RANDOM.as_bytes());
    sleep(POLL * 20).await;
    assert_eq!(run.seen(), [POLL], "no look at rest");

    sleep(ByHand::SLOW - POLL * 20).await;
    assert_eq!(run.seen(), [POLL, POLL + ByHand::SLOW], "the slow look");
    sleep(POLL).await;
    let read = 2 * POLL + ByHand::SLOW;
    assert_eq!(run.seen(), [POLL, POLL + ByHand::SLOW, read, read]);
    assert_eq!(bed.generation(), 2);
    run.end().await;
}

/// A notice wakes a look once its burst has settled, and the look a poll
/// behind it reads the file: an edit is in force a settle and a poll
/// behind its notice.
#[tokio::test(start_paused = true)]
async fn a_notice_wakes_a_look_and_the_look_a_poll_behind_it_reads_the_file() {
    let bed = bed(LEAST_LOAD.as_bytes());
    let run = ByHandRun::of(&bed, true);
    sleep(POLL * 5).await;
    assert_eq!(run.seen(), [POLL]);

    replace(&bed.path, RANDOM.as_bytes());
    run.notice();
    sleep(SETTLE / 2).await;
    assert_eq!(run.seen(), [POLL], "the burst settles first");
    sleep(SETTLE).await;
    let woken = 5 * POLL + SETTLE;
    assert_eq!(run.seen(), [POLL, woken]);
    assert_eq!(bed.generation(), 1, "a moved file is not read at once");

    sleep(POLL).await;
    assert_eq!(run.seen(), [POLL, woken, woken + POLL, woken + POLL]);
    assert_eq!(bed.generation(), 2);
    run.end().await;
}

/// Two looks are never closer than a poll: a notice that comes right
/// behind a look waits the poll out.
#[tokio::test(start_paused = true)]
async fn a_notice_right_behind_a_look_waits_the_poll_out() {
    let bed = bed(LEAST_LOAD.as_bytes());
    let run = ByHandRun::of(&bed, true);
    sleep(POLL + SETTLE / 4).await;
    assert_eq!(run.seen(), [POLL]);

    run.notice();
    sleep(POLL / 2).await;
    assert_eq!(run.seen(), [POLL], "no look closer than a poll");
    sleep(POLL / 2).await;
    assert_eq!(run.seen(), [POLL, 2 * POLL]);
    run.end().await;
}

/// Where the system refuses the watch, the look comes each poll, as with
/// no notices. The watch is tried again at each look: once it stands, the
/// look behind its start leaves the file at rest, and the watch rests.
#[tokio::test(start_paused = true)]
async fn a_refused_watch_leaves_the_look_each_poll_until_it_stands() {
    let bed = bed(LEAST_LOAD.as_bytes());
    let run = ByHandRun::of(&bed, false);
    sleep(POLL * 7 / 2).await;
    assert_eq!(run.seen(), [POLL, 2 * POLL, 3 * POLL]);

    run.stands.store(true, Ordering::SeqCst);
    sleep(POLL * 10).await;
    assert_eq!(
        run.seen(),
        [POLL, 2 * POLL, 3 * POLL, 4 * POLL],
        "one look behind the watch's start, and then the rest"
    );
    run.end().await;
}

/// A watch that is lost wakes its loop once more, as the directory's watch
/// does where its directory goes away. From then on the look comes each
/// poll.
#[tokio::test(start_paused = true)]
async fn a_lost_watch_brings_the_look_each_poll_back() {
    let bed = bed(LEAST_LOAD.as_bytes());
    let run = ByHandRun::of(&bed, true);
    sleep(POLL * 5).await;
    assert_eq!(run.seen(), [POLL]);

    run.stands.store(false, Ordering::SeqCst);
    run.notice();
    sleep(POLL * 7 / 2).await;
    let woken = 5 * POLL + SETTLE;
    assert_eq!(
        run.seen(),
        [
            POLL,
            woken,
            woken + POLL,
            woken + 2 * POLL,
            woken + 3 * POLL
        ]
    );
    run.end().await;
}

/// A notice that comes while a step keeps its watch is not dropped with the
/// notices of before: it may be the one word of a watch that is lost at that
/// instant. The next look comes a poll behind, not at the slow look.
#[tokio::test(start_paused = true)]
async fn a_notice_told_while_the_watch_is_kept_wakes_the_next_look() {
    let bed = bed(LEAST_LOAD.as_bytes());
    let run = ByHandRun::of(&bed, true);
    run.told_at_keep.store(true, Ordering::SeqCst);
    sleep(POLL * 3 / 2).await;
    assert_eq!(run.seen(), [POLL]);

    sleep(POLL).await;
    assert_eq!(
        run.seen(),
        [POLL, 2 * POLL],
        "the look that the kept notice woke, a poll behind the first"
    );
    sleep(POLL * 10).await;
    assert_eq!(run.seen(), [POLL, 2 * POLL], "and then the rest");
    run.end().await;
}

/// The real clock's wait until `met`, ten seconds at most.
pub(super) async fn until(what: &str, met: impl Fn() -> bool) {
    for _ in 0..1_000 {
        if met() {
            return;
        }
        sleep(Duration::from_millis(10)).await;
    }
    panic!("{what}: not within ten seconds");
}

/// A watch of the file at `path` over `bed`'s door, with the directory's
/// own watch, as the product runs it: the count of its looks, and its ends.
pub(super) struct Watched {
    looks: Arc<AtomicUsize>,
    stop: watch::Sender<bool>,
    watching: JoinSet<Result<(), JoinError>>,
}

impl Watched {
    fn of(bed: &Bed, path: &Path) -> Self {
        let file = SpecFile::start(path.to_path_buf(), Arc::clone(&bed.generations));
        let file = file.expect("a valid document");
        let notices = DirectoryNotices::of(path.to_path_buf());
        Self::over(|stopped, counted| file.run_noticing(stopped, counted, notices))
    }

    /// The watch that `run` starts with the stop's end and a look that
    /// counts itself.
    pub(super) fn over<F>(run: impl FnOnce(watch::Receiver<bool>, CountedLook) -> F) -> Self
    where
        F: Future<Output = Result<(), JoinError>> + Send + 'static,
    {
        let looks = Arc::new(AtomicUsize::new(0));
        let counted: CountedLook = {
            let looks = Arc::clone(&looks);
            Box::new(move |path: &Path| {
                looks.fetch_add(1, Ordering::SeqCst);
                look(path)
            })
        };
        let (stop, stopped) = watch::channel(false);
        let mut watching = JoinSet::new();
        watching.spawn(run(stopped, counted));
        Self {
            looks,
            stop,
            watching,
        }
    }

    pub(super) fn looks(&self) -> usize {
        self.looks.load(Ordering::SeqCst)
    }

    /// Waits until the watch rests: no look comes for more than two polls.
    /// A loop with no notices looks twice in that time.
    pub(super) async fn rests(&self) {
        until("the first look", || self.looks() >= 1).await;
        for _ in 0..8 {
            let before = self.looks();
            sleep(POLL * 9 / 4).await;
            if self.looks() == before {
                return;
            }
        }
        panic!("the watch does not rest: it looks on, poll after poll");
    }

    pub(super) async fn end(mut self) {
        self.stop.send_replace(true);
        ended(&mut self.watching)
            .await
            .expect("the loop's last join");
    }
}

/// The file system's look, counted by a [`Watched`].
pub(super) type CountedLook = Box<dyn FnMut(&Path) -> Seen + Send>;

/// A rename of a finished file over the watched one wakes the watch: the
/// edit is in force long before the slow look could find it.
#[tokio::test]
async fn a_rename_over_the_file_wakes_the_watch() {
    let bed = bed(LEAST_LOAD.as_bytes());
    let watched = Watched::of(&bed, &bed.path);
    watched.rests().await;

    replace(&bed.path, RANDOM.as_bytes());
    until("the renamed file in force", || bed.generation() == 2).await;
    watched.end().await;
}

/// An edit in place that keeps the file's size wakes the watch too: the
/// file system tells the write, and the look finds the file's times moved.
#[tokio::test]
async fn an_edit_in_place_of_the_same_size_wakes_the_watch() {
    let longest = LEAST_LOAD.len().max(RANDOM.len());
    let padded = |document: &str| format!("{document}#{}\n", "-".repeat(longest - document.len()));
    let (first, second) = (padded(LEAST_LOAD), padded(RANDOM));
    assert_eq!(first.len(), second.len());
    let bed = bed(first.as_bytes());
    let watched = Watched::of(&bed, &bed.path);
    watched.rests().await;

    fs::write(&bed.path, second).expect("the edit in place");
    until("the edited file in force", || bed.generation() == 2).await;
    watched.end().await;
}

/// A mounted ConfigMap's update wakes the watch: the file is a link into a
/// version's directory through `..data`, and the update renames a new link
/// over `..data`, never touching the file's own name.
#[cfg(unix)]
#[tokio::test]
async fn a_configmaps_link_swap_wakes_the_watch() {
    use std::os::unix::fs::symlink;

    let bed = bed(LEAST_LOAD.as_bytes());
    let mount = bed.dir.path().join("mount");
    for (version, document) in [("..v1", LEAST_LOAD), ("..v2", RANDOM)] {
        fs::create_dir_all(mount.join(version)).expect("a version's directory");
        fs::write(mount.join(version).join("policy.yaml"), document).expect("its file");
    }
    symlink("..v1", mount.join("..data")).expect("the data link");
    symlink("..data/policy.yaml", mount.join("policy.yaml")).expect("the file's link");
    let watched = Watched::of(&bed, &mount.join("policy.yaml"));
    watched.rests().await;

    symlink("..v2", mount.join("..data_tmp")).expect("the next link");
    fs::rename(mount.join("..data_tmp"), mount.join("..data")).expect("the swap");
    until("the swapped file in force", || bed.generation() == 2).await;
    watched.end().await;
}

/// A swap of any link of the directory that the file is read through wakes
/// the watch, whatever the link's name: the file is a link into a version's
/// directory through `data`, and the update renames a new link over `data`.
#[cfg(unix)]
#[tokio::test]
async fn a_swap_of_a_link_that_the_file_is_read_through_wakes_the_watch() {
    use std::os::unix::fs::symlink;

    let bed = bed(LEAST_LOAD.as_bytes());
    let mount = bed.dir.path().join("mount");
    for (version, document) in [("v1", LEAST_LOAD), ("v2", RANDOM)] {
        fs::create_dir_all(mount.join(version)).expect("a version's directory");
        fs::write(mount.join(version).join("policy.yaml"), document).expect("its file");
    }
    symlink("v1", mount.join("data")).expect("the data link");
    symlink("data/policy.yaml", mount.join("policy.yaml")).expect("the file's link");
    let watched = Watched::of(&bed, &mount.join("policy.yaml"));
    watched.rests().await;

    symlink("v2", mount.join("next")).expect("the next link");
    fs::rename(mount.join("next"), mount.join("data")).expect("the swap");
    until("the swapped file in force", || bed.generation() == 2).await;
    watched.end().await;
}

/// A link in the file's path that is swapped names another directory, and
/// nothing tells the watch that stands: it is on the directory of before.
/// The next keep of the watch, which the slow look brings, starts it on the
/// directory that the path names now, and an edit there is told.
#[cfg(unix)]
#[tokio::test]
async fn a_swapped_link_in_the_files_path_has_its_new_directory_watched() {
    use std::os::unix::fs::symlink;

    let bed = bed(LEAST_LOAD.as_bytes());
    let releases = bed.dir.path().join("releases");
    for version in ["v1", "v2"] {
        fs::create_dir_all(releases.join(version)).expect("a release's directory");
        fs::write(releases.join(version).join("policy.yaml"), LEAST_LOAD).expect("its file");
    }
    let current = bed.dir.path().join("current");
    symlink("releases/v1", &current).expect("the link in the path");
    let mut notices = DirectoryNotices::of(current.join("policy.yaml"));
    assert!(notices.kept(), "a watch on the first release's directory");

    let next = bed.dir.path().join("next");
    symlink("releases/v2", &next).expect("the next link");
    fs::rename(&next, &current).expect("the swap");
    assert!(
        notices.kept(),
        "a watch on the directory the path names now"
    );
    notices.clear();
    replace(&releases.join("v2").join("policy.yaml"), RANDOM.as_bytes());
    let told = tokio::time::timeout(Duration::from_secs(10), notices.noticed()).await;
    assert!(told.is_ok(), "the edit in the new directory is told");
}

/// A link that names its target from the root is followed as one that
/// names it from the directory: the file is a link to `active.yaml` by
/// that file's whole path, and an edit of `active.yaml` in place names
/// that file alone.
#[cfg(unix)]
#[tokio::test]
async fn an_edit_through_an_absolute_link_into_the_directory_wakes_the_watch() {
    use std::os::unix::fs::symlink;

    let bed = bed(LEAST_LOAD.as_bytes());
    let conf = bed.dir.path().join("conf");
    fs::create_dir(&conf).expect("the file's directory");
    fs::write(conf.join("active.yaml"), LEAST_LOAD).expect("the link's target");
    symlink(conf.join("active.yaml"), conf.join("policy.yaml")).expect("the absolute link");
    let watched = Watched::of(&bed, &conf.join("policy.yaml"));
    watched.rests().await;

    fs::write(conf.join("active.yaml"), RANDOM).expect("the edit in place");
    until("the edited file in force", || bed.generation() == 2).await;
    watched.end().await;
}

/// A link may name the file's directory by another of its names: the file
/// is a link to `active.yaml` through `alias`, a link to the directory. The
/// walk follows it as the system does, and an edit of `active.yaml` in
/// place wakes the watch.
#[cfg(unix)]
#[tokio::test]
async fn an_edit_through_a_link_by_another_name_of_the_directory_wakes_the_watch() {
    use std::os::unix::fs::symlink;

    let bed = bed(LEAST_LOAD.as_bytes());
    let (conf, alias) = (bed.dir.path().join("conf"), bed.dir.path().join("alias"));
    fs::create_dir(&conf).expect("the file's directory");
    symlink(&conf, &alias).expect("another name of the directory");
    fs::write(conf.join("active.yaml"), LEAST_LOAD).expect("the link's target");
    symlink(alias.join("active.yaml"), conf.join("policy.yaml")).expect("the file's link");
    let watched = Watched::of(&bed, &conf.join("policy.yaml"));
    watched.rests().await;

    fs::write(conf.join("active.yaml"), RANDOM).expect("the edit in place");
    until("the edited file in force", || bed.generation() == 2).await;
    watched.end().await;
}

/// A link that leaves the directory and comes back is followed too: each
/// name that the system looks up in the directory on the way is watched,
/// and no name of another directory is.
#[cfg(unix)]
#[test]
fn a_link_out_of_the_directory_and_back_names_what_it_reads_there() {
    use std::os::unix::fs::symlink;

    let dir = tempfile::tempdir().expect("a directory");
    let (conf, out) = (dir.path().join("conf"), dir.path().join("out"));
    for made in [&conf, &out] {
        fs::create_dir(made).expect("a directory of the case");
    }
    fs::write(conf.join("active.yaml"), LEAST_LOAD).expect("the file at the end");
    symlink("../conf/active.yaml", out.join("back")).expect("the link back");
    symlink("../out/back", conf.join("policy.yaml")).expect("the link out");
    let watched = WatchedAt::of(&conf.join("policy.yaml"));
    assert_eq!(watched.names, ["policy.yaml", "active.yaml"]);
}

/// A directory above the file that is moved aside and made again leaves
/// the file's path as it was, and nothing tells the watch that stands: it
/// is on the directory moved aside. The next keep of the watch, which the
/// slow look brings, finds the path to name another inode and starts the
/// watch there: an edit in the new directory is told.
#[cfg(unix)]
#[tokio::test]
async fn a_directory_above_the_file_that_is_made_again_has_its_new_directory_watched() {
    let bed = bed(LEAST_LOAD.as_bytes());
    let (release, aside) = (bed.dir.path().join("release"), bed.dir.path().join("aside"));
    let conf = release.join("conf");
    fs::create_dir_all(&conf).expect("the file's directory");
    fs::write(conf.join("policy.yaml"), LEAST_LOAD).expect("the file");
    let mut notices = DirectoryNotices::of(conf.join("policy.yaml"));
    assert!(notices.kept(), "a watch on the first directory");

    fs::rename(&release, &aside).expect("the directory above moved aside");
    fs::create_dir_all(&conf).expect("the directory made again");
    fs::write(conf.join("policy.yaml"), LEAST_LOAD).expect("its file");
    assert!(
        notices.kept(),
        "a watch on the directory the path names now"
    );
    notices.clear();
    replace(&conf.join("policy.yaml"), RANDOM.as_bytes());
    let told = tokio::time::timeout(Duration::from_secs(10), notices.noticed()).await;
    assert!(told.is_ok(), "the edit in the new directory is told");
}

/// A chain of links is followed as far as the system's own bound and no
/// further: a longer one names no file that a look reads.
#[cfg(unix)]
#[test]
fn a_chain_of_links_is_followed_as_far_as_the_systems_bound() {
    use std::os::unix::fs::symlink;

    let dir = tempfile::tempdir().expect("a directory");
    // Resolved, so that no link above the chain spends a hop of the bound.
    let root = dir.path().canonicalize().expect("the directory resolved");
    for at in 0..LINK_HOPS + 10 {
        let (link, target) = (format!("link-{at}"), format!("link-{}", at + 1));
        symlink(target, root.join(link)).expect("a link of the chain");
    }
    let watched = WatchedAt::of(&root.join("link-0"));
    assert_eq!(
        watched.names.len(),
        LINK_HOPS + 1,
        "the file's name, and one name a hop"
    );
}

/// The walk knows the file's directory as it is written, and by what the
/// system resolves it to where the two differ: on Windows a resolved path
/// bears another prefix than a path as written. The rule is one on every
/// system. It is held here by another writing of a directory that every
/// Unix has, a link to it: a rule cut down to the comparison fails here.
#[cfg(unix)]
#[test]
fn a_directory_written_another_way_is_known_by_what_it_resolves_to() {
    use std::os::unix::fs::symlink;

    let dir = tempfile::tempdir().expect("a directory");
    let (conf, other) = (dir.path().join("conf"), dir.path().join("other"));
    fs::create_dir(&conf).expect("the file's directory");
    fs::create_dir(&other).expect("another directory");
    let alias = dir.path().join("alias");
    symlink(&conf, &alias).expect("a link to the directory");
    let own = conf.canonicalize().expect("the directory resolved");
    assert!(WatchedAt::stands_in(&own, &own));
    assert!(WatchedAt::stands_in(&alias, &own));
    assert!(!WatchedAt::stands_in(&other, &own));
    assert!(!WatchedAt::stands_in(&dir.path().join("gone"), &own));
}

/// A directory that goes away takes its watch with it: the file is told as
/// one that cannot be read, once, and looked at each poll. When the
/// directory is back the look finds the file, and the watch stands again:
/// the loop rests, and the next edit wakes it.
#[tokio::test]
async fn a_directory_that_goes_away_is_watched_again_when_it_is_back() {
    let bed = bed(LEAST_LOAD.as_bytes());
    let (conf, gone) = (bed.dir.path().join("conf"), bed.dir.path().join("gone"));
    fs::create_dir(&conf).expect("the file's directory");
    let path = conf.join("policy.yaml");
    fs::write(&path, LEAST_LOAD).expect("the file");
    let watched = Watched::of(&bed, &path);
    watched.rests().await;

    fs::rename(&conf, &gone).expect("the directory goes away");
    until("the lost file told", || bed.rejected() == 1).await;
    assert_eq!(bed.generation(), 1, "the running generation stays");

    fs::rename(&gone, &conf).expect("the directory is back");
    watched.rests().await;
    assert_eq!(bed.rejected(), 1, "told once");

    replace(&path, RANDOM.as_bytes());
    until("the edit behind the new watch in force", || {
        bed.generation() == 2
    })
    .await;
    watched.end().await;
}

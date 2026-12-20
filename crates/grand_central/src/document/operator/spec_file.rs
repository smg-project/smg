//! Controller startup and watches for policy spec files. Hosts running their own
//! engine read the file themselves before starting a [`SpecFileWatch`].
//!
//! Follow symlinks, including mounted ConfigMap links. If the path check finds a
//! non-regular file, reject it unopened. A mount can remove a version directory mid-read.
//! Recheck the path before accepting a file's bytes or read error. If it moved,
//! discard either result. Startup retries up to its attempt limit.
//!
//! Each watch look reads the file at most once. Pair the resolved identity with
//! a digest to detect same-size edits within one timestamp tick. Before handing
//! a change to the [`Door`], wait for matching looks at least a [`POLL`] apart,
//! measured from the end of the previous look.
//!
//! Under a shared lease, followers also watch. [`Door::shown`] lets the controller order
//! file changes against replicated generations without applying the file. See [`SpecFile`]
//! for when a new leader must reconsider an unchanged file.
//!
//! With `fs-watch`, directory notices can wake a resting watch. `SLOW_LOOK` covers
//! silent file systems, targets edited outside the directory and single-file mounts
//! whose notices go to the source directory. Without a working watch, poll each second.

#[cfg(feature = "fs-watch")]
use std::{ffi::OsString, path::Component};
use std::{
    fs,
    future::Future,
    io::{self, Read},
    path::{Path, PathBuf},
    sync::Arc,
    time::{Duration, SystemTime},
};

use sha2::{Digest as _, Sha256};
#[cfg(feature = "fs-watch")]
use smg_service_discovery::fs_watch::{directory_of, settle, DirectoryWatch};
#[cfg(feature = "fs-watch")]
use tokio::sync::mpsc;
use tokio::{
    sync::watch,
    task::JoinError,
    time::{sleep, sleep_until, Instant},
};
use tracing::{debug, error, info, warn};

use super::{spec_store::NOT_A_FILE, ApplyOutcome, Format, SpecRejected, MAX_DOCUMENT_BYTES};
use crate::{
    document::spec::{AppliedSpec, PolicySpec},
    engine::InProcess,
    store::StaleGeneration,
};

/// A watch may publish bytes only under the lead sampled before the read.
/// This prevents overlapping looks on two replicas from applying one file
/// under two generation numbers.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum Leading {
    /// A replica alone under its lease or a host with its own engine always leads.
    Alone,
    /// A replica under a shared lease, whose fence showed this term.
    #[cfg(feature = "controller")]
    Term(u64),
}

/// The controller's generation manager under its lease, or a host's [`HostDoor`].
pub(crate) trait Door: Send + Sync {
    /// The current lead, or `None` for a follower.
    fn lead(&self) -> Option<Leading>;

    /// Offer any deferred startup document when the first lead opens.
    fn deferred_now(&self);

    /// The door's count of takes of its lead.
    fn takes(&self) -> u64;

    /// Subscribe to [`Self::takes`], or return `None` for a door that never takes leadership.
    #[cfg(feature = "controller")]
    fn taken(&self) -> Option<watch::Receiver<u64>> {
        None
    }

    /// Has the file's document stood on this replica since the source handed it over?
    fn source_stood(&self) -> bool;

    /// A follower checks the document and can retain its digest and generation line.
    /// It neither applies nor keeps the bytes. `None` reports a file that could not be read,
    /// including on a leader. Followers leave rejection counts to a leader.
    fn shown(&self, document: Option<&[u8]>, format: Format);

    /// Apply the controller's first document or defer it until the replica leads.
    ///
    /// # Errors
    ///
    /// The refusal of a document that does not run: it refuses the start.
    #[cfg(feature = "controller")]
    fn start_with(&self, document: Vec<u8>, format: Format) -> Result<(), SpecRejected>;

    /// Applies `document`, read under `lead`.
    ///
    /// # Errors
    ///
    /// Why the document was not applied: the running generation stays.
    fn apply_under(
        &self,
        lead: Option<Leading>,
        document: Vec<u8>,
        format: Format,
    ) -> Result<ApplyOutcome, SpecRejected>;

    /// Tells a rejected state of the file: one event and one count.
    fn reject(&self, rejected: SpecRejected) -> SpecRejected;

    /// Return `most` or a shorter delay if a deferred document's lead opens sooner.
    fn nap(&self, most: Duration) -> Duration;
}

pub(crate) const POLL: Duration = Duration::from_secs(1);

/// At rest without a notice, use the discovery file provider's default period.
#[cfg(any(test, feature = "fs-watch"))]
pub(crate) const SLOW_LOOK: Duration = Duration::from_secs(30);

/// Attempts before startup refuses a file that keeps moving.
#[cfg(feature = "controller")]
const START_READS: usize = 3;

const RESTLESS_LOOKS: u32 = 5;

#[derive(Clone, Debug, Eq, PartialEq)]
enum Seen {
    File(Identity),
    /// Identity lookup failed. The error text distinguishes states.
    Unreadable(String),
}

impl Seen {
    /// No state of the file. No look answers it: a look's error has a text.
    fn none_read() -> Self {
        Self::Unreadable(String::new())
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
struct Identity {
    resolved: PathBuf,
    len: u64,
    modified: Option<SystemTime>,
    #[cfg(unix)]
    inode: Inode,
}

#[cfg(unix)]
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
struct Inode {
    device: u64,
    number: u64,
    changed: (i64, i64),
}

fn look(path: &Path) -> Seen {
    match identity(path) {
        Ok(identity) => Seen::File(identity),
        Err(error) => Seen::Unreadable(error.to_string()),
    }
}

fn identity(path: &Path) -> io::Result<Identity> {
    let resolved = fs::canonicalize(path)?;
    let metadata = fs::metadata(&resolved)?;
    Identity::from_metadata(resolved, &metadata)
}

impl Identity {
    fn from_metadata(resolved: PathBuf, metadata: &fs::Metadata) -> io::Result<Self> {
        if !metadata.is_file() {
            return Err(io::Error::other(NOT_A_FILE));
        }
        Ok(Self {
            len: metadata.len(),
            modified: metadata.modified().ok(),
            #[cfg(unix)]
            inode: {
                use std::os::unix::fs::MetadataExt;
                Inode {
                    device: metadata.dev(),
                    number: metadata.ino(),
                    changed: (metadata.ctime(), metadata.ctime_nsec()),
                }
            },
            resolved,
        })
    }
}

/// A regular file can be replaced before open. A pipe could block startup indefinitely
/// waiting for a writer. A session leader without a controlling terminal could acquire
/// one by opening a terminal device before we can check its type.
#[cfg(any(target_os = "linux", target_os = "macos"))]
fn open(path: &Path) -> io::Result<fs::File> {
    use rustix::fs::{Mode, OFlags};

    let flags = OFlags::RDONLY | OFlags::NONBLOCK | OFlags::NOCTTY | OFlags::CLOEXEC;
    let opened = rustix::io::retry_on_intr(|| rustix::fs::open(path, flags, Mode::empty()))?;
    Ok(opened.into())
}

/// Other targets use a plain open after the path check finds a regular file.
#[cfg(not(any(target_os = "linux", target_os = "macos")))]
fn open(path: &Path) -> io::Result<fs::File> {
    fs::File::open(path)
}

/// `None` means the file moved. Check the opened descriptor against the path's identity
/// before and after reading. Skip non-regular descriptors, since a pipe or terminal
/// could block on a writer. Reject a known oversized file without opening it.
fn read(identity: &Identity) -> Option<Result<Vec<u8>, SpecRejected>> {
    read_with(identity, fs::File::metadata, read_to_bound)
}

/// Inject descriptor operations so tests can observe reads and fail metadata calls.
fn read_with(
    identity: &Identity,
    mut metadata: impl FnMut(&fs::File) -> io::Result<fs::Metadata>,
    read_bytes: impl FnOnce(&fs::File, &mut Vec<u8>) -> io::Result<usize>,
) -> Option<Result<Vec<u8>, SpecRejected>> {
    if identity.len > MAX_DOCUMENT_BYTES {
        return Some(Err(SpecRejected::TooLarge(identity.len)));
    }
    let unreadable = |error: io::Error| SpecRejected::Unreadable(error.to_string());
    let file = match open(&identity.resolved) {
        Ok(file) => file,
        Err(error) => {
            if matches!(
                error.kind(),
                io::ErrorKind::NotFound | io::ErrorKind::NotADirectory
            ) {
                return None;
            }
            return Some(Err(unreadable(error)));
        }
    };
    let before = match metadata(&file) {
        Ok(metadata) => metadata,
        Err(error) => return Some(Err(unreadable(error))),
    };
    let opened = Identity::from_metadata(identity.resolved.clone(), &before).ok()?;
    if opened != *identity {
        return None;
    }
    let mut bytes = Vec::with_capacity(usize::try_from(identity.len).unwrap_or(0));
    let document = read_bytes(&file, &mut bytes)
        .map(|_| bytes)
        .map_err(unreadable);
    let after = match metadata(&file) {
        Ok(metadata) => metadata,
        Err(error) => return Some(Err(unreadable(error))),
    };
    let after = Identity::from_metadata(identity.resolved.clone(), &after).ok()?;
    (after == opened).then_some(document)
}

/// Read up to one extra byte so the door can reject an oversized stream of unknown
/// length by size, even if its truncated prefix would parse. Growth that changes
/// the file's identity invalidates the read.
fn read_to_bound(file: &fs::File, bytes: &mut Vec<u8>) -> io::Result<usize> {
    file.take(MAX_DOCUMENT_BYTES + 1).read_to_end(bytes)
}

fn digest_of(bytes: &[u8]) -> [u8; 32] {
    Sha256::digest(bytes).into()
}

#[derive(Debug, Eq, PartialEq)]
enum Look {
    Same,
    Settling,
    Restless,
    /// A follower showed the state to the door (see [`Door::shown`]).
    Shown,
    /// Leadership ended or changed terms during the look. Keep the state unread for retry.
    /// The number is the standing generation ([`ApplyOutcome::Waits`]).
    Waits(u64),
    Read(Result<ApplyOutcome, SpecRejected>),
    /// The file stood but the read failed. Retry at the next look, even on a follower.
    Unread(SpecRejected),
}

/// What was told of the pending state's read error: to the door under a lead, and in a
/// standby's log since a lead last looked.
#[derive(Default)]
struct Unread {
    leader: Option<(Leading, String)>,
    standby: Option<String>,
}

/// Only a leader reconsiders an unchanged state. It does so when [`Door::source_stood`]
/// is false and either a take came after its last leader read or a follower last showed
/// the state.
/// The latter covers leadership regained by renewal without a take. This rule keeps
/// a lagging mount from restoring an older document.
/// A rejected file state counts once while it stands under one lead.
pub(crate) struct SpecFile {
    path: PathBuf,
    format: Format,
    door: Arc<dyn Door>,
    /// Last state recorded at startup, by a leader or by a follower, paired with `read_digest`.
    read: Seen,
    read_digest: Option<[u8; 32]>,
    /// Take count at startup or the last leader read.
    took: u64,
    /// The lead of the last leader read.
    read_under: Option<Leading>,
    /// A follower last showed this state and no leader has processed it since.
    shown: bool,
    /// Pending identity or lookup error, with the digest if bytes were read.
    moved: Option<(Seen, Option<[u8; 32]>)>,
    unsettled: u32,
    unread: Option<Unread>,
}

impl SpecFile {
    /// Hand the controller's file to [`Door::start_with`]. An unreadable, oversized,
    /// persistently moving or invalid file prevents startup under either lease.
    ///
    /// A replica alone applies its first document at startup. Under a shared lease it
    /// validates without applying and follows the leader's log. At the first take or when
    /// that lead opens, [`Door::deferred_now`] can apply the startup bytes only if no
    /// generation stands. The watch reconsiders the current file as described on [`Self`].
    #[cfg(feature = "controller")]
    pub(crate) fn start(
        path: PathBuf,
        door: Arc<impl Door + 'static>,
    ) -> Result<Self, SpecRejected> {
        Self::start_looking(path, door, look)
    }

    #[cfg(feature = "controller")]
    fn start_looking(
        path: PathBuf,
        door: Arc<impl Door + 'static>,
        look: impl FnMut(&Path) -> Seen,
    ) -> Result<Self, SpecRejected> {
        Self::start_reading(path, door, look, read)
    }

    /// Start with no recorded state so an edit since the host's startup read can take effect.
    fn watching(path: PathBuf, door: Arc<dyn Door>) -> Self {
        Self {
            format: Format::of(&path),
            path,
            door,
            read: Seen::none_read(),
            read_digest: None,
            took: 0,
            read_under: None,
            shown: false,
            moved: None,
            unsettled: 0,
            unread: None,
        }
    }

    #[cfg(feature = "controller")]
    fn start_reading(
        path: PathBuf,
        door: Arc<impl Door + 'static>,
        mut look: impl FnMut(&Path) -> Seen,
        mut read: impl FnMut(&Identity) -> Option<Result<Vec<u8>, SpecRejected>>,
    ) -> Result<Self, SpecRejected> {
        let format = Format::of(&path);
        for _ in 0..START_READS {
            let found = look(&path);
            let document = match &found {
                Seen::File(identity) => read(identity),
                Seen::Unreadable(error) => Some(Err(SpecRejected::Unreadable(error.clone()))),
            };
            let Some(document) = document else {
                continue;
            };
            if look(&path) == found {
                let document = document?;
                let read_digest = Some(digest_of(&document));
                door.start_with(document, format)?;
                let took = door.takes();
                return Ok(Self {
                    path,
                    format,
                    door,
                    read: found,
                    read_digest,
                    took,
                    read_under: None,
                    shown: false,
                    moved: None,
                    unsettled: 0,
                    unread: None,
                });
            }
        }
        Err(SpecRejected::Unreadable(format!(
            "the file moved under each of {START_READS} reads"
        )))
    }

    /// The loop enforces the poll interval. Tests can supply consecutive looks without a clock.
    fn poll_looking(&mut self, mut look: impl FnMut(&Path) -> Seen) -> Look {
        self.poll_reading(&mut look, read)
    }

    fn poll_reading(
        &mut self,
        mut look: impl FnMut(&Path) -> Seen,
        mut read: impl FnMut(&Identity) -> Option<Result<Vec<u8>, SpecRejected>>,
    ) -> Look {
        // Offer any deferred startup document before processing this look's file.
        let lead = self.door.lead();
        self.door.deferred_now();
        let now = look(&self.path);
        let takes = self.door.takes();
        // A fence shows a take's term ahead of its count; a lead alone has only the count.
        let taken = takes != self.took && (lead == Some(Leading::Alone) || lead != self.read_under);
        let again = lead.is_some() && (self.shown || taken) && !self.door.source_stood();
        // Settling requires the same identity or lookup error. When bytes are available,
        // their digest must also match. A read error on a stable file preserves any pending digest.
        let document = match &now {
            Seen::Unreadable(error) => Err(SpecRejected::Unreadable(error.clone())),
            Seen::File(identity) => match read(identity) {
                Some(document) => document,
                None => {
                    // Keep the pending state only if it belongs to this identity.
                    if self.moved.as_ref().is_none_or(|(seen, _)| *seen != now) {
                        self.moved = None;
                        self.unread = None;
                    }
                    return self.settling(lead.is_some());
                }
            },
        };
        let failed = matches!(
            (&now, &document),
            (Seen::File(_), Err(SpecRejected::Unreadable(_)))
        );
        let digest = document.as_deref().ok().map(digest_of);
        if !failed && now == self.read && digest == self.read_digest && !again {
            self.moved = None;
            self.unsettled = 0;
            self.unread = None;
            return Look::Same;
        }
        let stood = self.moved.as_ref().is_some_and(|(seen, pending)| {
            *seen == now && (digest.is_none() || *pending == digest)
        });
        if !stood {
            self.moved = Some((now, digest));
            self.unread = None;
            return self.settling(lead.is_some());
        }
        if matches!(now, Seen::File(_)) {
            let after = look(&self.path);
            if after != now {
                self.moved = None;
                self.unread = None;
                return self.settling(lead.is_some());
            }
        }
        // A failed lookup or an oversized file is a state. A read can fail even on a
        // stable file (e.g. descriptor exhaustion), so retry while the error repeats.
        if let (Seen::File(_), Err(SpecRejected::Unreadable(error))) = (&now, &document) {
            self.unsettled = 0;
            // Keep the last state and the door's verdict only at the same identity.
            // Otherwise a return to the old file must count as a change.
            if now != self.read {
                self.read = Seen::none_read();
                self.read_digest = None;
                self.door.shown(None, self.format);
            }
            let failed = SpecRejected::Unreadable(error.clone());
            let unread = self.unread.get_or_insert_default();
            let Some(leading) = lead else {
                if unread.standby.as_ref() != Some(error) {
                    debug!(%failed, "policy spec file not read on a standby: its take tells it");
                    unread.standby = Some(error.clone());
                }
                return Look::Unread(failed);
            };
            unread.standby = None;
            let told = (leading, error.clone());
            if unread.leader.as_ref() == Some(&told) {
                return Look::Unread(failed);
            }
            unread.leader = Some(told);
            return Look::Unread(self.door.reject(failed));
        }
        self.moved = None;
        self.unsettled = 0;
        self.unread = None;
        if lead.is_none() {
            // A follower logs unreadable files at debug level and leaves rejection to a leader.
            if let Err(unread) = &document {
                debug!(%unread, "policy spec file not read on a standby: its take tells it");
            }
            self.door.shown(document.as_deref().ok(), self.format);
            self.read = now;
            self.read_digest = digest;
            self.shown = true;
            return Look::Shown;
        }
        let outcome = match document {
            Ok(document) => self.door.apply_under(lead, document, self.format),
            Err(unread) => {
                self.door.shown(None, self.format);
                Err(unread)
            }
        };
        if let Ok(ApplyOutcome::Waits(standing)) = outcome {
            return Look::Waits(standing);
        }
        self.read = now;
        self.read_digest = digest;
        self.took = takes;
        self.read_under = lead;
        self.shown = false;
        Look::Read(outcome.map_err(|rejected| self.door.reject(rejected)))
    }

    /// A short nap is for the deferred document alone. Return whether the loop may
    /// rest if a directory watch was already in place.
    fn woken(&mut self, nap: Duration, look: impl FnMut(&Path) -> Seen) -> bool {
        if nap < POLL {
            self.door.deferred_now();
            return false;
        }
        matches!(self.poll_looking(look), Look::Same | Look::Read(_))
    }

    /// Report once at [`RESTLESS_LOOKS`] consecutive unsettled looks. Followers stop
    /// incrementing one short of the threshold so only a leader can report it.
    /// A settled look resets the count, even if reading the file failed.
    fn settling(&mut self, leads: bool) -> Look {
        if !leads {
            if self.unsettled < RESTLESS_LOOKS - 1 {
                self.unsettled += 1;
            }
            return Look::Settling;
        }
        self.unsettled = self.unsettled.saturating_add(1);
        if self.unsettled != RESTLESS_LOOKS {
            return Look::Settling;
        }
        self.door.reject(SpecRejected::Unreadable(format!(
            "the file moved at each of {RESTLESS_LOOKS} looks"
        )));
        Look::Restless
    }

    /// Watch until stopped. With `fs-watch`, only a door that leads alone uses directory
    /// notices here. Other doors poll. Controllers use `run_with_role`.
    ///
    /// Run one blocking look at a time off the runtime workers. Stopping leaves an
    /// in-flight look to finish on its own. Runtime shutdown waits for it. The controller
    /// bounds that wait.
    pub(crate) async fn run(self, stop: watch::Receiver<bool>) -> Result<(), JoinError> {
        #[cfg(feature = "fs-watch")]
        {
            if self.door.lead() == Some(Leading::Alone) {
                let notices = DirectoryNotices::of(self.path.clone());
                return self.run_noticing(stop, look, notices).await;
            }
        }
        self.run_looking(stop, look).await
    }

    /// Controller watch with directory notices when available, even under a shared lease.
    /// `led` carries the term this replica leads or `None` (see [`WithRole`]).
    #[cfg(feature = "controller")]
    pub(crate) async fn run_with_role(
        self,
        stop: watch::Receiver<bool>,
        led: watch::Receiver<Option<u64>>,
    ) -> Result<(), JoinError> {
        self.run_with_role_looking(stop, look, led).await
    }

    #[cfg(feature = "controller")]
    async fn run_with_role_looking<L>(
        self,
        stop: watch::Receiver<bool>,
        look: L,
        led: watch::Receiver<Option<u64>>,
    ) -> Result<(), JoinError>
    where
        L: FnMut(&Path) -> Seen + Send + 'static,
    {
        let notices = DirectoryNotices::of(self.path.clone());
        if self.door.lead() == Some(Leading::Alone) {
            return self.run_noticing(stop, look, notices).await;
        }
        let taken = self.door.taken();
        self.run_noticing(stop, look, WithRole::of(notices, led, taken))
            .await
    }

    async fn run_looking<L>(self, stop: watch::Receiver<bool>, look: L) -> Result<(), JoinError>
    where
        L: FnMut(&Path) -> Seen + Send + 'static,
    {
        self.run_noticing(stop, look, ()).await
    }

    async fn run_noticing<L, N>(
        mut self,
        mut stop: watch::Receiver<bool>,
        mut look: L,
        mut notices: N,
    ) -> Result<(), JoinError>
    where
        L: FnMut(&Path) -> Seen + Send + 'static,
        N: Notices,
    {
        let mut rests = false;
        let mut looked = Instant::now();
        loop {
            let nap = tokio::select! {
                nap = rest(&mut notices, &*self.door, rests, looked) => nap,
                _ = stop.wait_for(|stop| *stop) => return Ok(()),
            };
            let looking = tokio::task::spawn_blocking(move || {
                // Even watch maintenance can stall on a mount. Offer the deferred document
                // from memory first and leave the watch untouched after a short nap.
                if nap < POLL {
                    let at_rest = self.woken(nap, &mut look);
                    return (self, look, notices, at_rest);
                }
                self.door.deferred_now();
                // Clear notices before maintaining the watch so a loss during this step
                // can wake the next. Look after installation to cover changes the watch
                // could not see before it started.
                notices.clear();
                let stands = notices.kept();
                let at_rest = self.woken(nap, &mut look) && stands;
                (self, look, notices, at_rest)
            });
            let (file, look_back, kept, at_rest) = tokio::select! {
                joined = looking => joined?,
                _ = stop.wait_for(|stop| *stop) => return Ok(()),
            };
            self = file;
            look = look_back;
            notices = kept;
            rests = at_rest;
            looked = Instant::now();
        }
    }
}

/// A resting loop waits for a notice or the slow look. Even after a notice, allow
/// a full poll from the last look's end, including after a stall. A shorter
/// [`Door::nap`] overrides rest and skips the look (see [`SpecFile::woken`]).
async fn rest<N: Notices>(
    notices: &mut N,
    door: &dyn Door,
    rests: bool,
    looked: Instant,
) -> Duration {
    let nap = door.nap(POLL);
    if !rests || nap < POLL {
        sleep(nap).await;
        return nap;
    }
    tokio::select! {
        () = sleep_until(looked + N::SLOW) => POLL,
        () = notices.noticed() => {
            let nap = door.nap(POLL);
            if nap < POLL {
                sleep(nap).await;
            } else {
                sleep_until(looked + POLL).await;
            }
            nap
        }
    }
}

/// Notices wake a look but supply no file state. With `()`, no watch stands
/// and the loop never rests.
trait Notices: Send + 'static {
    /// Interval between looks at rest without a notice.
    const SLOW: Duration;

    /// Try to start a missing or lost watch at each look. Return whether one stands.
    fn kept(&mut self) -> bool;

    /// Waits for a notice, and lets its burst settle.
    fn noticed(&mut self) -> impl Future<Output = ()> + Send;

    /// Drops the notices that came so far.
    fn clear(&mut self);
}

impl Notices for () {
    const SLOW: Duration = POLL;

    fn kept(&mut self) -> bool {
        false
    }

    async fn noticed(&mut self) {
        std::future::pending::<()>().await;
    }

    fn clear(&mut self) {}
}

/// Under a shared lease, role changes can wake the loop alongside directory notices.
/// A take wakes it only while the role channel shows a term. The elector stamps
/// the fence before counting the take, so a look woken by the term may see the
/// old count and need another wake. If the take precedes the term, a follower's
/// look could stall on a mount and delay the deferred document. Wait for the
/// opening term to wake the step that offers it.
#[cfg(feature = "controller")]
struct WithRole<N> {
    notices: N,
    led: watch::Receiver<Option<u64>>,
    /// The term on the channel at the last look.
    seen: Option<u64>,
    taken: Option<watch::Receiver<u64>>,
}

#[cfg(feature = "controller")]
impl<N> WithRole<N> {
    fn of(
        notices: N,
        mut led: watch::Receiver<Option<u64>>,
        taken: Option<watch::Receiver<u64>>,
    ) -> Self {
        let seen = *led.borrow_and_update();
        Self {
            notices,
            led,
            seen,
            taken,
        }
    }
}

/// A term on `led` signals an opening. Terms are sent only on change, so seeing
/// the same term again can mean a late renewal closed the lead and a timely one
/// reopened it between looks. Followers send `None` every step. It wakes a look
/// only if the last look saw a term. If `led` reports closure, the controller has
/// ended and this wait stays pending.
#[cfg(feature = "controller")]
async fn turned(
    led: &mut watch::Receiver<Option<u64>>,
    seen: Option<u64>,
    mut taken: Option<&mut watch::Receiver<u64>>,
) {
    loop {
        tokio::select! {
            sent = led.changed() => {
                if sent.is_err() {
                    return std::future::pending().await;
                }
                if led.borrow_and_update().is_some() || seen.is_some() {
                    return;
                }
            }
            () = counted(taken.as_deref_mut()) => {
                if led.borrow().is_some() {
                    return;
                }
            }
        }
    }
}

/// Stay pending if the door counts no takes or its channel reports closure.
#[cfg(feature = "controller")]
async fn counted(taken: Option<&mut watch::Receiver<u64>>) {
    let Some(taken) = taken else {
        return std::future::pending().await;
    };
    if taken.changed().await.is_err() {
        std::future::pending::<()>().await;
    }
}

#[cfg(feature = "controller")]
impl<N: Notices> Notices for WithRole<N> {
    const SLOW: Duration = N::SLOW;

    fn kept(&mut self) -> bool {
        self.notices.kept()
    }

    async fn noticed(&mut self) {
        tokio::select! {
            () = self.notices.noticed() => {}
            () = turned(&mut self.led, self.seen, self.taken.as_mut()) => {}
        }
    }

    /// The next look reads both the lead and the take count itself.
    fn clear(&mut self) {
        self.notices.clear();
        self.seen = *self.led.borrow_and_update();
        if let Some(taken) = &mut self.taken {
            taken.borrow_and_update();
        }
    }
}

/// Try to restart the directory watch when [`WatchedAt`] changes. Log the loss or
/// first refused start once per outage and the recovery once.
#[cfg(feature = "fs-watch")]
struct DirectoryNotices {
    path: PathBuf,
    wake: mpsc::Sender<()>,
    woken: mpsc::Receiver<()>,
    /// Dropping the handle ends the watch.
    watch: Option<(DirectoryWatch, WatchedAt)>,
    warned: bool,
}

/// Match Linux's limit on symlinks in a single path lookup.
#[cfg(feature = "fs-watch")]
const LINK_HOPS: usize = 40;

/// Watch the directory so renaming over the file and swapping a symlink can both wake a look.
#[cfg(feature = "fs-watch")]
#[derive(Debug, Eq, PartialEq)]
struct WatchedAt {
    /// Resolved parent, if available. Swapping a link may leave the watch on the old directory.
    directory: Option<PathBuf>,
    /// Device and inode can reveal a replacement at the same path after an ancestor
    /// moves. A watch on the displaced directory may report no loss.
    #[cfg(unix)]
    inode: Option<(u64, u64)>,
    /// Include the file and names found by [`Self::looked_up_in`]. If `policy.yaml` links
    /// to `data/policy.yaml`, swapping the `data` link may name only `data` in the notice.
    names: Vec<OsString>,
}

#[cfg(feature = "fs-watch")]
enum Step {
    Start(OsString),
    Up,
    Name(OsString),
}

#[cfg(feature = "fs-watch")]
impl Step {
    fn of(path: &Path) -> impl Iterator<Item = Self> + '_ {
        path.components().rev().filter_map(|step| match step {
            Component::Prefix(_) | Component::RootDir => Some(Self::Start(step.as_os_str().into())),
            Component::CurDir => None,
            Component::ParentDir => Some(Self::Up),
            Component::Normal(name) => Some(Self::Name(name.into())),
        })
    }
}

#[cfg(feature = "fs-watch")]
impl WatchedAt {
    fn of(path: &Path) -> Self {
        let directory = directory_of(path);
        let resolved = directory.canonicalize().ok();
        let mut names: Vec<OsString> = path.file_name().map(OsString::from).into_iter().collect();
        if let (Some(own), Ok(whole)) = (resolved.as_deref(), std::path::absolute(path)) {
            Self::looked_up_in(own, &whole, &mut names);
        }
        Self {
            #[cfg(unix)]
            inode: fs::metadata(directory).ok().map(|directory| {
                use std::os::unix::fs::MetadataExt;
                (directory.dev(), directory.ino())
            }),
            directory: resolved,
            names,
        }
    }

    /// Pass a canonical directory `own` and absolute `path`. Record names looked up
    /// in `own` even through relative or absolute links, aliases or paths that leave
    /// and re-enter it. After [`LINK_HOPS`] expansions, treat links as ordinary names.
    fn looked_up_in(own: &Path, path: &Path, names: &mut Vec<OsString>) {
        // Stack the link target ahead of the remaining path so it resolves first.
        let mut ahead: Vec<Step> = Step::of(path).collect();
        let mut at = PathBuf::new();
        let mut hops = 0;
        while let Some(step) = ahead.pop() {
            let name = match step {
                Step::Start(start) => {
                    at.push(start);
                    continue;
                }
                Step::Up => {
                    at.pop();
                    continue;
                }
                Step::Name(name) => name,
            };
            if Self::stands_in(&at, own) && !names.contains(&name) {
                names.push(name.clone());
            }
            at.push(name);
            let link = (hops < LINK_HOPS).then(|| fs::read_link(&at).ok());
            if let Some(target) = link.flatten() {
                hops += 1;
                at.pop();
                ahead.extend(Step::of(&target));
            }
        }
    }

    /// Even after following links, the walk may spell the directory differently
    /// (e.g. a Windows path prefix). Try canonicalizing each time it differs from `own`.
    fn stands_in(at: &Path, own: &Path) -> bool {
        at == own || at.canonicalize().is_ok_and(|at| at == own)
    }
}

#[cfg(feature = "fs-watch")]
impl DirectoryNotices {
    fn of(path: PathBuf) -> Self {
        let (wake, woken) = mpsc::channel(1);
        Self {
            path,
            wake,
            woken,
            watch: None,
            warned: false,
        }
    }
}

#[cfg(feature = "fs-watch")]
impl Notices for DirectoryNotices {
    const SLOW: Duration = SLOW_LOOK;

    fn kept(&mut self) -> bool {
        let now = WatchedAt::of(&self.path);
        if let Some((watch, started_on)) = &self.watch {
            if watch.is_lost() {
                warn!(
                    path = %self.path.display(),
                    "the policy spec file's directory was removed or moved: the file is looked at each second until its directory is watched again"
                );
                self.warned = true;
                self.watch = None;
            } else if *started_on != now {
                debug!(
                    path = %self.path.display(),
                    "the policy spec file is read through other links or another directory: its directory is watched anew"
                );
                self.watch = None;
            }
        }
        if self.watch.is_none() {
            let names = now.names.clone();
            match DirectoryWatch::start(directory_of(&self.path), names, self.wake.clone()) {
                Ok(watch) => {
                    if std::mem::take(&mut self.warned) {
                        info!(path = %self.path.display(), "the policy spec file's directory is watched again");
                    }
                    self.watch = Some((watch, now));
                }
                Err(refused) => {
                    if !std::mem::replace(&mut self.warned, true) {
                        warn!(
                            path = %self.path.display(),
                            %refused,
                            "the policy spec file's directory cannot be watched: the file is looked at each second, and the watch is tried again at each look"
                        );
                    }
                }
            }
        }
        self.watch.is_some()
    }

    async fn noticed(&mut self) {
        // This value holds a sender, so the channel does not close.
        if self.woken.recv().await.is_some() {
            settle(&mut self.woken).await;
        }
    }

    fn clear(&mut self) {
        while self.woken.try_recv().is_ok() {}
    }
}

type Checked = Option<(PolicySpec, AppliedSpec)>;

struct Hands {
    check: Box<dyn FnMut(PolicySpec) -> Result<Checked, String> + Send>,
    put: Box<dyn FnMut(PolicySpec, AppliedSpec) -> Result<(), StaleGeneration> + Send>,
    handed: bool,
}

/// A host has no lease or replicas and handles its own startup.
struct HostDoor {
    engine: &'static InProcess,
    hands: parking_lot::Mutex<Hands>,
}

impl Door for HostDoor {
    fn lead(&self) -> Option<Leading> {
        Some(Leading::Alone)
    }

    fn deferred_now(&self) {}

    fn takes(&self) -> u64 {
        0
    }

    fn source_stood(&self) -> bool {
        true
    }

    fn shown(&self, _: Option<&[u8]>, _: Format) {}

    #[cfg(feature = "controller")]
    fn start_with(&self, document: Vec<u8>, format: Format) -> Result<(), SpecRejected> {
        self.apply_under(self.lead(), document, format).map(|_| ())
    }

    /// Skip the first check on a matching digest to avoid repeating startup warnings.
    fn apply_under(
        &self,
        _: Option<Leading>,
        document: Vec<u8>,
        format: Format,
    ) -> Result<ApplyOutcome, SpecRejected> {
        let mut document = format.read(&document)?;
        let mut hands = self.hands.lock();
        let first = !std::mem::replace(&mut hands.handed, true);
        // Release the handle before applying so the engine can free the standing document.
        let (stood, standing) = {
            let standing = self.engine.spec();
            (standing.generation(), standing.digest())
        };
        if first && standing == Some(document.digest()?) {
            return Ok(ApplyOutcome::Unchanged(stood));
        }
        document.generation = stood.saturating_add(1);
        // Contain check panics as the controller does, so the watch can continue.
        let checked = super::document_manager::holding(|| {
            (hands.check)(document).map_err(SpecRejected::Refused)
        })?;
        let Some((document, spec)) = checked.filter(|(_, spec)| spec.digest() != standing) else {
            return Ok(ApplyOutcome::Unchanged(stood));
        };
        let generation = spec.generation();
        (hands.put)(document, spec)?;
        info!(generation, "an edit of the policy spec file is in force");
        Ok(ApplyOutcome::Generation(generation))
    }

    /// The engine already counts stale generations.
    fn reject(&self, rejected: SpecRejected) -> SpecRejected {
        if !matches!(rejected, SpecRejected::Stale(_)) {
            self.engine.spec_rejected();
        }
        warn!(%rejected, "an edit of the policy spec file is refused: the spec in force stays");
        rejected
    }

    fn nap(&self, most: Duration) -> Duration {
        most
    }
}

/// Watches the policy spec file a host read at startup for its own engine.
/// A link swap can change the file's identity immediately. Like an in-place edit,
/// it must settle for one second before the watch delivers the whole document.
///
/// With `fs-watch`, directory notices wake the watch. An accepted edit typically takes
/// effect about a second after writing. The watch also checks every 30 seconds.
/// Without the feature or a working directory watch, it checks every second.
/// Dropping this value stops the watch and lets an in-flight look finish on its own.
#[must_use = "the watch ends where its value is dropped"]
pub struct SpecFileWatch {
    _stop: watch::Sender<bool>,
}

impl SpecFileWatch {
    /// Call inside a Tokio runtime. Its blocking threads run `check` and `put` serially.
    /// [`Format::read`] uses the format named by `path`. If the first parsed document matches
    /// the running digest, skip both callbacks. Edits since startup otherwise count as usual.
    /// Use the host's startup check for `check`. It receives the engine's next generation
    /// regardless of the file's number. Return the document and checked spec, `None` if the
    /// host runs no document of its own, or a refusal message. `put` runs only for a changed
    /// checked digest. As for pushes, apply the spec and return [`InProcess::apply`]'s result.
    ///
    /// Rejection leaves the running spec in force. The watch skips unchanged rejected states.
    /// It warns and counts once per persistent rejection, including an unreachable path,
    /// oversized or invalid file, check refusal or panic, or a file that never settles.
    /// On a stable file it retries each poll and reports once while the same read error repeats.
    pub fn start(
        path: PathBuf,
        engine: &'static InProcess,
        check: impl FnMut(PolicySpec) -> Result<Option<(PolicySpec, AppliedSpec)>, String>
            + Send
            + 'static,
        put: impl FnMut(PolicySpec, AppliedSpec) -> Result<(), StaleGeneration> + Send + 'static,
    ) -> Self {
        let hands = Hands {
            check: Box::new(check),
            put: Box::new(put),
            handed: false,
        };
        let door = HostDoor {
            engine,
            hands: parking_lot::Mutex::new(hands),
        };
        info!(
            path = %path.display(),
            "the policy spec file is watched: an edit takes force with no restart"
        );
        let file = SpecFile::watching(path, Arc::new(door));
        let (stop, stopped) = watch::channel(false);
        #[expect(
            clippy::disallowed_methods,
            reason = "the watch ends where its owner drops it, and a shutdown waits for no look"
        )]
        tokio::spawn(async move {
            if let Err(end) = file.run(stopped).await {
                error!(%end, "the policy spec file's watch ended: an edit now needs a restart");
            }
        });
        Self { _stop: stop }
    }
}

#[cfg(test)]
#[path = "../../../tests/unit/document/operator/spec_file/host.rs"]
mod host;

// Keep the test gate on its own line so the lints recognize the test module.
#[cfg(test)]
#[cfg(feature = "controller")]
#[path = "../../../tests/unit/document/operator/spec_file/tests.rs"]
pub(crate) mod tests;

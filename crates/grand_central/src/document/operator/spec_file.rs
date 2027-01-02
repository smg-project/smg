//! A mount can remove a version directory mid-read: recheck the path before accepting a file's
//! bytes or read error, and discard either result if it moved.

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
#[cfg(feature = "fs-watch")]
use tracing::debug;
use tracing::{error, info, warn};

use super::{spec_store::NOT_A_FILE, ApplyOutcome, Format, SpecRejected, MAX_DOCUMENT_BYTES};
use crate::{
    document::spec::{AppliedSpec, PolicySpec},
    engine::InProcess,
};

/// A watch may publish bytes only under the lead sampled before the read, so overlapping looks on
/// two replicas cannot apply one file under two generation numbers.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum Leading {
    Alone,
    #[cfg(feature = "controller")]
    Term(u64),
}

pub(crate) trait Door: Send + Sync {
    /// The current lead, or `None` for a follower.
    fn lead(&self) -> Option<Leading>;

    fn deferred_now(&self);

    fn takes(&self) -> u64;

    #[cfg(feature = "controller")]
    fn taken(&self) -> Option<watch::Receiver<u64>> {
        None
    }

    fn source_stood(&self) -> bool;

    /// A follower neither applies nor keeps the bytes; `None` reports a file that could not be
    /// read, including on a leader.
    fn shown(&self, document: Option<&[u8]>, format: Format);

    /// Whether no look finds the file at rest: it moved at each of the last looks, too many to call
    /// it settling, or its path cannot be looked up.
    fn restless(&self, _moves: bool) {}

    #[cfg(feature = "controller")]
    fn start_with(&self, document: Vec<u8>, format: Format) -> Result<(), SpecRejected>;

    fn apply_under(
        &self,
        lead: Option<Leading>,
        document: Vec<u8>,
        format: Format,
    ) -> Result<ApplyOutcome, SpecRejected>;

    fn reject(&self, rejected: SpecRejected) -> SpecRejected;

    fn nap(&self, most: Duration) -> Duration;
}

pub(crate) const POLL: Duration = Duration::from_secs(1);

#[cfg(any(test, feature = "fs-watch"))]
pub(crate) const SLOW_LOOK: Duration = Duration::from_secs(30);

#[cfg(feature = "controller")]
const START_READS: usize = 3;

const RESTLESS_LOOKS: u32 = 5;

#[derive(Clone, Debug, Eq, PartialEq)]
enum Seen {
    File(Identity),
    /// No regular file stands at the path.
    Unreadable(String),
    /// The lookup itself failed, which says nothing of the file.
    LookupFailed(String),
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
        // An error of no system call is [`NOT_A_FILE`].
        Err(error) if error.raw_os_error().is_none() || is_gone(&error) => {
            Seen::Unreadable(error.to_string())
        }
        Err(error) => Seen::LookupFailed(error.to_string()),
    }
}

fn is_gone(error: &io::Error) -> bool {
    matches!(
        error.kind(),
        io::ErrorKind::NotFound | io::ErrorKind::NotADirectory
    )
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

/// A pipe could block startup waiting for a writer, and a session leader without a controlling
/// terminal could acquire one by opening a terminal device.
#[cfg(any(target_os = "linux", target_os = "macos"))]
fn open(path: &Path) -> io::Result<fs::File> {
    use rustix::fs::{Mode, OFlags};

    let flags = OFlags::RDONLY | OFlags::NONBLOCK | OFlags::NOCTTY | OFlags::CLOEXEC;
    let opened = rustix::io::retry_on_intr(|| rustix::fs::open(path, flags, Mode::empty()))?;
    Ok(opened.into())
}

#[cfg(not(any(target_os = "linux", target_os = "macos")))]
fn open(path: &Path) -> io::Result<fs::File> {
    fs::File::open(path)
}

/// `None` means the file moved.
fn read(identity: &Identity) -> Option<Result<Vec<u8>, SpecRejected>> {
    read_with(identity, fs::File::metadata, read_to_bound)
}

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
            if is_gone(&error) {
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

/// Read up to one extra byte so the door can reject an oversized stream by size, even if its
/// truncated prefix would parse.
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
    Shown,
    /// Leadership ended or changed terms during the look. Keep the state unread for retry.
    /// The number is the standing generation ([`ApplyOutcome::Waits`]).
    Waits(u64),
    Read(Result<ApplyOutcome, SpecRejected>),
    Unread(SpecRejected),
}

/// What was told of the pending state's read error: to the door under a lead, and in a
/// standby's log since a lead last looked.
#[derive(Default)]
struct Unread {
    /// With the count of takes for a lead alone, whose takes all read alike.
    leader: Option<(Leading, Option<u64>, String)>,
    standby: Option<String>,
}

#[derive(Eq, PartialEq)]
enum FileState {
    Bytes(Identity, [u8; 32]),
    /// A regular file with no read bytes: oversized when settled, or a failed read while pending.
    WithoutBytes(Identity),
    Unreadable(String),
}

impl FileState {
    fn of(seen: Seen, digest: Option<[u8; 32]>) -> Self {
        match (seen, digest) {
            (Seen::File(identity), Some(digest)) => Self::Bytes(identity, digest),
            (Seen::File(identity), None) => Self::WithoutBytes(identity),
            (Seen::Unreadable(error) | Seen::LookupFailed(error), _) => Self::Unreadable(error),
        }
    }

    fn identity(&self) -> Option<&Identity> {
        match self {
            Self::Bytes(identity, _) | Self::WithoutBytes(identity) => Some(identity),
            Self::Unreadable(_) => None,
        }
    }
}

/// Last settled file state by who recorded it; `under` is `None` only for startup.
enum Recorded {
    None,
    Read {
        state: FileState,
        took: u64,
        under: Option<Leading>,
    },
    Shown(FileState),
}

impl Recorded {
    fn state(&self) -> Option<&FileState> {
        match self {
            Self::None => None,
            Self::Read { state, .. } | Self::Shown(state) => Some(state),
        }
    }

    fn awaits(&self, leading: Leading, takes: u64) -> bool {
        match self {
            Self::None => false,
            Self::Shown(_) => true,
            // A fence shows a take's term ahead of its count; a lead alone has only the count.
            Self::Read { took, under, .. } => {
                takes != *took && (leading == Leading::Alone || Some(leading) != *under)
            }
        }
    }
}

/// A state seen since `recorded`, held until a matching look settles it or read retries succeed.
enum Pending {
    File {
        identity: Identity,
        digest: Option<[u8; 32]>,
        unread: Unread,
    },
    Unreadable {
        error: String,
        unread: Unread,
    },
}

impl Pending {
    fn of(state: FileState) -> Self {
        match state {
            FileState::Bytes(identity, digest) => Self::File {
                identity,
                digest: Some(digest),
                unread: Unread::default(),
            },
            FileState::WithoutBytes(identity) => Self::File {
                identity,
                digest: None,
                unread: Unread::default(),
            },
            FileState::Unreadable(error) => Self::Unreadable {
                error,
                unread: Unread::default(),
            },
        }
    }

    fn matches(&self, state: &FileState) -> bool {
        match (self, state) {
            (
                Self::File {
                    identity, digest, ..
                },
                FileState::Bytes(id, d),
            ) => identity == id && *digest == Some(*d),
            (Self::File { identity, .. }, FileState::WithoutBytes(id)) => identity == id,
            (Self::Unreadable { error, .. }, FileState::Unreadable(e)) => error == e,
            _ => false,
        }
    }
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
    recorded: Recorded,
    pending: Option<Pending>,
    unsettled: u32,
    restless_told: bool,
}

#[cfg(feature = "controller")]
pub(crate) struct Staged {
    path: PathBuf,
    format: Format,
    found: Seen,
    document: Vec<u8>,
}

#[cfg(feature = "controller")]
impl Staged {
    /// Under a shared lease the commit validates without applying; [`Door::deferred_now`] applies
    /// the startup bytes only if no generation stands.
    pub(crate) fn commit(self, door: Arc<impl Door + 'static>) -> Result<SpecFile, SpecRejected> {
        let Self {
            path,
            format,
            found,
            document,
        } = self;
        let read_digest = Some(digest_of(&document));
        door.start_with(document, format)?;
        let took = door.takes();
        Ok(SpecFile {
            path,
            format,
            door,
            recorded: Recorded::Read {
                state: FileState::of(found, read_digest),
                took,
                under: None,
            },
            pending: None,
            unsettled: 0,
            restless_told: false,
        })
    }
}

impl SpecFile {
    #[cfg(feature = "controller")]
    pub(crate) fn stage(path: PathBuf) -> Result<Staged, SpecRejected> {
        Self::stage_reading(path, look, read)
    }

    #[cfg(all(test, feature = "controller"))]
    pub(crate) fn start(
        path: PathBuf,
        door: Arc<impl Door + 'static>,
    ) -> Result<Self, SpecRejected> {
        Self::start_looking(path, door, look)
    }

    #[cfg(all(test, feature = "controller"))]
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
            recorded: Recorded::None,
            pending: None,
            unsettled: 0,
            restless_told: false,
        }
    }

    #[cfg(all(test, feature = "controller"))]
    fn start_reading(
        path: PathBuf,
        door: Arc<impl Door + 'static>,
        look: impl FnMut(&Path) -> Seen,
        read: impl FnMut(&Identity) -> Option<Result<Vec<u8>, SpecRejected>>,
    ) -> Result<Self, SpecRejected> {
        Self::stage_reading(path, look, read)?.commit(door)
    }

    #[cfg(feature = "controller")]
    fn stage_reading(
        path: PathBuf,
        mut look: impl FnMut(&Path) -> Seen,
        mut read: impl FnMut(&Identity) -> Option<Result<Vec<u8>, SpecRejected>>,
    ) -> Result<Staged, SpecRejected> {
        let format = Format::of(&path);
        for _ in 0..START_READS {
            let found = look(&path);
            let document = match &found {
                Seen::File(identity) => read(identity),
                Seen::Unreadable(error) | Seen::LookupFailed(error) => {
                    Some(Err(SpecRejected::Unreadable(error.clone())))
                }
            };
            let Some(document) = document else {
                continue;
            };
            if look(&path) == found {
                let document = document?;
                return Ok(Staged {
                    path,
                    format,
                    found,
                    document,
                });
            }
        }
        Err(SpecRejected::Unreadable(format!(
            "the file moved under each of {START_READS} reads"
        )))
    }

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
        let again = lead.is_some_and(|leading| self.recorded.awaits(leading, takes))
            && !self.door.source_stood();
        // Settling requires the same identity or lookup error. When bytes are available,
        // their digest must also match. A read error on a stable file preserves any pending digest.
        let document = match &now {
            Seen::Unreadable(error) | Seen::LookupFailed(error) => {
                Err(SpecRejected::Unreadable(error.clone()))
            }
            Seen::File(identity) => match read(identity) {
                Some(document) => document,
                None => {
                    // If the same identity returns, avoid restarting settling or reporting the same read error twice.
                    if !matches!(&self.pending, Some(Pending::File { identity: p, .. }) if p == identity)
                    {
                        self.pending = None;
                    }
                    return self.settling(lead.is_some());
                }
            },
        };
        let unfound = matches!(now, Seen::LookupFailed(_));
        let failed = matches!(document, Err(SpecRejected::Unreadable(_)))
            && !matches!(now, Seen::Unreadable(_));
        let digest = document.as_deref().ok().map(digest_of);
        let state = FileState::of(now, digest);
        if !failed && self.recorded.state() == Some(&state) && !again {
            self.pending = None;
            self.rests();
            return Look::Same;
        }
        if self.pending.as_ref().is_none_or(|p| !p.matches(&state)) {
            self.pending = Some(Pending::of(state));
            return self.settling(lead.is_some());
        }
        if state.identity().is_some_and(
            |identity| !matches!(look(&self.path), Seen::File(after) if after == *identity),
        ) {
            self.pending = None;
            return self.settling(lead.is_some());
        }
        // A missing or an oversized file is a state. A lookup or a read can fail even on a
        // stable file (e.g. descriptor exhaustion), so retry while the error repeats.
        if let (
            true,
            Err(SpecRejected::Unreadable(error)),
            Some(Pending::File { unread, .. } | Pending::Unreadable { unread, .. }),
        ) = (failed, &document, &mut self.pending)
        {
            // Keep the last state and the door's verdict only at the same identity, or where
            // none is known. Otherwise a return to the old file must count as a change.
            let recorded = self.recorded.state().and_then(FileState::identity);
            if !unfound && recorded != state.identity() {
                self.recorded = Recorded::None;
                self.door.shown(None, self.format);
            }
            (self.unsettled, self.restless_told) = (0, false);
            self.door.restless(unfound);
            let failed = SpecRejected::Unreadable(error.clone());
            let Some(leading) = lead else {
                if unread.standby.as_ref() != Some(error) {
                    warn!(%failed, "policy spec file not read on a standby: a takeover will refuse it");
                    unread.standby = Some(error.clone());
                }
                return Look::Unread(failed);
            };
            unread.standby = None;
            let take = (leading == Leading::Alone).then_some(takes);
            let told = (leading, take, error.clone());
            if unread.leader.as_ref() == Some(&told) {
                return Look::Unread(failed);
            }
            unread.leader = Some(told);
            return Look::Unread(self.door.reject(failed));
        }
        self.pending = None;
        // This run of moves is over, whatever the door says: the next one warns again.
        (self.unsettled, self.restless_told) = (0, false);
        let Some(leading) = lead else {
            if let Err(unread) = &document {
                warn!(%unread, "policy spec file not read on a standby: a takeover will refuse it");
            }
            self.door.shown(document.as_deref().ok(), self.format);
            self.rests();
            self.recorded = Recorded::Shown(state);
            return Look::Shown;
        };
        let outcome = match document {
            Ok(document) => self.door.apply_under(Some(leading), document, self.format),
            Err(unread) => {
                self.door.shown(None, self.format);
                Err(unread)
            }
        };
        if let Ok(ApplyOutcome::Waits(standing)) = outcome {
            return Look::Waits(standing);
        }
        self.rests();
        self.recorded = Recorded::Read {
            state,
            took: takes,
            under: Some(leading),
        };
        Look::Read(outcome.map_err(|rejected| self.door.reject(rejected)))
    }

    fn woken(&mut self, nap: Duration, look: impl FnMut(&Path) -> Seen) -> bool {
        if nap < POLL {
            self.door.deferred_now();
            return false;
        }
        matches!(self.poll_looking(look), Look::Same | Look::Read(_))
    }

    /// Call where the door has its word on what the look found, or had it before.
    fn rests(&mut self) {
        (self.unsettled, self.restless_told) = (0, false);
        self.door.restless(false);
    }

    /// Followers stop incrementing one short of [`RESTLESS_LOOKS`] so only a leader can reject the
    /// file. From there on it is a fault under either role; what was last read of it stands.
    fn settling(&mut self, leads: bool) -> Look {
        if self.unsettled >= RESTLESS_LOOKS - 2 {
            self.door.restless(true);
            if !leads && !std::mem::replace(&mut self.restless_told, true) {
                warn!(
                    "policy spec file moves at each look of a standby: a takeover will refuse it"
                );
            }
        }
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

    /// Stopping leaves an in-flight look to finish on its own; runtime shutdown waits for it.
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
                // Clear notices before maintaining the watch so a loss during this step can wake
                // the next; look after installation to cover changes before it started.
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

/// Even after a notice, allow a full poll from the last look's end, including after a stall.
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

trait Notices: Send + 'static {
    const SLOW: Duration;

    fn kept(&mut self) -> bool;

    fn noticed(&mut self) -> impl Future<Output = ()> + Send;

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

/// The elector stamps the fence before counting the take, so a look woken by the term may see the
/// old count and need another wake.
#[cfg(feature = "controller")]
struct WithRole<N> {
    notices: N,
    led: watch::Receiver<Option<u64>>,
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

/// Terms are sent only on change, so the same term again can mean a late renewal closed the lead
/// and a timely one reopened it; on closure of `led` this wait stays pending.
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

    fn clear(&mut self) {
        self.notices.clear();
        self.seen = *self.led.borrow_and_update();
        if let Some(taken) = &mut self.taken {
            taken.borrow_and_update();
        }
    }
}

#[cfg(feature = "fs-watch")]
struct DirectoryNotices {
    path: PathBuf,
    wake: mpsc::Sender<()>,
    woken: mpsc::Receiver<()>,
    watch: Option<(DirectoryWatch, WatchedAt)>,
    warned: bool,
}

/// Match Linux's limit on symlinks in a single path lookup.
#[cfg(feature = "fs-watch")]
const LINK_HOPS: usize = 40;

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

    fn looked_up_in(own: &Path, path: &Path, names: &mut Vec<OsString>) {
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
    put: Box<dyn FnMut(PolicySpec, AppliedSpec) -> Result<(), SpecRejected> + Send>,
    handed: bool,
}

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
        let (stood, standing) = {
            let standing = self.engine.spec();
            (standing.generation(), standing.digest())
        };
        if first && standing == Some(document.digest()?) {
            return Ok(ApplyOutcome::Unchanged(stood));
        }
        document.generation = stood.saturating_add(1);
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
#[must_use = "the watch ends where its value is dropped"]
pub struct SpecFileWatch {
    _stop: watch::Sender<bool>,
}

impl SpecFileWatch {
    /// Call inside a Tokio runtime.
    pub fn start<E>(
        path: PathBuf,
        engine: &'static InProcess,
        check: impl FnMut(PolicySpec) -> Result<Option<(PolicySpec, AppliedSpec)>, String>
            + Send
            + 'static,
        mut put: impl FnMut(PolicySpec, AppliedSpec) -> Result<(), E> + Send + 'static,
    ) -> Self
    where
        E: Into<SpecRejected>,
    {
        let hands = Hands {
            check: Box::new(check),
            put: Box::new(move |doc, spec| put(doc, spec).map_err(Into::into)),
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

#[cfg(test)]
#[cfg(feature = "controller")]
#[path = "../../../tests/unit/document/operator/spec_file/tests.rs"]
pub(crate) mod tests;

//! The policy spec's file source (design 10.1): the document is a file, read
//! at the start and watched from then on.
//!
//! One watch serves two hosts, each through its door ([`Door`]). A
//! controller's door is the one of its generations, under its lease: the
//! rest of this page says what the watch does there. A host that runs its
//! own engine, and read its file at its own start, watches the file through
//! a door that leads alone ([`SpecFileWatch`]): each state of the file that
//! stood still is handed to the host's own check, whole.
//!
//! The start reads the file as it stands, through every link on its path (a
//! mounted ConfigMap's file is a link), and applies its document as the
//! source's first ([`Door`]). A file that cannot be read, a file over
//! the bound (refused by its size, unread) and a document that does not run
//! each refuse the start. So does a pipe, a device or a directory: the look
//! refuses it by its kind, unopened. A name may turn between a look and its
//! read, so the read opens without waiting and never as a controlling
//! terminal, and reads only what the opened file says is a regular file.
//!
//! The watch is a look, taken a poll after the last one ended, or woken by
//! a notice of the file system where the watch has notices (below). A look
//! resolves the path and reads the file's identity: where the path leads
//! once every link is followed, the file's size and times, and on Unix its
//! inode. Two looks
//! are never closer than a poll, however long one took. A file is read
//! only when its state moved from the one last read and then stood still
//! for one poll. A state is the identity, and at the identity last read the
//! digest of the file's bytes too: an edit in place that keeps the size,
//! within the timestamp grain, keeps the identity. An update that swaps a
//! link is a new identity at once, and an edit in place is read once it
//! stood still. A leader's read applies the
//! document, leaves it unchanged or rejects it. A rejected state (a
//! document that does not run, a file over the bound, a path no look can
//! reach) is counted once while it stands under a lead, and the running
//! generation stays. A read that fails on a file that stands is no state:
//! it is counted once while the same error repeats on that state under one
//! lead, and the file is read again at each look until a read works. A
//! file that keeps moving is never read and is told as a rejected state.
//!
//! Under a shared lease the watch looks whether its replica leads or
//! follows. A leader's look hands the document to the door, which applies
//! it. The look of a replica that follows shows the door the document
//! ([`Door::shown`]): the door passes it and keeps none of its
//! bytes, nothing is applied, and nothing is said of a file that cannot be
//! read or does not run. So the door knows
//! whether the file moved before or after the generations its replica
//! followed, and a take runs the file only where it holds the newer word.
//!
//! A file is read whole or not at all, at the start and under the watch: its
//! identity is looked at before and after the read, and the opened file's
//! identity is checked before and after its bytes. What a read gave while
//! the file moved, bytes or an error, is no state of the file: a mount's
//! rotation takes a version's directory from under an open. The start reads
//! such a file again, and the watch reads it once it stood still.
//!
//! The notices ([`Notices`]). A watch has its file's directory watched, in
//! a build that holds the feature `fs-watch`: a host's door, and a
//! controller's alone over its lease or under a shared one. The watch
//! is the discovery crate's watch on a directory, which a rename over the
//! file and a mounted volume's swapped link both wake. It is for the file's
//! name and for each link of that directory that the file is read through
//! (`WatchedAt`): the names that the system looks up in the directory
//! while it resolves the file's path, whatever a link's target is written
//! as. A look that finds those names or the directory to be others starts
//! it again: the directory is known by its path, and on Unix by its inode
//! too. Once a look found
//! the file as it was last read, or read it, the watch rests and takes no
//! look. A notice ends the rest: its burst settles, a poll passes since the
//! last look, and the looks go on a poll apart until the file is read. A
//! slow look ends the rest too (`SLOW_LOOK`). It serves a file system
//! that tells nothing, a link whose target is edited in another directory,
//! and a file mounted by itself, whose notices go to the directory it was
//! mounted from. Where no watch
//! stands, because the system refused one or the directory went away, the
//! look comes each poll, and the watch is tried again at each look.
//!
//! Under a shared lease a look also reads whether the replica leads, so
//! the controller's role channel is a notice too (`WithRole`): a term
//! sent on it wakes a look, and so does a take the door counts while the
//! channel shows a term. While the start's document waits for a lead that
//! opens within a poll, the watch does not rest.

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

/// The lead a source read its bytes under ([`Door::lead`]): its entry is
/// admitted under that lead, and under no other.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum Leading {
    /// A replica alone over its lease: its source writes always. A host
    /// that runs its own engine leads so.
    Alone,
    /// A replica under a shared lease, whose fence showed this term.
    #[cfg(feature = "controller")]
    Term(u64),
}

/// The door a file's watch hands its document to: who applies it, under
/// which lead, and who is told a rejected state. A controller's door is the
/// one of its generations, which stands under its lease. A host that runs
/// its own engine has a door that leads alone ([`SpecFileWatch`]).
pub(crate) trait Door: Send + Sync {
    /// The lead the door writes under now: `None` for a replica that
    /// follows.
    fn lead(&self) -> Option<Leading>;

    /// Hands the door the start's document, where it still waits for its
    /// replica's first lead.
    fn deferred_now(&self);

    /// The door's count of takes of its lead.
    fn takes(&self) -> u64;

    /// That count as a channel, where the door counts any: a take is a
    /// notice to a controller's watch. `None` for a door that never takes.
    #[cfg(feature = "controller")]
    fn taken(&self) -> Option<watch::Receiver<u64>> {
        None
    }

    /// Whether the file's document has stood on this replica since the
    /// file took it.
    fn source_stood(&self) -> bool;

    /// Shows the door what the file holds, read by the look of a replica
    /// that follows: nothing is applied.
    fn shown(&self, document: Option<&[u8]>, format: Format);

    /// The start's document: applied as the source's first, or kept for
    /// the replica's first lead. A controller's start hands it: a host
    /// reads its file at its own start.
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

    /// How long the watch sleeps ahead of its next step: `most`, or less
    /// where the start's document waits for a lead that opens sooner.
    fn nap(&self, most: Duration) -> Duration;
}

/// Between two looks at the file.
pub(crate) const POLL: Duration = Duration::from_secs(1);

/// Between two looks of a watch that rests under its directory's notices,
/// where no notice comes: the slow look. Its length is the default period
/// of the discovery crate's periodic pass, which serves that crate's file
/// provider the same way.
#[cfg(any(test, feature = "fs-watch"))]
pub(crate) const SLOW_LOOK: Duration = Duration::from_secs(30);

/// How many times a start reads a file that moves under its read before it
/// refuses.
#[cfg(feature = "controller")]
const START_READS: usize = 3;

/// How many looks in a row find the file moved before the watch tells it as
/// a file that does not stand still.
const RESTLESS_LOOKS: u32 = 5;

/// What one look at the path found.
#[derive(Clone, Debug, Eq, PartialEq)]
enum Seen {
    /// A file, by its identity.
    File(Identity),
    /// No file a look could read the identity of, by the error's text.
    Unreadable(String),
}

impl Seen {
    /// No state of the file. No look answers it: a look's error has a text.
    fn none_read() -> Self {
        Self::Unreadable(String::new())
    }
}

/// A file's identity. An edit in place that keeps the size, within the
/// timestamp grain, keeps it.
#[derive(Clone, Debug, Eq, PartialEq)]
struct Identity {
    /// Where the path leads once every link is followed.
    resolved: PathBuf,
    len: u64,
    modified: Option<SystemTime>,
    #[cfg(unix)]
    inode: Inode,
}

/// The file's inode, with the time of its last change.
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
        // A pipe, a device or a directory is no regular-file identity. This
        // is checked both for a path look and for an opened descriptor.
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

/// Opens the file without waiting, and never as the process's controlling
/// terminal. An open of a pipe waits for a writer otherwise, a start's
/// without end, and a session leader that has no terminal takes the first
/// terminal's device it opens: the kind is read after the open.
#[cfg(any(target_os = "linux", target_os = "macos"))]
fn open(path: &Path) -> io::Result<fs::File> {
    use rustix::fs::{Mode, OFlags};

    let flags = OFlags::RDONLY | OFlags::NONBLOCK | OFlags::NOCTTY | OFlags::CLOEXEC;
    let opened = rustix::io::retry_on_intr(|| rustix::fs::open(path, flags, Mode::empty()))?;
    Ok(opened.into())
}

/// [`open`] on a target whose file calls this crate does not hold: the
/// plain open, behind a look that found a regular file.
#[cfg(not(any(target_os = "linux", target_os = "macos")))]
fn open(path: &Path) -> io::Result<fs::File> {
    fs::File::open(path)
}

/// The file's bytes, whole, when its opened descriptor was the looked file
/// and kept that identity through the read, and `None` where it was not: a
/// file that moved. A file over the bound is refused by its size, unread. A
/// descriptor that is no regular file is no looked file, so it is `None`,
/// unread: a read of a pipe or of a terminal's device waits on a writer.
fn read(identity: &Identity) -> Option<Result<Vec<u8>, SpecRejected>> {
    read_with(identity, fs::File::metadata, read_to_bound)
}

/// [`read`] with descriptor operations as arguments, so cases can observe a
/// byte read and make descriptor metadata fail.
fn read_with(
    identity: &Identity,
    mut metadata: impl FnMut(&fs::File) -> io::Result<fs::Metadata>,
    read_bytes: impl FnOnce(&fs::File, &mut Vec<u8>) -> io::Result<usize>,
) -> Option<Result<Vec<u8>, SpecRejected>> {
    if identity.len > MAX_DOCUMENT_BYTES {
        return Some(Err(SpecRejected::TooLarge(identity.len)));
    }
    let unreadable = |error: io::Error| SpecRejected::Unreadable(error.to_string());
    // The opened file has the word, not the path a look found: the name may
    // have turned between the two.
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
    // One byte past the bound and no more. A file that grew since the look
    // is another file at the look after the read. A file whose size a look
    // cannot read (one the kernel writes as it is read) and that streams
    // past the bound hands the door one byte over it and is refused by its
    // size, never cut to a prefix that may parse.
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

fn read_to_bound(file: &fs::File, bytes: &mut Vec<u8>) -> io::Result<usize> {
    file.take(MAX_DOCUMENT_BYTES + 1).read_to_end(bytes)
}

/// The SHA-256 of a read's bytes.
fn digest_of(bytes: &[u8]) -> [u8; 32] {
    Sha256::digest(bytes).into()
}

/// What one look of the watch did.
#[derive(Debug, Eq, PartialEq)]
enum Look {
    /// The file is as it was last read.
    Same,
    /// The file moved: it is read once it has stood still for one poll.
    Settling,
    /// The file moved at [`RESTLESS_LOOKS`] looks in a row and was never
    /// read: told at this look, once.
    Restless,
    /// The file was read while its replica follows: the door was shown what
    /// the file holds and applied nothing ([`Door::shown`]).
    Shown,
    /// The file was read and the door read nothing of it: its replica
    /// stopped leading under the look, or leads under another term by now,
    /// and the number is the standing one ([`ApplyOutcome::Waits`]). The state
    /// stays unread.
    Waits(u64),
    /// The file was read and its document handed to the door, with this
    /// outcome.
    Read(Result<ApplyOutcome, SpecRejected>),
    /// The file stands and a read of it failed: an error of the read, and
    /// no state of the file. A failed read of the state read last keeps it
    /// read; one of another state leaves none read. The look after reads
    /// the file again. The error is told once under a lead, and not at all
    /// by a replica that follows.
    Unread(SpecRejected),
}

/// The file source: the path, and where its watch stands.
pub(crate) struct SpecFile {
    path: PathBuf,
    format: Format,
    door: Arc<dyn Door>,
    /// The state last read, by a leader's look or by the look of a replica
    /// that follows: seen again, it is read again only by a leader's look,
    /// while its document has not stood on this replica since the file
    /// took it ([`Door::source_stood`]). A leader runs what its
    /// file says, and a mount that lags brings nothing older back. A
    /// host's watch starts with no state read ([`Self::watching`]), and a
    /// read that failed on another state leaves none
    /// ([`Seen::none_read`]).
    read: Seen,
    /// The digest of the bytes that the read of `read` gave, where it gave
    /// any.
    read_digest: Option<[u8; 32]>,
    /// The door's count of takes at the last read by a leader's look, or
    /// by the start. A state that such a read handed to the door is read
    /// again behind a take alone, as a start reads it, though it never
    /// moved: a rejected state stays one event under one lead.
    took: u64,
    /// Whether the state last read was shown to the door by the look of a
    /// replica that follows, and by no leader's look since: the next look
    /// that leads reads it again, behind a take or behind none. A lead
    /// that a renewal brings back runs what its file says as well.
    shown: bool,
    /// A state other than the last read, seen once: read when the next look
    /// finds it standing. The digest is that of other bytes found at the
    /// identity last read, and none for any other move.
    moved: Option<(Seen, Option<[u8; 32]>)>,
    /// The looks in a row that found the file moved since the look before.
    unsettled: u32,
    /// The error of a leader's read that failed on the state in `moved`,
    /// with the lead it was told under: the same error at a later look is
    /// told no second time under that lead.
    unread: Option<(Leading, String)>,
}

impl SpecFile {
    /// The start: reads the file at `path` as it stands and hands its
    /// document to the door, which knows the start its replica makes
    /// ([`Door::start_with`]). A replica alone over its lease
    /// applies the document as the source's first. A file that cannot be
    /// read, or a document that does not run, refuses the start.
    ///
    /// A replica under a shared lease passes the document and never
    /// applies it at the start. A file that cannot be read, or a document
    /// that does not run, refuses the start all the same. Until it leads,
    /// a replica that follows a leader runs what the leader's log gives
    /// it. Under its first lead the door applies these bytes where the
    /// replica runs nothing, at the take or behind the lead's opening
    /// ([`Door::deferred_now`]). Behind a take the watch reads the
    /// file as it stands then, though it never moved, while its document
    /// has not stood on this replica since the file took it: a replica
    /// that followed another document runs its own file's once it leads.
    #[cfg(feature = "controller")]
    pub(crate) fn start(
        path: PathBuf,
        door: Arc<impl Door + 'static>,
    ) -> Result<Self, SpecRejected> {
        Self::start_looking(path, door, look)
    }

    /// [`SpecFile::start`] with the look as its argument: the identity is
    /// the file system's word, and a case hands in a file that moves under
    /// its read.
    #[cfg(feature = "controller")]
    fn start_looking(
        path: PathBuf,
        door: Arc<impl Door + 'static>,
        look: impl FnMut(&Path) -> Seen,
    ) -> Result<Self, SpecRejected> {
        Self::start_reading(path, door, look, read)
    }

    /// The watch of a host that read the file at its own start and runs
    /// what it read: no state of the file is taken as read. The first look
    /// finds the file moved, and the look behind it reads it whole and
    /// hands it to the door, which answers that its engine runs it already
    /// or takes what an edit left between the host's read and this watch.
    fn watching(path: PathBuf, door: Arc<dyn Door>) -> Self {
        Self {
            format: Format::of(&path),
            path,
            door,
            read: Seen::none_read(),
            read_digest: None,
            took: 0,
            shown: false,
            moved: None,
            unsettled: 0,
            unread: None,
        }
    }

    /// [`SpecFile::start_looking`] with the descriptor read as its
    /// argument: the start's read, and the document handed to the door.
    #[cfg(feature = "controller")]
    fn start_reading(
        path: PathBuf,
        door: Arc<impl Door + 'static>,
        mut look: impl FnMut(&Path) -> Seen,
        mut read: impl FnMut(&Identity) -> Option<Result<Vec<u8>, SpecRejected>>,
    ) -> Result<Self, SpecRejected> {
        let format = Format::of(&path);
        // The look after the read has the word. A file that moved under its
        // read is read again, the read's bytes or its error dropped; one
        // that stood still gives its bytes or its own error. One that never
        // rests is no document.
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

    /// One look at the file: the watch's whole step, which the loop takes a
    /// poll after the last one ended and a case takes when it chooses. The
    /// look is its argument: the identity is the file system's word, and a
    /// case hands in a file that moves under its read. No clock is read:
    /// "stood still for one poll" is two looks in a row that agree.
    fn poll_looking(&mut self, mut look: impl FnMut(&Path) -> Seen) -> Look {
        self.poll_reading(&mut look, read)
    }

    /// [`SpecFile::poll_looking`] with the descriptor read as its argument.
    fn poll_reading(
        &mut self,
        mut look: impl FnMut(&Path) -> Seen,
        mut read: impl FnMut(&Identity) -> Option<Result<Vec<u8>, SpecRejected>>,
    ) -> Look {
        // The lead this look's bytes are read under: the door applies them
        // while its fence shows that term, and under no other. The start's
        // document, where it still waits for the replica's first lead, goes
        // through the door first.
        let lead = self.door.lead();
        self.door.deferred_now();
        let now = look(&self.path);
        let takes = self.door.takes();
        // A state seen again is read again by a leader's look alone, while
        // its document has not stood on this replica since the file took
        // it: behind a take, or at any look where a replica that followed
        // showed it last.
        let again =
            lead.is_some() && (self.shown || takes != self.took) && !self.door.source_stood();
        let other_bytes = match &now {
            Seen::File(identity) if now == self.read => self.other_bytes(identity, &mut read),
            _ => None,
        };
        if now == self.read && !again && other_bytes.is_none() {
            self.moved = None;
            self.unsettled = 0;
            self.unread = None;
            return Look::Same;
        }
        let other_digest = other_bytes.as_deref().map(digest_of);
        let stood = self
            .moved
            .as_ref()
            .is_some_and(|(seen, digest)| *seen == now && *digest == other_digest);
        if !stood {
            self.moved = Some((now, other_digest));
            self.unread = None;
            return self.settling(lead.is_some());
        }
        let document = match &now {
            Seen::Unreadable(error) => Err(SpecRejected::Unreadable(error.clone())),
            Seen::File(identity) => {
                let Some(document) = other_bytes.map(Ok).or_else(|| read(identity)) else {
                    return self.settling(lead.is_some());
                };
                let after = look(&self.path);
                if after != now {
                    // It moved under the read: what the read gave, bytes or
                    // an error, is no state of the file.
                    self.moved = Some((after, None));
                    self.unread = None;
                    return self.settling(lead.is_some());
                }
                document
            }
        };
        // A read that failed on a file that stands, as where the process
        // has no descriptor left to open it: an error of the read, and no
        // state of the file, whether the replica leads or follows. The
        // state stays in `moved`, so the look after reads it again. The
        // error is told once under a lead. A file over the bound is a
        // state: its size says so.
        if let (Seen::File(_), Err(SpecRejected::Unreadable(error))) = (&now, &document) {
            self.unsettled = 0;
            // The state read last, read again, stays read, and so does the
            // door's word on its document. A file that left it holds no
            // document that stood, and no state stands read: one that
            // turns back is read as any move is.
            if now != self.read {
                self.read = Seen::none_read();
                self.read_digest = None;
                self.door.shown(None, self.format);
            }
            let failed = SpecRejected::Unreadable(error.clone());
            let Some(leading) = lead else {
                debug!(%failed, "policy spec file not read on a standby: its take tells it");
                return Look::Unread(failed);
            };
            let told = (leading, error.clone());
            if self.unread.as_ref() == Some(&told) {
                return Look::Unread(failed);
            }
            self.unread = Some(told);
            return Look::Unread(self.door.reject(failed));
        }
        self.moved = None;
        self.unsettled = 0;
        self.unread = None;
        if lead.is_none() {
            // A replica that follows: the door is shown what the file
            // holds and applies nothing, and nothing is said of a file the
            // look could not read, but for one debug line. The next look
            // that leads reads the state again where its document has not
            // stood since.
            if let Err(unread) = &document {
                debug!(%unread, "policy spec file not read on a standby: its take tells it");
            }
            self.door.shown(document.as_deref().ok(), self.format);
            self.read = now;
            self.read_digest = document.as_deref().ok().map(digest_of);
            self.shown = true;
            return Look::Shown;
        }
        let read_digest = document.as_deref().ok().map(digest_of);
        let outcome = match document {
            Ok(document) => self.door.apply_under(lead, document, self.format),
            Err(unread) => {
                // No document: the file holds none that stood.
                self.door.shown(None, self.format);
                Err(unread)
            }
        };
        // The door read nothing: this replica stopped leading while the
        // look was in flight, or leads under another term by now. The state
        // stays unread, so the next look reads it.
        if let Ok(ApplyOutcome::Waits(standing)) = outcome {
            return Look::Waits(standing);
        }
        self.read = now;
        self.read_digest = read_digest;
        self.took = takes;
        self.shown = false;
        Look::Read(outcome.map_err(|rejected| self.door.reject(rejected)))
    }

    /// The file's bytes, read at the identity last read, where they differ
    /// from the bytes that read gave. A read that gives no bytes leaves the
    /// identity the word.
    fn other_bytes(
        &self,
        identity: &Identity,
        read: impl FnOnce(&Identity) -> Option<Result<Vec<u8>, SpecRejected>>,
    ) -> Option<Vec<u8>> {
        let last = self.read_digest?;
        match read(identity) {
            Some(Ok(bytes)) if digest_of(&bytes) != last => Some(bytes),
            _ => None,
        }
    }

    /// The loop's step behind a sleep of `nap`. Woken short of a poll, at
    /// the opening of a lead the start's document waited for, it hands the
    /// door that document and makes no look: two looks are never closer
    /// than a poll. Behind a whole poll it looks.
    ///
    /// The answer is whether a look left the file at rest: it found the
    /// file as it was last read, or read it. A loop with notices takes no
    /// look behind such a one until a notice comes ([`Notices`]).
    fn woken(&mut self, nap: Duration, look: impl FnMut(&Path) -> Seen) -> bool {
        if nap < POLL {
            self.door.deferred_now();
            return false;
        }
        matches!(self.poll_looking(look), Look::Same | Look::Read(_))
    }

    /// A look that found the file moved since the look before. A file that
    /// moved at [`RESTLESS_LOOKS`] looks in a row is told at that look, as a
    /// rejected state is: one event and one count, however long it goes on,
    /// until a look reads it or finds it as it was last read. A replica
    /// that follows says nothing of its file: its count waits one short of
    /// the event, and the look that tells it is a leader's (`leads`).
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

    /// Looks at the file a [`POLL`] after each look ended, until `stop`
    /// turns. A look reads the file system, so each runs off the runtime's
    /// workers, one at a time. The stop ends the watch at once: a look in
    /// flight ends by itself and the watch does not wait on it. The runtime
    /// that ran it does, at its own end: the controller's `run` bounds that
    /// wait.
    ///
    /// A replica under a shared lease that does not lead looks all the
    /// same, and applies nothing: its look shows the door what the file
    /// holds, passed and by its digest and its own line
    /// ([`Door::shown`]). The door holds who
    /// writes, and a look that was in flight when the replica stopped
    /// leading applies nothing there ([`ApplyOutcome::Waits`]). So two replicas
    /// that read one file never apply it twice under two numbers. The
    /// first looks after a take read the file as a start does, though it
    /// never moved, while its document has not stood on this replica since
    /// the file took it ([`Door::source_stood`]).
    ///
    /// A door that leads alone has the notices of its file's directory, in
    /// a build that holds them (`DirectoryNotices`, under the feature
    /// `fs-watch`): its watch rests behind a look that left the file at
    /// rest, until a notice or the slow look. Any other watch run from
    /// here has none ([`Notices`]), and looks a poll after a poll: a
    /// controller runs its watch by `run_with_role`.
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

    /// [`SpecFile::run`] for a controller. `led` is its role channel: the
    /// term the replica leads, or `None`.
    ///
    /// Under a shared lease the watch has its directory's notices too, and
    /// `led` wakes it when the replica starts to lead ([`WithRole`]).
    #[cfg(feature = "controller")]
    pub(crate) async fn run_with_role(
        self,
        stop: watch::Receiver<bool>,
        led: watch::Receiver<Option<u64>>,
    ) -> Result<(), JoinError> {
        self.run_with_role_looking(stop, look, led).await
    }

    /// [`SpecFile::run_with_role`] with the look as its argument.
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

    /// [`SpecFile::run`] with the look as its argument, and with no
    /// notices: the look a poll after a poll.
    async fn run_looking<L>(self, stop: watch::Receiver<bool>, look: L) -> Result<(), JoinError>
    where
        L: FnMut(&Path) -> Seen + Send + 'static,
    {
        self.run_noticing(stop, look, ()).await
    }

    /// [`SpecFile::run`] with the look and the notices as its arguments.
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
        // Whether the last step's look left the file at rest under a watch
        // that stood ahead of it: the loop then takes no look until a
        // notice or the slow look.
        let mut rests = false;
        let mut looked = Instant::now();
        loop {
            // A poll after the last look ended: two looks are never closer,
            // so "stood still for one poll" holds after a look that stalled.
            // The sleep is shorter where the start's document waits for a
            // lead that opens sooner.
            let nap = tokio::select! {
                nap = rest(&mut notices, &*self.door, rests, looked) => nap,
                _ = stop.wait_for(|stop| *stop) => return Ok(()),
            };
            let looking = tokio::task::spawn_blocking(move || {
                // A step woken short of a poll hands over the start's
                // document and looks at nothing. It leaves the notices and
                // the watch to the next step that looks: keeping the watch
                // reads the file system, and a mount that stalls must not
                // hold back a document the replica has in memory.
                if nap < POLL {
                    let at_rest = self.woken(nap, &mut look);
                    return (self, look, notices, at_rest);
                }
                // The start's document goes first, where it still waits for
                // a lead that is open by now: the door reads no file to hand
                // it over, and keeping the watch reads the file system.
                self.door.deferred_now();
                // The notices so far go next: they tell nothing that this
                // step does not read. One that comes from here on stays, so
                // the word of a watch that is lost under this step wakes the
                // next. The watch is kept ahead of the look, so a look
                // follows each start of it: nothing told a change until then.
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

/// The loop's wait ahead of its next step. The answer is the nap that step
/// is told ([`SpecFile::woken`]).
///
/// A loop that does not rest sleeps the door's nap ([`Door::nap`]). One
/// that rests waits for the slow look or for a notice. Behind a notice a
/// poll must have passed since `looked`, the end of the last look. Where
/// the start's document waits and its lead has opened, the nap is short:
/// the step hands the document over and takes no look.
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

/// The file system's notices of the directory of a watched file, as the
/// loop takes them ([`SpecFile::run`]). A notice wakes a look and gives it
/// no word of its own: the look reads the file's identity as it always
/// does. `()` is the notices of a watch that has none: no watch ever
/// stands, so its loop never rests.
trait Notices: Send + 'static {
    /// Between two looks of a loop that rests, where no notice comes: the
    /// slow look.
    const SLOW: Duration;

    /// Keeps the watch: starts one where none stands, and in the place of
    /// one that was lost. The answer is whether a watch stands.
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

/// The notices of a controller's watch under a shared lease: its
/// directory's, its role channel's, and its door's takes. A term on the
/// role channel is a notice. The look behind it reads again a file that
/// was only shown to the door while the replica followed, and the start's
/// document is handed over where it waited for this lead.
///
/// A take is a notice of its own while the channel shows a term
/// ([`Door::taken`]). The elector stamps its fence ahead of the step that
/// counts the take, so the role channel can name the term, and a look can
/// read the count, before the take is counted. The count's own change then
/// wakes the look that reads the file as a start does.
#[cfg(feature = "controller")]
struct WithRole<N> {
    notices: N,
    /// The term this replica leads, as its controller sends it.
    led: watch::Receiver<Option<u64>>,
    /// The term on the channel at the last look.
    seen: Option<u64>,
    /// The door's count of takes, where it counts any.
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

/// Waits for a send on `led`, or a take on `taken`, that a look must
/// follow.
///
/// On `led` any term is one. A controller sends a term only when it
/// changes, so a term on the channel means a lead opened since the last
/// look. That holds when it is the term seen last: the lead closed and
/// opened again in between, by a renewal that came late and one in time,
/// and the channel kept only its last value. `None` is one only after a
/// term. A controller sends `None` again at every step while it follows,
/// and that wakes no look. A closed channel never resolves: its controller
/// ended.
///
/// A take is one while `led` shows a term. A take's lead can open later
/// than the take, and until then the channel shows none. A look behind
/// such a take would be a follower's, and it would read the file system
/// while the start's document waits in memory for that lead: a mount that
/// stalls would hold the document back. The term sent at the opening wakes
/// the step that hands the document over, and the look that reads the
/// count.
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

/// Waits for the next take the door counts. Never resolves for a door that
/// counts none, or whose channel closed.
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

    /// The look that follows reads the lead and the count of takes itself,
    /// so both are taken as seen so far.
    fn clear(&mut self) {
        self.notices.clear();
        self.seen = *self.led.borrow_and_update();
        if let Some(taken) = &mut self.taken {
            taken.borrow_and_update();
        }
    }
}

/// The notices of a spec file's directory: the discovery crate's watch on
/// it, kept as that crate's file provider keeps its own. The watch is for
/// what the file is read through ([`WatchedAt`]), and it is started again
/// where a look finds that to be other than the watch was started on. A
/// refused start is said once, and so is the start that follows it.
#[cfg(feature = "fs-watch")]
struct DirectoryNotices {
    path: PathBuf,
    /// The watch sends on `wake` at each notice, and the loop takes the
    /// notices from `woken`.
    wake: mpsc::Sender<()>,
    woken: mpsc::Receiver<()>,
    /// The watch, while one stands, with what it was started on: dropping
    /// it ends it.
    watch: Option<(DirectoryWatch, WatchedAt)>,
    /// Whether the lack of a watch was said.
    warned: bool,
}

/// The most links that the walk of a file's path follows. It is the
/// system's own bound: Linux resolves a path through 40 links at most, so
/// a path of more names no file that a look reads.
#[cfg(feature = "fs-watch")]
const LINK_HOPS: usize = 40;

/// What a watch of a spec file is started on: the file's directory as the
/// file system resolves it, and the names in it that a change of the file
/// comes by.
#[cfg(feature = "fs-watch")]
#[derive(Debug, Eq, PartialEq)]
struct WatchedAt {
    /// The directory that the file's path resolves to, or `None` where it
    /// resolves to none. A link in the path that is swapped names another,
    /// and the watch that stands tells nothing of that one.
    directory: Option<PathBuf>,
    /// The directory's device and inode. A directory above it that is
    /// moved aside and made again leaves the path as it was and names
    /// another inode: the watch that stands is on the one moved aside,
    /// which tells no loss.
    #[cfg(unix)]
    inode: Option<(u64, u64)>,
    /// The file's own name, and each name that the system looks up in the
    /// directory while it resolves the file's path
    /// ([`Self::looked_up_in`]): `policy.yaml` and `data`, where the file
    /// is a link to `data/policy.yaml` and `data` a link to a version's
    /// directory. A swap of such a link changes the file and names the
    /// link alone.
    names: Vec<OsString>,
}

/// One step of a path, as the walk of [`WatchedAt::looked_up_in`] takes
/// it.
#[cfg(feature = "fs-watch")]
enum Step {
    /// A root or a prefix: the walk starts over from it.
    Start(OsString),
    /// The directory above.
    Up,
    /// A name of the directory that the walk stands in.
    Name(OsString),
}

#[cfg(feature = "fs-watch")]
impl Step {
    /// The steps of `path`, the last one first.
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
    /// What the file at `path` is read through now.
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

    /// Adds to `names` each name that the system looks up in the directory
    /// `own` while it resolves `path`: the file's own name, and the name
    /// of each link of that directory that the path is read through. `own`
    /// is the directory with every link of it followed, and `path` is
    /// absolute.
    ///
    /// The walk is the system's own: a step at a time, with a link's target
    /// in the place of the link, through [`LINK_HOPS`] links at most. So a
    /// link is followed whatever its target is written as: from the
    /// directory, from the root, by another name of the directory, or out
    /// of the directory and back. A link past the bound is taken as it
    /// stands: the system reads no file through it.
    fn looked_up_in(own: &Path, path: &Path, names: &mut Vec<OsString>) {
        // The steps still to take, the next one last, and the directory
        // that the steps taken lead to, with every link of it followed.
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

    /// Whether `at`, a directory that the walk stands in, is `own`. The
    /// walk follows every link itself, so the two are compared as written
    /// first. Where they differ, `at` is resolved as `own` was: the system
    /// may write a directory that it resolved another way than the walk
    /// writes it. On Windows a resolved path bears another prefix than the
    /// path the walk starts from. The rule is one on every system, so a
    /// case on any of them holds it. It costs one resolution for each name
    /// that the walk looks up in a directory not written as `own` is.
    fn stands_in(at: &Path, own: &Path) -> bool {
        at == own || at.canonicalize().is_ok_and(|at| at == own)
    }
}

#[cfg(feature = "fs-watch")]
impl DirectoryNotices {
    /// The notices of the directory of the file at `path`, with no watch
    /// started yet.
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
                // A link was swapped or made, or a directory above the
                // file was made again: the watch that stands is on another
                // directory, or lacks a name.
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

/// What a host's own check answers of a document: the document with its
/// checked form, and `None` where the host runs no document of its own.
type Checked = Option<(PolicySpec, AppliedSpec)>;

/// A host's two hands at its file's watch ([`SpecFileWatch::start`]).
struct Hands {
    /// The host's own check of a document, the one its start runs.
    check: Box<dyn FnMut(PolicySpec) -> Result<Checked, String> + Send>,
    /// What puts a checked document in force on the host's engine.
    put: Box<dyn FnMut(PolicySpec, AppliedSpec) -> Result<(), StaleGeneration> + Send>,
    /// Whether the watch handed its first document yet: the file as the
    /// host's start read it, as a rule.
    handed: bool,
}

/// The door of a host that runs its own engine ([`SpecFileWatch`]). It
/// leads alone and always: a host has no lease, no replica and no start of
/// the watch's own to wait for.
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

    /// The document is read by the read every source's document passes,
    /// numbered the engine's next, handed to the host's own check and, where
    /// that check takes it, put in force. A document whose digest is the
    /// standing one's is no change, behind the check: nothing is applied.
    ///
    /// The watch's first document is the file as the host's start read it,
    /// which that start checked: where its digest is the standing one's it
    /// is taken as read, and the check does not say its warnings twice a
    /// start.
    fn apply_under(
        &self,
        _: Option<Leading>,
        document: Vec<u8>,
        format: Format,
    ) -> Result<ApplyOutcome, SpecRejected> {
        let mut document = format.read(&document)?;
        let mut hands = self.hands.lock();
        let first = !std::mem::replace(&mut hands.handed, true);
        // The handle is let go ahead of the apply: the standing document
        // is the engine's to free.
        let (stood, standing) = {
            let standing = self.engine.spec();
            (standing.generation(), standing.digest())
        };
        if first && standing == Some(document.digest()?) {
            return Ok(ApplyOutcome::Unchanged(stood));
        }
        document.generation = stood.saturating_add(1);
        // The check runs with its fault held, as a controller's door holds
        // a document's pass: a panic inside it is a refused state, and the
        // watch looks on.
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

    /// One warning and one count for a state of the file that is not put
    /// in force. A number the engine's own apply refused is counted there.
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

/// A host's watch of the policy spec file it started with: the watch a
/// controller keeps of its own file, through a door that leads alone. The
/// host runs its own engine and read the file at its own start. From then
/// on a state of the file that moved and then stood still for one look, a
/// second, is read whole: an update that swaps a link, as a mounted volume
/// does, is seen at once, and an edit in place is read once it stood still.
///
/// Under the feature `fs-watch` the file's directory is watched, and a
/// change notice of the file system wakes the look: an edit is in force
/// about a second behind its write, and the file is looked at every 30
/// seconds besides. Where the directory cannot be watched, and in a build
/// with no such feature, the file is looked at each second.
///
/// The watch ends where this value is dropped. A look in flight ends by
/// itself.
#[must_use = "the watch ends where its value is dropped"]
pub struct SpecFileWatch {
    /// The watch's loop ends where this end is dropped.
    _stop: watch::Sender<bool>,
}

impl SpecFileWatch {
    /// Starts the watch of the file at `path` for `engine`, the host's own.
    ///
    /// Each state of the file that stood still is read by the read every
    /// source's document passes ([`Format::read`], in the form the path's
    /// name states), numbered the engine's next, whatever its own line
    /// writes, and handed to `check`: the host's own check of a document,
    /// the one its start runs. It answers the document with its checked
    /// form, `None` where the host runs no document of its own, or its
    /// refusal in its own words. A checked document whose digest is not the
    /// standing one's is handed to `put`, which puts it in force and
    /// answers what [`InProcess::apply`] answered, as the `put` of a pushed
    /// document does
    /// ([`apply_pushes`](crate::service::client::apply_pushes)).
    ///
    /// A state that is not put in force is one warning and one count of
    /// the engine's refused documents, and the document in force stays: a
    /// path no look can reach, a file over the size bound, one that does
    /// not read, one `check` refuses or panics on, and a file that never
    /// stands still. The state is read no second time while it stands. A
    /// read that fails on a file that stands, as where the process has no
    /// descriptor left, is one warning and one count too, and the file is
    /// read again a poll later, until a read works.
    ///
    /// The first state the watch reads is the file as the host's start read
    /// it, as a rule: where its digest is the standing one's, nothing is
    /// checked or applied. An edit between that start's read and this call
    /// is taken as any later one.
    ///
    /// `check` and `put` run on a blocking thread of the runtime, one look
    /// at a time. The call spawns the watch's task, so it is made inside a
    /// Tokio runtime.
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

// A controller's cases. The test gate stands on a line of its own, as the
// lints read a test module by it.
#[cfg(test)]
#[cfg(feature = "controller")]
#[path = "../../../tests/unit/document/operator/spec_file/tests.rs"]
pub(crate) mod tests;

//! The spec store: the directory an applied spec is persisted in before it runs; a name of a
//! generation's shape holds a whole document or does not exist.

#![cfg_attr(
    not(any(test, feature = "controller")),
    expect(dead_code, reason = "Only a host with a spec store opens a directory.")
)]

use std::{
    fs,
    io::{self, Read as _, Write as _},
    path::{Path, PathBuf},
    process,
    sync::Arc,
    thread,
    time::{Duration, Instant, SystemTime, UNIX_EPOCH},
};

use tracing::{info, warn};

use super::{Format, SpecRejected, MAX_DOCUMENT_BYTES};

pub(crate) const NOT_A_FILE: &str = "the path leads to no regular file";

pub(crate) const LINK_NOT_FOLLOWED: &str = "a link under a generation's name is not followed";

pub(crate) const RETAINED: usize = 8;

const WRITING: &str = ".writing-";

/// No generation's name and no temporary one, so a start neither reads nor removes it.
const HELD: &str = ".lock";

const HELD_PACE: Duration = Duration::from_millis(50);

const MOVED: &str = "the path leads to another directory than the one this store holds";

const DIGITS: usize = 20;

/// Why a spec store did not become a controller's source.
#[derive(Debug, Eq, PartialEq, thiserror::Error)]
#[non_exhaustive]
pub enum StoreRefused {
    #[error("the path leads to no directory")]
    NotADirectory,
    #[error("not read: {0}")]
    Unreadable(String),
    #[error(
        "another controller holds the directory, waited on for {0:?}: one controller holds a spec store"
    )]
    Held(Duration),
    #[error("not locked: {0}")]
    Unlocked(String),
    #[error(
        "no lock file, and none can be made: {0}: a store's first start needs a directory it may write"
    )]
    Unmade(String),
    #[error(
        "the directory moved while this start waited for its lock: the path leads to another one, which a new start takes"
    )]
    Moved,
    #[error("generation {0} stands under two names")]
    TwoNames(u64),
    #[error("generation {generation}: {source}")]
    Rejected {
        generation: u64,
        #[source]
        source: SpecRejected,
    },
    #[error(
        "another replica can take this controller's lease, and a standby follows a file's generations alone in this build: keep the lease in the process, or hand the spec as a file"
    )]
    #[cfg(feature = "controller")]
    BesideASharedLease,
    #[error(
        "the directory holds no spec generation, and controller write calls return UNIMPLEMENTED: preload a generation file or use spec_file"
    )]
    #[cfg(feature = "controller")]
    Empty,
    #[error("the controller has a spec source already")]
    SecondSource,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) struct Persisted {
    pub(crate) generation: u64,
    pub(crate) format: Format,
}

fn named(name: &str) -> Option<Persisted> {
    let (number, form) = name.split_once('.')?;
    let format = match form {
        "yaml" => Format::Yaml,
        "json" => Format::Json,
        _ => return None,
    };
    let digits = number.len() == DIGITS && number.bytes().all(|byte| byte.is_ascii_digit());
    let generation = number.parse().ok().filter(|&number| digits && number > 0)?;
    Some(Persisted { generation, format })
}

fn file_name(persisted: Persisted) -> String {
    let Persisted { generation, format } = persisted;
    let form = format.as_str();
    format!("{generation:0DIGITS$}.{form}")
}

fn on_file(root: &fs::File, name: &str) -> io::Result<bool> {
    match rustix::fs::statat(root, name, rustix::fs::AtFlags::empty()) {
        Ok(_) => Ok(true),
        Err(rustix::io::Errno::NOENT) => Ok(false),
        Err(errno) => Err(errno.into()),
    }
}

/// A name already gone is taken as removed.
fn remove_at(root: &fs::File, name: &str) -> io::Result<()> {
    match rustix::fs::unlinkat(root, name, rustix::fs::AtFlags::empty()) {
        Ok(()) | Err(rustix::io::Errno::NOENT) => Ok(()),
        Err(errno) => Err(errno.into()),
    }
}

/// Opens without waiting and refuses what is no regular file by its kind: a pipe under the name
/// holds no call.
fn open_at(
    root: &fs::File,
    name: &str,
    flags: rustix::fs::OFlags,
    mode: rustix::fs::Mode,
) -> io::Result<fs::File> {
    use rustix::fs::OFlags;

    let quiet = flags | OFlags::NONBLOCK | OFlags::NOCTTY | OFlags::CLOEXEC;
    let opened = rustix::io::retry_on_intr(|| rustix::fs::openat(root, name, quiet, mode))?;
    let file = fs::File::from(opened);
    if !file.metadata()?.is_file() {
        return Err(io::Error::other(NOT_A_FILE));
    }
    Ok(file)
}

fn open_generation(root: &fs::File, persisted: Persisted) -> io::Result<fs::File> {
    use rustix::fs::{Mode, OFlags};

    let flags = OFlags::RDONLY | OFlags::NOFOLLOW;
    open_at(root, &file_name(persisted), flags, Mode::empty()).map_err(|error| {
        match error.raw_os_error() {
            Some(code) if code == rustix::io::Errno::LOOP.raw_os_error() => {
                io::Error::other(LINK_NOT_FOLLOWED)
            }
            _ => error,
        }
    })
}

/// Reads one past the size bound at most: a longer file is refused by its size, not read whole.
pub(crate) fn read_at(root: &fs::File, persisted: Persisted) -> io::Result<Vec<u8>> {
    let mut document = Vec::new();
    open_generation(root, persisted)?
        .take(MAX_DOCUMENT_BYTES + 1)
        .read_to_end(&mut document)?;
    Ok(document)
}

fn other_form(format: Format) -> Format {
    match format {
        Format::Yaml => Format::Json,
        Format::Json => Format::Yaml,
    }
}

fn backs_out(generation: u64) -> io::Error {
    let text = format!(
        "generation {generation} was written in the other form as this write was: this write backs out"
    );
    io::Error::new(io::ErrorKind::AlreadyExists, text)
}

fn stays(generation: u64, left: &io::Error) -> String {
    format!(
        "generation {generation} was not taken off file again ({left}): a start may run it, and \
         beside the other form's name the two refuse a start"
    )
}

fn unsynced(generation: u64, left: &io::Error) -> String {
    format!(
        "generation {generation} was taken off file again, but the directory did not sync \
         ({left}): a crash may bring its name back"
    )
}

#[derive(Debug)]
pub(crate) struct SpecStore {
    /// Resolved once at the open: a link in it that turns later leads this store nowhere else.
    dir: PathBuf,
    root: Arc<fs::File>,
    /// The lock file, open: the directory's lock is held until the store is dropped.
    _held: fs::File,
    kept: Vec<Persisted>,
    refused: Vec<Persisted>,
    /// When this store opened, in nanoseconds: with the process id it tells this store's temporary
    /// names from another's (the id alone does not: it is 1 in each of two containers).
    opened: u128,
    writes: u64,
}

impl SpecStore {
    pub(crate) fn open_within(dir: PathBuf, wait: Duration) -> Result<Self, StoreRefused> {
        let (dir, root) = Self::rooted(&dir)?;
        let held = Self::hold(&dir, &root, wait)?;
        Self::named_still(&dir, &root)?;
        Self::read_under(dir, root, held)
    }

    fn found(dir: &Path) -> Result<fs::Metadata, StoreRefused> {
        match fs::metadata(dir) {
            Ok(found) if found.is_dir() => Ok(found),
            Ok(_) => Err(StoreRefused::NotADirectory),
            Err(error) => match error.kind() {
                io::ErrorKind::NotFound | io::ErrorKind::NotADirectory => {
                    Err(StoreRefused::NotADirectory)
                }
                _ => Err(StoreRefused::Unreadable(error.to_string())),
            },
        }
    }

    fn rooted(dir: &Path) -> Result<(PathBuf, fs::File), StoreRefused> {
        use rustix::fs::{Mode, OFlags};

        Self::found(dir)?;
        let unreadable = |error: io::Error| StoreRefused::Unreadable(error.to_string());
        let dir = fs::canonicalize(dir).map_err(unreadable)?;
        let flags = OFlags::RDONLY | OFlags::DIRECTORY | OFlags::CLOEXEC;
        let root = rustix::io::retry_on_intr(|| rustix::fs::open(&dir, flags, Mode::empty()))
            .map_err(|errno| unreadable(errno.into()))?;
        Ok((dir, root.into()))
    }

    fn read_serves(refused: &io::Error) -> bool {
        matches!(
            refused.kind(),
            io::ErrorKind::PermissionDenied | io::ErrorKind::ReadOnlyFilesystem
        )
    }

    /// Never truncated; locally the lock asks no write, so a read-only open serves, but a network
    /// file system's byte-range lock asks a file opened to write.
    fn lock_file(root: &fs::File) -> Result<fs::File, StoreRefused> {
        use rustix::fs::{Mode, OFlags};

        let open = |flags: OFlags, mode: Mode| open_at(root, HELD, flags, mode);
        let made = open(OFlags::RDWR | OFlags::CREATE, Mode::from_raw_mode(0o666));
        let unlocked = |error: io::Error| StoreRefused::Unlocked(error.to_string());
        match made {
            Err(denied) if Self::read_serves(&denied) => {
                open(OFlags::RDONLY, Mode::empty()).map_err(|read| match read.kind() {
                    // No lock file is there, and this start may not make one.
                    io::ErrorKind::NotFound => StoreRefused::Unmade(denied.to_string()),
                    _ => unlocked(denied),
                })
            }
            opened => opened.map_err(unlocked),
        }
    }

    fn hold(dir: &Path, root: &fs::File, wait: Duration) -> Result<fs::File, StoreRefused> {
        let lock = Self::lock_file(root)?;
        let started = Instant::now();
        let mut told = false;
        loop {
            match lock.try_lock() {
                Ok(()) => return Ok(lock),
                Err(fs::TryLockError::WouldBlock) => {
                    let Some(left) = wait.checked_sub(started.elapsed()) else {
                        return Err(StoreRefused::Held(wait));
                    };
                    if !told {
                        info!(
                            path = %dir.display(),
                            ?wait,
                            "spec store held by another controller: waiting for it to stop"
                        );
                        told = true;
                    }
                    thread::sleep(left.min(HELD_PACE));
                }
                Err(fs::TryLockError::Error(error)) => {
                    return Err(StoreRefused::Unlocked(error.to_string()))
                }
            }
        }
    }

    fn clear(root: &fs::File, name: &str) -> io::Result<()> {
        use rustix::{
            fs::{AtFlags, FileType},
            io::Errno,
        };

        match remove_at(root, name) {
            Err(refused) if Self::read_serves(&refused) => {
                match rustix::fs::statat(root, name, AtFlags::SYMLINK_NOFOLLOW) {
                    Ok(left) if FileType::from_raw_mode(left.st_mode) == FileType::Directory => {
                        Err(Errno::ISDIR.into())
                    }
                    Ok(_) | Err(Errno::NOENT) => Ok(()),
                    Err(errno) => Err(errno.into()),
                }
            }
            done => done,
        }
    }

    fn read_under(dir: PathBuf, root: fs::File, held: fs::File) -> Result<Self, StoreRefused> {
        let unreadable = |error: io::Error| StoreRefused::Unreadable(error.to_string());
        let mut kept = Vec::new();
        let names = rustix::fs::Dir::read_from(&root).map_err(|errno| unreadable(errno.into()))?;
        for entry in names {
            let entry = entry.map_err(|errno| unreadable(errno.into()))?;
            let Ok(name) = entry.file_name().to_str() else {
                continue;
            };
            if name.starts_with(WRITING) {
                Self::clear(&root, name).map_err(unreadable)?;
            } else if let Some(persisted) = named(name) {
                kept.push(persisted);
            }
        }
        kept.sort_by_key(|persisted| persisted.generation);
        if let Some(pair) = kept
            .windows(2)
            .find(|pair| pair[0].generation == pair[1].generation)
        {
            return Err(StoreRefused::TwoNames(pair[0].generation));
        }
        let opened = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |since| since.as_nanos());
        Ok(Self {
            dir,
            root: Arc::new(root),
            _held: held,
            kept,
            refused: Vec::new(),
            opened,
            writes: 0,
        })
    }

    fn same(&self) -> io::Result<()> {
        let at_path =
            Self::found(&self.dir).map_err(|refused| io::Error::other(refused.to_string()))?;
        if Self::is_held(&at_path, &self.root)? {
            Ok(())
        } else {
            Err(io::Error::other(MOVED))
        }
    }

    fn is_held(at_path: &fs::Metadata, root: &fs::File) -> io::Result<bool> {
        use std::os::unix::fs::MetadataExt as _;

        let held = root.metadata()?;
        Ok((at_path.dev(), at_path.ino()) == (held.dev(), held.ino()))
    }

    fn named_still(dir: &Path, root: &fs::File) -> Result<(), StoreRefused> {
        let at_path = Self::found(dir)?;
        match Self::is_held(&at_path, root) {
            Ok(true) => Ok(()),
            Ok(false) => Err(StoreRefused::Moved),
            Err(error) => Err(StoreRefused::Unreadable(error.to_string())),
        }
    }

    pub(crate) fn dir(&self) -> &Path {
        &self.dir
    }

    #[cfg(feature = "controller")]
    pub(crate) fn is_empty(&self) -> bool {
        self.kept.is_empty()
    }

    pub(super) fn newest_first(
        &self,
    ) -> impl DoubleEndedIterator<Item = Persisted> + ExactSizeIterator + '_ {
        self.kept.iter().rev().copied()
    }

    pub(super) fn find_generation(&self, wanted: u64) -> Option<Persisted> {
        self.newest_first().find(|file| file.generation == wanted)
    }

    pub(super) fn retains(&self, file: Persisted) -> bool {
        self.kept.contains(&file)
    }

    /// A generation on file is read through it under no lock of the door.
    pub(crate) fn root(&self) -> Arc<fs::File> {
        Arc::clone(&self.root)
    }

    pub(crate) fn read(&self, persisted: Persisted) -> io::Result<Vec<u8>> {
        read_at(&self.root, persisted)
    }

    pub(crate) fn written(&self, persisted: Persisted) -> io::Result<SystemTime> {
        open_generation(&self.root, persisted)?
            .metadata()?
            .modified()
    }

    fn remove(&self, persisted: Persisted) -> io::Result<()> {
        remove_at(&self.root, &file_name(persisted))
    }

    pub(crate) fn persist(&mut self, persisted: Persisted, document: &[u8]) -> io::Result<()> {
        self.persist_synced(persisted, document, fs::File::sync_all)
    }

    fn persist_synced(
        &mut self,
        persisted: Persisted,
        document: &[u8],
        mut sync: impl FnMut(&fs::File) -> io::Result<()>,
    ) -> io::Result<()> {
        self.forget_again(&mut sync);
        self.same()?;
        self.write_held(persisted, document, sync)
    }

    fn write_held(
        &mut self,
        persisted: Persisted,
        document: &[u8],
        mut sync: impl FnMut(&fs::File) -> io::Result<()>,
    ) -> io::Result<()> {
        use rustix::fs::{AtFlags, Mode, OFlags};

        let Persisted { generation, format } = persisted;
        let taken = || {
            let text = format!("generation {generation} is on file already");
            io::Error::new(io::ErrorKind::AlreadyExists, text)
        };
        let root = &*self.root;
        let name = file_name(persisted);
        let other = file_name(Persisted {
            generation,
            format: other_form(format),
        });
        if on_file(root, &name)? || on_file(root, &other)? {
            return Err(taken());
        }
        self.writes += 1;
        let (id, opened, write) = (process::id(), self.opened, self.writes);
        let writing = format!("{WRITING}{id}-{opened}-{write}");
        let mut linked = false;
        let written = (|| {
            let made = OFlags::RDWR | OFlags::CREATE | OFlags::EXCL;
            let mut file = open_at(root, &writing, made, Mode::from_raw_mode(0o666))?;
            file.write_all(document)?;
            file.sync_all()?;
            drop(file);
            rustix::fs::linkat(root, &writing, root, &name, AtFlags::empty()).map_err(|errno| {
                match io::Error::from(errno) {
                    // The name appeared since the look above: its file stays.
                    error if error.kind() == io::ErrorKind::AlreadyExists => taken(),
                    error => error,
                }
            })?;
            linked = true;
            // A start beside this write may have taken the temporary name
            // away already: the link stands, and the write goes on.
            remove_at(root, &writing)?;
            // A writer of the other form looks for this name after its own link, so one of the two
            // backs out at least: the two never both stay.
            if on_file(root, &other)? {
                return Err(backs_out(generation));
            }
            sync(root)
        })();
        let Err(failed) = written else {
            self.kept.push(persisted);
            return Ok(());
        };
        // A generation's name this write did not link is another's.
        let _ = remove_at(root, &writing);
        if !linked {
            return Err(failed);
        }
        // The link may have reached the disk, and a start runs the newest generation on file, so
        // the removal is synced as the link was.
        let left = match remove_at(root, &name) {
            Err(left) => stays(generation, &left),
            Ok(()) => match sync(root) {
                Ok(()) => return Err(failed),
                Err(left) => unsynced(generation, &left),
            },
        };
        Err(io::Error::other(format!("{failed}; {left}")))
    }

    /// Call when the store's entry refused the newest generation after it was persisted; the store
    /// lists it no more, whatever the removal says.
    pub(crate) fn forget(&mut self) -> io::Result<()> {
        let Some(newest) = self.kept.pop() else {
            return Ok(());
        };
        let Persisted { generation, .. } = newest;
        if let Err(left) = self.remove(newest) {
            self.refused.push(newest);
            return Err(io::Error::other(stays(generation, &left)));
        }
        self.root
            .sync_all()
            .map_err(|left| io::Error::other(unsynced(generation, &left)))
    }

    fn forget_again(&mut self, sync: &mut impl FnMut(&fs::File) -> io::Result<()>) {
        let root = &*self.root;
        let mut went = Vec::new();
        self.refused.retain(|&refused| {
            let generation = refused.generation;
            let Err(error) = remove_at(root, &file_name(refused)) else {
                went.push(generation);
                return false;
            };
            warn!(generation, %error, "a refused generation stays on file: a start may run it");
            true
        });
        if !went.is_empty() {
            // The removal's own sync: the write that follows may not land.
            if let Err(error) = sync(root) {
                warn!(generations = ?went, %error, "a refused generation went off file, but the directory did not sync: a crash may bring its name back");
            }
        }
    }

    pub(crate) fn prune(&mut self) -> Vec<(u64, io::Result<()>)> {
        let over = self.kept.len().saturating_sub(RETAINED);
        let mut pruned = Vec::with_capacity(over);
        let mut stays = Vec::new();
        for old in self.kept.drain(..over).collect::<Vec<_>>() {
            let removed = self.remove(old);
            if removed.is_err() {
                stays.push(old);
            }
            pruned.push((old.generation, removed));
        }
        if !pruned.is_empty() {
            let _ = self.root.sync_all();
        }
        stays.append(&mut self.kept);
        self.kept = stays;
        pruned
    }
}

#[cfg(test)]
#[path = "../../../tests/unit/document/operator/spec_store/tests.rs"]
pub(crate) mod tests;

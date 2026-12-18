//! Files the harness reads, in bounded parts, and files and folders it
//! makes, open to their owner alone.

use std::{
    ffi::{CStr, CString},
    fs::{self, DirBuilder, File, OpenOptions},
    io::{self, ErrorKind, Read, Seek, SeekFrom, Write},
    os::{
        fd::{AsRawFd, FromRawFd, IntoRawFd, RawFd},
        unix::fs::{DirBuilderExt, MetadataExt, OpenOptionsExt},
    },
    path::{Path, PathBuf},
    process,
    sync::atomic::{AtomicU64, Ordering},
};

use anyhow::{bail, ensure, Context, Result};

/// The most of a cell file or a spec read: the gateway's own bound.
pub(crate) const DOCUMENT_BYTES: usize = 128 * 1024;
/// The most of a program's log read at once.
const LOG_PART: u64 = 64 * 1024;
/// Counter for unique temporary file names during atomic publishing.
static NEXT_PARTIAL: AtomicU64 = AtomicU64::new(0);

/// Opens the file at `path` to read; every read of the harness opens here.
/// The look first keeps it off a pipe that stands there; the open that does
/// not wait and the look at the handle cover a swap after the first look.
fn open_file(path: &Path) -> io::Result<File> {
    if !fs::metadata(path)?.is_file() {
        return Err(no_file(path));
    }
    let file = OpenOptions::new()
        .read(true)
        .custom_flags(libc::O_NONBLOCK)
        .open(path)?;
    a_file(file, path)
}

/// Reads up to `limit` bytes from a regular file at `path` without following
/// links. Returns `Ok(None)` when nothing stands there, or when the entry is
/// not a regular file (such as a link).
pub(crate) fn read_regular_nofollow(path: &Path, limit: u64) -> Result<Option<Vec<u8>>> {
    match fs::symlink_metadata(path) {
        Ok(meta) if !meta.is_file() => return Ok(None),
        Ok(_) => {}
        Err(error) if error.kind() == ErrorKind::NotFound => return Ok(None),
        Err(error) => return Err(error).with_context(|| format!("reading {}", path.display())),
    }
    let file = match OpenOptions::new()
        .read(true)
        .custom_flags(libc::O_NONBLOCK | libc::O_NOFOLLOW)
        .open(path)
    {
        Ok(file) => file,
        Err(error)
            if error.kind() == ErrorKind::NotFound || error.raw_os_error() == Some(libc::ELOOP) =>
        {
            return Ok(None);
        }
        Err(error) => return Err(error).with_context(|| format!("reading {}", path.display())),
    };
    if !file
        .metadata()
        .with_context(|| format!("reading {}", path.display()))?
        .is_file()
    {
        return Ok(None);
    }
    let mut text = Vec::new();
    file.take(limit + 1)
        .read_to_end(&mut text)
        .with_context(|| format!("reading {}", path.display()))?;
    ensure!(
        text.len() as u64 <= limit,
        "{} is over {limit} bytes",
        path.display()
    );
    Ok(Some(text))
}

/// `file`, opened at `path`, where it is a regular file.
pub(crate) fn a_file(file: File, path: &Path) -> io::Result<File> {
    if !file.metadata()?.is_file() {
        return Err(no_file(path));
    }
    Ok(file)
}

fn no_file(path: &Path) -> io::Error {
    io::Error::other(format!("{} is no file", path.display()))
}

/// The whole text of the file at `path`, of `DOCUMENT_BYTES` at most.
pub(crate) fn read_document(path: &Path) -> Result<Vec<u8>> {
    let reading = || format!("reading {}", path.display());
    let file = open_file(path).with_context(reading)?;
    let mut text = Vec::new();
    file.take(DOCUMENT_BYTES as u64 + 1)
        .read_to_end(&mut text)
        .with_context(reading)?;
    ensure!(
        text.len() <= DOCUMENT_BYTES,
        "{} is over {DOCUMENT_BYTES} bytes",
        path.display()
    );
    Ok(text)
}

/// The last `LOG_PART` bytes of the log at `path`, or none where unreadable.
pub(crate) fn log_end(path: &Path) -> String {
    let read = || -> io::Result<Vec<u8>> {
        let mut file = open_file(path)?;
        let len = file.metadata()?.len();
        file.seek(SeekFrom::Start(len.saturating_sub(LOG_PART)))?;
        let mut end = Vec::new();
        file.take(LOG_PART).read_to_end(&mut end)?;
        Ok(end)
    };
    String::from_utf8_lossy(&read().unwrap_or_default()).into_owned()
}

/// Whether the log at `path` holds `text` anywhere, read a part at a time.
pub(crate) fn log_holds(path: &Path, text: &str) -> bool {
    let (text, Ok(mut file)) = (text.as_bytes(), open_file(path)) else {
        return false;
    };
    let mut seen = Vec::new();
    loop {
        // The tail of the part before is kept, for a `text` that spans two.
        seen.drain(..seen.len().saturating_sub(text.len()));
        match (&mut file).take(LOG_PART).read_to_end(&mut seen) {
            Ok(0) | Err(_) => return false,
            Ok(_) if seen.windows(text.len()).any(|at| at == text) => return true,
            Ok(_) => {}
        }
    }
}

/// A new file at `path`, open to its owner alone; a link there is an error.
pub(crate) fn create_own_file(path: &Path) -> io::Result<File> {
    let mut options = OpenOptions::new();
    options.write(true).create_new(true);
    options.mode(0o600);
    options.open(path)
}

/// Writes `text` into a new file at `path`, open to its owner alone. It
/// takes the place of what stands there, a link included, only once the
/// whole text is written. It writes through a file it makes new beside
/// `path`, under a name no other file has, and removes that file where the
/// write fails.
pub(crate) fn publish(path: &Path, text: &[u8]) -> Result<()> {
    let name = path.file_name().map(|name| name.to_string_lossy());
    let name = name.with_context(|| format!("{} names no file", path.display()))?;
    let (partial, mut file) = loop {
        let number = NEXT_PARTIAL.fetch_add(1, Ordering::Relaxed);
        let partial = path.with_file_name(format!(".{name}.{}-{number}.partial", process::id()));
        match create_own_file(&partial) {
            Ok(file) => break (partial, file),
            Err(error) if error.kind() == ErrorKind::AlreadyExists => {}
            Err(error) => {
                return Err(error).with_context(|| format!("creating {}", partial.display()))
            }
        }
    };
    let written = file
        .write_all(text)
        .and_then(|()| fs::rename(&partial, path));
    if written.is_err() {
        // The write's own error is the one reported.
        let _ = fs::remove_file(&partial);
    }
    written.with_context(|| format!("writing {}", path.display()))
}

/// A file published into an open directory handle, tracked by its device and
/// inode so cleanup only removes the file this run published in that directory.
#[derive(Debug)]
pub(crate) struct PublishedFile {
    dir: File,
    // Holds the published inode open until cleanup so an in-place unlink and
    // recreate cannot reuse `(dev, ino)` before `remove` checks it.
    _file: File,
    name: CString,
    path: PathBuf,
    dev: libc::dev_t,
    ino: libc::ino_t,
}

impl PublishedFile {
    /// Atomically publishes `text` at `name` inside `dir` (owner-only) and holds
    /// the original directory open together with the published file's identity.
    pub(crate) fn publish(dir: &Path, name: &str, text: &[u8]) -> Result<Self> {
        ensure!(
            !name.is_empty() && !name.contains('/'),
            "{name:?} is not a plain file name"
        );
        let target = CString::new(name).with_context(|| format!("invalid file name {name:?}"))?;
        let dir_file = File::options()
            .read(true)
            .custom_flags(libc::O_DIRECTORY)
            .open(dir)
            .with_context(|| format!("opening {}", dir.display()))?;
        let dir_fd = dir_file.as_raw_fd();
        let (partial_name, mut file) = loop {
            let number = NEXT_PARTIAL.fetch_add(1, Ordering::Relaxed);
            let partial = CString::new(format!(".{name}.{}-{number}.partial", process::id()))
                .with_context(|| format!("invalid file name {name:?}"))?;
            match Entry(dir_fd, &partial).create_file() {
                Ok(file) => break (partial, file),
                Err(error) if error.kind() == ErrorKind::AlreadyExists => {}
                Err(error) => {
                    let partial_path = dir.join(partial.to_string_lossy().as_ref());
                    return Err(error)
                        .with_context(|| format!("creating {}", partial_path.display()));
                }
            }
        };
        let partial_entry = Entry(dir_fd, &partial_name);
        let target_entry = Entry(dir_fd, &target);
        let published = file
            .write_all(text)
            .and_then(|()| fstat(&file))
            .and_then(|stat| {
                partial_entry.rename_to(target_entry)?;
                Ok(stat)
            });
        match published {
            Ok(stat) => Ok(Self {
                dir: dir_file,
                _file: file,
                name: target,
                path: dir.join(name),
                dev: stat.st_dev,
                ino: stat.st_ino,
            }),
            Err(error) => {
                let _ = partial_entry.unlink(0);
                Err(error).with_context(|| format!("writing {}", dir.join(name).display()))
            }
        }
    }

    /// The path at which this file was published.
    pub(crate) fn path(&self) -> &Path {
        &self.path
    }

    /// Unlinks the file from the original directory only if its identity still
    /// matches what [`Self::publish`] created, surfacing genuine removal errors.
    pub(crate) fn remove(&self) -> Result<()> {
        let entry = Entry(self.dir.as_raw_fd(), &self.name);
        let stat = match entry.stat_nofollow() {
            Ok(stat) => stat,
            Err(error) if error.kind() == ErrorKind::NotFound => return Ok(()),
            Err(error) => {
                return Err(error).with_context(|| format!("inspecting {}", self.path.display()));
            }
        };
        if (stat.st_mode & libc::S_IFMT) != libc::S_IFREG
            || stat.st_dev != self.dev
            || stat.st_ino != self.ino
        {
            return Ok(());
        }
        match entry.unlink(0) {
            Ok(()) => Ok(()),
            Err(error) if error.kind() == ErrorKind::NotFound => Ok(()),
            Err(error) => Err(error).with_context(|| format!("removing {}", self.path.display())),
        }
    }
}

/// Removes the file an earlier run left at `path`, so that this run writes
/// a file of its own there. A link that stands there is removed and not
/// followed: a run writes into its run folder alone.
pub(crate) fn make_way(path: &Path) -> Result<()> {
    match fs::remove_file(path) {
        Err(error) if error.kind() != ErrorKind::NotFound => {
            Err(error).with_context(|| format!("removing {}", path.display()))
        }
        _ => Ok(()),
    }
}

/// The builder of folders open to their owner alone.
pub(crate) fn own_folders() -> DirBuilder {
    let mut builder = DirBuilder::new();
    builder.mode(0o700);
    builder
}

/// The harness opens the folder in private staging before publishing it.
/// Every move requires a vacant name, and cleanup may empty and remove only
/// the staged folder whose device and inode match this handle.
///
/// Without `--out`, a passing run removes links inside its folder without
/// following them. If another folder has taken the path, the CLI preserves
/// it and reports the error on stderr without changing the exit code.
#[derive(Debug)]
pub struct RunFolder {
    folder: File,
    parent: File,
    staging: File,
    name: CString,
}

fn check_folder(held: &File, current: &fs::Metadata, kind: &str) -> Result<()> {
    let original = held.metadata()?;
    ensure!(
        (current.dev(), current.ino()) == (original.dev(), original.ino()),
        "the {kind} folder was replaced"
    );
    Ok(())
}

#[expect(
    unsafe_code,
    reason = "the staging folder must belong to the effective user"
)]
fn effective_user() -> libc::uid_t {
    // SAFETY: geteuid has no preconditions.
    unsafe { libc::geteuid() }
}

// Removing this directory by its public name would risk removing a replacement.
fn staging_name() -> String {
    format!(".gateway-e2e-{}", effective_user())
}

fn check_staging(folder: &File, path: &Path) -> Result<()> {
    let metadata = path.symlink_metadata()?;
    check_folder(folder, &metadata, "staging")?;
    ensure!(
        metadata.uid() == effective_user() && metadata.mode() & 0o077 == 0,
        "{} is not private to the user running the cells",
        path.display()
    );
    Ok(())
}

fn open_staging(under: &Path, parent: &File) -> Result<File> {
    let name = staging_name();
    let path = under.join(&name);
    let name = CString::new(name)?;
    let entry = Entry(parent.as_raw_fd(), &name);
    match entry.create() {
        Ok(()) => {}
        Err(error) if error.kind() == ErrorKind::AlreadyExists => {}
        Err(error) => return Err(error).with_context(|| format!("creating {}", path.display())),
    }
    let staging = entry
        .open()
        .with_context(|| format!("opening {}", path.display()))?;
    check_staging(&staging, &path)?;
    Ok(staging)
}

/// Skip occupied names, including empty folders left by earlier runs.
pub(crate) fn new_folder(
    under: &Path,
    names: impl IntoIterator<Item = String>,
) -> Result<(PathBuf, RunFolder)> {
    let parent = File::options()
        .read(true)
        .custom_flags(libc::O_DIRECTORY)
        .open(under)
        .with_context(|| format!("opening {}", under.display()))?;
    let staging = open_staging(under, &parent)?;
    for name in names {
        let path = under.join(&name);
        let name = CString::new(name)?;
        let slot = Entry(staging.as_raw_fd(), &name);
        let folder = match slot.publish(Entry(parent.as_raw_fd(), &name)) {
            Ok(folder) => folder,
            Err(error) if error.kind() == ErrorKind::AlreadyExists => continue,
            Err(error) => {
                return Err(error).with_context(|| format!("creating {}", path.display()))
            }
        };
        let made = RunFolder {
            folder,
            parent,
            staging,
            name,
        };
        made.check_path(&path)
            .with_context(|| format!("publishing {}", path.display()))?;
        return Ok((path, made));
    }
    bail!("no new run folder could be made under {}", under.display())
}

impl RunFolder {
    fn check_path(&self, path: &Path) -> Result<()> {
        check_folder(&self.folder, &path.symlink_metadata()?, "run")
    }

    pub(crate) fn remove(self, path: &Path) -> Result<()> {
        self.check_path(path)?;
        let private = path.with_file_name(staging_name());
        check_staging(&self.staging, &private)?;
        let public = Entry(self.parent.as_raw_fd(), &self.name);
        let slot = Entry(self.staging.as_raw_fd(), &self.name);
        let checked_folder = || -> Result<File> {
            let staged = slot.open()?;
            check_folder(&self.folder, &staged.metadata()?, "run")?;
            Ok(staged)
        };
        let restore = |error: anyhow::Error| {
            #[cfg(test)]
            tests::run(&tests::BEFORE_RESTORE, path);
            match slot.move_to(public) {
                Ok(()) => error,
                Err(why) => {
                    let staged = private.join(self.name.to_string_lossy().as_ref());
                    error.context(format!("restoring from {}: {why}", staged.display()))
                }
            }
        };

        #[cfg(test)]
        tests::run(&tests::BEFORE_STAGING, path);
        public.move_to(slot)?;
        let staged = checked_folder().map_err(restore)?;
        #[cfg(test)]
        tests::run(&tests::BEFORE_WALK, path);
        let emptied = empty_folder(staged);
        // Only the entry we moved from the public name belongs back there.
        if let Err(changed) = checked_folder() {
            emptied?;
            return Err(changed);
        }
        emptied
            .and_then(|()| slot.unlink(libc::AT_REMOVEDIR))
            .map_err(|error| restore(error.into()))
    }
}

fn status(result: i32) -> io::Result<()> {
    if result == 0 {
        Ok(())
    } else {
        Err(io::Error::last_os_error())
    }
}

#[derive(Clone, Copy)]
struct Entry<'a>(RawFd, &'a CStr);

#[expect(
    unsafe_code,
    reason = "stable Rust lacks directory-relative operations on Unix"
)]
impl Entry<'_> {
    fn create(self) -> io::Result<()> {
        // SAFETY: the name is NUL-terminated and the parent descriptor is live.
        status(unsafe { libc::mkdirat(self.0, self.1.as_ptr(), 0o700) })
    }

    fn publish(self, public: Self) -> io::Result<File> {
        self.create()?;
        let opened = self.open().and_then(|folder| {
            self.move_to(public)?;
            Ok(folder)
        });
        if opened.is_err() {
            self.unlink(libc::AT_REMOVEDIR)?;
        }
        opened
    }

    fn move_to(self, to: Self) -> io::Result<()> {
        let (from, old) = (self.0, self.1.as_ptr());
        let (dest, new) = (to.0, to.1.as_ptr());
        // SAFETY: both names are NUL-terminated and both parents stay open.
        cfg_select! {
            target_vendor = "apple" => {
                status(unsafe { libc::renameatx_np(from, old, dest, new, libc::RENAME_EXCL) })
            }
            any(
                all(target_os = "linux", not(target_env = "uclibc")),
                target_os = "freebsd",
                target_os = "redox"
            ) => status(unsafe { libc::renameat2(from, old, dest, new, libc::RENAME_NOREPLACE) }),
            target_os = "android" => status(unsafe {
                libc::renameat2(from, old, dest, new, libc::RENAME_NOREPLACE.cast_unsigned())
            }),
            _ => Err::<(), _>(io::Error::new(
                ErrorKind::Unsupported,
                "no exclusive rename, use --out",
            )),
        }?;
        #[cfg(test)]
        tests::after_rename();
        Ok(())
    }

    fn open(self) -> io::Result<File> {
        let flags = libc::O_RDONLY | libc::O_CLOEXEC | libc::O_DIRECTORY | libc::O_NOFOLLOW;
        // SAFETY: the name is live and openat returns a new owned descriptor on success.
        let fd = unsafe { libc::openat(self.0, self.1.as_ptr(), flags) };
        if fd < 0 {
            return Err(io::Error::last_os_error());
        }
        Ok(unsafe { File::from_raw_fd(fd) })
    }

    fn unlink(self, flags: i32) -> io::Result<()> {
        // SAFETY: the name is a single NUL-terminated component in the open folder.
        status(unsafe { libc::unlinkat(self.0, self.1.as_ptr(), flags) })
    }

    fn create_file(self) -> io::Result<File> {
        let flags =
            libc::O_WRONLY | libc::O_CREAT | libc::O_EXCL | libc::O_CLOEXEC | libc::O_NOFOLLOW;
        // SAFETY: the name is NUL-terminated, mode is passed as c_uint per variadic openat,
        // and openat returns a new owned descriptor on success.
        let fd = unsafe {
            libc::openat(
                self.0,
                self.1.as_ptr(),
                flags,
                libc::c_uint::from(0o600_u16),
            )
        };
        if fd < 0 {
            return Err(io::Error::last_os_error());
        }
        // SAFETY: `fd` is a valid, newly opened file descriptor owned by this process.
        Ok(unsafe { File::from_raw_fd(fd) })
    }

    fn rename_to(self, to: Self) -> io::Result<()> {
        // SAFETY: both names are NUL-terminated and both parent descriptors stay open.
        status(unsafe { libc::renameat(self.0, self.1.as_ptr(), to.0, to.1.as_ptr()) })
    }

    fn stat_nofollow(self) -> io::Result<libc::stat> {
        // SAFETY: `libc::stat` is a plain C struct; fstatat writes all fields on success.
        let mut stat: libc::stat = unsafe { std::mem::zeroed() };
        // SAFETY: the name is NUL-terminated and the parent descriptor stays open.
        status(unsafe {
            libc::fstatat(
                self.0,
                self.1.as_ptr(),
                &raw mut stat,
                libc::AT_SYMLINK_NOFOLLOW,
            )
        })?;
        Ok(stat)
    }
}

#[expect(
    unsafe_code,
    reason = "stable Rust lacks raw dev_t/ino_t matching fstatat"
)]
fn fstat(file: &File) -> io::Result<libc::stat> {
    // SAFETY: `libc::stat` is a plain C struct; fstat writes all fields on success.
    let mut stat: libc::stat = unsafe { std::mem::zeroed() };
    // SAFETY: `file` holds a live descriptor owned by this process.
    status(unsafe { libc::fstat(file.as_raw_fd(), &raw mut stat) })?;
    Ok(stat)
}

struct Entries(*mut libc::DIR);

#[expect(
    unsafe_code,
    reason = "closedir releases the stream and its descriptor"
)]
impl Drop for Entries {
    fn drop(&mut self) {
        // SAFETY: fdopendir transferred ownership of the descriptor to this stream.
        unsafe { libc::closedir(self.0) };
    }
}

#[expect(
    unsafe_code,
    reason = "stable Rust cannot read a directory by descriptor"
)]
impl Entries {
    fn open(folder: File) -> io::Result<Self> {
        // SAFETY: folder owns the descriptor and gives it up only on success.
        let stream = unsafe { libc::fdopendir(folder.as_raw_fd()) };
        if stream.is_null() {
            return Err(io::Error::last_os_error());
        }
        let _ = folder.into_raw_fd();
        Ok(Self(stream))
    }

    fn read(&mut self) -> io::Result<Option<&CStr>> {
        // SAFETY: errno belongs to this thread. Only a null with zero errno means EOF.
        let (entry, code) = unsafe {
            let errno = cfg_select! {
                any(target_vendor = "apple", target_os = "freebsd") => libc::__error(),
                any(target_os = "linux", target_os = "redox") => libc::__errno_location(),
                target_os = "android" => libc::__errno(),
                _ => Err::<*mut i32, _>(ErrorKind::Unsupported)?,
            };
            *errno = 0;
            let entry = libc::readdir(self.0);
            #[cfg(test)]
            let entry = tests::read_result(entry, &mut *errno);
            (entry, *errno)
        };
        if entry.is_null() {
            return match code {
                0 => Ok(None),
                code => Err(io::Error::from_raw_os_error(code)),
            };
        }
        // SAFETY: the exclusive borrow keeps the name valid until the next read.
        Ok(Some(unsafe {
            CStr::from_ptr((&raw const (*entry).d_name).cast())
        }))
    }
}

fn empty_folder(folder: File) -> io::Result<()> {
    let fd = folder.as_raw_fd();
    let mut entries = Entries::open(folder)?;
    while let Some(name) = entries.read()? {
        if name == c"." || name == c".." {
            continue;
        }
        let child = Entry(fd, name);
        let flags = match child.open() {
            Ok(folder) => {
                empty_folder(folder)?;
                libc::AT_REMOVEDIR
            }
            Err(error) if matches!(error.raw_os_error(), Some(libc::ENOTDIR | libc::ELOOP)) => 0,
            Err(error) => return Err(error),
        };
        child.unlink(flags)?;
    }
    Ok(())
}

#[cfg(test)]
#[path = "../tests/unit/files/tests.rs"]
mod tests;

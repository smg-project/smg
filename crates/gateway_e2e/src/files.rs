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
const DOCUMENT_BYTES: u64 = 128 * 1024;
/// The most of a program's log read at once.
const LOG_PART: u64 = 64 * 1024;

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
    file.take(DOCUMENT_BYTES + 1)
        .read_to_end(&mut text)
        .with_context(reading)?;
    ensure!(
        text.len() as u64 <= DOCUMENT_BYTES,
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
    try_log_holds(path, text).unwrap_or_default()
}

pub(crate) fn try_log_holds(path: &Path, text: &str) -> io::Result<bool> {
    let text = text.as_bytes();
    let mut file = open_file(path)?;
    let mut seen = Vec::new();
    loop {
        // The tail of the part before is kept, for a `text` that spans two.
        seen.drain(..seen.len().saturating_sub(text.len()));
        match (&mut file).take(LOG_PART).read_to_end(&mut seen)? {
            0 => return Ok(false),
            _ if seen.windows(text.len()).any(|at| at == text) => return Ok(true),
            _ => {}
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
    static NEXT: AtomicU64 = AtomicU64::new(0);
    let name = path.file_name().map(|name| name.to_string_lossy());
    let name = name.with_context(|| format!("{} names no file", path.display()))?;
    let (partial, mut file) = loop {
        let number = NEXT.fetch_add(1, Ordering::Relaxed);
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

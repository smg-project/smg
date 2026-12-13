//! Files the harness reads, in bounded parts, and files and folders it
//! makes, open to their owner alone.

use std::{
    fs::{self, DirBuilder, File, OpenOptions},
    io::{self, ErrorKind, Read, Seek, SeekFrom, Write},
    os::unix::fs::{DirBuilderExt, OpenOptionsExt},
    path::Path,
    process,
    sync::atomic::{AtomicU64, Ordering},
};

use anyhow::{ensure, Context, Result};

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

pub(crate) fn remove_folder(path: &Path, folder: &File) -> Result<()> {
    use std::os::unix::fs::MetadataExt;

    let original = folder.metadata()?;
    let check = || -> Result<()> {
        let current = path.symlink_metadata()?;
        ensure!(
            (current.dev(), current.ino()) == (original.dev(), original.ino()),
            "the run folder was replaced"
        );
        Ok(())
    };
    check()?;
    empty_folder(folder.try_clone()?)?;
    check()?;
    fs::remove_dir(path)?;
    Ok(())
}

#[expect(
    unsafe_code,
    reason = "stable Rust has no directory-relative traversal and removal on Unix"
)]
fn empty_folder(folder: File) -> io::Result<()> {
    use std::{
        ffi::CStr,
        os::fd::{AsRawFd, FromRawFd, IntoRawFd},
    };

    struct Entries(*mut libc::DIR);
    impl Drop for Entries {
        fn drop(&mut self) {
            // SAFETY: Entries owns the stream and its descriptor after fdopendir succeeds.
            unsafe { libc::closedir(self.0) };
        }
    }

    // SAFETY: folder owns a live descriptor and gives it up only on success.
    let stream = unsafe { libc::fdopendir(folder.as_raw_fd()) };
    if stream.is_null() {
        return Err(io::Error::last_os_error());
    }
    let entries = Entries(stream);
    let fd = folder.into_raw_fd();
    loop {
        // SAFETY: the stream stays open and its name is valid until its next readdir.
        let entry = unsafe { libc::readdir(entries.0) };
        if entry.is_null() {
            // Any entries left by a read error will prevent removal of the folder.
            return Ok(());
        }
        let name = unsafe { CStr::from_ptr((&raw const (*entry).d_name).cast()) };
        if name == c"." || name == c".." {
            continue;
        }
        let flags = libc::O_RDONLY | libc::O_CLOEXEC | libc::O_DIRECTORY | libc::O_NOFOLLOW;
        // SAFETY: fd is live and name is one NUL-terminated component for both calls.
        let child = unsafe { libc::openat(fd, name.as_ptr(), flags) };
        let remove = if child >= 0 {
            // SAFETY: openat returned a new descriptor owned by this call.
            empty_folder(unsafe { File::from_raw_fd(child) })?;
            libc::AT_REMOVEDIR
        } else {
            let error = io::Error::last_os_error();
            if !matches!(error.raw_os_error(), Some(libc::ENOTDIR | libc::ELOOP)) {
                return Err(error);
            }
            0
        };
        if unsafe { libc::unlinkat(fd, name.as_ptr(), remove) } != 0 {
            return Err(io::Error::last_os_error());
        }
    }
}

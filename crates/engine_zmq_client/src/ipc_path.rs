//! The `ipc://` paths engines dial. Each leads to the socket that bound it last, and goes with it.

use std::{
    fs::{self, File, TryLockError},
    hash::{BuildHasher, RandomState},
    io::{Error, ErrorKind, Result},
    os::unix::{
        fs::MetadataExt,
        net::{SocketAddr, UnixListener},
    },
    path::{Path, PathBuf},
    sync::{Mutex, MutexGuard, PoisonError},
    time::Duration,
};

const MAX_SIDE_ATTEMPTS: usize = 16;
const NO_ROOM: &str = "the socket path leaves no room for a two-character name beside it";

static IN_PROCESS: Mutex<()> = Mutex::new(());

type Bound = (UnixListener, IpcPath);

/// A path that leads to one bound socket; dropping it removes the path if it still leads there.
pub(crate) struct IpcPath {
    path: PathBuf,
    /// The socket file's device and inode numbers, which `_pin` keeps from a later file.
    file: (u64, u64),
    _pin: UnixListener,
}

/// Bind a listener that `path` leads to; a path that exists is refused and left as it is.
///
/// A dropped zeromq socket unlinks the name it bound from a task nothing can wait for, so that
/// unlink could remove `path` under a later socket. The listener therefore binds a side name of
/// its own, `path` becomes a second link to it, and the side name is gone when this returns.
pub(crate) fn listen(path: &Path) -> Result<Bound> {
    listen_beside(|| name_beside(path), path)
}

fn listen_beside(mut side_name: impl FnMut() -> Result<PathBuf>, path: &Path) -> Result<Bound> {
    // A path too long to dial can still be linked, so it is refused as a bind of it would be.
    SocketAddr::from_pathname(path)?;
    let _guard = lock_path(path);
    let mut last = Error::from(ErrorKind::AddrInUse);
    for _ in 0..MAX_SIDE_ATTEMPTS {
        let side = side_name()?;
        if side == path {
            continue;
        }
        match listen_by(&side, path) {
            Ok(bound) => return Ok(bound),
            Err(error) => match error.kind() {
                // Another socket has the side name, or the late unlink of an earlier one took it.
                ErrorKind::AddrInUse | ErrorKind::NotFound => last = error,
                ErrorKind::AlreadyExists => return Err(ErrorKind::AddrInUse.into()),
                _ => return Err(error),
            },
        }
    }
    Err(last)
}

fn listen_by(side: &Path, path: &Path) -> Result<Bound> {
    let listener = UnixListener::bind(side)?;
    let linked = file_at(side).and_then(|file| {
        let pin = listener.try_clone()?;
        fs::hard_link(side, path)?;
        Ok(IpcPath {
            path: path.to_path_buf(),
            file,
            _pin: pin,
        })
    });
    let _ = fs::remove_file(side);
    Ok((listener, linked?))
}

/// Held by every bind and removal, never across an `.await`. The fields drop in this order.
struct PathGuard {
    _in_process: MutexGuard<'static, ()>,
    _dir: Option<File>,
}

/// The directory's lock comes first, so that a wait for it never holds up the rest of the process.
fn lock_path(path: &Path) -> PathGuard {
    let dir = try_lock_parent(path, std::thread::sleep);
    PathGuard {
        _in_process: IN_PROCESS.lock().unwrap_or_else(PoisonError::into_inner),
        _dir: dir,
    }
}

/// Keeps other processes out where it can. It gives up at once on a directory it cannot read or
/// lock, and after 20 ms of `sleep` on one that another program keeps locked, as `/tmp` may be.
fn try_lock_parent(path: &Path, mut sleep: impl FnMut(Duration)) -> Option<File> {
    let dir = File::open(path.with_file_name(".")).ok()?;
    for micros in [0, 100, 200, 500].into_iter().chain([1_000; 19]) {
        sleep(Duration::from_micros(micros));
        match dir.try_lock() {
            Err(TryLockError::WouldBlock) => {}
            tried => return tried.is_ok().then_some(dir),
        }
    }
    None
}

/// A random hidden name in `path`'s directory: 64 bits, or as many as a socket's path has room for.
fn name_beside(path: &Path) -> Result<PathBuf> {
    let name = format!(".{:016x}", RandomState::new().hash_one(std::process::id()));
    (2..=name.len())
        .rev()
        .map(|len| path.with_file_name(&name[..len]))
        .find(|side| SocketAddr::from_pathname(side).is_ok())
        .ok_or_else(|| Error::new(ErrorKind::InvalidInput, NO_ROOM))
}

fn file_at(path: &Path) -> Result<(u64, u64)> {
    fs::symlink_metadata(path).map(|file| (file.dev(), file.ino()))
}

impl Drop for IpcPath {
    fn drop(&mut self) {
        let _guard = lock_path(&self.path);
        // Without the directory's lock, a file another process puts here in between is lost.
        if file_at(&self.path).is_ok_and(|file| file == self.file) {
            let _ = fs::remove_file(&self.path);
        }
    }
}

#[cfg(test)]
mod tests;

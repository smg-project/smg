//! The `ipc://` paths engines dial. Each leads to the socket that bound it last, and goes with it.

use std::{
    ffi::OsString,
    fs::{self, File, TryLockError},
    future::Future,
    hash::{BuildHasher, RandomState},
    io::{Error, ErrorKind, Read, Result, Write},
    mem,
    os::{
        fd::OwnedFd,
        unix::{
            fs::{MetadataExt, OpenOptionsExt},
            net::{SocketAddr, UnixDatagram, UnixListener},
        },
    },
    path::{Path, PathBuf},
    thread,
    time::Duration,
};

use futures::StreamExt;
use tracing::warn;
use zeromq::{Socket, ZmqResult};

/// No engine is given a name that starts so.
const OWN_NAME: &str = ".smg-";
const LOCK_MAGIC: &[u8] = b"smg-ipc-lock\n";
const MAX_SIDE_ATTEMPTS: usize = 16;
const MAX_WAITS: usize = 100;
const PAUSE: Duration = Duration::from_millis(1);

// O_NOFOLLOW | O_NONBLOCK per Unix ABI (0x8000|0x800 arm/aarch64/ppc/m68k, 0x20000|0x80 mips,
// 0x20000|0x4000 sparc, 0x20000|0x800 other Linux/Android, 0x100|0x4 Apple/BSD).
const LOCK_OPEN_FLAGS: i32 = if cfg!(any(target_os = "linux", target_os = "android")) {
    if cfg!(any(
        target_arch = "arm",
        target_arch = "aarch64",
        target_arch = "powerpc",
        target_arch = "powerpc64",
        target_arch = "m68k"
    )) {
        0x8800
    } else if cfg!(any(target_arch = "mips", target_arch = "mips64")) {
        0x20080
    } else if cfg!(any(target_arch = "sparc", target_arch = "sparc64")) {
        0x24000
    } else {
        0x20800
    }
} else if cfg!(any(
    target_os = "macos",
    target_os = "ios",
    target_os = "freebsd",
    target_os = "openbsd",
    target_os = "netbsd",
    target_os = "dragonfly"
)) {
    0x0104
} else {
    0
};

type FileId = (u64, u64);

/// Bind `socket` at `path`, which leads to it until zeromq drops it, whichever task that is in.
///
/// A dropped zeromq socket unlinks the name it bound from a task nothing can wait for, so that
/// unlink could remove `path` under a later socket. The listener therefore binds a reserved side
/// name kept on disk until zeromq closes it, and `path` is a second link removed under a lock.
pub(crate) async fn bind<S: Socket + 'static>(socket: &mut S, path: &Path) -> ZmqResult<()> {
    let closing = attach(socket, path).await?;
    #[expect(
        clippy::disallowed_methods,
        reason = "ends with the socket; a runtime that stops first drops it, and the path goes"
    )]
    tokio::spawn(closing);
    Ok(())
}

/// Gives what is left to do: it waits for zeromq to drop `socket`, and then closes the listener.
async fn attach<S: Socket + 'static>(
    socket: &mut S,
    path: &Path,
) -> ZmqResult<impl Future<Output = ()> + Send + 'static> {
    let (mut listening, mut watch) = (S::new(), S::new());
    // A socket without a name: no peer can reach it, and zeromq has nothing to unlink.
    let unreachable = OwnedFd::from(UnixDatagram::unbound()?);
    watch.bind_listener(UnixListener::from(unreachable)).await?;
    let mut dropped = watch.monitor();

    let (listener, held) = listen(path)?;
    socket.bind_listener(listener).await?;
    mem::swap(socket.binds(), listening.binds());
    // zeromq ends what `socket` binds as it drops it, and that alone keeps this monitor open.
    mem::swap(socket.binds(), watch.binds());
    Ok(async move {
        while dropped.next().await.is_some() {}
        close(held, listening).await;
    })
}

async fn close<S: Socket>(mut held: IpcPath, listening: S) {
    held.unlink_path();
    listening.close().await;
    drop(held);
}

/// A path and its reserved side name for one bound socket; drop removes both if still ours.
struct IpcPath {
    path: Option<PathBuf>,
    side: PathBuf,
    /// The socket file's device and inode numbers, which `_pin` keeps from a later file.
    file: FileId,
    _pin: UnixListener,
}

/// Bind a listener that `path` leads to; a path that exists is refused and left as it is.
fn listen(path: &Path) -> Result<(UnixListener, IpcPath)> {
    listen_beside(|| side_name(path), path)
}

fn listen_beside(
    mut side_name: impl FnMut() -> Result<PathBuf>,
    path: &Path,
) -> Result<(UnixListener, IpcPath)> {
    // A path too long to dial can still be linked, so it is refused as a bind of it would be.
    SocketAddr::from_pathname(path)?;
    let name = path.file_name().unwrap_or_default();
    if name.as_encoded_bytes().starts_with(OWN_NAME.as_bytes()) {
        let refusal = format!("a socket's file name must not start with `{OWN_NAME}`");
        return Err(Error::new(ErrorKind::InvalidInput, refusal));
    }
    let _lock = lock(path, || thread::sleep(PAUSE))?;
    let mut last = Error::from(ErrorKind::AddrInUse);
    for _ in 0..MAX_SIDE_ATTEMPTS {
        match listen_by(side_name()?, path, |name| fs::remove_file(name)) {
            Ok(bound) => return Ok(bound),
            Err(error) => match error.kind() {
                ErrorKind::AddrInUse | ErrorKind::NotFound => last = error,
                ErrorKind::AlreadyExists => return Err(ErrorKind::AddrInUse.into()),
                _ => return Err(error),
            },
        }
    }
    Err(last)
}

fn listen_by(
    side: PathBuf,
    path: &Path,
    unlink: impl Fn(&Path) -> Result<()>,
) -> Result<(UnixListener, IpcPath)> {
    let listener = UnixListener::bind(&side)?;
    let linked = file_at(&side).and_then(|file| {
        let pin = listener.try_clone()?;
        fs::hard_link(&side, path)?;
        Ok((file, pin))
    });
    match linked {
        Ok((file, _pin)) => Ok((
            listener,
            IpcPath {
                path: Some(path.to_path_buf()),
                side,
                file,
                _pin,
            },
        )),
        Err(error) => {
            if let Err(cleanup) = or_missing(unlink(&side)) {
                warn!(path = %side.display(), error = %cleanup, "the side name of a refused ipc bind stays");
            }
            Err(error)
        }
    }
}

/// A random name beside `path`, as long as a socket's path has room for.
fn side_name(path: &Path) -> Result<PathBuf> {
    let random = RandomState::new().hash_one(std::process::id());
    let name = format!("{OWN_NAME}{random:016x}");
    (OWN_NAME.len() + 1..=name.len())
        .rev()
        .map(|len| path.with_file_name(&name[..len]))
        .find(|side| SocketAddr::from_pathname(side).is_ok())
        .ok_or_else(|| {
            let refusal = format!("the socket path leaves no room for `{OWN_NAME}?` beside it");
            Error::new(ErrorKind::InvalidInput, refusal)
        })
}

impl IpcPath {
    fn unlink_path(&mut self) {
        if let Some(path) = self.path.take() {
            if let Err(error) = or_missing(remove_at(&path, self.file, || thread::sleep(PAUSE))) {
                warn!(path = %path.display(), %error, "the path of a closed ipc socket stays");
            }
        }
    }
}

fn remove_at(path: &Path, file: FileId, pause: impl FnMut()) -> Result<()> {
    let _lock = lock(path, pause)?;
    unlink_own(path, file, |p| fs::remove_file(p))
}

impl Drop for IpcPath {
    fn drop(&mut self) {
        self.unlink_path();
        if let Err(error) = or_missing(unlink_own(&self.side, self.file, |p| fs::remove_file(p))) {
            warn!(path = %self.side.display(), %error, "the side name of a closed ipc socket stays");
        }
    }
}

/// Held by every bind and removal of `path`, in any process: a removal without it could take the
/// file of a socket bound after the removal looked. Whoever does not get it does nothing.
fn lock(path: &Path, mut pause: impl FnMut()) -> Result<OwnFile> {
    let mut name = OsString::from(OWN_NAME);
    name.push("lock-");
    name.push(path.file_name().unwrap_or_default());
    let name = path.with_file_name(name);
    for _ in 0..MAX_WAITS {
        match lock_options().open(&name) {
            Ok(file) => {
                if let Some(own) = adopt_lock(&name, file)? {
                    return Ok(own);
                }
            }
            Err(error) if error.kind() == ErrorKind::NotFound => {
                if let Some(own) = create_lock(&name)? {
                    return Ok(own);
                }
            }
            Err(error) => return Err(error),
        }
        pause();
    }
    let refusal = format!("no lock on {}: resource busy", name.display());
    Err(Error::new(ErrorKind::WouldBlock, refusal))
}

fn lock_options() -> fs::OpenOptions {
    let mut options = File::options();
    options.read(true).write(true).custom_flags(LOCK_OPEN_FLAGS);
    options
}

fn adopt_lock(name: &Path, file: File) -> Result<Option<OwnFile>> {
    match file.try_lock() {
        Ok(()) => {}
        Err(TryLockError::WouldBlock) => return Ok(None),
        Err(TryLockError::Error(error)) => return Err(error),
    }
    let meta = file.metadata()?;
    if file_at(name).ok() != Some(id_of(&meta)) {
        return Ok(None);
    }
    if !meta.is_file() {
        let refusal = format!("{} is not a regular lock file", name.display());
        return Err(Error::new(ErrorKind::AlreadyExists, refusal));
    }
    let mut tag = Vec::with_capacity(LOCK_MAGIC.len() + 1);
    (&file)
        .take(LOCK_MAGIC.len() as u64 + 1)
        .read_to_end(&mut tag)?;
    if tag != LOCK_MAGIC {
        let refusal = format!("{} is not a lock file of this gateway", name.display());
        return Err(Error::new(ErrorKind::AlreadyExists, refusal));
    }
    Ok(Some(OwnFile {
        path: name.to_path_buf(),
        file,
    }))
}

fn create_lock(name: &Path) -> Result<Option<OwnFile>> {
    let random = RandomState::new().hash_one(std::process::id());
    let tmp = name.with_file_name(format!("{OWN_NAME}tmp-{random:016x}"));
    let mut file = lock_options().create_new(true).mode(0o600).open(&tmp)?;
    let linked = (|| {
        file.write_all(LOCK_MAGIC)?;
        file.try_lock().map_err(Error::from)?;
        fs::hard_link(&tmp, name)
    })();
    if let Err(error) = or_missing(fs::remove_file(&tmp)) {
        warn!(path = %tmp.display(), %error, "a temp lock file beside an ipc socket stays");
    }
    match linked {
        Ok(()) => Ok(Some(OwnFile {
            path: name.to_path_buf(),
            file,
        })),
        Err(error) if error.kind() == ErrorKind::AlreadyExists => Ok(None),
        Err(error) => Err(error),
    }
}

/// A file with a name of this module's own. It goes before `file` closes and lets go of a lock.
struct OwnFile {
    path: PathBuf,
    file: File,
}

impl Drop for OwnFile {
    fn drop(&mut self) {
        let own = self.file.metadata().map(|file| id_of(&file));
        let removed = own.and_then(|own| unlink_own(&self.path, own, |path| fs::remove_file(path)));
        if let Err(error) = or_missing(removed) {
            warn!(path = %self.path.display(), %error, "a file beside an ipc socket stays");
        }
    }
}

fn unlink_own(path: &Path, own: FileId, unlink: impl Fn(&Path) -> Result<()>) -> Result<()> {
    if file_at(path)? == own {
        unlink(path)?;
    }
    Ok(())
}

fn file_at(path: &Path) -> Result<FileId> {
    fs::symlink_metadata(path).map(|file| id_of(&file))
}

fn id_of(file: &fs::Metadata) -> FileId {
    (file.dev(), file.ino())
}

fn or_missing(removed: Result<()>) -> Result<()> {
    removed.or_else(|error| match error.kind() {
        ErrorKind::NotFound => Ok(()),
        _ => Err(error),
    })
}

#[cfg(test)]
mod tests;

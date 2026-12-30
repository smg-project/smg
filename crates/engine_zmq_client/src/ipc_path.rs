//! The `ipc://` paths engines dial. Each leads to the socket that bound it last, and goes with it.

use std::{
    ffi::OsString,
    fs::{self, File},
    future::Future,
    hash::{BuildHasher, RandomState},
    io::{Error, ErrorKind, Result},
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
use tokio::time::sleep;
use tracing::warn;
use zeromq::{Socket, ZmqResult};

/// No engine is given a name that starts so.
const OWN_NAME: &str = ".smg-";
const MAX_SIDE_ATTEMPTS: usize = 16;
/// How often a name that another bind or removal has is tried, `PAUSE` apart.
const MAX_WAITS: usize = 100;
const PAUSE: Duration = Duration::from_millis(1);

type FileId = (u64, u64);

/// Bind `socket` at `path`, which leads to it until zeromq drops it, whichever task that is in.
///
/// A dropped zeromq socket unlinks the name it bound from a task nothing can wait for, so that
/// unlink could remove `path` under a later socket. The listener therefore binds a side name,
/// `path` is a second link to it, and a task closes the listener once `path` is gone.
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

async fn close<S: Socket>(held: IpcPath, listening: S) {
    let side = held.side.clone();
    drop(held);
    let _side = placeholder(side).await;
    listening.close().await;
}

/// zeromq unlinks whatever has the side name, and warns if nothing does. This file keeps the name
/// from every other bind until then; without it, as in a directory that is gone, zeromq warns.
async fn placeholder(side: PathBuf) -> Option<OwnFile> {
    for _ in 0..MAX_WAITS {
        match File::create_new(&side) {
            Ok(file) => return Some(OwnFile { path: side, file }),
            Err(error) if error.kind() == ErrorKind::AlreadyExists => sleep(PAUSE).await,
            Err(_) => break,
        }
    }
    None
}

/// A path that leads to one bound socket; dropping it removes the path if it still leads there.
struct IpcPath {
    path: PathBuf,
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
                // Another bind has the side name, or a stopping runtime's unlink took it.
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
    if let Err(error) = or_missing(unlink(&side)) {
        if let Ok((file, _)) = &linked {
            if let Err(error) = or_missing(unlink_own(path, *file, &unlink)) {
                warn!(path = %path.display(), %error, "the path of a refused ipc bind stays");
            }
        }
        return Err(error);
    }
    let (file, _pin) = linked?;
    let path = path.to_path_buf();
    Ok((
        listener,
        IpcPath {
            path,
            side,
            file,
            _pin,
        },
    ))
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
    fn remove(&self, pause: impl FnMut()) -> Result<()> {
        let _lock = lock(&self.path, pause)?;
        unlink_own(&self.path, self.file, |path| fs::remove_file(path))
    }
}

impl Drop for IpcPath {
    fn drop(&mut self) {
        if let Err(error) = or_missing(self.remove(|| thread::sleep(PAUSE))) {
            warn!(path = %self.path.display(), %error, "the path of a closed ipc socket stays");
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
    let mut options = File::options();
    options.read(true).write(true).mode(0o600);
    options.create(true).truncate(false);
    let mut last = Error::from(ErrorKind::WouldBlock);
    for _ in 0..MAX_WAITS {
        let file = options.open(&name)?;
        match file.try_lock() {
            Ok(()) if file_at(&name).ok() == Some(id_of(&file.metadata()?)) => {
                return Ok(OwnFile { path: name, file });
            }
            // Its last holder took the file away after it was opened here.
            Ok(()) => {}
            Err(error) => last = error.into(),
        }
        pause();
    }
    let refusal = format!("no lock on {}: {last}", name.display());
    Err(Error::new(last.kind(), refusal))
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

//! The `ipc://` paths engines dial. Each leads to the socket that bound it last, and goes with it.

#[cfg(target_os = "linux")]
use std::os::unix::fs::PermissionsExt;
use std::{
    ffi::OsString,
    fs::{self, File, TryLockError},
    future::Future,
    hash::{BuildHasher, RandomState},
    io::{Error, ErrorKind, Read, Result, Write},
    os::{
        fd::OwnedFd,
        unix::{
            fs::{FileTypeExt, MetadataExt, OpenOptionsExt},
            net::{SocketAddr, UnixDatagram, UnixListener},
        },
    },
    path::{Path, PathBuf},
};

use futures::StreamExt;
use tracing::warn;
use zeromq::{Socket, ZmqResult};

/// No engine is given a name that starts so.
const OWN_NAME: &str = ".smg-";
const LOCK_MAGIC: &[u8] = b"smg-ipc-lock\n";
const MAX_SIDE_ATTEMPTS: usize = 16;
const MAX_WAITS: usize = 100;
const PAUSE: std::time::Duration = std::time::Duration::from_millis(1);

// O_NOFOLLOW | O_NONBLOCK per Unix ABI; unlisted targets fail to compile rather than silently
// falling back to 0 and re-enabling symlink traversal.
macro_rules! lock_open_flags {
    ($($m:meta => $v:expr,)+) => {
        $(#[cfg($m)] const LOCK_OPEN_FLAGS: i32 = $v;)+
        #[cfg(not(any($($m),+)))]
        compile_error!("unsupported Unix target: define O_NOFOLLOW | O_NONBLOCK");
    };
}
lock_open_flags! {
    all(any(target_os = "linux", target_os = "android"), any(target_arch = "arm", target_arch = "aarch64", target_arch = "powerpc", target_arch = "powerpc64", target_arch = "m68k")) => 0x8800,
    all(target_os = "linux", any(target_arch = "mips", target_arch = "mips64")) => 0x20080,
    all(target_os = "linux", any(target_arch = "sparc", target_arch = "sparc64")) => 0x24000,
    all(any(target_os = "linux", target_os = "android"), any(target_arch = "x86", target_arch = "x86_64", target_arch = "riscv32", target_arch = "riscv64", target_arch = "s390x", target_arch = "loongarch64", target_arch = "csky", target_arch = "hexagon")) => 0x20800,
    any(target_os = "macos", target_os = "ios", target_os = "freebsd", target_os = "openbsd", target_os = "netbsd", target_os = "dragonfly") => 0x0104,
}

type FileId = (u64, u64);

/// Bind `socket` at `path`, which leads to it until zeromq drops it, whichever task that is in.
///
/// A dropped zeromq socket unlinks the name it bound from a task nothing can wait for, so that
/// unlink could remove `path` under a later socket. The listener therefore binds a reserved side
/// name kept on disk until zeromq closes it, and `path` is a second link removed under a lock.
pub(crate) async fn bind<S: Socket + 'static>(socket: &mut S, path: &Path) -> ZmqResult<()> {
    let closing = attach(socket, path).await?;
    #[expect(clippy::disallowed_methods, reason = "ends with socket or runtime")]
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

    let (listener, mut held) = listen_beside(|| side_name(path), path).await?;
    if let Err(error) = socket.bind_listener(listener).await {
        held.unlink_path().await;
        return Err(error);
    }
    std::mem::swap(socket.binds(), listening.binds());
    // zeromq ends what `socket` binds as it drops it, and that alone keeps this monitor open.
    std::mem::swap(socket.binds(), watch.binds());
    Ok(async move {
        while dropped.next().await.is_some() {}
        close(held, listening).await;
    })
}

async fn close<S: Socket>(mut held: IpcPath, listening: S) {
    held.unlink_path().await;
    listening.close().await;
    drop(held);
}

/// A path, reserved side name, `(dev, ino)` file id, and live fd pin; drop removes both if ours.
struct IpcPath(
    Option<PathBuf>,
    PathBuf,
    FileId,
    #[expect(dead_code, reason = "pins socket inode until drop")] UnixListener,
);

async fn listen_beside(
    mut side_name: impl FnMut() -> Result<PathBuf>,
    path: &Path,
) -> Result<(UnixListener, IpcPath)> {
    // A path too long to dial can still be linked, so it is refused as a bind of it would be.
    SocketAddr::from_pathname(path)?;
    let invalid = |msg: &str| Err(Error::new(ErrorKind::InvalidInput, msg));
    let Some(name) = path.file_name() else {
        return invalid("socket path must name a file");
    };
    if name.as_encoded_bytes().starts_with(OWN_NAME.as_bytes()) {
        return invalid("a socket's file name must not start with `.smg-`");
    }
    let _lock = lock(path, || tokio::time::sleep(PAUSE)).await?;
    let dir = path
        .parent()
        .filter(|d| !d.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    if let Ok(entries) = fs::read_dir(dir) {
        for entry in entries.flatten() {
            reclaim_side(&entry.path());
        }
    }
    let mut last = Error::from(ErrorKind::AddrInUse);
    let try_bind = |s: PathBuf| listen_by(s, path, |p| fs::remove_file(p));
    for _ in 0..MAX_SIDE_ATTEMPTS {
        let side = side_name()?;
        let res = match try_bind(side.clone()) {
            Err(e) if e.kind() == ErrorKind::AddrInUse && reclaim_side(&side) => try_bind(side),
            other => other,
        };
        match res {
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
    let linked = fs::symlink_metadata(&side).and_then(|meta| {
        // Set sticky bit so systemd-tmpfiles keeps the public link (absent from /proc/net/unix).
        #[cfg(target_os = "linux")]
        fs::set_permissions(&side, fs::Permissions::from_mode(sticky_mode(meta.mode())))?;
        let pin = listener.try_clone()?;
        fs::hard_link(&side, path)?;
        Ok((id_of(&meta), pin))
    });
    match linked {
        Ok((file, pin)) => Ok((listener, IpcPath(Some(path.to_path_buf()), side, file, pin))),
        Err(error) => {
            warn_stays(&side, unlink(&side));
            Err(error)
        }
    }
}

/// A random name beside `path`, as long as a socket's path has room for.
fn side_name(path: &Path) -> Result<PathBuf> {
    let r = RandomState::new().hash_one(std::process::id());
    let name = format!("{OWN_NAME}{r:016x}");
    (OWN_NAME.len() + 1..=name.len())
        .rev()
        .map(|len| path.with_file_name(&name[..len]))
        .find(|side| SocketAddr::from_pathname(side).is_ok())
        .ok_or_else(|| Error::new(ErrorKind::InvalidInput, "no room for `.smg-?` beside path"))
}

/// Identify an unlinked-from-public, listener-less `.smg-<hex>` socket left by an unclean exit.
/// A datagram `connect` returns `EPROTOTYPE` on any live stream socket without waking `accept()`.
fn dead_side_id(path: &Path) -> Option<FileId> {
    let hex = path
        .file_name()?
        .as_encoded_bytes()
        .strip_prefix(OWN_NAME.as_bytes())?;
    let ok = (1..=16).contains(&hex.len()) && hex.iter().all(|b| b.is_ascii_hexdigit());
    let meta = ok.then(|| fs::symlink_metadata(path).ok())??;
    let dead = meta.file_type().is_socket()
        && meta.nlink() == 1
        && UnixDatagram::unbound()
            .and_then(|probe| probe.connect(path))
            .is_err_and(|e| e.kind() == ErrorKind::ConnectionRefused);
    dead.then(|| id_of(&meta))
}

fn reclaim_side(side: &Path) -> bool {
    dead_side_id(side).is_some()
        && matches!(try_lock_once(&lock_name(side)), Ok(Some(_lock))
            if dead_side_id(side).is_some_and(|id| unlink_own(side, id).is_ok()))
}

impl IpcPath {
    async fn unlink_path(&mut self) {
        if let Some(path) = self.0.take() {
            let removed = remove_at(&path, self.2, || tokio::time::sleep(PAUSE)).await;
            warn_stays(&path, removed);
        }
    }
}

async fn remove_at<F: Future<Output = ()>>(
    path: &Path,
    file: FileId,
    pause: impl FnMut() -> F,
) -> Result<()> {
    let _lock = lock(path, pause).await?;
    unlink_own(path, file)
}

impl Drop for IpcPath {
    fn drop(&mut self) {
        if let Some(path) = self.0.take() {
            let name = lock_name(&path);
            let got = try_lock_once(&name).and_then(|h| h.ok_or_else(|| lock_busy(&name)));
            let removed = got.and_then(|_l| unlink_own(&path, self.2));
            warn_stays(&path, removed);
        }
        warn_stays(&self.1, unlink_own(&self.1, self.2));
    }
}

fn lock_name(path: &Path) -> PathBuf {
    let mut name = OsString::from(".smg-lock-");
    name.push(path.file_name().unwrap_or_default());
    path.with_file_name(name)
}

fn lock_busy(name: &Path) -> Error {
    let msg = format!("no lock on {}: busy", name.display());
    Error::new(ErrorKind::WouldBlock, msg)
}

/// Held by every bind and removal of `path`, in any process: a removal without it could take the
/// file of a socket bound after the removal looked. Whoever does not get it does nothing.
async fn lock<F: Future<Output = ()>>(
    path: &Path,
    mut pause: impl FnMut() -> F,
) -> Result<OwnFile> {
    let name = lock_name(path);
    for _ in 0..MAX_WAITS {
        if let Some(own) = try_lock_once(&name)? {
            return Ok(own);
        }
        pause().await;
    }
    Err(lock_busy(&name))
}

fn try_lock_once(name: &Path) -> Result<Option<OwnFile>> {
    match lock_options().open(name) {
        Ok(file) => adopt_lock(name, file),
        Err(error) if error.kind() == ErrorKind::NotFound => create_lock(name),
        Err(error) => Err(error),
    }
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
    let bad = |k, m: &str| Err(Error::new(k, format!("{}: {m}", name.display())));
    match file_at(name) {
        Ok(id) if id == id_of(&meta) => {}
        Ok(_) => return Ok(None),
        Err(e) if e.kind() == ErrorKind::NotFound => return Ok(None),
        Err(e) => return bad(e.kind(), &e.to_string()),
    }
    if !meta.is_file() {
        return bad(ErrorKind::AlreadyExists, "not a regular lock file");
    }
    let mut tag = Vec::with_capacity(LOCK_MAGIC.len() + 1);
    (&file)
        .take(LOCK_MAGIC.len() as u64 + 1)
        .read_to_end(&mut tag)?;
    if tag != LOCK_MAGIC {
        return bad(ErrorKind::AlreadyExists, "not a lock file of this gateway");
    }
    Ok(Some(OwnFile(name.to_path_buf(), file)))
}

fn create_lock(name: &Path) -> Result<Option<OwnFile>> {
    let r = RandomState::new().hash_one(std::process::id());
    let tmp = name.with_file_name(format!("{OWN_NAME}tmp-{r:016x}"));
    let mut file = lock_options().create_new(true).mode(0o600).open(&tmp)?;
    let linked = file
        .write_all(LOCK_MAGIC)
        .and_then(|()| file.try_lock().map_err(Error::from))
        .and_then(|()| fs::hard_link(&tmp, name));
    warn_stays(&tmp, fs::remove_file(&tmp));
    match linked {
        Ok(()) => Ok(Some(OwnFile(name.to_path_buf(), file))),
        Err(error) if error.kind() == ErrorKind::AlreadyExists => Ok(None),
        Err(error) => Err(error),
    }
}

/// A file with a name of this module's own. It goes before `file` closes and lets go of a lock.
struct OwnFile(PathBuf, File);

impl Drop for OwnFile {
    fn drop(&mut self) {
        let own = self.1.metadata().map(|m| id_of(&m));
        warn_stays(&self.0, own.and_then(|id| unlink_own(&self.0, id)));
    }
}

fn unlink_own(path: &Path, own: FileId) -> Result<()> {
    if file_at(path)? == own {
        fs::remove_file(path)?;
    }
    Ok(())
}

fn warn_stays(path: &Path, removed: Result<()>) {
    if let Err(error) = removed {
        if error.kind() != ErrorKind::NotFound {
            warn!(path = %path.display(), %error, "a file beside an ipc socket stays");
        }
    }
}

fn file_at(path: &Path) -> Result<FileId> {
    fs::symlink_metadata(path).map(|file| id_of(&file))
}

#[cfg(target_os = "linux")]
fn sticky_mode(mode: u32) -> u32 {
    mode | 0o1000
}

fn id_of(file: &fs::Metadata) -> FileId {
    (file.dev(), file.ino())
}

#[cfg(test)]
mod tests;

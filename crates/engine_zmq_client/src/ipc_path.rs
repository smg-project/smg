//! The `ipc://` paths engines dial. Each leads to the socket that bound it last, and goes with it.

#[cfg(target_os = "linux")]
use std::os::unix::fs::PermissionsExt;
use std::{
    fs::{self, File, TryLockError},
    future::Future,
    hash::{BuildHasher, RandomState},
    io::{Error, ErrorKind, Read, Result, Write},
    os::unix::{
        fs::{FileTypeExt, MetadataExt, OpenOptionsExt},
        io::OwnedFd,
        net::{SocketAddr, UnixDatagram, UnixListener},
    },
    path::{Path, PathBuf},
    time::{Duration, Instant},
};

use futures::StreamExt;
use zeromq::{Socket, ZmqResult};

/// No engine is given a name that starts so.
const OWN_NAME: &str = ".smg-";
const LOCK_MAGIC: &[u8] = b"smg-ipc-lock\n";
const MAX_SIDE_ATTEMPTS: usize = 16;
const MAX_WAITS: usize = 100;
const PAUSE: Duration = Duration::from_millis(1);

type Sweeps = parking_lot::Mutex<std::collections::HashMap<PathBuf, Option<Instant>>>;
static SWEEPS: std::sync::LazyLock<Sweeps> = std::sync::LazyLock::new(Default::default);

// O_NOFOLLOW | O_NONBLOCK per Unix ABI; unlisted targets fail to compile rather than silently
// falling back to 0 and re-enabling symlink traversal.
macro_rules! lock_open_flags {
    ($($m:meta => $v:expr,)+) => {
        $(#[cfg($m)] const LOCK_OPEN_FLAGS: i32 = $v;)+
        #[cfg(not(any($($m),+)))] compile_error!("unsupported Unix target: define O_NOFOLLOW | O_NONBLOCK");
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
type Bound = (UnixListener, IpcPath);

/// Bind `socket` at `path`, which leads to it until zeromq drops it, whichever task that is in.
///
/// A dropped zeromq socket unlinks the name it bound from a task nothing can wait for, so that
/// unlink could remove `path` under a later socket. The listener therefore binds a reserved side
/// name kept on disk until zeromq closes it, and `path` is a second link removed under a lock.
pub(crate) async fn bind<S: Socket + 'static>(socket: &mut S, path: &Path) -> ZmqResult<()> {
    #[expect(clippy::disallowed_methods, reason = "ends with socket or runtime")]
    tokio::spawn(attach(socket, path).await?);
    Ok(())
}

/// Gives what is left to do: it waits for zeromq to drop `socket`, and then closes the listener.
async fn attach<S: Socket + 'static>(
    socket: &mut S,
    path: &Path,
) -> ZmqResult<impl Future<Output = ()> + Send + 'static> {
    let (mut listening, mut watch) = (S::new(), S::new());
    // A socket without a name: no peer can reach it, and zeromq has nothing to unlink.
    let raw = OwnedFd::from(UnixDatagram::unbound()?);
    watch.bind_listener(UnixListener::from(raw)).await?;
    let mut dropped = watch.monitor();

    let (listener, mut held) = listen_beside(side_names(path), path).await?;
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
}

/// A path, reserved side name, `(dev, ino)` file id, and live fd pin; drop removes both if ours.
#[expect(dead_code, reason = "field 3 pins socket inode until drop")]
struct IpcPath(Option<PathBuf>, PathBuf, FileId, UnixListener);

async fn listen_beside(mut side_fn: impl FnMut() -> Result<PathBuf>, path: &Path) -> Result<Bound> {
    use ErrorKind::{AddrInUse, AlreadyExists, NotFound};
    // A path too long to dial can still be linked, so it is refused as a bind of it would be.
    SocketAddr::from_pathname(path)?;
    let n = path.file_name();
    if n.is_none_or(|n| n.as_encoded_bytes().starts_with(OWN_NAME.as_bytes())) {
        return Err(Error::new(ErrorKind::InvalidInput, "bad `.smg-` path"));
    }
    let dir = path.parent().filter(|d| !d.as_os_str().is_empty());
    let dir = dir.unwrap_or_else(|| Path::new("."));
    let mut guard = lock(path, || tokio::time::sleep(PAUSE)).await?;
    let (mut last, mut swept) = (Error::from(AddrInUse), false);
    for _ in 0..MAX_SIDE_ATTEMPTS {
        let side = side_fn()?;
        let mut res = listen_by(side.clone(), path, |p| fs::remove_file(p));
        if !swept && matches!(&res, Err(e) if e.kind() == AddrInUse) {
            drop(guard);
            let (d, s) = (dir.to_path_buf(), side.clone());
            let h = tokio::task::spawn_blocking(move || sweep_dir(&d, Some(&s)));
            swept = h.await.unwrap_or(false);
            guard = lock(path, || tokio::time::sleep(PAUSE)).await?;
            res = listen_by(side, path, |p| fs::remove_file(p));
        }
        match res {
            Ok(bound) => {
                drop(guard);
                if !swept {
                    spawn_bg_sweep(dir.to_path_buf());
                }
                return Ok(bound);
            }
            Err(e) if matches!(e.kind(), AddrInUse | NotFound) => last = e,
            Err(e) if e.kind() == AlreadyExists => return Err(AddrInUse.into()),
            Err(e) => return Err(e),
        }
    }
    Err(last)
}

fn listen_by(side: PathBuf, path: &Path, unlink: impl Fn(&Path) -> Result<()>) -> Result<Bound> {
    let listener = UnixListener::bind(&side)?;
    let linked = fs::symlink_metadata(&side).and_then(|meta| {
        // Set sticky bit so systemd-tmpfiles keeps the public link (absent from /proc/net/unix).
        #[cfg(target_os = "linux")]
        fs::set_permissions(&side, fs::Permissions::from_mode(sticky_mode(meta.mode())))?;
        let pin = listener.try_clone()?;
        fs::hard_link(&side, path)?;
        Ok(IpcPath(Some(path.into()), side.clone(), id_of(&meta), pin))
    });
    let held = linked.inspect_err(|_| warn_stays(&side, unlink(&side)))?;
    Ok((listener, held))
}

/// Candidate side names beside `path`, probed without replacement from a random offset.
fn side_names(path: &Path) -> impl FnMut() -> Result<PathBuf> {
    let seed = RandomState::new().hash_one(std::process::id());
    let (path, mut step) = (path.to_path_buf(), 0_u64);
    move || {
        let hex = format!("{:016x}", seed ^ step);
        step += 1;
        (0..16)
            .map(|i| path.with_file_name(format!("{OWN_NAME}{}", &hex[i..])))
            .find(|side| SocketAddr::from_pathname(side).is_ok())
            .ok_or_else(|| Error::new(ErrorKind::InvalidInput, "no room for `.smg-?` beside path"))
    }
}

struct SweepSlot(Option<PathBuf>);

impl SweepSlot {
    fn finish(mut self, until: Instant) {
        if let Some(dir) = self.0.take() {
            SWEEPS.lock().insert(dir, Some(until));
        }
    }
}

impl Drop for SweepSlot {
    fn drop(&mut self) {
        if let Some(dir) = self.0.take() {
            SWEEPS.lock().remove(&dir);
        }
    }
}

fn spawn_bg_sweep(dir: PathBuf) {
    let (now, mut map) = (Instant::now(), SWEEPS.lock());
    map.retain(|_, u| u.is_none_or(|t| !t.saturating_duration_since(now).is_zero()));
    if !map.contains_key(&dir) {
        map.insert(dir.clone(), None);
        drop(map);
        let slot = SweepSlot(Some(dir.clone()));
        tokio::task::spawn_blocking(move || {
            sweep_dir(&dir, None);
            slot.finish(Instant::now() + Duration::from_secs(5));
        });
    }
}

fn is_side_name(name: &std::ffi::OsStr) -> bool {
    let b = name.as_encoded_bytes().strip_prefix(OWN_NAME.as_bytes());
    b.is_some_and(|h| (1..=16).contains(&h.len()) && h.iter().all(u8::is_ascii_hexdigit))
}

/// Identifies a listener-less Unix socket. Datagram `connect` returns `EPROTOTYPE` on any live
/// stream socket without waking `accept()`, and `ECONNREFUSED` only when no listener exists.
fn dead_id(path: &Path) -> Option<(FileId, u64)> {
    let m = fs::symlink_metadata(path).ok()?;
    m.file_type().is_socket().then_some(())?;
    let e = UnixDatagram::unbound().ok()?.connect(path).err()?;
    (e.kind() == ErrorKind::ConnectionRefused).then(|| (id_of(&m), m.nlink()))
}

fn sweep_dir(dir: &Path, collided: Option<&Path>) -> bool {
    let Ok(entries) = fs::read_dir(dir) else {
        let _ = collided.and_then(|s| reclaim_dead_side(s, &[]));
        return false;
    };
    let (mut sides, mut pubs) = (Vec::new(), std::collections::HashMap::<_, Vec<_>>::new());
    for (p, n) in entries.flatten().map(|e| (e.path(), e.file_name())) {
        if let Ok(m) = fs::symlink_metadata(&p) {
            if !m.file_type().is_socket() {
                continue;
            }
            if is_side_name(&n) {
                sides.push((p, id_of(&m)));
            } else if m.nlink() >= 2 && !n.as_encoded_bytes().starts_with(OWN_NAME.as_bytes()) {
                pubs.entry(id_of(&m)).or_default().push(p);
            }
        }
    }
    for (side, id) in sides {
        reclaim_dead_side(&side, pubs.get(&id).map_or(&[], Vec::as_slice));
    }
    true
}

fn reclaim_dead_side(side: &Path, siblings: &[PathBuf]) -> Option<()> {
    is_side_name(side.file_name()?).then(|| dead_id(side))??;
    let _side = try_lock_once(&lock_name(side)).ok()??;
    let (id, _) = dead_id(side)?;
    for p in siblings {
        let _pub = try_lock_once(&lock_name(p)).ok()??;
        let _ = dead_id(p).filter(|d| d.0 == id).map(|_| unlink_own(p, id));
    }
    dead_id(side).filter(|&pair| pair == (id, 1))?;
    unlink_own(side, id).ok()
}

impl IpcPath {
    async fn unlink_path(&mut self) {
        if let Some(path) = &self.0 {
            let removed = remove_at(path, self.2, || tokio::time::sleep(PAUSE)).await;
            warn_stays(path, removed);
            self.0 = None;
        }
    }
}

async fn remove_at<F: Future>(p: &Path, id: FileId, pause: impl FnMut() -> F) -> Result<()> {
    let _lock = lock(p, pause).await?;
    unlink_own(p, id)
}

impl Drop for IpcPath {
    fn drop(&mut self) {
        if let Some(path) = self.0.take() {
            let name = lock_name(&path);
            let got = try_lock_once(&name).and_then(|h| h.ok_or_else(|| lock_busy(&name)));
            warn_stays(&path, got.and_then(|_l| unlink_own(&path, self.2)));
        }
        warn_stays(&self.1, unlink_own(&self.1, self.2));
    }
}

fn lock_name(path: &Path) -> PathBuf {
    let mut name = std::ffi::OsString::from(".smg-lock-");
    name.push(path.file_name().unwrap_or_default());
    path.with_file_name(name)
}

fn lock_busy(name: &Path) -> Error {
    let msg = format!("no lock on {}: busy", name.display());
    Error::new(ErrorKind::WouldBlock, msg)
}

/// Held by every bind and removal of `path`, in any process: a removal without it could take the
/// file of a socket bound after the removal looked. Whoever does not get it does nothing.
async fn lock<F: Future>(path: &Path, mut pause: impl FnMut() -> F) -> Result<OwnFile> {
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
        Err(TryLockError::WouldBlock) => return Ok(None),
        res => res?,
    }
    let meta = file.metadata()?;
    let bad = |k, m: &str| Err(Error::new(k, format!("{}: {m}", name.display())));
    match file_at(name) {
        Ok(id) if id == id_of(&meta) => {}
        Err(e) if e.kind() != ErrorKind::NotFound => return bad(e.kind(), &e.to_string()),
        _ => return Ok(None),
    }
    let mut tag = Vec::new();
    if meta.is_file() {
        Read::take(&file, LOCK_MAGIC.len() as u64 + 1).read_to_end(&mut tag)?;
    }
    if tag != LOCK_MAGIC {
        return bad(ErrorKind::AlreadyExists, "not a lock file of this gateway");
    }
    Ok(Some(OwnFile(name.to_path_buf(), file)))
}

fn create_lock(name: &Path) -> Result<Option<OwnFile>> {
    let r = RandomState::new().hash_one(std::process::id());
    let tmp = name.with_file_name(format!("{OWN_NAME}tmp-{r:016x}"));
    let mut file = lock_options().create_new(true).mode(0o600).open(&tmp)?;
    let mut linked = file.write_all(LOCK_MAGIC);
    linked = linked.and_then(|()| file.try_lock().map_err(Error::from));
    linked = linked.and_then(|()| fs::hard_link(&tmp, name));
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
    if let Some(error) = removed.err().filter(|e| e.kind() != ErrorKind::NotFound) {
        tracing::warn!(path = %path.display(), %error, "a file beside an ipc socket stays");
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

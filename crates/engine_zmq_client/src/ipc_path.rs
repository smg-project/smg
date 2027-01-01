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
};

use zeromq::{Socket, ZmqResult};

/// No engine is given a name that starts so.
const OWN_NAME: &str = ".smg-";
const LOCK_MAGIC: &[u8] = b"smg-ipc-lock\n";
const MAX_SIDE_ATTEMPTS: usize = 16;
const MAX_WAITS: usize = 100;
const PAUSE: std::time::Duration = std::time::Duration::from_millis(1);

type Sweeps = parking_lot::Mutex<std::collections::HashMap<PathBuf, Option<std::time::Instant>>>;
static SWEEPS: std::sync::LazyLock<Sweeps> = std::sync::LazyLock::new(Default::default);

// (O_NOFOLLOW | O_NONBLOCK, [EPROTOTYPE, EMSGSIZE]) per Unix ABI; unlisted targets fail to compile.
macro_rules! unix_abi {
    ($($m:meta => $v:expr,)+) => {
        $(#[cfg($m)] const UNIX_ABI: (i32, [Option<i32>; 2]) = $v;)+
        #[cfg(not(any($($m),+)))] compile_error!("unsupported Unix target: define Unix ABI");
    };
}
unix_abi! {
    all(any(target_os = "linux", target_os = "android"), any(target_arch = "arm", target_arch = "aarch64", target_arch = "powerpc", target_arch = "powerpc64", target_arch = "m68k")) => (0x8800, [Some(91), Some(90)]),
    all(target_os = "linux", any(target_arch = "mips", target_arch = "mips64")) => (0x20080, [Some(98), Some(97)]),
    all(target_os = "linux", any(target_arch = "sparc", target_arch = "sparc64")) => (0x24000, [Some(41), Some(40)]),
    all(any(target_os = "linux", target_os = "android"), any(target_arch = "x86", target_arch = "x86_64", target_arch = "riscv32", target_arch = "riscv64", target_arch = "s390x", target_arch = "loongarch64", target_arch = "csky", target_arch = "hexagon")) => (0x20800, [Some(91), Some(90)]),
    any(target_os = "macos", target_os = "ios", target_os = "freebsd", target_os = "openbsd", target_os = "netbsd", target_os = "dragonfly") => (0x0104, [Some(41), Some(40)]),
}

type FileId = (u64, u64);
type Bound = (UnixListener, IpcPath);
type DirRead = fn(&Path) -> Result<Box<dyn Iterator<Item = Result<PathBuf>>>>;

/// Bind `socket` at `path`, which leads to it until zeromq drops it, whichever task that is in.
///
/// A dropped zeromq socket unlinks the name it bound from a task nothing can wait for, so that
/// unlink could remove `path` under a later socket. The listener therefore binds a reserved side
/// name kept on disk until zeromq closes it, and `path` is a second link removed under a lock.
pub(crate) async fn bind<S: Socket + 'static>(socket: &mut S, path: &Path) -> ZmqResult<String> {
    #[expect(clippy::disallowed_methods, reason = "ends with socket or runtime")]
    tokio::spawn(attach(socket, path).await?);
    Ok(format!("ipc://{}", path.display()))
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
    let seed = RandomState::new().hash_one(std::process::id());
    let (listener, mut held) = listen_beside(side_names(path, seed), path).await?;
    if let Err(error) = socket.bind_listener(listener).await {
        held.unlink_path().await;
        return Err(error);
    }
    held.1 = None;
    std::mem::swap(socket.binds(), listening.binds());
    // zeromq ends what `socket` binds as it drops it, and that alone keeps this monitor open.
    std::mem::swap(socket.binds(), watch.binds());
    Ok(async move {
        while futures::StreamExt::next(&mut dropped).await.is_some() {}
        close(held, listening).await;
    })
}

async fn close<S: Socket>(mut held: IpcPath, listening: S) {
    held.unlink_path().await;
    listening.close().await;
}

/// Public path, unhanded side name (cleared once zeromq owns it), `(dev, ino)`, and live fd pin.
#[expect(dead_code, reason = "field 3 pins socket inode until drop")]
struct IpcPath(Option<PathBuf>, Option<PathBuf>, FileId, UnixListener);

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
    let (mut last, mut swept, mut dir_err) = (Error::from(AddrInUse), false, None);
    let (mut tried, mut side_errs) = (Vec::new(), Vec::new());
    for _ in 0..MAX_SIDE_ATTEMPTS {
        let side = side_fn()?;
        let mut res = listen_by(side.clone(), path, |p| fs::remove_file(p));
        if !swept && matches!(&res, Err(e) if e.kind() == AddrInUse) {
            drop(guard);
            let (d, s, warn) = (dir.to_path_buf(), side.clone(), dir_err.is_none());
            let h = tokio::task::spawn_blocking(move || sweep_dir(&d, Some((&s, warn))));
            let sw = h.await.unwrap_or_default();
            swept = sw.done;
            dir_err = dir_err.or(sw.dir_err);
            side_errs.extend(sw.side_errs);
            guard = lock(path, || tokio::time::sleep(PAUSE)).await?;
            res = listen_by(side.clone(), path, |p| fs::remove_file(p));
        }
        match res {
            Ok(bound) => {
                drop(guard);
                (!swept).then(|| spawn_bg_sweep(dir.to_path_buf()));
                return Ok(bound);
            }
            Err(e) if matches!(e.kind(), AddrInUse | NotFound) => {
                tried.push(side);
                last = e;
            }
            Err(e) if e.kind() == AlreadyExists => return Err(AddrInUse.into()),
            Err(e) => return Err(e),
        }
    }
    let side_err = side_errs.into_iter().find_map(|(s, e)| {
        let name = s.file_name()?;
        tried
            .iter()
            .any(|t| t.file_name() == Some(name))
            .then_some(e)
    });
    Err(side_err.or(dir_err).unwrap_or(last))
}

fn listen_by(side: PathBuf, path: &Path, unlink: impl Fn(&Path) -> Result<()>) -> Result<Bound> {
    let listener = UnixListener::bind(&side)?;
    let linked = fs::symlink_metadata(&side).and_then(|m| {
        // Set sticky bit so systemd-tmpfiles keeps the public link (absent from /proc/net/unix).
        #[cfg(target_os = "linux")]
        fs::set_permissions(&side, fs::Permissions::from_mode(sticky_mode(m.mode())))?;
        let (pin, p) = (listener.try_clone()?, Some(path.into()));
        fs::hard_link(&side, path)?;
        Ok(IpcPath(p, Some(side.clone()), (m.dev(), m.ino()), pin))
    });
    let held = linked.inspect_err(|_| drop(warn_stays(&side, unlink(&side))))?;
    Ok((listener, held))
}

/// Candidate side names beside `path`, probed across every hex digit without replacement.
fn side_names(path: &Path, seed: u64) -> impl FnMut() -> Result<PathBuf> {
    let (path, mut step) = (path.to_path_buf(), 0_u64);
    move || {
        let hex = format!("{:016x}", seed ^ step.wrapping_mul(0x1111_1111_1111_1111));
        step += 1;
        (0..16)
            .map(|i| path.with_file_name(format!("{OWN_NAME}{}", &hex[i..])))
            .find(|side| SocketAddr::from_pathname(side).is_ok())
            .ok_or_else(|| Error::new(ErrorKind::InvalidInput, "no room for `.smg-?` beside path"))
    }
}

struct SweepSlot(Option<PathBuf>);

impl Drop for SweepSlot {
    fn drop(&mut self) {
        let _ = self.0.take().map(|d| SWEEPS.lock().remove(&d));
    }
}

fn spawn_bg_sweep(dir: PathBuf) {
    let (now, mut map) = (std::time::Instant::now(), SWEEPS.lock());
    map.retain(|_, u| u.is_none_or(|t| !t.saturating_duration_since(now).is_zero()));
    if !map.contains_key(&dir) {
        map.insert(dir.clone(), None);
        drop(map);
        let mut slot = SweepSlot(Some(dir.clone()));
        tokio::task::spawn_blocking(move || {
            sweep_dir(&dir, None);
            let until = std::time::Instant::now() + std::time::Duration::from_secs(5);
            let _ = slot.0.take().map(|d| SWEEPS.lock().insert(d, Some(until)));
        });
    }
}

fn is_side_name(name: &std::ffi::OsStr) -> bool {
    let b = name.as_encoded_bytes().strip_prefix(OWN_NAME.as_bytes());
    b.is_some_and(|h| (1..=16).contains(&h.len()) && h.iter().all(u8::is_ascii_hexdigit))
}

fn own_socket(path: &Path, uid: u32) -> Option<(FileId, u64)> {
    let m = fs::symlink_metadata(path).ok()?;
    (m.file_type().is_socket() && m.uid() == uid).then(|| ((m.dev(), m.ino()), m.nlink()))
}

/// Identifies a listener-less Unix socket owned by `uid`. Datagram `connect` returns `EPROTOTYPE`
/// on any live stream socket without waking `accept()`, and `ECONNREFUSED` only when dead.
fn dead_id(p: &Path, uid: u32) -> Result<Option<(FileId, u64)>> {
    let f = || UnixDatagram::unbound().map(|s| s.connect(p));
    own_socket(p, uid).map_or(Ok(None), |pair| Ok(probe_dead(p, f())?.then_some(pair)))
}

fn probe_dead(p: &Path, res: Result<Result<()>>) -> Result<bool> {
    use ErrorKind::{ConnectionRefused, InvalidInput, NotFound, WouldBlock};
    match res.map_err(|e| warn_err(p, e))? {
        Err(e) if e.kind() == ConnectionRefused => Ok(true),
        Err(e) if matches!(e.kind(), InvalidInput | WouldBlock | NotFound) => Ok(false),
        Err(e) if !UNIX_ABI.1.contains(&e.raw_os_error()) => Err(warn_err(p, e)),
        _ => Ok(false),
    }
}

#[derive(Default, Debug)]
struct Sweep {
    done: bool,
    dir_err: Option<Error>,
    side_errs: Vec<(PathBuf, Error)>,
}

fn sweep_dir(d: &Path, col: Option<(&Path, bool)>) -> Sweep {
    let rd: DirRead = |p| Ok(Box::new(fs::read_dir(p)?.map(|r| r.map(|e| e.path()))));
    match tokio::net::UnixStream::pair().and_then(|(s, _)| s.peer_cred()) {
        Ok(c) => sweep_dir_with(d, col, c.uid(), rd),
        Err(e) => Sweep {
            done: false,
            dir_err: Some(warn_err(d, e)),
            side_errs: Vec::new(),
        },
    }
}

fn sweep_dir_with(d: &Path, col: Option<(&Path, bool)>, u: u32, read: DirRead) -> Sweep {
    let ok_dir = fs::symlink_metadata(d).is_ok_and(|m| m.is_dir() && m.uid() == u);
    let entries = match ok_dir.then(|| read(d)) {
        None => return Sweep::default(),
        Some(Ok(entries)) => entries,
        Some(Err(dir_err)) => {
            let Some((s, warn)) = col else {
                return Sweep::default();
            };
            return match reclaim_dead_side(s, &[], u) {
                Err(e) => Sweep {
                    side_errs: vec![(s.to_path_buf(), e)],
                    ..Sweep::default()
                },
                Ok(true) => Sweep::default(),
                Ok(false) if matches!(dead_id(s, u), Ok(None)) => Sweep::default(),
                Ok(false) => Sweep {
                    dir_err: Some(if warn { warn_err(d, dir_err) } else { dir_err }),
                    ..Sweep::default()
                },
            };
        }
    };
    let (mut sides, mut pubs) = (Vec::new(), std::collections::HashMap::new());
    let mut out = Sweep {
        done: true,
        ..Sweep::default()
    };
    let ok = |n: &std::ffi::OsStr| !n.as_encoded_bytes().starts_with(OWN_NAME.as_bytes());
    for entry in entries {
        match entry.map(|p| (own_socket(&p, u), p.file_name().is_some_and(ok), p)) {
            Err(e) => {
                let e = warn_err(d, e);
                out.dir_err.get_or_insert(e);
            }
            Ok((Some(s), _, p)) if p.file_name().is_some_and(is_side_name) => sides.push((p, s.0)),
            Ok((Some((i, 2..)), true, p)) => Vec::push(pubs.entry(i).or_default(), p),
            Ok(_) => {}
        }
    }
    for (s, i) in sides {
        if let Err(e) = reclaim_dead_side(&s, pubs.get(&i).map_or(&[], Vec::as_slice), u) {
            out.side_errs.push((s, e));
        }
    }
    out
}

fn reclaim_dead_side(side: &Path, siblings: &[PathBuf], uid: u32) -> Result<bool> {
    let lk = |n: PathBuf| try_lock_once(&n).map_err(|e| warn_err(&n, e));
    if !side.file_name().is_some_and(is_side_name) || dead_id(side, uid)?.is_none() {
        return Ok(false);
    }
    let (Some(_s), Some((id, _))) = (lk(lock_name(side))?, dead_id(side, uid)?) else {
        return Ok(false);
    };
    let rm = |p: &Path, ok: bool| ok.then(|| warn_stays(p, unlink_own(p, id))).transpose();
    for p in siblings {
        let Some(_p) = lk(lock_name(p))? else {
            return Ok(false);
        };
        rm(p, dead_id(p, uid)?.map(|d| d.0) == Some(id))?;
    }
    Ok(rm(side, dead_id(side, uid)? == Some((id, 1)))?.is_some())
}

impl IpcPath {
    async fn unlink_path(&mut self) {
        if let Some(p) = &self.0 {
            let _ = warn_stays(p, remove_at(p, self.2, || tokio::time::sleep(PAUSE)).await);
            self.0 = None;
        }
    }
}

async fn remove_at<F: Future>(p: &Path, id: FileId, f: impl FnMut() -> F) -> Result<()> {
    let _lock = lock(p, f).await?;
    unlink_own(p, id)
}

impl Drop for IpcPath {
    fn drop(&mut self) {
        if let Some(p) = self.0.take() {
            let n = lock_name(&p);
            let got = try_lock_once(&n).and_then(|h| h.ok_or_else(|| lock_busy(&n)));
            let _ = warn_stays(&p, got.and_then(|_l| unlink_own(&p, self.2)));
        }
        let s = self.1.take();
        let _ = s.map(|s| warn_stays(&s, unlink_own(&s, self.2)));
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
async fn lock<F: Future>(path: &Path, mut f: impl FnMut() -> F) -> Result<OwnFile> {
    let name = lock_name(path);
    for _ in 0..MAX_WAITS {
        if let Some(own) = try_lock_once(&name)? {
            return Ok(own);
        }
        f().await;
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
    options.read(true).write(true).custom_flags(UNIX_ABI.0);
    options
}

fn adopt_lock(name: &Path, file: File) -> Result<Option<OwnFile>> {
    match file.try_lock() {
        Err(TryLockError::WouldBlock) => return Ok(None),
        res => res?,
    }
    let (meta, mut tag) = (file.metadata()?, Vec::new());
    let bad = |k, m: &str| Error::new(k, format!("{}: {m}", name.display()));
    match file_at(name) {
        Ok(id) if id == (meta.dev(), meta.ino()) => {}
        Err(e) if e.kind() != ErrorKind::NotFound => return Err(bad(e.kind(), &e.to_string())),
        _ => return Ok(None),
    }
    let read = || Read::take(&file, LOCK_MAGIC.len() as u64 + 1).read_to_end(&mut tag);
    meta.is_file().then(read).transpose()?;
    let own = (tag == LOCK_MAGIC).then(|| Some(OwnFile(name.to_path_buf(), file)));
    own.ok_or_else(|| bad(ErrorKind::AlreadyExists, "not a lock file of this gateway"))
}

fn create_lock(name: &Path) -> Result<Option<OwnFile>> {
    let r = RandomState::new().hash_one(std::process::id());
    let tmp = name.with_file_name(format!("{OWN_NAME}tmp-{r:016x}"));
    let mut f = lock_options().create_new(true).mode(0o600).open(&tmp)?;
    let mut r = f.write_all(LOCK_MAGIC);
    r = r.and_then(|()| f.try_lock().map_err(Error::from));
    r = r.and_then(|()| fs::hard_link(&tmp, name));
    let _ = warn_stays(&tmp, fs::remove_file(&tmp));
    match r {
        Ok(()) => Ok(Some(OwnFile(name.to_path_buf(), f))),
        Err(e) if e.kind() == ErrorKind::AlreadyExists => Ok(None),
        Err(e) => Err(e),
    }
}

/// A file with a name of this module's own. It goes before `file` closes and lets go of a lock.
struct OwnFile(PathBuf, File);

impl Drop for OwnFile {
    fn drop(&mut self) {
        let own = self.1.metadata().map(|m| (m.dev(), m.ino()));
        let _ = warn_stays(&self.0, own.and_then(|id| unlink_own(&self.0, id)));
    }
}

fn unlink_own(p: &Path, own: FileId) -> Result<()> {
    let same = file_at(p)? == own;
    same.then(|| fs::remove_file(p)).transpose().map(|_| ())
}

fn warn_err(path: &Path, error: Error) -> Error {
    tracing::warn!(path = %path.display(), %error, "a file beside an ipc socket stays");
    error
}

fn warn_stays(path: &Path, res: Result<()>) -> Result<()> {
    let err = res.err().filter(|e| e.kind() != ErrorKind::NotFound);
    err.map_or(Ok(()), |e| Err(warn_err(path, e)))
}

fn file_at(path: &Path) -> Result<FileId> {
    fs::symlink_metadata(path).map(|m| (m.dev(), m.ino()))
}

#[cfg(target_os = "linux")]
fn sticky_mode(mode: u32) -> u32 {
    mode | 0o1000
}

#[cfg(test)]
mod tests;

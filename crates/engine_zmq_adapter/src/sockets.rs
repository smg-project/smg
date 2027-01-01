#[cfg(unix)]
use std::os::unix::net::SocketAddr;
use std::path::Path;
#[cfg(any(test, feature = "test-util"))]
use std::sync::Arc;

#[cfg(any(unix, test, feature = "test-util"))]
use tokio::sync::oneshot;

#[cfg(any(test, feature = "test-util"))]
pub type RemovalObserver = Arc<dyn Fn(&str, oneshot::Receiver<()>) + Send + Sync>;

#[cfg(any(test, feature = "test-util"))]
tokio::task_local! {
    static REMOVAL_OBSERVER: RemovalObserver;
}

/// Run `fut`, handing each stale IPC socket removal's path and completion signal to `observer`.
#[cfg(any(test, feature = "test-util"))]
pub async fn with_removal_observer<F: std::future::Future>(
    observer: RemovalObserver,
    fut: F,
) -> F::Output {
    REMOVAL_OBSERVER.scope(observer, fut).await
}

pub(crate) const ZMQ_LOOPBACK_HOST: &str = "127.0.0.1";

/// Keep FNV-1a and the test vectors in sync with `_zmq_handshake_port` in
/// `bindings/python/src/smg/serve.py`; ports 20000..=29999 avoid Linux's default ephemeral range.
pub(crate) fn derive_handshake_port(path: &str) -> u16 {
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    for b in path.as_bytes() {
        hash ^= u64::from(*b);
        hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
    }
    20000 + (hash % 10000) as u16
}

/// The handshake endpoint a ZMQ link binds, as its caller names it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Handshake<'a> {
    /// The loopback `tcp://` address derived from the worker's `ipc://` base.
    Derived,
    Tcp(&'a str),
    TcpOrIpc(&'a str),
}

impl<'a> Handshake<'a> {
    pub fn registered(handshake_override: Option<&'a str>) -> Self {
        handshake_override.map_or(Self::Derived, Self::Tcp)
    }
}

/// Remote `tcp://` data sockets use ephemeral ports on the same host and lack authentication;
/// wildcards are invalid since engines must reach the host.
pub(crate) fn zmq_socket_addresses(
    base_url: &str,
    handshake: Handshake<'_>,
) -> Result<(String, String, String), String> {
    if let Some(authority) = base_url.strip_prefix("tcp://") {
        return tcp_socket_addresses(base_url, authority, handshake);
    }
    let path = base_url.strip_prefix("ipc://").ok_or_else(|| {
        format!(
            "ZMQ worker URL must be ipc://<path> or tcp://<host>:<port>, got '{}'",
            masked(base_url)
        )
    })?;
    if path.is_empty() {
        return Err("ZMQ worker ipc:// URL must include a socket path".to_string());
    }
    let handshake = match handshake {
        Handshake::Derived => format!("tcp://{ZMQ_LOOPBACK_HOST}:{}", derive_handshake_port(path)),
        Handshake::Tcp(address) => {
            if !address.starts_with("tcp://") {
                return Err(format!(
                    "zmq_handshake_address must be a tcp:// address \
                     (the engine dials a TCP handshake), got '{}'",
                    masked(address)
                ));
            }
            address.to_string()
        }
        Handshake::TcpOrIpc(address) => {
            if !address.starts_with("tcp://") && !address.starts_with("ipc://") {
                return Err(format!(
                    "handshake address must be tcp://host:port or ipc://<path>, got '{}'",
                    masked(address)
                ));
            }
            address.to_string()
        }
    };
    // TCP userinfo has no meaning to the engine and would be bound verbatim.
    if handshake
        .strip_prefix("tcp://")
        .is_some_and(|authority| authority.contains('@'))
    {
        return Err(format!(
            "handshake address must be tcp://<host>:<port> without userinfo, got '{}'",
            masked(&handshake)
        ));
    }
    let input = format!("ipc://{path}-in.sock");
    let output = format!("ipc://{path}-out.sock");
    let ipc: fn(&str) -> Option<(&str, &Path)> = |s| Some((s, s.strip_prefix("ipc://")?.as_ref()));
    for (address, p) in [&*handshake, &input, &output].into_iter().filter_map(ipc) {
        let (shown, n) = (masked(address), p.file_name());
        if n.is_none_or(|n| n.as_encoded_bytes().starts_with(b".smg-")) {
            return Err(format!(
                "ipc:// socket path '{shown}' must have a file name not starting with '.smg-' (reserved)"
            ));
        }
        #[cfg(unix)]
        for q in [p, &p.with_file_name(".smg-0")] {
            SocketAddr::from_pathname(q).map_err(|_| {
                format!(
                    "ipc:// socket path '{shown}' is too long: it and a '.smg-?' name beside it must fit a Unix socket path"
                )
            })?;
        }
    }
    Ok((handshake, input, output))
}

fn tcp_socket_addresses(
    base_url: &str,
    authority: &str,
    handshake: Handshake<'_>,
) -> Result<(String, String, String), String> {
    if !matches!(handshake, Handshake::Derived) {
        return Err(format!(
            "ZMQ worker {} is the handshake address its engines dial; it takes no separate \
             handshake address",
            masked(base_url)
        ));
    }
    if authority.contains('@') {
        return Err(format!(
            "ZMQ worker URL must be tcp://<host>:<port> without userinfo, got '{}'",
            masked(base_url)
        ));
    }
    let (host, _port) = authority
        .rsplit_once(':')
        .filter(|(host, port)| {
            // Bare IPv6 makes the final colon ambiguous.
            let bracketed = host.starts_with('[') && host.ends_with(']');
            !host.is_empty()
                && (bracketed || !host.contains(':'))
                && port.parse::<u16>().is_ok_and(|p| p != 0)
        })
        .ok_or_else(|| {
            format!(
                "ZMQ worker URL must be tcp://<host>:<port>, got '{}'",
                masked(base_url)
            )
        })?;
    let unbracketed = host.trim_start_matches('[').trim_end_matches(']');
    if unbracketed == "*"
        || unbracketed
            .parse::<std::net::IpAddr>()
            .is_ok_and(|ip| ip.is_unspecified())
    {
        return Err(format!(
            "ZMQ worker {} names a wildcard host; the gateway hands its engines the addresses \
             it binds, so name a host they can reach",
            masked(base_url)
        ));
    }
    let data_plane = format!("tcp://{host}:0");
    Ok((base_url.to_string(), data_plane.clone(), data_plane))
}

/// Mask all userinfo in refusals. Secrets could reach startup logs and add-worker responses.
fn masked(url: &str) -> String {
    // A schemeless URL may contain `://` in its path or userinfo.
    let (prefix, authority) = match url.split_once("://") {
        Some((scheme, rest))
            if !scheme.is_empty()
                && scheme
                    .chars()
                    .all(|c| c.is_ascii_alphanumeric() || matches!(c, '+' | '-' | '.')) =>
        {
            (scheme, rest)
        }
        _ => ("", url),
    };
    match authority.rsplit_once('@') {
        Some((_, host_port)) if prefix.is_empty() => format!("***@{host_port}"),
        Some((_, host_port)) => format!("{prefix}://***@{host_port}"),
        None => url.to_string(),
    }
}

/// The TCP handshake address of the worker at `base_url`: `handshake_override` when given, else
/// one derived from `base_url`.
pub fn zmq_handshake_address(
    base_url: &str,
    handshake_override: Option<&str>,
) -> Result<String, String> {
    zmq_socket_addresses(base_url, Handshake::registered(handshake_override))
        .map(|(handshake, _, _)| handshake)
}

/// Unauthenticated IPC sockets require a real parent directory; on Unix, mode 0700 is requested at
/// creation to avoid a chmod window, and existing permissions stay since it may be shared.
pub(crate) async fn ensure_ipc_socket_dir(base_url: &str) -> Result<(), String> {
    let Some(path) = base_url.strip_prefix("ipc://") else {
        return Ok(());
    };
    let Some(parent) = Path::new(path).parent() else {
        return Ok(());
    };
    // A symlinked parent could redirect the sockets to an unverified directory.
    let meta = match tokio::fs::symlink_metadata(parent).await {
        Ok(meta) => meta,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
            let mut builder = tokio::fs::DirBuilder::new();
            builder.recursive(true);
            #[cfg(unix)]
            builder.mode(0o700);
            builder
                .create(parent)
                .await
                .map_err(|e| format!("failed to create ipc socket dir for {path}: {e}"))?;
            tokio::fs::symlink_metadata(parent)
                .await
                .map_err(|e| format!("failed to stat ipc socket dir for {path}: {e}"))?
        }
        Err(e) => return Err(format!("failed to stat ipc socket dir for {path}: {e}")),
    };
    if !meta.is_dir() {
        return Err(format!(
            "ipc socket dir {} exists but is not a directory",
            parent.display()
        ));
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        let uid = rustix::process::geteuid().as_raw();
        if meta.uid() != uid {
            return Err(format!(
                "ipc socket dir {} is owned by uid {} (expected {uid}); refusing to bind \
                 unauthenticated ZMQ sockets in a directory owned by another user",
                parent.display(),
                meta.uid()
            ));
        }
    }
    Ok(())
}

/// A socket without a listener returns `ConnectionRefused`; a full backlog returns `WouldBlock` on
/// Linux but can also cause refusal on macOS and the BSDs.
#[cfg(unix)]
pub async fn knock_ipc_socket(path: &Path) -> std::io::Result<()> {
    tokio::net::UnixStream::connect(path).await.map(drop)
}

/// Only `ConnectionRefused` qualifies; a socket another process listens on stays in place so the
/// bind fails as in use.
#[cfg(target_os = "linux")]
pub async fn is_leftover_handshake_socket(address: &str) -> bool {
    let uid = rustix::process::geteuid().as_raw();
    leftover_handshake_socket_of(address, uid, uid).await
}

#[cfg(not(target_os = "linux"))]
pub fn is_leftover_handshake_socket(_address: &str) -> std::future::Ready<bool> {
    std::future::ready(false)
}

#[cfg(target_os = "linux")]
async fn leftover_handshake_socket_of(address: &str, dir_owner: u32, socket_owner: u32) -> bool {
    use std::os::unix::fs::{FileTypeExt, MetadataExt};
    let Some(path) = address.strip_prefix("ipc://").map(Path::new) else {
        return false;
    };
    let Some(dir) = path.parent() else {
        return false;
    };
    let own = tokio::fs::symlink_metadata(dir)
        .await
        .is_ok_and(|dir| dir.is_dir() && dir.uid() == dir_owner)
        && tokio::fs::symlink_metadata(path)
            .await
            .is_ok_and(|file| file.file_type().is_socket() && file.uid() == socket_owner);
    own && knock_ipc_socket(path)
        .await
        .is_err_and(|error| error.kind() == std::io::ErrorKind::ConnectionRefused)
}

#[cfg(unix)]
fn remove_matching_socket(path: &str, expected: (u64, u64)) -> std::io::Result<()> {
    use std::os::unix::fs::{FileTypeExt, MetadataExt};
    let meta = std::fs::symlink_metadata(path)?;
    if !meta.file_type().is_socket() || (meta.dev(), meta.ino()) != expected {
        return Ok(());
    }
    std::fs::remove_file(path)
}

#[cfg(unix)]
async fn remove_stale_file(path: &str, expected: (u64, u64)) -> std::io::Result<()> {
    let owned = path.to_owned();
    let (result_tx, result_rx) = oneshot::channel();
    #[cfg(any(test, feature = "test-util"))]
    let done_tx = REMOVAL_OBSERVER.try_with(Arc::clone).ok().map(|observer| {
        let (done_tx, done_rx) = oneshot::channel();
        observer(path, done_rx);
        done_tx
    });
    tokio::task::spawn_blocking(move || {
        let result = match remove_matching_socket(&owned, expected) {
            Ok(()) => Ok(()),
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(()),
            Err(error) => Err(error),
        };
        if let Err(Err(error)) = result_tx.send(result) {
            tracing::warn!(path = %owned, %error, "failed to remove stale ipc socket");
        }
        #[cfg(any(test, feature = "test-util"))]
        if let Some(done_tx) = done_tx {
            let _ = done_tx.send(());
        }
    });
    struct Unread(oneshot::Receiver<std::io::Result<()>>, String);
    impl Unread {
        async fn recv(mut self) -> std::io::Result<()> {
            (&mut self.0)
                .await
                .unwrap_or_else(|error| Err(std::io::Error::other(error)))
        }
    }
    impl Drop for Unread {
        fn drop(&mut self) {
            // Before `try_recv`: a later send then fails and the job logs it. Without this, a send
            // landing between `try_recv` and the receiver's drop succeeds and is dropped unread.
            self.0.close();
            if let Ok(Err(error)) = self.0.try_recv() {
                tracing::warn!(path = %self.1, %error, "failed to remove stale ipc socket");
            }
        }
    }
    Unread(result_rx, path.to_owned()).recv().await
}

/// For IPC, verify directory ownership and staleness before calling; a socket vanishing between
/// stat and unlink means the path is already free.
#[cfg(unix)]
pub(crate) async fn unlink_stale_socket(address: &str) -> Result<(), String> {
    let Some(path) = address.strip_prefix("ipc://") else {
        return Ok(());
    };
    match tokio::fs::symlink_metadata(path).await {
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(()),
        Err(e) => Err(format!("failed to stat ipc socket path {path}: {e}")),
        Ok(meta) => {
            use std::os::unix::fs::{FileTypeExt, MetadataExt};
            if !meta.file_type().is_socket() {
                return Err(format!(
                    "ipc socket path {path} exists but is not a socket; refusing to unlink"
                ));
            }
            let expected = (meta.dev(), meta.ino());
            tracing::info!("Removing stale ipc socket {path} from a previous gateway run");
            remove_stale_file(path, expected)
                .await
                .map_err(|e| format!("failed to remove stale ipc socket {path}: {e}"))
        }
    }
}

#[cfg(test)]
mod tests {

    use super::*;

    #[cfg(target_os = "linux")]
    #[tokio::test]
    async fn a_leftover_handshake_socket_is_this_users_own() {
        use std::os::unix::{
            fs::{symlink, MetadataExt},
            net::UnixListener,
        };

        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("handshake");
        let address = format!("ipc://{}", path.display());
        let uid = std::fs::metadata(dir.path()).unwrap().uid();
        let leftover = leftover_handshake_socket_of;
        assert!(!leftover(&address, uid, uid).await, "a free path");

        let listener = UnixListener::bind(&path).unwrap();
        assert!(!leftover(&address, uid, uid).await, "a listener answers");
        drop(listener);
        assert!(leftover(&address, uid, uid).await);
        assert!(is_leftover_handshake_socket(&address).await);

        let other = uid.wrapping_add(1);
        assert!(
            !leftover(&address, uid, other).await,
            "another owner's socket"
        );
        assert!(
            !leftover(&address, other, uid).await,
            "another owner's directory"
        );

        let link = dir.path().join("link");
        symlink(&path, &link).unwrap();
        let via_link = format!("ipc://{}", link.display());
        assert!(
            !leftover(&via_link, uid, uid).await,
            "a symlink at the path"
        );
        std::fs::remove_file(&link).unwrap();
        symlink(dir.path(), &link).unwrap();
        let via_link = format!("ipc://{}", link.join("handshake").display());
        assert!(
            !leftover(&via_link, uid, uid).await,
            "a symlinked directory"
        );

        std::fs::remove_file(&path).unwrap();
        std::fs::write(&path, b"not a socket").unwrap();
        assert!(!leftover(&address, uid, uid).await, "a regular file");
        assert!(!leftover("tcp://127.0.0.1:5555", uid, uid).await);
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn unlink_stale_socket_removes_sockets_and_refuses_files() {
        use std::os::unix::net::UnixListener;

        let dir = tempfile::tempdir().unwrap();
        let sock_path = dir.path().join("stale.sock");
        drop(UnixListener::bind(&sock_path).unwrap());
        assert!(sock_path.exists());
        let addr = format!("ipc://{}", sock_path.display());
        unlink_stale_socket(&addr).await.unwrap();
        assert!(!sock_path.exists(), "stale socket must be removed");

        unlink_stale_socket(&addr).await.unwrap();

        std::fs::write(&sock_path, b"not a socket").unwrap();
        let err = unlink_stale_socket(&addr).await.unwrap_err();
        assert!(err.contains("not a socket"), "{err}");
        assert!(sock_path.exists(), "regular file must survive");
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn unlink_stale_socket_counts_a_socket_that_vanishes_under_it_as_removed() {
        use std::{
            os::unix::net::UnixListener,
            sync::{
                atomic::{AtomicBool, AtomicU32, Ordering},
                Arc,
            },
            time::{Duration, Instant},
        };
        const ROUNDS: u32 = 1_000;
        const CHURN_CYCLES: u32 = 1_000;

        let dir = tempfile::tempdir().unwrap();
        let sock_path = dir.path().join("vanishing.sock");
        let addr = format!("ipc://{}", sock_path.display());
        let stop = Arc::new(AtomicBool::new(false));
        let cycles = Arc::new(AtomicU32::new(0));
        let churn = std::thread::spawn({
            let (path, stop, cycles) = (sock_path.clone(), Arc::clone(&stop), Arc::clone(&cycles));
            move || {
                while !stop.load(Ordering::Relaxed) {
                    // Only this thread binds. It or the helper unlinks before the next bind.
                    drop(UnixListener::bind(&path).expect("bind the churned socket"));
                    let _ = std::fs::remove_file(&path);
                    cycles.fetch_add(1, Ordering::Relaxed);
                }
            }
        });
        let deadline = Instant::now() + Duration::from_secs(10);
        while cycles.load(Ordering::Relaxed) == 0 && Instant::now() < deadline {
            tokio::time::sleep(Duration::from_millis(1)).await;
        }
        let churn_start = cycles.load(Ordering::Relaxed);
        let churned = || cycles.load(Ordering::Relaxed) - churn_start;
        let mut verdict = Ok(());
        let mut rounds = 0;
        while verdict.is_ok()
            && (rounds < ROUNDS || churned() < CHURN_CYCLES)
            && Instant::now() < deadline
        {
            verdict = unlink_stale_socket(&addr).await;
            rounds += 1;
        }
        let churned = churned();
        stop.store(true, Ordering::Relaxed);
        churn.join().expect("the churn thread");
        assert!(churn_start > 0, "the churn thread never started");
        verdict.expect("a socket that vanishes between the stat and the unlink counts as removed");
        assert!(
            rounds >= ROUNDS && churned >= CHURN_CYCLES,
            "{rounds} rounds ran beside {churned} churn cycles before the deadline"
        );
    }

    #[cfg(unix)]
    #[test]
    fn with_removal_observer_tracks_an_aborted_stale_socket_unlink() {
        use std::{
            os::unix::net::UnixListener,
            sync::{mpsc as std_mpsc, Mutex},
            time::Duration,
        };

        use tokio::sync::{mpsc, oneshot::error::TryRecvError};

        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .max_blocking_threads(1)
            .build()
            .expect("runtime");
        rt.block_on(async {
            let dir = tempfile::tempdir().unwrap();
            let sock_path = dir.path().join("delayed.sock");
            drop(UnixListener::bind(&sock_path).unwrap());
            let addr = format!("ipc://{}", sock_path.display());

            let (observed_tx, mut observed_rx) = mpsc::unbounded_channel();
            let (entered_tx, entered_rx) = oneshot::channel::<()>();
            let (release_tx, release_rx) = std_mpsc::channel::<()>();
            let gate = Mutex::new(Some((entered_tx, release_rx)));
            let observer: RemovalObserver = Arc::new(move |path, done| {
                let _ = observed_tx.send((path.to_owned(), done));
                if let Some((entered, release)) = gate.lock().unwrap().take() {
                    tokio::task::spawn_blocking(move || {
                        let _ = entered.send(());
                        let _ = release.recv_timeout(Duration::from_secs(5));
                    });
                }
            });

            let addr_task = addr.clone();
            #[expect(clippy::disallowed_methods, reason = "aborted and awaited in test")]
            let task = tokio::spawn(with_removal_observer(Arc::clone(&observer), async move {
                unlink_stale_socket(&addr_task).await
            }));
            tokio::time::timeout(Duration::from_secs(5), entered_rx)
                .await
                .expect("blocking gate entered")
                .expect("gate sender");
            assert!(sock_path.exists());

            task.abort();
            assert!(task.await.expect_err("aborted unlink").is_cancelled());
            let (observed_path, mut done) = observed_rx.recv().await.expect("observed removal");
            assert_eq!(observed_path, sock_path.to_str().unwrap());
            assert!(matches!(done.try_recv(), Err(TryRecvError::Empty)));
            assert!(sock_path.exists());

            drop(release_tx);
            tokio::time::timeout(Duration::from_secs(5), done)
                .await
                .expect("pending unlink completed")
                .expect("unlink sender");
            assert!(!sock_path.exists());

            drop(UnixListener::bind(&sock_path).unwrap());
            with_removal_observer(observer, unlink_stale_socket(&addr))
                .await
                .expect("observed normal unlink");
            assert!(!sock_path.exists());
            let (observed_path, done) = observed_rx.recv().await.expect("second observed removal");
            assert_eq!(observed_path, sock_path.to_str().unwrap());
            done.await.expect("unlink sender");
        });
    }

    #[cfg(unix)]
    fn captured_socket_warnings() -> Arc<std::sync::Mutex<Vec<String>>> {
        use std::sync::{Mutex, OnceLock};

        use tracing::{
            field::{Field, Visit},
            span, Event, Level, Metadata, Subscriber,
        };

        struct Fields(String);
        impl Visit for Fields {
            fn record_debug(&mut self, field: &Field, value: &dyn std::fmt::Debug) {
                use std::fmt::Write;
                let _ = write!(self.0, "{}={value:?} ", field.name());
            }
        }
        struct Capture(Arc<Mutex<Vec<String>>>);
        impl Subscriber for Capture {
            fn enabled(&self, metadata: &Metadata<'_>) -> bool {
                metadata.target() == "engine_zmq_adapter::sockets"
                    && *metadata.level() <= Level::WARN
            }
            fn new_span(&self, _: &span::Attributes<'_>) -> span::Id {
                span::Id::from_u64(1)
            }
            fn record(&self, _: &span::Id, _: &span::Record<'_>) {}
            fn record_follows_from(&self, _: &span::Id, _: &span::Id) {}
            fn event(&self, event: &Event<'_>) {
                let mut fields = Fields(String::new());
                event.record(&mut fields);
                self.0
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                    .push(fields.0);
            }
            fn enter(&self, _: &span::Id) {}
            fn exit(&self, _: &span::Id) {}
        }

        static LOGS: OnceLock<Arc<Mutex<Vec<String>>>> = OnceLock::new();
        Arc::clone(LOGS.get_or_init(|| {
            let logs = Arc::new(Mutex::new(Vec::new()));
            let _ = tracing::subscriber::set_global_default(Capture(Arc::clone(&logs)));
            logs
        }))
    }

    #[cfg(unix)]
    fn warning_lines_for(logs: &std::sync::Mutex<Vec<String>>, needle: &str) -> Vec<String> {
        logs.lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .iter()
            .filter(|line| line.contains(needle))
            .cloned()
            .collect()
    }

    #[cfg(unix)]
    #[test]
    fn stale_socket_unlink_skips_a_path_replaced_while_queued() {
        use std::{
            os::unix::{
                fs::MetadataExt,
                net::{UnixListener, UnixStream},
            },
            sync::{mpsc as std_mpsc, Mutex},
            time::Duration,
        };

        use tokio::sync::mpsc;

        for (replace_with_socket, abort_caller) in
            [(false, true), (false, false), (true, true), (true, false)]
        {
            let rt = tokio::runtime::Builder::new_current_thread()
                .enable_all()
                .max_blocking_threads(1)
                .build()
                .expect("runtime");
            rt.block_on(async {
                let dir = tempfile::tempdir().unwrap();
                let sock_path = dir.path().join("replaced.sock");
                let pin_path = dir.path().join("pinned.sock");
                drop(UnixListener::bind(&sock_path).unwrap());
                let old_meta = std::fs::symlink_metadata(&sock_path).unwrap();
                let old_id = (old_meta.dev(), old_meta.ino());
                let addr = format!("ipc://{}", sock_path.display());

                let (observed_tx, mut observed_rx) = mpsc::unbounded_channel();
                let (entered_tx, entered_rx) = oneshot::channel::<()>();
                let (release_tx, release_rx) = std_mpsc::channel::<()>();
                let gate = Mutex::new(Some((entered_tx, release_rx)));
                let observer: RemovalObserver = Arc::new(move |path, done| {
                    let _ = observed_tx.send((path.to_owned(), done));
                    if let Some((entered, release)) = gate.lock().unwrap().take() {
                        tokio::task::spawn_blocking(move || {
                            let _ = entered.send(());
                            let _ = release.recv_timeout(Duration::from_secs(5));
                        });
                    }
                });

                let addr_task = addr.clone();
                #[expect(clippy::disallowed_methods, reason = "awaited or aborted in test")]
                let task = tokio::spawn(with_removal_observer(observer, async move {
                    unlink_stale_socket(&addr_task).await
                }));
                tokio::time::timeout(Duration::from_secs(5), entered_rx)
                    .await
                    .expect("blocking gate entered")
                    .expect("gate sender");

                let pending_task = if abort_caller {
                    task.abort();
                    assert!(task.await.expect_err("aborted unlink").is_cancelled());
                    None
                } else {
                    Some(task)
                };

                // Keep the original inode linked so the replacement gets a distinct inode.
                std::fs::rename(&sock_path, &pin_path).unwrap();
                let replacement = if replace_with_socket {
                    let listener = UnixListener::bind(&sock_path).unwrap();
                    listener.set_nonblocking(true).unwrap();
                    let new_meta = std::fs::symlink_metadata(&sock_path).unwrap();
                    let new_id = (new_meta.dev(), new_meta.ino());
                    assert_ne!(new_id, old_id);
                    Some((listener, new_id))
                } else {
                    std::fs::write(&sock_path, b"keep-me").unwrap();
                    None
                };

                let (observed_path, done) = observed_rx.recv().await.expect("observed removal");
                assert_eq!(observed_path, sock_path.to_str().unwrap());

                drop(release_tx);
                tokio::time::timeout(Duration::from_secs(5), done)
                    .await
                    .expect("pending unlink completed")
                    .expect("unlink sender");
                if let Some(task) = pending_task {
                    tokio::time::timeout(Duration::from_secs(5), task)
                        .await
                        .expect("unlink task finished")
                        .expect("join")
                        .expect("replaced path skipped cleanly");
                }

                if let Some((listener, new_id)) = replacement {
                    let meta = std::fs::symlink_metadata(&sock_path).unwrap();
                    assert_eq!((meta.dev(), meta.ino()), new_id);
                    let _dialed = UnixStream::connect(&sock_path).unwrap();
                    listener.accept().unwrap();
                } else {
                    assert_eq!(std::fs::read(&sock_path).unwrap(), b"keep-me");
                }
            });
        }

        let warnings = captured_socket_warnings();
        for abort_caller in [true, false] {
            let rt = tokio::runtime::Builder::new_current_thread()
                .enable_all()
                .max_blocking_threads(1)
                .build()
                .expect("runtime");
            rt.block_on(async {
                let dir = tempfile::tempdir().unwrap();
                let sock_path = dir.path().join("vanished.sock");
                drop(UnixListener::bind(&sock_path).unwrap());
                let addr = format!("ipc://{}", sock_path.display());

                let (observed_tx, mut observed_rx) = mpsc::unbounded_channel();
                let (entered_tx, entered_rx) = oneshot::channel::<()>();
                let (release_tx, release_rx) = std_mpsc::channel::<()>();
                let gate = Mutex::new(Some((entered_tx, release_rx)));
                let observer: RemovalObserver = Arc::new(move |path, done| {
                    let _ = observed_tx.send((path.to_owned(), done));
                    if let Some((entered, release)) = gate.lock().unwrap().take() {
                        tokio::task::spawn_blocking(move || {
                            let _ = entered.send(());
                            let _ = release.recv_timeout(Duration::from_secs(5));
                        });
                    }
                });
                let addr_task = addr.clone();
                #[expect(clippy::disallowed_methods, reason = "awaited or aborted in test")]
                let task = tokio::spawn(with_removal_observer(observer, async move {
                    unlink_stale_socket(&addr_task).await
                }));
                tokio::time::timeout(Duration::from_secs(5), entered_rx)
                    .await
                    .expect("blocking gate entered")
                    .expect("gate sender");
                let pending_task = if abort_caller {
                    task.abort();
                    assert!(task.await.expect_err("aborted unlink").is_cancelled());
                    None
                } else {
                    Some(task)
                };
                std::fs::remove_file(&sock_path).unwrap();
                let (observed_path, done) = observed_rx.recv().await.expect("observed removal");
                assert_eq!(observed_path, sock_path.to_str().unwrap());
                drop(release_tx);
                tokio::time::timeout(Duration::from_secs(5), done)
                    .await
                    .expect("vanished unlink outcome")
                    .expect("unlink sender");
                if let Some(task) = pending_task {
                    tokio::time::timeout(Duration::from_secs(5), task)
                        .await
                        .expect("vanished unlink finished")
                        .expect("join")
                        .expect("vanished path is already free");
                }
                let lines = warning_lines_for(&warnings, sock_path.to_str().unwrap());
                assert!(lines.is_empty(), "{lines:?}");
            });
        }
    }

    #[cfg(unix)]
    #[test]
    fn stale_socket_unlink_warns_only_when_caller_is_cancelled() {
        use std::{
            os::unix::{fs::PermissionsExt, net::UnixListener},
            path::PathBuf,
            sync::{mpsc as std_mpsc, Mutex},
            time::Duration,
        };

        use tokio::sync::mpsc;

        struct DirModeGuard(PathBuf);
        impl Drop for DirModeGuard {
            fn drop(&mut self) {
                let _ = std::fs::set_permissions(&self.0, std::fs::Permissions::from_mode(0o700));
            }
        }

        #[derive(Clone, Copy)]
        enum Mode {
            AbortBeforeSend,
            AbortAfterSend,
            Complete,
        }

        let warnings = captured_socket_warnings();
        for mode in [Mode::AbortBeforeSend, Mode::AbortAfterSend, Mode::Complete] {
            let rt = tokio::runtime::Builder::new_current_thread()
                .enable_all()
                .max_blocking_threads(1)
                .build()
                .expect("runtime");
            rt.block_on(async {
                let dir = tempfile::tempdir().unwrap();
                let sockets_dir = dir.path().join("sockets");
                std::fs::create_dir(&sockets_dir).unwrap();
                let sock_path = sockets_dir.join("blocked.sock");
                let probe = sockets_dir.join("probe");
                std::fs::write(&probe, b"").unwrap();
                drop(UnixListener::bind(&sock_path).unwrap());
                let addr = format!("ipc://{}", sock_path.display());

                let (observed_tx, mut observed_rx) = mpsc::unbounded_channel();
                let (entered_tx, entered_rx) = oneshot::channel::<()>();
                let (release_tx, release_rx) = std_mpsc::channel::<()>();
                let gate = Mutex::new(Some((entered_tx, release_rx)));
                let observer: RemovalObserver = Arc::new(move |path, done| {
                    let _ = observed_tx.send((path.to_owned(), done));
                    if let Some((entered, release)) = gate.lock().unwrap().take() {
                        tokio::task::spawn_blocking(move || {
                            let _ = entered.send(());
                            let _ = release.recv_timeout(Duration::from_secs(5));
                        });
                    }
                });

                let addr_task = addr.clone();
                #[expect(clippy::disallowed_methods, reason = "awaited or aborted in test")]
                let task = tokio::spawn(with_removal_observer(observer, async move {
                    unlink_stale_socket(&addr_task).await
                }));
                tokio::time::timeout(Duration::from_secs(5), entered_rx)
                    .await
                    .expect("blocking gate entered")
                    .expect("gate sender");

                let mut pending_task = if matches!(mode, Mode::AbortBeforeSend) {
                    task.abort();
                    assert!(task.await.expect_err("aborted unlink").is_cancelled());
                    None
                } else {
                    Some(task)
                };

                let _restore = DirModeGuard(sockets_dir.clone());
                std::fs::set_permissions(&sockets_dir, std::fs::Permissions::from_mode(0o500))
                    .unwrap();
                let expected_err = match std::fs::remove_file(&probe) {
                    Err(error) if error.kind() == std::io::ErrorKind::PermissionDenied => {
                        Some(error.to_string())
                    }
                    Ok(()) => {
                        std::fs::set_permissions(
                            &sockets_dir,
                            std::fs::Permissions::from_mode(0o700),
                        )
                        .unwrap();
                        let moved = dir.path().join("moved");
                        std::fs::rename(&sockets_dir, &moved).unwrap();
                        std::fs::write(&sockets_dir, b"").unwrap();
                        None
                    }
                    Err(error) => panic!("unexpected probe error: {error}"),
                };

                let sock_text = sock_path.to_str().unwrap();
                let (observed_path, done) = observed_rx.recv().await.expect("observed removal");
                assert_eq!(observed_path, sock_text);

                drop(release_tx);
                if matches!(mode, Mode::AbortAfterSend) {
                    let (done_tx, done_rx) = std_mpsc::channel();
                    let waiter = std::thread::spawn(move || {
                        let _ = done_tx.send(done.blocking_recv());
                    });
                    done_rx
                        .recv_timeout(Duration::from_secs(5))
                        .expect("pending unlink completed")
                        .expect("unlink sender");
                    waiter.join().expect("done waiter thread");
                    let pre_abort = warning_lines_for(&warnings, sock_text);
                    assert!(pre_abort.is_empty(), "{pre_abort:?}");
                    let task = pending_task.take().expect("pending task");
                    task.abort();
                    assert!(task.await.expect_err("aborted unlink").is_cancelled());
                } else {
                    tokio::time::timeout(Duration::from_secs(5), done)
                        .await
                        .expect("pending unlink completed")
                        .expect("unlink sender");
                }

                if let Some(task) = pending_task {
                    let message = tokio::time::timeout(Duration::from_secs(5), task)
                        .await
                        .expect("unlink task finished")
                        .expect("join")
                        .expect_err("unlink failed");
                    assert!(message.contains(sock_text), "{message}");
                    if let Some(expected) = &expected_err {
                        assert!(message.contains(expected), "{message}");
                        assert!(sock_path.exists());
                    }
                    let lines = warning_lines_for(&warnings, sock_text);
                    assert!(lines.is_empty(), "{lines:?}");
                } else {
                    let lines = warning_lines_for(&warnings, sock_text);
                    assert_eq!(lines.len(), 1, "{lines:?}");
                    assert!(
                        lines[0].contains("failed to remove stale ipc socket"),
                        "{}",
                        lines[0]
                    );
                    if let Some(expected) = &expected_err {
                        assert!(lines[0].contains(expected), "{}", lines[0]);
                        assert!(sock_path.exists());
                    }
                }
            });
        }
    }

    #[test]
    fn derive_handshake_port_matches_pinned_vectors() {
        assert_eq!(derive_handshake_port("/tmp/smg-zmq/ts0.ipc"), 25152);
        assert_eq!(derive_handshake_port("/tmp/smg-zmq/engine-31000"), 22714);
        for p in ["", "a", "/x/y/z.ipc", "very/long/path/with/segments.sock"] {
            let port = derive_handshake_port(p);
            assert!(
                (20000..=29999).contains(&port),
                "port {port} out of band for {p:?}"
            );
        }
    }

    #[test]
    fn zmq_socket_addresses_derive_handshake_by_default() {
        let (handshake, input, output) =
            zmq_socket_addresses("ipc:///tmp/smg-zmq/ts0.ipc", Handshake::Derived).unwrap();
        assert_eq!(handshake, "tcp://127.0.0.1:25152");
        assert_eq!(input, "ipc:///tmp/smg-zmq/ts0.ipc-in.sock");
        assert_eq!(output, "ipc:///tmp/smg-zmq/ts0.ipc-out.sock");
    }

    #[test]
    fn a_servicers_handshake_may_be_ipc_and_nothing_else_beyond_tcp() {
        let (handshake, input, _) = zmq_socket_addresses(
            "ipc:///tmp/smg-zmq/ts0.ipc",
            Handshake::TcpOrIpc("ipc:///tmp/t/handshake"),
        )
        .unwrap();
        assert_eq!(handshake, "ipc:///tmp/t/handshake");
        assert_eq!(input, "ipc:///tmp/smg-zmq/ts0.ipc-in.sock");
        let refused = zmq_socket_addresses(
            "ipc:///tmp/smg-zmq/ts0.ipc",
            Handshake::TcpOrIpc("udp://x:1"),
        )
        .unwrap_err();
        assert!(refused.contains("tcp://"), "{refused}");
    }

    #[test]
    fn zmq_socket_addresses_reject_non_tcp_override() {
        let err = zmq_socket_addresses(
            "ipc:///tmp/smg-zmq/ts0.ipc",
            Handshake::Tcp("ipc:///tmp/hs.sock"),
        )
        .unwrap_err();
        assert!(
            err.contains("tcp://"),
            "error must name the required scheme: {err}"
        );
        assert!(
            zmq_handshake_address("ipc:///tmp/smg-zmq/ts0.ipc", Some("ipc:///tmp/hs.sock"))
                .is_err(),
            "registration validation keeps the tcp-only rule"
        );
    }

    #[test]
    fn zmq_socket_addresses_honor_handshake_override() {
        let (handshake, input, output) = zmq_socket_addresses(
            "ipc:///tmp/smg-zmq/ts0.ipc",
            Handshake::Tcp("tcp://127.0.0.1:30500"),
        )
        .unwrap();
        assert_eq!(handshake, "tcp://127.0.0.1:30500");
        assert_eq!(input, "ipc:///tmp/smg-zmq/ts0.ipc-in.sock");
        assert_eq!(output, "ipc:///tmp/smg-zmq/ts0.ipc-out.sock");
    }

    #[test]
    fn a_tcp_worker_binds_its_handshake_at_its_url_and_its_data_plane_beside_it() {
        let (handshake, input, output) =
            zmq_socket_addresses("tcp://10.0.0.5:31000", Handshake::Derived).unwrap();
        assert_eq!(handshake, "tcp://10.0.0.5:31000");
        assert_eq!(input, "tcp://10.0.0.5:0");
        assert_eq!(output, "tcp://10.0.0.5:0");
        let (_, input, _) =
            zmq_socket_addresses("tcp://[fd00::5]:31000", Handshake::Derived).unwrap();
        assert_eq!(input, "tcp://[fd00::5]:0");
        assert_eq!(
            zmq_handshake_address("tcp://node0:31000", None).unwrap(),
            "tcp://node0:31000"
        );
    }

    #[test]
    fn a_tcp_worker_named_by_hostname_keeps_the_name_on_its_data_plane() {
        let (handshake, input, output) =
            zmq_socket_addresses("tcp://node0:31000", Handshake::Derived).unwrap();
        assert_eq!(handshake, "tcp://node0:31000");
        assert_eq!(input, "tcp://node0:0");
        assert_eq!(output, "tcp://node0:0");
    }

    #[test]
    fn a_tcp_worker_refuses_a_wildcard_host_a_missing_port_and_an_override() {
        for url in ["tcp://*:31000", "tcp://0.0.0.0:31000", "tcp://[::]:31000"] {
            let err = zmq_socket_addresses(url, Handshake::Derived).unwrap_err();
            assert!(err.contains("wildcard"), "{err}");
        }
        for url in [
            "tcp://10.0.0.5",
            "tcp://10.0.0.5:0",
            "tcp://:31000",
            "tcp://10.0.0.5:x",
            "tcp://fd00::5",
            "tcp://fd00::5:31000",
        ] {
            let err = zmq_socket_addresses(url, Handshake::Derived).unwrap_err();
            assert!(err.contains("tcp://<host>:<port>"), "{url}: {err}");
        }
        let err = zmq_handshake_address("tcp://10.0.0.5:31000", Some("tcp://10.0.0.5:30500"))
            .unwrap_err();
        assert!(err.contains("takes no separate handshake address"), "{err}");
    }

    #[test]
    fn a_tcp_worker_url_with_userinfo_is_refused_and_never_shown_raw() {
        for url in [
            "tcp://user:secret@10.0.0.5:31000",
            "tcp://secret@10.0.0.5:31000",
            "tcp://user:secret@[fd00::5]:31000",
        ] {
            let err = zmq_socket_addresses(url, Handshake::Derived).unwrap_err();
            assert!(err.contains("without userinfo"), "{url}: {err}");
            assert!(err.contains("tcp://***@"), "{url}: {err}");
            assert!(!err.contains("secret"), "{url}: {err}");
        }
        let err =
            zmq_socket_addresses("user:secret@10.0.0.5:31000", Handshake::Derived).unwrap_err();
        assert!(err.contains("got '***@10.0.0.5:31000'"), "{err}");
        let err = zmq_socket_addresses("tcp://user:secret@0.0.0.0:31000", Handshake::Derived)
            .unwrap_err();
        assert!(!err.contains("secret"), "{err}");
        let err = zmq_handshake_address(
            "tcp://user:secret@10.0.0.5:31000",
            Some("tcp://10.0.0.5:30500"),
        )
        .unwrap_err();
        assert!(err.contains("tcp://***@10.0.0.5:31000"), "{err}");
        assert!(!err.contains("secret"), "{err}");
        assert_eq!(masked("tcp://10.0.0.5:31000"), "tcp://10.0.0.5:31000");
        for override_url in [
            "http://user:secret@10.0.0.5:30500",
            "user:secret@10.0.0.5:30500",
            "tcp://user:secret@10.0.0.5:30500",
        ] {
            let err = zmq_handshake_address("ipc:///tmp/w", Some(override_url)).unwrap_err();
            assert!(err.contains("***@10.0.0.5:30500"), "{override_url}: {err}");
            assert!(!err.contains("secret"), "{override_url}: {err}");
        }
        let err = zmq_handshake_address("ipc:///tmp/w", Some("tcp://user:secret@10.0.0.5:30500"))
            .unwrap_err();
        assert!(err.contains("without userinfo"), "{err}");
    }

    #[test]
    fn a_schemeless_override_with_a_later_separator_is_masked() {
        assert_eq!(masked("user:secret@host/x://y"), "***@host/x://y");
        assert_eq!(masked("user:abc://def@host:30500"), "***@host:30500");
        let err =
            zmq_handshake_address("ipc:///tmp/w", Some("user:abc://def@host:30500")).unwrap_err();
        assert!(err.contains("***@host:30500"), "{err}");
        assert!(!err.contains("abc") && !err.contains("def"), "{err}");
        let err =
            zmq_handshake_address("ipc:///tmp/w", Some("user:secret@host/x://y")).unwrap_err();
        assert!(err.contains("***@host/x://y"), "{err}");
        assert!(!err.contains("secret"), "{err}");
    }

    #[test]
    fn a_separator_inside_the_path_does_not_move_the_mask() {
        assert_eq!(
            masked("tcp://user:secret@10.0.0.5:31000/x://y"),
            "tcp://***@10.0.0.5:31000/x://y"
        );
        let err =
            zmq_socket_addresses("tcp://user:secret@10.0.0.5:31000/x://y", Handshake::Derived)
                .unwrap_err();
        assert!(err.contains("without userinfo"), "{err}");
        assert!(err.contains("tcp://***@10.0.0.5:31000/x://y"), "{err}");
        assert!(!err.contains("secret"), "{err}");
    }

    #[tokio::test]
    async fn ensure_ipc_socket_dir_creates_a_private_owner_only_dir() {
        let base = tempfile::tempdir().unwrap();
        let dir = base.path().join("sockets");
        let url = format!("ipc://{}/x.ipc", dir.display());
        ensure_ipc_socket_dir(&url).await.unwrap();
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let mode = std::fs::metadata(&dir).unwrap().permissions().mode() & 0o777;
            assert_eq!(mode, 0o700, "created socket dir must be 0700");
        }
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn ensure_ipc_socket_dir_leaves_an_existing_owned_dir_untouched() {
        use std::os::unix::fs::PermissionsExt;
        let dir = tempfile::tempdir().unwrap();
        std::fs::set_permissions(dir.path(), std::fs::Permissions::from_mode(0o755)).unwrap();
        let url = format!("ipc://{}/x.ipc", dir.path().display());
        ensure_ipc_socket_dir(&url).await.unwrap();
        let mode = std::fs::metadata(dir.path()).unwrap().permissions().mode() & 0o777;
        assert_eq!(mode, 0o755, "an existing dir must not be chmod'd");
    }

    #[tokio::test]
    async fn ensure_ipc_socket_dir_rejects_a_non_directory_parent() {
        let base = tempfile::tempdir().unwrap();
        let file = base.path().join("not-a-dir");
        std::fs::write(&file, b"x").unwrap();
        let url = format!("ipc://{}/x.ipc", file.display());
        assert!(ensure_ipc_socket_dir(&url).await.is_err());
    }

    #[test]
    fn zmq_socket_addresses_reject_reserved_smg_ipc_names_and_empty_paths() {
        for base in [
            "ipc:///tmp/.smg-engine",
            "ipc:///tmp/.smg",
            "ipc:///tmp/.smg-",
            "ipc://.smg-engine",
        ] {
            let err = zmq_socket_addresses(base, Handshake::Derived).unwrap_err();
            assert!(
                err.contains(".smg-") && err.contains("reserved"),
                "{base}: {err}"
            );
            let hs_err = zmq_handshake_address(base, None).unwrap_err();
            assert!(
                hs_err.contains(".smg-") && hs_err.contains("reserved"),
                "{base}: {hs_err}"
            );
        }
        let hs_err = zmq_socket_addresses(
            "ipc:///tmp/engine",
            Handshake::TcpOrIpc("ipc:///tmp/.smg-handshake"),
        )
        .unwrap_err();
        assert!(hs_err.contains(".smg-"), "{hs_err}");

        assert!(zmq_socket_addresses("ipc://", Handshake::Derived).is_err());
        assert!(zmq_socket_addresses("ipc:///tmp/engine", Handshake::TcpOrIpc("ipc://")).is_err());

        for allowed in [
            ("ipc:///tmp/.smg-dir/engine", Handshake::Derived),
            (
                "ipc:///tmp/.smg-dir/engine",
                Handshake::TcpOrIpc("ipc:///tmp/.smg-dir/handshake"),
            ),
            ("ipc:///tmp/.smg2", Handshake::Derived),
        ] {
            assert!(
                zmq_socket_addresses(allowed.0, allowed.1).is_ok(),
                "{allowed:?}"
            );
        }
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn connect_with_eos_rejects_reserved_smg_ipc_names_before_stale_socket_cleanup() {
        use std::{os::unix::net::UnixListener, time::Duration};

        use openai_protocol::worker::RuntimeType;

        let dir = tempfile::tempdir().unwrap();
        let stale_in = dir.path().join(".smg-engine-in.sock");
        let stale_hs = dir.path().join(".smg-hs");
        drop(UnixListener::bind(&stale_in).unwrap());
        drop(UnixListener::bind(&stale_hs).unwrap());

        let base_err = crate::connect_with_eos(
            &format!("ipc://{}", dir.path().join(".smg-engine").display()),
            "model".to_string(),
            RuntimeType::Vllm,
            Handshake::Derived,
            1_usize,
            crate::EosTokenIds::default(),
            Duration::from_secs(1),
        )
        .await
        .err()
        .expect("reserved base rejected");
        assert!(base_err.contains(".smg-"), "{base_err}");
        assert!(
            stale_in.exists(),
            "stale socket cleanup must not run for a rejected base url"
        );

        let hs_err = crate::connect_with_eos(
            &format!("ipc://{}", dir.path().join("engine").display()),
            "model".to_string(),
            RuntimeType::Vllm,
            Handshake::TcpOrIpc(&format!("ipc://{}", stale_hs.display())),
            1_usize,
            crate::EosTokenIds::default(),
            Duration::from_secs(1),
        )
        .await
        .err()
        .expect("reserved handshake rejected");
        assert!(hs_err.contains(".smg-"), "{hs_err}");
        assert!(
            stale_hs.exists(),
            "stale socket cleanup must not run for a rejected handshake url"
        );
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn ipc_paths_without_side_name_room_in_sun_path_are_rejected_before_cleanup() {
        use std::{
            os::unix::net::{SocketAddr, UnixListener},
            time::Duration,
        };

        use openai_protocol::worker::RuntimeType;

        let dir = tempfile::tempdir().unwrap();
        let max_len = (1..200)
            .map(|n| dir.path().join("d".repeat(n)).join("hsock"))
            .take_while(|p| SocketAddr::from_pathname(p).is_ok())
            .last()
            .unwrap();
        let max_dir = max_len.parent().unwrap();
        std::fs::create_dir(max_dir).unwrap();
        drop(UnixListener::bind(&max_len).unwrap());

        let hsock_url = format!("ipc://{}", max_len.display());
        let err =
            zmq_socket_addresses("ipc:///tmp/engine", Handshake::TcpOrIpc(&hsock_url)).unwrap_err();
        assert!(err.contains(".smg-?") && err.contains("too long"), "{err}");

        let conn_err = crate::connect_with_eos(
            &format!("ipc://{}", dir.path().join("engine").display()),
            "model".to_string(),
            RuntimeType::Vllm,
            Handshake::TcpOrIpc(&hsock_url),
            1_usize,
            crate::EosTokenIds::default(),
            Duration::from_secs(1),
        )
        .await
        .err()
        .expect("overlong hsock rejected");
        assert!(conn_err.contains(".smg-?"), "{conn_err}");
        assert!(
            max_len.exists(),
            "stale socket cleanup must not run for an unbindable handshake path"
        );

        let one_shorter = max_dir.to_str().unwrap();
        let fit_hsock = format!("ipc://{}/hsock", &one_shorter[..one_shorter.len() - 1]);
        assert!(zmq_socket_addresses("ipc:///tmp/engine", Handshake::TcpOrIpc(&fit_hsock)).is_ok());

        let fit_6 = format!("ipc://{}/h.sock", &one_shorter[..one_shorter.len() - 1]);
        assert!(zmq_socket_addresses("ipc:///tmp/engine", Handshake::TcpOrIpc(&fit_6)).is_ok());

        // -out.sock is 1 byte longer than -in.sock: test the exact 1-byte boundary.
        let max_out_base = (1..200)
            .map(|n| format!("/{}/e", "d".repeat(n)))
            .take_while(|b| SocketAddr::from_pathname(format!("{b}-out.sock")).is_ok())
            .last()
            .unwrap();
        assert!(zmq_socket_addresses(&format!("ipc://{max_out_base}"), Handshake::Derived).is_ok());
        assert!(
            zmq_socket_addresses(&format!("ipc://{max_out_base}x"), Handshake::Derived).is_err()
        );
        assert!(zmq_socket_addresses("ipc:///", Handshake::Derived).is_ok());
        assert!(zmq_socket_addresses("ipc:///tmp/e", Handshake::TcpOrIpc("ipc:///")).is_err());
    }
}

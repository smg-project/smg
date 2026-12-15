//! Socket addresses for the ZMQ topology: the data plane SMG binds (`ipc://`
//! for a same-host engine, `tcp://` for one on another host), the `tcp://`
//! handshake the engine dials, and the owner-only socket directory the
//! `ipc://` sockets live in.

use std::path::Path;

/// Loopback host for the same-host ZMQ transport (TCP handshake and local
/// binds). Shared with the worker-side socket derivation.
pub(crate) const ZMQ_LOOPBACK_HOST: &str = "127.0.0.1";

/// Derive a deterministic TCP handshake port from the ipc data-plane path.
///
/// vLLM's headless engine dials a *TCP* handshake (`--data-parallel-address` +
/// `--data-parallel-rpc-port`); making the port a pure function of the worker
/// URL lets the operator compute the same `--data-parallel-rpc-port` without a
/// side channel. FNV-1a keeps it stable across processes and builds. Mapped
/// into 20000..=29999 to avoid well-known and typical ephemeral ranges.
///
/// `_zmq_handshake_port` in `bindings/python/src/smg/serve.py` mirrors this
/// function — keep them in sync.
pub(crate) fn derive_handshake_port(path: &str) -> u16 {
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    for b in path.as_bytes() {
        hash ^= u64::from(*b);
        hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
    }
    // Map into 20000..=29999: below the Linux default ephemeral range
    // (`net.ipv4.ip_local_port_range` = 32768..60999) so an outbound socket
    // can't already hold the port. `hash % 10000` always fits u16.
    20000 + (hash % 10000) as u16
}

/// The handshake endpoint a ZMQ link binds, as its caller names it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Handshake<'a> {
    /// The loopback `tcp://` address derived from the worker's `ipc://` base.
    Derived,
    /// A registered worker's `zmq_handshake_address` override: `tcp://` only,
    /// since the engine dials a TCP handshake and can reach nothing else.
    Tcp(&'a str),
    /// A servicer's own engine link: `tcp://`, or an `ipc://` socket for a
    /// loopback engine (the test harness binds one per test instead of a
    /// probed port two tests can share).
    TcpOrIpc(&'a str),
}

impl<'a> Handshake<'a> {
    /// A registered worker's handshake: its override, or the derived address.
    pub fn registered(handshake_override: Option<&'a str>) -> Self {
        handshake_override.map_or(Self::Derived, Self::Tcp)
    }
}

/// Derive the ZMQ socket addresses for a worker from its base URL.
///
/// A `tcp://<host>:<port>` base serves engines on other hosts: the gateway
/// binds its handshake at that address itself and its input/output sockets
/// on ephemeral ports of the same host, which the INIT hands the engines, so
/// the host must be one they can reach (not a wildcard). The engines dial
/// `--data-parallel-address <host> --data-parallel-rpc-port <port>`. These
/// sockets carry no authentication: such a worker belongs on a trusted
/// network. The rest of this describes the same-host `ipc://` base.
///
/// Mirrors vLLM's headless topology: the **handshake is TCP** (the engine dials
/// it, so it matches `vllm serve --headless --data-parallel-rpc-port`), while
/// the **data plane is `ipc://`** for the same-host fast path (SMG chooses these
/// and hands them to the engine during the handshake INIT). The operator gives a
/// single `ipc://<path>` base; SMG binds the ipc input/output at
/// `<path>-in.sock` / `-out.sock` and derives the TCP handshake port from the
/// path. A `WorkerSpec.zmq_handshake_address` override replaces the derived
/// handshake address verbatim (it must be `tcp://`), for engines that dial a
/// fixed, pre-agreed address — e.g. TokenSpeed's default dial target is
/// `tcp://127.0.0.1:30500` (its `--data-parallel-address`/
/// `--data-parallel-rpc-port` defaults, outside the derived 20000..=29999
/// band), so setting the override to that value pairs a bare
/// `ts serve --headless` with a manually registered worker. A servicer's own
/// link may name an `ipc://` handshake instead ([`Handshake::TcpOrIpc`]): its
/// engine is on the same host, and the test harness binds one socket per test.
/// Returns `(handshake, input, output)`.
///
/// [`zmq_handshake_address`] exposes just the handshake half, for the
/// registration-time validation of that address.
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
    // The override is what the engines dial: a userinfo has no meaning there
    // either, and would otherwise be bound as written.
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
    Ok((handshake, input, output))
}

/// [`zmq_socket_addresses`] for a `tcp://<host>:<port>` base (`authority` is
/// what follows the scheme): the handshake at the base itself, the data plane
/// on ephemeral ports of its host.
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
    // The URL is what the sockets bind: a userinfo (`user:secret@`) has no
    // meaning there, and the one with a colon would read as the host below.
    if authority.contains('@') {
        return Err(format!(
            "ZMQ worker URL must be tcp://<host>:<port> without userinfo, got '{}'",
            masked(base_url)
        ));
    }
    let (host, _port) = authority
        .rsplit_once(':')
        .filter(|(host, port)| {
            // An IPv6 literal rides in brackets: a bare one cannot be told
            // apart from its port, since the split is at the last colon.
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

/// A worker URL as a refusal may show it: its userinfo, when it has one,
/// masked whole (`tcp://***@host:port`), since the text reaches the start-up
/// log and the add-worker route's answer, and a userinfo may be a secret.
fn masked(url: &str) -> String {
    // The first `://` is the scheme separator only when what precedes it is
    // made of scheme characters alone (letters, digits, `+`, `-`, `.`): a
    // schemeless string may carry `://` later, in its path or inside its
    // userinfo, and that one must not move the split past the userinfo.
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

/// The TCP handshake address a ZMQ worker will bind.
///
/// Carries `zmq_socket_addresses`'s error verbatim rather than flattening it
/// to "no address": an unusable `ipc://` base or a non-`tcp://` override is a
/// misconfiguration registration must reject, not a value to skip past and
/// rediscover at every later connect attempt.
pub fn zmq_handshake_address(
    base_url: &str,
    handshake_override: Option<&str>,
) -> Result<String, String> {
    zmq_socket_addresses(base_url, Handshake::registered(handshake_override))
        .map(|(handshake, _, _)| handshake)
}

/// Create the parent directory for a worker's `ipc://` sockets. Kept off the
/// address computation (which is pure) and async so it doesn't block a runtime
/// thread.
///
/// The ipc:// data-plane sockets SMG binds here carry no authentication, so the
/// directory must be owner-controlled: when this call creates it, it is created
/// 0700 (mode applied at mkdir time — no chmod window); when it already exists,
/// its permissions are left untouched (never chmod a shared dir like `/tmp`)
/// and it is rejected unless it is a real directory owned by the current user.
pub(crate) async fn ensure_ipc_socket_dir(base_url: &str) -> Result<(), String> {
    // A `tcp://` worker binds no socket files.
    let Some(path) = base_url.strip_prefix("ipc://") else {
        return Ok(());
    };
    let Some(parent) = Path::new(path).parent() else {
        return Ok(());
    };
    // symlink_metadata: a symlinked parent must not redirect the checks (or the
    // sockets) into a directory we did not verify.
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

/// One connect to the socket file at `path`, closed at once: `Ok` when a
/// listener answers, `ConnectionRefused` when none is behind the file. The
/// connect never waits: on Linux a listener whose backlog is full fails it
/// with `WouldBlock`; macOS and the BSDs refuse it, so there a live listener
/// whose backlog is full reads as gone.
#[cfg(unix)]
pub async fn knock_ipc_socket(path: &Path) -> std::io::Result<()> {
    tokio::net::UnixStream::connect(path).await.map(drop)
}

/// Whether the bind sequence sweeps the socket file at this handshake
/// address before it binds: an `ipc://` socket of this user's own, in a
/// directory this user owns, that refuses a connect. Such a file is the
/// leftover of a process of this user that died without cleanup. A socket
/// that answers has a live listener (nothing keeps a handshake address to
/// one process): it is never removed, and it fails the bind as in use. The
/// data sockets' directory is created or refused before their sweep; a
/// handshake's is of the caller's choosing and may be shared, so the
/// socket's own owner is read too: a file of another owner is never removed
/// either. Nor is a leftover in a directory of another owner, a leftover at
/// an address with no directory part (no directory is read for it), or
/// anything at the path that is not a socket. Linux alone sweeps: elsewhere
/// a refusal may come from a live listener whose backlog is full (see
/// [`knock_ipc_socket`]), so no file counts as a leftover there.
#[cfg(target_os = "linux")]
pub async fn is_leftover_handshake_socket(address: &str) -> bool {
    let uid = rustix::process::geteuid().as_raw();
    leftover_handshake_socket_of(address, uid, uid).await
}

#[cfg(not(target_os = "linux"))]
pub fn is_leftover_handshake_socket(_address: &str) -> std::future::Ready<bool> {
    std::future::ready(false)
}

/// The two owners are one user outside the tests, which cannot make a file
/// of another owner and read each clause as a user who is not the owner.
#[cfg(target_os = "linux")]
async fn leftover_handshake_socket_of(address: &str, dir_owner: u32, socket_owner: u32) -> bool {
    use std::os::unix::fs::{FileTypeExt, MetadataExt};
    let Some(path) = address.strip_prefix("ipc://").map(Path::new) else {
        return false;
    };
    let Some(dir) = path.parent() else {
        return false;
    };
    // symlink_metadata: neither a symlinked directory nor a symlink at the
    // path may point the sweep at a file this check did not read.
    let own = tokio::fs::symlink_metadata(dir)
        .await
        .is_ok_and(|dir| dir.is_dir() && dir.uid() == dir_owner)
        && tokio::fs::symlink_metadata(path)
            .await
            .is_ok_and(|file| file.file_type().is_socket() && file.uid() == socket_owner);
    // Only a refusal says no listener is behind the file: an answer, and a
    // connect that fails any other way, leave it alone.
    own && knock_ipc_socket(path)
        .await
        .is_err_and(|error| error.kind() == std::io::ErrorKind::ConnectionRefused)
}

/// Remove a stale ipc socket file left by a previous gateway process, if any.
/// Only ever unlinks sockets (never a regular file at the path), inside the
/// owner-verified socket dir. A socket that disappears between the stat and
/// the unlink counts as removed: the step's job is a free path, and it is.
#[cfg(unix)]
pub(crate) async fn unlink_stale_socket(address: &str) -> Result<(), String> {
    let Some(path) = address.strip_prefix("ipc://") else {
        return Ok(());
    };
    match tokio::fs::symlink_metadata(path).await {
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(()),
        Err(e) => Err(format!("failed to stat ipc socket path {path}: {e}")),
        Ok(meta) => {
            use std::os::unix::fs::FileTypeExt;
            if !meta.file_type().is_socket() {
                return Err(format!(
                    "ipc socket path {path} exists but is not a socket; refusing to unlink"
                ));
            }
            tracing::info!("Removing stale ipc socket {path} from a previous gateway run");
            match tokio::fs::remove_file(path).await {
                Ok(()) => Ok(()),
                // Gone between the stat and the unlink (a previous bind's
                // teardown task, or a sweep beside this one, took it): the
                // path is free, which is all the bind needs.
                Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(()),
                Err(e) => Err(format!("failed to remove stale ipc socket {path}: {e}")),
            }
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
        // A dropped listener leaves the socket file behind, as a process
        // that died without cleanup does.
        drop(listener);
        assert!(leftover(&address, uid, uid).await);
        assert!(is_leftover_handshake_socket(&address).await);

        // No test can make a file of another owner without privileges, so
        // each owner clause is read as a user who is not the owner.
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
        // A bound-then-dropped listener leaves the socket file behind, exactly
        // like a dead gateway does.
        drop(UnixListener::bind(&sock_path).unwrap());
        assert!(sock_path.exists());
        let addr = format!("ipc://{}", sock_path.display());
        unlink_stale_socket(&addr).await.unwrap();
        assert!(!sock_path.exists(), "stale socket must be removed");

        // Missing file: fine.
        unlink_stale_socket(&addr).await.unwrap();

        // A regular file at the path is not ours to delete.
        std::fs::write(&sock_path, b"not a socket").unwrap();
        let err = unlink_stale_socket(&addr).await.unwrap_err();
        assert!(err.contains("not a socket"), "{err}");
        assert!(sock_path.exists(), "regular file must survive");
    }

    /// The step's job is a free path, so a socket that vanishes between the
    /// stat and the unlink counts as removed. A previous bind's teardown
    /// unlinks its socket files on their own tasks, and a connect retry sweeps
    /// the same paths while those tasks may still be running: the sweep used
    /// to fail the whole connect with NotFound although the path was free.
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
        // A thread creates and unlinks the socket as fast as it can, so the
        // helper's stat keeps finding a socket that its unlink then misses.
        let stop = Arc::new(AtomicBool::new(false));
        let cycles = Arc::new(AtomicU32::new(0));
        let churn = std::thread::spawn({
            let (path, stop, cycles) = (sock_path.clone(), Arc::clone(&stop), Arc::clone(&cycles));
            move || {
                while !stop.load(Ordering::Relaxed) {
                    // Only this thread creates the file, and it is unlinked
                    // (here or by the helper) before the next bind, so the
                    // bind never finds the path taken.
                    drop(UnixListener::bind(&path).expect("bind the churned socket"));
                    let _ = std::fs::remove_file(&path);
                    cycles.fetch_add(1, Ordering::Relaxed);
                }
            }
        });
        let deadline = Instant::now() + Duration::from_secs(10);
        // Yield until the thread first cycles: on a busy machine it may not have run yet.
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

    #[test]
    fn derive_handshake_port_matches_pinned_vectors() {
        // Fixed vectors shared with `_zmq_handshake_port` in
        // bindings/python/src/smg/serve.py — a change on either side breaks the
        // engine/router port agreement, so these must stay in sync.
        assert_eq!(derive_handshake_port("/tmp/smg-zmq/ts0.ipc"), 25152);
        assert_eq!(derive_handshake_port("/tmp/smg-zmq/engine-31000"), 22714);
        // Range invariant: every path maps into 20000..=29999.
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
        // The servicer's own link binds an ipc:// socket for a loopback engine
        // (one per test); any other scheme is still a misconfiguration.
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
        // The engine dials a TCP handshake; a non-tcp override on a registered
        // worker is a config error and must fail loudly rather than bind
        // something no engine can reach.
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
        // TokenSpeed's default dial target — outside the derived band; the
        // override must be bound verbatim while the data plane stays derived.
        let (handshake, input, output) = zmq_socket_addresses(
            "ipc:///tmp/smg-zmq/ts0.ipc",
            Handshake::Tcp("tcp://127.0.0.1:30500"),
        )
        .unwrap();
        assert_eq!(handshake, "tcp://127.0.0.1:30500");
        assert_eq!(input, "ipc:///tmp/smg-zmq/ts0.ipc-in.sock");
        assert_eq!(output, "ipc:///tmp/smg-zmq/ts0.ipc-out.sock");
    }

    /// A `tcp://` worker binds its handshake at its own address and its data
    /// plane on ephemeral ports of the same host, for engines on other hosts.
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

    /// A `tcp://` worker named by hostname keeps the name on its data plane:
    /// the engines resolve it as they resolved the handshake address.
    #[test]
    fn a_tcp_worker_named_by_hostname_keeps_the_name_on_its_data_plane() {
        let (handshake, input, output) =
            zmq_socket_addresses("tcp://node0:31000", Handshake::Derived).unwrap();
        assert_eq!(handshake, "tcp://node0:31000");
        assert_eq!(input, "tcp://node0:0");
        assert_eq!(output, "tcp://node0:0");
    }

    /// The INIT hands the engines the bound addresses, so a wildcard host (no
    /// engine can dial it), a missing port, a bare IPv6 host without brackets
    /// (it cannot be told apart from its port), and a second handshake address
    /// are each refused.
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

    /// A `tcp://` URL with userinfo is refused whatever the userinfo's shape
    /// (one with a colon would otherwise read as the host, one without would
    /// be bound raw), so is a `tcp://` handshake override with one, and no
    /// refusal writes a userinfo as written: the address is shown with it
    /// masked, in every refusal text.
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

    /// A schemeless override that carries `://` later in the string (in its
    /// path, or inside its userinfo) is still masked at its userinfo: the
    /// later separator does not move the split, so the refusal never writes
    /// the secret.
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

    /// A `://` inside a `tcp://` URL's path leaves the mask at the userinfo,
    /// and the URL is refused for the userinfo with the secret masked.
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
}

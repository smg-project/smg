//! One connection of the channel: the TCP connect (each address the host
//! resolves to in turn, under its share of the connect timeout; nodelay and
//! the TCP keep-alive flag set, the idle time the kernel's), the HTTP/2
//! handshake with the channel's profile, and the one task that drives the
//! socket and keeps the connection alive with pings. `connect_io` takes any
//! socket, so TLS streams slot in under it without touching the
//! calls.

use std::{
    fmt,
    future::{poll_fn, Future},
    io,
    pin::pin,
    sync::{
        atomic::{fence, AtomicBool, AtomicU64, Ordering},
        Arc, OnceLock, Weak,
    },
    task::{Context, Poll, Wake, Waker},
    time::Duration,
};

use h2::{
    client::{self, SendRequest},
    Ping, PingPong,
};
use rustls::pki_types::ServerName;
use tokio::{
    io::{AsyncRead, AsyncWrite},
    net::TcpStream,
    time::{sleep, sleep_until, Instant},
};
use tokio_rustls::TlsConnector;
use tonic::codegen::{http::Uri, Bytes};
use tracing::{debug, info, warn};

use super::{keep_alive_timeout_status, BoxError, Shared, TransportNotice};
use crate::RequestDeadline;

pub(super) const ALPN_H2: &[u8] = b"h2";
pub(super) struct TlsDial(pub(super) TlsConnector, pub(super) ServerName<'static>);

/// HTTP/2 keepalive: a ping every 30 seconds, answered within 10. The
/// interval is bounded from below by the engines' gRPC servers, not by how
/// fast a dead peer should be noticed: a grpc-core server answers a ping
/// that arrives within its `min_ping_interval_without_data` (five minutes
/// by default) of the previous one, with no data sent in between, with a
/// strike, and the second strike is a GOAWAY "too_many_pings" that fails
/// every in-flight stream with `UNAVAILABLE`. A ping every second did
/// exactly that whenever a prefill batch left the connection without data
/// for two seconds. A peer that drops its connection still fails its
/// streams at once; one that falls silent is noticed at the keepalive
/// timeout or at the next poll's deadline, whichever comes first, and the
/// gateway's liveness veto turns the failure into exclusion from routing.
///
/// The pings go out on the interval whatever the traffic (hyper's went out
/// after an interval without a read): on a busy connection the engine's
/// data between two pings keeps them off its strike count, and on an idle
/// one the cadence is the same.
pub(super) const KEEPALIVE_INTERVAL: Duration = Duration::from_secs(30);
pub(super) const KEEPALIVE_TIMEOUT: Duration = Duration::from_secs(10);

/// h2 charges every buffered DATA frame under 256 bytes against one per-connection budget; once it
/// is gone the client sends GOAWAY ENHANCE_YOUR_CALM, failing every RPC on the connection.
/// Also bounds `smg_worker::kv_events::FLOW_CONTROL_LAG` (with the default 16 KiB DATA frame).
pub(super) const STREAM_WINDOW: u32 = 256 * 1024;

/// It sizes h2's small-DATA-frame budget, which is half of this window.
pub(super) const CONNECTION_WINDOW: u32 = 512 * 1024 * 1024;

// A stream window of 1-byte DATA frames costs `STREAM_WINDOW * 255` budget units; room for four
// keeps a few stalled streams from tearing down the connection.
const _: () = assert!((STREAM_WINDOW as usize) * 255 * 4 <= (CONNECTION_WINDOW as usize) / 2);

// `open` leaves HTTP/2 max frame size at the 16 KiB protocol default.
const _: () = assert!(STREAM_WINDOW as u64 + 16 * 1024 <= smg_worker::kv_events::FLOW_CONTROL_LAG);

pub(super) const MAX_HEADER_LIST_SIZE: u32 = 16 * 1024;

pub(super) const HEADER_TABLE_SIZE: u32 = 1024;

/// h2 left to itself opens any number of streams before the peer's SETTINGS arrive, and a burst
/// right after a dial could exceed the peer's limit and have streams refused.
pub(super) const INITIAL_MAX_SEND_STREAMS: usize = 100;

#[derive(Clone, Debug)]
pub(super) struct Connection {
    pub(super) requests: SendRequest<Bytes>,
    pub(super) end: Arc<End>,
}

/// How a connection ended, as the calls on it read their failures. h2
/// reports a connection that went away as an I/O error with no frame
/// reason, the same whether the socket failed under the call or this side
/// dropped the connection at the keep-alive timeout; the difference is
/// recorded here.
#[derive(Debug, Default)]
pub(super) struct End {
    keep_alive_timed_out: AtomicBool,
    /// The confirmation epoch: even until a reply confirms the connection, then odd. A failed dial
    /// opens the next even epoch, which a reply to an earlier call cannot confirm.
    pub(super) confirm_gen: AtomicU64,
    pub(super) closed: AtomicBool,
    pub(super) failed_reported: AtomicBool,
    pub(super) peer_addr: OnceLock<std::net::SocketAddr>,
}

impl End {
    pub(super) fn unconfirmed_epoch(&self) -> Option<u64> {
        let epoch = self.confirm_gen.load(Ordering::Acquire);
        (epoch & 1 == 0).then_some(epoch)
    }

    pub(super) fn is_at_epoch(&self, epoch: u64) -> bool {
        self.confirm_gen.load(Ordering::Acquire) == epoch
    }

    /// Confirms the connection if it is still in the even `epoch`.
    pub(super) fn try_confirm(&self, epoch: u64) -> bool {
        epoch & 1 == 0
            && self
                .confirm_gen
                .compare_exchange(epoch, epoch + 1, Ordering::AcqRel, Ordering::Acquire)
                .is_ok()
    }

    pub(super) fn advance_unconfirmed_epoch(&self) {
        self.confirm_gen
            .update(Ordering::AcqRel, Ordering::Acquire, |epoch| {
                (epoch + 2) & !1
            });
    }

    /// The error a call reports for `error`, an h2 fault on this connection.
    /// A fault with a frame reason (a GOAWAY, a stream reset, a protocol
    /// error) is h2's own error, so tonic picks the gRPC code from the
    /// reason. One without a reason is the socket under the call failing: it
    /// reads `transport error` with the I/O detail (the wording tonic's
    /// channel gave it) and keeps the h2 error as its source, for
    /// `is_transport_failure`; when it was this side that ended the
    /// connection, at the keep-alive timeout, it is `UNAVAILABLE`
    /// "keep-alive timed out", the answer tonic gave that case.
    pub(super) fn failure(&self, error: h2::Error) -> BoxError {
        if error.reason().is_some() {
            return Box::new(error);
        }
        if self.keep_alive_timed_out.load(Ordering::Acquire) {
            return Box::new(keep_alive_timeout_status());
        }
        Box::new(TransportError(error))
    }
}

#[derive(Debug)]
pub(super) struct TransportError(pub(super) h2::Error);

impl fmt::Display for TransportError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "transport error: {}", self.0)
    }
}

impl std::error::Error for TransportError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        Some(&self.0)
    }
}

#[derive(Debug)]
pub(super) struct KeepAliveTimeout;

impl fmt::Display for KeepAliveTimeout {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("keep-alive timed out")
    }
}

impl std::error::Error for KeepAliveTimeout {}

#[derive(Debug, Clone)]
pub(super) struct DialFailure {
    with_peer: String,
    without_peer: String,
}

impl DialFailure {
    fn at(peer: &dyn fmt::Display, error: &io::Error) -> io::Error {
        io::Error::new(
            error.kind(),
            Self {
                with_peer: format!("{peer}: {error}"),
                without_peer: error.to_string(),
            },
        )
    }

    fn tls(peer: &str, kind: io::ErrorKind, detail: impl fmt::Display, public: &str) -> io::Error {
        io::Error::new(
            kind,
            Self {
                with_peer: format!("{peer}: TLS: {detail}"),
                without_peer: public.into(),
            },
        )
    }

    fn timed_out(peer: &dyn fmt::Display, within: Duration) -> io::Error {
        io::Error::new(
            io::ErrorKind::TimedOut,
            Self {
                with_peer: format!("no connection to {peer} within {within:?}"),
                without_peer: format!("no connection within {within:?}"),
            },
        )
    }

    fn no_address(host: &str) -> io::Error {
        io::Error::new(
            io::ErrorKind::NotFound,
            Self {
                with_peer: format!("{host} resolves to no address"),
                without_peer: "the host resolves to no address".to_owned(),
            },
        )
    }

    pub(super) fn of<'a>(error: &'a (dyn std::error::Error + 'static)) -> Option<&'a Self> {
        error.downcast_ref::<Self>().or_else(|| {
            error
                .downcast_ref::<io::Error>()
                .and_then(io::Error::get_ref)
                .and_then(|payload| payload.downcast_ref::<Self>())
        })
    }

    pub(super) fn replay_of(error: &(dyn std::error::Error + 'static)) -> Self {
        Self::of(error).cloned().unwrap_or_else(|| {
            let text = error.to_string();
            Self {
                with_peer: text.clone(),
                without_peer: text,
            }
        })
    }

    pub(super) fn without_peer(&self) -> &str {
        &self.without_peer
    }
}

impl fmt::Display for DialFailure {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.with_peer)
    }
}

impl std::error::Error for DialFailure {}

/// Runs `fut` under `d`, never polling once `d` passes (`timeout_at` polls `fut` first).
async fn before<T>(d: RequestDeadline, peer: &str, fut: impl Future<Output = T>) -> io::Result<T> {
    let err = || DialFailure::timed_out(&peer, d.timeout());
    let mut fut = pin!(fut);
    let mut timer = pin!(sleep_until(d.at()));
    poll_fn(|cx| {
        if Instant::now() >= d.at() {
            return Poll::Ready(Err(err()));
        }
        if let Poll::Ready(out) = fut.as_mut().poll(cx) {
            return Poll::Ready(Ok(out));
        }
        if timer.as_mut().poll(cx).is_ready() {
            return Poll::Ready(Err(err()));
        }
        Poll::Pending
    })
    .await
}

/// A connection to `origin`, dialled under `dial_deadline`: the TCP
/// connect, the handshake, the connection's task started.
pub(super) async fn connect(
    origin: &Uri,
    dial_deadline: RequestDeadline,
    tls: Option<&TlsDial>,
    pin: Option<std::net::SocketAddr>,
    owner: Option<Weak<Shared>>,
) -> Result<Connection, BoxError> {
    // `Uri::host()` keeps an IPv6 literal's brackets ("[::1]"); the resolver
    // takes the address inside them (the request's `:authority` keeps the
    // brackets, as the origin wrote them).
    let host = origin
        .host()
        .unwrap_or_default()
        .trim_start_matches('[')
        .trim_end_matches(']');
    let port = super::port_of(origin);
    let peer = super::peer_of(origin);
    let dial = connect_tcp(host, port, pin, dial_deadline);
    let socket = before(dial_deadline, &peer, dial).await??;
    let peer_addr = socket.peer_addr().ok();
    let set_peer = |conn: &Connection| {
        if let Some(addr) = peer_addr {
            let _ = conn.end.peer_addr.set(addr);
        }
    };
    if let Some(TlsDial(connector, server_name)) = tls {
        return Box::pin(async {
            let hand = connector.connect(server_name.clone(), socket);
            let stream = before(dial_deadline, &peer, hand)
                .await?
                .map_err(|e| DialFailure::tls(&peer, e.kind(), e, "TLS handshake failed"))?;
            if stream.get_ref().1.alpn_protocol() != Some(ALPN_H2) {
                let err = io::Error::new(io::ErrorKind::InvalidData, "TLS agreed on no ALPN h2");
                return Err(DialFailure::at(&peer, &err).into());
            }
            connect_io(stream, peer, dial_deadline, true, owner)
                .await
                .inspect(set_peer)
        })
        .await;
    }
    connect_io(socket, peer, dial_deadline, false, owner)
        .await
        .inspect(set_peer)
}

async fn connect_tcp(
    host: &str,
    port: u16,
    pin: Option<std::net::SocketAddr>,
    deadline: RequestDeadline,
) -> io::Result<TcpStream> {
    // The keep-alive idle time stays the kernel's: setting it needs socket2, kept out of this
    // crate.
    fn socket_for(address: std::net::SocketAddr) -> io::Result<tokio::net::TcpSocket> {
        let socket = if address.is_ipv4() {
            tokio::net::TcpSocket::new_v4()?
        } else {
            tokio::net::TcpSocket::new_v6()?
        };
        socket.set_keepalive(true)?;
        socket.set_nodelay(true)?;
        Ok(socket)
    }
    let addresses = match pin {
        Some(addr) => vec![addr],
        None => lookup_host(host, port).await?,
    };
    connect_addrs(host, addresses, deadline, |a| async move {
        socket_for(a)?.connect(a).await
    })
    .await
}

async fn lookup_host(host: &str, port: u16) -> io::Result<Vec<std::net::SocketAddr>> {
    #[cfg(test)]
    if let Some(addrs) = test_hosts::lookup(host) {
        return Ok(addrs);
    }
    Ok(tokio::net::lookup_host((host, port))
        .await
        .map_err(|e| DialFailure::at(&format_args!("{host}:{port}"), &e))?
        .collect())
}

pub(super) async fn connect_addrs<Fut: Future<Output = io::Result<T>>, T>(
    host: &str,
    addresses: Vec<std::net::SocketAddr>,
    dial_deadline: RequestDeadline,
    mut dial: impl FnMut(std::net::SocketAddr) -> Fut,
) -> io::Result<T> {
    let (total, mut last) = (addresses.len(), DialFailure::no_address(host));
    for (idx, address) in addresses.into_iter().enumerate() {
        let rem = dial_deadline.at().saturating_duration_since(Instant::now());
        if rem.is_zero() {
            return Err(if last.kind() == io::ErrorKind::TimedOut {
                last
            } else {
                DialFailure::timed_out(&host, dial_deadline.timeout())
            });
        }
        let left = u32::try_from(total - idx).unwrap_or(u32::MAX).max(1);
        let each = (rem / left).max(Duration::from_nanos(1));
        match tokio::time::timeout(each, dial(address)).await {
            Ok(Ok(socket)) => return Ok(socket),
            Ok(Err(e)) => last = DialFailure::at(&address, &e),
            Err(_) => last = DialFailure::timed_out(&address, dial_deadline.timeout()),
        }
    }
    Err(last)
}

/// `io` as a connection of the channel's profile: the handshake, then one
/// task for the connection's socket and keep-alive pings, for as long as it
/// lives. Generic over the socket: plaintext TCP and TLS streams enter here.
pub(super) async fn connect_io<IO>(
    io: IO,
    peer: String,
    dial_deadline: RequestDeadline,
    verify_peer: bool,
    owner: Option<Weak<Shared>>,
) -> Result<Connection, BoxError>
where
    IO: AsyncRead + AsyncWrite + Unpin + Send + 'static,
{
    let deadline = dial_deadline.at();
    let hand = open(io, STREAM_WINDOW, CONNECTION_WINDOW);
    let (requests, mut driver) = before(dial_deadline, &peer, hand).await??;
    let mut pings = driver
        .ping_pong()
        .ok_or("the connection handed out no ping handle")?;
    if verify_peer {
        let res = match pings.send_ping(Ping::opaque()) {
            Err(e) => Err(e.to_string()),
            Ok(()) => tokio::select! {
                r = &mut driver => Err(format!("peer closed before answering: {r:?}")),
                p = poll_fn(|cx| pings.poll_pong(cx)) => p.map(drop).map_err(|e| e.to_string()),
                () = sleep_until(deadline) => {
                    let err = io::Error::new(io::ErrorKind::TimedOut, "HTTP/2 ping timed out");
                    return Err(DialFailure::at(&peer, &err).into());
                }
            },
        };
        if let Err(w) = res {
            let k = io::ErrorKind::ConnectionAborted;
            return Err(DialFailure::tls(&peer, k, w, "TLS verification failed").into());
        }
    }
    let end = Arc::new(End::default());
    let ended = Arc::clone(&end);
    #[expect(
        clippy::disallowed_methods,
        reason = "the connection's task lives as long as the connection, not as long as a request"
    )]
    tokio::spawn(async move {
        match drive(driver, pings, KEEPALIVE_INTERVAL, KEEPALIVE_TIMEOUT, &ended).await {
            Ok(()) => debug!("the connection to {peer} closed"),
            Err(e) if ended.keep_alive_timed_out.load(Ordering::Acquire) => {
                warn!("the connection to {peer} was dropped: {e}");
            }
            Err(e) => info!("the connection to {peer} ended: {e}"),
        }
        ended.closed.store(true, Ordering::Release);
        fence(Ordering::SeqCst);
        if let Some(shared) = owner.and_then(|w| w.upgrade()) {
            shared.notify(TransportNotice::ConnectionFailed(&ended));
        }
    });
    Ok(Connection { requests, end })
}

#[cfg(feature = "test-util")]
pub(super) async fn connect_with<F, Fut, IO>(
    connector: &F,
    peer: &str,
    dial_deadline: RequestDeadline,
    owner: Option<Weak<Shared>>,
) -> Result<Connection, BoxError>
where
    F: Fn() -> Fut + Sync,
    Fut: Future<Output = io::Result<IO>> + Send,
    IO: AsyncRead + AsyncWrite + Unpin + Send + 'static,
{
    let io = before(dial_deadline, peer, async { connector().await })
        .await?
        .map_err(|e| DialFailure::at(&peer, &e))?;
    connect_io(io, peer.to_owned(), dial_deadline, false, owner).await
}

/// The HTTP/2 handshake over `io` with the given receive windows and the
/// channel's bounds; the connection future still has to be driven.
pub(super) async fn open<IO>(
    io: IO,
    stream_window: u32,
    connection_window: u32,
) -> Result<(SendRequest<Bytes>, client::Connection<IO, Bytes>), h2::Error>
where
    IO: AsyncRead + AsyncWrite + Unpin,
{
    client::Builder::new()
        .initial_window_size(stream_window)
        .initial_connection_window_size(connection_window)
        .max_header_list_size(MAX_HEADER_LIST_SIZE)
        .header_table_size(HEADER_TABLE_SIZE)
        .initial_max_send_streams(INITIAL_MAX_SEND_STREAMS)
        .enable_push(false)
        .handshake(io)
        .await
}

#[cfg(test)]
thread_local! {
    pub(super) static CLOCK_POLLS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

struct ClockWaker {
    woke: AtomicBool,
    task: Waker,
}

impl ClockWaker {
    /// The load keeps a locked write off the polls that do not ask.
    fn takes_wake(&self) -> bool {
        self.woke.load(Ordering::Acquire) && self.woke.swap(false, Ordering::AcqRel)
    }
}

impl Wake for ClockWaker {
    fn wake(self: Arc<Self>) {
        self.woke.store(true, Ordering::Release);
        self.task.wake_by_ref();
    }
}

#[cfg(test)]
pub(super) fn spent_clock_waker(task: Waker) -> (Waker, impl Fn() -> bool + Send + Sync) {
    let clock = Arc::new(ClockWaker {
        woke: AtomicBool::new(false),
        task,
    });
    let asked = Arc::clone(&clock);
    (Waker::from(clock), move || asked.takes_wake())
}

pub(super) async fn drive<IO>(
    connection: client::Connection<IO, Bytes>,
    mut pings: PingPong,
    interval: Duration,
    timeout: Duration,
    end: &End,
) -> Result<(), BoxError>
where
    IO: AsyncRead + AsyncWrite + Unpin,
{
    let mut connection = pin!(connection);
    let mut clock = pin!(sleep(interval));
    loop {
        // A timer takes its waker again at every poll, so the clock is asked under its own waker
        // and again only once that waker was woken.
        let mut armed: Option<Arc<ClockWaker>> = None;
        let ended = poll_fn(|cx| {
            if armed
                .as_ref()
                .is_some_and(|waker| !waker.task.will_wake(cx.waker()))
            {
                armed = None;
            }
            let clock_waker = armed.get_or_insert_with(|| {
                Arc::new(ClockWaker {
                    woke: AtomicBool::new(true),
                    task: cx.waker().clone(),
                })
            });
            if clock_waker.takes_wake() {
                #[cfg(test)]
                CLOCK_POLLS.with(|polls| polls.set(polls.get() + 1));
                let waker = Waker::from(Arc::clone(clock_waker));
                if clock
                    .as_mut()
                    .poll(&mut Context::from_waker(&waker))
                    .is_ready()
                {
                    return Poll::Ready(None);
                }
            }
            connection.as_mut().poll(cx).map(Some)
        })
        .await;
        if let Some(ended) = ended {
            return ended.map_err(Into::into);
        }
        pings.send_ping(Ping::opaque())?;
        clock.as_mut().reset(Instant::now() + timeout);
        tokio::select! {
            ended = &mut connection => return ended.map_err(Into::into),
            pong = poll_fn(|cx| pings.poll_pong(cx)) => { pong?; }
            () = &mut clock => {
                end.keep_alive_timed_out.store(true, Ordering::Release);
                return Err(format!("no pong within {timeout:?}").into());
            }
        }
        clock.as_mut().reset(Instant::now() + interval);
    }
}

#[cfg(test)]
pub(super) mod test_hosts {
    use std::{
        collections::HashMap,
        net::SocketAddr,
        sync::{LazyLock, Mutex, PoisonError},
    };

    static HOSTS: LazyLock<Mutex<HashMap<String, Vec<SocketAddr>>>> =
        LazyLock::new(Default::default);

    pub(crate) struct HostOverride(String);

    impl HostOverride {
        pub(crate) fn bind(host: impl Into<String>, addrs: Vec<SocketAddr>) -> Self {
            let host = host.into();
            HOSTS
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .insert(host.clone(), addrs);
            Self(host)
        }

        pub(crate) fn set(&self, addrs: Vec<SocketAddr>) {
            HOSTS
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .insert(self.0.clone(), addrs);
        }
    }

    impl Drop for HostOverride {
        fn drop(&mut self) {
            HOSTS
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .remove(&self.0);
        }
    }

    pub(super) fn lookup(host: &str) -> Option<Vec<SocketAddr>> {
        HOSTS
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .get(host)
            .cloned()
    }
}

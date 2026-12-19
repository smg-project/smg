//! One connection of the channel: the TCP connect (each address the host
//! resolves to in turn, under its share of the connect timeout; nodelay and
//! the TCP keep-alive flag set, the idle time the kernel's), the HTTP/2
//! handshake with the channel's profile, and the one task that drives the
//! socket and keeps the connection alive with pings. An `https://` origin
//! gets a TLS handshake between the two, under the same connect timeout, and
//! its connection is closed by this side when its peer no longer passes the
//! rules it was dialled under. `connect_io` takes any socket, so the calls
//! do not know which they ride.

use std::{
    fmt,
    future::{poll_fn, Future},
    io,
    pin::pin,
    sync::{
        atomic::{AtomicBool, Ordering},
        Arc, OnceLock,
    },
    task::{Context, Poll, Wake, Waker},
    time::Duration,
};

use h2::{
    client::{self, SendRequest},
    Ping, PingPong,
};
use smg_peer_tls::{refusal_of, Connector, Live, Peer, Refusal, Standing};
use tokio::{
    io::{AsyncRead, AsyncWrite},
    net::TcpStream,
    time::{sleep, Instant},
};
use tonic::codegen::{http::Uri, Bytes};
use tracing::{debug, info, warn};

use super::{keep_alive_timeout_status, peer_refused_status, BoxError, ALPN_H2};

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

/// HTTP/2 receive window per stream (one in-flight RPC).
///
/// These windows only govern what the worker sends back; requests flow under
/// the worker's own settings. The stream window caps how much of a response h2
/// buffers while SMG is not reading it, e.g. while a slow SSE client keeps the
/// bounded body channel full. Beyond that, flow control pauses the worker.
///
/// h2 charges every buffered DATA frame under 256 bytes against a single
/// budget per *connection*, and a streamed token chunk is a few dozen bytes.
/// Once the budget is gone the client sends
/// `GOAWAY ENHANCE_YOUR_CALM too_many_data_frames`, failing every RPC on the
/// connection. A 16 MiB stream window let one unread high-rate stream (an
/// `n=128` request behind a slow client) do that in about 90 seconds.
pub(super) const STREAM_WINDOW: u32 = 256 * 1024;

/// HTTP/2 receive window per connection.
///
/// Every stream is already capped at [`STREAM_WINDOW`], so this does not bound
/// memory in practice. It sizes h2's small-DATA-frame budget, which is half of
/// this window.
pub(super) const CONNECTION_WINDOW: u32 = 512 * 1024 * 1024;

// A stream window packed with 1-byte DATA frames costs `STREAM_WINDOW * 255`
// budget units. Require room for four of them, so a few stalled streams
// cannot tear down the connection they share.
const _: () = assert!((STREAM_WINDOW as usize) * 255 * 4 <= (CONNECTION_WINDOW as usize) / 2);

/// The largest header block the connection takes from the peer, advertised
/// in its SETTINGS and enforced on receipt. hyper advertised and enforced
/// the same; h2 left to itself advertises nothing and decodes up to 16 MiB.
pub(super) const MAX_HEADER_LIST_SIZE: u32 = 16 * 1024;

/// The header table the connection advertises in its SETTINGS: how much of
/// the peer's response headers its encoder may keep indexed, held for as
/// long as the connection lives. A peer that dates its responses fills the
/// protocol's 4,096 with dates; 1,024 holds a response's two constant
/// headers and 14 dates. The cost is on the wire: h2's encoder indexes no
/// entry over three quarters of the table (768 bytes), so a long
/// `grpc-message` is sent in full on every identical error.
pub(super) const HEADER_TABLE_SIZE: u32 = 1024;

/// How many streams the connection opens before the peer's SETTINGS have
/// arrived. hyper's bound; h2 left to itself opens any number, and a burst
/// of calls right after a dial could run past the peer's limit and have its
/// streams refused.
pub(super) const INITIAL_MAX_SEND_STREAMS: usize = 100;

/// A connection as the calls hold it: the stream opener, and the record of
/// how the connection ended, for the calls that fail with it.
#[derive(Clone, Debug)]
pub(super) struct Connection {
    pub(super) requests: SendRequest<Bytes>,
    pub(super) end: Arc<End>,
}

impl Connection {
    /// Why this side refuses the connection's peer, once it does: the
    /// rules changed under the connection. The reload that refused the peer
    /// wrote the answer before it returned, so no call that asks after it
    /// starts on the connection, whether or not the connection's task has
    /// dropped it yet.
    pub(super) fn refused(&self) -> Option<Refusal> {
        self.end.standing.as_ref().and_then(Standing::refusal)
    }

    /// Whether the connection takes no new call: this side refuses its
    /// peer, or the connection is retired. A retired one was opened with a
    /// certificate that ran out of date, or that this side has replaced
    /// with another. It serves the calls it has to their end, and a new
    /// call dials: the handshake of that dial shows the certificates the
    /// two sides hold now.
    pub(super) fn retired(&self) -> bool {
        self.end.standing.as_ref().is_some_and(Standing::is_retired)
    }

    /// Whether the connection is retired for this side's own new
    /// certificate and for nothing else
    /// ([`Standing::is_retired_for_renewal_alone`]): its peer passes still,
    /// and serves it until the certificate it was opened with runs out.
    /// From that moment the answer is `false`.
    pub(super) fn retired_for_renewal_alone(&self) -> bool {
        self.end
            .standing
            .as_ref()
            .is_some_and(Standing::is_retired_for_renewal_alone)
    }
}

/// How a connection ended, as the calls on it read their failures. h2
/// reports a connection that went away as an I/O error with no frame
/// reason, the same whether the socket failed under the call or this side
/// dropped the connection, at the keep-alive timeout or for a peer that no
/// longer passes its rules; the difference is recorded here.
#[derive(Debug, Default)]
pub(super) struct End {
    keep_alive_timed_out: AtomicBool,
    /// Why this side closed the connection for its peer, once it has.
    refused: OnceLock<Refusal>,
    /// The peer as its certificate names it, on a connection under TLS.
    pub(super) peer: Option<Arc<Peer>>,
    /// Whether that peer still passes the rules, as their last reload left
    /// it: read by the calls, ahead of the connection's task.
    standing: Option<Standing>,
}

impl End {
    /// Why this side closed the connection for its peer, when it has.
    pub(super) fn refused(&self) -> Option<Refusal> {
        self.refused.get().copied()
    }

    /// The error a call reports for `error`, an h2 fault on this connection.
    /// A fault with a frame reason (a GOAWAY, a stream reset, a protocol
    /// error) is h2's own error, so tonic picks the gRPC code from the
    /// reason. One without a reason is the socket under the call failing: it
    /// reads `transport error` with the I/O detail (the wording tonic's
    /// channel gave it) and keeps the h2 error as its source, for
    /// `is_transport_failure`; when it was this side that ended the
    /// connection, at the keep-alive timeout, it is `UNAVAILABLE`
    /// "keep-alive timed out", the answer tonic gave that case; when this
    /// side closed it for its peer, `UNAVAILABLE` with the reason
    /// ([`super::peer_refusal`] reads it).
    pub(super) fn failure(&self, error: h2::Error) -> BoxError {
        if error.reason().is_some() {
            return Box::new(error);
        }
        if let Some(refusal) = self.refused() {
            return Box::new(peer_refused_status(refusal));
        }
        if self.keep_alive_timed_out.load(Ordering::Acquire) {
            return Box::new(keep_alive_timeout_status());
        }
        Box::new(TransportError(error))
    }
}

/// The socket under a call failing, in tonic's words, the h2 error behind it.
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

/// The keep-alive timeout of a connection this side dropped: the peer
/// answered no ping. It is the source of the status each call on that
/// connection ends with, which tells that status from an `UNAVAILABLE` the
/// worker answered ([`super::is_keep_alive_timeout`]).
#[derive(Debug)]
pub(super) struct KeepAliveTimeout;

impl fmt::Display for KeepAliveTimeout {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("keep-alive timed out")
    }
}

impl std::error::Error for KeepAliveTimeout {}

/// A dial's failure with the peer it came from. Its text names the peer: the
/// log line of a failed call on a gateway with many workers says which one
/// refused. [`DialFailure::without_peer`] is the same failure for a reader
/// that is not to learn the address, an answer to a client.
#[derive(Debug, Clone)]
pub(super) struct DialFailure {
    with_peer: String,
    without_peer: String,
    /// The reason, when the dial failed because this side refused the peer
    /// at the TLS handshake.
    refusal: Option<Refusal>,
}

impl DialFailure {
    /// `error` met on the way to `peer`.
    fn at(peer: &dyn fmt::Display, error: &io::Error) -> io::Error {
        io::Error::new(
            error.kind(),
            Self {
                with_peer: format!("{peer}: {error}"),
                without_peer: error.to_string(),
                refusal: None,
            },
        )
    }

    /// The TLS handshake with `peer` failed with `error`. This side's
    /// refusal of the peer reads by its reason; any other failure (the
    /// peer's alert, a socket that closed) in the handshake's own words.
    fn handshake(peer: &dyn fmt::Display, error: &io::Error) -> io::Error {
        let refusal = refusal_of(error);
        let without_peer = match refusal {
            Some(refusal) => refusal.to_string(),
            None => format!("the TLS handshake failed: {error}"),
        };
        io::Error::new(
            error.kind(),
            Self {
                with_peer: format!("{peer}: {without_peer}"),
                without_peer,
                refusal,
            },
        )
    }

    /// The certificate of `peer` passes the rules and names `model`, which
    /// is none of the models the channel is bound to
    /// ([`Channel::bind_models`](super::Channel::bind_models)): the name is
    /// another worker's.
    pub(super) fn other_model(peer: &dyn fmt::Display, model: &str) -> io::Error {
        let refusal = Refusal::WrongName;
        let without_peer =
            format!("{refusal}: its certificate names the model {model:?}, not this worker's");
        io::Error::new(
            io::ErrorKind::InvalidData,
            Self {
                with_peer: format!("{peer}: {without_peer}"),
                without_peer,
                refusal: Some(refusal),
            },
        )
    }

    /// The handshake with `peer` passed, and the rules refuse it by the end
    /// of the dial: they changed in between. The failure reads as the
    /// handshake's own refusal does.
    fn refused(peer: &dyn fmt::Display, refusal: Refusal) -> io::Error {
        let without_peer = refusal.to_string();
        io::Error::new(
            io::ErrorKind::ConnectionAborted,
            Self {
                with_peer: format!("{peer}: {without_peer}"),
                without_peer,
                refusal: Some(refusal),
            },
        )
    }

    /// No connection to `peer` within `within`.
    fn timed_out(peer: &dyn fmt::Display, within: Duration) -> io::Error {
        io::Error::new(
            io::ErrorKind::TimedOut,
            Self {
                with_peer: format!("no connection to {peer} within {within:?}"),
                without_peer: format!("no connection within {within:?}"),
                refusal: None,
            },
        )
    }

    /// `peer` took the connection and did not answer this side's first
    /// ping on it: `why`.
    fn unanswered(peer: &dyn fmt::Display, why: &str) -> io::Error {
        io::Error::new(
            io::ErrorKind::ConnectionAborted,
            Self {
                with_peer: format!("{peer}: {why}"),
                without_peer: why.to_owned(),
                refusal: None,
            },
        )
    }

    /// `host` resolves, to no address.
    fn no_address(host: &str) -> io::Error {
        io::Error::new(
            io::ErrorKind::NotFound,
            Self {
                with_peer: format!("{host} resolves to no address"),
                without_peer: "the host resolves to no address".to_owned(),
                refusal: None,
            },
        )
    }

    /// The dial's failure `error` is, or carries as an I/O error's payload.
    pub(super) fn of<'a>(error: &'a (dyn std::error::Error + 'static)) -> Option<&'a Self> {
        error.downcast_ref::<Self>().or_else(|| {
            error
                .downcast_ref::<io::Error>()
                .and_then(io::Error::get_ref)
                .and_then(|payload| payload.downcast_ref::<Self>())
        })
    }

    /// A failed dial's error as the callers that queued behind the dial get
    /// it again: the dial's own failure when it is one, the peer kept apart
    /// from its words; any other failure (the handshake's) by its text, which
    /// names no peer.
    pub(super) fn replay_of(error: &(dyn std::error::Error + 'static)) -> Self {
        Self::of(error).cloned().unwrap_or_else(|| {
            let text = error.to_string();
            Self {
                with_peer: text.clone(),
                without_peer: text,
                refusal: None,
            }
        })
    }

    /// The failure as the dial worded it, less the peer's address.
    pub(super) fn without_peer(&self) -> &str {
        &self.without_peer
    }

    /// Why this side refused the peer, when that is what failed the dial.
    pub(super) fn refusal(&self) -> Option<Refusal> {
        self.refusal
    }
}

impl fmt::Display for DialFailure {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.with_peer)
    }
}

impl std::error::Error for DialFailure {}

/// A connection to `origin`, dialled under `connect_timeout`: the TCP
/// connect, with `tls` the TLS handshake under the same timeout (it waits
/// for the peer, so a peer that takes the connection and says nothing costs
/// the timeout and no more), the HTTP/2 handshake, the connection's task
/// started.
///
/// With `answered`, a connection under TLS is one the peer answered a ping
/// on, under the same timeout again ([`answered`]): the dial fails for a
/// peer that ended the connection at its own handshake.
pub(super) async fn connect(
    origin: &Uri,
    connect_timeout: Duration,
    tls: Option<&Connector>,
    answered: bool,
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
    let Some(tls) = tls else {
        let socket =
            tokio::time::timeout(connect_timeout, connect_tcp(host, port, connect_timeout))
                .await
                .map_err(|_| DialFailure::timed_out(&peer, connect_timeout))??;
        return connect_io(socket, peer, None, None).await;
    };
    let (stream, live) = tokio::time::timeout(connect_timeout, async {
        let socket = connect_tcp(host, port, connect_timeout).await?;
        tls.connect(socket)
            .await
            .map_err(|e| DialFailure::handshake(&peer, &e))
    })
    .await
    .map_err(|_| DialFailure::timed_out(&peer, connect_timeout))??;
    if stream.get_ref().1.alpn_protocol() != Some(ALPN_H2) {
        let no_h2 = io::Error::new(
            io::ErrorKind::InvalidData,
            "the TLS handshake agreed on no HTTP/2 (ALPN h2)",
        );
        return Err(DialFailure::at(&peer, &no_h2).into());
    }
    connect_io(
        stream,
        peer,
        Some(live),
        answered.then_some(connect_timeout),
    )
    .await
}

/// One ping on a connection just opened, answered within `within`: the
/// proof that the peer took the connection. `Err` says why there was none.
///
/// In TLS 1.3 the dialling side's handshake is over before the peer has
/// read this side's certificate. A peer that refuses the certificate ends
/// the connection then, and this side learns of it under its first call.
/// A pong comes only from a peer whose own handshake passed.
async fn answered<IO>(
    connection: &mut client::Connection<IO, Bytes>,
    pings: &mut PingPong,
    within: Duration,
) -> Result<(), String>
where
    IO: AsyncRead + AsyncWrite + Unpin,
{
    pings
        .send_ping(Ping::opaque())
        .map_err(|error| error.to_string())?;
    tokio::select! {
        ended = connection => Err(match ended {
            Ok(()) => "the peer closed the connection before it answered".to_owned(),
            Err(error) => format!("the peer ended the connection before it answered: {error}"),
        }),
        pong = poll_fn(|cx| pings.poll_pong(cx)) => {
            pong.map(drop).map_err(|error| error.to_string())
        }
        () = sleep(within) => Err(format!("the peer answered nothing within {within:?}")),
    }
}

/// The TCP connection to `host:port` within `within`: each address the host
/// resolves to in turn, under an equal share of the time, so one that
/// black-holes does not spend it all (the connector before this one split
/// the time the same way; its 300 ms race between the address families is
/// left out: a worker's endpoint is one address). The socket gets nodelay
/// and the TCP keep-alive flag (the idle time is the kernel's); an address
/// whose socket the host cannot give (a family it lacks) is skipped for the
/// next, as one that refuses the connection is. The error kept for the
/// caller names the address it came from, as the timeout's does: a gateway
/// with many workers logs which one refused.
async fn connect_tcp(host: &str, port: u16, within: Duration) -> io::Result<TcpStream> {
    // A socket of the address's family with the keep-alive flag alone (the
    // idle time stays the kernel's: setting it needs socket2, kept out of
    // this crate) and nodelay.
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
    let addresses: Vec<std::net::SocketAddr> = tokio::net::lookup_host((host, port))
        .await
        .map_err(|e| DialFailure::at(&format_args!("{host}:{port}"), &e))?
        .collect();
    let each = within / u32::try_from(addresses.len()).unwrap_or(u32::MAX).max(1);
    let mut last = DialFailure::no_address(host);
    for address in addresses {
        // No socket for this address (a family the host lacks) is this
        // address's failure, as a refused connection is: the next is tried.
        let socket = match socket_for(address) {
            Ok(socket) => socket,
            Err(e) => {
                last = DialFailure::at(&address, &e);
                continue;
            }
        };
        match tokio::time::timeout(each, socket.connect(address)).await {
            Ok(Ok(socket)) => return Ok(socket),
            Ok(Err(e)) => last = DialFailure::at(&address, &e),
            Err(_) => last = DialFailure::timed_out(&address, each),
        }
    }
    Err(last)
}

/// `io` as a connection of the channel's profile: the handshake, then one
/// task for the connection's socket and keep-alive pings, for as long as it
/// lives. Generic over the socket: a plain one, or a TLS stream with `live`,
/// its place on the list of connections that are checked again when the
/// rules change. The task holds `live`, so the connection leaves the list
/// when it ends.
///
/// With `answer_within`, the peer has that long to answer one ping before
/// the connection is handed out ([`answered`]), and the connect fails
/// where it does not.
///
/// The handshake judged the peer, and the rules may change before the
/// connection is handed out: the wait for the ping alone may last the
/// connect timeout. Nothing watches the connection until its task does. So
/// a peer the rules refuse by then fails the connect with that refusal, as
/// its handshake would have, whatever the wait ended with.
pub(super) async fn connect_io<IO>(
    io: IO,
    peer: String,
    live: Option<Live>,
    answer_within: Option<Duration>,
) -> Result<Connection, BoxError>
where
    IO: AsyncRead + AsyncWrite + Unpin + Send + 'static,
{
    let (requests, mut driver) = open(io, STREAM_WINDOW, CONNECTION_WINDOW).await?;
    let mut pings = driver
        .ping_pong()
        .ok_or("the connection handed out no ping handle")?;
    let answer = match answer_within {
        Some(within) => answered(&mut driver, &mut pings, within).await,
        None => Ok(()),
    };
    if let Some(refusal) = live.as_ref().and_then(Live::refusal) {
        return Err(DialFailure::refused(&peer, refusal).into());
    }
    answer.map_err(|why| DialFailure::unanswered(&peer, &why))?;
    let end = Arc::new(End {
        peer: live.as_ref().map(|live| Arc::new(live.peer().clone())),
        standing: live.as_ref().map(Live::standing),
        ..End::default()
    });
    let ended = Arc::clone(&end);
    #[expect(
        clippy::disallowed_methods,
        reason = "the connection's task lives as long as the connection, not as long as a request"
    )]
    tokio::spawn(async move {
        let driven = drive(driver, pings, KEEPALIVE_INTERVAL, KEEPALIVE_TIMEOUT, &ended);
        match until_refused(driven, live.as_ref(), &ended).await {
            Ok(()) => debug!("the connection to {peer} closed"),
            Err(e)
                if ended.keep_alive_timed_out.load(Ordering::Acquire)
                    || ended.refused().is_some() =>
            {
                warn!("the connection to {peer} was dropped: {e}");
            }
            Err(e) => info!("the connection to {peer} ended: {e}"),
        }
    });
    Ok(Connection { requests, end })
}

/// `driven`, a connection's task, to its end, or to the moment the peer of
/// `live` no longer passes the rules: a new deny list holds its serial, a
/// new allow list does not, the files stopped reading, or its certificate
/// ran out of date and the connection outlived the time its calls had to
/// finish. The connection is dropped then, which closes its socket and
/// fails its calls, and `end` holds the reason first, so each of those
/// calls reads it.
pub(super) async fn until_refused(
    driven: impl Future<Output = Result<(), BoxError>>,
    live: Option<&Live>,
    end: &End,
) -> Result<(), BoxError> {
    let Some(live) = live else {
        return driven.await;
    };
    let mut driven = pin!(driven);
    let refused = async {
        let refusal = live.refused().await;
        // The first reason stays: a connection is refused once.
        let _ = end.refused.set(refusal);
        refusal
    };
    tokio::select! {
        ended = &mut driven => ended,
        refusal = refused => Err(Box::new(refusal)),
    }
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
    /// How often the connection tasks of this thread asked their clock.
    pub(super) static CLOCK_POLLS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// The waker a connection's keep-alive clock is asked under: it notes that
/// the clock woke it, then wakes the connection's task.
struct ClockWaker {
    woke: AtomicBool,
    task: Waker,
}

impl ClockWaker {
    /// Whether the clock is to be asked: at first, then once behind every
    /// wake. The load keeps a locked write off the polls that do not ask.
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

/// A clock waker over `task` whose first ask is spent, and the question its
/// connection puts to it: whether the clock is to be asked.
#[cfg(test)]
pub(super) fn spent_clock_waker(task: Waker) -> (Waker, impl Fn() -> bool + Send + Sync) {
    let clock = Arc::new(ClockWaker {
        woke: AtomicBool::new(false),
        task,
    });
    let asked = Arc::clone(&clock);
    (Waker::from(clock), move || asked.takes_wake())
}

/// Drives one connection to its end: the socket future, with a ping every
/// `interval` and the connection dropped when its pong is `timeout` late,
/// which `end` records first. Dropping it fails the connection's streams
/// with the broken pipe h2 reports for a connection that went away, and the
/// next call re-dials.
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
        // A timer takes its waker again at every poll, and this task is
        // polled once a frame of every stream. The clock is asked under a
        // waker of its own, and again only once that waker was woken: by
        // the timer when it fires, or by a poll the runtime turned away.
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

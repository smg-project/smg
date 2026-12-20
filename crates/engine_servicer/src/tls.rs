//! The gRPC listener under TLS, and what each client may call. With
//! [`ServicerConfig::tls`](crate::ServicerConfig::tls) set, the listener serves only clients whose
//! certificate passes the peer rules of `smg-peer-tls` and whose URI name is the name of a
//! [`CallerRule`]. A call outside that rule's list is answered `PERMISSION_DENIED` before any
//! handler runs. The `/metrics` listener is plain either way.

use std::{
    collections::HashSet,
    io,
    net::SocketAddr,
    pin::Pin,
    sync::Arc,
    task::{Context, Poll},
    time::Duration,
};

use futures::{
    future::{self, Either, Ready},
    Stream, StreamExt,
};
use smg_grpc_client::ALPN_H2;
use smg_peer_tls::{
    refusal_of, Acceptor, Guarded, Live, NameRule, Names, PeerTlsFiles, PeerTrust, Standing, Watch,
};
use tokio::{
    io::{AsyncRead, AsyncWrite, ReadBuf},
    net::{TcpListener, TcpStream},
    time::timeout,
};
use tokio_rustls::server::TlsStream;
use tokio_stream::wrappers::TcpListenerStream;
use tonic::{
    codegen::{http, Service},
    transport::server::Connected,
    Status,
};
use tower_layer::Layer;
use tracing::{debug, warn};

use crate::{servicer::set_nodelay, ServicerError};

pub const DEFAULT_HANDSHAKE_TIMEOUT: Duration = Duration::from_secs(10);

pub const DEFAULT_MAX_HANDSHAKES: usize = 256;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CallerRule {
    /// The URI name of the clients' certificates: an exact name, every name with a start
    /// (`spiffe://cluster/*`), or a pattern with `{model}`. A client's rule is the first whose name
    /// its certificate passes.
    pub name: String,
    /// Each by its full name as the wire carries it: `/vllm.grpc.engine.VllmEngine/Generate`. With
    /// an empty list the clients connect and may call nothing.
    pub methods: Vec<String>,
}

impl CallerRule {
    pub fn new<M: Into<String>>(
        name: impl Into<String>,
        methods: impl IntoIterator<Item = M>,
    ) -> Self {
        Self {
            name: name.into(),
            methods: methods.into_iter().map(Into::into).collect(),
        }
    }
}

#[derive(Debug, Clone)]
pub struct ServicerTls {
    pub files: PeerTlsFiles,
    /// A client whose name passes none of the rules is refused at the handshake.
    pub callers: Vec<CallerRule>,
    pub handshake_timeout: Duration,
    /// A connection past that count waits in the listener's queue.
    pub max_handshakes: usize,
}

type Rules = Vec<(NameRule, Arc<HashSet<String>>)>;

impl ServicerTls {
    pub fn new(files: PeerTlsFiles, callers: Vec<CallerRule>) -> Self {
        Self {
            files,
            callers,
            handshake_timeout: DEFAULT_HANDSHAKE_TIMEOUT,
            max_handshakes: DEFAULT_MAX_HANDSHAKES,
        }
    }

    #[cfg(test)]
    pub(crate) fn with_no_files(dir: &std::path::Path) -> Self {
        Self::new(
            PeerTlsFiles {
                cert_chain: dir.join("chain.pem"),
                private_key: dir.join("key.pem"),
                roots: vec![dir.join("roots.pem")],
                deny_list: None,
                allow_list: None,
            },
            vec![CallerRule::new(
                "spiffe://example/router",
                ["/pkg.Engine/Generate"],
            )],
        )
    }

    pub(crate) fn validate(&self) -> Result<(), ServicerError> {
        if self.handshake_timeout.is_zero() {
            return Err(invalid("tls.handshake_timeout must be positive"));
        }
        if self.max_handshakes == 0 {
            return Err(invalid("tls.max_handshakes must be positive"));
        }
        self.rules().map(drop)
    }

    fn rules(&self) -> Result<Rules, ServicerError> {
        if self.callers.is_empty() {
            return Err(invalid("tls.callers must name at least one client"));
        }
        self.callers
            .iter()
            .map(|caller| {
                let name: NameRule = caller
                    .name
                    .parse()
                    .map_err(|error| invalid(format!("tls.callers: {:?}: {error}", caller.name)))?;
                if let Some(method) = caller.methods.iter().find(|method| !is_full_name(method)) {
                    return Err(invalid(format!(
                        "tls.callers: {:?}: {method:?} is no full method name \
                         (/package.Service/Method)",
                        caller.name
                    )));
                }
                Ok((name, Arc::new(caller.methods.iter().cloned().collect())))
            })
            .collect()
    }
}

fn invalid(message: impl Into<String>) -> ServicerError {
    ServicerError::InvalidConfig(message.into())
}

/// `/service/method`, with neither part empty.
fn is_full_name(method: &str) -> bool {
    method
        .strip_prefix('/')
        .and_then(|rest| rest.split_once('/'))
        .is_some_and(|(service, name)| {
            !service.is_empty() && !name.is_empty() && !name.contains('/')
        })
}

#[derive(Debug, Clone)]
pub(crate) struct Caller {
    name: Arc<str>,
    methods: Arc<HashSet<String>>,
    standing: Standing,
}

#[derive(Debug)]
pub(crate) struct TlsListener {
    trust: PeerTrust,
    accept: Arc<Accept>,
    max_handshakes: usize,
}

impl TlsListener {
    pub(crate) fn load(tls: &ServicerTls) -> Result<Self, ServicerError> {
        let rules = tls.rules()?;
        let startup =
            |error| ServicerError::Startup(format!("the TLS files of the gRPC listener: {error}"));
        let trust = PeerTrust::load(tls.files.clone()).map_err(startup)?;
        let names = Names::OneOf(rules.iter().map(|(name, _)| name.clone()).collect());
        let acceptor = trust.acceptor(names, &[ALPN_H2]).map_err(startup)?;
        Ok(Self {
            trust,
            accept: Arc::new(Accept {
                acceptor,
                rules,
                handshake_timeout: tls.handshake_timeout,
            }),
            max_handshakes: tls.max_handshakes,
        })
    }

    pub(crate) fn watch(&self) -> Watch {
        self.trust.watch()
    }

    /// A connection that does not finish its handshake is dropped with a log line.
    pub(crate) fn incoming(
        &self,
        listener: TcpListener,
    ) -> impl Stream<Item = io::Result<PeerIo>> + Send + 'static {
        let accept = Arc::clone(&self.accept);
        TcpListenerStream::new(listener)
            .map(move |accepted| {
                let accept = Arc::clone(&accept);
                async move { accept.admit(accepted).await }
            })
            .buffer_unordered(self.max_handshakes)
            .filter_map(|admitted| future::ready(admitted.map(Ok)))
    }
}

#[derive(Debug)]
struct Accept {
    acceptor: Acceptor,
    rules: Rules,
    handshake_timeout: Duration,
}

impl Accept {
    async fn admit(&self, accepted: io::Result<TcpStream>) -> Option<PeerIo> {
        let tcp = match accepted {
            Ok(tcp) => tcp,
            Err(error) => {
                debug!(%error, "could not accept a connection");
                return None;
            }
        };
        let from = tcp.peer_addr().ok();
        set_nodelay(&tcp);
        let (stream, live) = match timeout(self.handshake_timeout, self.acceptor.accept(tcp)).await
        {
            Ok(Ok(accepted)) => accepted,
            Ok(Err(error)) => {
                log_refused(from, &error);
                return None;
            }
            Err(_) => {
                debug!(
                    ?from,
                    timeout = ?self.handshake_timeout,
                    "a connection that did not finish its TLS handshake in time is dropped"
                );
                return None;
            }
        };
        if stream.get_ref().1.alpn_protocol() != Some(ALPN_H2) {
            debug!(
                ?from,
                "a client that agreed on no HTTP/2 (ALPN h2) is dropped"
            );
            return None;
        }
        let caller = self.caller_of(&live);
        Some(PeerIo::new(stream, live, caller))
    }

    /// The rule of the connection's client: the first whose name its certificate passes. A peer the
    /// handshake admitted passes one; were there none, it may call nothing.
    fn caller_of(&self, live: &Live) -> Caller {
        let name = live.peer().uri_name.as_deref().unwrap_or_default();
        let methods = self
            .rules
            .iter()
            .find(|(rule, _)| rule.matches(name))
            .map(|(_, methods)| Arc::clone(methods))
            .unwrap_or_default();
        Caller {
            name: name.into(),
            methods,
            standing: live.standing(),
        }
    }
}

fn log_refused(from: Option<SocketAddr>, error: &io::Error) {
    match refusal_of(error) {
        Some(refusal) => warn!(
            ?from,
            reason = refusal.code(),
            "a client is refused at the TLS handshake"
        ),
        None => debug!(?from, %error, "a TLS handshake failed"),
    }
}

/// Ends, with an error on its next read or write, once its client no longer passes the files in
/// use.
pub(crate) struct PeerIo {
    stream: Guarded<TlsStream<TcpStream>>,
    caller: Caller,
    /// The task that drives the connection may meet the refusal at more than one poll.
    told: bool,
}

impl PeerIo {
    fn new(stream: TlsStream<TcpStream>, live: Live, caller: Caller) -> Self {
        Self {
            stream: live.guard(stream),
            caller,
            told: false,
        }
    }

    fn noted<T>(&mut self, polled: Poll<io::Result<T>>) -> Poll<io::Result<T>> {
        if let (false, Poll::Ready(Err(_))) = (self.told, &polled) {
            if let Some(refusal) = self.stream.live().refusal() {
                warn!(
                    client = %self.caller.name,
                    reason = refusal.code(),
                    "a client that no longer passes loses its connection"
                );
                self.told = true;
            }
        }
        polled
    }
}

impl AsyncRead for PeerIo {
    fn poll_read(
        self: Pin<&mut Self>,
        cx: &mut Context<'_>,
        buf: &mut ReadBuf<'_>,
    ) -> Poll<io::Result<()>> {
        let this = self.get_mut();
        let polled = Pin::new(&mut this.stream).poll_read(cx, buf);
        this.noted(polled)
    }
}

impl AsyncWrite for PeerIo {
    fn poll_write(
        self: Pin<&mut Self>,
        cx: &mut Context<'_>,
        buf: &[u8],
    ) -> Poll<io::Result<usize>> {
        let this = self.get_mut();
        let polled = Pin::new(&mut this.stream).poll_write(cx, buf);
        this.noted(polled)
    }

    fn poll_write_vectored(
        self: Pin<&mut Self>,
        cx: &mut Context<'_>,
        bufs: &[io::IoSlice<'_>],
    ) -> Poll<io::Result<usize>> {
        let this = self.get_mut();
        let polled = Pin::new(&mut this.stream).poll_write_vectored(cx, bufs);
        this.noted(polled)
    }

    fn is_write_vectored(&self) -> bool {
        self.stream.is_write_vectored()
    }

    fn poll_flush(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<io::Result<()>> {
        let this = self.get_mut();
        let polled = Pin::new(&mut this.stream).poll_flush(cx);
        this.noted(polled)
    }

    fn poll_shutdown(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<io::Result<()>> {
        Pin::new(&mut self.get_mut().stream).poll_shutdown(cx)
    }
}

impl Connected for PeerIo {
    type ConnectInfo = Caller;

    fn connect_info(&self) -> Caller {
        self.caller.clone()
    }
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct CallerLayer;

impl<S> Layer<S> for CallerLayer {
    type Service = CallerCheck<S>;

    fn layer(&self, inner: S) -> Self::Service {
        CallerCheck { inner }
    }
}

#[derive(Debug, Clone)]
pub(crate) struct CallerCheck<S> {
    inner: S,
}

impl<S, B, R> Service<http::Request<B>> for CallerCheck<S>
where
    S: Service<http::Request<B>, Response = http::Response<R>>,
    R: Default,
{
    type Response = S::Response;
    type Error = S::Error;
    type Future = Either<S::Future, Ready<Result<S::Response, S::Error>>>;

    fn poll_ready(&mut self, cx: &mut Context<'_>) -> Poll<Result<(), S::Error>> {
        self.inner.poll_ready(cx)
    }

    fn call(&mut self, request: http::Request<B>) -> Self::Future {
        match denial(request.extensions().get::<Caller>(), request.uri().path()) {
            None => Either::Left(self.inner.call(request)),
            Some(status) => Either::Right(future::ready(Ok(status.into_http()))),
        }
    }
}

/// The answer to a call of `method` that `caller` may not make; `None` when it may. A call whose
/// connection names no client is refused, and so is a new call on a retired connection: the ones in
/// flight finish, and the client is to dial again.
fn denial(caller: Option<&Caller>, method: &str) -> Option<Status> {
    let Some(caller) = caller else {
        return Some(Status::permission_denied("the connection names no client"));
    };
    if !caller.methods.contains(method) {
        warn!(
            client = %caller.name,
            method,
            "a call outside its client's method list is refused"
        );
        return Some(Status::permission_denied(format!(
            "{} may not call {method}",
            caller.name
        )));
    }
    if caller.standing.is_retired() {
        // One line a call, for as long as the client keeps to the
        // connection: the retirement itself has its line in the log.
        debug!(
            client = %caller.name,
            method,
            "a new call on a retired connection is refused"
        );
        return Some(Status::unavailable(format!(
            "the connection of {} is retired, as its certificate ran out of date: it takes \
             no new call. Dial again with a certificate in date",
            caller.name
        )));
    }
    None
}

#[cfg(test)]
#[path = "../tests/unit/tls/tests.rs"]
mod tests;

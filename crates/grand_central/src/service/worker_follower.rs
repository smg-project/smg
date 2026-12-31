//! A host's link keeper: one task that keeps the host's one [`Link`] to a standalone controller
//! dialed and follows the controller's worker list into a [`MemoryStore`] and its owner's worker
//! objects.

use std::{fmt, future::Future, io, net, pin::pin, sync::Arc, time::Duration};

use parking_lot::RwLock;
use rustls::{
    crypto::ring,
    pki_types::{pem::PemObject, CertificateDer, PrivateKeyDer},
    server::ParsedCertificate,
    sign::CertifiedKey,
    Error as RustlsError, InconsistentKeys, RootCertStore,
};
use smg_worker::{connection::backend_tls::is_valid_x509_der, registry::Generation};
use tokio::{
    sync::{oneshot, watch},
    task::JoinHandle,
    time::{sleep, Instant},
};
use tonic::{
    transport::{Certificate, ClientTlsConfig, Endpoint, Identity},
    Code,
};
use tracing::warn;

use super::{client::PushReader, with_sources};
use crate::{
    document::{AppliedSpec, OverloadRoles, PolicySpec},
    engine::{view::fingerprint, InProcess},
    service::{
        client::{plain, Error, Link, ANSWER_WAIT},
        protocol::{certificate_subject, SESSION_REPLACED, WATCH_LEAD_LOST},
        watcher::{WatchPositionLost, WatchStreamEnd, Watcher},
    },
    stages::StageRegistry,
    store::{MemoryStore, StaleGeneration},
    worker_host::Objects,
};

const FIRST_RETRY: Duration = Duration::from_millis(250);
const QUICK_RETRY: Duration = Duration::from_secs(1);
const QUICK_FOR: Duration = Duration::from_secs(30);
const MAX_RETRY: Duration = Duration::from_secs(5);
const MULTI_DIAL_WAIT: Duration = Duration::from_secs(2);
const FAILED_COOLDOWN: Duration = MAX_RETRY;
const MAX_FAILED: usize = 16;

/// A PEM file of the keeper's TLS dial.
#[derive(Clone, Debug)]
#[non_exhaustive]
pub struct PemFile {
    pub setting: &'static str,
    pub path: String,
}

impl PemFile {
    /// The file at `path`, which its user set by `setting`.
    #[must_use]
    pub fn of(setting: &'static str, path: String) -> Self {
        Self { setting, path }
    }

    /// A host calls it at its start, ahead of the first dial; it blocks on the file's read.
    pub fn check_as_root(&self) -> Result<(), RootUnusable> {
        let unusable = |why| RootUnusable {
            setting: self.setting,
            path: self.path.clone(),
            why,
        };
        let pem = std::fs::read(&self.path).map_err(|error| unusable(RootFault::Unread(error)))?;
        // The reader's error stays out of the words: it can quote a line of the file.
        let blocks = CertificateDer::pem_reader_iter(pem.as_slice()).collect::<Result<Vec<_>, _>>();
        let Ok(blocks) = blocks else {
            return Err(unusable(RootFault::Undecoded));
        };
        let (taken, _passed_over) = RootCertStore::empty().add_parsable_certificates(blocks);
        if taken == 0 {
            return Err(unusable(RootFault::NoCertificate));
        }
        Ok(())
    }
}

/// Why a file is no root that a keeper's dial could use ([`PemFile::check_as_root`]).
#[derive(Debug, thiserror::Error)]
#[error("{setting} {path:?}{why}")]
pub struct RootUnusable {
    setting: &'static str,
    path: String,
    why: RootFault,
}

#[derive(Debug)]
enum RootFault {
    Unread(io::Error),
    Undecoded,
    NoCertificate,
}

impl fmt::Display for RootFault {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Unread(error) => write!(f, ": {error}"),
            Self::Undecoded => f.write_str(" holds a block that does not decode"),
            Self::NoCertificate => f.write_str(" holds no certificate"),
        }
    }
}

/// How a keeper reaches its controller.
#[derive(Clone, Debug)]
#[non_exhaustive]
pub struct WorkerFollowerSettings {
    pub address: String,
    pub tls: Option<Tls>,
    /// The name stated to the controller, which holds one session per name, the newest: two
    /// gateways with one name end each other's session in turn; the retry warning says so, by name.
    pub gateway_id: String,
    engine: Option<&'static InProcess>,
}

/// The TLS files of a keeper's dial. Built outside this crate by [`Tls::of`].
#[derive(Clone, Debug)]
#[non_exhaustive]
pub struct Tls {
    pub ca_cert: PemFile,
    pub identity: Option<ClientIdentity>,
}

impl Tls {
    /// The TLS of a dial that trusts `ca_cert` alone and sends `identity` where one is set.
    #[must_use]
    pub fn of(ca_cert: PemFile, identity: Option<ClientIdentity>) -> Self {
        Self { ca_cert, identity }
    }
}

/// A gateway's own certificate and the key of it.
#[derive(Clone, Debug)]
#[non_exhaustive]
pub struct ClientIdentity {
    pub cert: PemFile,
    pub key: PemFile,
}

impl ClientIdentity {
    /// The identity of `cert` and its `key`.
    #[must_use]
    pub fn of(cert: PemFile, key: PemFile) -> Self {
        Self { cert, key }
    }

    /// Reads and validates the certificate, key, key match and principal subject, blocking on the
    /// files' reads; returns the verified subject name.
    pub fn check(&self) -> Result<String, IdentityUnusable> {
        let (c, k) = (&self.cert, &self.key);
        let bad = |f: &PemFile, why: &str| IdentityUnusable {
            setting: f.setting,
            path: f.path.clone(),
            why: why.to_owned(),
        };
        let cert_pem = std::fs::read(&c.path).map_err(|e| bad(c, &format!(": {e}")))?;
        let certs = CertificateDer::pem_reader_iter(cert_pem.as_slice())
            .collect::<Result<Vec<_>, _>>()
            .map_err(|_| bad(c, " holds a block that does not decode"))?;
        let [leaf, rest @ ..] = certs.as_slice() else {
            return Err(bad(c, " holds no certificate"));
        };
        ParsedCertificate::try_from(leaf).map_err(|_| bad(c, " holds no valid certificate"))?;
        if rest.iter().any(|cert| !is_valid_x509_der(cert)) {
            return Err(bad(c, " holds an invalid intermediate certificate"));
        }
        let subject = certificate_subject(leaf)
            .ok_or_else(|| bad(c, " holds no single valid principal subject"))?;
        let key_pem = std::fs::read(&k.path).map_err(|e| bad(k, &format!(": {e}")))?;
        let mut keys = PrivateKeyDer::pem_reader_iter(key_pem.as_slice())
            .collect::<Result<Vec<_>, _>>()
            .map_err(|_| bad(k, " holds a block that does not decode"))?;
        if keys.len() > 1 {
            return Err(bad(k, " holds more than one private key"));
        }
        let key = keys.pop().ok_or_else(|| bad(k, " holds no private key"))?;
        let signing = ring::default_provider()
            .key_provider
            .load_private_key(key)
            .map_err(|_| bad(k, " holds no usable private key"))?;
        match CertifiedKey::new(certs, signing).keys_match() {
            Ok(()) | Err(RustlsError::InconsistentKeys(InconsistentKeys::Unknown)) => Ok(subject),
            Err(_) => Err(bad(k, " does not match the client certificate")),
        }
    }
}

/// Why a client certificate or key file cannot authenticate a keeper ([`ClientIdentity::check`]).
#[derive(Debug, thiserror::Error)]
#[error("{setting} {path:?}{why}")]
pub struct IdentityUnusable {
    setting: &'static str,
    path: String,
    why: String,
}

#[derive(Debug, thiserror::Error)]
enum DialError {
    #[error("reading {setting} {path:?}")]
    File {
        setting: &'static str,
        path: String,
        #[source]
        source: io::Error,
    },
    #[error(transparent)]
    Endpoint(#[from] tonic::transport::Error),
    #[error(transparent)]
    Client(#[from] Error),
    #[error(transparent)]
    Session(Arc<Error>),
}

async fn read(file: &PemFile) -> Result<Vec<u8>, DialError> {
    tokio::fs::read(&file.path)
        .await
        .map_err(|source| DialError::File {
            setting: file.setting,
            path: file.path.clone(),
            source,
        })
}

impl WorkerFollowerSettings {
    /// The settings of a keeper that dials `address` under `tls` and states `gateway_id`.
    #[must_use]
    pub fn of(address: String, tls: Option<Tls>, gateway_id: String) -> Self {
        Self {
            address,
            tls,
            gateway_id,
            engine: None,
        }
    }

    /// The settings with `engine`, whose spec in force the keeper states from its first dial, even
    /// before [`LinkKeeper::read_pushes`] starts.
    #[must_use]
    pub fn with_engine(mut self, engine: &'static InProcess) -> Self {
        self.engine = Some(engine);
        self
    }

    async fn endpoint(&self, address: &str) -> Result<Endpoint, DialError> {
        let Some(files) = &self.tls else {
            return Ok(plain(format!("http://{address}"))?);
        };

        let authority = Certificate::from_pem(read(&files.ca_cert).await?);
        let mut tls = ClientTlsConfig::new().ca_certificate(authority);
        if let Some(identity) = &files.identity {
            let cert = read(&identity.cert).await?;
            let key = read(&identity.key).await?;
            tls = tls.identity(Identity::from_pem(cert, key));
        }
        let endpoint = Endpoint::from_shared(format!("https://{address}"))?;
        if let Some(host) = endpoint.uri().host() {
            tls = tls.domain_name(host.trim_matches(['[', ']']));
        }
        Ok(endpoint.tls_config(tls)?)
    }

    async fn redial(&self, link: &Link, address: &str, wait: Duration) -> Result<(), DialError> {
        let endpoint = self.endpoint(address).await?;
        let mtls = self.tls.as_ref().is_some_and(|t| t.identity.is_some());
        Ok(link.dial(endpoint, &self.gateway_id, mtls, wait).await?)
    }
}

fn spawned(
    run: impl Future<Output = ()> + Send + 'static,
) -> (JoinHandle<()>, oneshot::Sender<()>) {
    let (stop, stopped) = oneshot::channel();
    #[expect(
        clippy::disallowed_methods,
        reason = "shutdown signals and joins the task"
    )]
    let task = tokio::spawn(async move {
        tokio::select! {
            biased;
            _ = stopped => {}
            () = run => {}
        }
    });
    (task, stop)
}

/// What a host under a controller asks it through: the host's one [`Link`], which a request's ask
/// and its reports ride, and the holder of the followed worker objects.
#[non_exhaustive]
pub struct UnderController<G> {
    pub link: Link,
    pub objects: Arc<Objects<G>>,
    store: Arc<MemoryStore>,
}

impl<G: Generation> UnderController<G> {
    /// Apply the pushed document's `overload.enabled` switch to followed worker objects.
    pub fn state_overload_switch(&self, on: bool) {
        self.objects
            .state_overload_switch(&self.store, on, &|| false);
    }

    /// Apply the pushed document's role-scoped overload default mask to followed worker objects.
    pub fn state_overload_roles(&self, roles: OverloadRoles) {
        self.objects
            .state_overload_roles(&self.store, roles, &|| false);
    }
}

/// Where a host's requests find what they ask their controller through ([`UnderController`]), until
/// the keeper that handed the cell out stops or is dropped.
pub struct UnderControllerCell<G>(Arc<RwLock<Option<Arc<UnderController<G>>>>>);

impl<G> Clone for UnderControllerCell<G> {
    fn clone(&self) -> Self {
        Self(Arc::clone(&self.0))
    }
}

impl<G> UnderControllerCell<G> {
    /// `None` once the cell's keeper has stopped or is gone; the caller keeps the answer for as
    /// long as it asks and reports through it.
    #[inline]
    #[must_use]
    pub fn get(&self) -> Option<Arc<UnderController<G>>> {
        self.0.read().clone()
    }
}

#[derive(Default)]
struct Cells(Vec<Box<dyn FnOnce() + Send + Sync>>);

impl Drop for Cells {
    fn drop(&mut self) {
        for empty in self.0.drain(..) {
            empty();
        }
    }
}

/// A host's side of its controller, whole: one task that keeps the host's one [`Link`] dialed and,
/// on that link's channel, a store as the controller's watch tells it.
pub struct LinkKeeper {
    link: Link,
    store: Arc<MemoryStore>,
    task: JoinHandle<()>,
    stop: oneshot::Sender<()>,
    first_snapshot: watch::Receiver<bool>,
    reader: Option<PushReader>,
    cells: Cells,
}

impl LinkKeeper {
    /// Spawns the task, so it is called inside a Tokio runtime. `after_event` is called after each
    /// event the store takes at a place.
    pub fn start<G: Generation>(
        settings: WorkerFollowerSettings,
        store: Arc<MemoryStore>,
        objects: Arc<Objects<G>>,
        after_event: impl Fn() + Send + Sync + 'static,
    ) -> Self {
        objects.follow_overload();
        let link = Link::idle();
        link.state_breaker_settings(objects.breaker_settings());
        if let Some(engine) = settings.engine {
            link.read_spec_from(engine.digest_in_force());
            engine.affinity().set_told_block_sizes(link.hashing());
            engine.link_keeper_started();
        }
        let (progress, first_snapshot) = watch::channel(false);
        let kept = link.clone();
        let kept_store = Arc::clone(&store);
        let (task, stop) = spawned(run(settings, kept, store, objects, after_event, progress));
        Self {
            link,
            store: kept_store,
            task,
            stop,
            first_snapshot,
            reader: None,
            cells: Cells::default(),
        }
    }

    /// Called inside a Tokio runtime; a second call starts no reader and drops its `put` with a
    /// warning.
    pub fn read_pushes(
        &mut self,
        engine: &'static InProcess,
        catalog: StageRegistry,
        denied_headers: Vec<String>,
        put: impl FnMut(PolicySpec, AppliedSpec) -> Result<(), StaleGeneration> + Send + 'static,
    ) {
        if self.reader.is_some() {
            warn!("The link's keeper reads its pushes already: a second reader is not started");
            return;
        }
        self.link.read_spec_from(engine.digest_in_force());
        let reader = PushReader::start(self.link.clone(), engine, catalog, denied_headers, put);
        self.reader = Some(reader);
    }

    /// While no session stands, an ask on it answers `DecisionUnavailable::Ended`; a clone its host
    /// keeps for long holds the session up past the keeper's stop.
    #[must_use]
    pub fn link(&self) -> &Link {
        &self.link
    }

    /// A cell holding the keeper's link and `objects`, through which the host's requests ask the
    /// controller; the keeper empties it when it stops or is dropped.
    #[must_use]
    pub fn under_controller<G: Generation>(
        &mut self,
        objects: Arc<Objects<G>>,
    ) -> UnderControllerCell<G> {
        let link = self.link.clone();
        let store = Arc::clone(&self.store);
        let under = Arc::new(UnderController {
            link,
            objects,
            store,
        });
        let cell = UnderControllerCell(Arc::new(RwLock::new(Some(under))));
        let held = cell.clone();
        self.cells.0.push(Box::new(move || {
            // What the cell held is dropped outside the cell's lock.
            let _held = held.0.write().take();
        }));
        cell
    }

    pub fn has_first_snapshot(&self) -> bool {
        *self.first_snapshot.borrow()
    }

    /// Empties each cell first, then ends and waits for the push reader, whose answer to a push it
    /// holds rides a session the task still keeps, then ends the task.
    pub async fn stop(self) {
        drop(self.cells);
        if let Some(reader) = self.reader {
            reader.stop().await;
        }
        let _ = self.stop.send(());
        if let Err(error) = self.task.await {
            warn!(%error, "Link keeper task ended");
        }
    }
}

fn next_delay(delay: Duration) -> Duration {
    (delay * 2).min(MAX_RETRY)
}

fn part_of(gateway_id: &str) -> Duration {
    Duration::from_millis(fingerprint(gateway_id.as_bytes()) % 1000)
}

/// The first wait each quick time cuts is longer by the gateway's own part of a second, so the
/// gateways of a controller that stopped dial at instants of their own.
struct Waits {
    delay: Duration,
    quick_until: Instant,
    part: Duration,
    spread: bool,
}

impl Waits {
    fn of(gateway_id: &str, now: Instant) -> Self {
        Self {
            delay: FIRST_RETRY,
            quick_until: now + QUICK_FOR,
            part: part_of(gateway_id),
            spread: true,
        }
    }

    /// Only a session that stood [`MAX_RETRY`] or longer starts a quick time: a controller that
    /// ends each session at once is dialed by the doubling alone.
    fn ended(&mut self, welcomed: Instant, now: Instant) {
        if now.saturating_duration_since(welcomed) >= MAX_RETRY {
            self.quick_from(now);
        }
    }

    /// Also called at a watch the controller ended as no longer leader, however short: a leader
    /// whose lease renewal lands late ends each watch so and leads again with its next renewal.
    fn quick_from(&mut self, now: Instant) {
        self.quick_until = now + QUICK_FOR;
        self.spread = true;
    }

    fn next(&mut self, now: Instant) -> Duration {
        let most = if now < self.quick_until {
            QUICK_RETRY
        } else {
            MAX_RETRY
        };
        let wait = self.delay.min(most);
        let cut = wait < self.delay;
        self.delay = next_delay(wait);
        if cut && std::mem::take(&mut self.spread) {
            wait + self.part
        } else {
            wait
        }
    }

    fn start_again(&mut self) {
        self.delay = FIRST_RETRY;
    }

    fn doubling(&self) -> Duration {
        self.delay
    }

    /// A wait that its session's end cut short leaves the doubling where it stood; only a wait that
    /// ran to its end doubles.
    fn double(&mut self) {
        self.delay = next_delay(self.delay);
    }
}

/// Bounded so two replicas that name each other are not dialed in a loop with no wait.
const REDIRECTS: u32 = 2;

fn endpoint_key(address: &str) -> String {
    if let Some((host, Ok(port))) = address.rsplit_once(':').map(|(h, p)| (h, p.parse::<u16>())) {
        let v6 = host
            .strip_prefix('[')
            .and_then(|s| s.strip_suffix(']'))
            .and_then(|s| s.parse::<net::Ipv6Addr>().ok().map(net::IpAddr::V6));
        let ip = v6.or_else(|| host.parse::<net::Ipv4Addr>().ok().map(net::IpAddr::V4));
        return match ip {
            Some(ip) => net::SocketAddr::new(ip, port).to_string(),
            None => format!("{}:{port}", host.to_ascii_lowercase()),
        };
    }
    address.to_ascii_lowercase()
}

struct Peer<'a> {
    raw: &'a str,
    key: String,
    slow: bool,
}

/// Skips endpoints that failed a dial within [`FAILED_COOLDOWN`] while peers remain.
struct Addresses<'a> {
    list: Vec<Peer<'a>>,
    next: usize,
    failed: Vec<(String, Instant)>,
}

impl<'a> Addresses<'a> {
    fn of(configured: &'a str) -> Self {
        Self {
            list: configured
                .split(',')
                .map(|raw| Peer {
                    raw,
                    key: endpoint_key(raw),
                    slow: false,
                })
                .collect(),
            next: 0,
            failed: Vec::new(),
        }
    }

    fn set_slow(&mut self, key: &str, slow: bool) {
        for peer in &mut self.list {
            if peer.key == key {
                peer.slow = slow;
            }
        }
    }

    fn record_failure(&mut self, address: &str, now: Instant, short_timeout: bool) {
        self.prune(now);
        let (key, until) = (endpoint_key(address), now + FAILED_COOLDOWN);
        self.set_slow(&key, short_timeout);
        if let Some((_, existing)) = self.failed.iter_mut().find(|(addr, _)| addr == &key) {
            *existing = until;
            return;
        }
        if self.failed.len() == MAX_FAILED {
            if let Some((i, _)) = self.failed.iter().enumerate().min_by_key(|(_, (_, e))| *e) {
                self.failed.swap_remove(i);
            }
        }
        self.failed.push((key, until));
    }

    fn clear_failure(&mut self, address: &str) {
        let key = endpoint_key(address);
        self.failed.retain(|(addr, _)| addr != &key);
        self.set_slow(&key, false);
    }

    fn clear_failures(&mut self) {
        self.failed.clear();
        for peer in &mut self.list {
            peer.slow = false;
        }
    }

    fn is_failed(&self, address: &str, now: Instant) -> bool {
        self.is_failed_key(&endpoint_key(address), now)
    }

    fn is_failed_key(&self, key: &str, now: Instant) -> bool {
        self.failed.iter().any(|(a, u)| a == key && *u > now)
    }

    fn prune(&mut self, now: Instant) {
        self.failed.retain(|(_, until)| *until > now);
    }

    fn next(&mut self, now: Instant) -> Option<(&'a str, Duration)> {
        let count = self.list.len();
        if count == 0 {
            return None;
        }
        self.prune(now);
        for offset in 0..count {
            let index = (self.next + offset) % count;
            let peer = &self.list[index];
            if !self.is_failed_key(&peer.key, now) {
                self.next = (index + 1) % count;
                let has_alt = self
                    .list
                    .iter()
                    .any(|other| other.key != peer.key && !self.is_failed_key(&other.key, now));
                return Some((
                    peer.raw,
                    if has_alt && !peer.slow {
                        MULTI_DIAL_WAIT
                    } else {
                        ANSWER_WAIT
                    },
                ));
            }
        }
        let candidate = self.list[self.next].raw;
        self.next = (self.next + 1) % count;
        Some((candidate, ANSWER_WAIT))
    }
}

fn short_dial_timeout(error: &DialError) -> bool {
    matches!(
        error,
        DialError::Client(Error::NoAnswer {
            what: "the dial",
            wait,
        }) if *wait < ANSWER_WAIT
    )
}

fn endpoint_failed(error: &DialError) -> bool {
    let DialError::Client(error) = error else {
        return false;
    };
    match error {
        Error::Connect(_)
        | Error::NoAnswer {
            what: "the dial" | "the Leader ask",
            ..
        } => true,
        Error::Status(status) => matches!(
            status.code(),
            Code::Unavailable
                | Code::Unknown
                | Code::DeadlineExceeded
                | Code::Internal
                | Code::Cancelled
        ),
        _ => false,
    }
}

fn named_leader(error: &DialError, followed: u32) -> Option<&str> {
    let Some(Error::NotLeader(leader)) = of_client(error) else {
        return None;
    };
    (!leader.is_empty() && followed < REDIRECTS).then_some(leader.as_str())
}

fn of_client(error: &DialError) -> Option<&Error> {
    match error {
        DialError::Client(told) => Some(told),
        DialError::Session(ended) => Some(ended.as_ref()),
        DialError::File { .. } | DialError::Endpoint(_) => None,
    }
}

fn replaced(error: &DialError) -> bool {
    let Some(Error::Status(status)) = of_client(error) else {
        return false;
    };
    status.code() == Code::Aborted && status.message() == SESSION_REPLACED
}

fn lead_lost(error: &Error) -> bool {
    let Error::Status(status) = error else {
        return false;
    };
    status.code() == Code::Aborted && status.message() == WATCH_LEAD_LOST
}

#[expect(
    clippy::disallowed_methods,
    reason = "the task ends with its session, and a shutdown waits for no gauge"
)]
fn standing(engine: &'static InProcess, mut ended: watch::Receiver<()>) -> JoinHandle<()> {
    let session = engine.controller_session_started();
    tokio::spawn(async move {
        let _ = ended.changed().await;
        engine.controller_session_ended(session);
    })
}

async fn run<G: Generation>(
    settings: WorkerFollowerSettings,
    link: Link,
    store: Arc<MemoryStore>,
    objects: Arc<Objects<G>>,
    after_event: impl Fn(),
    progress: watch::Sender<bool>,
) {
    let mut watcher = Watcher::new(store, objects);
    let mut waits = Waits::of(&settings.gateway_id, Instant::now());
    let mut addrs = Addresses::of(&settings.address);
    let mut redirect: Option<String> = None;
    let mut followed = 0;
    let engine = settings.engine;
    let after_event = || {
        if let Some(engine) = engine {
            engine.list_written();
        }
        after_event();
    };
    while let Some((address, wait)) = redirect
        .as_deref()
        .map(|a| (a, ANSWER_WAIT))
        .or_else(|| addrs.next(Instant::now()))
    {
        let (error, dial_phase) = match settings.redial(&link, address, wait).await {
            Ok(()) => {
                addrs.clear_failure(address);
                let welcomed = Instant::now();
                let standing = engine.map(|engine| standing(engine, link.session_end()));
                let (after, told) = (&after_event, &progress);
                let ended = kept(
                    &link,
                    &mut watcher,
                    after,
                    told,
                    &mut waits,
                    &mut addrs,
                    &mut followed,
                )
                .await;
                watcher.pause_overload();
                waits.ended(welcomed, Instant::now());
                if let Some(standing) = standing {
                    let _ = standing.await;
                }
                (ended, false)
            }
            Err(error) => (error, true),
        };
        let now = Instant::now();
        if dial_phase {
            if endpoint_failed(&error) {
                addrs.record_failure(address, now, short_dial_timeout(&error));
            } else if of_client(&error).is_some() {
                addrs.clear_failure(address);
            }
        }
        let named = named_leader(&error, followed);
        if let Some(leader) = named.filter(|_| !dial_phase) {
            addrs.clear_failure(leader);
        }
        let cooling = named.filter(|leader| addrs.is_failed(leader, now));
        if let Some(leader) = named.filter(|_| cooling.is_none()) {
            followed += 1;
            redirect = Some(leader.to_owned());
            continue;
        }
        let delay = waits.next(now);
        if replaced(&error) {
            let fix = if settings.tls.as_ref().is_some_and(|t| t.identity.is_some()) {
                "Give each mTLS gateway a distinct client certificate subject"
            } else {
                "Give each gateway a name of its own: an SMG gateway's is its host name and its listen port"
            };
            warn!(
                address,
                gateway_id = %settings.gateway_id,
                error = %with_sources(&error),
                ?delay,
                "Retrying the controller's worker watch: another gateway states this gateway's \
                 name to the controller, and each ends the other's session in turn. {fix}"
            );
        } else {
            warn!(
                address,
                error = %with_sources(&error),
                ?delay,
                skipped = cooling,
                "Retrying the controller's worker watch"
            );
        }
        sleep(delay).await;
        redirect = None;
        followed = 0;
    }
}

/// A watch that fails while the session stands opens again on it, not on a new dial, which would
/// end the asks the session carries.
async fn kept<G: Generation>(
    link: &Link,
    watcher: &mut Watcher<G>,
    after_event: &impl Fn(),
    progress: &watch::Sender<bool>,
    waits: &mut Waits,
    addresses: &mut Addresses<'_>,
    followed: &mut u32,
) -> DialError {
    let mut closed = pin!(link.closed());
    loop {
        let error = tokio::select! {
            biased;
            () = &mut closed => break,
            error = follow(link, watcher, after_event, progress, waits, addresses, followed) => error,
        };
        if !link.stands() {
            break;
        }
        let now = Instant::now();
        if lead_lost(&error) {
            waits.quick_from(now);
        }
        let delay = waits.next(now);
        warn!(error = %with_sources(&error), ?delay, "Retrying the controller's worker watch on its link");
        tokio::select! {
            biased;
            () = &mut closed => break,
            () = sleep(delay) => {}
        }
    }
    link.ended()
        .map_or(DialError::Client(Error::LinkEnded), DialError::Session)
}

async fn follow<G: Generation>(
    link: &Link,
    watcher: &mut Watcher<G>,
    after_event: &impl Fn(),
    progress: &watch::Sender<bool>,
    waits: &mut Waits,
    addresses: &mut Addresses<'_>,
    followed: &mut u32,
) -> Error {
    let mut told = false;
    loop {
        let mut following = match watcher.open_on(link).await {
            Ok(following) => following,
            Err(error) => return error,
        };
        let mut placed = false;
        let mut lost_by = None;
        loop {
            match following.next_lifting(link).await {
                Ok(true) => {}
                Ok(false) => break,
                Err(WatchStreamEnd::Lost(lost)) => {
                    warn!(?lost, "Lost the controller's worker watch position");
                    lost_by = Some(lost);
                    break;
                }
                Err(WatchStreamEnd::Client(error)) => return error,
            }
            if following.watcher().at().is_some() {
                // The owner is told, and only then does readiness hear of a fleet.
                after_event();
                placed = true;
                waits.start_again();
                addresses.clear_failures();
                *followed = 0;
                if !*progress.borrow() {
                    progress.send_replace(true);
                }
            }
        }
        let at_once = opens_at_once(placed, lost_by, told);
        told = !placed && (told || at_once);
        if !at_once {
            sleep(waits.doubling()).await;
            waits.double();
        }
    }
}

fn opens_at_once(placed: bool, lost: Option<WatchPositionLost>, told: bool) -> bool {
    placed || (!told && lost == Some(WatchPositionLost::Required))
}

#[cfg(test)]
#[path = "../../tests/unit/service/worker_follower/tests.rs"]
mod tests;

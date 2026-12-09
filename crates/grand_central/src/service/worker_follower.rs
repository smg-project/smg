//! A host's link keeper: one task that keeps the host's one [`Link`] to a
//! standalone controller dialed and, on that link's channel, follows the
//! controller's worker list into a [`MemoryStore`] and its owner's worker
//! objects. The controller holds one session under a gateway's name, and
//! the keeper's link says the host's only hello. The task is no part of the
//! election, where a follower is a replica that does not lead.
//!
//! The task keeps the store as the watch tells it ([`Watcher`]). A watch may
//! reopen, a session may end or a dial may fail. The same watcher keeps its
//! place, and the store keeps its last fleet until a new snapshot replaces
//! it.
//!
//! The watcher writes through the holder of the owner's worker objects
//! ([`Objects`]), so the object of each row stands when the event that
//! told it returns. The owner follows nothing behind the watch.
//!
//! After each event the store takes at a place, the task calls the
//! function its owner handed it at the start: the task's word that the
//! fleet stands as of a place, for the owner's readiness. The task
//! reports a fleet only after the first such call.
//!
//! The watch and a decision travel apart. A decision the controller
//! answers can name a row whose event the watch has not told yet. The
//! owner passes that target over and asks again.
//!
//! The owner's requests ask the controller through the keeper's link and
//! that holder. The keeper hands both in a cell ([`UnderControllerCell`])
//! and empties the cell where it stops: a request behind the stop asks no
//! controller, and one in flight keeps its own.

use std::{fmt, future::Future, io, pin::pin, sync::Arc, time::Duration};

use parking_lot::RwLock;
use rustls::{
    pki_types::{pem::PemObject, CertificateDer},
    RootCertStore,
};
use smg_worker::registry::Generation;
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

use super::client::PushReader;
use crate::{
    document::spec::{AppliedSpec, PolicySpec},
    engine::{view::fingerprint, InProcess},
    service::{
        client::{plain, Error, Link},
        protocol::{SESSION_REPLACED, WATCH_LEAD_LOST},
        watcher::{WatchPositionLost, WatchStreamEnd, Watcher},
    },
    stages::StageRegistry,
    store::{MemoryStore, StaleGeneration},
    worker_host::Objects,
};

const FIRST_RETRY: Duration = Duration::from_millis(250);
/// Where a wait between two dials is cut while the keeper dials quickly
/// ([`Waits`]).
const QUICK_RETRY: Duration = Duration::from_secs(1);
/// How long the keeper dials quickly: from its start, and from the end of a
/// session that stood ([`Waits`]).
const QUICK_FOR: Duration = Duration::from_secs(30);
const MAX_RETRY: Duration = Duration::from_secs(5);

/// A PEM file of the keeper's TLS dial.
///
/// The record gains fields: code outside this crate makes one by
/// [`PemFile::of`], and a pattern of it ends with `..`.
#[derive(Clone, Debug)]
#[non_exhaustive]
pub struct PemFile {
    /// The name its user set the file by, as a flag or a configuration key.
    /// A read that fails says this name.
    pub setting: &'static str,
    /// The file's path.
    pub path: String,
}

impl PemFile {
    /// The file at `path`, which its user set by `setting`. It takes both
    /// fields: neither has a neutral value. It checks nothing: the dial
    /// reads the file. Code outside this crate starts here: the record
    /// gains fields, so no literal of it builds there.
    #[must_use]
    pub fn of(setting: &'static str, path: String) -> Self {
        Self { setting, path }
    }

    /// Reads the file once as the root of a keeper's dial, and says whether
    /// that dial could use it. The dial reads the file again at each dial
    /// and holds it to the same two things. Every block of the file
    /// decodes: the dial fails on one that does not. And a root store takes
    /// one of its certificates at least: the store passes over a
    /// certificate it cannot parse, and a dial whose store is empty trusts
    /// no controller. A certificate that the store passes over beside one
    /// it takes refuses nothing: the dial trusts the ones it takes.
    ///
    /// A host calls it at its start, ahead of the first dial: a keeper
    /// under a root its dial cannot use fails at every dial and holds no
    /// worker. The call blocks on the file's read, as a start may.
    ///
    /// # Errors
    ///
    /// [`RootUnusable`] for a path nobody can read, for a block that does
    /// not decode, and for a file of which the store takes no certificate.
    pub fn check_as_root(&self) -> Result<(), RootUnusable> {
        let unusable = |why| RootUnusable {
            setting: self.setting,
            path: self.path.clone(),
            why,
        };
        let pem = std::fs::read(&self.path).map_err(|error| unusable(RootFault::Unread(error)))?;
        // The reader's error stays out of the words: it can quote a line
        // of the file.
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

/// Why a file is no root that a keeper's dial could use
/// ([`PemFile::check_as_root`]). Its words name the setting and the path,
/// then the fault: the read's own error, a block that does not decode, or
/// no certificate. They hold nothing of the file.
#[derive(Debug, thiserror::Error)]
#[error("{setting} {path:?}{why}")]
pub struct RootUnusable {
    setting: &'static str,
    path: String,
    why: RootFault,
}

/// What of a root file its dial could not use, in the words
/// [`RootUnusable`] says behind the setting and the path.
#[derive(Debug)]
enum RootFault {
    /// The file could not be read.
    Unread(io::Error),
    /// A block of the file does not decode.
    Undecoded,
    /// A root store takes none of the file's certificates.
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
///
/// The record gains fields: code outside this crate makes one by
/// [`WorkerFollowerSettings::of`], and a pattern of it ends with `..`.
#[derive(Clone, Debug)]
#[non_exhaustive]
pub struct WorkerFollowerSettings {
    /// The controller's address, as `host:port`.
    pub address: String,
    /// TLS to the controller. Without it the dial is plain.
    pub tls: Option<Tls>,
    /// The name the gateway states to the controller. The controller holds
    /// one session under a name: a newer session replaces the one before
    /// it. Two gateways that state one name end each other's session in
    /// turn, and each keeper's retry warning says so, with the name.
    pub gateway_id: String,
}

/// [`WorkerFollowerSettings`] under its keeper's name. The older name stays
/// readable for one release.
pub use self::WorkerFollowerSettings as LinkKeeperSettings;

/// The TLS files of a keeper's dial.
///
/// The record gains fields: code outside this crate makes one by
/// [`Tls::of`], and a pattern of it ends with `..`.
#[derive(Clone, Debug)]
#[non_exhaustive]
pub struct Tls {
    /// The certificate authority the controller's certificate is checked
    /// against: the one root the dial trusts.
    pub ca_cert: PemFile,
    /// The gateway's own certificate and its key, sent where they are set.
    pub identity: Option<ClientIdentity>,
}

impl Tls {
    /// The TLS of a dial that trusts `ca_cert` alone and sends `identity`
    /// where one is set. It takes both fields: the root is the guard, and
    /// an identity left out by silence would be a dial that presents no
    /// certificate. It checks nothing: the dial reads the files. Code
    /// outside this crate starts here: the record gains fields, so no
    /// literal of it builds there.
    #[must_use]
    pub fn of(ca_cert: PemFile, identity: Option<ClientIdentity>) -> Self {
        Self { ca_cert, identity }
    }
}

/// A gateway's own certificate and the key of it.
///
/// The record gains fields: code outside this crate makes one by
/// [`ClientIdentity::of`], and a pattern of it ends with `..`.
#[derive(Clone, Debug)]
#[non_exhaustive]
pub struct ClientIdentity {
    /// The certificate.
    pub cert: PemFile,
    /// The certificate's key.
    pub key: PemFile,
}

impl ClientIdentity {
    /// The identity of `cert` and its `key`. It takes both fields: a
    /// certificate without its key is no identity. It checks nothing: the
    /// dial reads the files. Code outside this crate starts here: the
    /// record gains fields, so no literal of it builds there.
    #[must_use]
    pub fn of(cert: PemFile, key: PemFile) -> Self {
        Self { cert, key }
    }
}

/// Why a dial of the controller failed, or why a keeper's session ended.
#[derive(Debug, thiserror::Error)]
enum DialError {
    /// A TLS file could not be read.
    #[error("reading {setting} {path:?}")]
    File {
        setting: &'static str,
        path: String,
        #[source]
        source: io::Error,
    },
    /// The address or the TLS settings make no endpoint.
    #[error(transparent)]
    Endpoint(#[from] tonic::transport::Error),
    /// The client's own error: the dial, the session or the watch.
    #[error(transparent)]
    Client(#[from] Error),
    /// Why a keeper's session ended, as its link kept it ([`Link::ended`]).
    #[error(transparent)]
    Session(Arc<Error>),
}

/// `error` and each of its sources on one line, a colon between them: the
/// form the retry's warning shows.
fn with_sources(error: &dyn std::error::Error) -> String {
    let mut line = error.to_string();
    let mut source = error.source();
    while let Some(cause) = source {
        line.push_str(": ");
        line.push_str(&cause.to_string());
        source = cause.source();
    }
    line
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
    /// The settings of a keeper that dials `address` under `tls` and
    /// states `gateway_id`. It takes all three fields: an address and a
    /// name have no neutral value, and a TLS left out by silence would be
    /// a plain dial. It checks nothing: the dial does. Code outside this
    /// crate starts here: the record gains fields, so no literal of it
    /// builds there.
    #[must_use]
    pub fn of(address: String, tls: Option<Tls>, gateway_id: String) -> Self {
        Self {
            address,
            tls,
            gateway_id,
        }
    }

    /// The endpoint of `address`: under the settings' TLS, or a plain one
    /// without it. The link sets its keepalive on it at the dial
    /// ([`Link::redial`]).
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

    /// The next session of a keeper's `link`, over a dial of `address`.
    async fn redial(&self, link: &Link, address: &str) -> Result<(), DialError> {
        let endpoint = self.endpoint(address).await?;
        Ok(link.redial(endpoint, &self.gateway_id).await?)
    }
}

/// Spawns `run` as a task that ends at its owner's word, and where the
/// owner drops the sender.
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

/// What a host under a controller asks it through: the host's one
/// [`Link`], which a request's ask and its reports ride, and the holder of
/// the followed worker objects, which names each followed worker's record.
/// An asked placement takes both ([`InProcess::place_asked`]).
///
/// The record gains fields: code outside this crate takes one from a
/// keeper's cell ([`LinkKeeper::under_controller`]), and a pattern of it
/// ends with `..`.
#[non_exhaustive]
pub struct UnderController<G> {
    /// The host's one link.
    pub link: Link,
    /// The holder of the followed worker objects.
    pub objects: Arc<Objects<G>>,
}

/// Where a host's requests find what they ask their controller through
/// ([`UnderController`]), until the keeper that handed the cell out stops
/// or is dropped. A clone reads the same cell.
pub struct UnderControllerCell<G>(Arc<RwLock<Option<Arc<UnderController<G>>>>>);

impl<G> Clone for UnderControllerCell<G> {
    fn clone(&self) -> Self {
        Self(Arc::clone(&self.0))
    }
}

impl<G> UnderControllerCell<G> {
    /// What a request asks through, or `None` once the cell's keeper has
    /// stopped or is gone: a request then asks no controller, and its
    /// host decides it. The caller keeps the answer for as long as it
    /// asks and reports through it. The cell lets go of its own with its
    /// keeper, and the session ends with the last request's.
    #[inline]
    #[must_use]
    pub fn get(&self) -> Option<Arc<UnderController<G>>> {
        self.0.read().clone()
    }
}

/// What empties each cell a keeper handed out
/// ([`LinkKeeper::under_controller`]). Dropped, it empties them all: at
/// the keeper's stop, ahead of all else, and where a keeper is dropped
/// unstopped.
#[derive(Default)]
struct Cells(Vec<Box<dyn FnOnce() + Send + Sync>>);

impl Drop for Cells {
    fn drop(&mut self) {
        for empty in self.0.drain(..) {
            empty();
        }
    }
}

/// A host's side of its controller, whole: one task that keeps the host's
/// one [`Link`] dialed and, on that link's channel, a store as the
/// controller's watch tells it. Where its host starts one, the keeper
/// keeps the reader of the documents the controller pushes over that link
/// too ([`Self::read_pushes`]). It hands its host the cell the host's
/// requests ask the controller through, and empties it where it stops
/// ([`Self::under_controller`]).
///
/// The controller holds one session under a gateway's name, and the
/// keeper's link says the host's only hello.
pub struct LinkKeeper {
    link: Link,
    task: JoinHandle<()>,
    stop: oneshot::Sender<()>,
    /// Whether a first snapshot was taken and its owner called after it.
    first_snapshot: watch::Receiver<bool>,
    /// The reader of the link's pushes, where its host started one
    /// ([`Self::read_pushes`]).
    reader: Option<PushReader>,
    /// The cells the keeper handed out ([`Self::under_controller`]).
    cells: Cells,
}

impl LinkKeeper {
    /// Starts the task. The watch alone writes `store`'s rows from here,
    /// through `objects`, the holder of the owner's worker objects over
    /// that store: the object of a row stands when its event returns. The
    /// task calls `after_event` after each event the store takes at a
    /// place. The objects stand by then, so the call lays nothing: it is
    /// the word the owner's readiness waits for.
    ///
    /// The task dials the link as `settings` say and, after each session's
    /// end, dials it again in place ([`Link::redial`]). It waits between
    /// two dials, a quarter second at first and then twice as long each
    /// time, up to five seconds. For 30 seconds from its start, and from
    /// the end of a session that stood five seconds, a wait is cut at one
    /// second: a controller that stops and starts again in place is dialed
    /// each second, not each five. The first wait that is cut so is longer
    /// by a part of a second that the task takes from the gateway's name,
    /// so the gateways of one controller dial it at instants of their own
    /// from there. No wait is longer than the doubling alone makes it. The
    /// task goes at once to the leader a replica names, twice in a row at
    /// most. A watch that fails while the session stands opens again on
    /// that session: the link is not dialed again for it, which would end
    /// the asks its session carries. It waits as a dial does at that
    /// instant, and the 30 seconds start again where the controller ends a
    /// watch by its word that it no longer leads.
    ///
    /// It spawns the task, so it is called inside a Tokio runtime. Dropping
    /// the keeper ends the task too, without the wait [`Self::stop`] makes.
    pub fn start<G: Generation>(
        settings: WorkerFollowerSettings,
        store: Arc<MemoryStore>,
        objects: Arc<Objects<G>>,
        after_event: impl Fn() + Send + Sync + 'static,
    ) -> Self {
        let link = Link::idle();
        let (progress, first_snapshot) = watch::channel(false);
        let kept = link.clone();
        let (task, stop) = spawned(run(settings, kept, store, objects, after_event, progress));
        Self {
            link,
            task,
            stop,
            first_snapshot,
            reader: None,
            cells: Cells::default(),
        }
    }

    /// Starts the reader of the documents the controller pushes over the
    /// keeper's link. Each push takes the pass
    /// [`apply_pushes`](crate::service::client::apply_pushes) states, over
    /// `catalog` and `denied_headers`, and `put` puts a document the pass
    /// takes in force on `engine`, the host's own, as that call's `put`
    /// does. The keeper owns the reader's life, so its host writes no
    /// thread: the reader is polled on a blocking thread of the runtime,
    /// off the threads that serve requests.
    ///
    /// The reader states the controller's count of gateways to `engine`
    /// ([`InProcess::set_hosts`]), as that call does, and says the word of
    /// a host that states one on `catalog`
    /// ([`StageRegistry::stating_hosts`]). So a pushed document's
    /// `share: auto` follows that count, whatever the catalog said that its
    /// host handed over: `engine` decides the requests its controller
    /// leaves to it at one part in the count that the controller told last.
    ///
    /// [`Self::stop`] ends the reader ahead of the keeper's task and waits
    /// for it: for one push at the most, with its pass and its apply. A
    /// push that waits behind that one is not read. A keeper dropped
    /// unstopped ends both with no wait, and a runtime's end is not held:
    /// the reader's thread is told there too. A reader that ends by
    /// itself, as where `put` panics, says so in one error line and is not
    /// started again: the document in force then stays.
    ///
    /// One reader a link: a second call starts none, drops its `put`
    /// unused and says so in one warning. The call spawns, so it is made
    /// inside a Tokio runtime, as [`Self::start`] is.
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
        let reader = PushReader::start(self.link.clone(), engine, catalog, denied_headers, put);
        self.reader = Some(reader);
    }

    /// The host's link: the one the keeper dials, there from the start. Its
    /// owner clones it for the host's asks and reports. While no session
    /// stands, an ask on it answers
    /// [`DecisionUnavailable::Ended`](crate::service::client::DecisionUnavailable::Ended)
    /// and a report waits for the next session. Before the first session a
    /// handle
    /// ([`DecisionGuard::asked`](crate::tracking::decision_guard::DecisionGuard::asked))
    /// answers a request that states a hard demand
    /// [`DecisionUnavailable::Unsent`](crate::service::client::DecisionUnavailable::Unsent)
    /// in its place: no welcome has chosen a protocol that states one.
    /// Either answer leaves the request to its host.
    ///
    /// A clone its host keeps for long holds the session up past the
    /// keeper's stop. The keeper's cell is the clone that goes at that
    /// stop ([`Self::under_controller`]).
    #[must_use]
    pub fn link(&self) -> &Link {
        &self.link
    }

    /// What the host's requests ask this keeper's controller through, in a
    /// cell ([`UnderControllerCell`]): the keeper's link and `objects`, the
    /// holder the keeper's watch writes through. The host keeps the cell
    /// where its requests read it, and each request takes its own from it
    /// ([`UnderControllerCell::get`]).
    ///
    /// The keeper empties the cell where it stops, ahead of the reader and
    /// the task ([`Self::stop`]), and where it is dropped unstopped. A
    /// request behind that finds nothing and asks no controller. One that
    /// took its own ahead of it still says its end over its clone of the
    /// link, and the session ends with the last such request.
    ///
    /// Each call hands a cell of its own over the same link: a second call
    /// is a second cell, and the keeper empties both.
    #[must_use]
    pub fn under_controller<G: Generation>(
        &mut self,
        objects: Arc<Objects<G>>,
    ) -> UnderControllerCell<G> {
        let link = self.link.clone();
        let under = Arc::new(UnderController { link, objects });
        let cell = UnderControllerCell(Arc::new(RwLock::new(Some(under))));
        let held = cell.clone();
        self.cells.0.push(Box::new(move || {
            // What the cell held is dropped outside the cell's lock.
            let _held = held.0.write().take();
        }));
        cell
    }

    /// Whether a first snapshot was taken: the store holds the workers as of
    /// a place, and the owner was called after it. It stays true once it is,
    /// whatever the watch does after.
    pub fn has_first_snapshot(&self) -> bool {
        *self.first_snapshot.borrow()
    }

    /// Empties each cell the keeper handed out first
    /// ([`Self::under_controller`]): a request behind this call asks no
    /// controller. Then ends the reader of the pushes, where its host
    /// started one, and waits for it ([`Self::read_pushes`]): the answer
    /// to a push it holds rides a session the task still keeps. Then ends
    /// the task and waits for it. A session that stands is dialed no more,
    /// and ends with the link's last clone: a request in flight still says
    /// its end.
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

/// A [`LinkKeeper`] under the name a host started before the keeper stood.
/// It is the same task, and it keeps the link to itself: a host that asks
/// its controller for decisions starts the keeper and takes its link
/// ([`LinkKeeper::link`]). A session the host holds beside the follower
/// under the same name does not last: the controller holds one session
/// under a name, and the follower dials again where its own ends, so the
/// two end each other in turn.
pub struct WorkerFollower(LinkKeeper);

impl WorkerFollower {
    /// Starts a keeper's task with the same arguments
    /// ([`LinkKeeper::start`]). It spawns the task, so it is called inside
    /// a Tokio runtime. Dropping the follower ends the task too, without
    /// the wait [`Self::stop`] makes.
    pub fn start<G: Generation>(
        settings: WorkerFollowerSettings,
        store: Arc<MemoryStore>,
        objects: Arc<Objects<G>>,
        after_event: impl Fn() + Send + Sync + 'static,
    ) -> Self {
        Self(LinkKeeper::start(settings, store, objects, after_event))
    }

    /// Whether a first snapshot was taken
    /// ([`LinkKeeper::has_first_snapshot`]).
    pub fn has_first_snapshot(&self) -> bool {
        self.0.has_first_snapshot()
    }

    /// Ends the task and waits for it ([`LinkKeeper::stop`]).
    pub async fn stop(self) {
        self.0.stop().await;
    }
}

fn next_delay(delay: Duration) -> Duration {
    (delay * 2).min(MAX_RETRY)
}

/// The gateway's own part of a second: the thousandths of one that the
/// fingerprint of its name leaves. Two gateways of two names take two
/// parts, and one gateway takes the same part each time.
fn part_of(gateway_id: &str) -> Duration {
    Duration::from_millis(fingerprint(gateway_id.as_bytes()) % 1000)
}

/// The keeper's waits between two dials of its link, and between two
/// watches on a session that stands.
///
/// A wait is [`FIRST_RETRY`] at first and doubles behind each dial that
/// fails, up to [`MAX_RETRY`]: a controller that stays away is dialed once
/// in that long. For [`QUICK_FOR`] from the keeper's start, and from the
/// end of a session that stood, a wait is cut at [`QUICK_RETRY`]: a
/// controller that stops and starts again in place is dialed once in that
/// long instead. A wait that begins later doubles on from the cut.
///
/// A watch that fails while its session stands waits by the same rule
/// ([`kept`]). Such a time starts too where the controller ends a watch
/// by its word that it no longer leads ([`lead_lost`]). A leader whose
/// lease renewal lands late ends each watch so and leads again with its
/// next renewal: the list it then tells is asked for once in a second,
/// not once in the wait that a long absence left. Each such word starts
/// the time again, however short the watch stood: a leader that takes a
/// watch and loses its lead over and over is asked once in a second for
/// as long as it does.
///
/// A session stood where it ended [`MAX_RETRY`] or longer behind its
/// welcome. One that ended sooner starts no such time: a controller that
/// welcomes each session and ends it at once is dialed as one that refuses
/// each, by the doubling alone once the time that ran is over.
///
/// The first wait that each such time cuts is longer by the gateway's own
/// part of a second ([`part_of`]). A controller that stops ends the
/// sessions of all its gateways at one instant: from that wait on each
/// gateway dials at an instant of its own, so the controller that answers
/// next is not asked by all of them at once. A wait that is not cut takes
/// no part, and a cut one with its part is under two seconds, where the
/// doubling made it two or more: no wait is longer than the doubling
/// alone makes it.
struct Waits {
    /// The next wait as the doubling makes it. A watch that ends with no
    /// place while its session stands waits by it and doubles it too
    /// ([`follow`]), and a watch event at a place starts it again.
    delay: Duration,
    /// The instant up to which a wait is cut at [`QUICK_RETRY`].
    quick_until: Instant,
    /// The gateway's own part of a second.
    part: Duration,
    /// Whether the time that runs has its part still: its first wait that
    /// is cut takes it.
    spread: bool,
}

impl Waits {
    /// The waits of the keeper of `gateway_id`, which starts at `now`.
    fn of(gateway_id: &str, now: Instant) -> Self {
        Self {
            delay: FIRST_RETRY,
            quick_until: now + QUICK_FOR,
            part: part_of(gateway_id),
            spread: true,
        }
    }

    /// A session that was welcomed at `welcomed` ended at `now`.
    fn ended(&mut self, welcomed: Instant, now: Instant) {
        if now.saturating_duration_since(welcomed) >= MAX_RETRY {
            self.quick_from(now);
        }
    }

    /// A quick time starts at `now`: behind the end of a session that
    /// stood, and where the controller ended a watch by its word that it
    /// no longer leads.
    fn quick_from(&mut self, now: Instant) {
        self.quick_until = now + QUICK_FOR;
        self.spread = true;
    }

    /// The wait that begins at `now`, behind a dial that failed, a session
    /// that ended or a watch that failed while its session stands: the
    /// doubling's, cut at [`QUICK_RETRY`] where
    /// `now` is inside a quick time, and longer by the part where it is
    /// the first that this time cuts. The doubling goes on from the wait
    /// as it was cut, without the part.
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

    /// A watch event came at a place: the doubling starts again at
    /// [`FIRST_RETRY`].
    fn start_again(&mut self) {
        self.delay = FIRST_RETRY;
    }

    /// The wait behind a watch that ended with no place, as the doubling
    /// makes it.
    fn doubling(&self) -> Duration {
        self.delay
    }

    /// The wait behind a watch that ended with no place ran to its end: the
    /// doubling goes on from it. A wait that its session's end cut short
    /// leaves the doubling where it stood.
    fn double(&mut self) {
        self.delay = next_delay(self.delay);
    }
}

/// The leaders followed at once, one after another, before the watch holds a
/// place again. Two replicas that name each other would else be dialed in a
/// loop with no wait.
const REDIRECTS: u32 = 2;

/// The leader `error` names, where the next dial goes to it at once: a
/// replica that does not lead named one, and fewer than [`REDIRECTS`] were
/// followed since the watch last held a place.
fn named_leader(error: &DialError, followed: u32) -> Option<&str> {
    let Some(Error::NotLeader(leader)) = of_client(error) else {
        return None;
    };
    (!leader.is_empty() && followed < REDIRECTS).then_some(leader.as_str())
}

/// The client's own error in `error`: a dial's, or the end of a session as
/// its link kept it. None where a TLS file or the endpoint failed.
fn of_client(error: &DialError) -> Option<&Error> {
    match error {
        DialError::Client(told) => Some(told),
        DialError::Session(ended) => Some(ended.as_ref()),
        DialError::File { .. } | DialError::Endpoint(_) => None,
    }
}

/// Whether `error` is the end of a session that a newer session under the
/// gateway's name took the place of: the controller's `ABORTED`, in the
/// controller's own words ([`SESSION_REPLACED`]). Another gateway states
/// this one's name, and each ends the other's session where it dials. The
/// words tell it: a controller answers `ABORTED` for other ends too. A
/// controller whose build says other words reads as any other end.
fn replaced(error: &DialError) -> bool {
    let Some(Error::Status(status)) = of_client(error) else {
        return false;
    };
    status.code() == Code::Aborted && status.message() == SESSION_REPLACED
}

/// Whether `error` is the end of a watch that its controller took and then
/// ended because it no longer leads under the watch's term: the
/// controller's `ABORTED`, in the controller's own words
/// ([`WATCH_LEAD_LOST`]). A leader whose lease renewal lands late ends each
/// watch so, with its sessions standing, and leads again with its next
/// renewal. The words tell it: a controller answers `ABORTED` for other
/// ends too. A controller whose build says other words reads as any other
/// end, and the watch waits as every failed watch does.
fn lead_lost(error: &Error) -> bool {
    let Error::Status(status) = error else {
        return false;
    };
    status.code() == Code::Aborted && status.message() == WATCH_LEAD_LOST
}

/// The keeper's loop. Each turn dials `link`'s next session and follows the
/// watch on it until that session ends. Between two turns it waits
/// ([`Waits`]), but ahead of a leader that a replica named: the next turn
/// dials that leader at once.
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
    let mut redirect: Option<String> = None;
    // The leaders followed at once since the watch last held a place.
    let mut followed = 0;
    loop {
        let address = redirect.as_deref().unwrap_or(&settings.address);
        let error = match settings.redial(&link, address).await {
            Ok(()) => {
                let welcomed = Instant::now();
                let (after, told) = (&after_event, &progress);
                let ended = kept(&link, &mut watcher, after, told, &mut waits, &mut followed).await;
                waits.ended(welcomed, Instant::now());
                ended
            }
            Err(error) => error,
        };
        if let Some(leader) = named_leader(&error, followed) {
            followed += 1;
            redirect = Some(leader.to_owned());
            continue;
        }
        let delay = waits.next(Instant::now());
        if replaced(&error) {
            warn!(
                address,
                gateway_id = %settings.gateway_id,
                error = %with_sources(&error),
                ?delay,
                "Retrying the controller's worker watch: another gateway states this gateway's \
                 name to the controller, and each ends the other's session in turn. Give each \
                 gateway a name of its own: an SMG gateway's is its host name and its listen port"
            );
        } else {
            warn!(address, error = %with_sources(&error), ?delay, "Retrying the controller's worker watch");
        }
        sleep(delay).await;
        redirect = None;
        followed = 0;
    }
}

/// Follows the watch on `link`'s session until that session ends, and
/// answers why it ended. A watch that fails while the session stands opens
/// again on it, behind the wait a dial takes at that instant ([`Waits`]).
/// One that its controller ended by its word that it no longer leads
/// starts a quick time first ([`lead_lost`]).
async fn kept<G: Generation>(
    link: &Link,
    watcher: &mut Watcher<G>,
    after_event: &impl Fn(),
    progress: &watch::Sender<bool>,
    waits: &mut Waits,
    followed: &mut u32,
) -> DialError {
    let mut closed = pin!(link.closed());
    loop {
        let error = tokio::select! {
            biased;
            () = &mut closed => break,
            error = follow(link, watcher, after_event, progress, waits, followed) => error,
        };
        // A watch the session's end took with it is that end's to tell.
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

/// Follows the watch on `link`'s channel until a watch fails, and answers
/// that error. A watch that ends with none opens again after the place the
/// watcher holds: at once where the stream brought it to a place, behind
/// the wait where it did not.
///
/// One stream that brought no place is followed at once all the same: one
/// its controller ended by its own word to start again
/// ([`opens_at_once`]). A leader that held the watch while its list of
/// workers was unproven says that word where the list is proven, and
/// decides from that instant. Each answer then names a row of the new
/// list, which this host holds only behind the next stream's snapshot.
///
/// Each event is taken with the link in hand
/// ([`next_lifting`](crate::service::watcher::WatchStream::next_lifting)):
/// where the host says its breaker vetoes over the link, the veto of a
/// worker whose breaker lets a request through again is lifted behind the
/// lay of that worker's event, or of a snapshot's last page. Behind the
/// same lay the link is told the key of each row that entered the list or
/// left it: its next hello states that key beside the worker of a lease
/// and of a pin.
async fn follow<G: Generation>(
    link: &Link,
    watcher: &mut Watcher<G>,
    after_event: &impl Fn(),
    progress: &watch::Sender<bool>,
    waits: &mut Waits,
    followed: &mut u32,
) -> Error {
    // Whether a stream since the last place brought none and was followed
    // at once, behind its controller's word.
    let mut told = false;
    loop {
        let mut following = match watcher.open_on(link).await {
            Ok(following) => following,
            Err(error) => return error,
        };
        // Whether this stream brought the watcher to a place. One that ends
        // before it does is opened again after the wait, so a snapshot that
        // cannot land does not spin. One its controller ended by its own word
        // to start again goes at once instead, one time ([`opens_at_once`]).
        let mut placed = false;
        // Why the watcher lost its place on this stream, where it did.
        let mut lost_by = None;
        loop {
            // Behind each event's lay the link's breaker veto is lifted on
            // a worker whose breaker lets a request through again.
            match following.next_lifting(link).await {
                Ok(true) => {}
                // The controller ended the stream with no error: the next
                // one goes on after the place.
                Ok(false) => break,
                Err(WatchStreamEnd::Lost(lost)) => {
                    warn!(?lost, "Lost the controller's worker watch position");
                    lost_by = Some(lost);
                    break;
                }
                Err(WatchStreamEnd::Client(error)) => return error,
            }
            if following.watcher().at().is_some() {
                // The store and the worker objects hold the fleet as of a
                // place. The owner is told, and only then does readiness
                // hear of a fleet.
                after_event();
                placed = true;
                waits.start_again();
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

/// Whether the stream after one that ended is opened with no wait. `placed`
/// says the ended stream brought the watcher to a place, `lost` why the
/// watcher lost its place on it, where it did, and `told` that a stream
/// since the last place brought none and was followed at once.
///
/// A stream that brought a place is followed at once. So is one that
/// brought none where its controller ended it by its own word to start
/// again ([`WatchPositionLost::Required`]), once: the list that word
/// names is the next stream's snapshot. Each later such stream waits
/// until one brings a place, as every other stream that brought no place
/// does: a snapshot that cannot land does not spin.
fn opens_at_once(placed: bool, lost: Option<WatchPositionLost>, told: bool) -> bool {
    placed || (!told && lost == Some(WatchPositionLost::Required))
}

#[cfg(test)]
#[path = "../../tests/unit/service/worker_follower/tests.rs"]
mod tests;

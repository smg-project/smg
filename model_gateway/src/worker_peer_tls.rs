//! The dial of `grpcs://` workers: its files are read at start-up and again whenever they change.
//! Routing follows the rules by the worker's status ([`follow`]): the read that refuses a worker
//! takes it out of service. Its health probes put it back; a worker whose health checks are off has
//! none, and is put back by the first call its engine answers (`readmit`).

use std::{
    collections::HashMap,
    fmt,
    sync::{
        atomic::{AtomicBool, AtomicU64, Ordering},
        Arc, Weak,
    },
    time::Duration,
};

use openai_protocol::worker::WorkerStatus;
use parking_lot::Mutex;
use smg_grpc_client::{require_tls, set_tls_dial, unset_tls_dial, TLS_ALPN};
use smg_peer_tls::{Names, PeerTrust, Watch, POST_QUANTUM};
use smg_worker::{
    health::liveness,
    identity::{
        basic::Worker,
        url_door::{set_door_settings, unset_door_settings},
    },
    registry::{event::WorkerEvent, WorkerId},
    runtime::WorkerRuntime,
};
use tokio::{
    runtime::Handle,
    sync::{broadcast, watch},
    time::{sleep, timeout},
};
use tracing::{debug, info, warn};

use crate::{
    config::RouterConfig,
    routers::{
        common::snapshot::WorkerRegistry,
        grpc::backend_client::{is_no_health_answer, refused_backs},
    },
};

type Waiting = HashMap<WorkerId, Wait>;

#[derive(Debug)]
struct Wait {
    number: u64,
    worker: Weak<dyn Worker>,
    puts_back: Arc<AtomicBool>,
}

#[derive(Debug)]
struct Waits {
    /// Each wait holds a receiver, which keeps what it saw last: a change that lands while the wait
    /// dials is heard when the dial is over.
    changed: watch::Sender<()>,
    /// A worker has one wait, under its id. The mesh states a worker ready at each of its passes: a
    /// wait for each turn would pile up, each dialling the same engine.
    waiting: Mutex<Waiting>,
    begun: AtomicU64,
}

impl Waits {
    fn new() -> Self {
        Self {
            changed: watch::Sender::new(()),
            waiting: Mutex::new(HashMap::new()),
            begun: AtomicU64::new(0),
        }
    }

    fn rules_changed(&self) {
        self.changed.send_replace(());
    }

    /// Counts a wait for `worker` unless one dials it already. The caller holds the worker's lock
    /// and takes the worker out as it lets go: a wait looks at its worker under the same lock
    /// ([`Counted::is_over`]), so it never sees the worker ready between the count and the write.
    fn begins(self: &Arc<Self>, id: &WorkerId, worker: &Arc<dyn Worker>) -> Option<Counted> {
        self.counts(id, worker, true)
    }

    /// A wait for a worker laid in the place of one whose wait ran. It puts no worker back: whoever
    /// laid the worker there stated its status. The caller holds the worker's lock.
    fn passes_to(self: &Arc<Self>, id: &WorkerId, worker: &Arc<dyn Worker>) -> Option<Counted> {
        self.counts(id, worker, false)
    }

    fn counts(
        self: &Arc<Self>,
        id: &WorkerId,
        worker: &Arc<dyn Worker>,
        puts_back: bool,
    ) -> Option<Counted> {
        let own = Arc::downgrade(worker);
        let mut waiting = self.waiting.lock();
        if let Some(wait) = waiting
            .get(id)
            .filter(|wait| Weak::ptr_eq(&wait.worker, &own))
        {
            if puts_back {
                wait.puts_back.store(true, Ordering::Release);
            }
            return None;
        }
        let number = self.begun.fetch_add(1, Ordering::Relaxed);
        let puts_back = Arc::new(AtomicBool::new(puts_back));
        waiting.insert(
            id.clone(),
            Wait {
                number,
                worker: own,
                puts_back: Arc::clone(&puts_back),
            },
        );
        Some(Counted {
            waits: Arc::downgrade(self),
            id: id.clone(),
            number,
            runtime: worker.runtime_state(),
            puts_back,
            ended: AtomicBool::new(false),
        })
    }
}

/// One wait, as [`Waits`] counts it, known by its number. The count goes when this value does: one
/// that outlived its wait would keep every later wait away from the worker.
#[derive(Debug)]
struct Counted {
    waits: Weak<Waits>,
    id: WorkerId,
    number: u64,
    runtime: Option<Arc<WorkerRuntime>>,
    puts_back: Arc<AtomicBool>,
    ended: AtomicBool,
}

impl Counted {
    /// Whether the status is this wait's to write: the rules took the worker out, and no other has
    /// stated it ready with a certificate that passes since. After that the mesh may take the
    /// worker out for its health, and a wait that put it back would undo that.
    fn puts_back(&self) -> bool {
        self.puts_back.load(Ordering::Acquire)
    }

    /// The caller holds the worker's lock. Whoever takes the worker out after this step finds no
    /// wait and starts one.
    fn ends(&self) {
        self.ended.store(true, Ordering::Release);
        self.forget();
    }

    /// The worker is looked at under the lock it is taken out under. A look outside it could fall
    /// between the count of a wait and the write of the status, and end the wait: the worker would
    /// be out of service with no wait to put it back.
    fn is_over(&self, registry: &WorkerRegistry, worker: &Arc<dyn Worker>) -> bool {
        if self.ended.load(Ordering::Acquire) {
            return true;
        }
        let over = under_its_lock(registry, &self.id, worker, |standing| {
            let over = !self.still_waits(standing, worker);
            if over {
                self.forget();
            }
            (over, None)
        });
        over.unwrap_or_else(|| {
            self.forget();
            true
        })
    }

    /// Whether `worker` is still for this wait to ask: it stands under its id, out of service or
    /// ready. The caller holds the worker's lock. One stated ready with a certificate that passes
    /// has not answered this wait yet: the wait goes on, and writes no status from here on.
    fn still_waits(&self, standing: &Arc<dyn Worker>, worker: &Arc<dyn Worker>) -> bool {
        if !Arc::ptr_eq(standing, worker) {
            return false;
        }
        match (worker.status(), worker.peer_refusal()) {
            (WorkerStatus::NotReady, _) | (WorkerStatus::Ready, Some(_)) => true,
            (WorkerStatus::Ready, None) => {
                self.puts_back.store(false, Ordering::Release);
                true
            }
            _ => false,
        }
    }

    /// A wait for the worker laid in the place of this wait's (`was`). An update lays a worker
    /// under the same id that takes on the runtime of the one it replaces: its status, its veto and
    /// its circuit breaker. With its health checks off no probe asks it, so its engine is asked
    /// here.
    fn successor(
        &self,
        registry: &WorkerRegistry,
        was: &Weak<dyn Worker>,
    ) -> Option<(Self, Arc<dyn Worker>)> {
        let waits = self.waits.upgrade()?;
        let runtime = self.runtime.as_ref()?;
        let standing = registry.get(&self.id)?;
        let shares = standing
            .runtime_state()
            .is_some_and(|its| Arc::ptr_eq(&its, runtime));
        if Weak::ptr_eq(was, &Arc::downgrade(&standing))
            || !shares
            || !standing.metadata().health_config.disable_health_check
        {
            return None;
        }
        let counted = under_its_lock(registry, &self.id, &standing, |stands| {
            let counted = Arc::ptr_eq(stands, &standing)
                .then(|| waits.passes_to(&self.id, &standing))
                .flatten();
            (counted, None)
        });
        counted.flatten().map(|counted| (counted, standing))
    }

    /// Another wait, counted under the same id since, is left.
    fn forget(&self) {
        let Some(waits) = self.waits.upgrade() else {
            return;
        };
        let mut waiting = waits.waiting.lock();
        if waiting
            .get(&self.id)
            .is_some_and(|wait| wait.number == self.number)
        {
            waiting.remove(&self.id);
        }
    }
}

impl Drop for Counted {
    fn drop(&mut self) {
        self.forget();
    }
}

/// The gateway's rules for `grpcs://` workers, for as long as it serves. [`Self::start`] sets the
/// process's dial, door settings and requirement of TLS, and they go when this value does: a start
/// that failed after this one leaves a process that can start a gateway again.
#[derive(Debug)]
pub struct WorkerPeerRules {
    trust: PeerTrust,
    _watch: Watch,
}

impl Drop for WorkerPeerRules {
    fn drop(&mut self) {
        unset_tls_dial();
        unset_door_settings();
    }
}

impl WorkerPeerRules {
    /// `None` where `config` does not hold every part of the dial.
    pub fn start(config: &RouterConfig) -> Result<Option<Self>, String> {
        let Some(settings) = config.worker_peer_tls() else {
            return Ok(None);
        };
        let names = Names::one_of(&settings.names)
            .map_err(|error| format!("--worker-peer-names: {error}"))?;
        let trust = PeerTrust::load(settings.files)
            .map_err(|error| format!("the TLS files of grpcs:// workers: {error}"))?;
        let dial = trust
            .connector(names, TLS_ALPN)
            .map_err(|error| format!("the TLS dial of grpcs:// workers: {error}"))?;
        set_tls_dial(dial).map_err(|error| format!("grpcs:// workers: {error}"))?;
        let watch = trust.watch();
        let rules = Self {
            trust,
            _watch: watch,
        };
        // A second statement of the same settings changes nothing.
        let _ = set_door_settings(config.door_settings());
        if config.require_peer_tls {
            require_tls();
        }
        info!(
            names = ?settings.names,
            plain_workers_refused = config.require_peer_tls,
            post_quantum_key_exchange = POST_QUANTUM,
            "grpcs:// workers are on: TLS 1.3 with the gateway's certificate, each worker's \
             checked by the trust roots, its name and the serial lists"
        );
        Ok(Some(rules))
    }

    pub fn follow(&self, registry: &Arc<WorkerRegistry>) {
        follow(&self.trust, registry);
    }
}

/// Each read of the files that changes the rules takes out the ready workers it refuses before it
/// returns, and a worker that turns ready while refused is taken out again. Outside a tokio runtime
/// the rules' own changes are followed and no more.
pub fn follow(trust: &PeerTrust, registry: &Arc<WorkerRegistry>) {
    let waits = Arc::new(Waits::new());
    match Handle::try_current() {
        Ok(runtime) => {
            runtime.spawn(keep_refused_out(
                registry.subscribe_events(),
                refused_backs(),
                Arc::downgrade(registry),
                Arc::downgrade(&waits),
                waits.changed.subscribe(),
            ));
        }
        Err(_) => warn!(
            "no runtime is here to watch the worker registry by: a worker stated ready while \
             its certificate is refused stays in routing until the rules change"
        ),
    }
    let registry = Arc::downgrade(registry);
    trust.on_change(move || {
        if let Some(registry) = registry.upgrade() {
            waits.rules_changed();
            demote_refused(&registry, &waits);
        }
    });
}

/// Takes out again each worker that turns ready while this side refuses its certificate: an update
/// of a worker whose health checks are off, a registration that adopts a connection, and each pass
/// of the mesh state one ready. A refusal of an engine behind a host's connection is no event of
/// the registry: it is a change of `backs`, and every worker is looked at.
async fn keep_refused_out(
    mut events: broadcast::Receiver<WorkerEvent>,
    mut backs: watch::Receiver<()>,
    registry: Weak<WorkerRegistry>,
    waits: Weak<Waits>,
    mut rules: watch::Receiver<()>,
) {
    loop {
        let event = tokio::select! {
            event = events.recv() => Some(event),
            Ok(()) = backs.changed() => None,
            () = async { while rules.changed().await.is_ok() {} } => return,
        };
        let (Some(registry), Some(waits)) = (registry.upgrade(), waits.upgrade()) else {
            return;
        };
        match event {
            Some(Ok(
                WorkerEvent::StatusChanged {
                    worker_id,
                    worker,
                    new_status: WorkerStatus::Ready,
                    ..
                }
                | WorkerEvent::Registered { worker_id, worker }
                | WorkerEvent::Replaced {
                    worker_id,
                    new: worker,
                    ..
                },
            )) => demote_if_refused(&registry, &waits, &worker_id, &worker),
            Some(Ok(WorkerEvent::StatusChanged { .. } | WorkerEvent::Removed { .. })) => {}
            None | Some(Err(broadcast::error::RecvError::Lagged(_))) => {
                demote_refused(&registry, &waits);
            }
            Some(Err(broadcast::error::RecvError::Closed)) => return,
        }
    }
}

/// Takes out of service every ready worker whose certificate the gateway refuses. Its status goes
/// to not ready, so its probes go on; one whose health checks are off is dialled by [`readmit`]. A
/// worker that holds no connection has shown no certificate, and is refused at its next dial.
fn demote_refused(registry: &Arc<WorkerRegistry>, waits: &Arc<Waits>) {
    for (id, worker) in registry.get_all_with_ids() {
        demote_if_refused(registry, waits, &id, &worker);
    }
}

/// [`demote_refused`] for one worker. Another may stand under `id` by now, with the same status and
/// revision, so the worker is known by itself, under its lock, where its status and this side's
/// refusal are read in one step with the write ([`under_its_lock`]).
fn demote_if_refused(
    registry: &Arc<WorkerRegistry>,
    waits: &Arc<Waits>,
    id: &WorkerId,
    worker: &Arc<dyn Worker>,
) {
    let health = &worker.metadata().health_config;
    let runtime = Handle::try_current();
    // Only where a wait can start: one counted and never started would keep every later one away.
    let dialled_here = health.disable_health_check && runtime.is_ok();
    let taken_out = under_its_lock(registry, id, worker, |standing| {
        if !Arc::ptr_eq(standing, worker) || standing.status() != WorkerStatus::Ready {
            return (None, None);
        }
        let Some(refusal) = standing.peer_refusal() else {
            return (None, None);
        };
        // Counted under the lock a replacement takes too: a count that landed after another worker
        // was laid here would take that worker's place.
        let counted = dialled_here.then(|| waits.begins(id, worker)).flatten();
        (Some((refusal, counted)), Some(WorkerStatus::NotReady))
    });
    let Some((refusal, counted)) = taken_out.flatten() else {
        return;
    };
    if dialled_here && counted.is_none() {
        debug!(
            worker = worker.redacted_url(),
            refusal,
            "the worker was stated ready while its certificate is refused still: \
             it is out of service again, and the wait that dials it goes on"
        );
        return;
    }
    warn!(
        worker = worker.redacted_url(),
        refusal,
        "the worker's certificate does not pass the rules of grpcs:// workers: \
         it is out of service until it passes them and its engine answers"
    );
    if !health.disable_health_check {
        return;
    }
    let (Ok(runtime), Some(counted)) = (runtime, counted) else {
        warn!(
            worker = worker.redacted_url(),
            "the worker's health checks are off and no runtime is here to dial it by: \
             it stays out of service"
        );
        return;
    };
    runtime.spawn(readmit(
        Arc::downgrade(registry),
        Arc::downgrade(worker),
        counted,
        waits.changed.subscribe(),
        interval_of(worker),
    ));
}

/// Runs `step` on the worker that stands under `id`, under its lock, and writes the status `step`
/// asks for; `None` where none stands there, or one that shares nothing with `worker`. A revision
/// the mesh raised between the read here and the lock is read again: a dropped step would leave a
/// refused worker in routing.
fn under_its_lock<T>(
    registry: &WorkerRegistry,
    id: &WorkerId,
    worker: &Arc<dyn Worker>,
    step: impl Fn(&Arc<dyn Worker>) -> (T, Option<WorkerStatus>),
) -> Option<T> {
    loop {
        if let Some((answer, _)) = registry.apply_if_revision(id, worker.revision(), &step) {
            return Some(answer);
        }
        let stands = registry
            .get(id)
            .is_some_and(|standing| Arc::ptr_eq(&standing, worker));
        if !stands {
            return None;
        }
    }
}

/// Puts back in service a worker that [`demote_refused`] took out and whose health checks are off:
/// its engine is asked at each change of the rules and every `every`, and the first call it answers
/// makes the worker ready again. A handshake that passes is not enough: in TLS 1.3 it is over
/// before the engine has read the gateway's certificate.
async fn readmit(
    registry: Weak<WorkerRegistry>,
    mut demoted: Weak<dyn Worker>,
    mut counted: Counted,
    mut changed: watch::Receiver<()>,
    mut every: Duration,
) {
    let mut said = false;
    loop {
        tokio::select! {
            // With the rules gone no change comes: the interval alone.
            heard = changed.changed() => if heard.is_err() {
                sleep(every).await;
            },
            () = sleep(every) => {}
        }
        let Some(registry) = registry.upgrade() else {
            return;
        };
        let Some(worker) = asked_next(&registry, &mut counted, &mut demoted) else {
            return;
        };
        every = interval_of(&worker);
        // What the engine answers is not weighed: the worker's health checks are off.
        match engine_answers(&worker).await {
            Ok(()) => {
                if put_back(&registry, &counted, &worker) == Dialled::PutBack {
                    info!(
                        worker = worker.redacted_url(),
                        "the worker's certificate passes the rules of grpcs:// workers again: \
                         it is back in service"
                    );
                }
            }
            Err(why) => said = says_no_answer(&worker, &why, every, said),
        }
        if asked_next(&registry, &mut counted, &mut demoted).is_none() {
            return;
        }
    }
}

fn interval_of(worker: &Arc<dyn Worker>) -> Duration {
    Duration::from_secs(worker.metadata().health_config.check_interval_secs.max(1))
}

/// The worker a wait asks at its next round: `demoted`, or the worker laid in its place, with
/// `counted` and `demoted` its own from here on. `None` where the wait is over.
fn asked_next(
    registry: &WorkerRegistry,
    counted: &mut Counted,
    demoted: &mut Weak<dyn Worker>,
) -> Option<Arc<dyn Worker>> {
    if let Some(worker) = demoted.upgrade() {
        if !counted.is_over(registry, &worker) {
            return Some(worker);
        }
    }
    let (next, standing) = counted.successor(registry, demoted)?;
    *counted = next;
    *demoted = Arc::downgrade(&standing);
    Some(standing)
}

#[derive(Debug)]
enum NoAnswer {
    NoConnection(String),
    Ended(tonic::Status),
    TimedOut(Duration),
}

impl fmt::Display for NoAnswer {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NoConnection(reason) => write!(f, "no connection to ask on: {reason}"),
            Self::Ended(status) => write!(
                f,
                "the call ended with its connection ({:?}): {}",
                status.code(),
                status.message()
            ),
            Self::TimedOut(within) => {
                write!(f, "the call got no answer within {} s", within.as_secs())
            }
        }
    }
}

/// Answers whether the warning of a round that got no answer is said from here on. Once a handshake
/// passed, an engine that gives no answer is news: one warning, then debug lines, until this side
/// refuses the worker again.
fn says_no_answer(worker: &Arc<dyn Worker>, why: &NoAnswer, every: Duration, said: bool) -> bool {
    if let Some(refusal) = worker.peer_refusal() {
        debug!(
            worker = worker.redacted_url(),
            refusal,
            reason = %why,
            "the worker's certificate is refused still: it is dialled again"
        );
        return false;
    }
    if said {
        debug!(
            worker = worker.redacted_url(),
            reason = %why,
            "the worker's engine is silent still: it is asked again"
        );
    } else {
        warn!(
            worker = worker.redacted_url(),
            reason = %why,
            asked_every_secs = every.as_secs(),
            "the worker's certificate passes the rules of grpcs:// workers and its engine \
             gave the gateway no answer: it is asked again until it answers"
        );
    }
    true
}

/// Asks the engine of `worker` for an answer: its health call, within the worker's health timeout.
/// An answer is the engine's verdict, of either kind, or its own refusal of the call:
/// `PERMISSION_DENIED` from an engine whose method list holds no health check. No answer is a call
/// that ended with its connection ([`is_no_health_answer`]).
async fn engine_answers(worker: &Arc<dyn Worker>) -> Result<(), NoAnswer> {
    let engine = match worker.engine_connection().await {
        Ok(Some(engine)) => engine,
        Ok(None) => return Err(NoAnswer::NoConnection("the worker has none".to_string())),
        Err(error) => return Err(NoAnswer::NoConnection(error.to_string())),
    };
    let within = Duration::from_secs(worker.metadata().health_config.timeout_secs.max(1));
    match timeout(within, engine.health_answer()).await {
        Ok(Err(status)) if is_no_health_answer(&status) => Err(NoAnswer::Ended(status)),
        Ok(_) => Ok(()),
        Err(_) => Err(NoAnswer::TimedOut(within)),
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Dialled {
    PutBack,
    Waits,
    Moved,
}

/// The engine's answer counts as a health probe that passed where `worker` stands under its id and
/// this side no longer refuses it: a worker laid in its place takes on its veto and breaker and may
/// use another connection. The worker is ready again if the status is this wait's to write. All is
/// read under the worker's lock, and the wait ends in the same step.
fn put_back(registry: &WorkerRegistry, counted: &Counted, worker: &Arc<dyn Worker>) -> Dialled {
    let dialled = under_its_lock(registry, &counted.id, worker, |standing| {
        if !Arc::ptr_eq(standing, worker) {
            counted.ends();
            return (Dialled::Moved, None);
        }
        let status = standing.status();
        if standing.peer_refusal().is_some() {
            if matches!(status, WorkerStatus::NotReady | WorkerStatus::Ready) {
                return (Dialled::Waits, None);
            }
            counted.ends();
            return (Dialled::Moved, None);
        }
        liveness::on_probe_passed(standing);
        counted.ends();
        if status == WorkerStatus::NotReady && counted.puts_back() {
            (Dialled::PutBack, Some(WorkerStatus::Ready))
        } else {
            (Dialled::Moved, None)
        }
    });
    dialled.unwrap_or_else(|| {
        counted.ends();
        Dialled::Moved
    })
}

#[cfg(test)]
#[path = "../tests/unit/worker_peer_tls/tests.rs"]
mod tests;

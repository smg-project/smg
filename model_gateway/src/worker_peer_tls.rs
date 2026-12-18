//! The dial of `grpcs://` workers: the gateway's own certificate and key
//! (`--client-cert-path`, `--client-key-path`), the trust roots
//! (`--ca-cert-paths`), the names a worker's certificate may carry
//! (`--worker-peer-names`), and the two files of serial numbers
//! (`--worker-deny-list-path`, `--worker-allow-list-path`).
//!
//! The files are read at start-up, and a start with files that do not read
//! is refused. They are read again whenever they change, without a restart
//! and without `--secrets-auto-reload`: the lists are how a worker is turned
//! away while the gateway serves. A worker that no longer passes loses its
//! connection at once. Files that stop reading leave the rules in use for
//! 10 seconds, the time a writer has to finish a set it writes file by
//! file, and admit no worker after that until they read again.
//!
//! Routing follows the rules by the worker's status ([`follow`]). The read
//! of the files that refuses a worker takes it out of service before it
//! returns, as a failed health probe does at its threshold: no policy
//! chooses it, and neither does the fallback for a pool whose every worker
//! is vetoed. Its health probes dial under the rules in use, so the first
//! probes that pass put it back. A worker whose health checks are off has
//! no probe: its engine is asked here instead, at each change of the rules
//! and at its health check interval, and the first call the engine answers
//! puts it back (`readmit`), whatever the answer: it was in service
//! unasked before. A model left with no worker for this reason answers
//! 503 `no_trusted_workers`.
//!
//! A worker may be stated ready while its certificate is still refused: an
//! update of a worker whose health checks are off does that, whatever the
//! worker was. So does the mesh, at each of its passes, for a worker another
//! gateway owns and calls healthy. The registry tells each such turn, and
//! the worker is taken out again (`keep_refused_out`). The wait that dials
//! it stays the one it was: a worker has one wait, however often it is
//! taken out (`Waits`).
//!
//! A wait goes on until its worker's engine answers, whoever states the
//! worker's status meanwhile. One whose worker another put in service, with
//! a certificate that passes, writes no status from then on and asks on:
//! the answer is owed still (`Counted::puts_back`). A worker laid in the
//! place of one that waits, over the same runtime, is asked in its stead
//! (`Counted::successor`).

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
use smg_grpc_client::{is_transport_failure, require_tls, set_tls_dial, unset_tls_dial, TLS_ALPN};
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
    routers::{common::snapshot::WorkerRegistry, grpc::backend_client::refused_backs},
};

/// The waits that run, each under its worker's id.
type Waiting = HashMap<WorkerId, Wait>;

/// A wait that runs, as [`Waits`] holds it.
#[derive(Debug)]
struct Wait {
    /// The number of the wait ([`Counted`]).
    number: u64,
    /// The worker it asks.
    worker: Weak<dyn Worker>,
    /// Whether it puts its worker back ([`Counted::puts_back`]).
    puts_back: Arc<AtomicBool>,
}

/// What the waits of [`readmit`] share, for as long as the rules live.
#[derive(Debug)]
struct Waits {
    /// The changes of the rules, as the waits hear them. Each wait holds a
    /// receiver, which keeps what it saw last: a change that lands while
    /// the wait dials is heard when the dial is over. A wake-up sent to
    /// whoever waits at that moment would be lost on a wait that dials,
    /// and the worker would stay out for one more interval.
    changed: watch::Sender<()>,
    /// The worker each wait dials, under the worker's id: a worker has one
    /// wait. One that is taken out again while its wait runs starts no
    /// second, and the first keeps the time of its next dial. The mesh
    /// states a worker ready at each of its passes, 30 seconds apart: a
    /// wait for each turn would leave 2,880 of them after a day, each
    /// dialling the same engine, and a wait begun anew at each turn would
    /// never reach an interval of 60 seconds.
    ///
    /// Beside the worker stands the number of its wait ([`Counted`]).
    waiting: Mutex<Waiting>,
    /// How many waits were counted so far: the number of the next.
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

    /// Tells the waits that the rules changed: each dials its worker now.
    fn rules_changed(&self) {
        self.changed.send_replace(());
    }

    /// Counts a wait for `worker`, which stands under `id`, unless one
    /// dials it already. The count of the wait that is to start, which the
    /// wait keeps for as long as it runs.
    ///
    /// The caller holds the worker's lock, and takes the worker out as it
    /// lets go. A wait looks at its worker under the same lock
    /// ([`Counted::is_over`]): it sees the worker as it was before this
    /// step, or taken out. It never sees it between the two, where the
    /// worker is ready still and a dial that passed may have cleared the
    /// refusal.
    ///
    /// A wait that asks the worker already goes on, and the status is its
    /// own to write once more ([`Counted::puts_back`]).
    fn begins(self: &Arc<Self>, id: &WorkerId, worker: &Arc<dyn Worker>) -> Option<Counted> {
        self.counts(id, worker, true)
    }

    /// Counts a wait for `worker`, which was laid under `id` in the place of
    /// a worker whose wait ran, unless one asks it already
    /// ([`Counted::successor`]). The wait puts no worker back: whoever laid
    /// the worker there stated its status. The caller holds the worker's
    /// lock.
    fn passes_to(self: &Arc<Self>, id: &WorkerId, worker: &Arc<dyn Worker>) -> Option<Counted> {
        self.counts(id, worker, false)
    }

    /// Counts a wait for `worker` under `id`, unless one asks it already.
    /// With `puts_back`, the rules take the worker out: a wait that asks it
    /// already is told so.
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
        // A wait counted here for another worker ends at its next look:
        // that worker stands under the id no more.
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

/// One wait, as [`Waits`] counts it. The count goes when this value does,
/// however the wait ends: over, in a panic under its dial, or dropped with
/// its runtime before it ran. A count that outlived its wait would keep
/// every later wait away from the worker, which would stay out of service
/// for as long as the gateway runs.
///
/// The count is known by its number, and not by its worker. The next wait
/// for the same worker has a number of its own, which the end of this one
/// leaves.
#[derive(Debug)]
struct Counted {
    waits: Weak<Waits>,
    /// The id the wait's worker stands under.
    id: WorkerId,
    number: u64,
    /// The runtime of the wait's worker, which a worker laid in its place
    /// over the same address takes on ([`Self::successor`]).
    runtime: Option<Arc<WorkerRuntime>>,
    /// Whether the worker's status is this wait's to write
    /// ([`Self::puts_back`]). [`Waits`] holds it too, for the step that
    /// takes the worker out again.
    puts_back: Arc<AtomicBool>,
    /// Whether the wait ended under its worker's lock ([`Self::ends`]): its
    /// engine answered, or its worker was found the wait's no more.
    ended: AtomicBool,
}

impl Counted {
    /// Whether this wait puts its worker back: the rules took the worker
    /// out, and no other has stated it ready with a certificate that passes
    /// since, as far as this wait saw.
    ///
    /// Once another has, the status is that one's word. The mesh may take
    /// the worker out for its health a moment later, and a wait that put it
    /// back at its engine's answer would undo that. The wait asks on all
    /// the same: the answer is owed still, and then says only that the
    /// engine was heard ([`put_back`]). The rules that take the worker out
    /// again make its status this wait's once more ([`Waits::begins`]).
    fn puts_back(&self) -> bool {
        self.puts_back.load(Ordering::Acquire)
    }

    /// Ends the wait, and counts it no more: its engine answered, or its
    /// worker was found the wait's no more. The caller holds the worker's
    /// lock, and makes a worker it puts back ready as it lets go
    /// ([`put_back`]).
    ///
    /// Whoever takes the worker out after that step finds no wait, and
    /// starts one. And the worker is this wait's no more, whatever becomes
    /// of it. The mesh may take it out for its health a moment later. A
    /// wait that looked at its worker then, and went on for a worker out
    /// of service, would put it back at its next round: nothing refuses
    /// the certificate, its engine answers, and the mesh's word would be
    /// undone.
    fn ends(&self) {
        self.ended.store(true, Ordering::Release);
        self.forget();
    }

    /// Whether the wait for `worker` is over. One that is over is counted
    /// no more. One whose engine answered, or that found its worker the
    /// wait's no more, is over with that step ([`Self::ends`]).
    ///
    /// The worker is looked at under its lock, and a wait that is over is
    /// counted no more in the same step. That lock is the one a worker is
    /// taken out under, with a wait counted for it ([`Waits::begins`]).
    /// Whoever takes the worker out after this look finds no wait, and
    /// starts one. Whoever took it out before is seen here, and the wait
    /// goes on. A look outside that lock could fall between that count and
    /// the write of the status. A wait that found its worker there, ready
    /// and its refusal cleared by another dial, would take that status for
    /// another's word: the worker would be written out of service, and no
    /// wait would put it back.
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
        // No worker stands under the id, or another does: nothing takes
        // this one out, and its wait is over.
        over.unwrap_or_else(|| {
            self.forget();
            true
        })
    }

    /// Whether `worker` is still for this wait to ask: it is the worker
    /// that stands under its id (`standing`), and it is out of service or
    /// ready. The caller holds the worker's lock.
    ///
    /// A worker stated ready while this side refuses its certificate still
    /// is taken out again within a moment ([`keep_refused_out`]), and a
    /// wait that ended on that moment would lose the call it woke for.
    ///
    /// A worker stated ready with a certificate that passes is in service
    /// by another's word, and its engine has not answered this wait yet. A
    /// handshake that passed cleared the refusal, and the call it carried
    /// may have ended with no answer. The wait goes on, and writes no
    /// status from here on ([`Self::puts_back`]). A wait that ended there
    /// would leave the veto of the refused dials on a worker nobody asks:
    /// ready, and never chosen ([`readmit`]).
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

    /// A wait for the worker laid in the place of this wait's, with that
    /// worker. `was` is the worker this wait asked. `None` where no other
    /// stands there, or one that is not for a wait to ask.
    ///
    /// An update lays another worker under the same id, over the same
    /// address, and that worker takes on the runtime of the one it
    /// replaces: its status, its veto and its circuit breaker. So it takes
    /// on what the refused dials left there. An update of a worker whose
    /// health checks are off states it ready, and no probe asks it. Its
    /// engine is asked here in the other's stead, over its own connection,
    /// and its wait puts no worker back ([`Waits::passes_to`]).
    ///
    /// A worker that shares no runtime with this wait's is another engine,
    /// as this gateway sees it. One whose health checks are on is asked by
    /// its probes. One that the rules refuse is taken out, and the wait
    /// counted for it there asks it ([`demote_if_refused`]).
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

    /// Counts this wait no more. Another wait, counted under the same id
    /// since, is left. With the rules gone nothing is counted.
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

/// The gateway's rules for `grpcs://` workers, for as long as it serves:
/// the files as they were last read, and the watch that reads them again.
///
/// The dial, the worker URL door's settings and the requirement of TLS are
/// the process's, and [`Self::start`] sets them. They go when this value
/// does: a start that failed after this one passed, or a server that
/// stopped, leaves a process that can start a gateway again.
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
    /// Reads the files `config` names, sets the process's dial for
    /// `grpcs://` workers, opens the worker URL door to them, and starts
    /// the watch of the files. `None` where `config` does not hold every
    /// part of the dial: `grpcs://` workers stay refused.
    ///
    /// It runs inside a tokio runtime, whose task the watch is.
    ///
    /// # Errors
    ///
    /// The reason in words, where a file does not read, a name is no rule,
    /// or the process dials `grpcs://` workers already.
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
        // From here on the process's settings are this value's to take
        // back, whichever way the start goes on.
        let watch = trust.watch();
        let rules = Self {
            trust,
            _watch: watch,
        };
        // Every way a worker's address arrives takes `grpcs://` from here
        // on, and under `--require-peer-tls` no other: the door refuses the
        // rest, and the dial refuses a plain engine that came past it. A
        // second statement of the same settings changes nothing.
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

    /// Has the workers of `registry` follow these rules ([`follow`]).
    pub fn follow(&self, registry: &Arc<WorkerRegistry>) {
        follow(&self.trust, registry);
    }
}

/// Has the workers of `registry` follow `trust`: from here on, each read of
/// the files that changes the rules takes out of service the ready workers
/// it refuses, before that read returns. A worker that turns ready while
/// its certificate is refused is taken out again (`keep_refused_out`).
/// The registry is held weakly: one that is gone is followed no more.
///
/// It runs inside a tokio runtime, whose task the watch of the registry
/// is. Outside one the rules' own changes are followed and no more.
pub fn follow(trust: &PeerTrust, registry: &Arc<WorkerRegistry>) {
    // A change of the rules is when a refused worker may pass again: it
    // wakes the waits of [`readmit`].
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

/// Takes out of service again each worker of `registry` that turns ready
/// while this side refuses its certificate, for as long as the rules live.
///
/// The rules take a refused worker out when they change ([`demote_refused`]),
/// and others may state it ready after that. An update of a worker whose
/// health checks are off does: it lays a ready worker in the place of the
/// one it found, over the same connection. So does a registration that
/// adopts a connection. So does each pass of the mesh, for a worker whose
/// owner calls it healthy. The registry says each of these, and the worker
/// is looked at here as a change of the rules looks at it.
///
/// One refusal the registry does not say: that of an engine behind a host's
/// connection, found as the gateway makes its own client for it under the
/// first request. The host's connection may read healthy all the while.
/// Each such refusal is a change of `backs`, and every worker is looked at.
///
/// Between the turn and this look a request may be placed on the worker.
/// Its dial is refused, as any dial of that engine is: no request reaches
/// an engine the rules refuse.
///
/// The watch ends when the rules do (the sender of `rules` is gone) or the
/// registry does.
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
            // A back was refused as it was made, or turns were missed:
            // every worker is looked at.
            None | Some(Err(broadcast::error::RecvError::Lagged(_))) => {
                demote_refused(&registry, &waits);
            }
            Some(Err(broadcast::error::RecvError::Closed)) => return,
        }
    }
}

/// Takes out of service every ready worker of `registry` whose certificate
/// the gateway refuses as things stand (`Worker::peer_refusal`): its status
/// goes to not ready, the status of a worker whose probes fail, so routing
/// leaves it out and its probes go on. A worker whose health checks are off
/// has no probe to go on, and is dialled by [`readmit`] from here on.
///
/// A worker that holds no connection when the rules change has shown no
/// certificate to judge. It is refused at its next dial, and leaves the
/// choice as a worker that is down does: by its probes, or by its circuit
/// breaker.
fn demote_refused(registry: &Arc<WorkerRegistry>, waits: &Arc<Waits>) {
    for (id, worker) in registry.get_all_with_ids() {
        demote_if_refused(registry, waits, &id, &worker);
    }
}

/// [`demote_refused`] for one worker: `worker`, as `registry` held it
/// under `id` a moment ago, or as an event of the registry carried it.
///
/// Another worker may stand under `id` by now. One laid in this one's
/// place over the same address shares its status and its revision, so
/// neither tells the two apart. The worker is known by itself, under its
/// lock, where its status and this side's refusal are read in one step
/// with the write ([`under_its_lock`]). One that stands there no more is
/// left alone: the registry tells of the worker that does, and that one is
/// judged by its own connection.
///
/// A worker whose health checks are off may be taken out here again and
/// again while one wait dials it: another states it ready at each turn.
/// The first time is a warning. The later ones start no wait and say less.
fn demote_if_refused(
    registry: &Arc<WorkerRegistry>,
    waits: &Arc<Waits>,
    id: &WorkerId,
    worker: &Arc<dyn Worker>,
) {
    let health = &worker.metadata().health_config;
    // The reload runs inside the gateway's runtime: on its blocking
    // threads from the watch, on a task's from a caller of its own.
    let runtime = Handle::try_current();
    // Only where a wait can start: a wait counted and never started would
    // keep every later one away.
    let dialled_here = health.disable_health_check && runtime.is_ok();
    let taken_out = under_its_lock(registry, id, worker, |standing| {
        if !Arc::ptr_eq(standing, worker) || standing.status() != WorkerStatus::Ready {
            return (None, None);
        }
        let Some(refusal) = standing.peer_refusal() else {
            return (None, None);
        };
        // Counted under the lock that takes the worker out, which a
        // replacement takes too: a count that landed after another worker
        // was laid here would take that worker's place in it.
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
    // A wait is counted wherever a runtime is here to run it.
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

/// Runs `step` on the worker that stands under `id`, under that worker's
/// lock, and writes the status `step` asks for
/// ([`WorkerRegistry::apply_if_revision`]). `step` says itself whether the
/// worker it is given is `worker`. `None` where no worker stands under
/// `id`, or one that shares nothing with `worker`.
///
/// The registry asks for a revision, which is no name for a worker: the
/// mesh raises it in place at each of its passes, for a worker that goes
/// on as it is. One raised between its read here and the lock is read
/// again, for as long as `worker` stands: a step dropped there would
/// leave a refused worker in routing, with no event to look at it again.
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

/// Puts back in service a worker that [`demote_refused`] took out and that
/// no health probe will: its health checks are off. The worker's engine is
/// asked at each change of the rules and every `every`, over a dial under
/// the rules in use, and the first call it answers makes the worker ready
/// again ([`engine_answers`]).
///
/// A handshake that passes is not enough. In TLS 1.3 this side's handshake
/// is over before the engine has read the gateway's certificate, and an
/// engine that refuses the gateway ends the connection under the first
/// call. The handshake says that this side's rules pass the engine. Only
/// an answer says that the engine serves the gateway. A call that ends
/// with no answer leaves the worker out, and its engine is asked again at
/// the next round.
///
/// An answer counts as a health probe that passed
/// ([`liveness::on_probe_passed`]), whoever states the worker's status. It
/// is counted under the worker's lock, for the worker that stands under
/// its id and no other ([`put_back`]).
/// Each dial this side refused failed as a lost connection does, for the
/// worker's event stream and its load poll too, and a few seconds of those
/// leave the worker vetoed as unreachable. A stream that connects again
/// ends no such veto before it delivers. An engine that sends nothing
/// unasked, and whose method list refuses the gateway's other calls, would
/// stay vetoed: ready, and never chosen. The answer ends the veto and
/// promotes no worker: the status is written under the worker's lock
/// ([`put_back`]).
///
/// The wait ends at its engine's answer, with the step that says it
/// ([`put_back`]). Until then it asks on, whoever states the worker's
/// status. Another may put the worker in service after a handshake that
/// passed and a call that got no answer: the mesh at its next pass, or an
/// update. The veto of the refused dials stands then, and a wait that
/// ended there would leave it on a worker nobody asks. So the wait asks
/// on, and writes no status once the status is another's word
/// ([`Counted::puts_back`]).
///
/// It ends too with the worker `demoted`: once it is gone, or anyone moved
/// it to a status that is neither ready nor not ready
/// ([`Counted::still_waits`]). A worker laid in its place over the same
/// runtime is asked in its stead ([`Counted::successor`]). The worker is
/// known by itself and not by its revision, which the mesh raises in place
/// for a worker that goes on as it is.
///
/// It is the worker's one wait, and `counted` is its count, which goes
/// with this task however it ends ([`Counted`]). `changed` holds the
/// changes of the rules this wait has not seen yet, those that landed
/// while it dialled included ([`Waits::changed`]).
async fn readmit(
    registry: Weak<WorkerRegistry>,
    mut demoted: Weak<dyn Worker>,
    mut counted: Counted,
    mut changed: watch::Receiver<()>,
    mut every: Duration,
) {
    // Whether the warning of an engine that gives no answer is said
    // ([`says_no_answer`]).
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
        // What the engine answers is not weighed: the worker's health
        // checks are off, and it was in service unasked until the rules
        // refused it.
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
        // Looked at again, whatever the call left. A wait whose engine
        // answered, or that found its worker its own no more, is over with
        // that step. One whose worker was stated ready by another goes on.
        if asked_next(&registry, &mut counted, &mut demoted).is_none() {
            return;
        }
    }
}

/// The time between two rounds of the wait that asks `worker`: its health
/// check interval.
fn interval_of(worker: &Arc<dyn Worker>) -> Duration {
    Duration::from_secs(worker.metadata().health_config.check_interval_secs.max(1))
}

/// The worker a wait asks at its next round: `demoted`, its own, for as
/// long as the wait goes on ([`Counted::is_over`]). Where another worker
/// was laid in its place, that one, with `counted` and `demoted` its own
/// from here on ([`Counted::successor`]). `None` where the wait is over.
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
    // The count of the wait that is over goes with it.
    *counted = next;
    *demoted = Arc::downgrade(&standing);
    Some(standing)
}

/// Why a call to a worker's engine got no answer ([`engine_answers`]).
#[derive(Debug)]
enum NoAnswer {
    /// The worker gave no connection to ask on, with the reason.
    NoConnection(String),
    /// The call ended with its connection.
    Ended(tonic::Status),
    /// The call ran past the worker's health timeout.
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

/// Says a round of [`readmit`] that got no answer, for the reason `why`.
/// It answers whether the warning of such rounds is said from here on,
/// which `said` tells of the rounds before.
///
/// While this side refuses the worker's certificate, the warning that took
/// the worker out said why, and a round says a debug line. Once a handshake
/// passed, an engine that gives no answer is news. A warning says it once,
/// with the reason, and the rounds after it say debug lines, until this
/// side refuses the worker again. So an operator tells an engine that does
/// not answer the gateway from a certificate that is refused still.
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

/// Asks the engine of `worker` for an answer: its health call, asked on
/// the worker's connection whatever the worker's settings, within the
/// worker's health timeout. The call dials where the connection is refused
/// or gone, and a handshake that passes clears the refusal.
///
/// An answer is the engine's verdict, of either kind, or its own refusal
/// of the call. An engine whose method list for the gateway holds no
/// health check answers `PERMISSION_DENIED`: it served the gateway's
/// connection to say so.
///
/// No answer is a call that ended with its connection: a dial that failed
/// or that this side refused, a connection the engine closed under the
/// call, a call that ran out of time. The code tells a connection that is
/// gone ([`liveness::is_connection_code`]): an engine that answers
/// `UNAVAILABLE` itself reads as gone too, as it does for its polls and
/// its streams. The status's source tells a failure below gRPC that tonic
/// gave a code of the engine's own ([`is_transport_failure`]).
async fn engine_answers(worker: &Arc<dyn Worker>) -> Result<(), NoAnswer> {
    let engine = match worker.engine_connection().await {
        Ok(Some(engine)) => engine,
        Ok(None) => return Err(NoAnswer::NoConnection("the worker has none".to_string())),
        Err(error) => return Err(NoAnswer::NoConnection(error.to_string())),
    };
    let within = Duration::from_secs(worker.metadata().health_config.timeout_secs.max(1));
    match timeout(within, engine.health_answer()).await {
        Ok(Err(status))
            if liveness::is_connection_code(status.code()) || is_transport_failure(&status) =>
        {
            Err(NoAnswer::Ended(status))
        }
        Ok(_) => Ok(()),
        Err(_) => Err(NoAnswer::TimedOut(within)),
    }
}

/// What a round of [`readmit`] whose engine answered left of its worker.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Dialled {
    /// Nothing refuses the worker: it is ready again.
    PutBack,
    /// This side still refuses the worker's certificate: it waits.
    Waits,
    /// The worker is not this wait's to put back: gone, replaced, in
    /// service or out of it by another's word, or moved to another status.
    /// Its wait is over.
    Moved,
}

/// Says the answer of `worker`'s engine: it counts as a health probe that
/// passed ([`liveness::on_probe_passed`]), where `worker` stands under its
/// id still and this side no longer refuses its certificate. The step makes
/// the worker ready again if the rules took it out and no other has stated
/// its status since ([`Counted::puts_back`]). The wait `counted` ends in
/// the same step ([`Counted::ends`]): its engine answered.
///
/// The answer came over this worker's connection. A worker laid in its
/// place takes on its runtime, and with it the veto and the circuit
/// breaker, and may dial a connection of its own: one that serves other
/// models does. An answer counted for the worker it replaced would end
/// that veto, and reset that breaker, on the word of a connection the
/// worker that stands does not use. So the worker is known by itself,
/// under its lock, before the answer is counted.
///
/// All of it is read under the worker's lock. A read of the files that
/// refused the worker while it was asked wrote the refusal before it looked
/// at the worker's status ([`demote_refused`]): the refusal is seen here
/// and the worker waits on, or the worker is ready by then and that read
/// takes it out again.
///
/// The step ends the wait too where the worker is the wait's to put back
/// no more: another put it in service, with a certificate that passes, or
/// took it out since, or moved it, or laid another in its place. A wait
/// that went on from there to its next look could find the worker taken
/// out for its health in between, and would put it back. So the step is
/// never dropped for a revision raised ahead of the lock
/// ([`under_its_lock`]).
fn put_back(registry: &WorkerRegistry, counted: &Counted, worker: &Arc<dyn Worker>) -> Dialled {
    let dialled = under_its_lock(registry, &counted.id, worker, |standing| {
        if !Arc::ptr_eq(standing, worker) {
            counted.ends();
            return (Dialled::Moved, None);
        }
        let status = standing.status();
        if standing.peer_refusal().is_some() {
            // Out of service, or stated ready by another and taken out
            // again within a moment: the worker is the wait's still.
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
    // No worker stands under the id, or another does.
    dialled.unwrap_or_else(|| {
        counted.ends();
        Dialled::Moved
    })
}

#[cfg(test)]
#[path = "../tests/unit/worker_peer_tls/tests.rs"]
mod tests;

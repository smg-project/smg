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
//! no probe: it is dialled here instead, at each change of the rules and at
//! its health check interval, and the first handshake that passes puts it
//! back (`readmit`), whatever its engine answers: it was in service
//! unasked before. A model left with no worker for this reason answers
//! 503 `no_trusted_workers`.
//!
//! A worker may be stated ready while its certificate is still refused: an
//! update of a worker whose health checks are off does that, whatever the
//! worker was. The registry tells each such turn, and the worker is taken
//! out again (`keep_refused_out`).

use std::{
    sync::{Arc, Weak},
    time::Duration,
};

use openai_protocol::worker::WorkerStatus;
use smg_grpc_client::{require_tls, set_tls_dial, unset_tls_dial, TLS_ALPN};
use smg_peer_tls::{Names, PeerTrust, Watch, POST_QUANTUM};
use smg_worker::{
    identity::{
        basic::Worker,
        url_door::{set_door_settings, unset_door_settings},
    },
    registry::{event::WorkerEvent, WorkerId},
};
use tokio::{
    runtime::Handle,
    sync::{broadcast, watch},
    time::sleep,
};
use tracing::{info, warn};

use crate::{
    config::RouterConfig,
    routers::{common::snapshot::WorkerRegistry, grpc::backend_client::refused_backs},
};

/// The changes of the rules, as the waits of [`readmit`] hear them. Each
/// wait holds a receiver, which keeps what it saw last: a change that
/// lands while the wait dials is heard when the dial is over. A wake-up
/// sent to whoever waits at that moment would be lost on a wait that
/// dials, and the worker would stay out for one more interval.
type Changes = watch::Sender<()>;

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
    let changed = Arc::new(Changes::new(()));
    match Handle::try_current() {
        Ok(runtime) => {
            runtime.spawn(keep_refused_out(
                registry.subscribe_events(),
                refused_backs(),
                Arc::downgrade(registry),
                Arc::downgrade(&changed),
                changed.subscribe(),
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
            changed.send_replace(());
            demote_refused(&registry, &changed);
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
/// adopts a connection. The registry says each of these, and the worker is
/// looked at here as a change of the rules looks at it.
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
    changed: Weak<Changes>,
    mut rules: watch::Receiver<()>,
) {
    loop {
        let event = tokio::select! {
            event = events.recv() => Some(event),
            Ok(()) = backs.changed() => None,
            () = async { while rules.changed().await.is_ok() {} } => return,
        };
        let (Some(registry), Some(changed)) = (registry.upgrade(), changed.upgrade()) else {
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
            )) => demote_if_refused(&registry, &changed, &worker_id, &worker),
            Some(Ok(WorkerEvent::StatusChanged { .. } | WorkerEvent::Removed { .. })) => {}
            // A back was refused as it was made, or turns were missed:
            // every worker is looked at.
            None | Some(Err(broadcast::error::RecvError::Lagged(_))) => {
                demote_refused(&registry, &changed);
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
fn demote_refused(registry: &Arc<WorkerRegistry>, changed: &Changes) {
    for (id, worker) in registry.get_all_with_ids() {
        demote_if_refused(registry, changed, &id, &worker);
    }
}

/// [`demote_refused`] for one worker: `worker`, as `registry` holds it
/// under `id`.
fn demote_if_refused(
    registry: &Arc<WorkerRegistry>,
    changed: &Changes,
    id: &WorkerId,
    worker: &Arc<dyn Worker>,
) {
    if worker.status() != WorkerStatus::Ready {
        return;
    }
    let Some(refusal) = worker.peer_refusal() else {
        return;
    };
    // By the revision read above: a worker laid in this one's place since
    // has a connection of its own, which was not judged here.
    let revision = worker.revision();
    let moved = registry.transition_status_if_revision(id, revision, WorkerStatus::NotReady);
    if moved.is_none() {
        return;
    }
    let health = &worker.metadata().health_config;
    warn!(
        worker = worker.redacted_url(),
        refusal,
        "the worker's certificate does not pass the rules of grpcs:// workers: \
         it is out of service until a handshake with it passes"
    );
    if !health.disable_health_check {
        return;
    }
    // The reload runs inside the gateway's runtime: on its blocking
    // threads from the watch, on a task's from a caller of its own.
    let Ok(runtime) = Handle::try_current() else {
        warn!(
            worker = worker.redacted_url(),
            "the worker's health checks are off and no runtime is here to dial it by: \
             it stays out of service"
        );
        return;
    };
    let every = Duration::from_secs(health.check_interval_secs.max(1));
    runtime.spawn(readmit(
        Arc::downgrade(registry),
        id.clone(),
        Arc::downgrade(worker),
        changed.subscribe(),
        every,
    ));
}

/// Puts back in service a worker that [`demote_refused`] took out and that
/// no health probe will: its health checks are off. The worker is dialled
/// at each change of the rules and every `every`, under the rules in use,
/// and the first handshake that passes makes it ready again.
///
/// The wait ends with the worker `demoted`: once it is gone, another is
/// laid in its place, or anyone else moved it to another status. The
/// worker is known by itself and not by its revision, which the mesh
/// raises in place for a worker that goes on as it is.
///
/// `changed` holds the changes of the rules this wait has not seen yet,
/// those that landed while it dialled included ([`Changes`]).
async fn readmit(
    registry: Weak<WorkerRegistry>,
    id: WorkerId,
    demoted: Weak<dyn Worker>,
    mut changed: watch::Receiver<()>,
    every: Duration,
) {
    loop {
        tokio::select! {
            // With the rules gone no change comes: the interval alone.
            heard = changed.changed() => if heard.is_err() {
                sleep(every).await;
            },
            () = sleep(every) => {}
        }
        let (Some(registry), Some(worker)) = (registry.upgrade(), demoted.upgrade()) else {
            return;
        };
        let stands = registry
            .get(&id)
            .is_some_and(|standing| Arc::ptr_eq(&standing, &worker));
        if !stands || worker.status() != WorkerStatus::NotReady {
            return;
        }
        // The health check of a refused worker dials, whatever its
        // settings, and a dial that passes clears the refusal. What the
        // engine answers is not asked: the worker's health checks are off,
        // and it was in service unasked until the rules refused it.
        let _ = worker.check_health_async().await;
        match put_back(&registry, &id, &worker) {
            Dialled::PutBack => {
                info!(
                    worker = worker.redacted_url(),
                    "the worker's certificate passes the rules of grpcs:// workers again: \
                     it is back in service"
                );
                return;
            }
            Dialled::Moved => return,
            Dialled::Waits => {}
        }
    }
}

/// What a dial of [`readmit`] left of its worker.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Dialled {
    /// A handshake passed: the worker is ready again.
    PutBack,
    /// This side still refuses the worker's certificate: it waits.
    Waits,
    /// The worker is no longer this wait's: gone, replaced, or moved by
    /// anyone else to another status.
    Moved,
}

/// Makes `worker` ready again if it still waits for that and this side no
/// longer refuses its certificate.
///
/// Both are read under the worker's lock. A read of the files that refused
/// the worker while it was dialled wrote the refusal before it looked at
/// the worker's status ([`demote_refused`]): the refusal is seen here and
/// the worker waits on, or the worker is ready by then and that read takes
/// it out again.
fn put_back(registry: &WorkerRegistry, id: &WorkerId, worker: &Arc<dyn Worker>) -> Dialled {
    // By the revision of now. One raised between this read and the lock
    // makes this step none, and the next round takes it.
    let applied = registry.apply_if_revision(id, worker.revision(), |standing| {
        if !Arc::ptr_eq(standing, worker) || standing.status() != WorkerStatus::NotReady {
            return (Dialled::Moved, None);
        }
        match standing.peer_refusal() {
            Some(_) => (Dialled::Waits, None),
            None => (Dialled::PutBack, Some(WorkerStatus::Ready)),
        }
    });
    applied.map_or(Dialled::Waits, |(dialled, _)| dialled)
}

#[cfg(test)]
#[path = "../tests/unit/worker_peer_tls/tests.rs"]
mod tests;

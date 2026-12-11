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
//! connection at once, and files that stop reading admit no worker until
//! they read again.
//!
//! Routing follows the rules by the worker's status ([`follow`]). The read
//! of the files that refuses a worker takes it out of service before it
//! returns, as a failed health probe does at its threshold: no policy
//! chooses it, and neither does the fallback for a pool whose every worker
//! is vetoed. Its health probes dial under the rules in use, so the first
//! probes that pass put it back. A model left with no worker for this
//! reason answers 503 `no_trusted_workers`.

use std::sync::Arc;

use openai_protocol::worker::WorkerStatus;
use smg_grpc_client::{require_tls, set_tls_dial, TLS_ALPN};
use smg_peer_tls::{Names, PeerTrust, Watch, POST_QUANTUM};
use smg_worker::identity::url_door::{set_door_settings, DoorSettings};
use tracing::{info, warn};

use crate::{config::RouterConfig, routers::common::snapshot::WorkerRegistry};

/// The gateway's rules for `grpcs://` workers, for as long as it serves:
/// the files as they were last read, and the watch that reads them again.
#[derive(Debug)]
pub struct WorkerPeerRules {
    trust: PeerTrust,
    _watch: Watch,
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
        // Every way a worker's address arrives takes `grpcs://` from here
        // on, and under `--require-peer-tls` no other: the door refuses the
        // rest, and the dial refuses a plain engine that came past it. A
        // second statement of the same settings changes nothing.
        let _ = set_door_settings(DoorSettings {
            grpcs: true,
            tls_only: config.require_peer_tls,
        });
        if config.require_peer_tls {
            require_tls();
        }
        let watch = trust.watch();
        info!(
            names = ?settings.names,
            plain_workers_refused = config.require_peer_tls,
            post_quantum_key_exchange = POST_QUANTUM,
            "grpcs:// workers are on: TLS 1.3 with the gateway's certificate, each worker's \
             checked by the trust roots, its name and the serial lists"
        );
        Ok(Some(Self {
            trust,
            _watch: watch,
        }))
    }

    /// The rules as they were last read.
    pub fn trust(&self) -> &PeerTrust {
        &self.trust
    }

    /// Has the workers of `registry` follow these rules ([`follow`]).
    pub fn follow(&self, registry: &Arc<WorkerRegistry>) {
        follow(&self.trust, registry);
    }
}

/// Has the workers of `registry` follow `trust`: from here on, each read of
/// the files that changes the rules takes out of service the ready workers
/// it refuses ([`demote_refused`]), before that read returns. The registry
/// is held weakly: one that is gone is followed no more.
pub fn follow(trust: &PeerTrust, registry: &Arc<WorkerRegistry>) {
    let registry = Arc::downgrade(registry);
    trust.on_change(move || {
        if let Some(registry) = registry.upgrade() {
            demote_refused(&registry);
        }
    });
}

/// Takes out of service every ready worker of `registry` whose certificate
/// the gateway refuses as things stand (`Worker::peer_refusal`): its status
/// goes to not ready, the status of a worker whose probes fail, so routing
/// leaves it out and its probes go on. Returns how many it took out.
///
/// A worker that holds no connection when the rules change has shown no
/// certificate to judge. It is refused at its next dial, and leaves the
/// choice as a worker that is down does: by its probes, or by its circuit
/// breaker.
pub fn demote_refused(registry: &WorkerRegistry) -> usize {
    let mut demoted = 0;
    for (id, worker) in registry.get_all_with_ids() {
        if worker.status() != WorkerStatus::Ready {
            continue;
        }
        let Some(refusal) = worker.peer_refusal() else {
            continue;
        };
        // By the revision read above: a worker laid in this one's place
        // since has a connection of its own, which was not judged here.
        let moved =
            registry.transition_status_if_revision(&id, worker.revision(), WorkerStatus::NotReady);
        if moved.is_some() {
            warn!(
                worker = worker.redacted_url(),
                refusal,
                "the worker's certificate no longer passes the rules of grpcs:// workers: \
                 it is out of service until a health probe's handshake passes"
            );
            demoted += 1;
        }
    }
    demoted
}

#[cfg(test)]
#[path = "../tests/unit/worker_peer_tls/tests.rs"]
mod tests;

//! Classes a disaggregated side's failure by the rendezvous phase its engine's message names.

use std::{fmt, sync::Arc};

use smg_worker::{
    health::bootstrap_probe::{probe_partners_bootstrap_port, DeadBootstrapPort, REQUEST_PHASE},
    identity::basic::Worker,
    metrics::writers::Metrics,
};

use super::{stream_failure::UpstreamClass, tonic_ext::is_the_engines_own_report};
use crate::observability::metrics::metrics_labels;

const BOOTSTRAP_WORDS: &[&str] = &["bootstrap", "handshake"];

const TRANSFER_WORDS: &[&str] = &["transfer failed", "kv transfer", "kvcache from prefill"];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum RendezvousPhase {
    Bootstrap,
    Transfer,
}

impl RendezvousPhase {
    pub(crate) fn label(self) -> &'static str {
        match self {
            Self::Bootstrap => "bootstrap",
            Self::Transfer => "transfer",
        }
    }

    /// The earliest mention decides: an engine's verdict leads its message, and the cause it
    /// appends may belong to the other phase.
    pub(crate) fn of(status: &tonic::Status) -> Option<Self> {
        if !UpstreamClass::of(status).is_worker_failure() {
            return None;
        }
        let message = status.message().to_ascii_lowercase();
        let earliest = |words: &[&str]| words.iter().filter_map(|word| message.find(word)).min();
        match (earliest(BOOTSTRAP_WORDS), earliest(TRANSFER_WORDS)) {
            (None, None) => None,
            (Some(_), None) => Some(Self::Bootstrap),
            (None, Some(_)) => Some(Self::Transfer),
            (Some(bootstrap), Some(transfer)) => Some(if bootstrap <= transfer {
                Self::Bootstrap
            } else {
                Self::Transfer
            }),
        }
    }
}

pub(crate) fn account_pd_side_failure(side: &'static str, status: &tonic::Status) {
    if let Some(phase) = RendezvousPhase::of(status) {
        Metrics::record_pd_rendezvous_failure(side, phase.label());
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct DeadRendezvous(pub(crate) DeadBootstrapPort);

impl fmt::Display for DeadRendezvous {
    /// The port's address is for the gateway's own line, not the client.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "the prefill side's bootstrap port did not accept a connection ({}), so the sides \
             could not rendezvous",
            self.0.error
        )
    }
}

/// Probes the prefill side's bootstrap port only for a status that is the engine's own report,
/// whose wire names no phase.
pub(crate) async fn dead_rendezvous_of(
    prefill: Option<&Arc<dyn Worker>>,
    status: &tonic::Status,
) -> Option<DeadRendezvous> {
    if !is_the_engines_own_report(status) {
        return None;
    }
    match probe_partners_bootstrap_port(prefill?.as_ref()).await? {
        Ok(()) => None,
        Err(dead) => {
            Metrics::record_pd_rendezvous_failure(metrics_labels::WORKER_PREFILL, REQUEST_PHASE);
            Some(DeadRendezvous(dead))
        }
    }
}

#[cfg(test)]
#[path = "../../../../tests/unit/routers/grpc/utils/pd_bootstrap/tests.rs"]
mod tests;

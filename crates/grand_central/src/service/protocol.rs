//! The link keeper must match both `ABORTED` and the exact message for a replaced session or lost
//! watch leadership; other failures share that status code.

#[cfg(any(feature = "follower", feature = "controller"))]
pub(crate) mod frame_ranges;
#[cfg(any(feature = "follower", feature = "controller"))]
pub(crate) mod told_rows;

use std::time::Duration;

#[cfg(any(feature = "follower", feature = "controller"))]
use rustls::pki_types::CertificateDer;
#[cfg(any(feature = "follower", feature = "controller"))]
use smg_worker::{connection::backend_tls, health::circuit_breaker::CircuitBreakerConfig};

#[cfg(any(feature = "follower", feature = "controller"))]
use crate::{document::spec::Digest, engine::view, store};

/// Raise it only when a peer must know its controller reads a change: the floor follows it.
pub const PROTOCOL_VERSION: u32 = 3;

/// Upgrade the controller first. It accepts its own version and the preceding one.
pub const PROTOCOL_FLOOR: u32 = PROTOCOL_VERSION - 1;

/// The bound on each wait for the peer's answer.
pub const ANSWER_WAIT: Duration = Duration::from_secs(5);

/// How often each side pings its peer: a channel a client dials, and each connection a controller's
/// listener accepts.
pub const KEEPALIVE: Duration = Duration::from_secs(5);

/// Most worker URLs accepted in a single `FlushWorkerCache` call.
pub const MAX_FLUSH_WORKERS: usize = 4_096;

/// Per-stream HTTP/2 receive window: caps buffering per active stream while staying above BDP.
#[cfg(any(feature = "follower", feature = "controller"))]
pub(crate) const HTTP2_STREAM_WINDOW: u32 = 4 << 20;

/// The most one connection can make its peer buffer: a listener can hold this much for every
/// connection open on it, so it stays far below the memory a controller can spare.
#[cfg(any(feature = "follower", feature = "controller"))]
pub(crate) const HTTP2_CONNECTION_WINDOW: u32 = 16 << 20;

/// Above `frame_ranges::MAX_FRAME`, so a whole `DecideRequest` crosses in one DATA frame.
#[cfg(any(feature = "follower", feature = "controller"))]
pub(crate) const HTTP2_MAX_FRAME_SIZE: u32 = 256 << 10;

#[cfg(any(feature = "follower", feature = "controller"))]
const BUILD: &str = concat!(env!("CARGO_PKG_VERSION"), "/", env!("GRAND_CENTRAL_BUILD"));

#[cfg(any(feature = "follower", feature = "controller"))]
pub(crate) fn settings_digest(
    spec: SpecState,
    breaker: &CircuitBreakerConfig,
    replica_flags: &[u8],
) -> Vec<u8> {
    digest_for(BUILD, PROTOCOL_VERSION, spec, breaker, replica_flags)
}

/// Use `Unapplied` when nothing is applied; a gateway that refused a push runs its own spec even at
/// generation zero, so the controller also computes a `Running` digest at zero.
#[cfg(any(feature = "follower", feature = "controller"))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum SpecState {
    Unapplied,
    Running(Option<Digest>),
}

#[cfg(feature = "controller")]
pub(crate) fn spec_once_applied(applied: u64, spec: Option<Digest>) -> SpecState {
    if applied == 0 {
        SpecState::Unapplied
    } else {
        SpecState::Running(spec)
    }
}

#[cfg(any(feature = "follower", feature = "controller"))]
fn digest_for(
    build: &str,
    protocol: u32,
    spec: SpecState,
    breaker: &CircuitBreakerConfig,
    replica_flags: &[u8],
) -> Vec<u8> {
    use sha2::{Digest as _, Sha256};

    let mut hash = Sha256::new();
    hash.update(build);
    hash.update([0]);
    hash.update(protocol.to_be_bytes());
    hash.update(breaker.failure_threshold.to_be_bytes());
    hash.update(breaker.success_threshold.to_be_bytes());
    hash.update(breaker.timeout_duration.as_nanos().to_be_bytes());
    hash.update(breaker.window_duration.as_nanos().to_be_bytes());
    match spec {
        SpecState::Unapplied => hash.update([0]),
        SpecState::Running(Some(spec)) => {
            hash.update([1]);
            hash.update(spec.to_string());
        }
        SpecState::Running(None) => hash.update([2]),
    }
    hash.update(replica_flags);
    hash.finalize().to_vec()
}

/// Issuing a ticket requires both this session version or later and `holds_requests`.
#[cfg(any(feature = "follower", feature = "controller"))]
pub(crate) const TAKES_TICKETS: u32 = 3;

/// Metadata key for the caller's name on listeners that accept self-reported identities.
pub const PRINCIPAL_ENTRY: &str = "x-smg-principal";

#[cfg(any(feature = "follower", feature = "controller"))]
pub(crate) const SESSION_REPLACED: &str = "a newer session of this gateway took this one's place";

#[cfg(any(feature = "follower", feature = "controller"))]
pub(crate) const WATCH_LEAD_LOST: &str = "this replica no longer leads under the watch's term";

/// Response header sent on a resumed `WatchWorkers` stream when the log holds the position with no pending tellable events.
#[cfg(any(feature = "follower", feature = "controller"))]
pub(crate) const WATCH_CAUGHT_UP: &str = "x-smg-watch-caught-up";

#[cfg(any(feature = "follower", feature = "controller"))]
pub(crate) const PAGED_FROM: u32 = 3;

#[cfg(any(feature = "follower", feature = "controller"))]
pub(crate) const PAGE_NAMED: &str = "HelloPage";

/// The fingerprint is nonzero because embedded mode reserves zero.
#[cfg(any(feature = "follower", feature = "controller"))]
pub(crate) fn gateway_id(subject: &str) -> store::GatewayId {
    store::GatewayId(view::fingerprint(subject.as_bytes()))
}

#[cfg(any(feature = "follower", feature = "controller"))]
pub(crate) fn certificate_subject(leaf: &CertificateDer<'_>) -> Option<String> {
    backend_tls::certificate_subject(leaf)
        .filter(|s| s.len() <= 253 && store::token(s))
        .map(str::to_owned)
}

#[cfg(test)]
#[path = "../../tests/unit/service/protocol/tests.rs"]
mod tests;

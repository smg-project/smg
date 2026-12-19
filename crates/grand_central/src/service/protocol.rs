//! Rules shared by both sides of the generated [`proto`](super::proto) contract.
//! `Hello` and `Leader` advertise [`PROTOCOL_FLOOR`] through [`PROTOCOL_VERSION`].
//! `Welcome` selects the newest common version. See `contracts/grand_central.proto` for
//! version 2 demands and version 3 named profiles, tickets, turns and `Hello` pages.
//!
//! The link keeper must match both `ABORTED` and the exact message for a replaced
//! session or lost watch leadership. Other failures share that status code.

#[cfg(any(feature = "follower", feature = "controller"))]
pub(crate) mod frame_ranges;
#[cfg(any(feature = "follower", feature = "controller"))]
pub(crate) mod told_rows;

use std::time::Duration;

#[cfg(any(feature = "follower", feature = "controller"))]
use smg_worker::health::circuit_breaker::CircuitBreakerConfig;

#[cfg(any(feature = "follower", feature = "controller"))]
use crate::{document::spec::Digest, engine::view, store::GatewayId};

/// From the first release shipping the contract, raise the ceiling when a peer must know
/// its controller reads a change. Other additive changes within the package keep it.
pub const PROTOCOL_VERSION: u32 = 3;

/// Upgrade the controller first. It accepts its own version and the preceding one.
pub const PROTOCOL_FLOOR: u32 = PROTOCOL_VERSION - 1;

/// Bounds each wait for the peer: an answer a loaded leader can give, a wait a blocking caller can
/// afford. It covers the dial and each whole call; endpoint time-outs end at response headers.
/// A controller's listener waits as long for the answer to each of its pings ([`KEEPALIVE`]).
pub const ANSWER_WAIT: Duration = Duration::from_secs(5);

/// How often each side pings its peer: a channel a client dials, and each connection a
/// controller's listener accepts. A peer that answers none within [`ANSWER_WAIT`] ends the
/// connection's streams, a watch's wait or a gateway's session among them.
pub const KEEPALIVE: Duration = Duration::from_secs(5);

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

/// Use `Unapplied` when nothing has been applied and the push or event after `Hello`
/// will replace the spec. A gateway that refused a push runs its own spec even at
/// generation zero, so the controller also computes a `Running` digest at zero.
#[cfg(any(feature = "follower", feature = "controller"))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum SpecState {
    Unapplied,
    /// The digest of the spec it runs; `None` for the unbound start.
    Running(Option<Digest>),
}

/// The spec part of the digest of a peer whose generation or log position is `applied`.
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
/// Older sessions shed instead of holding. Resubmit tickets only on supported sessions.
#[cfg(any(feature = "follower", feature = "controller"))]
pub(crate) const TAKES_TICKETS: u32 = 3;

/// Metadata key for the caller's name on listeners that accept self-reported identities.
pub const PRINCIPAL_ENTRY: &str = "x-smg-principal";

/// A newer session of the same gateway took over.
#[cfg(any(feature = "follower", feature = "controller"))]
pub(crate) const SESSION_REPLACED: &str = "a newer session of this gateway took this one's place";

/// The replica no longer leads for the worker watch's term.
#[cfg(any(feature = "follower", feature = "controller"))]
pub(crate) const WATCH_LEAD_LOST: &str = "this replica no longer leads under the watch's term";

/// Send `Hello` pages only if the controller offers at least this version.
/// Read them only on a session that negotiated it or higher.
#[cfg(any(feature = "follower", feature = "controller"))]
pub(crate) const PAGED_FROM: u32 = 3;

/// For pages sent, match this prefix on `INVALID_ARGUMENT` or `UNIMPLEMENTED`.
/// Refusing the whole `Hello` after reading its pages omits the prefix under any code.
#[cfg(any(feature = "follower", feature = "controller"))]
pub(crate) const PAGE_NAMED: &str = "HelloPage";

/// Key leases, vetoes, reports and gateway-only reachability by the authenticated
/// subject echoed in `Welcome`. Followers derive the same key from that echo.
/// The fingerprint is nonzero because embedded mode reserves zero.
#[cfg(any(feature = "follower", feature = "controller"))]
pub(crate) fn gateway_id(subject: &str) -> GatewayId {
    GatewayId(view::fingerprint(subject.as_bytes()))
}

#[cfg(test)]
#[path = "../../tests/unit/service/protocol/tests.rs"]
mod tests;

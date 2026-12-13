//! What both sides of the controller's protocol write by hand over the
//! generated contract ([`proto`](super::proto)). That module is the contract
//! as the build script writes it. This one holds the words a controller and
//! its caller must hold alike: the versions a build speaks and the metadata
//! entry a caller states its name in, the ranges of a `Decide` frame
//! (`frame_ranges`), the reading of a worker's row (`told_rows`), the
//! words a replaced session ends with and the store's key for a gateway's
//! name (`gateway_id`).

// The protocol's two sides read these two files, and nothing else does: a
// build that names `protocol` and neither side holds neither.
#[cfg(any(feature = "follower", feature = "controller"))]
pub(crate) mod frame_ranges;
#[cfg(any(feature = "follower", feature = "controller"))]
pub(crate) mod told_rows;

#[cfg(any(feature = "follower", feature = "controller"))]
use smg_worker::health::circuit_breaker::CircuitBreakerConfig;

#[cfg(any(feature = "follower", feature = "controller"))]
use crate::{document::spec::Digest, engine::view, store::GatewayId};

/// The newest protocol version this build speaks: the top of the range its
/// `Hello` offers and its `Leader` answers, and the newest its `Welcome`
/// picks (the contract's header). A change a peer must know its controller
/// reads raises it, and every other additive change within the package keeps
/// it. The rule binds from the first shipped release that carries the
/// contract, as the contract's header says. Version 2 is the first whose
/// frames state a request's hard demands (`DecideRequest.demands`).
/// Version 3 is the first whose sessions take four words the contract
/// declares: a request's named profile and its ticket, a ticket's turn and
/// the pages of a `Hello`. The contract's comment on each says whether a
/// build states, tells or reads it.
pub const PROTOCOL_VERSION: u32 = 3;

/// The oldest protocol version this build speaks, the bottom of the same
/// two ranges: a controller speaks its own version and the one before it,
/// and upgrades first.
pub const PROTOCOL_FLOOR: u32 = PROTOCOL_VERSION - 1;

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

/// The spec part of a settings digest. A peer that has applied nothing is `Unapplied`, since
/// the push or event behind its hello replaces what it runs. A gateway that refused a push runs
/// its own spec, `Running`, even at generation 0, so a controller at generation 0 also takes the
/// digest of the spec it runs itself.
#[cfg(any(feature = "follower", feature = "controller"))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum SpecState {
    Unapplied,
    /// The digest of the spec it runs; `None` for the unbound start.
    Running(Option<Digest>),
}

/// The spec part of the digest of a peer whose generation or log position is `applied`.
#[cfg(any(feature = "follower", feature = "controller"))]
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

/// The first protocol version whose gateways hold requests: over a
/// session that speaks it, an ask that says its host holds requests
/// takes a queue ticket (`DecideRequest.holds_requests`). A controller
/// issues no ticket over an older session, and sheds the request where
/// it would hold it. A host states the ticket of a request it asks again
/// over such a session alone. The field and the version both stand: the
/// field is its host's word, and the version keeps a ticket's frames off
/// a session that never agreed to them.
#[cfg(any(feature = "follower", feature = "controller"))]
pub(crate) const TAKES_TICKETS: u32 = 3;

/// The metadata entry a caller states its name in, on a listener that takes
/// identities as told.
pub const PRINCIPAL_ENTRY: &str = "x-smg-principal";

/// The message of the `ABORTED` status a controller ends a session with
/// where a newer session of the same gateway took its place. A gateway's
/// link keeper reads its session's end against it: a controller answers
/// `ABORTED` for other ends too, in other words.
#[cfg(any(feature = "follower", feature = "controller"))]
pub(crate) const SESSION_REPLACED: &str = "a newer session of this gateway took this one's place";

/// The message of the `ABORTED` status a controller ends a worker watch
/// with where it no longer leads under the watch's term. A gateway's link
/// keeper reads its watch's end against it: a controller answers `ABORTED`
/// for other ends too, in other words.
#[cfg(any(feature = "follower", feature = "controller"))]
pub(crate) const WATCH_LEAD_LOST: &str = "this replica no longer leads under the watch's term";

/// The first protocol version whose sessions take the pages behind a
/// `Hello`: a gateway's link sends them to a controller that offers it,
/// and a controller reads them on a session that speaks it.
#[cfg(any(feature = "follower", feature = "controller"))]
pub(crate) const PAGED_FROM: u32 = 3;

/// The first word of the status a controller refuses a page of a `Hello`
/// by: the frame's own name. A gateway's link reads a refusal of its pages
/// by it. A controller reads the pages whole and can refuse the `Hello`
/// behind them for another cause, a term floor above its term or a
/// presence table at its ceiling: such a status names no page, under any
/// code.
#[cfg(any(feature = "follower", feature = "controller"))]
pub(crate) const PAGE_NAMED: &str = "HelloPage";

/// The store's key for the gateway whose session was authenticated as
/// `subject`: the subject's fingerprint, never `0`, which is the embedded
/// mode's own gateway. A controller keys a gateway's leases, vetoes and
/// reports by it, and a row that one gateway alone reaches names it. A
/// host that follows a controller reads its own key from the subject its
/// session's welcome echoes.
#[cfg(any(feature = "follower", feature = "controller"))]
pub(crate) fn gateway_id(subject: &str) -> GatewayId {
    GatewayId(view::fingerprint(subject.as_bytes()))
}

#[cfg(test)]
#[path = "../../tests/unit/service/protocol/tests.rs"]
mod tests;

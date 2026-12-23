use std::{fmt, time::Instant};

use crate::{
    engine::{
        sticky_sessions::SessionVerdict,
        view::{tokens_or_text, Health, LoadRow, Session, WorkerId},
    },
    load::ReportSignals,
};

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[expect(clippy::exhaustive_structs, reason = "its one value is the record")]
pub struct LeaseId(pub u64);

impl LeaseId {
    /// An engine in a gateway's own process starts its id counter at this bit; a controller's id
    /// never carries it, so `LeaseOrigin` tells who minted an id by it.
    #[cfg(feature = "in-process")]
    pub(crate) const OWN: u64 = 1 << 63;

    pub(crate) const MINTED_UNDER: u32 = 32;

    /// The width of a term, in a controller's id and in a membership life's number alike: the bits
    /// between the counter and the `OWN` bit.
    pub const TERM_BITS: u32 = u64::BITS - 1 - Self::MINTED_UNDER;
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[non_exhaustive]
pub enum LeaseKind {
    #[default]
    Credit,
    Reservation,
}

/// Which side of a dispatch a lease or an event is about.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[expect(clippy::exhaustive_enums, reason = "a caller answers every case")]
pub enum Side {
    #[default]
    Single,
    Prefill,
    Decode,
    Encode,
}

/// The record of one issued decision, or of one side of a pair decision.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[non_exhaustive]
pub struct Lease {
    pub id: LeaseId,
    pub kind: LeaseKind,
    pub side: Side,
    pub target_index: u8,
    /// `WorkerId(0)` where a host names no booked worker.
    pub booked: WorkerId,
    pub generation: u64,
    pub session: Session,
    /// What the decision did with the session key, copied from its pick, so
    /// the commit moves the key's pins by its own decision alone.
    pub session_verdict: SessionVerdict,
    /// The decision's instant, micros since the host's origin, 0 for none; in-process only.
    pub issued_micros: u64,
    /// The prompt size the request stated, in tokens; 0 for none, as for text alone. `least-load`
    /// and `resident-work` price a 0 at their mean prefill; others read 0 or [`Self::prompt_size`].
    pub tokens: u32,
    pub chars: u32,
    pub bytes: u32,
}

impl Lease {
    /// The prompt size in tokens the request stated or, where it stated none, priced from its
    /// length in bytes.
    #[inline]
    #[must_use]
    pub const fn prompt_size(&self) -> u32 {
        tokens_or_text(self.tokens, self.bytes)
    }
}

/// The transport outcome of a dispatch, beside its status.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum TransportClass {
    Ok,
    ClientError,
    ServerError,
    ConnectFailed,
    Timeout,
    Cancelled,
}

/// What a completed dispatch reported. It gains fields: code outside this crate makes it by
/// [`Outcome::reported`], sets what it measured a field each, and matches it with `..`.
///
/// ```
/// use smg_grand_central::{
///     engine::WorkerId,
///     tracking::{Outcome, Side, TransportClass},
/// };
/// let mut outcome =
///     Outcome::reported(200, TransportClass::Ok).with_served(Side::Single, WorkerId(7));
/// outcome.tokens_out = 12;
/// assert_eq!((outcome.served, outcome.tokens_out), (WorkerId(7), 12));
/// ```
///
/// ```compile_fail
/// use smg_grand_central::tracking::{Outcome, TransportClass};
/// let _ = Outcome { status: 500, ..Outcome::reported(200, TransportClass::Ok) };
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct Outcome {
    pub side: Side,
    pub served: WorkerId,
    pub status: u16,
    pub class: TransportClass,
    pub ttft_micros: u32,
    /// Input tokens as stated (`RequestEnd::add_tokens`, or the field); 0 states none and corrects
    /// nothing. A lower bound on a failed end, and on one where one of several readers stated none.
    pub tokens_in: u32,
    pub tokens_out: u32,
    /// Microseconds the dispatch took, saturating at `u32::MAX`, never wrapping.
    pub duration_micros: u32,
    /// The part of [`Self::tokens_in`] the worker took from a cache, not a count beside it; 0: all
    /// uncached. Nothing holds it under the input: a reader takes the smaller of the two.
    pub tokens_cached: u32,
}

impl Outcome {
    /// The class has no default: an end whose caller forgot it must not read as
    /// [`TransportClass::Ok`].
    #[must_use]
    pub const fn reported(status: u16, class: TransportClass) -> Self {
        Self {
            side: Side::Single,
            served: WorkerId(0),
            status,
            class,
            ttft_micros: 0,
            tokens_in: 0,
            tokens_out: 0,
            duration_micros: 0,
            tokens_cached: 0,
        }
    }

    /// The outcome as the end of `side`'s dispatch to `served`: what a caller that holds a guard
    /// states, where no placement writes the two for it.
    #[must_use]
    pub const fn with_served(mut self, side: Side, served: WorkerId) -> Self {
        self.side = side;
        self.served = served;
        self
    }
}

/// Why a lease was released before its completion.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum ReleaseReason {
    Abandoned,
    LateDecision,
    ClientGone,
    /// The commit refused every target (a removed worker, a lost room).
    CommitFailed,
    /// The stream rule's grace passed without a completion. Of a ticket: its longest wait
    /// passed at its host, and its controller counts that end as `waited`.
    Expired,
    /// An immediate deregistration released the worker's leases.
    WorkerRemoved,
    Preempted,
}

pub(crate) const DISPATCH_TTL: std::time::Duration = std::time::Duration::from_secs(5);

pub(crate) const REMEMBERED: usize = 4_096;

/// Follows the gateway's `PREPARED_INPUT_TIMEOUT`: raise the two together.
pub(crate) const REMEMBERED_FOR: std::time::Duration = std::time::Duration::from_secs(120);

/// What a gateway's `Dispatched` report says beside its lease.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[non_exhaustive]
pub struct Dispatch {
    pub target_index: u8,
    pub side: Side,
    pub since_decision_micros: u32,
}

/// What a host says of a lease ([`DecisionEngine::say`](crate::engine::DecisionEngine::say)): a
/// side's dispatch, a side's end, or a release.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[expect(clippy::exhaustive_enums, reason = "a caller answers every case")]
pub enum Said {
    Dispatched(Dispatch, Instant),
    Completed(Outcome),
    Released(Option<Side>, ReleaseReason),
}

/// A membership change the host reports, each a statement of what stands. A join may precede
/// the view that lists the worker (so a stage that lists by these changes treats a member its
/// candidates lack as filtered out) or repeat for a standing worker; a leave may name a worker
/// the stage never heard join. A new spec's stages are told the standing workers too.
///
/// Cases may be added and a case with named fields may gain one: a `match` outside this crate
/// keeps an arm for the rest, ends such patterns with `..`, and makes those cases by
/// [`Membership::replaced`] and [`Membership::left`].
///
/// ```
/// use smg_grand_central::{engine::WorkerId, tracking::Membership};
/// let models = ["a-model".to_owned()];
/// let replaced = Membership::replaced(WorkerId(1), WorkerId(2));
/// let left = Membership::left(WorkerId(2), &models);
/// assert!(matches!(replaced, Membership::Replaced { old: WorkerId(1), .. }));
/// assert!(matches!(left, Membership::Left { models: [_], .. }));
/// ```
///
/// ```compile_fail
/// use smg_grand_central::{engine::WorkerId, tracking::Membership};
/// let _ = Membership::Replaced { old: WorkerId(1), new: WorkerId(2) };
/// ```
///
/// ```compile_fail
/// use smg_grand_central::{engine::WorkerId, tracking::Membership};
/// let _ = Membership::Left { id: WorkerId(2), models: &[] };
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum Membership<'a> {
    Added(WorkerId),
    Removed(WorkerId),
    #[non_exhaustive]
    Replaced {
        old: WorkerId,
        new: WorkerId,
    },
    Relabelled(WorkerId),
    Resized(WorkerId),
    /// Every worker of every pool the engine decides over, after a resync;
    /// a host with a prefill and a decode pool sends one snapshot of both.
    Snapshot(&'a [WorkerId]),
    /// `id` left only its pool of each of `models`, and stays in every other. `Left` is said before
    /// its own `Relabelled`/`Resized`, or for a new id after `Replaced`.
    #[non_exhaustive]
    Left {
        id: WorkerId,
        models: &'a [String],
    },
}

impl<'a> Membership<'a> {
    /// The registration key of `old` under its new incarnation `new` ([`Membership::Replaced`]).
    #[must_use]
    pub const fn replaced(old: WorkerId, new: WorkerId) -> Self {
        Self::Replaced { old, new }
    }

    /// The worker `id` left its pool of each of `models` ([`Membership::Left`]).
    #[must_use]
    pub const fn left(id: WorkerId, models: &'a [String]) -> Self {
        Self::Left { id, models }
    }
}

/// A signal about one worker; not the named values a spec declares under `signals`
/// ([`SignalCells`](crate::load::SignalCells)), which a load row carries borrowed.
///
/// Cases may be added and each may gain a field: a `match` outside this crate keeps an arm for
/// the rest, ends a case's pattern with `..`, and makes a case by its call ([`Signal::load`],
/// [`Signal::health`], [`Signal::gateway_veto`]).
///
/// ```
/// use smg_grand_central::{
///     engine::{Health, WorkerId},
///     tracking::Signal,
/// };
/// let health = Signal::health(WorkerId(1), Health::default());
/// let veto = Signal::gateway_veto(WorkerId(1), 500_000);
/// assert!(matches!(health, Signal::Health { worker: WorkerId(1), .. }));
/// assert!(matches!(veto, Signal::GatewayVeto { until_micros: 500_000, .. }));
/// ```
///
/// ```compile_fail
/// use smg_grand_central::{
///     engine::{Health, WorkerId},
///     tracking::Signal,
/// };
/// let _ = Signal::Health { worker: WorkerId(1), health: Health::default() };
/// ```
///
/// ```compile_fail
/// use smg_grand_central::{engine::WorkerId, tracking::Signal};
/// let _ = Signal::GatewayVeto { worker: WorkerId(1), until_micros: 500_000 };
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum Signal<'a> {
    #[non_exhaustive]
    Load {
        worker: WorkerId,
        dp_rank: u16,
        row: LoadRow,
        /// When `row` was sampled, in microseconds since the host's origin; each host dates a
        /// polled report by its own rule. In-process only.
        sampled_at_micros: u64,
        signals: ReportSignals<'a>,
    },
    #[non_exhaustive]
    Health { worker: WorkerId, health: Health },
    #[non_exhaustive]
    GatewayVeto { worker: WorkerId, until_micros: u64 },
}

impl<'a> Signal<'a> {
    /// A load row of `worker`'s rank `dp_rank`, sampled at `sampled_at_micros`, with no named value
    /// ([`ReportSignals::NONE`]).
    #[must_use]
    pub const fn load(
        worker: WorkerId,
        dp_rank: u16,
        row: LoadRow,
        sampled_at_micros: u64,
    ) -> Self {
        Self::Load {
            worker,
            dp_rank,
            row,
            sampled_at_micros,
            signals: ReportSignals::NONE,
        }
    }

    /// The health of `worker` ([`Signal::Health`]).
    #[must_use]
    pub const fn health(worker: WorkerId, health: Health) -> Self {
        Self::Health { worker, health }
    }

    /// A gateway's veto on `worker` until `until_micros` on the host's clock
    /// ([`Signal::GatewayVeto`]).
    #[must_use]
    pub const fn gateway_veto(worker: WorkerId, until_micros: u64) -> Self {
        Self::GatewayVeto {
            worker,
            until_micros,
        }
    }

    /// A load signal with `signals` as the named values its report states; any other signal as is.
    #[must_use]
    pub const fn with_signals(self, signals: ReportSignals<'a>) -> Self {
        match self {
            Self::Load {
                worker,
                dp_rank,
                row,
                sampled_at_micros,
                ..
            } => Self::Load {
                worker,
                dp_rank,
                row,
                sampled_at_micros,
                signals,
            },
            other => other,
        }
    }
}

/// One kind of lifecycle event: one of the six calls of `Lifecycle`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum EventKind {
    Issued,
    Dispatched,
    Completed,
    Released,
    Membership,
    Signal,
}

impl EventKind {
    /// Every kind, in the order of its bit.
    pub const ALL: &'static [Self] = &Self::EVERY;

    pub(crate) const EVERY: [Self; 6] = [
        Self::Issued,
        Self::Dispatched,
        Self::Completed,
        Self::Released,
        Self::Membership,
        Self::Signal,
    ];

    const fn bit(self) -> u8 {
        1 << self as u8
    }
}

/// A set of kinds of lifecycle event, as bits over [`EventKind`].
#[derive(Clone, Copy, Default, PartialEq, Eq)]
pub struct EventSet(u8);

impl EventSet {
    /// No event.
    pub const NONE: Self = Self(0);

    pub const ALL: Self = {
        let mut set = Self::NONE;
        let mut at = 0;
        while at < EventKind::ALL.len() {
            set.0 |= EventKind::ALL[at].bit();
            at += 1;
        }
        set
    };

    /// The four kinds told of one lease: its issue, its dispatch, its completion and its release.
    pub const LEASE: Self = Self::NONE
        .with(EventKind::Issued)
        .with(EventKind::Dispatched)
        .with(EventKind::Completed)
        .with(EventKind::Released);

    #[must_use]
    pub const fn with(self, kind: EventKind) -> Self {
        Self(self.0 | kind.bit())
    }

    /// The kinds either set holds.
    #[must_use]
    pub const fn union(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }

    pub(crate) const fn intersection(self, other: Self) -> Self {
        Self(self.0 & other.0)
    }

    pub(crate) const fn without(self, other: Self) -> Self {
        Self(self.0 & !other.0)
    }

    #[cfg(feature = "in-process")]
    pub(crate) const fn bits(self) -> u8 {
        self.0
    }

    /// Whether the two sets hold a kind in common.
    #[must_use]
    pub const fn intersects(self, other: Self) -> bool {
        self.0 & other.0 != 0
    }

    /// The set of the kinds `kinds` yields.
    pub fn of(kinds: impl IntoIterator<Item = EventKind>) -> Self {
        let mut set = Self::NONE;
        for kind in kinds {
            set.0 |= kind.bit();
        }
        set
    }

    pub const fn contains(self, kind: EventKind) -> bool {
        self.0 & kind.bit() != 0
    }

    pub const fn is_empty(self) -> bool {
        self.0 == 0
    }
}

impl fmt::Debug for EventSet {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_set()
            .entries(EventKind::ALL.iter().filter(|kind| self.contains(**kind)))
            .finish()
    }
}

#[cfg(any(feature = "follower", feature = "controller"))]
pub(crate) mod wire;

#[cfg(test)]
#[path = "../../tests/unit/tracking/lease/tests.rs"]
mod tests;

//! Leader election over a single [`LeaseBackend`]. Use [`FileLease`] on one host,
//! `KubernetesLease` with the `kubernetes` feature, or [`Elector::alone`] for one replica.
//! Run [`Elector::tick`] on the election thread. On a planned stop call [`Elector::release`].
//! For handover or a reported higher term use [`Elector::step_down`].
//!
//! Each candidate measures expiry from first sight of the unchanged record using its
//! own `Instant`. Wall timestamps distinguish writes for observers and the API. On restart,
//! wait out a held record even under the same identity. The old fence may still be open.
//! The higher term signals a handover to the gateway. Absence before seeing any holder
//! carries no expiry wait. For loss after a held record see [`TickOutcome`].
//!
//! Shard threads check the [`Fence`] before sending each decision. Replicas must share timing
//! settings so the old fence closes before lease expiry. The residual window is the renew
//! deadline plus clock-rate skew, bounded by one decision's send. The controller's store
//! log must start the term before the controller can lead.
//!
//! On a shared lease, a missing record, a loss already waited out or a term-zero release
//! may hide a live holder. So may a file take in doubt. With a saved term, this risk
//! also applies if a held record differs in term or renewal, or if a release falls
//! below the saved term or fails to identify it as the original term.
//! Any hidden holder last renewed before the take, even if the record vanished during
//! the write. In these cases the fence opens one renew deadline after the confirmed write
//! returns, provided a renewal extends the window past that opening.

mod file;
#[cfg(feature = "kubernetes")]
mod kubernetes;

use std::{
    fmt,
    sync::Arc,
    time::{Duration, Instant, SystemTime, UNIX_EPOCH},
};

use arc_swap::ArcSwap;
pub use file::FileLease;
#[cfg(feature = "kubernetes")]
pub use kubernetes::{KubernetesLease, TERM_ANNOTATION};
use parking_lot::Mutex;
use serde::{Deserialize, Serialize};

use crate::tracking::LeaseId;

/// The timing of one election: lease duration, renew period and renew deadline.
/// Defaults match “Leader election” in `docs/service.md` (3 s duration, 1 s renew period,
/// 2 s renew deadline). For fewer handovers, a 15 s duration, 2 s period and 10 s deadline
/// leave a longer gap for the fallback profile to cover.
/// Outside this crate, override fields on the default and match with `..` to allow new fields.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct ElectionSettings {
    /// How long a candidate must see a held record unchanged before a fresh take.
    pub duration: Duration,
    /// How often the holder renews and the candidates look.
    pub renew_period: Duration,
    /// Time from the start of the last successful renewal until the fence closes on its own.
    pub renew_deadline: Duration,
}

impl Default for ElectionSettings {
    fn default() -> Self {
        Self {
            duration: Duration::from_secs(3),
            renew_period: Duration::from_secs(1),
            renew_deadline: Duration::from_secs(2),
        }
    }
}

impl ElectionSettings {
    /// Requires `0 < renew_period < renew_deadline < duration` and a duration that fits
    /// the record after rounding up to milliseconds.
    pub fn validate(&self) -> Result<(), ElectError> {
        if self.renew_period.is_zero() {
            return Err(ElectError::Settings("the renew period is zero"));
        }
        if self.renew_deadline <= self.renew_period {
            return Err(ElectError::Settings(
                "the renew deadline is not longer than the renew period",
            ));
        }
        if self.duration <= self.renew_deadline {
            return Err(ElectError::Settings(
                "the duration is not longer than the renew deadline",
            ));
        }
        whole_millis_up(self.duration)?;
        Ok(())
    }
}

/// One JSON line or a Kubernetes Lease spec and annotations. Defaults to no holder and term zero.
/// Outside this crate, set known fields on the default and match with `..` to allow new fields.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct LeaseRecord {
    /// The holder's identity; empty once released.
    pub holder: String,
    /// Rises on a change of holder, including a restart under the same identity. Fixed on renewal.
    pub term: u64,
    /// Wall time of the take, microseconds since the Unix epoch.
    pub acquired_at_micros: u64,
    /// Unix microseconds. Each renewal advances this stamp even if the wall clock goes back,
    /// so observers can detect the change.
    pub renewed_at_micros: u64,
    /// Milliseconds to wait on an unchanged record. Normally zero on release, except for
    /// an outstanding wait or a named handover (see [`Elector::release`]).
    pub duration_ms: u64,
    /// The holder and original term on a release. Older releases omit them.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub released_by: Option<(String, u64)>,
}

/// After record loss two holders can write the same acquire stamp. Keep both fields.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct Take {
    pub(crate) holder: String,
    pub(crate) stamp: u64,
}

/// A release can raise the term. Tell the term of the acquisition it ended.
type Teller = Box<dyn Fn(Option<(&Take, u64)>, Option<Instant>) -> Option<bool> + Send>;

impl Take {
    /// Within a matching term, older leaders omit the stamp, leaving only the holder to check.
    #[cfg(any(test, feature = "controller"))]
    pub(crate) fn counts_for(&self, lease: &Self) -> bool {
        self == lease || (self.stamp == 0 && self.holder == lease.holder)
    }

    /// A partial wire identity cannot bind a nomination or identify a take.
    #[cfg(feature = "controller")]
    pub(crate) fn stated(holder: String, stamp: u64, term: u64) -> Option<(Self, u64)> {
        let whole = !holder.is_empty() && stamp != 0 && term != 0;
        whole.then_some((Self { holder, stamp }, term))
    }
}

enum ReleaseUse {
    Frame,
    Nomination,
}

impl LeaseRecord {
    pub(crate) fn take(&self) -> Take {
        Take {
            holder: self.holder.clone(),
            stamp: self.acquired_at_micros,
        }
    }

    /// A release can raise the fencing term. A nomination names the exact term.
    fn allows(&self, purpose: ReleaseUse, take: &Take, term: u64) -> bool {
        if self.term == 0 {
            return matches!(purpose, ReleaseUse::Frame) && *self == Self::default();
        }
        if self.acquired_at_micros != take.stamp {
            return false;
        }
        let same = self
            .released_by
            .as_ref()
            .is_some_and(|(holder, original)| *holder == take.holder && *original == term);
        match purpose {
            ReleaseUse::Frame => self.term >= term && same,
            ReleaseUse::Nomination => self.term == term && (same || self.released_by.is_none()),
        }
    }
}

impl LeaseRecord {
    // Even failed steps publish the highest term seen. Reject bad terms before observation.
    fn checked(record: Option<Self>) -> Result<Option<Self>, ElectError> {
        match record {
            Some(record) if record.term >= TERM_CEILING => Err(ElectError::Term(record.term)),
            record => Ok(record),
        }
    }

    fn term_only(term: u64) -> Self {
        Self {
            term,
            ..Self::default()
        }
    }

    /// No holder is named: released, or never held.
    pub fn is_released(&self) -> bool {
        self.holder.is_empty()
    }

    pub fn duration(&self) -> Duration {
        Duration::from_millis(self.duration_ms)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum ConditionalWriteOutcome {
    Done,
    /// The comparison failed. The backend wrote no lease record.
    Moved,
}

/// A store holding the lease record, read and written conditionally.
/// Reads and writes may block the election thread. Keep them off the decision path.
/// `read` must return the last write unchanged for renewals and releases to work. The sole
/// exception is a Kubernetes release wait, rounded up to whole seconds for writes and comparisons.
/// The elector supplies the record last read or written. The backend must retain any
/// other condition on the write, such as the object's resource version.
pub trait LeaseBackend: Send {
    /// The record as stored now; `None` when no lease exists yet.
    fn read(&mut self) -> Result<Option<LeaseRecord>, ElectError>;

    /// Store `record` only if the lease still matches `expected` (`None` means absent).
    /// On mismatch return [`ConditionalWriteOutcome::Moved`] without writing the lease.
    fn write(
        &mut self,
        expected: Option<&LeaseRecord>,
        record: &LeaseRecord,
    ) -> Result<ConditionalWriteOutcome, ElectError>;

    /// Log location, such as a file path or an object's namespace and name.
    fn place(&self) -> String;
}

/// Exclusive bound for terms in lease IDs and membership life numbers (68 years at one per second).
/// Every lease term must be below it. Reports must leave room for a take (see [`term_said`]).
pub const TERM_CEILING: u64 = 1 << LeaseId::TERM_BITS;

#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum ElectError {
    #[error("election settings: {0}")]
    Settings(&'static str),
    #[error("election identity: {0}")]
    Identity(&'static str),
    #[error("the lease at {place}: {source}")]
    Io {
        place: String,
        #[source]
        source: std::io::Error,
    },
    #[error("the lease at {place} holds a record this build cannot read: {detail}")]
    Malformed { place: String, detail: String },
    #[error("election term: the next term {0} is not below the ceiling {ceiling}", ceiling = TERM_CEILING)]
    Term(u64),
    #[error("election stamp: {0} is the last a record counts, and no write moves past it")]
    Stamp(u64),
}

/// What one [`Elector::tick`] did. The enum is closed so a new outcome forces hosts to
/// decide whether to lead, follow or stop.
///
/// If a held record disappears or gives way to a lower-term release, its holder may
/// still lead. Wait its duration from first seeing the change and follow nobody.
/// An unheld record can also carry a wait (manual clearing or [`Elector::release`]).
/// While waiting on that record, a candidate in its own hold answers `Waiting`
/// unless it is still waiting out the loss of the held record.
#[derive(Clone, Debug, PartialEq, Eq)]
#[expect(
    clippy::exhaustive_enums,
    reason = "closed by its doc: a host acts on each form, and a new one must stop its build"
)]
pub enum TickOutcome {
    /// The lease was taken. Check [`Fence::leader_term`] before serving.
    Acquired { term: u64 },
    /// A renewal can extend the window past a delayed opening.
    Renewed { term: u64 },
    /// The lease moved or the saved term no longer matches. The fence closes.
    /// `holder` names the new holder if known.
    Lost { term: u64, holder: String },
    /// The record names this holder while the candidate waits for a change or expiry.
    Following { holder: String, term: u64 },
    /// `term` identifies the last held record while waiting out its loss, or the unheld
    /// record while waiting on its duration or sync.
    Gone { term: u64 },
    /// The lease stands free. A hold, cleanup or the clock delays the take.
    /// `term` is the highest term this candidate saw.
    Waiting { term: u64 },
    /// The conditional write lost a race. The next tick reads again.
    Raced,
}

/// Lock-free snapshot of the term and leadership window, replaced as a unit.
/// See [`ElectionSettings::renew_deadline`] for the time limit.
#[derive(Debug)]
pub struct Fence {
    lead: ArcSwap<Lead>,
}

#[derive(Debug, Default)]
struct Lead {
    term: u64,
    take: Take,
    /// No window without a lease or if the opening is at or beyond the deadline.
    window: Option<(Instant, Instant)>,
}

impl Lead {
    fn term_at(&self, now: Instant) -> Option<u64> {
        let (opens, until) = self.window?;
        (opens <= now && now <= until).then_some(self.term)
    }

    fn turns_at(&self, now: Instant) -> Option<Instant> {
        let (opens, until) = self.window?;
        if now < opens {
            Some(opens)
        } else {
            (now <= until).then_some(until)
        }
    }
}

impl Fence {
    fn new() -> Self {
        Self {
            lead: ArcSwap::from_pointee(Lead::default()),
        }
    }

    /// Returns `None` without a lease, before opening or past the deadline, even if the
    /// election thread stalls or exits. Past the deadline shards answer `NotLeader` with
    /// an empty address and release nothing.
    pub fn leader_term(&self, now: Instant) -> Option<u64> {
        self.lead.load().term_at(now)
    }

    /// Frames carry the last held term even when not leading, or zero before the first lease.
    pub fn term(&self) -> u64 {
        self.lead.load().term
    }

    /// When waiting for a role change, sleep until the opening or the current window's end.
    /// The fence closes after that end. With no window or an expired one, only an elector
    /// write can change [`Fence::leader_term`], so this returns `None`.
    pub fn turns_at(&self, now: Instant) -> Option<Instant> {
        self.lead.load().turns_at(now)
    }

    /// Use this snapshot for work tied to leadership. A term always comes with its window's
    /// end. Separate reads of [`Fence::leader_term`] and [`Fence::turns_at`] can straddle a
    /// release and leave the reader with a term but no wake-up time.
    pub fn term_and_turn(&self, now: Instant) -> (Option<u64>, Option<Instant>) {
        let lead = self.lead.load();
        (lead.term_at(now), lead.turns_at(now))
    }

    /// One snapshot yields the take only if this process leads under `term` at `now`.
    #[cfg_attr(
        not(feature = "controller"),
        expect(dead_code, reason = "the replication stream is its one reader")
    )]
    pub(crate) fn take_under(&self, term: u64, now: Instant) -> Option<Take> {
        let lead = self.lead.load();
        (lead.term_at(now) == Some(term)).then(|| lead.take.clone())
    }

    fn set(&self, term: u64, take: Take, window: Option<(Instant, Instant)>) {
        self.lead.store(Arc::new(Lead { term, take, window }));
    }
}

const UNSYNCED_WAIT_PERIODS: u32 = 2;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Named {
    term: u64,
    successor: bool,
    matched: bool,
}

/// `since` dates the first sight of this exact record.
struct Observation {
    record: LeaseRecord,
    since: Instant,
    // Our unfinished take stays ours if a retry fails before replacing it.
    pending: bool,
}

enum Backend {
    Single(Box<dyn LeaseBackend>),
    #[cfg_attr(
        not(feature = "controller"),
        expect(dead_code, reason = "only controllers save terms")
    )]
    Files {
        lease: FileLease,
        issued: FileLease,
    },
}

impl Backend {
    fn lease(&mut self) -> &mut dyn LeaseBackend {
        match self {
            Self::Single(backend) => backend.as_mut(),
            Self::Files { lease, .. } => lease,
        }
    }
}

/// One candidate and its shared [`Fence`] in one election.
pub struct Elector {
    backend: Backend,
    identity: String,
    settings: ElectionSettings,
    fence: Arc<Fence>,
    observed: Option<Observation>,
    held: Option<LeaseRecord>,
    /// A failed write may still land, even after a read. A matching record is ours.
    /// Keep the attempt until a confirmed write or a superseding record.
    attempted: Option<LeaseRecord>,
    /// First-sighting instant for a pending synced takeover attempt whose write erred,
    /// re-checked under the lag lock when `observe` reads the landed record.
    attempted_sync: Option<Instant>,
    /// The first unfamiliar write under our identity may be a prior run's. A second signals
    /// a duplicate. Refuse until expiry, release, disappearance or a change of holder.
    strangers: u32,
    /// A floor can exceed a healthy record. Detect regressions against stored terms alone.
    highest_stored_term: u64,
    floor: u64,
    /// A fresh acquire stamp must exceed all observed and attempted stamps, even after
    /// record loss or a backwards clock step.
    highest_stamp: u64,
    /// The last held record's term and duration, including our writes.
    /// A release under a lower term cannot be that holder's.
    last_held: Option<(u64, Duration)>,
    /// First sight of loss per `gone`. A held record or a release at or above the last
    /// held term resets it.
    gone_since: Option<Instant>,
    /// When the window opens: the take's instant, a renew deadline after the confirmed write if a
    /// previous holder may still lead, or a late renewal's instant. `None` without a lease.
    opens: Option<Instant>,
    /// The end of the last stamped window. A renewal by this deadline preserves the opening.
    until: Option<Instant>,
    /// A previous holder may still lead. A take in doubt keeps this wait
    /// until a confirmed write can date the opening.
    waits: bool,
    /// Calls without an instant use the later of the clock and the latest tick or step-down.
    stepped: Option<Instant>,
    alone: bool,
    /// After [`Elector::step_down`], block new takes until this instant. While the hold
    /// is set, a holder retries release in place of renewal.
    hold: Option<Instant>,
    /// Keep the handover wait through release retries until our next take.
    stated: Duration,
    named: Option<Named>,
    /// Last held take, whether its term was new to us at first sight, and when last
    /// seen held. See `Elector::named_under` for the binding rule.
    held_take: Option<(Take, bool, Instant)>,
    started: bool,
    at_take: Option<Box<dyn Fn() + Send>>,
    unsynced: Option<Box<dyn Fn(Instant) -> Option<bool> + Send>>,
    tell: Option<Teller>,
    /// A failed read, a regressed term or an unmatched release
    /// prevents inferring a take until an eligible holder is seen again.
    take_in_doubt: bool,
    /// Whether this run's last take waited for its sync, set by an attempt that may have landed.
    took_unsynced: bool,
    /// Whether this run's last take replaced a record another replica wrote, and if so
    /// whether this replica's standby was synced, as that take judged it.
    took_over: Option<bool>,
    /// Whether an unstarted unsynced takeover is still owed across retries over this
    /// replica's own release, kept apart from `took_over` so retries do not recount takeovers.
    carried_unsynced: bool,
    /// Whether another replica wrote the last record this run read that named a writer. A
    /// lost or emptied record keeps the answer.
    read_other_record: bool,
    /// Whether this run's last step waited out a release for its sync alone.
    waits_out_of_sync: bool,
    pace: Option<Pace>,
    clock_wait: Option<(u64, Duration)>,
}

/// A lone elector waits out its term's second. Shared takes never wait for the clock.
#[derive(Clone)]
pub(crate) struct Pace {
    start: u64,
    wall: Arc<dyn Fn() -> SystemTime + Send + Sync>,
}

impl Pace {
    fn second(&self) -> Option<u64> {
        (self.wall)()
            .duration_since(UNIX_EPOCH + TERMS_FROM)
            .ok()
            .map(|elapsed| elapsed.as_secs())
    }

    pub(crate) fn until(&self, second: u64) -> Option<Duration> {
        (UNIX_EPOCH + TERMS_FROM + Duration::from_secs(second))
            .duration_since((self.wall)())
            .ok()
            .filter(|left| !left.is_zero())
    }
}

/// The date terms count their seconds from: 2026-01-01T00:00:00Z.
pub(crate) const TERMS_FROM: Duration = Duration::from_secs(1_767_225_600);

impl fmt::Debug for Elector {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let place = match &self.backend {
            Backend::Single(backend) => backend.place(),
            Backend::Files { lease, .. } => lease.place(),
        };
        f.debug_struct("Elector")
            .field("place", &place)
            .field("identity", &self.identity)
            .field("settings", &self.settings)
            .field("held", &self.held)
            .finish_non_exhaustive()
    }
}

impl Elector {
    /// Validates timing and rejects an empty identity, which signals release.
    /// Use a unique, directly dialable controller identity (`controller-id@host:port`).
    pub fn new(
        backend: Box<dyn LeaseBackend>,
        identity: impl Into<String>,
        settings: ElectionSettings,
    ) -> Result<Self, ElectError> {
        Self::candidate(Backend::Single(backend), identity.into(), settings)
    }

    fn candidate(
        backend: Backend,
        identity: String,
        settings: ElectionSettings,
    ) -> Result<Self, ElectError> {
        settings.validate()?;
        if identity.is_empty() {
            return Err(ElectError::Identity("the identity is empty"));
        }
        Ok(Self {
            backend,
            identity,
            settings,
            fence: Arc::new(Fence::new()),
            observed: None,
            held: None,
            attempted: None,
            attempted_sync: None,
            strangers: 0,
            highest_stored_term: 0,
            floor: 0,
            highest_stamp: 0,
            last_held: None,
            gone_since: None,
            opens: None,
            until: None,
            waits: false,
            stepped: None,
            alone: false,
            hold: None,
            stated: Duration::ZERO,
            named: None,
            held_take: None,
            started: false,
            at_take: None,
            unsynced: None,
            tell: None,
            take_in_doubt: false,
            took_unsynced: false,
            took_over: None,
            carried_unsynced: false,
            read_other_record: false,
            waits_out_of_sync: false,
            pace: None,
            clock_wait: None,
        })
    }

    /// Restoring the lease file must leave the last issued term intact.
    #[cfg(feature = "controller")]
    pub(crate) fn on_file(
        lease: FileLease,
        identity: String,
        settings: ElectionSettings,
    ) -> Result<Self, ElectError> {
        let issued = FileLease::new(lease.path().with_added_extension("term"));
        Self::candidate(Backend::Files { lease, issued }, identity, settings)
    }

    /// A single replica with a private store can lead immediately on acquisition.
    /// Even a [`MemoryLease`] passed to [`Elector::new`] retains the opening wait on
    /// an absent record because clones can share the lease.
    pub fn alone(
        identity: impl Into<String>,
        settings: ElectionSettings,
    ) -> Result<Self, ElectError> {
        let mut elector = Self::new(Box::new(MemoryLease::new()), identity, settings)?;
        elector.alone = true;
        Ok(elector)
    }

    pub fn fence(&self) -> Arc<Fence> {
        Arc::clone(&self.fence)
    }

    /// Runs on the tick caller's thread after the take's write and fence update, only
    /// for takes whose term the store log started. Renewals skip it. Check the fence
    /// before acting for the term. The window may already have ended or may still
    /// be waiting to open.
    #[cfg(any(test, feature = "controller"))]
    pub(crate) fn at_take(&mut self, step: impl Fn() + Send + 'static) {
        self.at_take = Some(Box::new(step));
    }

    /// Check the kept frame against the last take reported by `tells_take`, using the
    /// first sight of the record or its loss; `None` where no standby runs. An unsynced
    /// candidate normally waits two extra renew periods (see `named_successor_under`).
    #[cfg(any(test, feature = "controller"))]
    pub(crate) fn unsynced_at(
        &mut self,
        unsynced: impl Fn(Instant) -> Option<bool> + Send + 'static,
    ) {
        self.unsynced = Some(Box::new(unsynced));
    }

    /// Report a held take only at or above the highest known term. After loss or release,
    /// infer that take only if no read since seeing it held failed and every nonempty
    /// release confirms its holder, original term and stamp at or above that term.
    /// A take lost between reads can leave no trace. Closing our fence on release or
    /// loss leaves the lag's take for the next read to update, favoring a wait.
    #[cfg(feature = "controller")]
    pub(crate) fn tells_take(
        &mut self,
        tell: impl Fn(Option<(&Take, u64)>, Option<Instant>) -> Option<bool> + Send + 'static,
    ) {
        self.tell = Some(Box::new(tell));
    }

    fn lease_take(&self, current: Option<&LeaseRecord>) -> Option<(&Take, u64)> {
        let (take, ..) = self.held_take.as_ref()?;
        let (term, _) = self.last_held?;
        if self.take_in_doubt {
            return None;
        }
        current
            .is_none_or(|record| record.allows(ReleaseUse::Frame, take, term))
            .then_some((take, term))
    }

    fn hold_take(
        &mut self,
        take: Take,
        term: u64,
        alone: bool,
        now: Instant,
        synced_at: Option<Instant>,
    ) -> Option<bool> {
        self.take_in_doubt = term < self.highest_term();
        let synced = self
            .tell
            .as_ref()
            .and_then(|tell| tell((!self.take_in_doubt).then_some((&take, term)), synced_at));
        self.held_take = Some((take, alone, now));
        synced
    }

    fn read_lease(&mut self) -> Result<Option<LeaseRecord>, ElectError> {
        self.backend
            .lease()
            .read()
            .and_then(LeaseRecord::checked)
            .inspect_err(|_| self.doubt_take())
    }

    fn doubt_take(&mut self) {
        self.take_in_doubt = true;
        if let Some(tell) = &self.tell {
            tell(None, None);
        }
    }

    #[cfg(any(test, feature = "controller"))]
    pub(crate) fn took_unsynced(&self) -> bool {
        self.took_unsynced
    }

    /// `Some(synced)` where this run's last take replaced a record another replica wrote.
    /// A replica that runs no standby is not synced.
    #[cfg(any(test, feature = "controller"))]
    pub(crate) fn took_over(&self) -> Option<bool> {
        self.took_over
    }

    #[cfg(feature = "controller")]
    pub(crate) fn waits_out_of_sync(&self) -> bool {
        self.waits_out_of_sync
    }

    /// Check before naming a successor for [`Elector::step_down`]. Returning true requests the wait
    /// in [`Elector::release`]. A lone elector skips it because only its own take could see it.
    /// A take still waiting to lead cannot nominate anyone. The next candidate must
    /// inherit the remaining wait because it may cover a hidden holder.
    #[cfg(any(test, feature = "controller"))]
    pub(crate) fn names_a_successor(&mut self) -> bool {
        let names = !self.waits_to_lead();
        if names && !self.alone {
            self.stated = self.settings.renew_period / 2;
        }
        names
    }

    /// After the release attempt returns, the leader names the same successor at the end
    /// of each stream for that term. Even on failure its fence closed for good and it owed
    /// no wait. Any standby with a binding nomination can skip the matching release duration.
    /// The successor steps immediately. Other notified standbys wait at least one renew
    /// period. Conditional writes, local holds and waits for lost records still apply.
    ///
    /// Bind only to the last take seen held, under `term` (see [`Take::counts_for`]). At first
    /// sight its term must exceed all terms counted from held records, releases, reports and
    /// our own takes. The first matching release read must end within one renew deadline
    /// of last seeing the take held. The waiver then lasts until another nomination, our
    /// next take or sight of a different held take. A manually restored release can still
    /// match (`named_leave`) after an intervening take we never saw.
    #[cfg(any(test, feature = "controller"))]
    pub(crate) fn named_under(&mut self, term: u64, take: &Take) {
        let bound = self.last_held.is_some_and(|(held, _)| held == term)
            && self
                .held_take
                .as_ref()
                .is_some_and(|(held, alone, _)| *alone && take.counts_for(held));
        self.named = bound.then_some(Named {
            term,
            successor: false,
            matched: false,
        });
    }

    /// `Elector::named_under` for the named successor: no wait for its sync.
    #[cfg(feature = "controller")]
    pub(crate) fn named_successor_under(&mut self, term: u64, take: &Take) {
        self.named_under(term, take);
        if let Some(named) = &mut self.named {
            named.successor = true;
        }
    }

    /// Match the bound term and stamp, plus the original holder and term when present.
    /// Older writers may omit the pair even on file rewrites, leaving only term and stamp,
    /// which can repeat after loss. See `named_under` for expiry.
    fn named_leave(&self, record: &LeaseRecord, seen: Instant) -> bool {
        let (Some(named), Some((take, _, held))) = (self.named, &self.held_take) else {
            return false;
        };
        record.allows(ReleaseUse::Nomination, take, named.term)
            && (named.matched
                || seen.saturating_duration_since(*held) <= self.settings.renew_deadline)
    }

    /// A possible previous leader delays opening. Loss or release ends this holder's wait.
    pub fn waits_to_lead(&self) -> bool {
        !self.owed().is_zero()
    }

    fn owed(&self) -> Duration {
        let latest = self.latest();
        self.opens.map_or(Duration::ZERO, |opens| {
            opens.saturating_duration_since(latest)
        })
    }

    fn latest(&self) -> Instant {
        let clock = Instant::now();
        self.stepped.map_or(clock, |at| at.max(clock))
    }

    fn step_at(&mut self, now: Instant) {
        self.stepped = Some(self.stepped.map_or(now, |at| at.max(now)));
    }

    pub fn is_alone(&self) -> bool {
        self.alone
    }

    pub fn identity(&self) -> &str {
        &self.identity
    }

    pub fn settings(&self) -> ElectionSettings {
        self.settings
    }

    /// Holding the last known write does not authorize serving. Check [`Fence::leader_term`].
    pub fn is_holder(&self) -> bool {
        self.held.is_some()
    }

    /// Last observed lease record for `Leader`.
    pub fn observed(&self) -> Option<&LeaseRecord> {
        self.observed.as_ref().map(|o| &o.record)
    }

    /// The start term sets a minimum below the ceiling for our takes. It does not count
    /// as a seen term, so a standby can follow a lower term.
    #[cfg(feature = "controller")]
    pub(crate) fn starts_at(
        &mut self,
        term: u64,
        wall: impl Fn() -> SystemTime + Send + Sync + 'static,
    ) -> Result<(), ElectError> {
        term_said(Some(term.saturating_sub(1)))?;
        self.pace = Some(Pace {
            start: term,
            wall: Arc::new(wall),
        });
        Ok(())
    }

    /// Lone binds can overlap, so recheck the start second under the spec store lock.
    #[cfg(feature = "controller")]
    pub(crate) fn begin_serving(&mut self) -> Result<Option<Pace>, ElectError> {
        let Some(pace) = self.pace.as_mut().filter(|_| self.alone) else {
            return Ok(self.single_record_clock().cloned());
        };
        let second = pace.second().ok_or(ElectError::Settings(
            "the wall clock reads before the start of controller terms",
        ))?;
        term_said(Some(second.saturating_sub(1)))?;
        pace.start = pace.start.max(second);
        Ok(Some(pace.clone()))
    }

    /// The loop retries a lone take at the clock boundary.
    #[cfg(feature = "controller")]
    pub(crate) fn clock_wait(&self) -> Option<(u64, Duration)> {
        self.clock_wait
    }

    fn single_record_clock(&self) -> Option<&Pace> {
        self.pace
            .as_ref()
            .filter(|_| !self.alone && matches!(self.backend, Backend::Single(_)))
    }

    /// The highest stored or reported term this run counted. The standing names no holder
    /// below it. A fresh take must exceed it, but a landed attempt can match it.
    pub fn highest_term(&self) -> u64 {
        self.highest_stored_term.max(self.floor)
    }

    /// Call every renew period. A holder keeps its record on an inconclusive error,
    /// but the fence expires independently. A failed lease read withdraws standby
    /// sync until the take can be confirmed again.
    pub fn tick(&mut self, now: Instant) -> Result<TickOutcome, ElectError> {
        self.tick_taking(now, |_, _| true)
    }

    /// Like [`Elector::tick`]. After a take lands, `taken` receives the term and whether this
    /// replica's standby was synced (true when not taking over from another replica, unless
    /// carrying an unstarted unsynced takeover across a retry). It returns whether the store log
    /// started the term. The fence publishes the term only after `taken` returns. On false the
    /// lease stays held, no window opens on acquisition or renewal, and `at_take` is skipped.
    pub(crate) fn tick_taking(
        &mut self,
        now: Instant,
        taken: impl FnOnce(u64, bool) -> bool,
    ) -> Result<TickOutcome, ElectError> {
        self.tick_with_readiness(now, true, taken)
    }

    pub(crate) fn tick_with_readiness(
        &mut self,
        now: Instant,
        ready: bool,
        taken: impl FnOnce(u64, bool) -> bool,
    ) -> Result<TickOutcome, ElectError> {
        self.clock_wait = None;
        self.step_at(now);
        let current = self.read_lease()?;
        // A holder can write during a slow read. Measure follower waits between read
        // ends. Use the earlier `now` for the holder's fence and hold.
        let seen = Instant::now().max(now);
        self.observe(current.as_ref(), seen);
        match self.held.clone() {
            Some(mine) if self.hold.is_some() => self.leave(current, &mine),
            Some(mine) => self.renew(current, mine, now),
            None => self.acquire(current, now, seen, ready, taken),
        }
    }

    /// Close the fence before trying to release under the highest term seen so the next
    /// fresh take exceeds it. Return true on success or if a reread finds a release at
    /// or above our term, including a write that landed despite an error. Otherwise
    /// return false, including when we held nothing. On error we retain the record for
    /// retry. Outside a step-down hold a tick may renew instead, or report
    /// [`TickOutcome::Lost`] if the release landed.
    ///
    /// Normally the duration is zero. Before opening, pass on the remaining wait rounded
    /// up. Candidates time it from first sight so they cannot take before that opening.
    /// Allow one look to see the release and one past its wait, apart from other delays.
    /// A named handover on a shared lease requests the longer of half a renew period and
    /// the wait still owed. Only a matching nomination can waive the release duration.
    pub fn release(&mut self) -> Result<bool, ElectError> {
        let Some(mine) = self.held.clone() else {
            return Ok(false);
        };
        self.fence.set(mine.term, mine.take(), None);
        let released = LeaseRecord {
            holder: String::new(),
            term: self.highest_term().max(mine.term),
            acquired_at_micros: mine.acquired_at_micros,
            renewed_at_micros: next_wall_micros(mine.renewed_at_micros)?,
            duration_ms: whole_millis_up(self.owed().max(self.stated))?,
            released_by: Some((mine.holder.clone(), mine.term)),
        };
        let written = match self.write(Some(&mine), &released, None) {
            Ok(written) => written,
            Err(err) => {
                // Keep a possible renewal for adoption. A landed release can also be
                // recognized by its state and term.
                if self.attempted.is_none() {
                    self.attempted = Some(released);
                }
                return Err(err);
            }
        };
        match written {
            ConditionalWriteOutcome::Done => {
                self.held = None;
                self.attempted = None;
                self.opens = None;
                if let Some(observation) = &mut self.observed {
                    // Our own next take owes the wait too. Date it no earlier than the
                    // release write's return or the end of the take's read.
                    observation.since = observation.since.max(Instant::now());
                    observation.record = released;
                    observation.pending = false;
                }
                Ok(true)
            }
            ConditionalWriteOutcome::Moved => {
                // Keep the record for retry if the reread fails.
                let stored = self.read_lease()?;
                self.observe_again(stored.as_ref());
                self.held = None;
                match (stored, self.attempted.take()) {
                    // Release the renewal that landed despite its error.
                    (Some(stored), Some(attempted))
                        if stored == attempted && !stored.is_released() =>
                    {
                        self.held = Some(stored);
                        self.release()
                    }
                    (stored, _) => {
                        self.opens = None;
                        Ok(stored
                            .is_some_and(|stored| stored.is_released() && stored.term >= mine.term))
                    }
                }
            }
        }
    }

    /// Request handover with `None` or report a term. [`term_said`] rejects invalid terms
    /// before they count. A holder at or above a reported term stays. Otherwise it calls
    /// [`Elector::release`] and forgoes new takes for its record's duration from `now`.
    /// On failure a shared holder keeps its fence closed and retries release instead of
    /// renewing on ticks that read the lease, until release or loss. A lone elector skips
    /// the hold but still observes any configured clock pacing.
    ///
    /// A report adds no hold for a candidate. It tries to raise an observed lower release
    /// to the highest term counted unless the record is gone or has term zero. The report
    /// counts even if that write fails. A candidate that finds its pending take landed
    /// below the floor tries to release it without leading. `None` leaves a pending take alone.
    /// Returns true only for a release, never for raising its term.
    pub fn step_down(&mut self, above: Option<u64>, now: Instant) -> Result<bool, ElectError> {
        term_said(above)?;
        self.step_at(now);
        self.floor = self.floor.max(above.unwrap_or(0));
        let duration = match &self.held {
            Some(mine) if above.is_none_or(|term| term > mine.term) => mine.duration(),
            Some(_) => return Ok(false),
            None => return self.raise(above, now),
        };
        self.hold = (!self.alone).then_some(now + duration);
        self.release()
    }

    /// Raising a gone or term-zero record could disguise a live holder's loss as a
    /// voluntary release. If a new holder wins the write race, the gateway can report
    /// the term directly to it. A later report still counts a floor we failed to write.
    fn raise(&mut self, above: Option<u64>, now: Instant) -> Result<bool, ElectError> {
        let gone = self
            .gone(self.observed.as_ref().map(|seen| &seen.record))
            .is_some();
        let (Some(_), Some(observation)) = (above, self.observed.as_ref()) else {
            return Ok(false);
        };
        let term = self.highest_term();
        let seen = observation.record.clone();
        if gone || !seen.is_released() || seen.term == 0 || seen.term >= term {
            return Ok(false);
        }
        let raised = LeaseRecord {
            term,
            renewed_at_micros: next_wall_micros(seen.renewed_at_micros)?,
            ..seen.clone()
        };
        if self.write(Some(&seen), &raised, None)? == ConditionalWriteOutcome::Done {
            // Restart any release wait from this sight of the raised record.
            if let Some(observation) = self.observed.as_mut() {
                observation.since = observation.since.max(now);
                observation.record = raised;
            }
        }
        Ok(false)
    }

    /// Count every attempted stamp. A file take must save its term before leading.
    /// A refresh saves it first so a local failure cannot keep resetting a standby's wait.
    fn write(
        &mut self,
        current: Option<&LeaseRecord>,
        next: &LeaseRecord,
        previous: Option<&LeaseRecord>,
    ) -> Result<ConditionalWriteOutcome, ElectError> {
        self.highest_stamp = self
            .highest_stamp
            .max(next.acquired_at_micros)
            .max(next.renewed_at_micros);
        let refresh =
            self.held.is_some() || self.observed.as_ref().is_some_and(|seen| seen.pending);
        let outcome = match (&mut self.backend, previous) {
            (Backend::Files { lease, issued }, Some(last)) if refresh => {
                lease.refresh(current, next, issued, last)?
            }
            (backend, _) => backend.lease().write(current, next)?,
        };
        if outcome == ConditionalWriteOutcome::Done {
            self.highest_stored_term = self.highest_stored_term.max(next.term);
        }
        if let (Backend::Files { issued, .. }, Some(last)) = (&mut self.backend, previous) {
            if !refresh && outcome == ConditionalWriteOutcome::Done {
                issued.save_term(last, next)?;
            }
            let stored = self.read_lease()?;
            if stored.as_ref() != Some(next) {
                self.observe_again(stored.as_ref());
                return Ok(ConditionalWriteOutcome::Moved);
            }
        }
        Ok(outcome)
    }

    fn leave(
        &mut self,
        current: Option<LeaseRecord>,
        mine: &LeaseRecord,
    ) -> Result<TickOutcome, ElectError> {
        if self.release()? {
            return Ok(TickOutcome::Waiting {
                term: self.highest_term(),
            });
        }
        // Another candidate or a manual rewrite may have moved the record.
        Ok(self.lose(mine.term, current.filter(|record| record != mine)))
    }

    /// Whether this replica wrote `record`: its holder, or the replica a release names. A release
    /// naming none is this replica's if it ends the last take this run saw held, and that take
    /// was this replica's.
    fn wrote(&self, record: &LeaseRecord) -> bool {
        match &record.released_by {
            _ if !record.is_released() => record.holder == self.identity,
            Some((holder, _)) => *holder == self.identity,
            None => {
                self.last_held.is_some_and(|(term, _)| term == record.term)
                    && self.held_take.as_ref().is_some_and(|(take, ..)| {
                        take.holder == self.identity && take.stamp == record.acquired_at_micros
                    })
            }
        }
    }

    fn gone(&self, current: Option<&LeaseRecord>) -> Option<(u64, Duration)> {
        let (term, duration) = self.last_held?;
        match current {
            Some(record) if !record.is_released() || record.term >= term => None,
            _ => Some((term, duration)),
        }
    }

    /// Count rereads after a lost write race just like tick reads. An unchanged record
    /// keeps its first sight time. Inlined into the tick, its main caller; rereads go
    /// through the cold, out-of-line `Elector::observe_again`.
    #[inline(always)]
    fn observe(&mut self, current: Option<&LeaseRecord>, now: Instant) {
        // An emptied record names no writer: the one before it stays the last read.
        let names_writer = |record: &&LeaseRecord| {
            record.term > 0 || !record.is_released() || record.released_by.is_some()
        };
        if let Some(record) = current.filter(names_writer) {
            self.read_other_record = !self.wrote(record);
        }
        if self.gone(current).is_some() {
            self.gone_since.get_or_insert(now);
        } else {
            self.gone_since = None;
        }
        if let Some(record) = current.filter(|record| !record.is_released()) {
            // Check the term before counting it. In lease order the previous take's
            // release cannot follow a different held take.
            let take = record.take();
            let same = self.last_held.is_some_and(|(term, _)| term == record.term)
                && self
                    .held_take
                    .as_ref()
                    .is_some_and(|(held, ..)| *held == take);
            let alone = if same {
                self.held_take.as_ref().is_some_and(|&(_, alone, _)| alone)
            } else {
                self.named = None;
                record.term > self.highest_term()
            };
            let pending_sync = (self.held.is_none() && self.attempted.as_ref() == Some(record))
                .then(|| self.attempted_sync.take())
                .flatten();
            if self.hold_take(take, record.term, alone, now, pending_sync) == Some(false) {
                self.took_over = Some(false);
                self.carried_unsynced = true;
            }
            self.last_held = Some((record.term, record.duration()));
        } else if let Some(tell) = &self.tell {
            let told = self.lease_take(current);
            let doubtful = current.is_some() && told.is_none();
            tell(told, None);
            self.take_in_doubt |= doubtful;
        }
        // An initial take with a lost reply can still land after an absent read.
        let Some(record) = current else {
            self.observed = None;
            self.strangers = 0;
            return;
        };
        // Kept at the read: a step that fails after it loses no match.
        let matched = record.is_released() && self.named_leave(record, now);
        if let Some(word) = self.named.as_mut().filter(|_| matched) {
            word.matched = true;
        }
        self.highest_stored_term = self.highest_stored_term.max(record.term);
        self.highest_stamp = self
            .highest_stamp
            .max(record.acquired_at_micros)
            .max(record.renewed_at_micros);
        if self.observed.as_ref().is_some_and(|o| o.record == *record) {
            return;
        }
        let attempted = self.attempted.as_ref() == Some(record);
        if !attempted {
            self.attempted = None;
            self.attempted_sync = None;
            self.strangers = if record.holder == self.identity {
                self.strangers.saturating_add(1)
            } else {
                0
            };
        }
        self.observed = Some(Observation {
            record: record.clone(),
            since: now,
            pending: attempted && self.held.is_none() && !record.is_released(),
        });
    }

    #[cold]
    #[inline(never)]
    fn observe_again(&mut self, current: Option<&LeaseRecord>) {
        self.observe(current, self.latest());
    }

    fn renew(
        &mut self,
        current: Option<LeaseRecord>,
        mut mine: LeaseRecord,
        now: Instant,
    ) -> Result<TickOutcome, ElectError> {
        if current.as_ref() != Some(&mine) {
            match (current, self.attempted.take()) {
                // Adopt a landed renewal. A landed release leaves the fence closed.
                (Some(stored), Some(attempted)) if stored == attempted && !stored.is_released() => {
                    mine = stored;
                    self.held = Some(mine.clone());
                }
                (current, _) => return Ok(self.lose(mine.term, current)),
            }
        }
        let last = self.last_issued()?;
        let file = matches!(self.backend, Backend::Files { .. });
        if file && last.term != mine.term {
            return Ok(self.lose(mine.term, None));
        }
        let renewed = LeaseRecord {
            renewed_at_micros: next_wall_micros(
                mine.renewed_at_micros.max(last.renewed_at_micros),
            )?,
            ..mine.clone()
        };
        let written = match self.write(Some(&mine), &renewed, Some(&last)) {
            Ok(written) => written,
            Err(err) => {
                self.attempted = Some(renewed);
                if file && self.last_issued()?.term != mine.term {
                    self.attempted = None;
                    return Ok(self.lose(mine.term, None));
                }
                return Err(err);
            }
        };
        match written {
            ConditionalWriteOutcome::Done => {
                self.attempted = None;
                self.observed = Some(Observation {
                    record: renewed.clone(),
                    since: now,
                    pending: false,
                });
                self.held = Some(renewed);
                if self.started {
                    self.stamp(mine.term, mine.take(), now);
                }
                Ok(TickOutcome::Renewed { term: mine.term })
            }
            ConditionalWriteOutcome::Moved => {
                let current = self.read_lease()?;
                self.observe_again(current.as_ref());
                match (current, self.attempted.take()) {
                    // An earlier attempt may have landed between the read and write.
                    (Some(stored), Some(attempted))
                        if stored == attempted && !stored.is_released() =>
                    {
                        self.held = Some(stored.clone());
                        self.renew(Some(stored.clone()), stored, now)
                    }
                    (current, _) => Ok(self.lose(mine.term, current)),
                }
            }
        }
    }

    /// A late renewal starts a new window, still subject to the take's opening.
    /// A take whose deadline never passes that opening never leads.
    fn stamp(&mut self, term: u64, take: Take, now: Instant) {
        let opens = match self.opens {
            Some(opens) if opens > now || self.until.is_some_and(|until| now <= until) => opens,
            _ => now,
        };
        self.opens = Some(opens);
        let until = later(now, self.settings.renew_deadline);
        self.until = Some(until);
        self.fence
            .set(term, take, (opens < until).then_some((opens, until)));
    }

    /// A holder may have renewed while the take was in flight, so any
    /// wait runs from the write's return, not the start of the step.
    fn opening(&self, waits: bool, now: Instant) -> Instant {
        if waits {
            later(Instant::now().max(now), self.settings.renew_deadline)
        } else {
            now
        }
    }

    fn took(&mut self) {
        self.stated = Duration::ZERO;
        self.named = None;
    }

    fn lose(&mut self, term: u64, current: Option<LeaseRecord>) -> TickOutcome {
        self.held = None;
        self.opens = None;
        self.fence.set(term, Take::default(), None);
        TickOutcome::Lost {
            term,
            holder: current.map(|record| record.holder).unwrap_or_default(),
        }
    }

    fn sync_since(&self, current: Option<&LeaseRecord>) -> Option<Instant> {
        if self.gone(current).is_some() {
            self.gone_since.filter(|_| self.held_take.is_some())
        } else {
            self.observed
                .as_ref()
                .filter(|seen| seen.record.term > 0 && !seen.pending)
                .map(|seen| seen.since)
        }
    }

    fn unsynced_since(&self, current: Option<&LeaseRecord>) -> Option<bool> {
        let since = self.sync_since(current)?;
        let unsynced = self.unsynced.as_ref()?;
        unsynced(since)
    }

    /// A run that cannot read the saved term, or saw a lower take held last, tells no take.
    fn last_issued(&mut self) -> Result<LeaseRecord, ElectError> {
        let Backend::Files { issued, .. } = &mut self.backend else {
            return Ok(LeaseRecord::default());
        };
        let saved = issued.read_term().inspect_err(|_| self.doubt_take())?;
        if self.last_held.is_some_and(|(term, _)| term < saved.term) {
            self.doubt_take();
        }
        self.highest_stored_term = self.highest_stored_term.max(saved.term);
        self.highest_stamp = self.highest_stamp.max(saved.renewed_at_micros);
        Ok(saved)
    }

    /// A restore may look unchanged. Each paced shared take checks the clock again and
    /// reaches its second if available, passing it for a missing, term-zero or regressed record.
    fn next_term(&self, current: Option<&LeaseRecord>) -> u64 {
        let next = self.highest_term().saturating_add(1);
        let Some(pace) = &self.pace else {
            return next;
        };
        let next = next.max(pace.start);
        if self.alone {
            return next;
        }
        let second = pace.second().unwrap_or_default();
        let lost =
            current.is_none_or(|record| record.term == 0 || record.term < self.highest_stored_term);
        next.max(second.saturating_add(u64::from(lost)))
    }

    fn acquire(
        &mut self,
        mut current: Option<LeaseRecord>,
        now: Instant,
        seen: Instant,
        ready: bool,
        taken: impl FnOnce(u64, bool) -> bool,
    ) -> Result<TickOutcome, ElectError> {
        self.waits_out_of_sync = false;
        let landed = self.observed.as_ref().is_some_and(|seen| seen.pending);
        // Even a lower competing save can hide a leader. Hand the wait on if a floor wins.
        self.waits |= landed && matches!(self.backend, Backend::Files { .. });
        if let Some(mine) = current
            .as_ref()
            .filter(|record| landed && record.term < self.floor)
        {
            self.attempted = None;
            self.attempted_sync = None;
            self.held = Some(mine.clone());
            self.took();
            self.took_unsynced = false;
            self.took_over = None;
            self.hold = (!self.alone).then_some(now + mine.duration());
            self.opens = Some(self.opening(self.waits, now));
            return self.leave(current.clone(), mine);
        }
        // Read the saved term before waiting or following unless returning a take below the floor.
        let last = self.last_issued()?;
        let sync = self.unsynced_since(current.as_ref());
        let mut unsynced = sync == Some(true);
        let behind = if unsynced {
            self.settings
                .renew_period
                .saturating_mul(UNSYNCED_WAIT_PERIODS)
        } else {
            Duration::ZERO
        };
        let gone = self.gone(current.as_ref());
        if let Some((term, duration)) = gone {
            let since = self.gone_since.unwrap_or(seen);
            if seen.saturating_duration_since(since) < duration.saturating_add(behind) {
                return Ok(TickOutcome::Gone { term });
            }
        }
        let adopted = match &current {
            None => None,
            // Clearing only the holder leaves its duration. Its fence may stay open until
            // its next lease read. See `release` and `named_under` for voluntary releases.
            Some(record) if record.is_released() => {
                let since = self.observed.as_ref().map_or(seen, |o| o.since);
                let waited = seen.saturating_duration_since(since);
                let named = self.named_leave(record, seen);
                let successor = named && self.named.is_some_and(|word| word.successor);
                unsynced &= !successor;
                let wait = if named {
                    Duration::ZERO
                } else {
                    record.duration()
                };
                let extra = if successor { Duration::ZERO } else { behind };
                if waited < wait.saturating_add(extra) {
                    if self.hold.is_some_and(|until| now < until) {
                        return Ok(TickOutcome::Waiting {
                            term: self.highest_term(),
                        });
                    }
                    self.waits_out_of_sync = waited >= wait;
                    return Ok(TickOutcome::Gone { term: record.term });
                }
                None
            }
            Some(record) if landed => Some((record.term, record.acquired_at_micros)),
            Some(record) => {
                let since = self.observed.as_ref().map_or(seen, |o| o.since);
                if seen.saturating_duration_since(since) < record.duration().saturating_add(behind)
                {
                    if record.holder == self.identity && self.strangers > 1 {
                        return Err(ElectError::Identity(
                            "another candidate writes under this identity",
                        ));
                    }
                    return Ok(TickOutcome::Following {
                        holder: record.holder.clone(),
                        term: record.term,
                    });
                }
                self.strangers = 0;
                None
            }
        };
        if !ready || (!landed && self.hold.is_some_and(|until| now < until)) {
            return Ok(TickOutcome::Waiting {
                term: self.highest_term(),
            });
        }
        // An absent Lease has no version. A delayed create could land after
        // another holder served and lost the object in the meantime.
        if current.is_none() && self.single_record_clock().is_some() {
            let empty = LeaseRecord::default();
            if self.write(None, &empty, None)? == ConditionalWriteOutcome::Moved {
                return Ok(TickOutcome::Raced);
            }
            current = Some(empty);
        }
        let adopted = adopted.filter(|&(term, _)| {
            term > last.term.max(self.floor) && term >= self.highest_stored_term
        });
        let (term, acquired_at_micros) =
            adopted.unwrap_or_else(|| (self.next_term(current.as_ref()), 0));
        // After the last term, waiting for another second cannot make the next term fit.
        if term >= TERM_CEILING {
            return Err(ElectError::Term(term));
        }
        if let Some(left) = self
            .pace
            .as_ref()
            .filter(|_| self.alone)
            .and_then(|pace| pace.until(term + 1))
        {
            self.clock_wait = Some((term, left));
            return Ok(TickOutcome::Waiting {
                term: self.highest_term(),
            });
        }
        let wall = next_wall_micros(self.highest_stamp)?;
        let record = LeaseRecord {
            holder: self.identity.clone(),
            term,
            acquired_at_micros: if acquired_at_micros == 0 {
                wall
            } else {
                acquired_at_micros
            },
            renewed_at_micros: wall,
            duration_ms: whole_millis_up(self.settings.duration)?,
            released_by: None,
        };
        if !landed {
            // A restore can hide a renewal. A floor can raise a release's term.
            // Only expiry of the latest renewal or its holder's own release proves it stopped.
            let uncertain = match &current {
                None => true,
                Some(old) if old.term < last.term => true,
                Some(old) if last.term == 0 => old.is_released() && old.term == 0,
                Some(old) if !old.is_released() => {
                    old.term != last.term || old.renewed_at_micros != last.renewed_at_micros
                }
                Some(old) => old
                    .released_by
                    .as_ref()
                    .is_none_or(|(_, term)| *term != last.term),
            };
            self.waits = !self.alone && (gone.is_some() || uncertain);
        }
        let written = self.write(current.as_ref(), &record, Some(&last));
        // A refused write cannot land, so an earlier attempt that still may keeps its judgement.
        let check_at = (!landed && self.read_other_record && sync == Some(false))
            .then(|| self.sync_since(current.as_ref()))
            .flatten();
        let post_sync = check_at.and_then(|at| self.unsynced.as_ref().and_then(|f| f(at)));
        let still_synced = match &written {
            Ok(ConditionalWriteOutcome::Done) => {
                // Invalidate the old leader's frames before updating the store and fence.
                self.hold_take(record.take(), term, true, now, check_at)
            }
            _ => None,
        };
        if !landed && !matches!(written, Ok(ConditionalWriteOutcome::Moved)) {
            self.took_unsynced = unsynced;
            self.took_over = self
                .read_other_record
                .then(|| still_synced.unwrap_or_else(|| post_sync == Some(false)));
            if self.read_other_record {
                self.carried_unsynced = self.took_over == Some(false);
            }
        }
        let written = written.inspect_err(|_| {
            self.attempted = Some(record.clone());
            self.attempted_sync = check_at.filter(|_| self.took_over == Some(true));
        })?;
        match written {
            ConditionalWriteOutcome::Done => {
                self.attempted = None;
                self.attempted_sync = None;
                self.opens = Some(self.opening(self.waits, now));
                self.hold = None;
                self.took();
                // Wait out our own take too if it disappears before the next read.
                self.last_held = Some((term, record.duration()));
                self.gone_since = None;
                self.read_other_record = false;
                self.observed = Some(Observation {
                    record: record.clone(),
                    since: now,
                    pending: false,
                });
                // Record ownership first so we can release if `taken` unwinds.
                let take = record.take();
                self.held = Some(record);
                let synced = self.took_over != Some(false) && !self.carried_unsynced;
                self.started = taken(term, synced);
                if self.started {
                    self.carried_unsynced = false;
                    self.stamp(term, take, now);
                    if let Some(step) = &self.at_take {
                        step();
                    }
                } else {
                    // Publish the term so a handover for the previous term cannot apply.
                    self.fence.set(term, take, None);
                }
                Ok(TickOutcome::Acquired { term })
            }
            ConditionalWriteOutcome::Moved => Ok(TickOutcome::Raced),
        }
    }
}

/// The elector and its entry points must reject a report before counting or writing it
/// if the next term would reach or exceed [`TERM_CEILING`].
pub fn term_said(above: Option<u64>) -> Result<(), ElectError> {
    match above.map(|term| term.saturating_add(1)) {
        Some(next) if next >= TERM_CEILING => Err(ElectError::Term(next)),
        _ => Ok(()),
    }
}

/// An unrepresentable deadline is unreachable. Use the first representable halving.
fn later(at: Instant, by: Duration) -> Instant {
    let mut by = by;
    loop {
        if let Some(sum) = at.checked_add(by) {
            return sum;
        }
        by /= 2;
    }
}

/// Rounding down could shorten the configured duration below the renew deadline
/// or pass on less than the wait owed.
fn whole_millis_up(duration: Duration) -> Result<u64, ElectError> {
    let whole = duration.as_millis();
    let rounded = if duration.subsec_nanos().is_multiple_of(1_000_000) {
        whole
    } else {
        whole + 1
    };
    u64::try_from(rounded)
        .map_err(|_| ElectError::Settings("the duration is too large for the lease record"))
}

/// Unix microseconds strictly past `previous` so every write is visible as a change.
/// The last possible stamp has no successor.
fn next_wall_micros(previous: u64) -> Result<u64, ElectError> {
    let now = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|since| u64::try_from(since.as_micros()).unwrap_or(u64::MAX))
        .unwrap_or(0);
    let past = previous.checked_add(1).ok_or(ElectError::Stamp(previous))?;
    Ok(now.max(past))
}

/// Clones share one in-process lease, even across candidates.
#[derive(Clone, Debug, Default)]
pub struct MemoryLease {
    record: Arc<Mutex<Option<LeaseRecord>>>,
}

impl MemoryLease {
    pub fn new() -> Self {
        Self::default()
    }
}

impl LeaseBackend for MemoryLease {
    fn read(&mut self) -> Result<Option<LeaseRecord>, ElectError> {
        Ok(self.record.lock().clone())
    }

    fn write(
        &mut self,
        expected: Option<&LeaseRecord>,
        record: &LeaseRecord,
    ) -> Result<ConditionalWriteOutcome, ElectError> {
        let mut slot = self.record.lock();
        if slot.as_ref() != expected {
            return Ok(ConditionalWriteOutcome::Moved);
        }
        *slot = Some(record.clone());
        Ok(ConditionalWriteOutcome::Done)
    }

    fn place(&self) -> String {
        "memory".to_string()
    }
}

#[cfg(test)]
#[path = "../../../tests/unit/service/elector/tests/mod.rs"]
mod tests;

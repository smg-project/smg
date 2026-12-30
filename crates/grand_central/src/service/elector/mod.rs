//! Leader election over a single [`LeaseBackend`]. Replicas must share timing settings so the old
//! fence closes before lease expiry.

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
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct ElectionSettings {
    pub duration: Duration,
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
    /// Requires `0 < renew_period < renew_deadline < duration` and a duration that fits the record
    /// after rounding up to milliseconds.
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

/// The lease as stored: one JSON line in a file, or a Kubernetes `Lease`'s spec and annotations.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct LeaseRecord {
    pub holder: String,
    /// Rises on a change of holder, including a restart under the same identity. Fixed on renewal.
    pub term: u64,
    pub acquired_at_micros: u64,
    /// Unix microseconds. Each renewal advances this stamp even if the wall clock goes back.
    pub renewed_at_micros: u64,
    /// Milliseconds to wait on an unchanged record.
    pub duration_ms: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub released_by: Option<(String, u64)>,
}

/// After record loss two holders can write the same acquire stamp. Keep both fields.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct Take {
    pub(crate) holder: String,
    pub(crate) stamp: u64,
}

type Teller = Box<dyn Fn(Option<(&Take, u64)>, Option<Instant>) -> Option<bool> + Send>;

impl Take {
    #[cfg(any(test, feature = "controller"))]
    pub(crate) fn counts_for(&self, lease: &Self) -> bool {
        self == lease || (self.stamp == 0 && self.holder == lease.holder)
    }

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
    Moved,
}

/// `read` must return the last write unchanged, except a Kubernetes release wait rounded up to
/// whole seconds; the backend must retain any other write condition, such as the resource version.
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

/// The enum is closed so a new outcome forces hosts to decide whether to lead, follow or stop.
#[derive(Clone, Debug, PartialEq, Eq)]
#[expect(
    clippy::exhaustive_enums,
    reason = "closed by its doc: a host acts on each form, and a new one must stop its build"
)]
pub enum TickOutcome {
    Acquired { term: u64 },
    Renewed { term: u64 },
    Lost { term: u64, holder: String },
    Following { holder: String, term: u64 },
    Gone { term: u64 },
    Waiting { term: u64 },
    Raced,
}

/// Lock-free snapshot of the term and leadership window, replaced as a unit.
#[derive(Debug)]
pub struct Fence {
    lead: ArcSwap<Lead>,
}

#[derive(Debug, Default)]
struct Lead {
    term: u64,
    take: Take,
    window: Option<(Instant, Instant)>,
    closed: bool,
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

    /// Returns `None` without a lease, before opening or past the deadline, even if the election
    /// thread stalls or exits.
    pub fn leader_term(&self, now: Instant) -> Option<u64> {
        self.lead.load().term_at(now)
    }

    /// The last term held, even when not leading; zero before the first lease.
    pub fn term(&self) -> u64 {
        self.lead.load().term
    }

    /// When the role next changes: the window's opening or its end; `None` with no window or an
    /// expired one.
    pub fn turns_at(&self, now: Instant) -> Option<Instant> {
        self.lead.load().turns_at(now)
    }

    /// Separate reads of [`Fence::leader_term`] and [`Fence::turns_at`] can straddle a release and
    /// leave a term with no wake-up time.
    pub fn term_and_turn(&self, now: Instant) -> (Option<u64>, Option<Instant>) {
        let lead = self.lead.load();
        (lead.term_at(now), lead.turns_at(now))
    }

    #[cfg_attr(
        not(feature = "controller"),
        expect(dead_code, reason = "the replication stream is its one reader")
    )]
    pub(crate) fn take_under(&self, term: u64, now: Instant) -> Option<Take> {
        let lead = self.lead.load();
        (lead.term_at(now) == Some(term)).then(|| lead.take.clone())
    }

    #[cfg_attr(
        not(feature = "controller"),
        expect(dead_code, reason = "the gateway table is its one reader")
    )]
    pub(crate) fn state(&self, now: Instant) -> (Option<u64>, u64, bool) {
        let lead = self.lead.load();
        (lead.term_at(now), lead.term, lead.closed)
    }

    fn set(&self, term: u64, take: Take, window: Option<(Instant, Instant)>) {
        self.lead.store(Arc::new(Lead {
            term,
            take,
            window,
            closed: false,
        }));
    }

    fn close(&self, term: u64, take: Take) {
        self.lead.store(Arc::new(Lead {
            term,
            take,
            window: None,
            closed: true,
        }));
    }
}

const UNSYNCED_WAIT_PERIODS: u32 = 2;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Named {
    term: u64,
    successor: bool,
    matched: bool,
}

struct Observation {
    record: LeaseRecord,
    since: Instant,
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
    attempted_sync: Option<Instant>,
    strangers: u32,
    highest_stored_term: u64,
    floor: u64,
    highest_stamp: u64,
    last_held: Option<(u64, Duration)>,
    gone_since: Option<Instant>,
    opens: Option<Instant>,
    until: Option<Instant>,
    waits: bool,
    stepped: Option<Instant>,
    alone: bool,
    hold: Option<Instant>,
    stated: Duration,
    named: Option<Named>,
    held_take: Option<(Take, bool, Instant)>,
    started: bool,
    before_stamp: Option<Box<dyn Fn() + Send>>,
    at_take: Option<Box<dyn Fn() + Send>>,
    unsynced: Option<Box<dyn Fn(Instant) -> Option<bool> + Send>>,
    tell: Option<Teller>,
    take_in_doubt: bool,
    took_unsynced: bool,
    took_over: Option<bool>,
    carried_unsynced: bool,
    read_other_record: bool,
    waits_out_of_sync: bool,
    pace: Option<Pace>,
    clock_wait: Option<(u64, Duration)>,
}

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
            before_stamp: None,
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

    #[cfg(feature = "controller")]
    pub(crate) fn on_file(
        lease: FileLease,
        identity: String,
        settings: ElectionSettings,
    ) -> Result<Self, ElectError> {
        let issued = FileLease::new(lease.path().with_added_extension("term"));
        Self::candidate(Backend::Files { lease, issued }, identity, settings)
    }

    /// An elector for a lone replica with a private in-memory lease, which leads as soon as it
    /// acquires the lease.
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

    /// Runs on the tick's thread at each started take before the fence opens, never at a renewal.
    #[cfg(feature = "controller")]
    pub(crate) fn before_stamp(&mut self, step: impl Fn() + Send + 'static) {
        self.before_stamp = Some(Box::new(step));
    }

    /// Runs on the tick's thread at each started take, never at a renewal; `step` must check the
    /// fence before it acts: the window may have ended or not opened yet.
    #[cfg(any(test, feature = "controller"))]
    pub(crate) fn at_take(&mut self, step: impl Fn() + Send + 'static) {
        self.at_take = Some(Box::new(step));
    }

    #[cfg(any(test, feature = "controller"))]
    pub(crate) fn unsynced_at(
        &mut self,
        unsynced: impl Fn(Instant) -> Option<bool> + Send + 'static,
    ) {
        self.unsynced = Some(Box::new(unsynced));
    }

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

    #[cfg(any(test, feature = "controller"))]
    pub(crate) fn took_over(&self) -> Option<bool> {
        self.took_over
    }

    #[cfg(feature = "controller")]
    pub(crate) fn waits_out_of_sync(&self) -> bool {
        self.waits_out_of_sync
    }

    #[cfg(any(test, feature = "controller"))]
    pub(crate) fn names_a_successor(&mut self) -> bool {
        let names = !self.waits_to_lead();
        if names && !self.alone {
            self.stated = self.settings.renew_period / 2;
        }
        names
    }

    /// Binds only to the last take seen held, under `term`, if its term was new at first sight. The
    /// first matching release must be read within one renew deadline of that take's last sighting
    /// (`named_leave`); another nomination replaces the binding.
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

    #[cfg(feature = "controller")]
    pub(crate) fn named_successor_under(&mut self, term: u64, take: &Take) {
        self.named_under(term, take);
        if let Some(named) = &mut self.named {
            named.successor = true;
        }
    }

    fn named_leave(&self, record: &LeaseRecord, seen: Instant) -> bool {
        let (Some(named), Some((take, _, held))) = (self.named, &self.held_take) else {
            return false;
        };
        record.allows(ReleaseUse::Nomination, take, named.term)
            && (named.matched
                || seen.saturating_duration_since(*held) <= self.settings.renew_deadline)
    }

    /// Whether a possible previous leader still delays opening the window.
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

    /// The last lease record this elector observed; `None` before any.
    pub fn observed(&self) -> Option<&LeaseRecord> {
        self.observed.as_ref().map(|o| &o.record)
    }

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

    #[cfg(feature = "controller")]
    pub(crate) fn clock_wait(&self) -> Option<(u64, Duration)> {
        self.clock_wait
    }

    fn single_record_clock(&self) -> Option<&Pace> {
        self.pace
            .as_ref()
            .filter(|_| !self.alone && matches!(self.backend, Backend::Single(_)))
    }

    /// The highest stored or reported term this run counted.
    pub fn highest_term(&self) -> u64 {
        self.highest_stored_term.max(self.floor)
    }

    /// Call every renew period.
    pub fn tick(&mut self, now: Instant) -> Result<TickOutcome, ElectError> {
        self.tick_taking(now, |_, _| true)
    }

    /// The fence publishes the term only after `taken` returns; on false the lease stays held, no
    /// window opens on acquisition or renewal, and `at_take` is skipped.
    pub(crate) fn tick_taking(
        &mut self,
        now: Instant,
        taken: impl FnOnce(u64, bool) -> bool,
    ) -> Result<TickOutcome, ElectError> {
        self.tick_with_readiness(now, true, |term, _, synced| taken(term, synced))
    }

    pub(crate) fn tick_with_readiness(
        &mut self,
        now: Instant,
        ready: bool,
        taken: impl FnOnce(u64, &Take, bool) -> bool,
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

    /// Returns true on success or if a reread finds a release at or above our term, false otherwise
    /// (including when nothing is held or pending); on error the record is kept for retry.
    pub fn release(&mut self) -> Result<bool, ElectError> {
        let mine = match self.held.clone() {
            Some(mine) => mine,
            None => match self.pending_take()? {
                Some(mine) => mine,
                None => return Ok(false),
            },
        };
        // Close the fence before the write: a landed release can let another replica take.
        self.fence.close(mine.term, mine.take());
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
                let at = self.latest();
                if let Some(observation) = &mut self.observed {
                    observation.since = observation.since.max(at);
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

    fn pending_take(&mut self) -> Result<Option<LeaseRecord>, ElectError> {
        let attempted = self
            .attempted
            .as_ref()
            .filter(|record| !record.is_released())
            .cloned();
        let pending = self
            .observed
            .as_ref()
            .filter(|seen| seen.pending)
            .map(|seen| seen.record.clone());
        if attempted.is_none() && pending.is_none() {
            return Ok(None);
        }
        let stored = self.read_lease()?;
        self.observe_again(stored.as_ref());
        let Some(mine) = stored.filter(|stored| {
            !stored.is_released()
                && (attempted.as_ref() == Some(stored) || pending.as_ref() == Some(stored))
        }) else {
            return Ok(None);
        };
        self.waits |= !self.alone && matches!(self.backend, Backend::Files { .. });
        self.opens = Some(self.opening(self.waits, self.latest()));
        self.took();
        let at = self.stepped.unwrap_or_else(Instant::now);
        self.hold = Some(self.hold.map_or(at, |until| until.max(at)));
        self.started = false;
        if self.attempted.as_ref() == Some(&mine) {
            self.attempted = None;
        }
        self.attempted_sync = None;
        self.held = Some(mine.clone());
        Ok(Some(mine))
    }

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
            if let Some(observation) = self.observed.as_mut() {
                observation.since = observation.since.max(now);
                observation.record = raised;
            }
        }
        Ok(false)
    }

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
        let mut target = mine.clone();
        if current.as_ref() != Some(&target) {
            match (current, self.attempted.take()) {
                (Some(stored), Some(attempted)) if stored == attempted && !stored.is_released() => {
                    self.held = Some(stored.clone());
                    target = stored;
                }
                (Some(stored), _) if stored.is_released() && stored.term >= target.term => {
                    self.held = None;
                    self.opens = None;
                    self.fence.close(target.term, target.take());
                    return Ok(TickOutcome::Waiting {
                        term: self.highest_term(),
                    });
                }
                (current, _) => return Ok(self.lose(target.term, current)),
            }
        }
        if self.release()? {
            return Ok(TickOutcome::Waiting {
                term: self.highest_term(),
            });
        }
        Ok(self.lose(
            target.term,
            self.observed().cloned().filter(|record| record != &target),
        ))
    }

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

    #[inline(always)]
    fn observe(&mut self, current: Option<&LeaseRecord>, now: Instant) {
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
        let Some(record) = current else {
            self.observed = None;
            self.strangers = 0;
            return;
        };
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
        self.fence.close(term, Take::default());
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
        taken: impl FnOnce(u64, &Take, bool) -> bool,
    ) -> Result<TickOutcome, ElectError> {
        self.waits_out_of_sync = false;
        let landed = self.observed.as_ref().is_some_and(|seen| seen.pending);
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
                self.started = taken(term, &take, synced);
                if self.started {
                    self.carried_unsynced = false;
                    if let Some(step) = &self.before_stamp {
                        step();
                    }
                    self.stamp(term, take, now);
                    if let Some(step) = &self.at_take {
                        step();
                    }
                } else {
                    // Publish the term so a handover for the previous term cannot apply.
                    self.fence.close(term, take);
                }
                Ok(TickOutcome::Acquired { term })
            }
            ConditionalWriteOutcome::Moved => Ok(TickOutcome::Raced),
        }
    }
}

/// Refuses a reported term `above` whose next term would reach [`TERM_CEILING`]; call it before
/// counting or writing the report.
pub fn term_said(above: Option<u64>) -> Result<(), ElectError> {
    match above.map(|term| term.saturating_add(1)) {
        Some(next) if next >= TERM_CEILING => Err(ElectError::Term(next)),
        _ => Ok(()),
    }
}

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

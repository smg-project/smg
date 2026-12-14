//! Leader election (design 10.1): one [`Elector`] over one [`LeaseBackend`],
//! so a Kubernetes `Lease` and a lease file on one host elect the same way,
//! and the [`Fence`] a shard thread reads before every decision it sends.
//!
//! The lease is one record ([`LeaseRecord`]: holder, term, the acquire and
//! renew wall timestamps, the holder's duration) at one place: a file on a
//! local filesystem ([`FileLease`]), a record in this process
//! ([`MemoryLease`], the one-replica controller), or a `Lease` object of
//! `coordination.k8s.io/v1` (`KubernetesLease`, behind the `kubernetes`
//! feature). A backend reads the
//! record and writes it when the stored record is still the one the writer
//! read: a compare-and-swap under the file's advisory lock, the object's
//! resource version on the API server. Everything else is the elector's and
//! the same over every backend:
//!
//! - **Acquire.** A candidate that never saw the lease held takes what the
//!   store shows at once when it is absent or a leader's release that says
//!   no holder and no duration. One that saw it held takes such a release
//!   at once as well (a release never lowers the term, so the record's term
//!   is at or above the one last seen held), and a record that stood
//!   unchanged for its duration *by this candidate's own clock*, its own
//!   identity's record after a restart included: it times the record from the
//!   instant it first saw it in its present shape, never from the wall
//!   timestamp the record carries, so no second clock enters the decision. A
//!   record that is gone after one was seen held (a deleted object, a lost or
//!   emptied file, a `Lease` replaced by an empty one, which reads as
//!   released under term zero) is no holder's release, and its holder may
//!   still lead: the candidate waits the duration of the record it saw held
//!   last, from its own first sight of the change, as for a record that
//!   stands still, and follows nobody meanwhile ([`TickOutcome::Gone`]). A
//!   record with no holder that still says a duration is waited out for that
//!   duration, from the candidate's first sight of it. A hand cleared the
//!   holder in place. Or a taker gave the lease up while its own take still
//!   waited to lead, and says the wait that take still owed. Or a leader
//!   left for a successor it named, and says half a renew period: a
//!   candidate that read no name takes one look later. A standby that
//!   read the name at its stream's end waits none of that out, the named
//!   one or another. The leader says the name on every stream alike,
//!   behind its release's write, and its word asks nothing of who is
//!   named. The word binds a standby to the one take it saw held last,
//!   by holder, term and acquire stamp, where that term stood above
//!   every term the standby had counted at the take's first sight. That
//!   take's own release says that its fence is closed for good. The word
//!   ends at the standby's next take, and at its sight of another take
//!   held. It lapses one renew deadline after the standby's last sight of
//!   the bound take held, by its read's end; a release that matched inside
//!   the lapse keeps the waiver until the word ends. Every other release is
//!   waited out, another take's under the same term number among them:
//!   `Elector::named_under`, a call of the controller's build, has the
//!   rule and its limits. A take writes a term above the highest the
//!   candidate saw, even if the record vanished. A term is taken once: a run that
//!   finds its own identity's record from an earlier run takes above it as any
//!   candidate would, so a run leads under no term below the highest it saw and
//!   under no term it saw another run lead.
//! - **Renew.** The holder rewrites the record every renew period with a
//!   later wall timestamp under its own term; a record that moved under it (a
//!   candidate took the expired lease) refuses the renewal and the holder has
//!   lost.
//! - **Step down.** A holder told to leave ([`Elector::step_down`]: a planned
//!   hand-over, or a term above its own that a caller says it saw) closes its
//!   fence, releases the lease and takes nothing for the duration its record
//!   said: a standby takes at its next look, the replica that left takes
//!   after that hold and answers [`TickOutcome::Waiting`] meanwhile. A leave
//!   that names a successor says half a renew period in its release: a
//!   standby that read the name waits none of it, and a candidate that
//!   read none takes one look later. An
//!   elector alone holds nothing back: no other candidate can take its
//!   lease, and its release states no such wait. The
//!   release writes the highest term its run saw, so the next holder,
//!   whoever it is, leads above a term the holder was told. A term said to
//!   a replica that holds no lease is counted among the terms its run saw
//!   and holds nothing back. No step leads under a term below the highest
//!   its run saw: a take in doubt that landed under one is left at the
//!   step that finds it. Every term is below [`TERM_CEILING`].
//! - **Fence.** The [`Fence`] holds the window its holder leads in: from
//!   the lead's opening to one renew deadline past the last successful
//!   renewal. Past the renew deadline without a renewal the fence closes by
//!   itself: [`Fence::leader_term`] answers `None`, the shard thread answers
//!   `NotLeader` with an empty address and releases nothing, whether the
//!   election thread is stalled on its backend or gone. The deadline is
//!   shorter than the duration, so a holder stops serving before any
//!   candidate that saw its record may take its lease; the residual window
//!   is the renew deadline plus clock-rate skew, bounded by one decision's
//!   send. A candidate that takes a record with no holder to wait for
//!   cannot have seen a holder that may still lead: it takes at once and
//!   its lead opens one renew deadline after the take's write returned. The
//!   fence opens at that instant by itself, on every backend and under
//!   every setting, where a renewal inside the deadline stands behind it.
//!   Such a record is absent, gone and waited out, or released under term
//!   zero, which is no holder's word: no release lowers its term and a take
//!   writes one or more. The take's write landed over a record with no
//!   holder, so a holder still alive renewed before that write, whether its
//!   record went before this candidate's read or between that read and the
//!   write: its own fence is closed by then, and a holder stops serving
//!   before any taker of its lease serves, for replicas that share their
//!   settings. A taker that gives the lease up inside that wait hands on
//!   what it still owed: its release says the time left to its opening as
//!   the record's duration, rounded up.
//!   An elector alone over a store it made itself ([`Elector::alone`]) has
//!   no other holder to wait for: its take leads at once.
//!   The controller hands its candidate a step for each take. It runs
//!   behind the take's write and behind the fence's stamp, so the step
//!   reads the fence as any reader does: the take's term where its window
//!   is open, and none where the window is past or the lead still waits.
//!
//! The elector keeps five private instants, each with one meaning. Before
//! the first it writes no record that names it: it takes nothing, and a
//! holder told to leave whose release has not landed tries that release
//! again in place of a renewal. A step-down sets it one lease duration
//! ahead. The second is the instant its lead opens: the take's own
//! instant, or one renew deadline after the write of a take of a record
//! with no holder to wait for. The fence reads closed before it, and a
//! release before it hands on the wait left to it. The third is the end it
//! stamped its fence with last: a renewal no later than it keeps the opening.
//! The fourth is the latest instant a step or a word was handed: a call
//! handed no instant reads the later of it and the clock. The fifth is
//! this run's first sight of a record that is gone after one was seen
//! held: the wait for that record counts from it. One more date of that
//! kind is kept with the record this run read last: its first sight of
//! the record as it stands, at a step's read or at the read after a write
//! that came back moved. The wait for a record that stands still counts
//! from it.
//!
//! The settings ([`ElectionSettings`]): duration 3 s, renew period 1 s, renew
//! deadline 2 s by default; a deployment that prefers fewer leadership
//! changes runs a duration of 15 s, a renew deadline of 10 s and a renew
//! period of 2 s, and lets the fallback profile cover the longer gap. Every
//! instant the elector times by is the candidate's own
//! `Instant`; the record's wall timestamps are for an operator reading the
//! file and for the API object.
//!
//! The election thread's loop is short: [`Elector::tick`] every renew period,
//! the returned [`TickOutcome`] logged, a take's term handed to the store
//! (`MemoryStore::set_term`) ahead of the fence's stamp
//! (`Elector::tick_taking`). The fence's term is the lease this replica
//! holds, and its lead opens only where the store's log started that term.
//! [`Elector::release`] on a planned
//! stop, [`Elector::step_down`] on a word to leave. A backend call blocks
//! that thread alone; the shard threads read the fence's snapshot, never the
//! backend. The identity is `controller-id@host:port`, dialable without a
//! Service and unique per instance. A restart under the same identity counts
//! as a change of holder: it takes its earlier run's record under the next
//! term once the record stood still for its duration, the wait of every
//! candidate (the earlier run's fence, stalled or gone, is closed by then). A
//! term is taken once, and the restart reads to a gateway as a hand-over to a
//! new leader. The wall clock sets a lower bound on a controller's own
//! takes. Alone it takes only terms whose seconds have passed. A
//! second instance under a duplicated identity sees the record move under its
//! name and refuses to take it for as long as it moves, so no second fence
//! opens beside the first.
//! A write that landed but reported an error (a sync that failed after the
//! rename, an update the server applied before the call timed out) is told
//! from a stranger's by the record the elector attempted, and is adopted as
//! its own.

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

/// The election's timing, shared by every backend (`docs/service.md`, "Leader
/// election"). The default is that page's: a duration of 3 s, a renew period
/// of 1 s and a renew deadline of 2 s.
///
/// The record gains fields: code outside this crate starts from the default
/// and assigns what it states otherwise, and a pattern of it ends with `..`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct ElectionSettings {
    /// How long the record may stand unchanged before a candidate takes it,
    /// timed by each candidate from its own first sight of the record.
    pub duration: Duration,
    /// How often the holder renews and the candidates look.
    pub renew_period: Duration,
    /// How long after its last renewal a holder still counts itself the
    /// leader; past it the fence closes on its own.
    pub renew_deadline: Duration,
}

impl Default for ElectionSettings {
    /// Duration 3 s, renew period 1 s, renew deadline 2 s.
    fn default() -> Self {
        Self {
            duration: Duration::from_secs(3),
            renew_period: Duration::from_secs(1),
            renew_deadline: Duration::from_secs(2),
        }
    }
}

impl ElectionSettings {
    /// The bounds and order the fence rests on: a renew period above zero,
    /// a renew deadline longer than it, and a record-sized duration longer
    /// than the deadline.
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

/// The lease as one JSON line or a `Lease` object's spec and annotations.
/// The default has no holder and term zero.
///
/// The record gains fields: code outside this crate starts from the default
/// and assigns what it knows, and a pattern of it ends with `..`.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct LeaseRecord {
    /// The holder's identity; empty once released.
    pub holder: String,
    /// The fencing term rises on a change of holder, including a restart
    /// under the same identity, and stays fixed across renewals.
    pub term: u64,
    /// Wall time of the take, microseconds since the Unix epoch.
    pub acquired_at_micros: u64,
    /// Wall time of the last renewal, microseconds since the Unix epoch;
    /// later than the record's last at every write, so an observer sees
    /// every renewal as a change.
    pub renewed_at_micros: u64,
    /// The holder's duration in milliseconds: how long the record may stand
    /// unchanged before another candidate takes it. A leader's release says
    /// `0`; a release inside its take's wait says the wait still owed.
    pub duration_ms: u64,
    /// The holder and original term on a release. Older releases omit them.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub released_by: Option<(String, u64)>,
}

/// The holder and its acquire stamp. Two holders can write the same
/// stamp after a lost record.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct Take {
    pub(crate) holder: String,
    pub(crate) stamp: u64,
}

/// A release can raise the term. Tell the term of the acquisition it ended.
type Teller = Box<dyn Fn(Option<(&Take, u64)>) + Send>;

impl Take {
    /// Within a matching term, an older leader states no stamp, so only
    /// its holder can be checked.
    #[cfg(any(test, feature = "controller"))]
    pub(crate) fn counts_for(&self, lease: &Self) -> bool {
        self == lease || (self.stamp == 0 && self.holder == lease.holder)
    }

    /// The take a leader states on the wire beside its term, where it states
    /// the three whole: a part of one binds no name and counts for no take.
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
    /// The take this record states: its holder and its acquire stamp.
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

    /// The holder's duration.
    pub fn duration(&self) -> Duration {
        Duration::from_millis(self.duration_ms)
    }
}

/// What a backend did with a conditional write.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum ConditionalWriteOutcome {
    /// The record was replaced.
    Done,
    /// The stored record was no longer the expected one: another candidate
    /// wrote first. Nothing was written.
    Moved,
}

/// Where one lease record lives: the contract the lease file, the in-process
/// record and the Kubernetes `Lease` implement.
///
/// Both calls may block the election thread (a file lock held for
/// microseconds, a round trip to an API server); neither is on a decision
/// path. Renewals and releases depend on the last write, so `read` must
/// return the record unchanged. The one exception is a Kubernetes release
/// wait, rounded up to whole seconds for both writes and comparisons.
/// The backend keeps what makes its `write` conditional, such as the
/// object's resource version. The elector supplies the record it last
/// read or wrote.
pub trait LeaseBackend: Send {
    /// The record as stored now; `None` when no lease exists yet.
    fn read(&mut self) -> Result<Option<LeaseRecord>, ElectError>;

    /// Store `record` if the record stored now is still `expected` (`None`:
    /// none exists); otherwise write nothing and answer
    /// [`ConditionalWriteOutcome::Moved`].
    fn write(
        &mut self,
        expected: Option<&LeaseRecord>,
        record: &LeaseRecord,
    ) -> Result<ConditionalWriteOutcome, ElectError>;

    /// Where the record lives, for logs: the file's path, the object's
    /// namespace and name.
    fn place(&self) -> String;
}

/// The ceiling of a term: every term a record carries is below it. A
/// membership life's number and a lease's id keep a term in
/// [`LeaseId::TERM_BITS`]: a term
/// a second lasts 68 years under it. A
/// word may not spend the last term: a term said whose next is not below
/// the ceiling is refused ([`term_said`]), by the elector and by every door
/// in front of it. A take that would reach the ceiling is an error.
pub const TERM_CEILING: u64 = 1 << LeaseId::TERM_BITS;

/// Why an election step failed.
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

/// What one [`Elector::tick`] did.
///
/// The enum is closed: the program that drives an elector acts on each
/// form, it leads, follows or stops, so a form that joins stops its build
/// until it says what it does there.
#[derive(Clone, Debug, PartialEq, Eq)]
#[expect(
    clippy::exhaustive_enums,
    reason = "closed by its doc: a host acts on each form, and a new one must stop its build"
)]
pub enum TickOutcome {
    /// This candidate took the lease under `term`. It leads from now, or
    /// from one renew deadline after this take's write where the record had
    /// no holder to wait for (absent, gone and waited out, or released under
    /// term zero). An elector alone ([`Elector::alone`]) leads from now
    /// whatever the record.
    Acquired { term: u64 },
    /// The lease is renewed under `term`; the fence is open for another
    /// renew deadline, or still closed after a take of a record with no
    /// holder to wait for: it opens one renew deadline after that take's
    /// write, by itself where this renewal's deadline is past that instant.
    Renewed { term: u64 },
    /// The lease moved under this holder: a candidate took it after it stood
    /// unchanged for the duration, or the record was rewritten by hand. The
    /// fence is closed. `holder` is the record's holder now, empty when the
    /// lease is released or gone.
    Lost { term: u64, holder: String },
    /// Another candidate holds the lease and renews it under `term`.
    Following { holder: String, term: u64 },
    /// The record this candidate saw held under `term` is gone: absent, or
    /// released under a lower term, a shape no holder's release leaves. Its
    /// holder may still lead, so nobody is followed, and the lease is taken
    /// once that record's duration has passed since this candidate first saw
    /// the change. Also the answer at a record under `term` with no holder
    /// and a duration: a hand's clearing leaves one, and so does a release
    /// inside its take's wait. A candidate inside its own hold answers
    /// [`TickOutcome::Waiting`] there.
    Gone { term: u64 },
    /// The lease stands free. A hold, cleanup or the clock delays the take.
    /// `term` is the highest term this candidate saw.
    Waiting { term: u64 },
    /// The lease looked free, but another candidate wrote first; the next
    /// tick reads what it wrote.
    Raced,
}

/// What the shard threads read: the term this process leads under and the
/// window it leads in, replaced whole at every renewal and read lock-free
/// before every decision.
#[derive(Debug)]
pub struct Fence {
    lead: ArcSwap<Lead>,
}

#[derive(Debug, Default)]
struct Lead {
    term: u64,
    /// The take led under `term`, as the lease record states it.
    take: Take,
    /// The window this process leads in: from its opening to its end, one
    /// renew deadline past its last renewal. `None` while no lease is held,
    /// and while a take's opening is at or past that end.
    window: Option<(Instant, Instant)>,
}

impl Lead {
    /// The term led under at `now`, where the window holds that instant.
    fn term_at(&self, now: Instant) -> Option<u64> {
        let (opens, until) = self.window?;
        (opens <= now && now <= until).then_some(self.term)
    }

    /// The instant the clock alone next turns [`Lead::term_at`].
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

    /// The term this process leads under at `now`, or `None`: no lease held,
    /// `now` before the lead's opening, or the last renewal past the renew
    /// deadline (the self-fence). The shard thread's read before every
    /// decision it sends; past the deadline it answers `NotLeader` and
    /// releases nothing.
    pub fn leader_term(&self, now: Instant) -> Option<u64> {
        self.lead.load().term_at(now)
    }

    /// The term of the last lease this process held, `0` before any: what
    /// its frames carry, leading or not.
    pub fn term(&self) -> u64 {
        self.lead.load().term
    }

    /// The instant the clock alone next turns the answer of
    /// [`Fence::leader_term`], as the fence stands at `now`: the opening of
    /// a take's window still ahead, or the end of the window this process
    /// leads in, past which the fence is closed. `None` where no window
    /// stands or it has ended: only a write of the elector turns the answer
    /// then. A reader that waits on the role sleeps to this instant.
    pub fn turns_at(&self, now: Instant) -> Option<Instant> {
        self.lead.load().turns_at(now)
    }

    /// [`Fence::leader_term`] and [`Fence::turns_at`] at `now`, by one read
    /// of the fence. A reader that holds work to the lead takes the pair
    /// from here. Two reads can stand astride a write of the elector: a
    /// lead read before a release, beside a turn read after it, has no
    /// instant to sleep to. A term from this read comes with its window's
    /// end.
    pub fn term_and_turn(&self, now: Instant) -> (Option<u64>, Option<Instant>) {
        let lead = self.lead.load();
        (lead.term_at(now), lead.turns_at(now))
    }

    /// The take this process leads under `term` at `now`, by one read of
    /// the fence; `None` where it does not lead it.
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

/// The renew periods an unsynced candidate waits beyond a synced one (#11570).
const UNSYNCED_WAIT_PERIODS: u32 = 2;

/// A leaving leader's word, bound to its take (`Elector::named_under`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Named {
    term: u64,
    /// Whether the word named this replica: it waits nothing for its sync.
    successor: bool,
    /// Whether a release matched inside the word's lapse: it keeps its waiver.
    matched: bool,
}

/// The record as this candidate last read it, and when it first saw it in
/// that shape.
struct Observation {
    record: LeaseRecord,
    since: Instant,
    // Our unfinished take stays ours if a retry fails before replacing it.
    pending: bool,
}

/// One candidate of one election: acquire, renew, release over a backend,
/// and the fence its shard threads read.
pub struct Elector {
    backend: Box<dyn LeaseBackend>,
    identity: String,
    settings: ElectionSettings,
    fence: Arc<Fence>,
    observed: Option<Observation>,
    /// The record this process wrote last while holding the lease.
    held: Option<LeaseRecord>,
    /// The record of the last write that reported an error: it may have
    /// landed (a sync that failed after the rename, an update that timed out
    /// after the server applied it), now or later, and a stored record equal
    /// to it is this process's own. Kept until a write of this process lands
    /// with its answer or another record supersedes it.
    attempted: Option<LeaseRecord>,
    /// New shapes of the record under this identity that this run did not
    /// write: the first is the earlier run's last write, a second is another
    /// candidate under a duplicated identity. Cleared when the record stands
    /// still for its duration (this run takes above it), is released, or
    /// passes to another identity: the refusal lasts as long as the writing
    /// does.
    strangers: u32,
    /// A floor can exceed a healthy record. Detect regressions against stored terms alone.
    highest_stored_term: u64,
    floor: u64,
    /// The highest wall stamp this run saw stored or wrote: a take's acquire
    /// stamp is above it, also past a lost record or a clock stepped back.
    highest_stamp: u64,
    /// The term and the duration of the record this run saw held last, its
    /// own writes included: what a record without a holder is judged
    /// against. Released at this term or above and saying no duration, it is
    /// that holder's release; absent, or released under a lower term, it is
    /// gone by another hand.
    last_held: Option<(u64, Duration)>,
    /// This run's first sight of a record that is gone after one was seen
    /// held: the wait for it counts from here. Cleared by a held record and
    /// by a holder's release.
    gone_since: Option<Instant>,
    /// The instant this run's lead opens, set by its take: the take's own
    /// instant, or one renew deadline after the take's write returned where
    /// the record had no holder to wait for. That write landed over a
    /// record with no holder, so any holder that still leads renewed before
    /// it and its own fence is closed by then. `None` while this run holds
    /// no lease.
    opens: Option<Instant>,
    /// The end this run stamped its fence with last: one renew deadline
    /// past its last write. A renewal no later than it finds the fence
    /// open and keeps the lead's opening, and reads no shared state to
    /// know it.
    until: Option<Instant>,
    /// The take this run attempted last was of a record with no holder to
    /// wait for. An attempt in doubt keeps it for the step that finds the
    /// attempt landed: that step's write dates the opening, since the
    /// record may have landed any time before it.
    waits: bool,
    /// The latest instant this elector was stepped at. A call that is
    /// handed no instant reads the later of it and the clock.
    stepped: Option<Instant>,
    /// This elector made its store itself and handed it to nobody
    /// ([`Elector::alone`]): no other holder can be, so no take of its
    /// waits to open its fence.
    alone: bool,
    /// The instant before which this run writes no record that names it:
    /// it takes nothing, and a holder under it, whose release has not
    /// landed, tries the release again in place of a renewal. Set when the
    /// run leaves on a word ([`Elector::step_down`]), one lease duration
    /// ahead, and cleared by its next take.
    hold: Option<Instant>,
    /// The wait this run's release states beside what its own take owed:
    /// half a renew period where its leave named a successor
    /// (`Elector::names_a_successor`), and none otherwise. Kept to the
    /// run's next take, so a release that failed is written again with it.
    stated: Duration,
    /// A nomination bound to `held_take` under its term (`Elector::named_under`).
    /// Inside the word's lapse, or once matched there, this run waits
    /// out no duration a matching release states.
    /// A later word takes its place. The run's next take ends it, and so
    /// does a sight of another take held.
    named: Option<Named>,
    /// The take of the record this run saw held last, beside
    /// [`Self::last_held`]. It keeps the take's holder and acquire stamp, whether the
    /// run saw the take's term held under this take alone, and the run's
    /// last sight of it held. The term is the take's alone where the run
    /// had counted no term that high before the take's first sight. A term
    /// the run counted already, held under another take, was taken twice:
    /// a record was lost between the two, and no name binds to such a take.
    held_take: Option<(Take, bool, Instant)>,
    /// Whether the store's log started the term of the take this run holds
    /// ([`Elector::tick_taking`]). A take it did not start shows its term on
    /// the fence and no lead, at the take and at its renewals.
    started: bool,
    /// What this candidate's holder does at each take, behind the take's
    /// write and behind the fence's stamp ([`Elector::at_take`]).
    at_take: Option<Box<dyn Fn() + Send>>,
    /// The sync read ([`Elector::unsynced_at`]).
    unsynced: Option<Box<dyn Fn(Instant) -> bool + Send>>,
    /// Where each read tells the take the lease records (`Elector::tells_take`).
    tell: Option<Teller>,
    /// A failed read, a regressed term or an unmatched release
    /// prevents inferring a take until an eligible holder is seen again.
    take_in_doubt: bool,
    /// Whether this run's last take waited for its sync, set at the attempt.
    took_unsynced: bool,
    /// Whether this run's last step waited out a release for its sync alone.
    waits_out_of_sync: bool,
    /// The clock this run's takes are paced by ([`Elector::starts_at`]).
    pace: Option<Pace>,
    clock_wait: Option<(u64, Duration)>,
    issued: Option<FileLease>,
}

/// A lone elector waits out each term's second so a later start reads a
/// higher term while the clock advances. A shared lease needs no clock wait.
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

    pub(crate) fn wait_for(&self, term: u64) -> Option<Duration> {
        let after = UNIX_EPOCH + TERMS_FROM + Duration::from_secs(term + 1);
        after
            .duration_since((self.wall)())
            .ok()
            .filter(|left| !left.is_zero())
    }
}

/// The date terms count their seconds from: 2026-01-01T00:00:00Z.
pub(crate) const TERMS_FROM: Duration = Duration::from_secs(1_767_225_600);

impl fmt::Debug for Elector {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Elector")
            .field("place", &self.backend.place())
            .field("identity", &self.identity)
            .field("settings", &self.settings)
            .field("held", &self.held)
            .finish_non_exhaustive()
    }
}

impl Elector {
    /// A candidate named `identity` over `backend`; the settings are
    /// validated here, so a fence never runs on an inverted order, and the
    /// identity must not be empty: an empty holder is a released record.
    pub fn new(
        backend: Box<dyn LeaseBackend>,
        identity: impl Into<String>,
        settings: ElectionSettings,
    ) -> Result<Self, ElectError> {
        settings.validate()?;
        let identity = identity.into();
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
            waits_out_of_sync: false,
            pace: None,
            clock_wait: None,
            issued: None,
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
        let mut elector = Self::new(Box::new(lease), identity, settings)?;
        elector.issued = Some(issued);
        Ok(elector)
    }

    /// A candidate named `identity` alone over a lease of its own: the
    /// record lives in a store made here and handed to nobody, so no other
    /// holder can be, and a take opens its fence at once. One replica runs
    /// so. A store that is handed in ([`Elector::new`]) keeps the wait of a
    /// take with no holder to wait for, a memory one included: its clones
    /// share it.
    pub fn alone(
        identity: impl Into<String>,
        settings: ElectionSettings,
    ) -> Result<Self, ElectError> {
        let mut elector = Self::new(Box::new(MemoryLease::new()), identity, settings)?;
        elector.alone = true;
        Ok(elector)
    }

    /// The fence the shard threads read; one per elector, shared by handle.
    pub fn fence(&self) -> Arc<Fence> {
        Arc::clone(&self.fence)
    }

    /// Hands this candidate a step it runs at each take whose term the
    /// store's log started, behind the take's write and behind the fence's
    /// stamp. The step reads the fence as any reader does. It finds the
    /// take's term where the take's window is open, and no term where the
    /// write returned past that window or the lead still waits to open:
    /// what a step does for its term it does under the fence, so a take
    /// that never leads does nothing by it. The step runs inside
    /// [`Elector::tick`], on its caller's thread; a renewal is no take and
    /// runs no step.
    /// Built with the controller, its one caller.
    #[cfg(any(test, feature = "controller"))]
    pub(crate) fn at_take(&mut self, step: impl Fn() + Send + 'static) {
        self.at_take = Some(Box::new(step));
    }

    /// Hands the read of whether its kept frame counts at an instant, for
    /// the take the last read told (`Elector::tells_take`). Out of sync at
    /// its first sight of a record, it takes [`UNSYNCED_WAIT_PERIODS`] renew
    /// periods later.
    #[cfg(any(test, feature = "controller"))]
    pub(crate) fn unsynced_at(&mut self, unsynced: impl Fn(Instant) -> bool + Send + 'static) {
        self.unsynced = Some(Box::new(unsynced));
    }

    /// Hands where each read of the lease tells the take it records: a
    /// held record's, or for a release or a record gone the take this run
    /// saw held last, where no read failed and every release confirmed
    /// that holder, original term and stamp. A take whose record vanished
    /// between reads leaves no such evidence.
    #[cfg(feature = "controller")]
    pub(crate) fn tells_take(&mut self, tell: impl Fn(Option<(&Take, u64)>) + Send + 'static) {
        self.tell = Some(Box::new(tell));
    }

    /// Only a missing or wholly empty record leaves no evidence of a release.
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

    /// A held record below the highest known term cannot name the leader.
    fn hold_take(&mut self, take: Take, term: u64, alone: bool, now: Instant) {
        self.take_in_doubt = term < self.highest_term();
        if let Some(tell) = &self.tell {
            tell((!self.take_in_doubt).then_some((&take, term)));
        }
        self.held_take = Some((take, alone, now));
    }

    // Even a failed step publishes the highest term it saw. Reject bad terms before observation.
    fn read_record(backend: &mut dyn LeaseBackend) -> Result<Option<LeaseRecord>, ElectError> {
        match backend.read()? {
            Some(record) if record.term >= TERM_CEILING => Err(ElectError::Term(record.term)),
            record => Ok(record),
        }
    }

    /// A read of the lease; after a failed one this run tells no take for a
    /// record without a holder until it sees a take held again.
    fn read_lease(&mut self) -> Result<Option<LeaseRecord>, ElectError> {
        Self::read_record(self.backend.as_mut()).inspect_err(|_| {
            self.take_in_doubt = true;
            if let Some(tell) = &self.tell {
                tell(None);
            }
        })
    }

    /// Whether this run's last take waited as out of sync.
    #[cfg(any(test, feature = "controller"))]
    pub(crate) fn took_unsynced(&self) -> bool {
        self.took_unsynced
    }

    #[cfg(feature = "controller")]
    pub(crate) fn waits_out_of_sync(&self) -> bool {
        self.waits_out_of_sync
    }

    /// Whether this run's leave names a successor, asked ahead of the
    /// leave ([`Elector::step_down`]). At a yes the release written next
    /// states a wait of half a renew period. A candidate that read no
    /// name waits it out from its first sight of the release: it takes
    /// one look later. A standby that read the name waits none of it
    /// (`Elector::named_under`).
    ///
    /// A run whose take still waits to lead answers no, and states no
    /// wait ([`Elector::waits_to_lead`]). A standby that read the name
    /// waits out nothing of the release, so the release must cover no
    /// holder but this run. Such a take covers a holder nobody saw, and
    /// its release says what the take owed.
    ///
    /// The word stands to the run's next take, so a release that failed is
    /// written again with it. An elector alone states no wait: it has no
    /// standby, and its own next take would wait out what it wrote.
    ///
    /// Built with the controller, its one caller.
    #[cfg(any(test, feature = "controller"))]
    pub(crate) fn names_a_successor(&mut self) -> bool {
        let names = !self.waits_to_lead();
        if names && !self.alone {
            self.stated = self.settings.renew_period / 2;
        }
        names
    }

    /// The leader of `take` under `term` left for a successor it named,
    /// and said so to this run: the named one, or another standby. It says
    /// so at the end of each standby's stream, and only behind its
    /// election's answer to the leave, with the take it left and its term.
    ///
    /// The word binds to that take where it is the one this run saw held
    /// last, under `term` ([`Take::counts_for`]): compared whole, or by
    /// holder alone for a leader of an older build, which states no stamp.
    /// The term must have stood above every term the run had counted at
    /// the take's first sight. A run counts a term from a record held,
    /// from a release, from a term said and from its own take.
    ///
    /// A run whose last sight is another take binds nothing. Neither
    /// does one that counted the term before the take's first sight: the
    /// term was taken twice across a lost record, or said above the
    /// record. A run that saw it held under two acquire stamps is such a
    /// run. It waits as every candidate does.
    ///
    /// A release matching the bound take is that leader's own leave.
    /// Its fence closed for good before the release's write, and its
    /// take owed nothing at the word.
    /// So a step of this run waits out no duration that release states,
    /// no later than one renew deadline after the run's last sight of the
    /// take held. The lapse is read at the read's end. A release that
    /// matched inside it keeps the waiver until the word ends; any other
    /// release past it is any candidate's, and this run waits what it says.
    ///
    /// The word asks nothing of who is named, so a standby that was not
    /// named skips the wait as safely as the named one. Two runs that take
    /// meet in the write conditional on the record each read. The election
    /// steps the named run at once, and every other run one renew period
    /// later.
    ///
    /// Without the release's original holder and term, a nomination matches
    /// on term and stamp alone. Both can repeat after lease loss. An older
    /// build can omit the identity on release or when rewriting a file lease.
    ///
    /// And no rule covers a record that a hand puts back. Until the word ends
    /// the bound take's own release put back is taken at once by each run
    /// that read the name and saw no other take held since. Another
    /// candidate's take may have stood in between.
    ///
    /// Nothing else of this run's take moves. It takes the next term by a
    /// write conditional on the record it read. It waits for a record gone
    /// and through its own hold as ever. A later word takes this one's
    /// place. The word ends at the run's next take, at the lapse unless a
    /// release matched, and at
    /// its sight of another take held: in the record's order the bound
    /// take's release cannot follow that.
    ///
    /// Built with the controller, its one caller.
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

    /// Whether `record`, a release, is the leave of the take this run's
    /// word is bound to, at a step inside the word's lapse
    /// (`Elector::named_under`). `seen` is when the read ended. While the
    /// word stands, the take seen held last is the bound one.
    fn named_leave(&self, record: &LeaseRecord, seen: Instant) -> bool {
        let (Some(named), Some((take, _, held))) = (self.named, &self.held_take) else {
            return false;
        };
        record.allows(ReleaseUse::Nomination, take, named.term)
            && (named.matched
                || seen.saturating_duration_since(*held) <= self.settings.renew_deadline)
    }

    /// This run's take still waits to lead: it took a record with no holder
    /// to wait for, and the instant its lead opens is ahead. The wait is a
    /// holder's: a loss and a release end it, and a run that holds nothing
    /// answers no.
    pub fn waits_to_lead(&self) -> bool {
        !self.owed().is_zero()
    }

    /// The wait this run's take still owes: the time from the latest
    /// instant this elector knows to the instant its lead opens, none once
    /// that instant has come or where no take of this run waits.
    fn owed(&self) -> Duration {
        let latest = self.latest();
        self.opens.map_or(Duration::ZERO, |opens| {
            opens.saturating_duration_since(latest)
        })
    }

    /// The latest instant this elector knows: the clock, or its last step's
    /// instant where that is ahead of the clock.
    fn latest(&self) -> Instant {
        let clock = Instant::now();
        self.stepped.map_or(clock, |at| at.max(clock))
    }

    /// Keeps the latest instant a step or a word was handed: an earlier one
    /// moves nothing back.
    fn step_at(&mut self, now: Instant) {
        self.stepped = Some(self.stepped.map_or(now, |at| at.max(now)));
    }

    /// This elector made its store itself ([`Elector::alone`]): no other
    /// candidate can take its lease.
    pub fn is_alone(&self) -> bool {
        self.alone
    }

    pub fn identity(&self) -> &str {
        &self.identity
    }

    pub fn settings(&self) -> ElectionSettings {
        self.settings
    }

    /// This process wrote the record last and has not learned otherwise. The
    /// fence, not this, says whether it may serve.
    pub fn is_holder(&self) -> bool {
        self.held.is_some()
    }

    /// The record as this candidate last read it: who holds the lease and
    /// under which term, for `Leader`.
    pub fn observed(&self) -> Option<&LeaseRecord> {
        self.observed.as_ref().map(|o| &o.record)
    }

    /// The start term must fit below the ceiling. It sets a minimum for
    /// this run's takes but stays out of the terms seen, so a standby can
    /// follow a leader under a lower term.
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

    /// Two lone controllers may bind together. Only serving is serialized by the spec store.
    #[cfg(feature = "controller")]
    pub(crate) fn begin_serving(&mut self) -> Result<Option<Pace>, ElectError> {
        let Some(pace) = self.pace.as_mut().filter(|_| self.alone) else {
            return Ok(None);
        };
        let second = pace.second().ok_or(ElectError::Settings(
            "the wall clock reads before the start of controller terms",
        ))?;
        term_said(Some(second.saturating_sub(1)))?;
        pace.start = pace.start.max(second);
        Ok(Some(pace.clone()))
    }

    /// The term and time left at a paced take, so the loop can retry before the next renewal.
    #[cfg(feature = "controller")]
    pub(crate) fn clock_wait(&self) -> Option<(u64, Duration)> {
        self.clock_wait
    }

    /// The highest term this run saw in a record or was told: its next take
    /// is above it, or at it where a write this run attempted is found landed,
    /// and the standing names no holder under a lower one.
    pub fn highest_term(&self) -> u64 {
        self.highest_stored_term.max(self.floor)
    }

    /// One step of the election at `now`: a holder renews, a candidate takes
    /// a free lease or keeps following. Call it every renew period. On an error
    /// a holder keeps its record and its fence closes by itself at the deadline.
    /// A failed lease read withdraws the standby's sync until it can be confirmed again.
    pub fn tick(&mut self, now: Instant) -> Result<TickOutcome, ElectError> {
        self.tick_taking(now, |_| true)
    }

    /// [`Elector::tick`], where a take hands its term to `taken` once its
    /// write has landed and ahead of the fence's stamp: no reader finds
    /// the take's term on the fence before `taken` returns. `taken` says
    /// whether the store's log started the term. A take it did not start
    /// holds the lease and sets its term on the fence with no lead, and
    /// runs no step ([`Elector::at_take`]): its renewals open no lead.
    pub(crate) fn tick_taking(
        &mut self,
        now: Instant,
        taken: impl FnOnce(u64) -> bool,
    ) -> Result<TickOutcome, ElectError> {
        self.tick_with_readiness(now, true, taken)
    }

    pub(crate) fn tick_with_readiness(
        &mut self,
        now: Instant,
        ready: bool,
        taken: impl FnOnce(u64) -> bool,
    ) -> Result<TickOutcome, ElectError> {
        self.clock_wait = None;
        self.step_at(now);
        let current = self.read_lease()?;
        // A first sight is dated when the read returned, never before it: a
        // slow read may return a record the holder wrote during the read, and
        // the follower's wait starts from that record's shape at the
        // earliest. The holder's side keeps `now`, the instant before its own
        // read and write, which is the conservative stamp for the fence.
        let seen = Instant::now().max(now);
        self.observe(current.as_ref(), seen);
        // `held` stays as it is until a write or a read settles it: an error
        // on the way leaves the holder its record.
        match self.held.clone() {
            // Told to leave and no release landed yet: the release again,
            // never a renewal.
            Some(mine) if self.hold.is_some() => self.leave(current, &mine),
            Some(mine) => self.renew(current, mine, now),
            None => self.acquire(current, now, seen, ready, taken),
        }
    }

    /// Give the lease up: the record is rewritten released, under the
    /// highest term this run saw, so the next candidate to look takes it at
    /// once and above that term. The fence closes now and stays closed.
    /// `true` when the lease is released now, by this call's write or by an
    /// earlier one of this process that landed and reported an error;
    /// `false` when it held nothing, or when another candidate holds the
    /// lease. On an error the elector keeps the record, so a second call
    /// retries the write; a caller that ticks instead renews, or answers
    /// [`TickOutcome::Lost`] when the release landed after all.
    ///
    /// A release while this run's own take still waits to lead hands on
    /// what that wait still owed: the record says the time left to the
    /// take's opening as its duration, rounded up, and the next candidate
    /// waits it out before it takes. It leads no earlier than this run
    /// would have, and within two looks after: one to see the release, one
    /// past its wait.
    ///
    /// A release behind a leave that named a successor says half a renew
    /// period as its duration, or what the take still owed where that is
    /// longer. A candidate that read no name waits it out, and a standby
    /// that read the name waits none of it. A host of the elector alone
    /// states no such wait and hands no name: the controller says both.
    pub fn release(&mut self) -> Result<bool, ElectError> {
        let Some(mine) = self.held.clone() else {
            return Ok(false);
        };
        // The lag keeps this take until the next read: it errs toward waiting.
        self.fence.set(mine.term, mine.take(), None);
        // No duration: it tells a holder's release, taken at once, from a
        // holder that another hand cleared in place. A release while this
        // run's own take still waits to lead says the wait it still owed
        // instead: a holder this run never saw may lead until that take's
        // opening, this run's wait was all that covered it, and the next
        // candidate waits the release out as it waits out a cleared record.
        // It times the wait from its own sight of the release, after the
        // write, so it takes no earlier than that opening. A release
        // behind a leave that named a successor says half a renew period
        // where the take owed less: a candidate that read no name waits
        // that out, and a standby that read the name does not. The term
        // is the highest this run saw, its own unless it was told one
        // above: the next holder leads above it, whoever it is.
        let released = LeaseRecord {
            holder: String::new(),
            term: self.highest_term().max(mine.term),
            acquired_at_micros: mine.acquired_at_micros,
            renewed_at_micros: next_wall_micros(mine.renewed_at_micros)?,
            duration_ms: whole_millis_up(self.owed().max(self.stated))?,
            released_by: Some((mine.holder.clone(), mine.term)),
        };
        let written = match self.write(Some(&mine), &released) {
            Ok(written) => written,
            Err(err) => {
                // A renewal attempt that may have landed stays the record to
                // adopt on the retry; a release that landed is read by its
                // released state and term, and needs no attempt kept.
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
                    // This run's own sight of its release is dated at the
                    // write's return, never before its take's read returned:
                    // its own next take waits out what it handed on, as
                    // every candidate does.
                    observation.since = observation.since.max(Instant::now());
                    observation.record = released;
                    observation.pending = false;
                }
                Ok(true)
            }
            ConditionalWriteOutcome::Moved => {
                // The record is kept until the re-read settles what moved:
                // a read error leaves a second call its retry.
                let stored = self.read_lease()?;
                // A sight as any other: the run counts its term.
                self.observe_again(stored.as_ref());
                self.held = None;
                match (stored, self.attempted.take()) {
                    // This process's own renewal that landed and reported an
                    // error: the lease to give up is that record.
                    (Some(stored), Some(attempted))
                        if stored == attempted && !stored.is_released() =>
                    {
                        self.held = Some(stored);
                        self.release()
                    }
                    // Another candidate's write, or this process's own
                    // release that landed and reported an error: released
                    // under this term, or under one above it that this run
                    // was told.
                    (stored, _) => {
                        self.opens = None;
                        Ok(stored
                            .is_some_and(|stored| stored.is_released() && stored.term >= mine.term))
                    }
                }
            }
        }
    }

    /// Leave on a word from outside the election: a planned hand-over
    /// (`None`), or a term `above` that a caller says it saw. The term is
    /// counted among the terms this run saw, so its next take is above it,
    /// or at it, where a write this run attempted under it is found landed;
    /// a term said must leave one to take, so one whose next is not below
    /// [`TERM_CEILING`] is the term error, before it is counted. A term said
    /// while a take is in doubt, an attempt that reported an error and may
    /// have landed, stands: no step leads under a term below the highest
    /// its run saw, so the step that finds the attempt landed leaves the
    /// lease as this word would have. A word of no term finds no holder
    /// then and moves nothing. A holder that leads under a lower term, or
    /// is told none, closes its fence, releases the lease as
    /// [`Elector::release`] does and takes nothing for the duration its
    /// record said, from `now`: a candidate that followed it takes at its
    /// next look. A holder that leads at or above the term said keeps on as
    /// it is. A candidate keeps on too, and where it saw the lease released
    /// under a term below the highest its run saw, the term said counted,
    /// it writes that release again under that highest, an empty record
    /// and one gone for this run apart: whoever takes next takes above it.
    /// An elector alone skips the hold. Its clock still paces the next take.
    ///
    /// `true` when the lease is released now. On a holder's error the fence
    /// is closed, and every later [`Elector::tick`] tries the release again
    /// in place of a renewal, until it lands or the record moves. A
    /// candidate's error is its write over a release: the term is counted
    /// and the record stays under the lower one.
    pub fn step_down(&mut self, above: Option<u64>, now: Instant) -> Result<bool, ElectError> {
        term_said(above)?;
        self.step_at(now);
        self.floor = self.floor.max(above.unwrap_or(0));
        let duration = match &self.held {
            Some(mine) if above.is_none_or(|term| term > mine.term) => mine.duration(),
            Some(_) => return Ok(false),
            None => return self.raise(above, now),
        };
        // An elector alone has no other candidate to wait for.
        self.hold = (!self.alone).then_some(now + duration);
        self.release()
    }

    /// A term said to a run that holds no lease, over a release it saw
    /// under a lower term: the release is written again under the highest
    /// term this run saw, conditional on the record seen, so the candidate
    /// that takes the lease next takes above that term. The term said is
    /// counted before this call, so the highest is at or above it, and a
    /// term whose write failed goes into the lease at the next word. A
    /// holder's release carries the highest term its run saw at that write
    /// ([`Elector::release`]), and a term said after it reached the lease by
    /// no record before this. A record that is held, absent, or released at
    /// or above the highest stays as it is, and so does one that moved
    /// since it was seen: its writer took the lease, and is told the term by
    /// the gateway that holds it. A record gone for this run, released under
    /// a term below the one it last saw held, stays as it is too: no
    /// holder's release made it so, that holder may still lead, and written
    /// under a higher term the record would read as its release. An empty
    /// record, released under term zero, stays as it is for the same
    /// reason: no holder wrote it, one this run never saw may still lead,
    /// and the take over it opens its fence a renew deadline late, which a
    /// take over a release under a higher term does not. Never `true`:
    /// this call releases no lease.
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
        if self.write(Some(&seen), &raised)? == ConditionalWriteOutcome::Done {
            // The record's wait, where it says one, is timed from this
            // sight of it, as every candidate times it from its own.
            if let Some(observation) = self.observed.as_mut() {
                observation.since = observation.since.max(now);
                observation.record = raised;
            }
        }
        Ok(false)
    }

    /// Writes `next` over `current`, the one door of this run's writes.
    /// Its stamps count toward the highest first, landed or not, so a
    /// take's stamp stays above every stamp this run wrote.
    fn write(
        &mut self,
        current: Option<&LeaseRecord>,
        next: &LeaseRecord,
    ) -> Result<ConditionalWriteOutcome, ElectError> {
        self.highest_stamp = self
            .highest_stamp
            .max(next.acquired_at_micros)
            .max(next.renewed_at_micros);
        let outcome = self.backend.write(current, next)?;
        if outcome == ConditionalWriteOutcome::Done {
            self.highest_stored_term = self.highest_stored_term.max(next.term);
        }
        Ok(outcome)
    }

    /// A step of a holder that was told to leave and whose release has not
    /// landed: the release again.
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
        // The record moved before a release landed: another candidate took
        // the lease, or a hand rewrote it.
        Ok(self.lose(mine.term, current.filter(|record| record != mine)))
    }

    /// The term and the duration of the record seen held last, when
    /// `current` is a shape no holder's release leaves after it: absent, or
    /// released under a lower term.
    fn gone(&self, current: Option<&LeaseRecord>) -> Option<(u64, Duration)> {
        let (term, duration) = self.last_held?;
        match current {
            Some(record) if !record.is_released() || record.term >= term => None,
            _ => Some((term, duration)),
        }
    }

    /// A sight of the lease at `now`: a step's read, or the read after a
    /// write that came back moved. The run counts the record's term and
    /// keeps the record with the date of its first sight in that shape.
    /// Inlined into the step, as it was while the step was its one caller;
    /// a record read again goes through [`Elector::observe_again`].
    #[inline(always)]
    fn observe(&mut self, current: Option<&LeaseRecord>, now: Instant) {
        // The first sight of a record that is gone dates the wait for it;
        // any other sight ends it.
        if self.gone(current).is_some() {
            self.gone_since.get_or_insert(now);
        } else {
            self.gone_since = None;
        }
        if let Some(record) = current.filter(|record| !record.is_released()) {
            // The take seen held last, at one more sight, or another take.
            // Another take's term is its alone, as far as this run saw,
            // where the run counted no term that high before. A word bound
            // to the take seen before ends here: that take's release
            // cannot follow another take held.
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
            self.hold_take(take, record.term, alone, now);
            self.last_held = Some((record.term, record.duration()));
        } else if let Some(tell) = &self.tell {
            let told = self.lease_take(current);
            let doubtful = current.is_some() && told.is_none();
            tell(told);
            self.take_in_doubt |= doubtful;
        }
        // An absent record keeps the attempted write: an initial take whose
        // answer was lost may still land, and the record it leaves is this
        // run's own.
        let Some(record) = current else {
            self.observed = None;
            self.strangers = 0;
            return;
        };
        self.highest_stored_term = self.highest_stored_term.max(record.term);
        self.highest_stamp = self
            .highest_stamp
            .max(record.acquired_at_micros)
            .max(record.renewed_at_micros);
        if self.observed.as_ref().is_some_and(|o| o.record == *record) {
            return;
        }
        // A new shape. The write this run attempted and lost sight of is its
        // own and stays for the adoption; any other supersedes the attempt,
        // and one under this identity was written by another run under this
        // name: the earlier run's last write at the first sight, or a
        // candidate under a duplicated identity. A record released or under
        // another identity ends that count.
        let attempted = self.attempted.as_ref() == Some(record);
        if !attempted {
            self.attempted = None;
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

    /// The record read again after a write came back moved: a sight as any
    /// other, dated at the latest instant this elector knows. Out of line:
    /// a moved write is the rare end of a step.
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
        // An attempt that reported an error and has not landed may still
        // land late (a server applies a timed-out update after this tick's
        // read), so it is kept until a write of this process lands with its
        // answer.
        if current.as_ref() != Some(&mine) {
            match (current, self.attempted.take()) {
                // The attempt landed after all: the stored record is this
                // process's own, renewed from here. A released one is this
                // process's own release, landed: the lease is given up, the
                // fence stays closed, and the next tick is a candidate's.
                (Some(stored), Some(attempted)) if stored == attempted && !stored.is_released() => {
                    mine = stored;
                    self.held = Some(mine.clone());
                }
                (current, _) => return Ok(self.lose(mine.term, current)),
            }
        }
        let renewed = LeaseRecord {
            renewed_at_micros: next_wall_micros(mine.renewed_at_micros)?,
            ..mine.clone()
        };
        let written = match self.write(Some(&mine), &renewed) {
            Ok(written) => written,
            Err(err) => {
                self.attempted = Some(renewed);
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
                // A restored record can match our last write even after a successor took over.
                if self.issued.is_some()
                    && self
                        .last_issued()?
                        .is_none_or(|saved| saved.term != mine.term)
                {
                    return Ok(self.lose(mine.term, None));
                }
                if self.started {
                    self.stamp(mine.term, mine.take(), now);
                }
                Ok(TickOutcome::Renewed { term: mine.term })
            }
            ConditionalWriteOutcome::Moved => {
                let current = self.read_lease()?;
                // The record read again is a sight as any other: the run
                // counts its term and the standing reads it.
                self.observe_again(current.as_ref());
                match (current, self.attempted.take()) {
                    // This process's own earlier attempt landed between this
                    // tick's read and its write: the record is its own,
                    // renewed over in one more round.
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

    /// Stamps the fence at a write of this run's own record at `now`: the
    /// window runs from the lead's opening to one renew deadline past `now`.
    /// A write past the end stamped last opens a new window at `now`, since
    /// the fence had closed by itself, unless the lead's opening is still
    /// ahead of `now`: a take's wait is kept however late its first renewal
    /// lands. An opening at or past the new end is no window: a take whose
    /// renewals do not land never leads.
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

    /// The instant the lead of a take made at `now` opens: `now` itself, or
    /// one renew deadline after the take's write returned where the record
    /// had no holder to wait for.
    fn opening(&self, waits: bool, now: Instant) -> Instant {
        if waits {
            later(Instant::now().max(now), self.settings.renew_deadline)
        } else {
            now
        }
    }

    /// A take of this run ends the two words of a named leave: the wait
    /// its own last leave stated, and the take its word is bound to.
    /// A later leave with no name states no wait, and a word kept past the
    /// take would match no leader's release.
    fn took(&mut self) {
        self.stated = Duration::ZERO;
        self.named = None;
    }

    fn lose(&mut self, term: u64, current: Option<LeaseRecord>) -> TickOutcome {
        self.held = None;
        self.opens = None;
        // The lag keeps the lost take until the next read: it errs toward waiting.
        self.fence.set(term, Take::default(), None);
        TickOutcome::Lost {
            term,
            holder: current.map(|record| record.holder).unwrap_or_default(),
        }
    }

    /// The sync read at the first sight of `current` where a holder wrote it.
    fn unsynced_since(&self, current: Option<&LeaseRecord>) -> bool {
        let since = if self.gone(current).is_some() {
            self.gone_since.filter(|_| self.held_take.is_some())
        } else {
            self.observed
                .as_ref()
                .filter(|seen| seen.record.term > 0 && !seen.pending)
                .map(|seen| seen.since)
        };
        let unsynced = self.unsynced.as_ref();
        since.is_some_and(|since| unsynced.is_some_and(|unsynced| unsynced(since)))
    }

    fn last_issued(&mut self) -> Result<Option<LeaseRecord>, ElectError> {
        let Some(file) = &mut self.issued else {
            return Ok(None);
        };
        // An empty lease is free. An empty term file has lost the bound we need.
        match Self::read_record(file)? {
            None if !file.path().exists() => Ok(None),
            Some(record) if record.term != 0 && record == LeaseRecord::term_only(record.term) => {
                self.highest_stored_term = self.highest_stored_term.max(record.term);
                Ok(Some(record))
            }
            _ => Err(ElectError::Malformed {
                place: file.place(),
                detail: "expected the last issued term".to_owned(),
            }),
        }
    }

    /// A take reaches the start second and exceeds all stored terms and accepted floors.
    /// A restored record can look unchanged, so recheck every shared take and
    /// pass the current second when the record is missing, empty or older.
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

    /// Each wait runs from a first sight, dated at its read's end, to `seen`,
    /// this read's end. `now`, before the read, dates the fence and hold.
    fn acquire(
        &mut self,
        current: Option<LeaseRecord>,
        now: Instant,
        seen: Instant,
        ready: bool,
        taken: impl FnOnce(u64) -> bool,
    ) -> Result<TickOutcome, ElectError> {
        self.waits_out_of_sync = false;
        let mut unsynced = self.unsynced_since(current.as_ref());
        let behind = if unsynced {
            self.settings
                .renew_period
                .saturating_mul(UNSYNCED_WAIT_PERIODS)
        } else {
            Duration::ZERO
        };
        // A record that is gone after one was seen held: no release made it
        // so, and the holder of the record seen last may lead to its renew
        // deadline. This run waits that record's duration from its first
        // sight of the change, the wait of a record that stands still, and
        // takes after it. The old holder waits as every candidate does.
        if let Some((term, duration)) = self.gone(current.as_ref()) {
            let since = self.gone_since.unwrap_or(seen);
            if seen.saturating_duration_since(since) < duration.saturating_add(behind) {
                return Ok(TickOutcome::Gone { term });
            }
        }
        // A record with no holder to wait for: absent, gone by no holder's
        // hand and waited out, or released under term zero, which no holder
        // wrote: no release lowers its term and a take writes one or more. A
        // holder this run never saw may still lead to its renew deadline and
        // no wait before the take covers it, so the take is made at once and
        // the fence opens one renew deadline later. An elector alone has no
        // such holder: its store is its own.
        let absent = current.is_none()
            || matches!(&current, Some(record) if record.is_released() && record.term == 0)
            || self.gone(current.as_ref()).is_some();
        let landed = self.observed.as_ref().is_some_and(|seen| seen.pending);
        // A term this run was told while its take was in doubt stands above
        // the take that landed: no step leads under a term below the highest
        // its run saw, so the lease is left as the word would have had it.
        if let Some(mine) = current
            .clone()
            .filter(|record| landed && record.term < self.highest_term())
        {
            self.attempted = None;
            self.held = Some(mine.clone());
            self.took();
            self.took_unsynced = false;
            self.hold = (!self.alone).then_some(now + mine.duration());
            // The take never led: where it had no holder to wait for, its
            // release hands that wait on.
            self.opens = Some(self.opening(self.waits, now));
            return self.leave(current, &mine);
        }
        let adopted = match &current {
            // Never seen held, or waited out.
            None => None,
            // A record with no holder is waited out for the duration it
            // says, from this run's first sight of it. A holder's release
            // says none and is taken at once, unless its own take still
            // waited to lead: then it says the wait that take still owed.
            // A record whose holder another hand cleared in place
            // keeps its duration, and that holder may lead until its own
            // next step reads the lease. A leave that named a successor
            // says half a renew period, and a run that read the name waits
            // none of it out inside its word's lapse, or once matched: the release carries
            // the term and the acquire stamp of the take its word is bound
            // to, and that leader's own word says its fence for the term is
            // closed for good. Every other release is waited out by such a
            // run too, another take's under the same term number among them.
            Some(record) if record.is_released() => {
                let since = self.observed.as_ref().map_or(seen, |o| o.since);
                let waited = seen.saturating_duration_since(since);
                let named = self.named_leave(record, seen);
                if let Some(word) = self.named.as_mut().filter(|_| named) {
                    word.matched = true;
                }
                let successor = named && self.named.is_some_and(|word| word.successor);
                unsynced &= !successor;
                let wait = if named {
                    Duration::ZERO
                } else {
                    record.duration()
                };
                let extra = if successor { Duration::ZERO } else { behind };
                if waited < wait.saturating_add(extra) {
                    // Inside its hold this run waits its turn: the record
                    // is its own release inside a take's wait, or one a
                    // later holder wrote, and neither is a record gone.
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
            // The write this run attempted landed after all: its own lease.
            Some(record) if landed => Some((record.term, record.acquired_at_micros)),
            // Even under our identity an earlier run's fence may still be open.
            // Wait a full duration before taking a higher term. Further writes
            // under our name mean another candidate is using it.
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
        let issued = self.last_issued()?;
        let last = issued.as_ref().map_or(0, |saved| saved.term);
        let adopted = adopted.filter(|&(term, _)| term > last);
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
            .and_then(|pace| pace.wait_for(term))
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
        // The take says here whether it had a holder to wait for. Its
        // lead's opening is dated once the write has returned, never from
        // the read before it: a holder may take, renew and lose its record
        // while this step is out, and its fence runs from its last renewal.
        // An attempt that reports an error may land at any time after, so
        // it dates nothing and keeps the word: the step that finds it landed
        // takes it by a write of its own, and that write dates the opening.
        if adopted.is_none() {
            let restored = landed || current.as_ref().is_some_and(|record| record.term < last);
            self.waits = (absent || restored) && !self.alone;
            self.took_unsynced = unsynced;
        }
        let written = self
            .write_take(current.as_ref(), &record, issued.as_ref())
            .inspect_err(|_| self.attempted = Some(record.clone()))?;
        match written {
            ConditionalWriteOutcome::Done => {
                self.attempted = None;
                self.opens = Some(self.opening(self.waits, now));
                self.hold = None;
                self.took();
                // This run's own record is one it saw held: if it vanishes
                // before the next step reads it, it is waited out as well.
                self.last_held = Some((term, record.duration()));
                // Told ahead of the store's term and the fence: from this
                // write on, the last leader's frames count for no reader.
                self.hold_take(record.take(), term, true, now);
                self.gone_since = None;
                self.observed = Some(Observation {
                    record: record.clone(),
                    since: now,
                    pending: false,
                });
                // Held ahead of `taken`: a step that unwinds leaves a
                // lease that a release gives back.
                let take = record.take();
                self.held = Some(record);
                self.started = taken(term);
                if self.started {
                    self.stamp(term, take, now);
                    // The holder's step, behind the stamp: it reads the
                    // fence as any reader does, and a take whose window is
                    // past or still ahead shows it no term.
                    if let Some(step) = &self.at_take {
                        step();
                    }
                } else {
                    // The lease's term with no lead: a word under the term
                    // held before is no word to this take.
                    self.fence.set(term, take, None);
                }
                Ok(TickOutcome::Acquired { term })
            }
            // Another write landed first and nothing is taken.
            ConditionalWriteOutcome::Moved => Ok(TickOutcome::Raced),
        }
    }

    // A file take stays pending until both renames are durable and the files still agree.
    fn write_take(
        &mut self,
        current: Option<&LeaseRecord>,
        record: &LeaseRecord,
        issued: Option<&LeaseRecord>,
    ) -> Result<ConditionalWriteOutcome, ElectError> {
        use std::io;

        let written = self.write(current, record)?;
        if let (ConditionalWriteOutcome::Done, Some(file)) = (written, &mut self.issued) {
            let saved = LeaseRecord::term_only(record.term);
            if file.write(issued, &saved)? == ConditionalWriteOutcome::Moved {
                return Err(ElectError::Io {
                    place: file.place(),
                    source: io::Error::other("the saved term changed during the take"),
                });
            }
            let stored = self.read_lease()?;
            if stored.as_ref() != Some(record) {
                self.observe_again(stored.as_ref());
                return Ok(ConditionalWriteOutcome::Moved);
            }
        }
        Ok(written)
    }
}

/// A term a caller says it saw must leave one to take: the term after it
/// stays below [`TERM_CEILING`]. The elector refuses one that does not
/// before it counts or writes it, and so does every door in front of it.
pub fn term_said(above: Option<u64>) -> Result<(), ElectError> {
    match above.map(|term| term.saturating_add(1)) {
        Some(next) if next >= TERM_CEILING => Err(ElectError::Term(next)),
        _ => Ok(()),
    }
}

/// `at` plus `by`, or `at` plus the largest of `by`'s halves the clock can
/// tell where the sum is past it: an instant that far never comes.
fn later(at: Instant, by: Duration) -> Instant {
    let mut by = by;
    loop {
        if let Some(sum) = at.checked_add(by) {
            return sum;
        }
        by /= 2;
    }
}

/// A duration in whole milliseconds, rounded up: the record's duration is
/// never shorter than the settings' and so never shorter than the renew
/// deadline the fence runs on, and a wait handed on is never shorter than
/// what was owed.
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

/// The wall clock in microseconds since the Unix epoch, and at least one
/// past `previous`: every write moves the record. The last stamp leaves
/// none past it, and is the stamp error, as a term at its ceiling is.
fn next_wall_micros(previous: u64) -> Result<u64, ElectError> {
    let now = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|since| u64::try_from(since.as_micros()).unwrap_or(u64::MAX))
        .unwrap_or(0);
    let past = previous.checked_add(1).ok_or(ElectError::Stamp(previous))?;
    Ok(now.max(past))
}

/// The one-replica backend: a record in this process, shared by every clone
/// of the handle. A controller that runs alone elects itself through it; the
/// tests run several candidates over one.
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

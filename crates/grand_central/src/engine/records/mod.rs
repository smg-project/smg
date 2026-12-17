//! The records a decision reads ([`Candidate`]), written for each decision
//! from a gateway's own worker objects and the load monitor's snapshot of
//! reports; nothing is copied into a store. A record has three parts:
//!
//! - **Once a membership** ([`PoolRecords::new`],
//!   [`PoolRecords::with_fixed_facts`]): what a worker's registration
//!   states and no request changes, and what the program says of it.
//! - **Once a load snapshot** ([`Reported`], [`LookUps`]): each worker's
//!   report, converted once a snapshot a list and read by the decisions
//!   that hold that snapshot, with the list's signal cells
//!   ([`PoolRecords::cells`]).
//! - **Once a decision** ([`Live`]): ready, breaker, overload, stall,
//!   requests in flight, and the report's age.
//!
//! Entry points: [`PoolRecords::write`] writes every record into the
//! caller's buffer and [`PoolRecords::read`] one; [`decide`] is one decision
//! in the calling thread's own buffer, and [`with_shadow::decide`] follows
//! it with a binding's shadow profile. [`vetoes`] writes a host's standing
//! vetoes into the records a plugin is shown.
//!
//! One clock ([`DecisionClock`]) dates a decision and a report's sample, so
//! a load stage's credit of dispatches is released by a report sampled
//! after them and by no other.

mod held_places;
mod kinds;
mod pair_drawn;
mod places;
mod single;
pub(crate) mod vetoes;
pub(crate) mod with_shadow;

use std::{
    any::Any,
    cell::{Cell, RefCell},
    collections::BTreeMap,
    mem,
    num::NonZeroU64,
    ptr,
    rc::Rc,
    sync::{
        atomic::{AtomicU64, Ordering},
        Arc, Weak,
    },
    time::{Duration, Instant},
};

use arc_swap::{ArcSwapOption, Guard};
use parking_lot::Mutex;
use rustc_hash::FxHashMap;
use smg_worker::{
    identity::basic::{BasicWorker, Worker},
    load::state::{LivePressure, LoadSnapshot, QueueHistory, QueueWork},
    runtime::{published_word, WorkerRuntime},
    worker::{WorkerLoadResponse, WorkerSpec, WorkerStatus},
};

pub use self::single::decide;
pub(crate) use self::{
    held_places::HeldPlaces,
    single::{
        decide_by_canary, decide_by_request, decide_or_again, decide_retried, pick_drawn,
        pick_drawn_ruled,
    },
};
use self::{kinds::Kinds, places::Places};
#[cfg(feature = "in-process")]
use super::decision::PairSide;
use super::{
    demands::{DemandFacts, Demands, LeastStated, UnmetDemand},
    framework::{Engine, Scratch},
    view::{
        Candidate, Engines, FixedFacts, Health, LoadRow, OverloadRegime, PoolFacts, Role,
        SignalSource, SpillSample, SpillSource, WireModes, WorkerId, LOAD_REPORT_CLOCK_HISTORY_MS,
        SPILL_MAX_AGE_MS,
    },
};
use crate::{
    document::spec::AppliedSpec,
    load::{load_report::sampled_row, signal_values, ReportSignals, SignalCells, SignalColumn},
    policies::round_robin::RoundRobin,
};

/// A worker's id in the engine's own state (a load stage's credit of
/// dispatches, a hash ring, session pins, a stage's bookings): the
/// fingerprint of its registration key, its address. Every object
/// registered at one address has it, so it holds across a request's
/// attempts and membership changes, and a removal names the id decisions
/// knew.
///
/// Where the program states its own ids ([`FixedFacts::id`]), records
/// carry those instead, and a removal said by address still names this one.
#[must_use]
pub fn worker_id(worker: &dyn Worker) -> WorkerId {
    WorkerId::from_address(worker.url())
}

/// The data-parallel rank a pick that reads no record names for `worker`:
/// the rank its registration states, and the first where it states none.
#[must_use]
pub fn worker_rank(worker: &dyn Worker) -> u16 {
    u16::try_from(worker.dp_rank().unwrap_or(0)).unwrap_or(u16::MAX)
}

/// The clock of one engine's decisions over a gateway's own data, and its
/// count of the pools made. One a process, held beside the spec.
///
/// A decision's instant ([`RequestFacts::now_micros`]) and a record's sample
/// instant ([`Candidate::load_sampled_at_micros`]) are microseconds since
/// this clock's origin. The origin stands an hour before the clock was
/// made, where the host's clock reaches that far, so a report sampled
/// before the engine started keeps an instant of its own.
///
/// The count of pools is the engine's membership epoch
/// ([`PoolFacts::membership_epoch`]): it moves each time a pool's records
/// are made ([`PoolRecords::new`]). One epoch stands for every pool of the
/// engine, as a stage that keeps what it learned of the pools reads it.
///
/// [`RequestFacts::now_micros`]: crate::engine::view::RequestFacts::now_micros
#[derive(Debug)]
pub struct DecisionClock {
    origin: Instant,
    pools: AtomicU64,
}

impl DecisionClock {
    /// The clock, started now.
    #[must_use]
    pub fn new() -> Self {
        let now = Instant::now();
        let history = Duration::from_millis(u64::from(LOAD_REPORT_CLOCK_HISTORY_MS));
        Self {
            origin: now.checked_sub(history).unwrap_or(now),
            pools: AtomicU64::new(0),
        }
    }

    /// The clock whose origin is `origin`: for a host that reads a clock of
    /// its own, as a store does, so one instant reads alike on the host's
    /// clock and on its engine's.
    #[must_use]
    #[cfg_attr(
        not(feature = "in-process"),
        expect(dead_code, reason = "the engine over worker lists takes it")
    )]
    pub(crate) fn from_origin(origin: Instant) -> Self {
        Self {
            origin,
            pools: AtomicU64::new(0),
        }
    }

    /// `at` on this clock: microseconds since its origin, saturating at
    /// both ends.
    #[must_use]
    pub fn micros(&self, at: Instant) -> u64 {
        u64::try_from(at.saturating_duration_since(self.origin).as_micros()).unwrap_or(u64::MAX)
    }

    /// The membership epoch as it stands: the count of the pools made.
    #[inline]
    fn membership_epoch(&self) -> u64 {
        self.pools.load(Ordering::Relaxed)
    }

    /// One more pool on this clock: counts it and answers its number, the
    /// membership epoch until the next pool is counted. The first pool is
    /// number one: an epoch of zero says no membership.
    #[inline]
    fn next_pool(&self) -> u64 {
        self.pools.fetch_add(1, Ordering::Relaxed) + 1
    }
}

impl Default for DecisionClock {
    fn default() -> Self {
        Self::new()
    }
}

/// Whether a worker is over a load limit of its role, by its id and rank.
/// `None` where no load limit of the role judges the worker.
pub(crate) trait WorkerVerdict: std::fmt::Debug + Send + Sync {
    fn overloaded(&self, role: Role, key: (WorkerId, u16)) -> Option<bool>;
}

/// Where and when the live half of a record is read for one decision: the
/// decision's instant on the engine's clock, the load monitor's snapshot,
/// and the request's session key where a stage counts its requests. Made
/// once a decision ([`Live::at`]) and handed to each of its writes, so
/// every record of one decision is of one instant and one snapshot.
#[derive(Clone, Copy, Debug)]
pub struct Live<'a> {
    clock: &'a DecisionClock,
    verdicts: Option<&'a dyn WorkerVerdict>,
    role: Role,
    now_micros: u64,
    /// The spill gate's oldest usable rank, on this decision's clock.
    spill_cutoff: u64,
    /// Whether the engine needs spill evidence when reading an uncached row.
    needs_spill: bool,
    loads: Option<&'a Arc<LoadSnapshot>>,
    /// The name the request's session key is counted under on a worker
    /// object, where a stage of the spec reads the key's in-flight count.
    counted_key: Option<&'a str>,
    /// The engine's two words on a row ([`RowWords`]); which rows are
    /// stamped their report's age is [`Self::of_front`]'s.
    row: RowWords,
    /// Whether nobody reads the best rows of the decision's trace
    /// ([`Self::unread`]).
    unread: bool,
    /// Whether the decision's caller reads its first target and no other
    /// ([`Self::first_alone`]).
    first_alone: bool,
    /// The list's own word, where the decision is over one list
    /// ([`Self::turning`]).
    word: Option<&'a AtomicU64>,
    /// Whether the decision's records are written at rest
    /// ([`Self::rested_where`]): no worker object is read to fill one.
    rest: bool,
}

/// Two words of a decision's engine on a row, in one byte of the decision's
/// reads ([`Live`]): whether a stage of the spec reads a worker's count
/// of session keys with a request in flight, and whether a row is left
/// without the age of its report.
///
/// One byte, so a front's copies of its reads
/// ([`Live::for_side`], [`Live::rested_where`]) are no wider: a
/// separate flag cost two instructions more at each copy. The engine keeps
/// a front's byte ready (`Engine::front_rows`), so one load takes both.
#[derive(Clone, Copy, Debug)]
pub(crate) struct RowWords(u8);

impl RowWords {
    /// A stage reads the count of session keys.
    const SESSIONS: u8 = 1;
    /// No row is stamped the age of its report.
    const UNAGED: u8 = 1 << 1;

    /// The two words: a count of session keys read where `sessions`, and
    /// a row stamped the age of its report where `aged`.
    #[inline(always)]
    pub(crate) const fn said(sessions: bool, aged: bool) -> Self {
        Self((sessions as u8) | ((!aged as u8) << 1))
    }

    #[inline(always)]
    pub(crate) const fn sessions(self) -> bool {
        self.0 & Self::SESSIONS != 0
    }

    /// Whether a row is stamped the age of its report.
    #[inline(always)]
    pub(crate) const fn aged(self) -> bool {
        self.0 & Self::UNAGED == 0
    }
}

#[cfg(test)]
thread_local! {
    /// How many records the decisions of this thread wrote: a case reads
    /// it to tell a pair decided by its draws from one decided whole.
    pub(crate) static RECORDS_WRITTEN: Cell<u32> = const { Cell::new(0) };
    /// Count snapshot lookups separately from writes of cached rows.
    static REPORT_LOOKUPS: Cell<usize> = const { Cell::new(0) };
}

impl<'a> Live<'a> {
    /// These reads with each row's overload bit taken from `verdicts` for
    /// the workers of `role` they judge.
    #[must_use]
    pub(crate) fn judged_by(
        mut self,
        role: Role,
        verdicts: Option<&'a impl WorkerVerdict>,
    ) -> Self {
        self.role = role;
        self.verdicts = verdicts.map(|v| v as &dyn WorkerVerdict);
        self
    }

    /// The reads of one decision at `now` on `clock`, under `engine`'s
    /// spec: reports from `loads`, the load snapshot as the caller holds it
    /// for the decision, and `session_key`, the name the request's session
    /// key is counted under on a worker object, where it has one
    /// ([`SessionCountedUnder::name`](super::view::SessionCountedUnder::name)).
    ///
    /// Each of a worker object's two session counts is read only where a
    /// stage of the spec reads it ([`Engine::needs`]): the key's requests
    /// in flight ([`Candidate::session_in_flight`]), where the request
    /// carries a key, and the keys with a request in flight
    /// ([`Candidate::active_sessions`]). A count not read is zero.
    #[must_use]
    pub fn at(
        engine: &Engine,
        clock: &'a DecisionClock,
        now: Instant,
        loads: Option<&'a Arc<LoadSnapshot>>,
        session_key: Option<&'a str>,
    ) -> Self {
        let row = RowWords::said(engine.needs().active_sessions, true);
        Self::made(engine, clock, now, loads, session_key, row)
    }

    /// [`Self::at`] with `row`, the engine's two words on a row: the one
    /// body of [`Self::at`] and of [`Self::of_front`].
    #[inline(always)]
    fn made(
        engine: &Engine,
        clock: &'a DecisionClock,
        now: Instant,
        loads: Option<&'a Arc<LoadSnapshot>>,
        session_key: Option<&'a str>,
        row: RowWords,
    ) -> Self {
        let needs = engine.needs();
        debug_assert_eq!(
            row.sessions(),
            needs.active_sessions,
            "the words on a row follow the engine's needs"
        );
        Self {
            clock,
            verdicts: None,
            role: Role::Single,
            now_micros: clock.micros(now),
            spill_cutoff: clock.micros(now).saturating_sub(
                engine
                    .max_report_age_ms
                    .unwrap_or(SPILL_MAX_AGE_MS)
                    .min(SPILL_MAX_AGE_MS)
                    * 1000,
            ),
            needs_spill: needs.affinity,
            loads,
            counted_key: session_key.filter(|_| needs.session_in_flight),
            row,
            unread: false,
            first_alone: false,
            word: None,
            rest: false,
        }
    }

    /// [`Self::at`] for a decision an in-process front makes itself, over
    /// rows shown to the spec's stages alone. A row's report age is stamped
    /// only where one of them may read it ([`Engine::reads_report_age`]): a
    /// plugin's view shows the age, and a host's own stage reads its whole
    /// row. Under the stock stages alone, no row taken from a list's
    /// reported rows is stamped: they read the sample's instant
    /// ([`Candidate::load_sampled_at_micros`]) beside the decision's
    /// ([`Self::now_micros`]). A record looked up alone is stamped under
    /// every decision ([`Self::report_and_age`]), and so is every row under
    /// [`Self::at`]. The stamp cost 16 instructions a row of every list
    /// written under a snapshot.
    #[must_use]
    pub(crate) fn of_front(
        engine: &Engine,
        clock: &'a DecisionClock,
        now: Instant,
        loads: Option<&'a Arc<LoadSnapshot>>,
        session_key: Option<&'a str>,
    ) -> Self {
        Self::made(engine, clock, now, loads, session_key, engine.front_rows())
    }

    /// A role limit can cross without a change to a worker's published state.
    fn can_rest(&self, stands: impl FnOnce() -> bool) -> bool {
        self.verdicts.is_none() && stands()
    }

    /// These reads with every record of the decision written at rest: the
    /// row is copied and written ready with no other health bit, as the
    /// object would say, its counts left as copied, and no worker object is
    /// read to fill it. A pair or encode request can reuse these records
    /// only without role verdicts and when both conditions hold.
    /// - `stands`: no stage the decision runs reads a count only a worker
    ///   object holds, by its binding's word ([`Engine::rows_stand_under`]);
    /// - `stand`, asked of the process's word of published states
    ///   ([`published_word`]), says every list of the decision stands under
    ///   it ([`PoolRecords::stands`]) and its host states no veto beside the
    ///   rows. An encode request's caller also says no for a request its
    ///   pass may spread: the spread reads each encoder's count under every
    ///   profile.
    ///
    /// The word is read here, before any list asks its workers under it and
    /// before any record is written. Every list must stand because the
    /// engine's rule for an emptied pool picks by the in-flight count, also
    /// of rows with no veto; it steers only where a row carries a veto or
    /// its host masks one, and then no record is written at rest.
    #[must_use]
    pub(crate) fn rested_where(self, stands: bool, stand: impl FnOnce(u64) -> bool) -> Self {
        Self {
            rest: stands && self.can_rest(|| stand(published_word())),
            ..self
        }
    }

    /// Whether the decision's records are written at rest
    /// ([`Self::rested_where`]).
    pub(crate) const fn rests(&self) -> bool {
        self.rest
    }

    /// Whether a list the decision writes after a call of its host is
    /// written by these reads as they are, where `word` is the process's
    /// word as [`Self::rested_where`] read it: yes where they are not at
    /// rest (no load), or where the word has not moved. Otherwise a veto
    /// published during the host's call is read ([`Self::read_whole`]).
    #[must_use]
    pub(crate) fn stands_still(&self, word: u64) -> bool {
        !self.rest || published_word() == word
    }

    /// These reads with every record read from its worker object: for a
    /// list written behind a call of its host inside which a published
    /// state moved ([`Self::stands_still`]).
    #[must_use]
    pub(crate) fn read_whole(self) -> Self {
        Self {
            rest: false,
            ..self
        }
    }

    /// These reads for a decision over the one list whose own word is
    /// `word`, the word a pick over the list alone counts its turns in: the
    /// pool's facts made by them lend it ([`PoolFacts::word`]), so a picker
    /// that takes turns counts a draw's turn in it too. A pair's decision
    /// reads two lists by one value of these, the decodes' under their
    /// side's own name ([`Self::for_side`]), and lends none.
    #[must_use]
    pub(crate) fn turning(self, word: &'a AtomicU64) -> Self {
        Self {
            word: Some(word),
            ..self
        }
    }

    /// These reads for a decision whose caller reads its first target and
    /// no other, where `first_alone`: the engine's own call on its first
    /// ask, of a request that states no rule of its route, where nobody
    /// reads the decision's best rows ([`Self::unread`]) and the spec
    /// names no shadow. The front that runs the decision states the word
    /// to the engine's scratch ([`Scratch::first_alone`]), which the
    /// borrow of the thread's buffers hands it cleared.
    #[must_use]
    pub(crate) fn first_alone(self, first_alone: bool) -> Self {
        Self {
            first_alone,
            ..self
        }
    }

    /// These reads for a decision nobody reads the best rows of, where
    /// `unread`: one kept behind a placement, which hands out no trace,
    /// under a spec none of whose stages takes its issue and that
    /// keeps no sample. The front that runs the decision states the word
    /// to the engine's scratch ([`Scratch::unread`]), and no pass over the
    /// decision's scores runs for the best rows of its trace. A single
    /// request's borrow of the thread's buffers hands the scratch out with
    /// the word cleared. A pair's buffers keep the word of their last
    /// decision, so a pair's front states it at every decision.
    #[must_use]
    pub(crate) fn unread(self, unread: bool) -> Self {
        Self { unread, ..self }
    }

    /// Whether nobody reads the best rows of the decision's trace
    /// ([`Self::unread`]).
    pub(crate) const fn is_unread(&self) -> bool {
        self.unread
    }

    /// These reads with the request's key counted under `session_key`: for
    /// a pair's decode records, as each side keeps its own session and so
    /// its own name. The caller names a key only under a spec that reads
    /// the count, as [`Self::at`] does. `role` is the side's, whatever role
    /// its workers registered with.
    #[must_use]
    pub(crate) fn for_side(self, role: Role, session_key: Option<&'a str>) -> Self {
        Self {
            role,
            counted_key: session_key,
            ..self
        }
    }

    /// The decision's instant on the engine's clock: what the request's
    /// facts carry ([`RequestFacts::now_micros`]).
    ///
    /// [`RequestFacts::now_micros`]: crate::engine::view::RequestFacts::now_micros
    #[must_use]
    pub fn now_micros(&self) -> u64 {
        self.now_micros
    }

    /// Writes the live half of `worker`'s record into `row`, whose fixed
    /// half stands, and says whether the worker carries a report: what the
    /// object says ([`Self::object_as`], `REST` as there), the report by one
    /// look-up of its address ([`scoring_report`]), and its age at the
    /// decision ([`Self::stamp`]). For a record written alone, where its
    /// list holds no rows of the decision's snapshot ([`Reported`]); a
    /// record read from its worker's state is [`Self::write_counted`]'s.
    /// Out of line, so a caller's frame holds only what its own rows need.
    #[inline(never)]
    fn write<const REST: bool>(&self, worker: &Arc<dyn Worker>, row: &mut Candidate) -> bool {
        self.object_as::<REST>(None, worker.as_ref(), row);
        self.report_and_age(worker, row, self.needs_spill)
    }

    /// [`Self::write`] for a record not at rest whose list stands: with
    /// `state`, the worker's own, and no read of the object's routing
    /// state ([`Self::object_as`]). Out of line, as [`Self::write`] is.
    #[inline(never)]
    fn write_counted(
        &self,
        state: &WorkerRuntime,
        worker: &Arc<dyn Worker>,
        row: &mut Candidate,
    ) -> bool {
        self.object_as::<false>(Some(state), worker.as_ref(), row);
        self.report_and_age(worker, row, self.needs_spill)
    }

    /// The report half of a record written alone, and whether the worker
    /// carries one: one look-up of its address ([`scoring_report`]) and the
    /// report's age ([`Self::stamp`]). Stamped under every decision, with
    /// no question of [`Self::stamps`]: a record is looked up alone under a
    /// snapshot only until one decision converts its list's reports, and
    /// the question cost two or three instructions a record.
    #[inline(always)]
    fn report_and_age(
        &self,
        worker: &Arc<dyn Worker>,
        row: &mut Candidate,
        needs_spill: bool,
    ) -> bool {
        let reported = self
            .loads
            .and_then(|loads| scoring_report(loads, worker, needs_spill))
            .is_some_and(|sample| report_into(sample, self, row, None));
        self.stamp(row);
        reported
    }

    /// Writes what `worker`'s object says into `row`: one read of the
    /// object for its status, circuit breaker, overload and liveness vetoes
    /// and in-flight count, and the two session counts where a stage of the
    /// spec reads them. A worker whose breaker refuses execution also
    /// carries the stalled bit, as a veto that holds: no rule lifts it.
    /// Read at every decision and kept nowhere. Two cases read less:
    /// - `REST`, the decision's records at rest ([`Self::rested_where`]):
    ///   nothing is read. A whole write asks `REST` once a list; one record
    ///   asks once a record ([`Singly::write`]), or once a decision where
    ///   its caller holds the answer ([`Singly::write_as`]).
    /// - `state`, the worker's own, where its list stands
    ///   ([`PoolRecords::counted`]): the object is not read. Health and
    ///   in-flight count are [`state_stated`]'s, and the session counts are
    ///   `state`'s. A whole write hands `state` for every row or for none.
    #[inline(always)]
    fn object_as<const REST: bool>(
        &self,
        state: Option<&WorkerRuntime>,
        worker: &dyn Worker,
        row: &mut Candidate,
    ) {
        #[cfg(test)]
        RECORDS_WRITTEN.with(|written| written.set(written.get() + 1));
        if REST {
            row.health = Health {
                healthy: true,
                ..Health::default()
            };
            return;
        }
        (row.health, row.in_flight) = match state {
            Some(state) => state_stated(state),
            None => object_stated(worker),
        };
        if let Some(overloaded) = self
            .verdicts
            .and_then(|v| v.overloaded(self.role, (row.id, row.dp_rank)))
        {
            row.health.overloaded = overloaded;
        }
        if let Some(key) = self.counted_key {
            let in_flight = match state {
                Some(state) => state.routing_key_inflight(key),
                None => worker.routing_key_inflight(key),
            };
            row.session_in_flight = u16::try_from(in_flight).unwrap_or(u16::MAX);
        }
        if self.row.sessions() {
            let keys = match state {
                Some(state) => state.routing_key_load(),
                None => worker.routing_key_load(),
            };
            row.active_sessions = u16::try_from(keys).unwrap_or(u16::MAX);
        }
    }

    /// Read only the suffix the worker prepared for the still-fresh ranks.
    /// If the clock moves back, start from the original reported sample.
    fn project(&self, row: &mut Candidate, original: SpillSample, history: &QueueHistory) {
        let queue_at = self.clock.micros(history.oldest());
        row.spill = if queue_at >= self.spill_cutoff {
            original
        } else {
            let cutoff = self.clock.origin + Duration::from_micros(self.spill_cutoff);
            history
                .after(cutoff)
                .map_or_else(SpillSample::unavailable, |queue| {
                    let mut subset =
                        SpillSample::partial(original.local, queue, SpillSource::FreshSubset);
                    // No discount applies to a subset. Its waiting count is
                    // already in the total, leaving room for the age window.
                    subset.waiting = (self.now_micros - self.spill_cutoff) as u32;
                    subset
                })
        };
    }

    /// Whether a stage of the spec reads either session count, the request
    /// key's or the keys in flight ([`Self::object_as`]). Asked once a list
    /// by a write handed every worker's own state ([`Self::states_over`]).
    #[inline(always)]
    const fn counts_sessions(&self) -> bool {
        self.counted_key.is_some() || self.row.sessions()
    }

    /// [`Self::object_as`] with `state`, the worker's own, for a decision
    /// that reads no session count ([`Self::counts_sessions`]):
    /// [`state_stated`] alone, with no worker object named.
    #[inline(always)]
    fn state_as(state: &WorkerRuntime, row: &mut Candidate) {
        #[cfg(test)]
        RECORDS_WRITTEN.with(|written| written.set(written.get() + 1));
        (row.health, row.in_flight) = state_stated(state);
    }

    /// What every worker's own state says, written over the rows of a list
    /// that stand ([`PoolRecords::write_over`]), and each report's age
    /// where `AGED` (the rows carry reports and the decision stamps their
    /// age, asked once a list by [`PoolRecords::reported_over`]). `states`
    /// are the list's, one a worker ([`PoolRecords::counted`]).
    ///
    /// Whether a stage reads a session count is asked once, ahead of the
    /// rows ([`Self::counts_sessions`]): where one does, each row is
    /// written by [`Self::object_as`], with its worker named; where none
    /// does, rows and states are walked alone, with no worker named. Asking
    /// per row, with each worker named, cost 133 instructions more over a
    /// list of 8 rows that carry a report and 1,085 over 64.
    #[inline(always)]
    fn states_over<const AGED: bool>(
        &self,
        rows: &mut [Candidate],
        workers: &[Arc<dyn Worker>],
        states: &[Arc<WorkerRuntime>],
    ) {
        if self.counts_sessions() || self.verdicts.is_some() {
            for ((row, worker), state) in rows.iter_mut().zip(workers).zip(states) {
                self.object_as::<false>(Some(state.as_ref()), worker.as_ref(), row);
                if AGED {
                    self.stamp(row);
                }
            }
        } else {
            for (row, state) in rows.iter_mut().zip(states) {
                Self::state_as(state.as_ref(), row);
                if AGED {
                    self.stamp(row);
                }
            }
        }
    }

    /// Whether the decision stamps a row its report's age
    /// ([`Self::of_front`] says where it does not).
    #[inline(always)]
    const fn stamps(&self) -> bool {
        self.row.aged()
    }

    /// Writes `row`'s report age ([`Self::stamp`]) where the decision
    /// stamps one ([`Self::stamps`]), asked once a record: for a record
    /// copied from the list's rows of its snapshot by a draw or by
    /// [`PoolRecords::read`] ([`Singly::write_as`]).
    #[inline]
    fn age(&self, row: &mut Candidate) {
        if self.stamps() {
            self.stamp(row);
        }
    }

    /// Attach a snapshot report to a hand-built [`Candidate`].
    /// Scoring reads the final local count independently.
    /// Call once per decision using the scoring engine, its clock and the
    /// decision instant. Repeat for another engine with a different age
    /// limit. A subset prepared for another window cannot supply pressure.
    /// Missing and withdrawn reports clear any earlier report.
    ///
    /// Unlike assigning [`crate::load::load_row`] alone, this uses the
    /// monitor's rank coverage, local baseline and prepared queue history.
    /// Other scorers still read the measured waiting token count.
    pub fn set_load_report(&self, row: &mut Candidate, worker: &Arc<dyn Worker>) {
        // A host can hand this row to an affinity stage outside this engine.
        if !self.report_and_age(worker, row, true) {
            row.load = None;
            row.load_sampled_at_micros = 0;
            row.spill = SpillSample::unavailable();
        }
    }

    /// Writes the age of `row`'s report, where it carries one: the
    /// decision's instant less the sample's, both on the engine's clock
    /// ([`RequestFacts::now_micros`], [`Candidate::load_sampled_at_micros`]),
    /// in milliseconds, saturating at zero and at `u32::MAX`; never wrapping.
    ///
    /// [`RequestFacts::now_micros`]: crate::engine::view::RequestFacts::now_micros
    #[inline]
    fn stamp(&self, row: &mut Candidate) {
        if let Some(load) = &mut row.load {
            let micros = self.now_micros.saturating_sub(row.load_sampled_at_micros);
            load.report_age_ms = u32::try_from(micros / 1_000).unwrap_or(u32::MAX);
        }
    }
}

/// What a worker's own `state` says of its health and of its requests in
/// flight, where the worker published that it is available
/// ([`PoolRecords::counted`]): ready with no other bit, as the object of
/// such a worker answers, and one load of the state, which is where the
/// object reads its count ([`Live::object_as`]).
#[inline(always)]
fn state_stated(state: &WorkerRuntime) -> (Health, u32) {
    let ready = Health {
        healthy: true,
        ..Health::default()
    };
    (ready, u32::try_from(state.load()).unwrap_or(u32::MAX))
}

/// What `worker`'s object says of its health and of its requests in
/// flight: one read of the object for its status, its circuit breaker and
/// its overload and liveness vetoes, as a decision's record states them
/// ([`Live::object_as`]). A reader of the rows that makes no decision asks
/// it too, so both read one object alike.
#[inline(always)]
pub(crate) fn object_stated(worker: &dyn Worker) -> (Health, u32) {
    let state = worker.routing_state();
    let held = !state.can_execute;
    let health = Health {
        healthy: state.healthy,
        breaker_open: held,
        stalled: state.stalled || held,
        // Asked of a worker that is not ready alone: a ready one is
        // not being drained.
        draining: !state.healthy && worker.status() == WorkerStatus::Draining,
        overloaded: state.overloaded,
    };
    (health, u32::try_from(state.load).unwrap_or(u32::MAX))
}

type ScoringReport<'a> = (&'a WorkerLoadResponse, Instant, Option<LivePressure<'a>>);

/// One identity-checked lookup supplies the load row and its named values.
#[inline]
fn scoring_report<'a>(
    loads: &'a LoadSnapshot,
    worker: &Arc<dyn Worker>,
    needs_spill: bool,
) -> Option<ScoringReport<'a>> {
    #[cfg(test)]
    REPORT_LOOKUPS.set(REPORT_LOOKUPS.get() + 1);
    let (report, at, pressure) = loads.scoring_report_for(worker)?;
    Some((report, at, pressure.filter(|_| needs_spill)))
}

/// Only live reports from this worker contribute to spill. Expected wait
/// can still use a retained report after a failed poll.
#[inline]
fn report_into(
    (report, sampled_at, pressure): ScoringReport<'_>,
    live: &Live<'_>,
    row: &mut Candidate,
    head: Option<&mut Option<u32>>,
) -> bool {
    if report.loads.is_empty() {
        return false;
    }
    let (load, oldest, exact) = sampled_row(report, row.role, sampled_at, SignalSource::Poll);
    row.load = Some(load);
    row.load_sampled_at_micros = live.clock.micros(oldest);
    let Some(pressure) = pressure else {
        row.spill = SpillSample::unavailable();
        return true;
    };
    let local = pressure
        .local_at_sample
        .and_then(|n| u32::try_from(n).ok())
        .unwrap_or(u32::MAX);
    row.spill = if let Some(rollup) = pressure.queue.filter(|q| q.is_rollup()) {
        SpillSample::partial(local, rollup.full(), SpillSource::Partial)
    } else if exact {
        SpillSample {
            local,
            source: if report.lists_every_rank() {
                SpillSource::LoadRow
            } else {
                SpillSource::PartialRow
            },
            ..Default::default()
        }
    } else {
        rank_sample(report, local)
    };
    if let Some(history) = pressure.queue.filter(|q| q.is_staggered()) {
        if let Some(head) = head {
            row.spill
                .link(head.replace(row.position), pressure.position);
        } else {
            live.project(row, row.spill, history);
        }
    }
    true
}

impl SpillSample {
    /// Only cached rows carry links. The snapshot provides the queue
    /// and local baseline together, so these fields can hold both positions.
    fn link(&mut self, previous: Option<u32>, position: usize) {
        self.source = match self.source {
            SpillSource::LoadRow => SpillSource::HistoryRow,
            SpillSource::PartialRow => SpillSource::PartialHistoryRow,
            _ => SpillSource::History,
        };
        // Every previous position is strictly smaller than this row's.
        self.local = previous.unwrap_or(u32::MAX);
        self.tokens = position as u64;
    }

    /// An empty or retained sample supplies no spill pressure.
    fn unavailable() -> Self {
        Self {
            source: SpillSource::Unavailable,
            ..Self::default()
        }
    }

    /// A gateway rollup or a fresh subset is a lower bound and never
    /// receives a discount. The worker already grouped its queue units.
    fn partial(local: u32, queue: QueueWork, source: SpillSource) -> Self {
        Self {
            local,
            source,
            running: u32::try_from(queue.requests).unwrap_or(u32::MAX),
            waiting: 0,
            tokens: Self::queued_tokens(queue),
        }
    }

    fn queued_tokens(queue: QueueWork) -> u64 {
        use crate::stages::DEFAULT_MEAN_PREFILL_TOKENS;
        queue.measured.saturating_add(
            queue
                .unpriced
                .saturating_mul(u64::from(DEFAULT_MEAN_PREFILL_TOKENS)),
        )
    }
}

/// A single engine's ranks share a single queue estimate. Negative
/// counters on one rank cannot cancel positive counts on another.
fn rank_sample(report: &WorkerLoadResponse, local: u32) -> SpillSample {
    use crate::stages::DEFAULT_MEAN_PREFILL_TOKENS;
    let mut running = 0u32;
    let mut waiting = 0u64;
    let mut tokens = 0u64;
    let complete = report.lists_every_rank();
    for rank in &report.loads {
        running = running.saturating_add(rank.num_running_reqs.max(0).cast_unsigned());
        waiting += u64::from(rank.num_waiting_reqs.max(0).cast_unsigned());
        tokens += u64::from(rank.num_waiting_uncached_tokens.max(0).cast_unsigned());
    }
    if tokens == 0 {
        tokens = waiting.saturating_mul(u64::from(DEFAULT_MEAN_PREFILL_TOKENS));
    }
    SpillSample {
        source: if complete {
            SpillSource::Complete
        } else {
            SpillSource::Partial
        },
        running,
        waiting: u32::try_from(waiting).unwrap_or(u32::MAX),
        tokens,
        local,
    }
}

/// A worker's role as its record states it, by its registration: one
/// reading for a list's record and for the report a stage is told.
pub(crate) fn stated_role(spec: &WorkerSpec) -> Role {
    Role::from(spec.worker_type)
}

/// A worker's rank as its record states it, by its registration, and the
/// first where it states none: one reading for a list's record and for the
/// report a stage is told.
pub(crate) fn stated_rank(spec: &WorkerSpec) -> u16 {
    u16::try_from(spec.dp_rank.unwrap_or(0)).unwrap_or(u16::MAX)
}

/// How many ranks a worker object stands for, by its registration: the
/// width it states where it registers no rank, and one where it registers
/// a rank or states no width. One reading for a list's cells and for the
/// report a stage is told ([`whole`]).
pub(super) fn stated_ranks(spec: &WorkerSpec) -> usize {
    match (spec.dp_rank, spec.dp_size) {
        (None, Some(width)) => width.max(1),
        _ => 1,
    }
}

/// Records, admission and stages share the row at rest and its oldest
/// rank's sample on `clock`. Only a decision fills in the row's age.
#[inline]
pub(super) fn stated_report(
    report: &WorkerLoadResponse,
    sampled_at: Instant,
    role: Role,
    clock: &DecisionClock,
) -> (LoadRow, u64) {
    let (row, oldest, _) = sampled_row(report, role, sampled_at, SignalSource::Poll);
    (row, clock.micros(oldest))
}

/// Writes a report's named values into the row of `cells` at `position`,
/// and says whether the report is the whole of its worker object
/// ([`whole`]); of any other report nothing is written. The values come
/// from the crate's one conversion ([`signal_values`]) under `columns`, the
/// spec's, in the signal's own unit and in range ([`SignalColumn::write`]),
/// each sample instant on `clock`. `ranks` is how many ranks the object
/// stands for ([`stated_ranks`]), asked only of a report of several rows.
/// One reading for a list's cells and for the report a stage is told.
fn write_signals(
    report: &WorkerLoadResponse,
    sampled_at: Instant,
    ranks: impl FnOnce() -> usize,
    columns: &[SignalColumn],
    clock: &DecisionClock,
    position: u32,
    cells: &mut SignalCells,
) -> bool {
    if !whole(report, ranks) {
        return false;
    }
    signal_values(report, columns, sampled_at, |column, unit, value, at| {
        column.write(cells, position, unit, value, clock.micros(at));
    });
    true
}

/// A report's named values as a stage is told them
/// ([`Signal::Load`](crate::tracking::lease::Signal)): one cell a column
/// of `columns`, as a list's cells state the report ([`write_signals`]),
/// and none for a report that is not the whole of its worker object,
/// which stands for `ranks` ranks ([`stated_ranks`]). They stand in
/// `cells`, which the caller keeps from one report to the next: behind the
/// call it holds this report's values and no other's, and its room is
/// kept.
pub(super) fn stated_signals<'c>(
    report: &WorkerLoadResponse,
    sampled_at: Instant,
    ranks: usize,
    columns: &[SignalColumn],
    clock: &DecisionClock,
    cells: &'c mut SignalCells,
) -> ReportSignals<'c> {
    cells.blank(1, columns.len());
    if !write_signals(report, sampled_at, || ranks, columns, clock, 0, cells) {
        return ReportSignals::NONE;
    }
    ReportSignals::new(cells.row(0).unwrap_or_default())
}

/// The records of one list with each worker's report of one load snapshot
/// written: the half of a record that stands as long as the snapshot does.
///
/// A list keeps one snapshot's rows (`PoolRecords::reported`), made by
/// [`PoolRecords::convert`]. The rows are read only by a decision that
/// holds that snapshot and that list ([`Self::is_of`]), are replaced whole,
/// never changed, and die with their list. They hold nothing a worker
/// object says and no report age: those are a decision's to write
/// ([`Live::object_as`], [`Live::age`]).
#[derive(Debug)]
struct Reported {
    /// Last staggered row in this list. Earlier positions are linked in
    /// the cached rows themselves. No second per-worker table is built.
    last_staggered: Option<u32>,
    /// The snapshot the reports were read from, named and not held. The
    /// name keeps the snapshot's place in memory from any later snapshot,
    /// so the rows are never taken for another snapshot's.
    snapshot: Weak<LoadSnapshot>,
    /// The instant of the decision that converted the rows, on the
    /// engine's clock. A decision that began no later holds a snapshot no
    /// newer than theirs, and leaves them in place.
    since_micros: u64,
    /// Each worker's record by position: its fixed half and, where the
    /// snapshot holds one, its report with the sample's instant on the
    /// engine's clock. No report age and no value a worker object says.
    rows: Box<[Candidate]>,
    /// Whether every worker carries a report ([`PoolFacts::reported`]).
    all: bool,
    /// The list's signal cells from the snapshot's reports
    /// ([`PoolRecords::write_cells`]): one cell a worker a signal the spec
    /// declares, by position. Empty under a spec none of whose stages reads
    /// a signal.
    cells: SignalCells,
    /// The number these rows are known by ([`serial`]): what a thread's
    /// rows name them by where they were copied from them ([`Standing`]).
    serial: NonZeroU64,
}

impl Reported {
    /// The caller matched the snapshot with [`Self::is_of`]. Its positions
    /// still refer to the same workers, even if a newer snapshot has evicted
    /// a worker or reused a URL. A draw reads only its own queue.
    fn project_one(&self, live: &Live<'_>, row: &mut Candidate) -> Option<u32> {
        let mut original = self.rows[row.position as usize].spill;
        match original.source {
            SpillSource::HistoryRow | SpillSource::PartialHistoryRow | SpillSource::History => {}
            _ => return None,
        }
        let previous = (original.local != u32::MAX).then_some(original.local);
        let Some((queue, local, complete)) = live
            .loads
            .and_then(|loads| loads.queue_at(original.tokens as usize))
        else {
            row.spill = SpillSample::unavailable();
            return previous;
        };
        original.local = local
            .and_then(|count| u32::try_from(count).ok())
            .unwrap_or(u32::MAX);
        original.source = match original.source {
            SpillSource::HistoryRow => SpillSource::LoadRow,
            SpillSource::PartialHistoryRow => SpillSource::PartialRow,
            _ if complete => SpillSource::Complete,
            _ => SpillSource::Partial,
        };
        original.tokens = if matches!(
            original.source,
            SpillSource::LoadRow | SpillSource::PartialRow
        ) {
            0
        } else {
            SpillSample::queued_tokens(queue.full())
        };
        live.project(row, original, queue);
        previous
    }

    /// Whether the rows are those of `loads`.
    #[inline]
    fn is_of(&self, loads: &Arc<LoadSnapshot>) -> bool {
        ptr::eq(self.snapshot.as_ptr(), Arc::as_ptr(loads))
    }

    /// Whether a decision that began at `now_micros` leaves the rows in
    /// place: it began no later than the decision that converted them, so
    /// it holds a snapshot no newer than theirs.
    #[inline]
    fn outlasts(&self, now_micros: u64) -> bool {
        now_micros <= self.since_micros
    }
}

/// One cut of a list: the rows that carry every label selector of one
/// mask a binding of the records' spec holds its workers to.
#[derive(Debug)]
struct Cut {
    mask: u64,
    /// The positions of the rows that carry the mask, ascending
    /// ([`PoolRecords::carrying_among`]).
    places: Box<[u32]>,
    /// The rotation key of the set of those rows ([`RoundRobin::set_key`]),
    /// made with the cut ([`PoolRecords::cut_at`]).
    key: u64,
}

/// The rows a list holds, as one decision read the slot: held for the
/// decision through the calling thread's own protection, with no lock and
/// no write another thread reads.
type Held = Guard<Option<Arc<Reported>>>;

/// One list of a gateway's worker objects as the engine reads it: what is
/// built once a membership, and the list's reports as one load snapshot
/// holds them.
///
/// It holds each record's fixed half, the pool's engines and its number,
/// and no worker object or value one says. Health and in-flight counts are
/// read at each decision ([`Live`]): on the object, or, by a write or a
/// draw over a list that keeps its workers' states and whose every worker
/// published that it is available (`Self::counted`), as ready and one load
/// of the worker's own state; a decision at rest reads neither
/// (`Live::rested_where`). A load report comes from the decision's
/// snapshot, converted once a snapshot for the list (`Self::convert`) and
/// read by later decisions that hold the same snapshot.
///
/// Made from one list and good for it alone: a membership change publishes
/// a new list, which takes new records.
#[derive(Debug)]
pub struct PoolRecords {
    /// Each worker's record with its fixed fields written and every live
    /// field at rest, by position.
    fixed: Box<[Candidate]>,
    /// Whether every worker of the list is a regular one.
    regular: bool,
    /// The whole spec decides what to cache, independent of the profile
    /// that first converts the snapshot.
    needs_spill: bool,
    /// Each worker's id, by position.
    ids: Box<[WorkerId]>,
    /// What each worker states for a request's hard demands, by position
    /// ([`FixedFacts::demands`]), and none where no worker of the list
    /// states one: such a list allocates no column.
    demand_facts: Option<Box<[DemandFacts]>>,
    /// What every worker of the list states at the least for hard demands
    /// ([`LeastStated`]), folded from the rows and the column above: a
    /// demand it meets is met by every worker, and no row is judged for it
    /// ([`Self::all_meet`]).
    least: LeastStated,
    /// The list's kinds of worker by what each states for hard demands
    /// ([`Kinds`]), each with the rotation key of its rows' set
    /// ([`Self::key_at`]): a demand a worker fails is judged once a kind,
    /// and the meeting kinds' places kept with no row judged
    /// ([`Self::meeting`]). None for a list of one kind, which the entry
    /// above judges, or of more kinds than a judgement's word holds.
    kinds: Option<Kinds>,
    /// Each id with its worker's position ([`Self::place_of`]).
    places: Places,
    /// The list's cut for each mask of label selectors a binding of the
    /// spec holds its workers to ([`Cut`]), in the spec's mask order. Empty
    /// under a spec with no binding to labels.
    carrying: Box<[Cut]>,
    /// The positions of the pool's rows engine after engine, and each
    /// engine's end among them ([`Engines::new`]). Both empty where no
    /// engine of the pool holds several rows.
    engine_rows: Box<[u32]>,
    engine_ends: Box<[u32]>,
    /// The pool's number among the engine's pools ([`Engines::pool`]).
    number: u32,
    /// The generation of the spec the records were read under: its lists
    /// name the engine kinds and the labels.
    generation: u64,
    /// The signals that spec declares, in column order, where a stage of it
    /// reads one: what the signal cells are made under
    /// ([`Self::write_cells`]). None otherwise, and a conversion makes no
    /// cells.
    signals: Arc<[SignalColumn]>,
    /// The list's rows with one snapshot's reports ([`Reported`]); none
    /// before a decision converted them. Read by one load through the
    /// calling thread's own protection: no lock, and no write another
    /// thread reads. Written by [`Self::convert`] alone.
    reported: ArcSwapOption<Reported>,
    /// The claim to convert the list's reports, with what its draws paid
    /// toward it ([`LookUps`]), taken by the one decision that converts or
    /// counts ([`Self::convert`]).
    converting: Mutex<LookUps>,
    /// How many times the list's reports were converted: once a snapshot
    /// a decision wrote every record under, or the list's draws paid for.
    conversions: AtomicU64,
    /// The number the list's fixed rows are known by ([`serial`]).
    serial: NonZeroU64,
    /// The process's word of published routing states the list's workers
    /// were last asked under, shifted left by one, and in the low bit
    /// whether every one of them said available ([`Self::stands`]). Zero
    /// before the first question: the word starts at one. A word of two
    /// to the 63rd or more equals no kept value: every decision asks.
    standing: AtomicU64,
    /// The claim to ask the list's workers ([`Self::ask`]): taken by one
    /// compare and exchange and never waited for, as the conversion's is.
    asking: Mutex<()>,
    /// The process's word of published routing states under which the
    /// pass of a pick ahead of a whole decision last kept nobody of the
    /// list, shifted left by eight, and in the low eight bits how many
    /// such picks may still leave their pass out under that word
    /// ([`Self::lost_under`], [`Self::lose`]). Zero from the list's
    /// build: the word starts at one. A word of two to the 56th or more
    /// equals no kept value: every such pick runs its pass.
    #[cfg(feature = "in-process")]
    lost: AtomicU64,
    /// The instant on the decision clock, in microseconds, before which no
    /// pair with this list as its prefills is asked by its draws
    /// ([`Self::pair_drawn_now`]). Zero from the build.
    ///
    /// One writer: a pair's draws that give up behind a place its host's
    /// admission refused ([`Self::decide_pair_drawn`]), storing the
    /// request's instant plus the window, saturating. One reader:
    /// [`Self::pair_drawn_now`], behind its other tests. So a host that
    /// refuses a place pays the draws' wasted road once a window, and a
    /// decision that is told no, or that draws, writes nothing here.
    ///
    /// The instant is the host's own, as the request carries it
    /// ([`RequestFacts::now_micros`](crate::engine::view::RequestFacts::now_micros)).
    /// Two limits follow, each of speed alone. Under a host that hands
    /// one instant to every decision a window never ends. A decision
    /// stamped long before it is decided may write a window already past.
    no_draw_before: AtomicU64,
    /// The key of the list's rows in their order, as a rotation keys the
    /// rows a pass kept: made once, here, and said to the engine's scratch
    /// with the rows a decision wrote whole ([`Self::say_whole`]).
    whole_key: u64,
    /// Each worker's own state, by position, as its object handed it when
    /// the list was made ([`Worker::runtime_state`]): a handle, and no
    /// value read of it. A worker's state is not swapped once the worker
    /// can take a request, so a handle taken here is that worker's for as
    /// long as the list holds it ([`Self::counted`]).
    ///
    /// Empty where a worker of the list is not of the worker crate's own
    /// type or keeps no state. That type reads its count of requests in
    /// flight on the state it hands. What an object of a host's own type
    /// says of its count is that object's to say, so such a list is read
    /// object by object. The object itself says its type: a host's type
    /// around a worker of the crate's is the host's own here, whatever its
    /// [`Worker::as_any`] answers.
    states: Box<[Arc<WorkerRuntime>]>,
}

impl PoolRecords {
    /// The records of `workers` under `spec`, on `clock`, whose count of
    /// pools this moves, with nothing said of a worker beside its object
    /// ([`Self::with_fixed_facts`]). Called once a list; it reads each
    /// worker's registration and none of its live state.
    #[must_use]
    pub fn new(workers: &[Arc<dyn Worker>], spec: &AppliedSpec, clock: &DecisionClock) -> Self {
        Self::with_fixed_facts(workers, spec, clock, |_| FixedFacts::default())
    }

    /// [`Self::new`], with what the program says of each worker beside its
    /// object ([`FixedFacts`]): `facts_of` is asked once a worker, here
    /// alone. Whether a worker takes images and the id its program states
    /// (in place of [`worker_id`]) go into its record; what it states for
    /// hard demands goes into a column beside the records
    /// ([`Self::meeting`]), made by the first worker that states one.
    #[must_use]
    pub fn with_fixed_facts(
        workers: &[Arc<dyn Worker>],
        spec: &AppliedSpec,
        clock: &DecisionClock,
        mut facts_of: impl FnMut(&Arc<dyn Worker>) -> FixedFacts,
    ) -> Self {
        let lists = spec.lists();
        let mut demand_facts: Option<Box<[DemandFacts]>> = None;
        let mut fixed: Box<[Candidate]> = workers
            .iter()
            .zip(0u32..)
            .map(|(worker, position)| {
                let spec = &worker.metadata().spec;
                // The fingerprint of the registration key: the worker's
                // key, and its id where its program states none.
                let address = worker_id(worker.as_ref());
                let listed = if lists.is_empty() {
                    None
                } else {
                    let kind = if spec.runtime_type.is_specified() {
                        spec.runtime_type.as_str()
                    } else {
                        ""
                    };
                    let labels: BTreeMap<String, String> = spec
                        .labels
                        .iter()
                        .map(|(name, value)| (name.clone(), value.clone()))
                        .collect();
                    // A worker object states no zone.
                    Some(lists.positions(kind, None, &labels))
                };
                let facts = facts_of(worker);
                let demands = facts.demands;
                if demands != DemandFacts::default() {
                    let column = demand_facts
                        .get_or_insert_with(|| vec![DemandFacts::default(); workers.len()].into());
                    if let Some(entry) = column.get_mut(position as usize) {
                        *entry = demands;
                    }
                }
                Candidate {
                    position,
                    id: facts.id_or(address),
                    role: stated_role(spec),
                    // Values wider than a record's fields take the largest
                    // value they hold.
                    dp_rank: stated_rank(spec),
                    dp_size: u16::try_from(spec.dp_size.unwrap_or(1)).unwrap_or(u16::MAX),
                    wire_modes: WireModes::from(spec.connection_mode),
                    engine_kind: listed.map_or(0, |listed| listed.engine_kind),
                    labels: listed.map_or(0, |listed| listed.labels),
                    vision: facts.vision,
                    // No admission window is the record's to know: both
                    // bits read open, and a caller that holds a window
                    // writes its own.
                    has_capacity: true,
                    has_room: true,
                    // The low 32 bits of the registration key's
                    // fingerprint.
                    key: address.0 as u32,
                    ..Candidate::default()
                }
            })
            .collect();
        let ids: Box<[WorkerId]> = fixed.iter().map(|row| row.id).collect();
        let places = Places::of(&ids);
        let (engine_rows, engine_ends) = engines_of(workers, &mut fixed);
        // The rows that carry each mask a binding of the spec holds
        // its workers to, by position.
        let carrying = spec.engine().label_masks().into_iter().map(|mask| {
            let carries = |row: &&Candidate| row.labels & mask == mask;
            let rows = fixed.iter().filter(carries).map(|row| row.position);
            let places: Box<[u32]> = rows.collect();
            let key = RoundRobin::set_key(&fixed, &places);
            Cut { mask, places, key }
        });
        let carrying = carrying.collect();
        let number = clock.next_pool();
        // The worker crate's own type alone, asked of the object itself:
        // the `states` field says why.
        let states: Option<Box<[Arc<WorkerRuntime>]>> = workers
            .iter()
            .map(|worker| {
                let object: &dyn Any = &**worker;
                object.downcast_ref::<BasicWorker>()?.runtime_state()
            })
            .collect();
        // What every worker states at the least: a demand it meets is
        // judged once for the list.
        let column = demand_facts.as_deref().unwrap_or_default();
        let stated = |(place, row): (usize, &Candidate)| {
            let facts = column.get(place).copied().unwrap_or_default();
            (row.vision, facts)
        };
        let least = LeastStated::of(fixed.iter().enumerate().map(stated));
        // The kinds of worker the list holds, a demand judged once a kind;
        // each kind's rows keyed as a set, as each cut's are above.
        let stated_at = |place: usize| {
            let vision = fixed.get(place).is_some_and(|row| row.vision);
            (vision, column.get(place).copied().unwrap_or_default())
        };
        let kinds = Kinds::of(fixed.len(), stated_at, |places| {
            RoundRobin::set_key(&fixed, places)
        });
        Self {
            states: states.unwrap_or_default(),
            whole_key: RoundRobin::whole_key(&fixed),
            regular: fixed.iter().all(|row| row.role == Role::Single),
            needs_spill: spec.needs().affinity,
            fixed,
            ids,
            demand_facts,
            least,
            kinds,
            places,
            carrying,
            engine_rows,
            engine_ends,
            number: number as u32,
            generation: spec.generation(),
            signals: if spec.needs().signal_cells {
                spec.shared_signal_columns()
            } else {
                Arc::default()
            },
            reported: ArcSwapOption::empty(),
            converting: Mutex::new(LookUps::default()),
            conversions: AtomicU64::new(0),
            serial: serial(),
            standing: AtomicU64::new(0),
            asking: Mutex::new(()),
            #[cfg(feature = "in-process")]
            lost: AtomicU64::new(0),
            no_draw_before: AtomicU64::new(0),
        }
    }

    /// The states each row's in-flight count is read from, by position,
    /// where the list stands ([`Self::stands`]): every worker published that
    /// it is available, so each row reads ready as its object would say,
    /// and the count is one load of the worker's own state
    /// ([`Live::object_as`]). `None` where the list keeps no states or does
    /// not stand: each object is read. The process's word is read here,
    /// before the question and every row, so a state published after it is
    /// read by the next write, as one published after an object's read is.
    #[inline]
    fn counted(&self, workers: &[Arc<dyn Worker>]) -> Option<&[Arc<WorkerRuntime>]> {
        if self.states.is_empty() {
            return None;
        }
        self.stands(workers, published_word())
            .then_some(&*self.states)
    }

    /// Whether every worker of the list, `workers`, says that its published
    /// routing state is available ([`Worker::published_available`]), as
    /// asked under `word`, a value of the process's word of published
    /// states the caller read before this call ([`published_word`]).
    ///
    /// The list keeps the last answer with the word it was asked under,
    /// and a decision that reads the same word takes it by one load: no
    /// published state has moved since. The first decision under another
    /// word takes the list's claim, asks every worker once and leaves the
    /// answer. The claim is never waited for: a decision that finds it
    /// taken is answered no, and reads its workers' objects as it always
    /// did. So is every decision over a list with a worker whose published
    /// state is not available, or that publishes none.
    #[inline]
    pub(crate) fn stands(&self, workers: &[Arc<dyn Worker>], word: u64) -> bool {
        let standing = self.standing.load(Ordering::Acquire);
        if standing >> 1 == word {
            return standing & 1 == 1;
        }
        self.ask(workers, word)
    }

    /// [`Self::stands`] by the list's kept answer alone: no worker is
    /// asked, and a list last asked under another word answers no. For
    /// the decision that writes one record of the list, a decode's asked
    /// again: a question a worker would cost it more than the one read
    /// of its held prefill's object.
    #[inline]
    pub(crate) fn stood(&self, word: u64) -> bool {
        let standing = self.standing.load(Ordering::Acquire);
        standing >> 1 == word && standing & 1 == 1
    }

    /// Asks every worker of the list whether its published state is
    /// available, under the list's claim, and leaves the answer with
    /// `word` ([`Self::stands`]). The word was read before the workers are
    /// asked, so an answer left under it is never newer than it says: a
    /// state that moves behind a worker's answer moves the process's word
    /// past it.
    #[cold]
    #[inline(never)]
    fn ask(&self, workers: &[Arc<dyn Worker>], word: u64) -> bool {
        let Some(_claim) = self.asking.try_lock() else {
            return false;
        };
        let available = workers.iter().all(|worker| worker.published_available());
        self.standing
            .store(word << 1 | u64::from(available), Ordering::Release);
        available
    }

    /// How many picks ahead of a whole decision leave their pass out
    /// under one kept word, before one passes over the list again
    /// ([`Self::lose`]). Picks that take the count at the same moment
    /// take one of it between them, so it can serve more
    /// ([`Self::lost_under`]).
    #[cfg(feature = "in-process")]
    pub(crate) const LOST_SKIPS: u64 = 0xFF;

    /// Whether a pick ahead of a whole decision whose turn found its
    /// worker refused may leave its pass over the list out: such a pass
    /// kept nobody of the list under `word`, a value of the process's
    /// word of published states the caller read behind that refusal
    /// ([`published_word`]), and the count kept with the word is not
    /// spent ([`Self::lose`]). A yes takes one of the count.
    ///
    /// One load where the list keeps another word or none. The take is
    /// one store of what the load read, less one, and no exchange: two
    /// picks that read one count leave it one lower, and the count holds
    /// by that much. A store that lands behind a newer word's keeps the
    /// older word, which stands for no pick: the next pass that keeps
    /// nobody keeps the word again.
    #[cfg(feature = "in-process")]
    #[inline]
    pub(crate) fn lost_under(&self, word: u64) -> bool {
        let lost = self.lost.load(Ordering::Acquire);
        if lost >> 8 != word || (lost & Self::LOST_SKIPS) == 0 {
            return false;
        }
        self.lost.store(lost - 1, Ordering::Release);
        true
    }

    /// Keeps that the pass of a pick ahead of a whole decision kept
    /// nobody of the list under `word`, a value of the process's word of
    /// published states, with a full count ([`Self::lost_under`]). It is
    /// the list's third kept answer of its workers' states, beside
    /// whether every one stands available ([`Self::stands`]) and the
    /// window behind draws that gave up ([`Self::pair_drawn_now`]).
    ///
    /// A matter of speed alone: a whole decision stands behind every pick
    /// that reads it, reads every worker and places by the same rule. It
    /// ends when the word moves, at every published state that moves (a
    /// read that moves a state publishes it), or, for a worker that
    /// publishes no state, after about [`Self::LOST_SKIPS`] picks.
    #[cfg(feature = "in-process")]
    pub(crate) fn lose(&self, word: u64) {
        self.lost
            .store(word << 8 | Self::LOST_SKIPS, Ordering::Release);
    }

    /// How many workers the list holds.
    #[must_use]
    pub fn len(&self) -> usize {
        self.fixed.len()
    }

    /// Whether the list holds no worker.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.fixed.is_empty()
    }

    /// Whether every worker of the list is a regular one, read once when
    /// the records were made: a keyed decision is told it with no row read.
    pub(crate) fn regular(&self) -> bool {
        self.regular
    }

    /// Each worker's id, by its place in the list: the one its program
    /// stated ([`FixedFacts::id`]), or the fingerprint of its address
    /// ([`worker_id`]).
    #[must_use]
    pub fn ids(&self) -> &[WorkerId] {
        &self.ids
    }

    /// The place in the list of the worker whose id is `id`
    /// ([`Self::ids`]), and `None` where the list holds none: finds the
    /// record an id names ([`Self::read`]) by one read of a map built once
    /// a list, allocating nothing.
    ///
    /// Where two rows of the list carry one id (one address listed twice,
    /// or two addresses of one fingerprint), no id of the list has a place.
    #[must_use]
    pub fn place_of(&self, id: WorkerId) -> Option<u32> {
        self.places.of_id(id)
    }

    /// The list's ids in rising order, each with the place
    /// [`Self::place_of`] answers. A reader that holds ids in rising
    /// order joins the two in one pass. Empty where two rows of the list
    /// carry one id.
    #[cfg(feature = "controller")]
    pub(crate) fn by_id(&self) -> &[(WorkerId, u32)] {
        self.places.ascending()
    }

    /// Whether an engine of the list holds several rows, as a data-parallel
    /// engine holds one for each of its ranks ([`Engines`]).
    #[must_use]
    pub(crate) fn has_ranks(&self) -> bool {
        !self.engine_ends.is_empty()
    }

    /// The workers of the engines a retry tried, over the lists of one
    /// decision (a single request's one, a pair's two, an encode request's
    /// three): `tried` as its host named them, then the id of every other
    /// row of an engine that holds a tried worker's row ([`Engines`]), each
    /// once, each list read by its own engines. A retry that names one rank
    /// of a data-parallel engine so names them all: they share the engine a
    /// failed attempt reached.
    ///
    /// Only a list where an engine holds several rows is read
    /// ([`Self::has_ranks`]). `None` where `lists` holds none: the request's
    /// own list stands and `whole` is not asked. Else `whole`, asked once,
    /// hands the list that is written and returned; what it held is not
    /// kept. An id a list does not hold, or any id of a list where two rows
    /// carry one id ([`Self::place_of`]), stays as named and adds nothing
    /// there. One binary search for each tried id in each list read, and no
    /// allocation once `whole`'s list has grown.
    #[must_use]
    pub(crate) fn tried_engines<'a>(
        lists: impl IntoIterator<Item = &'a Self>,
        tried: &[WorkerId],
        whole: impl FnOnce() -> Vec<WorkerId>,
    ) -> Option<Vec<WorkerId>> {
        let mut ranked = lists.into_iter().filter(|list| list.has_ranks()).peekable();
        ranked.peek()?;
        let mut whole = whole();
        whole.clear();
        whole.extend_from_slice(tried);
        for list in ranked {
            list.add_engines_of(tried, &mut whole);
        }
        Some(whole)
    }

    /// One list's part of [`Self::tried_engines`]: adds to `whole` the id
    /// of every row of an engine of this list that holds a row `tried`
    /// names, where `whole` does not hold it yet, and takes nothing out of
    /// `whole`. A further list of the same decision, as a pair's second
    /// list is, so adds to what the lists before it wrote.
    fn add_engines_of(&self, tried: &[WorkerId], whole: &mut Vec<WorkerId>) {
        for &id in tried {
            let Some(place) = self.place_of(id) else {
                continue;
            };
            let ranks = self.engine_of(place).iter();
            for &rank in ranks.filter_map(|&row| self.ids.get(row as usize)) {
                if !whole.contains(&rank) {
                    whole.push(rank);
                }
            }
        }
    }

    /// The rows of the engine that holds the row at `place`, that row
    /// among them, by the engine's place the row states
    /// ([`Candidate::engine`]), and none where no engine of the list holds
    /// several rows.
    fn engine_of(&self, place: u32) -> &[u32] {
        let Some(row) = self.fixed.get(place as usize) else {
            return &[];
        };
        let engines = Engines::new(self.number, &self.engine_rows, &self.engine_ends);
        engines.rows(row.engine as usize)
    }

    /// The fixed half of each worker's record, by its place in the list:
    /// its position, id, key, role, rank, wire, engine kind and labels,
    /// its engine's place among the list's engines, whether it takes
    /// images where the program said so, and every live field at rest.
    #[must_use]
    pub fn fixed(&self) -> &[Candidate] {
        &self.fixed
    }

    /// What each worker states for a request's hard demands, by its place
    /// in the list ([`FixedFacts::demands`]): empty where no worker of the
    /// list states anything, and each of them then states nothing. An
    /// encode request's decision lends it to the encode pass, which holds
    /// an encoder to its part of a demand itself
    /// ([`EncodePool::demands`](crate::engine::EncodePool::demands)).
    #[must_use]
    pub(crate) fn demand_facts(&self) -> &[DemandFacts] {
        self.demand_facts.as_deref().unwrap_or_default()
    }

    /// The places of the list whose worker meets `demands`, written into
    /// `kept`: of every place, in the list's order, or of `among` alone, in
    /// its order, the places the request is already held to. A worker is
    /// judged by its record's vision bit and by what the program said it
    /// states ([`Self::with_fixed_facts`]); in a list with no column, each
    /// worker states nothing. The demands are judged as handed: a caller
    /// judging a prefill side's list hands them through [`Demands::held_by`].
    ///
    /// The answer is the last of the demands the workers left out failed
    /// first, in the order a host answers for them ([`UnmetDemand`]): the
    /// stage a list the demands leave empty is shed under. `None` where
    /// every worker judged meets them. Only the fixed half of the records is
    /// read: no worker object, and no allocation once `kept` has grown to
    /// the list.
    ///
    /// A list whose workers state different things judges once a kind of
    /// worker (those that state one thing), made with the records, and no
    /// row. Of every place: where one kind meets the demands, its places are
    /// copied as kept; where several do, each row's kind is read. Of
    /// `among`: a kind is judged at its first place there and each place
    /// kept by its row's kind, no more judgements than places. A list of one
    /// kind, or of more than 64, keeps no kinds and judges row by row. A
    /// build with debug assertions holds the kinds' answer to that walk.
    pub fn meeting(
        &self,
        demands: Demands,
        among: Option<&[u32]>,
        kept: &mut Vec<u32>,
    ) -> Option<UnmetDemand> {
        kept.clear();
        let Some(kinds) = &self.kinds else {
            return self.judged_by_row(demands, among, kept);
        };
        let unmet = kinds.meeting(demands, among, kept);
        debug_assert!(
            self.rows_keep(demands, among, kept, unmet),
            "a list's kinds keep the places its rows keep, and answer as they do"
        );
        unmet
    }

    /// [`Self::meeting`] of every place, for a caller that holds the places
    /// it is handed, as a call held to the workers meeting its request's
    /// demand does. Where one kind alone meets the demands, its places are
    /// lent as the list keeps them while the records are borrowed
    /// ([`HeldPlaces::Lent`]): nothing is allocated, copied or written, and a
    /// pick among them finds their key by where they stand
    /// ([`Self::key_at`]). Other places go into a list of the caller's own;
    /// none where no worker meets the demands.
    pub(crate) fn held_to(
        &self,
        demands: Demands,
    ) -> (Option<UnmetDemand>, Option<HeldPlaces<'_>>) {
        let Some(kinds) = &self.kinds else {
            let mut kept = Vec::with_capacity(self.fixed.len());
            let unmet = self.judged_by_row(demands, None, &mut kept);
            let places = (!kept.is_empty()).then_some(HeldPlaces::Own(kept));
            return (unmet, places);
        };
        let (unmet, places) = kinds.held_to(demands);
        debug_assert!(
            self.rows_keep(demands, None, places.as_deref().unwrap_or_default(), unmet),
            "a list's kinds lend the places its rows keep, and answer as they do"
        );
        (unmet, places)
    }

    /// The rotation key the list keeps of its rows at `places`, where they
    /// are every row of one kind, in the list's order (what
    /// [`Self::meeting`] keeps of every place where one kind alone meets the
    /// demands): the key a pass that kept those rows folds
    /// ([`RoundRobin::set_key`]), folded once with the kinds, so a pick
    /// among them turns their set with no row folded. A label cut's pick
    /// does the same by the cut's key ([`Self::cut_at`]). `None` for any
    /// other places, and for a list with no kinds: the caller folds the key.
    #[inline]
    pub(crate) fn key_at(&self, places: &[u32]) -> Option<u64> {
        let key = self.kinds.as_ref()?.key_at(places)?;
        debug_assert_eq!(
            key,
            RoundRobin::set_key(&self.fixed, places),
            "the key kept of a kind is the key of the set of its rows"
        );
        Some(key)
    }

    /// Whether a walk of the list's rows keeps the places `kept` under
    /// `demands` and answers `unmet` ([`Self::judged_by_row`]): what a
    /// build with debug assertions holds the list's kinds to.
    fn rows_keep(
        &self,
        demands: Demands,
        among: Option<&[u32]>,
        kept: &[u32],
        unmet: Option<UnmetDemand>,
    ) -> bool {
        let mut rows = Vec::new();
        self.judged_by_row(demands, among, &mut rows) == unmet && rows == kept
    }

    /// [`Self::meeting`] by a walk of the list's rows, each judged by its
    /// own vision bit and by what the program said it states: the road of
    /// a list that keeps no kinds of worker. The places are pushed onto
    /// `kept` as it stands.
    fn judged_by_row(
        &self,
        demands: Demands,
        among: Option<&[u32]>,
        kept: &mut Vec<u32>,
    ) -> Option<UnmetDemand> {
        let column = self.demand_facts.as_deref().unwrap_or_default();
        let mut unmet = None;
        let mut judge = |place: u32| {
            let Some(row) = self.fixed.get(place as usize) else {
                return;
            };
            let stated = column.get(place as usize).copied().unwrap_or_default();
            match demands.unmet_by(row.vision, stated) {
                None => kept.push(place),
                failed => unmet = unmet.max(failed),
            }
        };
        match among {
            None => (0..self.fixed.len() as u32).for_each(&mut judge),
            Some(places) => places.iter().copied().for_each(&mut judge),
        }
        unmet
    }

    /// Whether every worker of the list meets `demands`, by the list's own
    /// entry ([`LeastStated`]): one judgement, no row read. A `true` is what
    /// [`Self::meeting`] answers `None` for over every place, and so over
    /// any places among them. `false` says nothing: workers that state
    /// different things may each meet the demands, and that walk then
    /// judges them. The demands are judged as handed, as the walk judges
    /// them. A build with debug assertions holds the entry to the walk.
    #[must_use]
    pub(crate) fn all_meet(&self, demands: Demands) -> bool {
        let met = demands.met_by(self.least.vision, self.least.facts);
        debug_assert!(
            !met || self.meeting(demands, None, &mut Vec::new()).is_none(),
            "a demand the list's entry meets is met by every worker of the list"
        );
        met
    }

    /// The places of the list whose worker carries every label selector of
    /// `mask`, a mask a binding of the spec holds its workers to
    /// ([`Engine::hold_to_labels`]): the list's own cut, ascending, where the
    /// request is held to no place yet (`among`), else the places of `among`
    /// in the cut, in its order, written into `kept`. A worker is judged by
    /// its record's label bits ([`Candidate::labels`]), cut once a list: no
    /// row is read here. No place for a mask the spec holds no binding to:
    /// a list's records are made and read under one spec alone.
    pub(crate) fn carrying_among<'a>(
        &'a self,
        mask: u64,
        among: Option<&[u32]>,
        kept: &'a mut Vec<u32>,
    ) -> &'a [u32] {
        let cut = self.carrying(mask);
        let Some(among) = among else {
            return cut;
        };
        kept.clear();
        let of_the_cut = |place: &u32| cut.binary_search(place).is_ok();
        kept.extend(among.iter().copied().filter(of_the_cut));
        kept
    }

    /// The list's own cut for `mask`, ascending
    /// ([`Self::carrying_among`]): what a request held to no place yet is
    /// held to. It is lent for as long as the records are, so a request of
    /// the list's own time takes it where it stands: nothing is written.
    pub(crate) fn carrying(&self, mask: u64) -> &[u32] {
        let cut = self.carrying.iter().find(|cut| cut.mask == mask);
        cut.map_or(&[], |cut| &cut.places)
    }

    /// The list's own cut for the mask at `at` among the spec's masks
    /// ([`Engine::label_masks`]), ascending, with the rotation key of the
    /// set of its every row: the key a whole decision held to the cut turns
    /// by where it keeps every row of it. `None` past the last mask.
    pub(crate) fn cut_at(&self, at: u8) -> Option<(&[u32], u64)> {
        let cut = self.carrying.get(usize::from(at))?;
        Some((&cut.places, cut.key))
    }

    /// The generation of the spec the records were read under. Records
    /// read under another generation's lists are made again.
    #[must_use]
    pub fn generation(&self) -> u64 {
        self.generation
    }

    /// How many times the list's reports were converted so far: once for
    /// each load snapshot a decision wrote every record under
    /// ([`Self::write`]) or the list's draws paid for. What a bench and a
    /// case count against the snapshots published.
    #[must_use]
    pub fn conversions(&self) -> u64 {
        self.conversions.load(Ordering::Relaxed)
    }

    /// The pool's facts beside its records: `reported` is whether every
    /// record written carries a report. They lend the list's own word where
    /// `live` holds it ([`Live::turning`]), written here, where the facts
    /// are made: a decision makes no second copy of them to add it.
    fn facts<'a>(&'a self, live: &Live<'a>, reported: bool) -> PoolFacts<'a> {
        PoolFacts {
            pool_size: self.fixed.len() as u32,
            membership_epoch: live.clock.membership_epoch(),
            ring_epoch: 0,
            regime: OverloadRegime::None,
            generation: self.generation,
            zones: &[],
            reach: 0,
            reported,
            engines: Engines::new(self.number, &self.engine_rows, &self.engine_ends),
            word: live.word,
        }
    }

    /// States to the engine's `scratch` what the list says of `rows`, its
    /// rows as one decision wrote them whole ([`Self::write_over`]): the
    /// rows and the list's key ([`Scratch::whole`]). With
    /// [`Self::say_whole_side`], the one place a front states the word.
    #[inline]
    fn say_whole(&self, rows: &[Candidate], scratch: &mut Scratch) {
        scratch.whole(rows, self.whole_key);
    }

    /// [`Self::say_whole`] for the `side` of a pair whose rows these are.
    #[cfg(feature = "in-process")]
    #[inline]
    pub(crate) fn say_whole_side(&self, side: PairSide, rows: &[Candidate], scratch: &mut Scratch) {
        match side {
            PairSide::Prefill => scratch.whole_prefills(rows, self.whole_key),
            PairSide::Decode => scratch.whole_decodes(rows, self.whole_key),
        }
    }

    /// Every worker's record for one decision, written into `rows` in the
    /// list's order, with the pool's facts. A record's position is the
    /// worker's place in `workers`, the list these records were made from.
    ///
    /// - A worker's status, circuit breaker, overload and liveness vetoes
    ///   and in-flight count are read at this call and kept nowhere
    ///   ([`Live`]): on its object, or, where the list keeps its workers'
    ///   states and every worker published that it is available, as ready
    ///   and one load of its own state. A decision at rest reads none of
    ///   them and writes its records ready (`Live::rested_where`).
    /// - A worker's report and its sample instant are the decision's
    ///   snapshot's, never another's: from the list's rows of it, or, where
    ///   this decision is not the one to convert them (`Self::convert`),
    ///   by a look-up in its own snapshot, waiting for nothing. A worker the
    ///   snapshot holds no report of carries none, and the facts say whether
    ///   every worker carries one ([`PoolFacts::reported`]). The report's
    ///   age is this decision's, where it stamps one (`Live::of_front`).
    /// - Left for the caller where it holds them: the pair class (zero), the
    ///   two admission bits (open) and the session key's pin.
    ///
    /// No lock is waited for beyond what a read of a worker object takes,
    /// and nothing is allocated once `rows` has grown to the list, but for
    /// the conversion of the rows by one decision at most once a published
    /// snapshot a list (`Self::convert`).
    #[inline]
    pub fn write<'a, 'f>(
        &'f self,
        workers: &[Arc<dyn Worker>],
        live: &Live<'f>,
        rows: &'a mut Vec<Candidate>,
    ) -> (&'a mut [Candidate], PoolFacts<'f>) {
        // A caller's own buffer: no rows stand in it.
        let stands = &mut Standing::default();
        if live.rest {
            self.write_over::<false, true>(workers, live, rows, stands)
        } else {
            self.write_over::<false, false>(workers, live, rows, stands)
        }
    }

    /// [`Self::write`] into `kept`, the buffer a thread keeps for one list
    /// of a pair between its decisions ([`KeptRows`]). Where the rows there
    /// are the ones this decision would copy, none is copied
    /// ([`Self::write_over`]): a decision at rest after one at rest writes
    /// each report's age where it stamps one and refreshes staggered
    /// queues from the snapshot. A whole read after a whole read writes
    /// what each worker's state or object says over its row.
    ///
    /// A row is the row [`Self::write`] hands, but for what the caller
    /// wrote on it behind the write before: its pair class and its two
    /// admission bits stand as they were stamped. The caller stamps every
    /// row behind this write, as a pair's decision and an encode request's
    /// do. The one other thing it writes on a row that may stand is a
    /// host's veto ([`vetoes::written`]), on rows read whole alone: their
    /// health, which the next write read whole writes again whole, and
    /// behind which a write at rest copies every row.
    ///
    /// Rows stand only for a write of their own kind: one at rest after one
    /// that read its workers, or the other way round, is a whole one: a row
    /// written at rest carries the copy's counts ([`Live::rested_where`]),
    /// which only the copy puts back after a read of the workers.
    #[cfg(feature = "in-process")]
    #[inline]
    pub(crate) fn write_kept<'a, 'f>(
        &'f self,
        workers: &[Arc<dyn Worker>],
        live: &Live<'f>,
        kept: &'a mut KeptRows,
    ) -> (&'a mut [Candidate], PoolFacts<'f>) {
        let KeptRows {
            rows,
            stands,
            rested,
        } = kept;
        if *rested != live.rest {
            *stands = Standing::default();
            *rested = live.rest;
        }
        if live.rest {
            self.write_over::<true, true>(workers, live, rows, stands)
        } else {
            self.write_over::<true, false>(workers, live, rows, stands)
        }
    }

    /// [`Self::write`] into `rows`, where `stands` says which rows they
    /// hold since the write before ([`Standing`]).
    ///
    /// Where they are this decision's own (copied from the rows it would
    /// copy now, carrying the counts it reads), the copied half stands: what
    /// each worker's own state says, or its object where the list hands no
    /// states ([`Self::counted`]), is written over it in place, and so is
    /// the report's age where the decision stamps one ([`Live::of_front`]),
    /// asked once a list ([`Self::reported_over`]). No row is copied. Every
    /// other write is the whole one, and names its rows in `stands` before
    /// writing them: rows cut short by an unwinding read are too few for
    /// their list, and are written whole again.
    ///
    /// `KEEPS`: whether the buffer keeps its rows between writes. One that
    /// does not is never asked what stands in it.
    ///
    /// `REST`: whether the decision's records are written at rest
    /// ([`Live::rested_where`]), asked once a list and of no row. Rows
    /// stand at rest only after a write at rest ([`Self::write_kept`]).
    /// Only the report's age and staggered queues can change then.
    fn write_over<'a, 'f, const KEEPS: bool, const REST: bool>(
        &'f self,
        workers: &[Arc<dyn Worker>],
        live: &Live<'f>,
        rows: &'a mut Vec<Candidate>,
        stands: &mut Standing,
    ) -> (&'a mut [Candidate], PoolFacts<'f>) {
        debug_assert_eq!(
            workers.len(),
            self.fixed.len(),
            "the records are those of the list they are written from"
        );
        // Asked once a list: a list that stands is read for its counts
        // alone.
        let counted = if REST { None } else { self.counted(workers) };
        // A row at rest carries the copy's counts whatever the request
        // counts: its word names none.
        let of = |source| Standing {
            source: Some(source),
            keyed: !REST && live.counted_key.is_some(),
            sessions: !REST && live.row.sessions(),
        };
        let reported = match live.loads {
            Some(loads) => {
                let held = self.reported.load();
                let converted;
                let reported = match held.as_deref().filter(|reported| reported.is_of(loads)) {
                    Some(reported) => Some(reported),
                    None => {
                        // It looks every report up: it pays the list's length.
                        converted =
                            self.convert(workers, loads, live, &held, self.fixed.len() as u32);
                        converted.as_deref()
                    }
                };
                match reported {
                    Some(reported) => {
                        let of = of(reported.serial);
                        // Asked once a list: neither form asks it of a row.
                        if live.stamps() {
                            Self::reported_over::<KEEPS, REST, true>(
                                workers, live, rows, stands, counted, reported, of,
                            );
                        } else {
                            Self::reported_over::<KEEPS, REST, false>(
                                workers, live, rows, stands, counted, reported, of,
                            );
                        }
                        reported.all
                    }
                    // Another decision is converting, or this one holds a
                    // snapshot no newer than the list's rows: its own
                    // snapshot's reports, read worker by worker. They are
                    // no rows another decision copies from: none stand.
                    None => {
                        *stands = Standing::default();
                        rows.clear();
                        let mut all = true;
                        rows.extend(self.fixed.iter().zip(workers).map(|(fixed, worker)| {
                            let mut row = *fixed;
                            let state = counted
                                .and_then(|states| states.get(fixed.position as usize))
                                .map(|state| state.as_ref());
                            all &= match state {
                                Some(state) => live.write_counted(state, worker, &mut row),
                                None => live.write::<REST>(worker, &mut row),
                            };
                            row
                        }));
                        all
                    }
                }
            }
            // No snapshot: no worker carries a report.
            None => {
                let of = of(self.serial);
                if KEEPS && *stands == of && rows.len() == workers.len() {
                    // Rows at rest with no report stand as they are.
                    if let Some(states) = counted {
                        live.states_over::<false>(rows, workers, states);
                    } else if !REST {
                        for (row, worker) in rows.iter_mut().zip(workers) {
                            live.object_as::<REST>(None, worker.as_ref(), row);
                        }
                    }
                } else {
                    *stands = of;
                    rows.clear();
                    if let Some(states) = counted {
                        rows.extend(self.fixed.iter().zip(workers).zip(states).map(
                            |((fixed, worker), state)| {
                                let mut row = *fixed;
                                live.object_as::<REST>(
                                    Some(state.as_ref()),
                                    worker.as_ref(),
                                    &mut row,
                                );
                                row
                            },
                        ));
                    } else {
                        rows.extend(self.fixed.iter().zip(workers).map(|(fixed, worker)| {
                            let mut row = *fixed;
                            live.object_as::<REST>(None, worker.as_ref(), &mut row);
                            row
                        }));
                    }
                }
                self.fixed.is_empty()
            }
        };
        (rows.as_mut_slice(), self.facts(live, reported))
    }

    /// [`Self::write_over`]'s write from `reported`, the list's rows of the
    /// decision's snapshot, compiled with the age stamp where `AGED` and
    /// with none where not (asked once a list, [`Live::stamps`]). `of` is
    /// the word of the rows this write leaves standing, and `counted` the
    /// list's states where it hands them ([`Self::counted`]). At rest with
    /// no age stamp, only rows with staggered timestamps need revisiting.
    #[inline(always)]
    fn reported_over<const KEEPS: bool, const REST: bool, const AGED: bool>(
        workers: &[Arc<dyn Worker>],
        live: &Live<'_>,
        rows: &mut Vec<Candidate>,
        stands: &mut Standing,
        counted: Option<&[Arc<WorkerRuntime>]>,
        reported: &Reported,
        of: Standing,
    ) {
        if KEEPS && *stands == of && rows.len() == workers.len() {
            if REST {
                if AGED {
                    rows.iter_mut().for_each(|row| live.stamp(row));
                }
            } else if let Some(states) = counted {
                live.states_over::<AGED>(rows, workers, states);
            } else {
                for (row, worker) in rows.iter_mut().zip(workers) {
                    live.object_as::<REST>(None, worker.as_ref(), row);
                    if AGED {
                        live.stamp(row);
                    }
                }
            }
        } else {
            *stands = of;
            rows.clear();
            if let Some(states) = counted {
                rows.extend(reported.rows.iter().zip(workers).zip(states).map(
                    |((reported, worker), state)| {
                        let mut row = *reported;
                        live.object_as::<REST>(Some(state.as_ref()), worker.as_ref(), &mut row);
                        if AGED {
                            live.stamp(&mut row);
                        }
                        row
                    },
                ));
            } else {
                rows.extend(reported.rows.iter().zip(workers).map(|(reported, worker)| {
                    let mut row = *reported;
                    live.object_as::<REST>(None, worker.as_ref(), &mut row);
                    if AGED {
                        live.stamp(&mut row);
                    }
                    row
                }));
            }
        }
        let mut next = reported.last_staggered;
        while let Some(position) = next {
            let at = position as usize;
            next = reported.project_one(live, &mut rows[at]);
        }
    }

    /// The part of its list a decision held to places may name and have
    /// the records at its places alone written ([`Self::write_held`]): one
    /// in this many, a third. A record written on its own costs about
    /// twice a record of the whole write's sweep of the list, so past that
    /// share the sweep is the cheaper write.
    const HELD_PART: usize = 3;

    /// [`Self::write_over`] for a decision held to `places` of the list
    /// ([`Constraints::places`](super::view::Constraints::places)), under a
    /// profile whose every stage reads a row alone and whose filters the
    /// engine folds into one test of a row, as its caller has found
    /// ([`single::decide`]): the records at the places are written, and
    /// no other worker is read.
    ///
    /// Only over rows that stand ([`Standing`]): where `rows` holds the rows
    /// this decision would copy, carrying the counts it reads, what each
    /// place's worker state or object says and its report's age, where the
    /// decision stamps one, are written over its row, as the whole write
    /// does over every row. A row at no place keeps what the write before
    /// left: its copied half is this decision's, its live values and age an
    /// earlier decision's. The profiles this is asked for
    /// ([`Engine::folds`]) read only the rows at the places, so no test,
    /// stage or look reads such a row; the next write that reads it writes
    /// those values over it first, as every write over rows that stand does.
    ///
    /// Every other write is the whole one ([`Self::write_over`]), which may
    /// convert, and leaves its rows standing where it copied the list's
    /// rows; so is one held to more than a third of its list
    /// ([`Self::HELD_PART`]), where the whole sweep is cheaper.
    ///
    /// The facts are the whole write's. Whether every record carries a
    /// report is the word of the list's rows, and no row is read for it.
    /// A place past the list's end names no row.
    fn write_held<'a, 'f>(
        &'f self,
        workers: &[Arc<dyn Worker>],
        live: &Live<'f>,
        rows: &'a mut Vec<Candidate>,
        stands: &mut Standing,
        places: &[u32],
    ) -> (&'a mut [Candidate], PoolFacts<'f>) {
        debug_assert_eq!(
            workers.len(),
            self.fixed.len(),
            "the records are those of the list they are written from"
        );
        if places.len().saturating_mul(Self::HELD_PART) > workers.len() {
            return self.write_over::<true, false>(workers, live, rows, stands);
        }
        // The rows this decision would copy, by their number, with their
        // word on the reports: the list's rows of its snapshot, or its
        // fixed rows where it reads no snapshot. A list that holds no rows
        // of the snapshot is the whole write's, which converts them.
        let held = live.loads.map(|_| self.reported.load());
        let listed = held.as_deref().and_then(|reported| reported.as_deref());
        let source = match live.loads {
            Some(loads) => listed
                .filter(|reported| reported.is_of(loads))
                .map(|reported| (reported.serial, reported.all)),
            None => Some((self.serial, self.fixed.is_empty())),
        };
        let standing = |source| Standing {
            source: Some(source),
            keyed: live.counted_key.is_some(),
            sessions: live.row.sessions(),
        };
        let reported = match source {
            Some((source, reported))
                if *stands == standing(source) && rows.len() == workers.len() =>
            {
                reported
            }
            _ => return self.write_over::<true, false>(workers, live, rows, stands),
        };
        // Whether a place's report is stamped its age: asked once, ahead of
        // the places, and under a snapshot alone. Rows that stand under
        // none were copied from the list's fixed rows and carry no report.
        let stamps = live.loads.is_some() && live.stamps();
        // Asked once a list, ahead of every row, as the whole write asks:
        // neither loop asks it of a row.
        match self.counted(workers) {
            Some(states) => {
                for &place in places {
                    let at = place as usize;
                    let (Some(row), Some(worker), Some(state)) =
                        (rows.get_mut(at), workers.get(at), states.get(at))
                    else {
                        continue;
                    };
                    live.object_as::<false>(Some(state.as_ref()), worker.as_ref(), row);
                    if stamps {
                        live.stamp(row);
                    }
                }
            }
            None => {
                for &place in places {
                    let at = place as usize;
                    let (Some(row), Some(worker)) = (rows.get_mut(at), workers.get(at)) else {
                        continue;
                    };
                    live.object_as::<false>(None, worker.as_ref(), row);
                    if stamps {
                        live.stamp(row);
                    }
                }
            }
        }
        if let Some(listed) = listed.filter(|reported| reported.last_staggered.is_some()) {
            for &place in places {
                if let Some(row) = rows.get_mut(place as usize) {
                    listed.project_one(live, row);
                }
            }
        }
        (rows.as_mut_slice(), self.facts(live, reported))
    }

    /// The list's rows with the reports of `loads` written, where the
    /// calling decision is the one that converts them: it found that the
    /// list holds none of its snapshot (`held` is what it read of the
    /// slot). `None` where it is not the one, and writes its own records
    /// from its own snapshot.
    ///
    /// - **Paid for.** `looked_up`, the reports the caller looks up for want
    ///   of the list's rows (all for a whole write, the few asked about for
    ///   a draw), is counted under the claim ([`LookUps`] says when it pays).
    /// - **One decision a snapshot.** The list's claim is taken first, by
    ///   one compare and exchange and never waited for; a decision that
    ///   finds it taken converts, counts, allocates and waits for nothing,
    ///   and writes its own records from its own snapshot. It is given back
    ///   when the conversion ends, also on unwinding. Under it the slot is
    ///   read again, and rows of this snapshot left since `held` was read
    ///   are taken as they are.
    /// - **Never backwards.** A decision the list's rows outlast
    ///   ([`Reported::outlasts`]) converts nothing and counts nothing: for
    ///   the rows read as `held` and for those found under the claim.
    ///
    /// The conversion is one look-up of each worker's address, one
    /// conversion of each report and one allocation of the rows. Queue
    /// histories stay in the snapshot that prepared them.
    #[inline(never)]
    fn convert(
        &self,
        workers: &[Arc<dyn Worker>],
        loads: &Arc<LoadSnapshot>,
        live: &Live<'_>,
        held: &Held,
        looked_up: u32,
    ) -> Option<Arc<Reported>> {
        if held
            .as_deref()
            .is_some_and(|reported| reported.outlasts(live.now_micros))
        {
            return None;
        }
        let mut claim = self.converting.try_lock()?;
        let again = self.reported.load();
        if let Some(reported) = again.as_ref().filter(|reported| reported.is_of(loads)) {
            return Some(Arc::clone(reported));
        }
        // The same rule again, for rows another decision left since `held`
        // was read.
        if again
            .as_deref()
            .is_some_and(|reported| reported.outlasts(live.now_micros))
        {
            return None;
        }
        if !claim.paid(loads, looked_up, self.fixed.len()) {
            return None;
        }
        let mut all = true;
        let mut last_staggered = None;
        let mut cells = SignalCells::default();
        if !self.signals.is_empty() {
            cells.blank(self.fixed.len(), self.signals.len());
        }
        let rows = self
            .fixed
            .iter()
            .zip(workers)
            .map(|(fixed, worker)| {
                let mut row = *fixed;
                all &= self
                    .write_cells(worker, loads, live.clock, fixed.position, &mut cells)
                    .is_some_and(|sample| {
                        report_into(sample, live, &mut row, Some(&mut last_staggered))
                    });
                row
            })
            .collect();
        let converted = Arc::new(Reported {
            last_staggered,
            snapshot: Arc::downgrade(loads),
            since_micros: live.now_micros,
            rows,
            all,
            cells,
            serial: serial(),
        });
        self.reported.store(Some(Arc::clone(&converted)));
        self.conversions.fetch_add(1, Ordering::Relaxed);
        drop(claim);
        Some(converted)
    }

    /// Pays the records that `singly`, one decision's writer over the
    /// list's workers, wrote without the list's rows
    /// ([`Singly::looked_up`]) toward the conversion of the list's
    /// reports ([`LookUps`]): the draw that pays the last of the list's
    /// length converts them, and the draws behind it copy the rows. A
    /// decision that reads no snapshot of reports pays nothing.
    // In line at its callers: as a call it costs a plain draw 17
    // instructions and a pair's two sides 37, counted with Callgrind.
    #[inline(always)]
    fn paid(&self, singly: &Singly<'_>) {
        let (workers, live, looked_up) = (singly.workers, singly.live, singly.looked_up());
        if let (Some(loads), true) = (live.loads, looked_up > 0) {
            let held = self.reported.load();
            let _ = self.convert(workers, loads, live, &held, looked_up);
        }
    }

    /// One worker's record for one decision: the record [`Self::write`]
    /// writes at `position`, for a caller that reads a few workers of a
    /// pool and not the pool. `None` for a position past the list.
    ///
    /// The report comes from the list's rows where they are of the
    /// decision's snapshot, else by one look-up of the worker's address. It
    /// converts no other worker's report and asks no worker whether the
    /// list stands: it reads its own worker's object, or writes the record
    /// ready where the decision's records rest. Asking every worker would
    /// cost more than that one read, and a list only ever read record by
    /// record keeps no answer a read could take. No lock is waited for
    /// beyond what a read of the worker object takes.
    #[must_use]
    pub fn read(
        &self,
        workers: &[Arc<dyn Worker>],
        live: &Live<'_>,
        position: u32,
    ) -> Option<Candidate> {
        let fixed = self.fixed.get(position as usize)?;
        workers.get(position as usize)?;
        let mut row = *fixed;
        // The writer holds no states, and the question of rest is asked in
        // this frame: the write is compiled without a look for a state.
        let singly = Singly::of_one(self, workers, live);
        if live.rest {
            singly.write_as::<true>(fixed, &mut row);
        } else {
            singly.write_as::<false>(fixed, &mut row);
        }
        Some(row)
    }

    /// Read a worker's report once, writing the named values a stage
    /// reads into its position. Missing and partial reports leave empty cells.
    fn write_cells<'a>(
        &self,
        worker: &Arc<dyn Worker>,
        loads: &'a LoadSnapshot,
        clock: &DecisionClock,
        position: u32,
        cells: &mut SignalCells,
    ) -> Option<ScoringReport<'a>> {
        let sample @ (report, at, _) = scoring_report(loads, worker, self.needs_spill)?;
        let columns = &self.signals;
        if !columns.is_empty() {
            let ranks = || stated_ranks(&worker.metadata().spec);
            write_signals(report, at, ranks, columns, clock, position, cells);
        }
        Some(sample)
    }

    /// The list's signal cells for one decision whose profile reads a
    /// signal, under a spec a stage of which does, held for it: those of the
    /// decision's snapshot ([`Self::write_cells`]), and `None` under no
    /// snapshot, where every worker reads no value.
    ///
    /// The cells are the list's own where it holds the rows of the
    /// decision's snapshot. Where not, this decision converts the reports,
    /// as a whole write does, and the decisions behind it read what it left.
    /// A decision that is not the one to convert ([`Self::convert`]) writes
    /// its own snapshot's cells into the calling thread's buffer and waits
    /// for nothing.
    // In line at its two callers, a single request's lend and a pair's: as
    // a call it costs a single request's decision 32 instructions, counted
    // with Callgrind.
    #[inline(always)]
    pub(crate) fn cells(&self, workers: &[Arc<dyn Worker>], live: &Live<'_>) -> Option<HeldCells> {
        let loads = live.loads?;
        let held = self.reported.load();
        if held
            .as_deref()
            .is_some_and(|reported| reported.is_of(loads))
        {
            return Some(HeldCells(Cells::Listed(held)));
        }
        // It reads every report: it pays the list's length.
        let paid = self.fixed.len() as u32;
        if let Some(converted) = self.convert(workers, loads, live, &held, paid) {
            return Some(HeldCells(Cells::Converted(converted)));
        }
        let mut own = CELLS.with(Cell::take);
        own.blank(self.fixed.len(), self.signals.len());
        for (fixed, worker) in self.fixed.iter().zip(workers) {
            let _ = self.write_cells(worker, loads, live.clock, fixed.position, &mut own);
        }
        Some(HeldCells(Cells::Own(own)))
    }
}

/// Whether `report` states the whole of its worker object, which stands
/// for `ranks()` ranks ([`stated_ranks`]). A list's cells take named
/// values of no other report ([`PoolRecords::write_cells`]), and a stage
/// is told none ([`stated_signals`]). In order:
/// - A report that counts more ranks than it lists is a partial answer,
///   not the whole: the ranks it leaves out state nothing.
/// - Else a report of one row (or none) is the whole, whatever the object
///   stands for, and `ranks` is not asked: the first record of an object of
///   several ranks reads as the worker's own until a second rank's stands
///   beside it.
/// - Else a report of several rows is the whole only where it lists as
///   many ranks as the object stands for. A pushed report counts the rows
///   it holds, so its own count cannot say a rank is still to report; the
///   object's registration does. An object that registers a rank or states
///   no width stands for one rank, so no report of several rows is read of
///   it.
///
/// Each rank's values are dated and combined as [`signal_values`] says; a
/// rank that stopped reporting keeps its last values under its own last
/// sample, until a maximum age ends the worker's value.
fn whole(report: &WorkerLoadResponse, ranks: impl FnOnce() -> usize) -> bool {
    let listed = report.loads.len();
    let counted = usize::try_from(report.dp_rank_count).unwrap_or(0);
    listed >= counted && (listed <= 1 || listed == ranks())
}

/// A list's signal cells as one decision holds them
/// ([`PoolRecords::cells`]): from where it is lent them to the end of what
/// reads its request's facts. The cells stand as long as this value does,
/// whatever becomes of the list's rows meanwhile.
#[derive(Debug)]
pub(crate) struct HeldCells(Cells);

/// Where the cells a decision holds stand.
#[derive(Debug)]
enum Cells {
    /// In the list's rows of the decision's snapshot, as the decision read
    /// the slot: held through the calling thread's own protection.
    Listed(Held),
    /// In the rows this decision converted.
    Converted(Arc<Reported>),
    /// The decision's own, in the calling thread's buffer, which takes it
    /// back at this value's end.
    Own(SignalCells),
}

impl HeldCells {
    /// The cells held: one cell a worker a signal the spec declares,
    /// by the worker's place in the list.
    pub(crate) fn cells(&self) -> Option<&SignalCells> {
        match &self.0 {
            Cells::Listed(held) => held.as_deref().map(|reported| &reported.cells),
            Cells::Converted(converted) => Some(&converted.cells),
            Cells::Own(own) => Some(own),
        }
    }
}

impl Drop for HeldCells {
    fn drop(&mut self) {
        if let Cells::Own(own) = &mut self.0 {
            // The thread's buffer keeps its room for the next decision
            // that writes its own cells. A thread that is ending has none
            // to give it back to.
            let _ = CELLS.try_with(|cells| cells.set(mem::take(own)));
        }
    }
}

thread_local! {
    /// The calling thread's own signal cells, for a decision that reads a
    /// signal and is not the one to convert its list's reports
    /// ([`PoolRecords::cells`]). The decision takes them for its time and
    /// gives them back ([`HeldCells`]), so they keep their room after a
    /// thread's first such decision of a list's size. A decision a stage
    /// asked for from inside its own, on this thread, finds none and makes
    /// its own.
    static CELLS: Cell<SignalCells> = Cell::new(SignalCells::default());
}

/// What a list's draws paid toward the conversion of its reports under one
/// load snapshot: how many records they wrote by looking a worker's report
/// up, because the list held no rows of that snapshot. The list's claim
/// guards it (`PoolRecords::converting`).
///
/// A draw writes the few records it asks about, so the first draw under a
/// new snapshot must not convert the whole list: under a policy that reads
/// two records, one request would pay for every worker. But a look-up
/// costs several times what a converted row costs to copy. So the draws
/// over a list count their look-ups, and the draw that brings the count to
/// the list's length converts the list's reports
/// ([`PoolRecords::convert`]). The count held less than the list's length
/// before that draw, and the conversion then looks up every report.
/// Look-ups it never held (below) or lost to another snapshot come on top.
///
/// The count is written under the claim alone, which is never waited for:
/// a draw that finds the claim taken leaves its look-ups uncounted. Only a
/// decision that looked a report up writes it, so none writes it once the
/// list holds the snapshot's rows.
#[derive(Debug, Default)]
struct LookUps {
    /// The snapshot the look-ups were made in, named and not held, as a
    /// list's rows name theirs ([`Reported`]): no later snapshot stands in
    /// its place in memory, so none inherits the count.
    snapshot: Weak<LoadSnapshot>,
    /// The records written by a look-up under that snapshot.
    records: u32,
}

impl LookUps {
    /// Counts `records` more look-ups under `loads`, where a count of
    /// another snapshot starts again, and says whether the count has
    /// reached `list`, the list's length.
    fn paid(&mut self, loads: &Arc<LoadSnapshot>, records: u32, list: usize) -> bool {
        if !ptr::eq(self.snapshot.as_ptr(), Arc::as_ptr(loads)) {
            *self = Self {
                snapshot: Arc::downgrade(loads),
                records: 0,
            };
        }
        self.records = self.records.saturating_add(records);
        self.records as usize >= list
    }
}

/// One decision's writes of single records of a list: a draw's, and a
/// read of one worker.
///
/// It holds the list's rows for the decision where they are of the
/// decision's snapshot ([`Reported`]), read once. Where the list holds
/// none, each record is written by a look-up of its worker's report, and
/// the list's records pay those toward the list's conversion at a draw's
/// end ([`PoolRecords::paid`]).
struct Singly<'a> {
    workers: &'a [Arc<dyn Worker>],
    live: &'a Live<'a>,
    /// The list's states, where a record not at rest reads its count
    /// alone ([`PoolRecords::counted`]).
    states: Option<&'a [Arc<WorkerRuntime>]>,
    /// The list's rows, where they are of the decision's snapshot.
    held: Option<Held>,
    /// The records this decision wrote without the list's rows.
    looked_up: Cell<u32>,
}

impl<'a> Singly<'a> {
    /// The writer over `workers`, the list `records` was made from, as
    /// `live` reads them: with the list's rows where they are of the
    /// decision's snapshot, and with its states where the list stands and
    /// the decision's records do not rest ([`PoolRecords::counted`]). A
    /// draw's: it asks the list's workers where the process's word moved.
    fn new(records: &'a PoolRecords, workers: &'a [Arc<dyn Worker>], live: &'a Live<'a>) -> Self {
        let states = if live.rest {
            None
        } else {
            records.counted(workers)
        };
        Self::with(states, records, workers, live)
    }

    /// [`Self::new`] for the read of one record ([`PoolRecords::read`]):
    /// with no states of the list, so that no worker is asked whether the
    /// list stands. The record is read of its worker's object, or written
    /// ready where the decision's records rest.
    #[inline(always)]
    fn of_one(
        records: &'a PoolRecords,
        workers: &'a [Arc<dyn Worker>],
        live: &'a Live<'a>,
    ) -> Self {
        Self::with(None, records, workers, live)
    }

    /// [`Self::new`] for a decision whose records rest, as its caller has
    /// asked once ([`PoolRecords::decide_pair_drawn`]): with no states of
    /// the list, and no question of rest here.
    fn rested(
        records: &'a PoolRecords,
        workers: &'a [Arc<dyn Worker>],
        live: &'a Live<'a>,
    ) -> Self {
        debug_assert!(live.rest, "the caller asked: the decision's records rest");
        Self::with(None, records, workers, live)
    }

    /// The writer with `states`, as one of its makers found them.
    #[inline(always)]
    fn with(
        states: Option<&'a [Arc<WorkerRuntime>]>,
        records: &'a PoolRecords,
        workers: &'a [Arc<dyn Worker>],
        live: &'a Live<'a>,
    ) -> Self {
        let held = live.loads.and_then(|loads| {
            let held = records.reported.load();
            held.as_deref()
                .is_some_and(|reported| reported.is_of(loads))
                .then_some(held)
        });
        Self {
            workers,
            live,
            states,
            held,
            looked_up: Cell::new(0),
        }
    }

    /// How many records the decision wrote without the list's rows: what
    /// the list's records pay toward the conversion of its reports
    /// ([`LookUps`]).
    fn looked_up(&self) -> u32 {
        self.looked_up.get()
    }

    /// Writes into `row` the record of the worker `fixed` is the fixed half
    /// of: from the list's rows of the decision's snapshot where it holds
    /// them, else by a look-up of the worker's own report. What the object
    /// says is read here either way, or written ready by a decision whose
    /// records rest ([`Live::object_as`]) or whose list stands, which reads
    /// the count from the worker's own state. Rest is asked here, once a
    /// record; a caller that holds the answer uses [`Self::write_as`].
    #[inline]
    fn write(&self, fixed: &Candidate, row: &mut Candidate) {
        if self.live.rest {
            self.write_as::<true>(fixed, row);
        } else {
            self.write_as::<false>(fixed, row);
        }
    }

    /// [`Self::write`] where the caller has asked whether the decision's
    /// records rest, `REST`: a pair's draws ask once a decision
    /// ([`PoolRecords::decide_pair_drawn`]). A record at rest reads no
    /// state, and pays no look at the list's.
    #[inline(always)]
    fn write_as<const REST: bool>(&self, fixed: &Candidate, row: &mut Candidate) {
        let at = fixed.position as usize;
        let Some(worker) = self.workers.get(at) else {
            *row = *fixed;
            return;
        };
        let reported = self
            .held
            .as_deref()
            .and_then(|held| held.as_deref())
            .filter(|reported| at < reported.rows.len());
        let state = if REST { None } else { self.state_at(at) };
        match reported {
            Some(reported) => {
                *row = reported.rows[at];
                self.live.object_as::<REST>(state, worker.as_ref(), row);
                if reported.last_staggered.is_some() {
                    reported.project_one(self.live, row);
                }
                self.live.age(row);
            }
            None => {
                *row = *fixed;
                self.looked_up.set(self.looked_up.get() + 1);
                match state {
                    Some(state) => self.live.write_counted(state, worker, row),
                    None => self.live.write::<REST>(worker, row),
                };
            }
        }
    }

    /// The state of the worker at `at`, where the writer holds the list's.
    #[inline(always)]
    fn state_at(&self, at: usize) -> Option<&'a WorkerRuntime> {
        let states = self.states?;
        states.get(at).map(|state| state.as_ref())
    }
}

/// The engines of the pool `workers` list, as [`Engines`] takes them: the
/// positions engine after engine, one data-parallel engine's ranks together
/// in rank order, and each engine's end among them. An engine is the
/// address its ranks share, or a worker's own. Both empty where no engine
/// holds two rows: a decision then reads rows alone.
///
/// Writes each record of `fixed` its engine's place ([`Candidate::engine`]),
/// in the order of each engine's first row, which is the listing order: on
/// every pool, also one that lists none, where each row has its own place.
fn engines_of(workers: &[Arc<dyn Worker>], fixed: &mut [Candidate]) -> (Box<[u32]>, Box<[u32]>) {
    let mut engine_of: FxHashMap<&str, u32> =
        FxHashMap::with_capacity_and_hasher(workers.len(), Default::default());
    for (worker, row) in workers.iter().zip(fixed.iter_mut()) {
        let spec = &worker.metadata().spec;
        let address = spec.dp_base_url.as_deref().unwrap_or(&spec.url);
        let engines = engine_of.len() as u32;
        row.engine = *engine_of.entry(address).or_insert(engines);
    }
    if engine_of.len() == fixed.len() {
        return (Box::default(), Box::default());
    }
    let mut rows: Vec<u32> = (0..fixed.len() as u32).collect();
    let engine = |position: &u32| fixed.get(*position as usize).map(|row| row.engine);
    rows.sort_by_key(|&at| fixed.get(at as usize).map(|row| (row.engine, row.dp_rank)));
    let ends = rows
        .chunk_by(|a, b| engine(a) == engine(b))
        .scan(0, |end, rows| {
            *end += rows.len() as u32;
            Some(*end)
        });
    let ends = ends.collect();
    (rows.into(), ends)
}

/// A number no other rows of the process are known by: a list's fixed rows
/// take one where the list is made, and its rows of one snapshot take one
/// where they are converted. Never on the way of a decision that converts
/// nothing.
fn serial() -> NonZeroU64 {
    static NEXT: AtomicU64 = AtomicU64::new(0);
    NonZeroU64::MIN.saturating_add(NEXT.fetch_add(1, Ordering::Relaxed))
}

/// Which rows a buffer holds since the whole write before
/// ([`PoolRecords::write_over`]): the rows they were copied from, and the
/// counts of sessions they carry. A decision that would copy from the same
/// rows and reads the same counts writes what the worker objects say over
/// them, and copies nothing.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct Standing {
    /// The rows they were copied from, by their number ([`serial`]): a
    /// list's fixed rows or its rows of one snapshot. None where no rows
    /// stand.
    source: Option<NonZeroU64>,
    /// Whether they carry the session key's count of requests in flight,
    /// and the count of session keys: a decision that reads neither is
    /// handed zero in both, which only the copy puts back.
    keyed: bool,
    sessions: bool,
}

/// The rows of one list of a pair as a thread keeps them between its
/// decisions, which rows they are ([`Standing`]) and whether they were
/// written at rest ([`Live::rested_where`]): what
/// [`PoolRecords::write_kept`] writes into. The words are private to the
/// records. A writer that is handed the rows themselves ([`Self::taken`])
/// leaves no word of what it wrote, so nothing it leaves stands for a later
/// decision.
#[cfg(feature = "in-process")]
#[derive(Debug, Default)]
pub(crate) struct KeptRows {
    rows: Vec<Candidate>,
    stands: Standing,
    rested: bool,
}

#[cfg(feature = "in-process")]
impl KeptRows {
    /// The buffer for a writer that keeps no word of its rows: a draw, a
    /// record written alone, and a list whose rows the decision writes
    /// over behind the write. No rows stand in it from this call on, and
    /// the next [`PoolRecords::write_kept`] is a whole one.
    #[inline]
    pub(crate) fn taken(&mut self) -> &mut Vec<Candidate> {
        self.stands = Standing::default();
        &mut self.rows
    }
}

/// What one thread keeps for its decisions over records: the records and
/// the engine's scratch.
#[derive(Debug, Default)]
struct Buffers {
    /// The rows a draw asks about, written one by one.
    rows: Vec<Candidate>,
    /// Every row of the list the thread wrote whole last, kept between its
    /// decisions, and which rows they are.
    whole: Vec<Candidate>,
    stands: Standing,
    scratch: Scratch,
}

thread_local! {
    /// The calling thread's own buffers, so a decision allocates nothing
    /// after a thread's first decisions of a pool's size.
    static BUFFERS: Rc<RefCell<Buffers>> = Rc::new(RefCell::new(Buffers::default()));
}

/// Runs one decision over the calling thread's own buffers: the one borrow
/// of them, for a decision without a shadow ([`decide`]) and for one
/// followed by its binding's shadow profile ([`with_shadow::decide`]).
///
/// The scratch is handed out with its word on the best rows of a trace
/// cleared ([`Live::unread`]): the word of the thread's last decision
/// never stands for this one, and a decision that states none reads them.
/// A live decision and the shadow profile decided behind it on this
/// borrow share the word: the front states it once, for both. Its word on
/// the rows written whole is taken back here too ([`Scratch::whole`]): a
/// front states it behind its write, for the decisions of this borrow. So
/// is the word of a caller that reads a decision's first target alone
/// ([`Live::first_alone`]), which no front states beside a shadow.
#[inline]
fn with_buffers<T>(decide: impl FnOnce(&mut Buffers) -> T) -> T {
    // The key's own call hands out the pointer alone: what a decision
    // answers through that call is copied on its way out of it.
    let buffers = BUFFERS.with(Rc::clone);
    let Ok(mut buffers) = buffers.try_borrow_mut() else {
        // A stage asked for a decision from inside its own, on this
        // thread: that decision takes buffers of its own.
        return decide(&mut Buffers::default());
    };
    buffers.scratch.unread(false);
    buffers.scratch.first_alone(false);
    buffers.scratch.no_whole();
    decide(&mut buffers)
}

/// Keeps the draw that the thread's last borrow left with its scratch for
/// the ask that follows, and drops one that any other borrow came behind
/// ([`Scratch::keep_left`]): the decision made on that borrow wrote the
/// rows and the scratch the draw stood in. An ask behind an answer states
/// it ahead of its own borrow ([`single::decide_or_again`]), which takes
/// the scratch's word back as every borrow does. Buffers that a decision
/// holds are left as they are: an ask made from inside that decision takes
/// buffers of its own, which hold no draw.
#[cold]
#[inline(never)]
fn keep_left() {
    BUFFERS.with(|buffers| {
        if let Ok(mut buffers) = buffers.try_borrow_mut() {
            buffers.scratch.keep_left();
        }
    });
}

#[cfg(test)]
#[path = "../../../tests/unit/engine/records/tests/mod.rs"]
mod tests;

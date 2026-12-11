//! The records a decision reads, written from a gateway's own worker
//! objects.
//!
//! A gateway that decides in its own process keeps its workers where it
//! keeps them with no engine: its registry's list of worker objects
//! a pool, a worker's health and its count of requests in flight on the
//! worker object, and the load monitor's snapshot of the workers' reports.
//! None of it is copied into a store. Every stage call takes records
//! ([`Candidate`]), so a decision of a profile that scores is handed
//! records written for that one decision, from those three:
//!
//! - **Once a membership.** [`PoolRecords::new`] reads what a worker's
//!   registration states and no request changes: its id, its key, its role,
//!   its rank, its wire, and its engine kind and labels as the document
//!   lists them. It lists the pool's engines and numbers the pool. The
//!   gateway keeps the value beside the list it was made from. No live
//!   value of a worker is in it: it takes the handle of each worker's own
//!   state and reads nothing of it. What no worker object holds, the program
//!   that holds it says here too, once a worker
//!   ([`PoolRecords::with_fixed_facts`]): whether the worker takes images,
//!   the id it knows the worker by where it keeps ids of its own, and
//!   what the worker states for a request's hard demands.
//! - **Once a load snapshot.** A snapshot is published whole and never
//!   changed, so a worker's report reads the same at every decision that
//!   holds the snapshot. One decision that writes every record of a list
//!   under a snapshot converts the list's reports, and the list keeps
//!   those rows for the decisions behind it that hold the same snapshot
//!   ([`Reported`]). Draws, which write a few records each, convert the
//!   list's reports once they looked up as many under the snapshot as the
//!   list holds ([`LookUps`]). A decision that holds another snapshot
//!   never reads the rows: it reads its own snapshot's reports. Under a
//!   document one of whose stages reads a named signal, the same
//!   conversion makes the list's signal cells from the same reports, and
//!   a decision whose profile reads one is lent them
//!   ([`PoolRecords::cells`]).
//! - **Once a decision.** What a worker object says is read where the
//!   gateway keeps it, at the decision's instant ([`Live`]): ready,
//!   breaker, overload, stall, requests in flight. So is the age of the
//!   worker's report. A list whose every worker has published that it is
//!   available is written ready with no read of an object's routing
//!   state: each count of requests in flight is one load of the worker's
//!   own state, by the handle the list keeps ([`PoolRecords::counted`]).
//!   [`PoolRecords::write`] writes every worker's record
//!   into a buffer of its caller, and [`PoolRecords::read`] one worker's.
//!   Neither waits for a lock. A write allocates nothing once the buffer has
//!   grown to the pool, but for the one decision a snapshot that converts
//!   the list's reports.
//!
//! [`decide`] is one single decision over such records, in the calling
//! thread's own buffer. It writes the records the decision reads: every
//! worker's where the profile's stages read the pool, and where the
//! profile's picker draws first, the drawn workers' alone. Under a binding
//! that names a shadow profile, [`with_shadow::decide`] is that decision
//! followed by the shadow profile's, over every worker's record.
//!
//! A host that decides for many gateways states the asking gateway's
//! standing vetoes beside the records. Where the decision's profile shows
//! its rows to a plugin, they are written into the records ([`vetoes`]).
//!
//! One clock dates both sides ([`DecisionClock`]): a decision's instant and
//! a report's sample instant are microseconds since one origin, so a load
//! stage's credit of dispatches is released by a report sampled after them
//! and by no other.

mod held_places;
mod kinds;
mod pair_drawn;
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
    load::state::LoadSnapshot,
    runtime::{published_word, WorkerRuntime},
    worker::{WorkerLoadResponse, WorkerSpec, WorkerStatus},
};

use self::kinds::Kinds;
pub use self::single::decide;
pub(crate) use self::{
    held_places::HeldPlaces,
    single::{
        decide_by_canary, decide_by_request, decide_or_again, decide_retried, pick_drawn,
        pick_drawn_ruled,
    },
};
use super::{
    demands::{DemandFacts, Demands, LeastStated, UnmetDemand},
    framework::{Engine, Scratch},
    view::{
        Candidate, Engines, FixedFacts, Health, LoadRow, MultiRankSpill, OverloadRegime, PoolFacts,
        RankSpillSample, Role, SignalSource, WireModes, WorkerId, LOAD_REPORT_CLOCK_HISTORY_MS,
    },
};
use crate::{
    document::spec::AppliedSpec,
    load::{load_row, signal_values, ReportSignals, SignalCells, SignalColumn},
    policies::round_robin::RoundRobin,
};

/// A worker's id in the engine's own state (a load stage's credit of
/// dispatches, a hash ring, session pins, a stage's bookings): the
/// fingerprint of its registration key, its address.
///
/// The same for every worker object registered at one address, so it is
/// the same at every attempt of a request and across a membership change,
/// and a removal names the id every decision knew the worker by.
///
/// A program that keeps ids of its own states each worker's with its
/// list's fixed facts ([`FixedFacts::id`]): the list's records then carry
/// that id in this one's place, and a removal said by address still names
/// this one.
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
/// count of the pools made.
///
/// A decision's instant ([`RequestFacts::now_micros`]) and a record's sample
/// instant ([`Candidate::load_sampled_at_micros`]) are microseconds since
/// this clock's origin. The origin stands an hour before the clock was
/// made, where the host's clock reaches that far, so a report sampled
/// before the engine started keeps an instant of its own.
///
/// The count of pools is the engine's membership epoch
/// ([`PoolFacts::membership_epoch`]): it moves each time a pool's records
/// are made ([`PoolRecords::new`]), which a gateway does once for each list
/// its registry publishes. One epoch stands for every pool of the engine,
/// as a stage that keeps what it learned of the pools reads it.
///
/// One a process: an engine that decides in a gateway's own process holds
/// it beside its document.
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

/// Where the live half of a record is read for one decision, and when: the
/// decision's instant on the engine's clock, the load monitor's snapshot,
/// and the request's session key where a stage counts its requests.
///
/// Made once a decision ([`Live::at`]) and handed to each write of it
/// ([`PoolRecords::write`], [`PoolRecords::read`], [`decide`]), so every
/// record of one decision is of one instant and one snapshot.
#[derive(Clone, Copy, Debug)]
pub struct Live<'a> {
    clock: &'a DecisionClock,
    now_micros: u64,
    loads: Option<&'a Arc<LoadSnapshot>>,
    /// The name the request's session key is counted under on a worker's
    /// object, where a stage of the document reads a worker's count of the
    /// key's requests in flight.
    counted_key: Option<&'a str>,
    /// The engine's two words on a row ([`RowWords`]): whether a stage of
    /// the document reads a worker's count of session keys with a request
    /// in flight, and whether a row is stamped the age of its report
    /// ([`Self::age`]). One is, but for a front's own decision under a
    /// document nothing of which can read that age ([`Self::of_front`]).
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
/// reads ([`Live`]): whether a stage of the document reads a worker's count
/// of session keys with a request in flight, and whether a row is left
/// without the age of its report.
///
/// One byte for the two, so the reads are no wider for the second word: a
/// front copies them where it names its decision's own
/// ([`Live::counted_under`], [`Live::rested_where`]). By count, a flag of
/// its own read two instructions more at each copy. The first word alone
/// is the byte a decision of [`Live::at`] always held.
///
/// The engine keeps a front's byte ready (`Engine::front_rows`), so a
/// front's reads take the two words by the one load that took the first.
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

    /// Whether a stage reads the count of session keys.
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
}

impl<'a> Live<'a> {
    /// The reads of one decision at `now` on `clock`, under `engine`'s
    /// document: the workers' reports from `loads`, the load monitor's
    /// snapshot as the caller holds it for the decision, and `session_key`,
    /// the name the request's session key is counted under on a worker's
    /// object where it has one
    /// ([`SessionCountedUnder::name`](super::view::SessionCountedUnder::name)).
    ///
    /// The two counts of sessions a worker object keeps are read only for a
    /// document one of whose stages reads them ([`Engine::needs`]): the
    /// key's requests in flight on a worker
    /// ([`Candidate::session_in_flight`]) where the request carries a key,
    /// and the keys with a request in flight on it
    /// ([`Candidate::active_sessions`]). Under any other document a record
    /// carries zero in both and no count is read.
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

    /// The reads [`Self::at`] says, with `row`, the engine's two words on
    /// a row: one body for a caller's own decision, whose rows are stamped
    /// the age of their reports, and for a front's ([`Self::of_front`]).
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
            now_micros: clock.micros(now),
            loads,
            counted_key: session_key.filter(|_| needs.session_in_flight),
            row,
            unread: false,
            first_alone: false,
            word: None,
            rest: false,
        }
    }

    /// [`Self::at`] for a decision that an in-process front makes itself,
    /// over rows nothing but the document's stages is shown. The age of a
    /// row's report is stamped only where one of them may read it
    /// ([`Engine::reads_report_age`]): a plugin's view shows the age, and a
    /// stage of a host's own reads its row whole. Under the stock stages
    /// alone no row taken from a list's reported rows is stamped: they
    /// read the sample's instant ([`Candidate::load_sampled_at_micros`])
    /// beside the decision's ([`Self::now_micros`]). A record looked up
    /// alone is stamped under every decision ([`Self::report_and_age`]),
    /// and a row its caller writes by [`Self::at`] carries its age as
    /// ever.
    ///
    /// By count, the stamp read 16 instructions a row of every list that a
    /// decision wrote under a snapshot of reports.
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

    /// These reads with every record of the decision written at rest: the
    /// row is copied with its health clear, and no worker object is read
    /// to fill it.
    /// Only where `stands`: no stage the decision runs reads a count a
    /// worker object alone holds, by its binding's word
    /// ([`Engine::rows_stand_under`]). And only where `stand`
    /// says, of the process's word of published states
    /// ([`published_word`]), that every list of the decision stands under
    /// it ([`PoolRecords::stands`]) and that its host states no veto beside
    /// the rows. An encode request's caller says no there as well for a
    /// request its pass may spread: the spread reads each encoder's count
    /// of requests under every profile. The word is read here, ahead of
    /// every question a list asks its workers under it and of every record
    /// the decision writes.
    ///
    /// Every list, because the engine's rule for an emptied pool picks by
    /// the count in flight, also of rows that carry no veto: it steers
    /// only where a row of the decision carries a veto or its host masks
    /// one, and then every record is read as it always was.
    #[must_use]
    pub(crate) fn rested_where(self, stands: bool, stand: impl FnOnce(u64) -> bool) -> Self {
        Self {
            rest: stands && stand(published_word()),
            ..self
        }
    }

    /// Whether the decision's records are written at rest
    /// ([`Self::rested_where`]).
    pub(crate) const fn rests(&self) -> bool {
        self.rest
    }

    /// Whether a list the decision writes behind a call of its host is
    /// written by these reads as they stand, where `word` is the
    /// process's word as [`Self::rested_where`] read it: yes where they
    /// are not at rest, which loads nothing, and where the word reads
    /// the same still. A host's call takes its own time: a worker that
    /// publishes a veto inside it is read behind it
    /// ([`Self::read_whole`]), as a decision not at rest reads it.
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
    /// side's own name ([`Self::counted_under`]), and lends none.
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
    /// reads the decision's best rows ([`Self::unread`]) and the document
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
    /// under a document none of whose stages takes its issue and that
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
    /// the decodes' records of a pair. Each side of a pair keeps a session
    /// of its own, so where the session's number names the count the
    /// decodes' name is their own. Its caller names a key under a document
    /// that reads the count and under no other, as [`Self::at`]'s does.
    #[must_use]
    pub(crate) fn counted_under(self, session_key: Option<&'a str>) -> Self {
        Self {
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
    /// worker object says ([`Self::object_as`]), the worker's report from
    /// the load snapshot by one look-up of its address ([`report_into`]),
    /// and the report's age at the decision ([`Self::age`]).
    ///
    /// For a record written alone, where its list holds no rows of the
    /// decision's snapshot ([`Reported`]). `REST` is its caller's, as
    /// [`Self::object_as`] takes it. The worker's object is read, or the
    /// row is written at rest: a record read of its worker's state is
    /// [`Self::write_counted`]'s.
    ///
    /// Out of line, as it always stood: a caller's frame is the one its
    /// own rows need, whatever this write holds.
    #[inline(never)]
    fn write<const REST: bool>(&self, worker: &dyn Worker, row: &mut Candidate) -> bool {
        self.object_as::<REST>(None, worker, row);
        self.report_and_age(worker, row)
    }

    /// [`Self::write`] for a record not at rest whose list stands: with
    /// `state`, the worker's own, and no read of the object's routing
    /// state ([`Self::object_as`]). Out of line, as [`Self::write`] is.
    #[inline(never)]
    fn write_counted(
        &self,
        state: &WorkerRuntime,
        worker: &dyn Worker,
        row: &mut Candidate,
    ) -> bool {
        self.object_as::<false>(Some(state), worker, row);
        self.report_and_age(worker, row)
    }

    /// The report's half of a record written alone, and whether the worker
    /// carries one: the worker's report by one look-up of its address
    /// ([`report_into`]), and the report's age ([`Self::stamp`]).
    ///
    /// Stamped under every decision, as it always was: whether a decision
    /// stamps one is not asked here ([`Self::stamps`]). A record is looked
    /// up alone under a snapshot only until one decision converts its
    /// list's reports. By count, the question read two or three
    /// instructions a record here, with a snapshot or with none.
    #[inline(always)]
    fn report_and_age(&self, worker: &dyn Worker, row: &mut Candidate) -> bool {
        let reported = self
            .loads
            .is_some_and(|loads| report_into(worker, loads, self.clock, row));
        self.stamp(row);
        reported
    }

    /// Writes what `worker`'s object says into `row`: one read of the
    /// object for its status, its circuit breaker, its overload and
    /// liveness vetoes and its count of requests in flight, and the two
    /// counts of sessions where a stage of the document reads them. A
    /// worker whose breaker refuses execution carries the stalled bit
    /// beside the breaker's, as a veto that holds is written: no rule
    /// lifts it.
    ///
    /// Read at every decision and kept nowhere. Two decisions fill a row
    /// with no read of the object's routing state, each over lists that
    /// are wholly available. A pair's or an encode request's that reads no
    /// count writes its rows ready with no other bit, as the object would
    /// say, and their counts stay at rest ([`Self::rested_where`]). Any
    /// other is handed the worker's own `state` where its list stands
    /// ([`PoolRecords::counted`]): the row is written ready too, and its
    /// count of requests in flight is one load of that state.
    ///
    /// `REST` is whether the decision's records are written at rest, as
    /// the caller has asked: a write of a whole list asks once, and its
    /// loop over the rows is compiled without the question. A write of one
    /// record asks once a record ([`Singly::write`]), or once a decision
    /// where its caller holds the answer ([`Singly::write_as`]).
    /// So it is without the question of `state`, which a whole write hands
    /// for every row or for none.
    ///
    /// With `state`, the worker's own, the object's routing state is not
    /// read. The row reads ready with no other bit: what the object of a
    /// worker that published available answers, by that word alone. Its
    /// count of requests in flight is one load of the state, which is
    /// where the object reads it. The two counts of sessions are read on
    /// the object either way.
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
        if let Some(key) = self.counted_key {
            row.session_in_flight =
                u16::try_from(worker.routing_key_inflight(key)).unwrap_or(u16::MAX);
        }
        if self.row.sessions() {
            row.active_sessions = u16::try_from(worker.routing_key_load()).unwrap_or(u16::MAX);
        }
    }

    /// Whether a stage of the document reads one of the two counts of
    /// sessions a worker object alone keeps ([`Self::object_as`]): the
    /// request's key is counted on a worker, or the keys in flight on it
    /// are. A write that is handed every worker's own state asks it once a
    /// list ([`Self::states_over`]).
    #[inline(always)]
    const fn counts_sessions(&self) -> bool {
        self.counted_key.is_some() || self.row.sessions()
    }

    /// [`Self::object_as`] with `state`, the worker's own, for a decision
    /// no stage of which reads a count of sessions
    /// ([`Self::counts_sessions`]): the row is written what that writes it
    /// there, ready with no other bit and its count of requests in flight
    /// by one load of the state. No worker object is named.
    #[inline(always)]
    fn state_as(state: &WorkerRuntime, row: &mut Candidate) {
        #[cfg(test)]
        RECORDS_WRITTEN.with(|written| written.set(written.get() + 1));
        (row.health, row.in_flight) = state_stated(state);
    }

    /// What every worker's own state says, written over the rows of a list
    /// that stand ([`PoolRecords::write_over`]), and each report's age
    /// where `AGED`: the rows carry reports and the decision stamps their
    /// age, which its caller has asked once a list
    /// ([`PoolRecords::reported_over`]). `states` are the list's, a state
    /// a worker ([`PoolRecords::counted`]).
    ///
    /// Whether a stage reads a count of sessions is asked once, ahead of
    /// the rows ([`Self::counts_sessions`]). Where one does, each row is
    /// written by its worker's object too ([`Self::object_as`]). Where none
    /// does, the rows and the states are walked alone: no worker is named,
    /// and no row asks the request's two questions again.
    ///
    /// By count, with the two questions asked of every row and its worker
    /// named beside its state, a write over rows that carry a report read
    /// 133 instructions more over a list of 8 rows and 1,085 over 64.
    #[inline(always)]
    fn states_over<const AGED: bool>(
        &self,
        rows: &mut [Candidate],
        workers: &[Arc<dyn Worker>],
        states: &[Arc<WorkerRuntime>],
    ) {
        if self.counts_sessions() {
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

    /// Whether the decision stamps a row the age of its report: every
    /// decision but a front's own under a document nothing of which can
    /// read that age ([`Self::of_front`]).
    #[inline(always)]
    const fn stamps(&self) -> bool {
        self.row.aged()
    }

    /// Writes the age of `row`'s report at the decision ([`Self::stamp`]),
    /// where the decision stamps one ([`Self::stamps`]).
    ///
    /// For a record a draw copies from the list's rows of its snapshot,
    /// which asks once a record ([`Singly::write_as`]). A record looked up
    /// alone is stamped under every decision ([`Self::report_and_age`]),
    /// and a write of a whole list asks once a list
    /// ([`PoolRecords::reported_over`]).
    #[inline]
    fn age(&self, row: &mut Candidate) {
        if self.stamps() {
            self.stamp(row);
        }
    }

    /// Writes the age of `row`'s report at the decision: the decision's
    /// instant less the sample's, both on the engine's clock, the two
    /// values a stage is handed ([`RequestFacts::now_micros`],
    /// [`Candidate::load_sampled_at_micros`]). Milliseconds, saturating at
    /// `u32::MAX` and at zero; never wrapping.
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

/// Writes `worker`'s report of `loads` into `row`, with the sample's
/// instant on `clock`, and says whether the snapshot holds a report of the
/// worker: one look-up of the worker's address, one conversion
/// ([`load_row`]). The report's age is left at rest: it is a decision's to
/// state ([`Live::age`]). The report is the snapshot's own, or the last
/// one it keeps of a worker whose load fetch fails
/// ([`LoadSnapshot::report_or_kept`]): as old as its sample.
#[inline]
fn report_into(
    worker: &dyn Worker,
    loads: &LoadSnapshot,
    clock: &DecisionClock,
    row: &mut Candidate,
) -> bool {
    let Some((report, sampled_at)) = loads.report_or_kept(worker.url()) else {
        return false;
    };
    let (load, sampled_at_micros) = stated_report(report, sampled_at, row.role, clock);
    row.load = Some(load);
    row.load_sampled_at_micros = sampled_at_micros;
    true
}

/// A worker's role as its record states it, by its registration: one
/// reading for a list's record and for the report a stage is told.
pub(crate) fn stated_role(spec: &WorkerSpec) -> Role {
    Role::from(spec.worker_type)
}

/// A worker's rank as its record states it, by its registration, and the
/// first where it states none: one reading for a list's record and for the
/// report a stage is told.
pub(super) fn stated_rank(spec: &WorkerSpec) -> u16 {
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

/// A worker's report as a record states it: the row of a worker of `role`,
/// converted with whole-worker sums across every rank ([`load_row`]), and the
/// oldest contributing rank's sample instant on `clock`.
///
/// Keeping whole-worker sums in [`LoadRow`] ensures admission load limits,
/// `least-load`, KV pressure, decay, and controller snapshots never drop a
/// busy DP rank under a shorter spill freshness window; per-rank spill
/// freshness and staggered-rank credit reconciliation are evaluated at
/// decision time from [`MultiRankSpill`].
#[inline]
pub(super) fn stated_report(
    report: &WorkerLoadResponse,
    sampled_at: Instant,
    role: Role,
    clock: &DecisionClock,
) -> (LoadRow, u64) {
    let oldest = report.oldest_rank_sampled_at(sampled_at);
    let row = load_row(report, role, oldest, oldest, SignalSource::Poll);
    (row, clock.micros(oldest))
}

/// Build the per-worker multi-rank spill map for a pool when `loads` contains
/// at least one aggregated multi-rank worker (`loads.len() > 1`). Returns
/// `None` immediately for single-rank and DP-aware pools.
fn build_multi_rank_spill(
    ids: &[WorkerId],
    workers: &[Arc<dyn Worker>],
    loads: &LoadSnapshot,
    clock: &DecisionClock,
) -> Option<Arc<MultiRankSpill>> {
    if !loads.has_multi_rank() {
        return None;
    }
    let mut map = MultiRankSpill::default();
    for (&id, worker) in ids.iter().zip(workers) {
        let Some((report, sampled_at)) = loads.report_or_kept(worker.url()) else {
            continue;
        };
        if report.loads.len() <= 1 {
            continue;
        }
        let samples: Box<[RankSpillSample]> = report
            .loads
            .iter()
            .map(|rank| {
                let at = rank.sampled_at.unwrap_or(sampled_at).min(sampled_at);
                RankSpillSample {
                    running: u32::try_from(rank.num_running_reqs.max(0)).unwrap_or(u32::MAX),
                    queued: u32::try_from(rank.num_waiting_reqs.max(0)).unwrap_or(u32::MAX),
                    waiting_uncached_tokens: u32::try_from(rank.num_waiting_uncached_tokens.max(0))
                        .unwrap_or(u32::MAX),
                    sampled_at_micros: clock.micros(at),
                }
            })
            .collect();
        map.insert(id, samples);
    }
    (!map.is_empty()).then(|| Arc::new(map))
}

/// Merge two optional multi-rank spill tables (e.g., prefill + decode pools).
pub(crate) fn merge_multi_rank_spill(
    a: Option<Arc<MultiRankSpill>>,
    b: Option<Arc<MultiRankSpill>>,
) -> Option<Arc<MultiRankSpill>> {
    match (a, b) {
        (None, None) => None,
        (Some(map), None) | (None, Some(map)) => Some(map),
        (Some(a), Some(b)) => {
            let mut merged = (*a).clone();
            merged.extend(b.iter().map(|(&k, v)| (k, v.clone())));
            Some(Arc::new(merged))
        }
    }
}

/// A report's named values as a record states them, written into the row
/// of `cells` at `position`, and whether the report is the whole of its
/// worker object. They are made by the crate's one conversion
/// ([`signal_values`]) under `columns`, the document's, and written where
/// a decision may read them ([`SignalColumn::write`]): under the signal's
/// own unit and in range, each sample instant on `clock`. A report that
/// is not the whole of its worker object states none ([`whole`]), and
/// nothing is written of it: `ranks` says how many ranks the object stands
/// for ([`stated_ranks`]), and is asked of a report of several rows alone.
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

/// The records of one list with each worker's report written, as one load
/// snapshot holds the reports: the half of a record that stands for as
/// long as the snapshot does.
///
/// A load snapshot is published whole and never changed, so a report's
/// conversion is the same at every decision that holds the snapshot. A
/// list keeps the rows of one snapshot (`PoolRecords::reported`): one
/// decision that writes every record of the list and finds the list holds
/// none of its snapshot converts the list's reports, and leaves the rows
/// for the decisions behind it ([`PoolRecords::convert`]). So does the
/// draw that pays the last of the list's length ([`LookUps`]).
///
/// The rows are of one snapshot and one list, and are read by a decision
/// that holds that snapshot and that list and by no other
/// ([`Self::is_of`]). They are replaced whole, never changed, and they die
/// with their list. Nothing a worker object says is in them: that is a
/// decision's to write ([`Live::object_as`]), and so is the report's age
/// ([`Live::age`]).
#[derive(Debug)]
struct Reported {
    /// The snapshot the reports were read from, named and not held. The
    /// name keeps the snapshot's place in memory from any later snapshot,
    /// so the rows are never taken for another snapshot's.
    snapshot: Weak<LoadSnapshot>,
    /// The instant of the decision that converted the rows, on the
    /// engine's clock. A decision that began no later holds a snapshot no
    /// newer than theirs, and leaves them in place.
    since_micros: u64,
    /// Each worker's record by position: its fixed half, and where the
    /// snapshot holds a report of the worker, the report with its sample's
    /// instant on the engine's clock. The report's age is at rest, and so
    /// is every value a worker object says.
    rows: Box<[Candidate]>,
    /// Whether every worker carries a report ([`PoolFacts::reported`]).
    all: bool,
    /// The list's signal cells as the snapshot's reports state them
    /// ([`PoolRecords::write_cells`]): one cell a worker a signal the
    /// document declares, by position. Empty under a document none of
    /// whose stages reads a signal.
    cells: SignalCells,
    /// Per-worker multi-rank load entries for decision-time spill evaluation;
    /// `None` whenever no worker in the snapshot aggregates multiple DP ranks.
    multi_ranks: Option<Arc<MultiRankSpill>>,
    /// The number these rows are known by ([`serial`]): what a thread's
    /// rows name them by where they were copied from them ([`Standing`]).
    serial: NonZeroU64,
}

impl Reported {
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
/// mask a binding of the records' document holds its workers to.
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
/// It holds the half of each worker's record that no request changes, the
/// pool's engines and the pool's number. It holds no worker object and no
/// value a worker object says: a worker's health and its count of requests
/// in flight are read on the object at each decision ([`Live`]), but by a
/// pair's or an encode request's decision that the list's one kept answer
/// serves: that every worker of it has published that it is available. A
/// worker's load report is read from the load snapshot the decision holds:
/// converted once for the list, by the first decision that writes every
/// record under that snapshot or by the draw that pays the last of the
/// list's length in look-ups, and read by the decisions behind it that
/// hold the same snapshot.
///
/// Made from one list and good for that list alone: the list a gateway's
/// registry publishes at a membership change is a new list, and takes new
/// records.
#[derive(Debug)]
pub struct PoolRecords {
    /// Each worker's record with its fixed fields written and every live
    /// field at rest, by position.
    fixed: Box<[Candidate]>,
    /// Whether every worker of the list is a regular one.
    regular: bool,
    /// Each worker's id, by position.
    ids: Box<[WorkerId]>,
    /// What each worker states for a request's hard demands, by position
    /// ([`FixedFacts::demands`]), and none where no worker of the list
    /// states one: such a list allocates no column.
    demand_facts: Option<Box<[DemandFacts]>>,
    /// What every worker of the list states at the least for a request's
    /// hard demands ([`LeastStated`]): one entry a list, folded here from
    /// the rows and the column above. A demand it meets is met by every
    /// worker of the list, and no row is judged for it
    /// ([`Self::all_meet`]).
    least: LeastStated,
    /// The kinds of worker the list holds, by what each states for a
    /// request's hard demands ([`Kinds`]): made here, from the rows and the
    /// column above. A demand that a worker of the list fails is judged
    /// once a kind, and the places of the kinds that meet it are kept with
    /// no row judged ([`Self::meeting`]). With each kind stands the
    /// rotation key of the set of its rows ([`Self::key_at`]). None for a
    /// list of one kind, whose every worker the entry above judges, and
    /// for a list of more kinds than a judgement's word holds.
    kinds: Option<Kinds>,
    /// The ids in their own order, each with its worker's position
    /// ([`Self::place_of`]). Empty where two rows of the list carry one
    /// id.
    places: Box<[(WorkerId, u32)]>,
    /// The list's cut for each mask of label selectors a binding of the
    /// records' document holds its workers to ([`Cut`]), in the order of
    /// the document's masks: cut once a list, here. Empty under a document
    /// that holds no binding to labels.
    carrying: Box<[Cut]>,
    /// The positions of the pool's rows engine after engine, and each
    /// engine's end among them ([`Engines::new`]). Both empty where no
    /// engine of the pool holds several rows.
    engine_rows: Box<[u32]>,
    engine_ends: Box<[u32]>,
    /// The pool's number among the engine's pools ([`Engines::pool`]).
    number: u32,
    /// The generation of the document the records were read under: its
    /// lists name the engine kinds and the labels.
    generation: u64,
    /// The signals that document declares, in column order, where a stage
    /// of it reads one: what the list's signal cells are made under
    /// ([`Self::write_cells`]). None under a document none of whose stages
    /// reads a signal, and a conversion then makes no cells.
    signals: Arc<[SignalColumn]>,
    /// The list's rows with the reports of one load snapshot written
    /// ([`Reported`]), and none before a decision converted the list's
    /// reports ([`Self::convert`]).
    ///
    /// Read by one load of the slot through the calling thread's own
    /// protection: no lock, and no write another thread reads. Written by
    /// one atomic store of the whole value, by the one decision that holds
    /// the claim ([`Self::convert`]).
    reported: ArcSwapOption<Reported>,
    /// The claim to convert the list's reports, with what the list's draws
    /// paid toward it ([`LookUps`]): taken by one compare and exchange and
    /// never waited for, by the one decision that converts or counts, and
    /// given back when it is done. A decision that finds it taken converts
    /// nothing, counts nothing and waits for nothing: it writes its own
    /// records from its own snapshot.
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
    /// The instant on the decision clock, in microseconds, before which
    /// no pair over this list as its prefills is asked by its draws
    /// ([`Self::pair_drawn_now`]). Zero from the list's build: no instant
    /// stands before it.
    ///
    /// One writer: a pair's draw whose question of its host's admission
    /// answers no ([`Self::decide_pair_drawn`]). It stores its request's
    /// instant and the window's length, a sum that saturates. One reader:
    /// the word a pair's decision asks ahead of the road to its draws,
    /// behind that word's other tests ([`Self::pair_drawn_now`]). So a
    /// host that refuses a place pays the draw's wasted road once a
    /// window, and a decision that is told no, or that draws, writes
    /// nothing here.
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
    /// The records of `workers`, under the document `spec` and on `clock`,
    /// whose count of pools this moves. Nothing is said of a worker beside
    /// its object ([`Self::with_fixed_facts`]).
    ///
    /// Called once a list. It reads each worker's registration and none of
    /// its live state.
    #[must_use]
    pub fn new(workers: &[Arc<dyn Worker>], spec: &AppliedSpec, clock: &DecisionClock) -> Self {
        Self::with_fixed_facts(workers, spec, clock, |_| FixedFacts::default())
    }

    /// [`Self::new`], with what the program says of each worker beside its
    /// object ([`FixedFacts`]): `facts_of` is asked once a worker, here, and
    /// nowhere else. Whether a worker takes images goes into its
    /// record, and so does the id its program states, in place of the
    /// fingerprint of its address ([`worker_id`]). What it states for a
    /// request's hard demands goes into a column beside the records
    /// ([`Self::meeting`]), which the first worker that states one makes:
    /// a list where none does allocates nothing for it.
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
        let mut places: Vec<(WorkerId, u32)> = ids.iter().copied().zip(0u32..).collect();
        places.sort_unstable();
        // An id two rows carry names neither of them.
        if places
            .windows(2)
            .any(|pair| matches!(pair, [a, b] if a.0 == b.0))
        {
            places.clear();
        }
        let (engine_rows, engine_ends) = engines_of(workers, &mut fixed);
        // The rows that carry each mask a binding of the document holds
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
        // The worker crate's own type alone: it reads its count of requests
        // in flight on the state it hands. The object itself is asked for
        // its type, as the worker trait's doc says: a host's type around
        // such a worker may answer `Worker::as_any` with the worker it
        // wraps, and what it says of its count is its own.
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
        // The kinds of worker the list holds: a demand one of them fails
        // is judged once a kind. Each kind's rows are keyed as a set here,
        // as each cut's are above.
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
            fixed,
            ids,
            demand_facts,
            least,
            kinds,
            places: places.into(),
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

    /// The states a write that reads its workers reads each row's count of
    /// requests in flight from, by position, where the list stands
    /// ([`Self::stands`]): every worker of it has published that it is
    /// available, so each row reads ready as its object would say, and the
    /// count is one load of the worker's own state ([`Live::object_as`]).
    /// `None` where the list keeps no states or does not stand: each
    /// object is read, as it always was.
    ///
    /// The process's word is read here, ahead of the question and of every
    /// row: a state published behind it is read by the next write, as one
    /// published behind an object's read is.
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
    /// window behind a refused draw ([`Self::pair_drawn_now`]).
    ///
    /// What it keeps is a matter of speed alone: a whole decision stands
    /// behind every pick that reads it, reads every worker and places by
    /// the same rule. Two things end it. The word moves at every
    /// published state that moves, and a read that moves a state itself
    /// publishes it. The count ends it for a worker that publishes no
    /// state: about [`Self::LOST_SKIPS`] picks, then one passes over the
    /// list again.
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
    /// ([`Self::ids`]), and `None` where the list holds no such worker:
    /// what finds the one record an id names ([`Self::read`]) with no walk
    /// of the list.
    ///
    /// Where two rows of the list carry one id (one address listed twice,
    /// or two addresses of one fingerprint), no id of the list has a
    /// place: such an id names neither row.
    ///
    /// The ids are sorted once a list, when its records are made. A
    /// question is one binary search and allocates nothing.
    #[must_use]
    pub fn place_of(&self, id: WorkerId) -> Option<u32> {
        let at = self
            .places
            .binary_search_by_key(&id, |&(listed, _)| listed)
            .ok()?;
        self.places.get(at).map(|&(_, place)| place)
    }

    /// The list's ids in rising order, each with its place: what
    /// [`Self::place_of`] searches. A reader that holds ids in rising
    /// order joins the two in one pass. Empty where two rows of the list
    /// carry one id.
    #[cfg(feature = "controller")]
    pub(crate) fn by_id(&self) -> &[(WorkerId, u32)] {
        &self.places
    }

    /// Whether an engine of the list holds several rows, as a data-parallel
    /// engine holds one for each of its ranks ([`Engines`]).
    #[must_use]
    pub(crate) fn has_ranks(&self) -> bool {
        !self.engine_ends.is_empty()
    }

    /// The workers of the engines a retry tried, over the lists of one
    /// decision: `tried` as its host named them, and behind them the id of
    /// every other row of an engine that holds a tried worker's row
    /// ([`Engines`]), each once and each list read by its own engines. A
    /// retry that names one rank of a data-parallel engine so names them
    /// all: its ranks share the engine a failed attempt reached. A single
    /// request hands its one list, a pair its two and an encode request
    /// its three.
    ///
    /// Only a list where an engine holds several rows is read
    /// ([`Self::has_ranks`]). `None` where `lists` holds no such list: the
    /// request's own list stands, and `whole` is not asked. Else `whole`
    /// hands the list that is written and returned. It is asked once, and
    /// what its list held is not kept.
    ///
    /// An id a list does not hold stays as it was named and adds nothing
    /// there: that list says nothing of its engine. Where two rows of a
    /// list carry one id, no id has a place in it ([`Self::place_of`]) and
    /// it adds nothing.
    ///
    /// One binary search for each tried id in each list read, and nothing
    /// allocated once the list `whole` hands has grown: what a retry pays.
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
    /// states ([`Self::with_fixed_facts`]). A list no worker of which states
    /// anything keeps no column, and each of its workers states nothing.
    /// The demands are judged as they are handed: a caller that judges a
    /// prefill side's list hands them through [`Demands::held_by`].
    ///
    /// The answer is the last of the demands the workers left out failed
    /// first, in the order a host answers for them ([`UnmetDemand`]): the
    /// stage a list the demands leave nobody is shed under. `None` where
    /// every worker judged meets them.
    ///
    /// The half of the records no request changes is read alone: no worker
    /// object is read, and nothing is allocated once `kept` has grown to
    /// the list.
    ///
    /// A list whose workers state different things keeps its kinds of
    /// worker, made once with the records: the workers that state one
    /// thing are one kind. The demands are judged once a kind there, and
    /// no row is judged. Of every place, where one kind meets the demands
    /// its places are copied as the list keeps them, and where several do
    /// each row's kind is read. Of `among`, a kind is judged at the first
    /// of those places that is of it, and each place is kept by its row's
    /// kind: no more judgements than places. A list of one kind keeps
    /// none, and neither does a list of more than 64 kinds: its rows are
    /// judged one by one. A build with debug assertions holds the kinds'
    /// answer to that walk.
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

    /// [`Self::meeting`] of every place for a caller that holds the places
    /// it is handed, as a call held to the workers that meet its request's
    /// demand does: the places and the answer are that judgement's. Where
    /// one kind of worker alone meets the demands, its places are lent as
    /// the list keeps them, for as long as the records are borrowed
    /// ([`HeldPlaces::Lent`]): the hold allocates nothing, copies no place
    /// and writes nothing, and a pick among them finds their key by where
    /// they stand ([`Self::key_at`]). Any other places are written into a
    /// list of the caller's own. No places where no worker meets the
    /// demands.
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

    /// The rotation key the list keeps of the set of its rows at `places`,
    /// where they are every row of one kind of its workers, in the list's
    /// order: the places [`Self::meeting`] keeps of every place where one
    /// kind alone meets the demands. It is the key a pass that kept those
    /// rows folds of them ([`RoundRobin::set_key`]), folded once with the
    /// list's kinds, so a pick among those places turns their set with no
    /// row folded. So does a label cut's pick, by the key made with the
    /// cut ([`Self::cut_at`]).
    ///
    /// `None` for any other places, and for a list that keeps no kinds:
    /// whoever turns such a set folds its key from the rows.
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
    /// entry ([`LeastStated`]): one judgement for the list, and no row
    /// read. It is what [`Self::meeting`] answers `None` for over every
    /// place, and so over any places among them. `false` says nothing:
    /// workers that state different things may each meet the demands, and
    /// that walk then judges them. The demands are judged as they are
    /// handed, as the walk judges them. A build with debug assertions
    /// holds the entry's word to the walk.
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
    /// `mask`, a mask a binding of the records' document holds its workers
    /// to ([`Engine::hold_to_labels`]): the list's own cut, ascending,
    /// where the request is held to no place yet (`among`), and else the
    /// places of `among` that are of the cut, in its order, written into
    /// `kept`. A worker is judged by the bits its record holds
    /// ([`Candidate::labels`]), cut once a list from its registration's
    /// labels: no row is read here.
    ///
    /// No place for a mask the document holds no binding to: a list's
    /// records are made under one document, with the engine's value of the
    /// list under that document, and read under it alone.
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

    /// The list's own cut at `at`, ascending: the places whose worker
    /// carries every label selector of one mask, the one at that place
    /// among the document's masks ([`Engine::label_masks`]). The cuts are
    /// made in that order, once a list. With it, the rotation key of the
    /// set of the cut's every row: the key a whole decision held to the
    /// cut turns by where it keeps every row of it. `None` past the last
    /// mask.
    pub(crate) fn cut_at(&self, at: u8) -> Option<(&[u32], u64)> {
        let cut = self.carrying.get(usize::from(at))?;
        Some((&cut.places, cut.key))
    }

    /// The generation of the document the records were read under. Records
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
    /// rows and the list's key ([`Scratch::whole`]). The one place a front
    /// states the word.
    #[inline]
    fn say_whole(&self, rows: &[Candidate], scratch: &mut Scratch) {
        scratch.whole(rows, self.whole_key);
    }

    /// Every worker's record for one decision, written into `rows` in the
    /// list's order, and the pool's facts beside them. A record's position
    /// is the worker's place in `workers`, which is the list these records
    /// were made from.
    ///
    /// Read on the worker object at this call and kept nowhere ([`Live`]):
    /// a worker's status, its circuit breaker, its overload and liveness
    /// vetoes and its count of requests in flight. A pair's or an encode
    /// request's decision whose every list is wholly available, under a
    /// binding nothing of which reads a count, reads none of them: its
    /// records are written ready.
    ///
    /// A worker's load report with its sample's instant is the one the
    /// decision's snapshot holds, and never another snapshot's. Where the
    /// list holds the rows of that snapshot, the report is copied from
    /// them. Where it does not, one decision converts the list's reports
    /// and leaves the rows for the decisions behind it, and every other
    /// decision looks up each worker's address in its own snapshot and
    /// converts the report into `rows`, waiting for nothing: the list's
    /// claim is taken by one compare and exchange, never waited for. A
    /// decision that began no later than the one that converted the list's
    /// rows leaves them in place. A worker the snapshot holds no report
    /// of carries none, and the pool facts say whether every worker
    /// carries one ([`PoolFacts::reported`]). The report's age is this
    /// decision's.
    ///
    /// Left for the caller to write where it holds them: the pair class
    /// (zero), the two admission bits (open) and the session key's pin.
    ///
    /// No lock is waited for here beyond what a read of a worker object takes.
    /// Nothing is allocated once `rows` has grown to the list. The one
    /// exception is the conversion: one allocation, by one decision, at
    /// most once a published snapshot a list.
    ///
    /// The facts borrow the records and what `live` borrows, the list's own
    /// word among it. The rows borrow their buffer alone.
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
    /// of a pair between its decisions ([`KeptRows`]). Where the rows that
    /// stand there are the ones this decision would copy, none is copied
    /// ([`Self::write_over`]): a decision at rest behind one at rest
    /// writes the age of each report and reads no worker, and one read
    /// whole behind one read whole writes what each worker object says
    /// over its row.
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
    /// Rows stand for a write of their own kind alone: one at rest behind
    /// one that read its workers, and the other way round, is a whole one.
    /// A row written at rest reads ready and carries the copy's counts,
    /// which only the copy puts back behind a read of the workers.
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
    /// Where they are this decision's own, copied from the rows it would
    /// copy now and carrying the counts it reads, the copied half stands:
    /// what each worker's own state says, or its object where the list
    /// hands no states ([`Self::counted`]), is written over it in place,
    /// and no row is copied. So is the report's age, where the decision
    /// stamps one ([`Live::of_front`]), which is asked once a list
    /// ([`Self::reported_over`]). Every other write is the whole
    /// one, and names its rows in `stands` before it writes them: rows cut
    /// short by an unwinding read are too few for their list, and are
    /// written whole again.
    ///
    /// `KEEPS` is whether the buffer keeps its rows between writes. One
    /// that does not is never asked what stands in it: its write is
    /// compiled as the whole one alone.
    ///
    /// `REST` is whether the decision's records are written at rest
    /// ([`Live::rested_where`]): asked once a list, so neither form's loop
    /// over the rows asks it of a row. A row written at rest takes its
    /// counts from the copy and reads ready, so rows stand at rest only
    /// behind a write at rest, which the buffer's one writer sees to
    /// ([`Self::write_kept`]): they hold what this write would put there,
    /// and the report's age alone is written over them. Where the decision
    /// stamps none, nothing is: the rows are left as they stand.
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
                                Some(state) => live.write_counted(state, worker.as_ref(), &mut row),
                                None => live.write::<REST>(worker.as_ref(), &mut row),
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

    /// [`Self::write_over`]'s write from `reported`, the list's rows of
    /// the decision's snapshot: the part of it that stamps a report's age,
    /// compiled with the stamp where `AGED` and with none where not.
    ///
    /// Its caller asks once a list whether the decision stamps one
    /// ([`Live::stamps`]). A decision that does runs the rows' loops as
    /// they always stood, and one that does not asks no row. `of` is the
    /// word of the rows this write leaves standing, and `counted` are the
    /// list's states where it hands them ([`Self::counted`]). Rows at rest
    /// that stand are left as they are where no age is stamped.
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
    /// Only over rows that stand ([`Standing`]). Where `rows` holds the
    /// rows this decision would copy, carrying the counts it reads, what
    /// each place's worker object says and its report's age are written
    /// over the row at the place, as the whole write writes them over
    /// every row. A row at no place keeps what the write before left on
    /// it: its copied half is this decision's own, and what a worker
    /// object said and the report's age are an earlier decision's. The
    /// pass that decides a request held to places asks its one test of
    /// the rows at them, or opens its stages' set with them, and its two
    /// looks at the list read the rows at the places alone: whether a row
    /// is over its thresholds or doubted, where a hard filter refuses
    /// every place, and whether every report is current, where the
    /// decision would be taken by rank. So under the profiles this write
    /// is asked for, no test, no stage and neither look reads an older
    /// row ([`Engine::folds`]). The next write that reads such a
    /// row writes those values over it first, as every write over rows
    /// that stand does.
    ///
    /// Every other write is the whole one, which leaves its rows standing
    /// for the decisions behind it: a thread's first over a list, the
    /// first under a new snapshot of reports, which converts them, and
    /// one that reads another count of sessions than the rows carry. So
    /// is the write of a decision held to more than a third of its list
    /// ([`Self::HELD_PART`]): there the whole write's sweep is the cheaper
    /// one.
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
        let source = match live.loads {
            Some(loads) => self
                .reported
                .load()
                .as_deref()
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
        (rows.as_mut_slice(), self.facts(live, reported))
    }

    /// The list's rows with the reports of `loads` written, where the
    /// calling decision is the one that converts them: it found that the
    /// list holds none of its snapshot (`held` is what it read of the
    /// slot). `None` where it is not the one, and writes its own records
    /// from its own snapshot.
    ///
    /// **A conversion is paid for.** `looked_up` is how many reports the
    /// calling decision looks up where the list holds no rows of its
    /// snapshot: all of them for a whole write, the few it asked about for
    /// a draw. They are counted under the claim, and the decision converts
    /// where the count has reached the list's length ([`LookUps`]).
    ///
    /// **One decision converts a snapshot.** The decision takes the
    /// list's claim first, by one compare and exchange. Another decision
    /// that meets the same snapshot meanwhile finds the claim taken,
    /// converts nothing, allocates nothing and waits for nothing. The
    /// claim is given back when the conversion ends, also where it
    /// unwinds. Under the claim the slot is read again: where the rows of
    /// this snapshot were left since `held` was read, they are taken as
    /// they are.
    ///
    /// A decision that began no later than the decision that converted
    /// the list's rows holds a snapshot no newer than theirs, and does not
    /// replace them. That holds for the rows it read as `held` and for the
    /// rows it finds under the claim, where another decision left them
    /// since: it converts nothing and counts nothing.
    ///
    /// The conversion is one look-up of each worker's address in the
    /// snapshot, one conversion of each report, and one allocation of the
    /// rows, left in the slot by one atomic store of the whole value. It
    /// is the one allocation a decision over records makes once its
    /// thread's buffer has grown: at most once a published snapshot a
    /// list, by one decision.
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
        let rows = self
            .fixed
            .iter()
            .zip(workers)
            .map(|(fixed, worker)| {
                let mut row = *fixed;
                all &= report_into(worker.as_ref(), loads, live.clock, &mut row);
                row
            })
            .collect();
        // The list's signal cells stand with its rows: one conversion a
        // snapshot makes both, under a document a stage of which reads one.
        let mut cells = SignalCells::default();
        if !self.signals.is_empty() {
            self.write_cells(workers, loads, live.clock, &mut cells);
        }
        let multi_ranks = build_multi_rank_spill(&self.ids, workers, loads, live.clock);
        let converted = Arc::new(Reported {
            snapshot: Arc::downgrade(loads),
            since_micros: live.now_micros,
            rows,
            all,
            cells,
            multi_ranks,
            serial: serial(),
        });
        self.reported.store(Some(Arc::clone(&converted)));
        self.conversions.fetch_add(1, Ordering::Relaxed);
        drop(claim);
        Some(converted)
    }

    /// Decision-time multi-rank spill map for this pool under `live.loads`,
    /// returning `None` in one branch whenever `loads` carries no aggregated
    /// multi-rank worker.
    #[inline]
    pub(crate) fn multi_rank_spill(
        &self,
        workers: &[Arc<dyn Worker>],
        live: &Live<'_>,
    ) -> Option<Arc<MultiRankSpill>> {
        let loads = live.loads.filter(|loads| loads.has_multi_rank())?;
        let held = self.reported.load();
        if let Some(reported) = held.as_ref().filter(|reported| reported.is_of(loads)) {
            return reported.multi_ranks.clone();
        }
        build_multi_rank_spill(&self.ids, workers, loads, live.clock)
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
    /// The worker's report is read from the list's rows where the list
    /// holds those of the decision's snapshot, and by one look-up of the
    /// worker's address in the snapshot where it does not. A read of one
    /// record converts no other worker's report, and asks no worker
    /// whether the list stands: it reads its own worker's object, as it
    /// always did. A question of every worker would cost it more than
    /// that one read, and a list that is only ever read record by record
    /// keeps no answer a read could take.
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

    /// Writes into `cells` the list's signal cells as the reports of
    /// `loads` state them: one cell a worker a signal the document
    /// declares, by the worker's place in the list, each sample instant on
    /// `clock`. A report's values are written as a record states them
    /// ([`write_signals`]): made by the crate's one conversion, under the
    /// signal's own unit, and in range. A worker the snapshot holds no
    /// report of, and a name its report does not state, keep a cell with
    /// no value. So does a worker whose report is not its whole
    /// ([`whole`]): the worker object says how many ranks it stands for
    /// ([`stated_ranks`]).
    ///
    /// The cells are what this snapshot's reports state and nothing more:
    /// no value of an earlier snapshot is kept.
    fn write_cells(
        &self,
        workers: &[Arc<dyn Worker>],
        loads: &LoadSnapshot,
        clock: &DecisionClock,
        cells: &mut SignalCells,
    ) {
        cells.blank(self.fixed.len(), self.signals.len());
        for (fixed, worker) in self.fixed.iter().zip(workers) {
            let Some((report, sampled_at)) = loads.report_or_kept(worker.url()) else {
                continue;
            };
            let ranks = || stated_ranks(&worker.metadata().spec);
            let (columns, position) = (&self.signals, fixed.position);
            write_signals(report, sampled_at, ranks, columns, clock, position, cells);
        }
    }

    /// The list's signal cells for one decision, held for it: the cells of
    /// the decision's snapshot ([`Self::write_cells`]), and `None` under no
    /// snapshot, where every worker reads no value.
    ///
    /// For a decision whose profile reads a signal, under a document a
    /// stage of which does. The cells are the list's own where the list
    /// holds the rows of the decision's snapshot. Where it does not, this
    /// decision converts the list's reports, as one that writes every
    /// record does ([`Self::write`]), and the decisions behind it read
    /// what it left. A decision that is not the one to convert (another
    /// holds the list's claim, or this one began no later than the
    /// decision that converted the list's rows) writes the cells of its
    /// own snapshot into the calling thread's buffer and waits for
    /// nothing.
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
        self.write_cells(workers, loads, live.clock, &mut own);
        Some(HeldCells(Cells::Own(own)))
    }
}

/// Whether `report` states the whole of its worker object, which stands
/// for `ranks()` ranks ([`stated_ranks`]): what a named value of the
/// worker is made of. A list's cells take no named value of any other
/// report ([`PoolRecords::write_cells`]), and a stage is told none
/// ([`stated_signals`]).
///
/// A report that counts more ranks than it lists is not the whole, as a
/// partial answer: the ranks it leaves out state nothing. A report of
/// several rows is the whole where it lists as many ranks as the object
/// stands for, and under no other count. A worker's pushed report counts
/// the rows it holds, so its own count does not say that a rank is still
/// to report: the object's registration does. An object that registers a
/// rank or states no width stands for one rank, so no report of several
/// rows is read of it.
///
/// A report of one row is read as the worker's whole, whatever the object
/// stands for, and `ranks` is not asked. So the first record of an object
/// of several ranks is read as the worker's own until a second rank's
/// record stands beside it.
///
/// Each rank's entry states its own sample instant where the load monitor
/// wrote it, and the conversion dates each rank's values by it
/// ([`signal_values`]). A pushed record replaces its own rank's entry and
/// dates that entry alone, so a rank that stopped reporting keeps its last
/// values under its own last sample, and a maximum age ends the worker's
/// value there. The worker's value is made of its ranks' as the signal
/// declares, under the oldest sample among them.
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
    /// The cells held: one cell a worker a signal the document declares,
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

    /// Writes into `row` the record of the worker `fixed` is the fixed
    /// half of: from the list's rows of the decision's snapshot where the
    /// list holds them, and by a look-up of the worker's own report where
    /// it does not. What the worker object says is read here either way,
    /// or written ready by a decision whose records rest
    /// ([`Live::object_as`]), or by one whose list stands, which reads the
    /// count of the worker's own state.
    ///
    /// Whether the decision's records rest is asked here, once a record:
    /// a caller that holds the answer writes without the question
    /// ([`Self::write_as`]).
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
            .and_then(|reported| reported.rows.get(at));
        let state = if REST { None } else { self.state_at(at) };
        match reported {
            Some(reported) => {
                *row = *reported;
                self.live.object_as::<REST>(state, worker.as_ref(), row);
                self.live.age(row);
            }
            None => {
                *row = *fixed;
                self.looked_up.set(self.looked_up.get() + 1);
                match state {
                    Some(state) => self.live.write_counted(state, worker.as_ref(), row),
                    None => self.live.write::<REST>(worker.as_ref(), row),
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
/// positions engine after engine, the ranks of one data-parallel engine
/// together in their ranks' order, and each engine's end among them. An
/// engine is the address its ranks share, or a worker's own. Both lists are
/// empty where no engine of the pool holds two rows: nothing is listed, and
/// a decision reads rows alone.
///
/// Each record of `fixed` is written its engine's place among the pool's
/// engines here ([`Candidate::engine`]), in the order each engine's first
/// row stands in the list, which is the order the engines are listed in:
/// on every pool, also on one that lists none, where each row states a
/// place of its own.
fn engines_of(workers: &[Arc<dyn Worker>], fixed: &mut [Candidate]) -> (Box<[u32]>, Box<[u32]>) {
    let mut engine_of: FxHashMap<&str, usize> = FxHashMap::default();
    let mut engines: Vec<Vec<u32>> = Vec::new();
    for ((worker, row), position) in workers.iter().zip(fixed.iter_mut()).zip(0u32..) {
        let spec = &worker.metadata().spec;
        let address = spec.dp_base_url.as_deref().unwrap_or(&spec.url);
        let engine = *engine_of.entry(address).or_insert(engines.len());
        row.engine = engine as u32;
        match engines.get_mut(engine) {
            Some(rows) => rows.push(position),
            None => engines.push(vec![position]),
        }
    }
    if engines.iter().all(|rows| rows.len() < 2) {
        return (Box::default(), Box::default());
    }
    let mut rows = Vec::with_capacity(workers.len());
    let mut ends = Vec::with_capacity(engines.len());
    for mut engine in engines {
        engine.sort_by_key(|&position| fixed.get(position as usize).map(|row| row.dp_rank));
        rows.extend(engine);
        ends.push(rows.len() as u32);
    }
    (rows.into(), ends.into())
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

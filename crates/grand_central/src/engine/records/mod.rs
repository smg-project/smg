mod held_places;
mod kinds;
mod pair_drawn;
mod places;
mod single;
pub(crate) mod vetoes;
pub(crate) mod with_shadow;

#[cfg(feature = "controller")]
use std::sync::OnceLock;
use std::{
    any::Any,
    cell::{Cell, OnceCell, RefCell},
    collections::BTreeMap,
    mem,
    num::NonZeroU64,
    ptr,
    rc::Rc,
    sync::{
        atomic::{AtomicU64, AtomicUsize, Ordering},
        Arc, Weak,
    },
    time::{Duration, Instant},
};

use arc_swap::{ArcSwapOption, Guard};
use parking_lot::Mutex;
use rustc_hash::FxHashMap;
use smg_worker::{
    identity::basic::{BasicWorker, Worker},
    load::state::{load_clock_packed, LoadSnapshot, ScoredRow, ScoredRowTable},
    runtime::{DecodeMembers, PoolRoutingSummary, WorkerRuntime},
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
        Candidate, DecodeKv, Engines, FixedFacts, Health, LoadRow, OverloadRegime, Phase,
        PoolFacts, RequestFacts, Role, WireModes, WorkerId, LOAD_REPORT_CLOCK_HISTORY_MS,
    },
};
use crate::{
    document::spec::AppliedSpec,
    load::{
        load_report::{load_row_of, load_row_regular, sampled_row, signal_values_with_freshness},
        ReportSignals, SignalCells, SignalColumn,
    },
    policies::{least_load::reserve_decode_waits, round_robin::RoundRobin},
};
#[cfg(feature = "controller")]
use crate::{
    store::{GatewayId, Reachability},
    worker_host::reach::{ListReach, WIRE_SETS},
};

/// The fingerprint of the worker's address, so every object registered at one address shares it
/// across a request's attempts and membership changes.
#[must_use]
pub fn worker_id(worker: &dyn Worker) -> WorkerId {
    WorkerId::from_address(worker.url())
}

/// The data-parallel rank `worker`'s registration states, `0` where it states none.
#[must_use]
pub fn worker_rank(worker: &dyn Worker) -> u16 {
    u16::try_from(worker.dp_rank().unwrap_or(0)).unwrap_or(u16::MAX)
}

/// Instants are microseconds since the origin, which [`Self::new`] sets an hour back where the
/// host's clock reaches that far, so a report sampled before the engine started keeps an instant of
/// its own.
#[derive(Debug)]
pub struct DecisionClock {
    origin: Instant,
    /// Packed timestamp from `smg_worker`'s load-clock anchor to `origin`, or `i64::MIN`.
    origin_packed: i64,
    pools: AtomicU64,
}

impl DecisionClock {
    /// A clock whose origin is an hour before now, or now where the host's clock does not reach
    /// back that far.
    #[must_use]
    pub fn new() -> Self {
        let now = Instant::now();
        let history = Duration::from_millis(u64::from(LOAD_REPORT_CLOCK_HISTORY_MS));
        let origin = now.checked_sub(history).unwrap_or(now);
        Self {
            origin,
            origin_packed: load_clock_packed(origin).unwrap_or(i64::MIN),
            pools: AtomicU64::new(0),
        }
    }

    #[must_use]
    #[cfg_attr(
        not(feature = "in-process"),
        expect(dead_code, reason = "the engine over worker lists takes it")
    )]
    pub(crate) fn from_origin(origin: Instant) -> Self {
        Self {
            origin,
            origin_packed: load_clock_packed(origin).unwrap_or(i64::MIN),
            pools: AtomicU64::new(0),
        }
    }

    /// Microseconds from this clock's origin to `at`, saturating at both ends.
    #[must_use]
    pub fn micros(&self, at: Instant) -> u64 {
        u64::try_from(at.saturating_duration_since(self.origin).as_micros()).unwrap_or(u64::MAX)
    }

    #[inline(always)]
    fn micros_from_origin(origin_packed: i64, oldest_packed: i64) -> Option<u64> {
        if oldest_packed == i64::MIN {
            return None;
        }
        let diff = oldest_packed.checked_sub(origin_packed)?;
        Some(if diff <= 0 { 0 } else { (diff as u64) >> 10 })
    }

    #[inline(always)]
    fn micros_from_anchor(&self, oldest_packed: i64) -> Option<u64> {
        if self.origin_packed == i64::MIN {
            return None;
        }
        Self::micros_from_origin(self.origin_packed, oldest_packed)
    }

    #[inline]
    fn membership_epoch(&self) -> u64 {
        self.pools.load(Ordering::Relaxed)
    }

    /// The first pool is number one: an epoch of zero says no membership.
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

/// `None` where no load limit of the role judges the worker.
pub(crate) trait WorkerVerdict: std::fmt::Debug + Send + Sync {
    fn overloaded(&self, role: Role, key: (WorkerId, u16)) -> Option<bool>;
}

/// What one decision reads the live half of its records from: its instant on the engine's clock,
/// the load snapshot, and the request's session key where a stage counts its requests.
#[derive(Clone, Copy, Debug)]
pub struct Live<'a> {
    clock: &'a DecisionClock,
    verdicts: Option<&'a dyn WorkerVerdict>,
    role: Role,
    now_micros: u64,
    loads: Option<&'a Arc<LoadSnapshot>>,
    counted_key: Option<&'a str>,
    row: RowWords,
    unread: bool,
    first_alone: bool,
    word: Option<&'a AtomicU64>,
    rest: bool,
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct RowWords(u8);

impl RowWords {
    const SESSIONS: u8 = 1;
    const UNAGED: u8 = 1 << 1;
    const WINDOW: u8 = 1 << 2;

    #[inline(always)]
    pub(crate) const fn said(sessions: bool, aged: bool, window: bool) -> Self {
        Self((sessions as u8) | ((!aged as u8) << 1) | ((window as u8) << 2))
    }

    #[inline(always)]
    pub(crate) const fn sessions(self) -> bool {
        self.0 & Self::SESSIONS != 0
    }

    #[inline(always)]
    pub(crate) const fn aged(self) -> bool {
        self.0 & Self::UNAGED == 0
    }

    #[inline(always)]
    pub(crate) const fn window(self) -> bool {
        self.0 & Self::WINDOW != 0
    }
}

#[cfg(test)]
thread_local! {
    pub(crate) static RECORDS_WRITTEN: Cell<u32> = const { Cell::new(0) };
    static REPORTS_SUMMED: Cell<u32> = const { Cell::new(0) };
    #[cfg(feature = "controller")]
    static WIRE_CUT_STATS: Cell<(u64, u64)> = const { Cell::new((0, 0)) };
}

#[cfg(feature = "controller")]
const WIRE_CUT_BUDGET_DEFAULT: usize = 1 << 22;
#[cfg(feature = "controller")]
const WIRE_CUT_ADDED_BIT: u32 = 1 << 31;

#[cfg(feature = "controller")]
#[derive(Clone, Copy)]
struct AskingScope {
    gateway: GatewayId,
    wires: Option<WireModes>,
    deferred: bool,
    slices: [(usize, usize); 3],
}

#[cfg(feature = "controller")]
thread_local! {
    static ASKING: Cell<Option<AskingScope>> = const { Cell::new(None) };
    #[cfg(test)]
    static WIRE_CUT_BUDGET: Cell<usize> = const { Cell::new(WIRE_CUT_BUDGET_DEFAULT) };
}

#[cfg(feature = "controller")]
fn wire_cut_budget() -> usize {
    #[cfg(test)]
    {
        WIRE_CUT_BUDGET.get()
    }
    #[cfg(not(test))]
    {
        WIRE_CUT_BUDGET_DEFAULT
    }
}

macro_rules! with_unread {
    ($live:expr, ($engine:expr, $pool:expr, $workers:expr), $facts:expr, $draw:literal, |$f:ident| $body:expr) => {
        if let Some(loads) = $live.unread_loads($pool) {
            $live
                .with_unread_cold::<$draw, _>(($engine, $pool, $workers), loads, $facts, |$f| $body)
        } else {
            let $f = $facts;
            $body
        }
    };
}
pub(crate) use with_unread;

impl<'a> Live<'a> {
    pub(crate) fn decode_kv(
        &self,
        engine: &Engine,
        decode_records: &PoolRecords,
        model: &str,
    ) -> Option<DecodeKv<'a>> {
        if !engine.needs_for_phase(Phase::Decode).loads {
            return None;
        }
        reserve_decode_waits(decode_records.ids.len());
        let loads = self.loads?;
        let pages = loads.decode_pages();
        if pages.is_empty() {
            return None;
        }
        let members = decode_records.decode_members;
        let (mean_active_tokens, pool_rows) = if members.count() > 0 {
            let (mean, matches) = loads.decode_active_kv_mean_for_pool(model, members);
            (mean, if matches { members.count() } else { 0 })
        } else {
            (0, 0)
        };
        Some(DecodeKv {
            pages,
            covered: loads.all_decodes_measured(),
            mean_active_tokens,
            pool_rows,
            unread: None,
        })
    }

    #[inline(always)]
    pub(crate) fn unread_loads(&self, pool: &PoolRecords) -> Option<&'a Arc<LoadSnapshot>> {
        self.loads.filter(|l| pool.regular && l.has_unread())
    }

    #[cold]
    #[inline(never)]
    pub(crate) fn with_unread_cold<const DRAW: bool, R>(
        &self,
        (engine, pool, workers): (&Engine, &PoolRecords, &[Arc<dyn Worker>]),
        loads: &Arc<LoadSnapshot>,
        facts: &mut RequestFacts<'_>,
        run: impl FnOnce(&mut RequestFacts<'_>) -> R,
    ) -> R {
        use super::view::UnreadView;
        let needed = !workers.is_empty() && engine.needs_for_phase(Phase::Single).loads;
        if !needed || !loads.has_unread_for_model(facts.model) {
            return run(facts);
        }
        let held = pool.reported.load();
        let hit = held.as_deref().filter(|r| r.is_of(loads));
        let made = (!DRAW && hit.is_none())
            .then(|| pool.convert(workers, loads, self, &held))
            .flatten();
        let (unread, covered) = match hit.or(made.as_deref()) {
            Some(r) if r.unread.is_empty() => return run(facts),
            Some(r) => (UnreadView::Joined(&r.unread), r.unread_covered),
            None if pool.states.is_empty() => return run(facts),
            None => {
                let raw = UnreadView::Drawn(loads.unread_table(), &pool.states, workers);
                (raw, false)
            }
        };
        let view = DecodeKv {
            covered,
            unread: Some(unread),
            ..Default::default()
        };
        let mut copy = RequestFacts {
            decode_kv: Some(&view),
            ..*facts
        };
        let _loan = engine.lend_on(facts, &copy);
        run(&mut copy)
    }

    #[must_use]
    pub(crate) fn judged_by(mut self, role: Role, verdicts: Option<&'a dyn WorkerVerdict>) -> Self {
        self.role = role;
        self.verdicts = verdicts;
        self
    }

    /// The reads of one decision at `now` on `clock` under `engine`'s spec, with reports from
    /// `loads` and `session_key` as the name the request's key is counted under on a worker object.
    #[must_use]
    pub fn at(
        engine: &Engine,
        clock: &'a DecisionClock,
        now: Instant,
        loads: Option<&'a Arc<LoadSnapshot>>,
        session_key: Option<&'a str>,
    ) -> Self {
        let window = engine.front_rows().window();
        let row = RowWords::said(engine.needs().active_sessions, true, window);
        Self::made(engine, clock, now, loads, session_key, row)
    }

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
            loads,
            counted_key: session_key.filter(|_| needs.session_in_flight),
            row,
            unread: false,
            first_alone: false,
            word: None,
            rest: false,
        }
    }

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

    fn can_rest(&self, stands: impl FnOnce() -> bool) -> bool {
        self.verdicts.is_none() && stands()
    }

    /// Read after any host admission answers are stamped and before live worker state is written
    /// ([`PoolRecords::finish_kept`] or [`PoolRecords::write`]), so a state published during
    /// admission is read by this decision. `stand` must say every list of the decision stands
    /// and no veto is stated beside the rows: rows at rest are written ready.
    #[must_use]
    #[inline(always)]
    pub(crate) fn rested_where(self, stands: bool, stand: impl FnOnce() -> bool) -> Self {
        Self {
            rest: stands && self.can_rest(stand),
            ..self
        }
    }

    pub(crate) const fn rests(&self) -> bool {
        self.rest
    }

    #[must_use]
    pub(crate) fn turning(self, word: &'a AtomicU64) -> Self {
        Self {
            word: Some(word),
            ..self
        }
    }

    #[must_use]
    pub(crate) fn first_alone(self, first_alone: bool) -> Self {
        Self {
            first_alone,
            ..self
        }
    }

    /// A pair's buffers keep the word of their last decision, so a pair's front must state it at
    /// every decision.
    #[must_use]
    pub(crate) fn unread(self, unread: bool) -> Self {
        Self { unread, ..self }
    }

    pub(crate) const fn is_unread(&self) -> bool {
        self.unread
    }

    #[must_use]
    pub(crate) fn for_side(self, role: Role, session_key: Option<&'a str>) -> Self {
        Self {
            role,
            counted_key: session_key,
            ..self
        }
    }

    /// The decision's instant on the engine's clock, as the request's facts carry it.
    #[must_use]
    pub fn now_micros(&self) -> u64 {
        self.now_micros
    }

    /// States the decision's clock, and whether its snapshot may hold an estimate.
    #[inline(always)]
    pub(crate) fn date(&self, facts: &mut RequestFacts<'_>) {
        facts.now_micros = self.now_micros;
        facts.estimates = self
            .loads
            .is_some_and(|loads| loads.has_placeholder_waiting());
    }

    #[inline(never)]
    fn write<const REST: bool>(&self, worker: &Arc<dyn Worker>, row: &mut Candidate) -> bool {
        self.object_as::<REST>(None, worker.as_ref(), row);
        self.report_and_age(worker, row)
    }

    #[inline(never)]
    fn write_counted(
        &self,
        state: &WorkerRuntime,
        worker: &Arc<dyn Worker>,
        row: &mut Candidate,
    ) -> bool {
        self.object_as::<false>(Some(state), worker.as_ref(), row);
        self.report_and_age(worker, row)
    }

    #[inline(always)]
    fn report_and_age(&self, worker: &Arc<dyn Worker>, row: &mut Candidate) -> bool {
        let window = self.row.window();
        let reported = self
            .loads
            .is_some_and(|loads| report_into(worker, loads, self.clock, row, window));
        self.stamp(row);
        reported
    }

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

    #[inline(always)]
    const fn counts_sessions(&self) -> bool {
        self.counted_key.is_some() || self.row.sessions()
    }

    #[inline(always)]
    fn state_as(state: &WorkerRuntime, row: &mut Candidate) {
        #[cfg(test)]
        RECORDS_WRITTEN.with(|written| written.set(written.get() + 1));
        (row.health, row.in_flight) = state_stated(state);
    }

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
        } else if AGED {
            self.stamp_states(rows, states);
        } else {
            for (row, state) in rows.iter_mut().zip(states) {
                Self::state_as(state.as_ref(), row);
            }
        }
    }

    #[inline(never)]
    fn stamp_states(&self, rows: &mut [Candidate], states: &[Arc<WorkerRuntime>]) {
        for (row, state) in rows.iter_mut().zip(states) {
            Self::state_as(state.as_ref(), row);
            self.stamp(row);
        }
    }

    #[inline(always)]
    const fn stamps(&self) -> bool {
        self.row.aged()
    }

    /// Writes `row`'s report age ([`Self::stamp`]) where the decision
    /// stamps one ([`Self::stamps`]), asked once a record: for a record a
    /// draw writes ([`Singly::write_as`]) and for one [`PoolRecords::read`]
    /// copies from the list's rows of its snapshot.
    #[inline]
    fn age(&self, row: &mut Candidate) {
        if self.stamps() {
            self.stamp(row);
        }
    }

    #[inline]
    fn stamp(&self, row: &mut Candidate) {
        if let Some(load) = &mut row.load {
            load.report_age_ms = report_age_ms(self.now_micros, row.load_sampled_at_micros);
        }
    }
}

#[inline(always)]
fn report_age_ms(now_micros: u64, sampled_at_micros: u64) -> u32 {
    let max_micros = u64::from(u32::MAX) * 1_000;
    let micros = now_micros.saturating_sub(sampled_at_micros).min(max_micros);
    (micros / 1_000) as u32
}

#[inline(always)]
fn state_stated(state: &WorkerRuntime) -> (Health, u32) {
    let ready = Health {
        healthy: true,
        ..Health::default()
    };
    (ready, u32::try_from(state.load()).unwrap_or(u32::MAX))
}

#[inline(always)]
pub(crate) fn object_stated(worker: &dyn Worker) -> (Health, u32) {
    let state = worker.routing_state();
    let held = !state.can_execute;
    let health = Health {
        healthy: state.healthy,
        breaker_open: held,
        stalled: state.stalled || held,
        draining: !state.healthy && worker.status() == WorkerStatus::Draining,
        overloaded: state.overloaded,
    };
    (health, u32::try_from(state.load).unwrap_or(u32::MAX))
}

#[inline(always)]
fn apply_scored_row(scored: &ScoredRow, sampled_at_micros: u64, row: &mut Candidate) {
    if row.role == Role::Decode {
        row.decode_slot = scored.decode_slot;
    }
    row.load = Some(load_row_of(
        &scored.summary,
        row.role,
        scored.summary.source.into(),
    ));
    row.load_sampled_at_micros = sampled_at_micros;
    row.load_publication = scored.publication.get();
}

#[inline(always)]
fn apply_scored_row_regular<const STAMPS: bool>(
    scored: &ScoredRow,
    sampled_at_micros: u64,
    now_micros: u64,
    row: &mut Candidate,
) {
    let report_age_ms = if STAMPS {
        report_age_ms(now_micros, sampled_at_micros)
    } else {
        0
    };
    row.load = Some(load_row_regular(&scored.summary, report_age_ms));
    row.load_sampled_at_micros = sampled_at_micros;
    row.load_publication = scored.publication.get();
}

/// `worker`'s scored row. The running window its snapshot keeps, scored or not, goes into `row`.
#[inline(never)]
fn windowed_row<'l>(
    state: Option<&Arc<WorkerRuntime>>,
    worker: &Arc<dyn Worker>,
    loads: &'l LoadSnapshot,
    row: &mut Candidate,
) -> Option<&'l ScoredRow> {
    let (found, window) = loads.scored_row_and_window(state.map(|s| s.load_key()), worker.as_ref());
    row.running_window = window.map_or(row.running_window, u32::from);
    found
}

#[cold]
#[inline(never)]
fn report_into_slow(
    worker: &Arc<dyn Worker>,
    loads: &LoadSnapshot,
    clock: &DecisionClock,
    row: &mut Candidate,
) -> bool {
    let Some((sample, slot)) = loads.scored_for(worker.as_ref()) else {
        return false;
    };
    if row.role == Role::Decode {
        row.decode_slot = slot;
    }
    #[cfg(test)]
    REPORTS_SUMMED.set(REPORTS_SUMMED.get() + 1);
    let (load, sampled_at_micros) = stated_report(sample.load, sample.sampled_at, row.role, clock);
    row.load = Some(load);
    row.load_sampled_at_micros = sampled_at_micros;
    row.load_publication = sample.publication;
    true
}

/// Writes `worker`'s report into `row` and returns whether it found one.
/// One lookup takes the current report or the last one kept after a failed
/// fetch, with its publication number ([`LoadSnapshot::scored_row_for`]). A
/// decode worker's row takes its decode position too. The decision sets its
/// age ([`Live::age`]).
#[inline]
fn report_into(
    worker: &Arc<dyn Worker>,
    loads: &LoadSnapshot,
    clock: &DecisionClock,
    row: &mut Candidate,
    window: bool,
) -> bool {
    let scored = if window {
        windowed_row(None, worker, loads, row)
    } else {
        loads.scored_row_for(worker.as_ref())
    };
    let Some(scored) = scored else {
        return false;
    };
    let Some(sampled_at_micros) = clock.micros_from_anchor(scored.oldest_packed) else {
        return report_into_slow(worker, loads, clock, row);
    };
    apply_scored_row(scored, sampled_at_micros, row);
    true
}

pub(crate) fn stated_role(spec: &WorkerSpec) -> Role {
    Role::from(spec.worker_type)
}

pub(crate) fn stated_rank(spec: &WorkerSpec) -> u16 {
    u16::try_from(spec.dp_rank.unwrap_or(0)).unwrap_or(u16::MAX)
}

pub(crate) fn stated_ranks(spec: &WorkerSpec) -> usize {
    match (spec.dp_rank, spec.dp_size) {
        (None, Some(width)) => width.max(1),
        _ => 1,
    }
}

#[inline]
pub(super) fn stated_report(
    report: &WorkerLoadResponse,
    sampled_at: Instant,
    role: Role,
    clock: &DecisionClock,
) -> (LoadRow, u64) {
    let (row, oldest) = sampled_row(report, role, sampled_at, report.source.into());
    (row, clock.micros(oldest))
}

fn write_signals(
    report: &WorkerLoadResponse,
    (sampled_at, rank_fresh_at): (Instant, Option<&[Option<Instant>]>),
    ranks: impl FnOnce() -> usize,
    columns: &[SignalColumn],
    clock: &DecisionClock,
    position: u32,
    cells: &mut SignalCells,
) -> bool {
    if !whole(report, ranks) {
        return false;
    }
    signal_values_with_freshness(
        report,
        columns,
        sampled_at,
        rank_fresh_at,
        |column, unit, value, at| {
            column.write(cells, position, unit, value, clock.micros(at));
        },
    );
    true
}

pub(super) fn stated_signals<'c>(
    report: &WorkerLoadResponse,
    at: (Instant, Option<&[Option<Instant>]>),
    ranks: usize,
    columns: &[SignalColumn],
    clock: &DecisionClock,
    cells: &'c mut SignalCells,
) -> ReportSignals<'c> {
    cells.blank(1, columns.len());
    if !write_signals(report, at, || ranks, columns, clock, 0, cells) {
        return ReportSignals::NONE;
    }
    ReportSignals::new(cells.row(0).unwrap_or_default())
}

#[derive(Debug)]
struct Reported {
    /// Named and not held, so the snapshot's place in memory is never taken by a later snapshot and
    /// the rows are never taken for another snapshot's.
    snapshot: Weak<LoadSnapshot>,
    since_micros: u64,
    rows: Box<[Candidate]>,
    all: bool,
    unread: Box<[Option<(u32, u8)>]>,
    unread_covered: bool,
    cells: SignalCells,
    /// The number these rows are known by ([`serial`]): what a thread's
    /// rows name them by where they were copied from them ([`Standing`]).
    serial: NonZeroU64,
}

impl Reported {
    #[inline]
    fn is_of(&self, loads: &Arc<LoadSnapshot>) -> bool {
        ptr::eq(self.snapshot.as_ptr(), Arc::as_ptr(loads))
    }

    /// A decision that began no later than the conversion holds a snapshot no newer than these
    /// rows.
    #[inline]
    fn outlasts(&self, now_micros: u64) -> bool {
        now_micros <= self.since_micros
    }
}

#[derive(Debug)]
struct Cut {
    mask: u64,
    places: Box<[u32]>,
    #[cfg(feature = "in-process")]
    bits: Box<[u64]>,
    key: u64,
}

#[cfg(feature = "controller")]
#[derive(Debug)]
struct WireCuts {
    or_wires: u8,
    places: Box<[u32]>,
    bits: Box<[u64]>,
    any: Box<[[(u32, u32); WIRE_SETS as usize]]>,
    by_owner: FxHashMap<(GatewayId, u32), (u32, u32)>,
    bits_at: FxHashMap<(u32, u32), usize>,
}

#[cfg(feature = "controller")]
enum WireCutHit<'a> {
    Borrow(&'a [u32]),
    Added(&'a [u32], &'a [u32]),
}

#[cfg(feature = "controller")]
pub(crate) struct AskingGuard(Option<AskingScope>);

#[cfg(feature = "controller")]
impl Drop for AskingGuard {
    fn drop(&mut self) {
        ASKING.set(self.0);
    }
}

#[cold]
#[inline(never)]
fn cuts_of(fixed: &[Candidate], masks: Vec<u64>) -> Box<[Cut]> {
    masks
        .into_iter()
        .map(|mask| {
            let carries = |row: &&Candidate| row.labels & mask == mask;
            let places: Box<[u32]> = fixed
                .iter()
                .filter(carries)
                .map(|row| row.position)
                .collect();
            #[cfg(feature = "in-process")]
            let bits = {
                let mut words = vec![0u64; fixed.len().div_ceil(64)];
                for &r in &places {
                    if let Some(w) = words.get_mut(r as usize / 64) {
                        *w |= 1 << (r as usize % 64);
                    }
                }
                words.into()
            };
            let key = RoundRobin::set_key(fixed, &places);
            Cut {
                mask,
                places,
                #[cfg(feature = "in-process")]
                bits,
                key,
            }
        })
        .collect()
}

type Held = Guard<Option<Arc<Reported>>>;

/// One list of worker objects as the engine reads it: records built once per membership, and the
/// list's reports as one load snapshot holds them.
#[derive(Debug)]
pub struct PoolRecords {
    fixed: Box<[Candidate]>,
    regular: bool,
    ids: Box<[WorkerId]>,
    demand_facts: Option<Box<[DemandFacts]>>,
    least: LeastStated,
    kinds: Option<Kinds>,
    places: Places,
    carrying: Box<[Cut]>,
    #[cfg(feature = "controller")]
    wire_cuts: OnceLock<Box<WireCuts>>,
    engine_rows: Box<[u32]>,
    engine_ends: Box<[u32]>,
    number: u32,
    generation: u64,
    signals: Arc<[SignalColumn]>,
    reported: ArcSwapOption<Reported>,
    /// Pointer of the snapshot stored in `reported`, so unconverted draws skip `ArcSwap::load`.
    reported_snapshot: AtomicUsize,
    converting: Mutex<()>,
    conversions: AtomicU64,
    serial: NonZeroU64,
    summary: Option<Arc<PoolRoutingSummary>>,
    decode_members: DecodeMembers,
    /// The word shifted left by eight, with the remaining skips in the low eight bits. Zero from
    /// the build, because the word starts at one.
    #[cfg(feature = "in-process")]
    lost: AtomicU64,
    no_draw_before: AtomicU64,
    whole_key: u64,
    /// A worker's state is not swapped once it can take a request, so this handle stays its own.
    /// Empty where any worker of the list is not the worker crate's own type or keeps no state.
    states: Box<[Arc<WorkerRuntime>]>,
}

impl PoolRecords {
    /// The records of `workers` under `spec` on `clock`, with no fixed facts given beyond each
    /// worker object.
    #[must_use]
    pub fn new(workers: &[Arc<dyn Worker>], spec: &AppliedSpec, clock: &DecisionClock) -> Self {
        Self::with_fixed_facts(workers, spec, clock, |_| FixedFacts::default())
    }

    /// Like [`Self::new`], with each worker's [`FixedFacts`] taken from `facts_of`, called once per
    /// worker.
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
                    dp_rank: stated_rank(spec),
                    dp_size: u16::try_from(spec.dp_size.unwrap_or(1)).unwrap_or(u16::MAX),
                    wire_modes: WireModes::from(spec.connection_mode),
                    engine_kind: listed.map_or(0, |listed| listed.engine_kind),
                    labels: listed.map_or(0, |listed| listed.labels),
                    vision: facts.vision,
                    // No admission window is the record's to know: both bits read open, and a
                    // caller that holds a window writes its own.
                    has_capacity: true,
                    has_room: true,
                    key: address.0 as u32,
                    ..Candidate::default()
                }
            })
            .collect();
        if spec.engine().front_rows().window() {
            for (row, worker) in fixed.iter_mut().zip(workers) {
                row.running_window = worker.metadata().running_window.map_or(0, u32::from);
            }
        }
        let ids: Box<[WorkerId]> = fixed.iter().map(|row| row.id).collect();
        let places = Places::of(&ids);
        let (engine_rows, engine_ends) = engines_of(workers, &mut fixed);
        let masks = spec.engine().label_masks();
        let carrying = if masks.is_empty() {
            Box::default()
        } else {
            cuts_of(&fixed, masks)
        };
        let number = clock.next_pool();
        let states: Option<Box<[Arc<WorkerRuntime>]>> = workers
            .iter()
            .map(|worker| {
                // Not `as_any`: a host's type around a worker of the crate's keeps its own count.
                let object: &dyn Any = &**worker;
                object.downcast_ref::<BasicWorker>()?.runtime_state()
            })
            .collect();
        let column = demand_facts.as_deref().unwrap_or_default();
        let stated = |(place, row): (usize, &Candidate)| {
            let facts = column.get(place).copied().unwrap_or_default();
            (row.vision, facts)
        };
        let least = LeastStated::of(fixed.iter().enumerate().map(stated));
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
            places,
            carrying,
            #[cfg(feature = "controller")]
            wire_cuts: OnceLock::new(),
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
            reported_snapshot: AtomicUsize::new(0),
            converting: Mutex::new(()),
            conversions: AtomicU64::new(0),
            serial: serial(),
            summary: None,
            decode_members: DecodeMembers::default(),
            #[cfg(feature = "in-process")]
            lost: AtomicU64::new(0),
            no_draw_before: AtomicU64::new(0),
        }
    }

    pub(crate) fn set_summary(&mut self, summary: &Arc<PoolRoutingSummary>) {
        debug_assert_eq!(summary.len(), self.fixed.len());
        self.decode_members = summary.decode_members();
        if !self.states.is_empty() {
            self.summary = Some(Arc::clone(summary));
        }
    }

    pub(crate) fn set_decode_members(&mut self, members: DecodeMembers) {
        self.decode_members = members;
    }

    #[inline]
    fn counted(&self) -> Option<&[Arc<WorkerRuntime>]> {
        self.summary
            .as_ref()?
            .all_available()
            .then_some(&*self.states)
    }

    #[inline]
    pub(crate) fn stands(&self) -> bool {
        match &self.summary {
            Some(summary) => summary.all_available(),
            None => self.fixed.is_empty(),
        }
    }

    #[cfg(feature = "in-process")]
    #[inline]
    pub(crate) fn both_stand(&self, other: &Self) -> bool {
        match (&self.summary, &other.summary) {
            (Some(a), Some(b)) => PoolRoutingSummary::all_available_in([a, b]),
            _ => self.stands() && other.stands(),
        }
    }

    #[cfg(feature = "in-process")]
    #[inline]
    pub(crate) fn all_three_stand(&self, second: &Self, third: &Self) -> bool {
        match (&self.summary, &second.summary, &third.summary) {
            (Some(a), Some(b), Some(c)) => PoolRoutingSummary::all_available_in([a, b, c]),
            (Some(_), None, Some(_)) => second.stands() && self.both_stand(third),
            (None, Some(_), Some(_)) => self.stands() && second.both_stand(third),
            _ => self.both_stand(second) && third.stands(),
        }
    }

    #[cfg(feature = "in-process")]
    pub(crate) const LOST_SKIPS: u64 = 0xFF;

    /// The take is a plain store of the loaded value less one, not an exchange: two picks that read
    /// one count leave it one lower.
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

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.fixed.is_empty()
    }

    pub(crate) fn regular(&self) -> bool {
        self.regular
    }

    /// Each worker's id, by its place in the list: the one its program stated ([`FixedFacts::id`]),
    /// or the fingerprint of its address ([`worker_id`]).
    #[must_use]
    pub fn ids(&self) -> &[WorkerId] {
        &self.ids
    }

    /// Where two rows of the list carry one id, no id of the list has a place.
    #[must_use]
    pub fn place_of(&self, id: WorkerId) -> Option<u32> {
        self.places.of_id(id)
    }

    pub(crate) fn places_by_id(&self) -> Option<&FxHashMap<WorkerId, u32>> {
        self.places.by_id()
    }

    #[inline]
    pub(crate) fn held_place(&self, id: WorkerId, position: u32) -> Option<u32> {
        if self.ids.get(position as usize) == Some(&id) {
            return Some(position);
        }
        self.places.first_of_id(id)
    }

    #[cfg(feature = "controller")]
    pub(crate) fn by_id(&self) -> &[(WorkerId, u32)] {
        self.places.ascending()
    }

    #[must_use]
    pub(crate) fn has_ranks(&self) -> bool {
        !self.engine_ends.is_empty()
    }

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

    fn engine_of(&self, place: u32) -> &[u32] {
        let Some(row) = self.fixed.get(place as usize) else {
            return &[];
        };
        let engines = Engines::new(self.number, &self.engine_rows, &self.engine_ends);
        engines.rows(row.engine as usize)
    }

    /// The fixed half of each worker's record, by its place in the list, with every live field at
    /// rest.
    #[must_use]
    pub fn fixed(&self) -> &[Candidate] {
        &self.fixed
    }

    #[must_use]
    pub(crate) fn demand_facts(&self) -> &[DemandFacts] {
        self.demand_facts.as_deref().unwrap_or_default()
    }

    /// Writes into `kept` the places whose worker meets `demands`, of every place or of `among`
    /// alone, in order; `None` where every worker judged meets them, else the demand that failed.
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

    /// A `true` means every worker meets `demands`; `false` says nothing, since workers that state
    /// different things may each meet them.
    #[must_use]
    pub(crate) fn all_meet(&self, demands: Demands) -> bool {
        let met = demands.met_by(self.least.vision, self.least.facts);
        debug_assert!(
            !met || self.meeting(demands, None, &mut Vec::new()).is_none(),
            "a demand the list's entry meets is met by every worker of the list"
        );
        met
    }

    #[cfg(feature = "controller")]
    #[inline]
    pub(crate) fn has_wire_cuts(&self) -> bool {
        self.wire_cuts.get().is_some()
    }

    /// Precomputes wire/label intersections from immutable `reach.workers()` independently of
    /// `LocalReach`'s evictable merge cache; `reach` must be the reach of these records' own
    /// generation and role, and overflow cuts store compact owner additions beside the shared slice.
    #[cfg(feature = "controller")]
    pub(crate) fn prepare_wire_cuts(&self, reach: &ListReach) {
        if self.carrying.is_empty() || self.wire_cuts.get().is_some() {
            return;
        }
        let _ = self.wire_cuts.get_or_init(|| {
            #[cfg(test)]
            WIRE_CUT_STATS.with(|n| n.set((n.get().0, n.get().1 + 1)));
            let workers = reach.workers();
            debug_assert_eq!(workers.len(), self.fixed.len());
            let or_wires = workers.iter().fold(0u8, |a, w| a | w.wires.bits());
            let words = self.fixed.len().div_ceil(64);
            let budget = (words * 64).max(1024);
            let cap = wire_cut_budget();
            let (mut places, mut bits) = (Vec::new(), Vec::new());
            let (mut by_owner, mut bits_at) = (FxHashMap::default(), FxHashMap::default());
            let mut any = Vec::with_capacity(self.carrying.len());
            let mut owned = FxHashMap::<GatewayId, Vec<u32>>::default();
            let (mut a, mut own_f, mut tmp) = (Vec::new(), Vec::new(), Vec::new());
            let mut push = |places: &mut Vec<u32>, s: &[u32], whole: usize| -> (u32, u32) {
                if s.is_empty() {
                    return (0, 0);
                }
                if s.len() == whole {
                    return (u32::MAX, 0);
                }
                let slot = (places.len() as u32, s.len() as u32);
                places.extend_from_slice(s);
                if words > 0 && s.len() >= words && bits.len() + words <= budget {
                    let off = bits.len();
                    bits.resize(off + words, 0);
                    for &r in s {
                        bits[off + r as usize / 64] |= 1 << (r % 64);
                    }
                    bits_at.insert(slot, off);
                }
                slot
            };
            for (ci, c) in self.carrying.iter().enumerate() {
                let (mut any_all, mut slots) = (Vec::new(), [(0u32, 0u32); WIRE_SETS as usize]);
                owned.clear();
                for &r in &c.places {
                    match workers[r as usize].from {
                        Reachability::Any => any_all.push(r),
                        Reachability::Gateway(gw) => owned.entry(gw).or_default().push(r),
                    }
                }
                for m in (0..WIRE_SETS).filter(|&m| m == 0 || m & !or_wires == 0) {
                    let keep = |r: u32| m == 0 || workers[r as usize].wires.bits() & m != 0;
                    a.clear();
                    a.extend(any_all.iter().copied().filter(|&r| keep(r)));
                    slots[usize::from(m)] = if m != 0 && a.len() == any_all.len() {
                        slots[0]
                    } else {
                        push(&mut places, &a, c.places.len())
                    };
                    for (&gw, own) in &owned {
                        own_f.clear();
                        own_f.extend(own.iter().copied().filter(|&r| keep(r)));
                        if own_f.is_empty() {
                            continue;
                        }
                        let base = (ci as u32) << 4;
                        let slot = if m != 0 && a.len() == any_all.len() && own_f.len() == own.len()
                        {
                            by_owner[&(gw, base)]
                        } else if a.len() + own_f.len() == c.places.len() {
                            (u32::MAX, 0)
                        } else if a.is_empty() {
                            push(&mut places, &own_f, c.places.len())
                        } else if places.len() + a.len() + own_f.len() <= cap {
                            tmp.clear();
                            let mut i = 0;
                            for &r in &own_f {
                                while i < a.len() && a[i] < r {
                                    tmp.push(a[i]);
                                    i += 1;
                                }
                                tmp.push(r);
                            }
                            tmp.extend_from_slice(&a[i..]);
                            push(&mut places, &tmp, c.places.len())
                        } else {
                            let reused = (m != 0 && own_f.len() == own.len())
                                .then(|| by_owner.get(&(gw, base)).copied())
                                .flatten()
                                .filter(|&(_, l)| l & WIRE_CUT_ADDED_BIT != 0);
                            reused.unwrap_or_else(|| {
                                debug_assert!(own_f.len() < WIRE_CUT_ADDED_BIT as usize);
                                let at = places.len() as u32;
                                places.extend_from_slice(&own_f);
                                (at, (own_f.len() as u32) | WIRE_CUT_ADDED_BIT)
                            })
                        };
                        by_owner.insert((gw, base | u32::from(m)), slot);
                    }
                }
                any.push(slots);
            }
            Box::new(WireCuts {
                or_wires,
                places: places.into(),
                bits: bits.into(),
                any: any.into(),
                by_owner,
                bits_at,
            })
        });
    }

    /// While the guard lives, [`Self::carrying_among`] answers the precomputed cut of `gateway`
    /// and `wires` only when `among` matches one of `slices` by `(ptr, len)`; any other slice
    /// falls back to intersecting `among` directly.
    #[cfg(feature = "controller")]
    pub(crate) fn with_asking(
        gateway: GatewayId,
        wires: Option<WireModes>,
        deferred: bool,
        slices: [Option<&[u32]>; 3],
    ) -> AskingGuard {
        let slices = slices.map(|s| s.map_or((0, 0), |s| (s.as_ptr().addr(), s.len())));
        AskingGuard(ASKING.replace(Some(AskingScope {
            gateway,
            wires,
            deferred,
            slices,
        })))
    }

    #[cfg(feature = "controller")]
    fn wire_cut_for(
        &self,
        mask: u64,
        gw: GatewayId,
        wires: Option<WireModes>,
    ) -> Option<WireCutHit<'_>> {
        let cuts = self.wire_cuts.get()?;
        let Some(ci) = self.carrying.iter().position(|c| c.mask == mask) else {
            return Some(WireCutHit::Borrow(&[]));
        };
        let m = match wires {
            None => 0,
            Some(w) if w.bits() & cuts.or_wires == 0 => return Some(WireCutHit::Borrow(&[])),
            Some(w) => w.bits() & cuts.or_wires,
        };
        let any_slot = cuts.any[ci][usize::from(m)];
        let (s, l) = (!cuts.by_owner.is_empty())
            .then(|| cuts.by_owner.get(&(gw, ((ci as u32) << 4) | u32::from(m))))
            .flatten()
            .copied()
            .unwrap_or(any_slot);
        if s == u32::MAX {
            return Some(WireCutHit::Borrow(&self.carrying[ci].places));
        }
        if l & WIRE_CUT_ADDED_BIT != 0 {
            let own_len = (l & !WIRE_CUT_ADDED_BIT) as usize;
            let (as_, al) = (any_slot.0 as usize, any_slot.1 as usize);
            return Some(WireCutHit::Added(
                &cuts.places[as_..as_ + al],
                &cuts.places[s as usize..s as usize + own_len],
            ));
        }
        Some(WireCutHit::Borrow(
            &cuts.places[s as usize..(s + l) as usize],
        ))
    }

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
        #[cfg(feature = "controller")]
        if let Some(scope) = ASKING.get() {
            let key = (among.as_ptr().addr(), among.len());
            if scope.slices.contains(&key) {
                if let Some(hit) = self.wire_cut_for(mask, scope.gateway, scope.wires) {
                    let found: &[u32] = match hit {
                        WireCutHit::Borrow(s) => s,
                        WireCutHit::Added(any, own) => {
                            kept.clear();
                            kept.reserve(any.len() + own.len());
                            let mut i = 0;
                            for &r in own {
                                let pos = any[i..].partition_point(|&x| x < r);
                                kept.extend_from_slice(&any[i..i + pos]);
                                kept.push(r);
                                i += pos;
                            }
                            kept.extend_from_slice(&any[i..]);
                            kept
                        }
                    };
                    debug_assert!(found.windows(2).all(|w| w[0] < w[1]));
                    debug_assert!(found.iter().all(|p| cut.binary_search(p).is_ok()));
                    debug_assert!(
                        scope.deferred
                            || among
                                .iter()
                                .copied()
                                .filter(|p| cut.binary_search(p).is_ok())
                                .eq(found.iter().copied())
                    );
                    return found;
                }
                debug_assert!(
                    !scope.deferred,
                    "deferred merge requires precomputed wire_cuts"
                );
            }
        }
        #[cfg(all(test, feature = "controller"))]
        WIRE_CUT_STATS.with(|n| n.set((n.get().0 + 1, n.get().1)));
        kept.clear();
        let of_the_cut = |place: &u32| cut.binary_search(place).is_ok();
        kept.extend(among.iter().copied().filter(of_the_cut));
        kept
    }

    pub(crate) fn carrying(&self, mask: u64) -> &[u32] {
        let cut = self.carrying.iter().find(|cut| cut.mask == mask);
        cut.map_or(&[], |cut| &cut.places)
    }

    #[cfg(feature = "in-process")]
    pub(crate) fn bits_of(&self, places: &[u32]) -> Option<&[u64]> {
        if places.is_empty() {
            return Some(&[]);
        }
        let found = self
            .carrying
            .iter()
            .find(|cut| {
                ptr::eq(cut.places.as_ptr(), places.as_ptr()) && cut.places.len() == places.len()
            })
            .map(|cut| &*cut.bits);
        #[cfg(feature = "controller")]
        if found.is_none() {
            let cuts = self.wire_cuts.get()?;
            let off = places
                .as_ptr()
                .addr()
                .checked_sub(cuts.places.as_ptr().addr())?;
            let step = size_of::<u32>();
            let &at = (off < cuts.places.len() * step)
                .then(|| {
                    cuts.bits_at
                        .get(&((off / step) as u32, places.len() as u32))
                })
                .flatten()?;
            return cuts.bits.get(at..at + self.fixed.len().div_ceil(64));
        }
        found
    }

    pub(crate) fn cut_at(&self, at: u8) -> Option<(&[u32], u64)> {
        let cut = self.carrying.get(usize::from(at))?;
        Some((&cut.places, cut.key))
    }

    /// The generation of the spec the records were read under.
    #[must_use]
    pub fn generation(&self) -> u64 {
        self.generation
    }

    /// How many times the list's reports were converted so far: once for each load snapshot a
    /// decision wrote every record under ([`Self::write`], a widened draw, or signal cells).
    #[must_use]
    pub fn conversions(&self) -> u64 {
        self.conversions.load(Ordering::Relaxed)
    }

    #[cfg(all(test, feature = "in-process"))]
    pub(crate) fn hold_conversion(&self) -> impl Drop + '_ {
        self.converting.lock()
    }

    pub(crate) fn facts<'a>(&'a self, live: &Live<'a>, reported: bool) -> PoolFacts<'a> {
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
            places: self.places.by_id(),
        }
    }

    #[inline]
    fn say_whole(&self, rows: &[Candidate], scratch: &mut Scratch) {
        scratch.whole(rows, self.whole_key);
    }

    #[cfg(feature = "in-process")]
    #[inline]
    pub(crate) fn say_whole_side(&self, side: PairSide, rows: &[Candidate], scratch: &mut Scratch) {
        match side {
            PairSide::Prefill => scratch.whole_prefills(rows, self.whole_key),
            PairSide::Decode => scratch.whole_decodes(rows, self.whole_key),
        }
    }

    /// The pair class (zero), the two admission bits (open) and the session key's pin are left
    /// for a caller that holds them to write.
    #[inline]
    pub fn write<'a, 'f>(
        &'f self,
        workers: &[Arc<dyn Worker>],
        live: &Live<'f>,
        rows: &'a mut Vec<Candidate>,
    ) -> (&'a mut [Candidate], PoolFacts<'f>) {
        let stands = &mut Standing::default();
        if live.rest {
            self.write_over::<false, true>(workers, live, rows, stands)
        } else {
            self.write_over::<false, false>(workers, live, rows, stands)
        }
    }

    /// Prepares `kept` with fixed or reported rows before admission stamps pair fields.
    #[cfg(feature = "in-process")]
    #[inline(always)]
    pub(crate) fn prepare_kept(
        &self,
        (workers, live): (&[Arc<dyn Worker>], &Live<'_>),
        (kept, keyed, keep): (&mut KeptRows, bool, bool),
    ) -> KeptPrep {
        if live.loads.is_none() && keep && kept.rows.len() == workers.len() {
            let s = kept.stands;
            if (s.source, s.keyed, s.sessions) == (Some(self.serial), keyed, live.row.sessions()) {
                return KeptPrep::Standing(self.fixed.is_empty());
            }
        }
        self.prepare_kept_slow((workers, live), (kept, keyed, keep))
    }

    #[cfg(feature = "in-process")]
    #[inline(never)]
    fn prepare_kept_slow(
        &self,
        (workers, live): (&[Arc<dyn Worker>], &Live<'_>),
        (kept, keyed, keep): (&mut KeptRows, bool, bool),
    ) -> KeptPrep {
        debug_assert_eq!(workers.len(), self.fixed.len());
        let (held, converted);
        let (source, serial, reported) = match live.loads {
            Some(loads) => {
                held = self.reported.load();
                let r = if let Some(r) = held.as_deref().filter(|r| r.is_of(loads)) {
                    r
                } else {
                    converted = self.convert(workers, loads, live, &held);
                    let Some(r) = converted.as_deref() else {
                        let rows = kept.taken();
                        rows.clear();
                        rows.extend_from_slice(&self.fixed);
                        return KeptPrep::Unreported;
                    };
                    r
                };
                (&*r.rows, r.serial, r.all)
            }
            None => (&*self.fixed, self.serial, self.fixed.is_empty()),
        };
        let of = Standing {
            source: Some(serial),
            keyed,
            sessions: live.row.sessions(),
        };
        if keep && kept.stands == of && kept.rows.len() == workers.len() {
            return KeptPrep::Standing(reported);
        }
        let rows = kept.taken();
        rows.clear();
        rows.extend_from_slice(source);
        kept.stands = if keep { of } else { Standing::default() };
        KeptPrep::Copied(reported)
    }

    /// Writes live health, counts, and age over [`Self::prepare_kept`] rows, keeping stamped fields.
    #[cfg(feature = "in-process")]
    #[inline(always)]
    pub(crate) fn finish_kept<'a>(
        &self,
        (workers, live): (&[Arc<dyn Worker>], &Live<'_>),
        kept: &'a mut KeptRows,
        prep: KeptPrep,
    ) -> (&'a mut [Candidate], bool) {
        if let KeptPrep::Standing(reported) = prep {
            if live.rest && kept.rested && (live.loads.is_none() || !live.stamps()) {
                return (kept.rows.as_mut_slice(), reported);
            }
        }
        self.finish_kept_slow((workers, live), kept, prep)
    }

    #[cfg(feature = "in-process")]
    #[inline(never)]
    fn finish_kept_slow<'a>(
        &self,
        (workers, live): (&[Arc<dyn Worker>], &Live<'_>),
        kept: &'a mut KeptRows,
        prep: KeptPrep,
    ) -> (&'a mut [Candidate], bool) {
        let (aged, rows) = (live.loads.is_some() && live.stamps(), &mut kept.rows);
        let (copied, reported) = match prep {
            KeptPrep::Standing(reported) => (false, reported),
            KeptPrep::Copied(reported) => (true, reported),
            KeptPrep::Unreported => {
                kept.rested = false;
                let s = (!live.rest).then(|| self.counted()).flatten();
                let mut all = true;
                for (at, (r, w)) in rows.iter_mut().zip(workers).enumerate() {
                    all &= match s.and_then(|s| s.get(at)) {
                        Some(st) => live.write_counted(st.as_ref(), w, r),
                        None if live.rest => live.write::<true>(w, r),
                        None => live.write::<false>(w, r),
                    };
                }
                return (rows.as_mut_slice(), all);
            }
        };
        if live.rest {
            if !kept.rested || copied {
                kept.rested = false;
                for (r, w) in rows.iter_mut().zip(workers) {
                    live.object_as::<true>(None, w.as_ref(), r);
                    (r.in_flight, r.session_in_flight, r.active_sessions) = (0, 0, 0);
                }
                kept.rested = kept.stands.source.is_some();
            }
            if aged {
                rows.iter_mut().for_each(|r| live.stamp(r));
            }
        } else {
            kept.rested = false;
            match (self.counted(), aged) {
                (Some(s), true) => live.states_over::<true>(rows, workers, s),
                (Some(s), false) => live.states_over::<false>(rows, workers, s),
                (None, _) => rows.iter_mut().zip(workers).for_each(|(r, w)| {
                    live.object_as::<false>(None, w.as_ref(), r);
                    aged.then(|| live.stamp(r));
                }),
            }
        }
        (rows.as_mut_slice(), reported)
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
    /// stand at rest only after a write at rest ([`Self::finish_kept`]): only
    /// the report's age is written over them, and nothing where the decision
    /// stamps none.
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
        let counted = if REST { None } else { self.counted() };
        // A row at rest carries the copy's counts whatever the request counts: its word names none.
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
                        converted = self.convert(workers, loads, live, &held);
                        converted.as_deref()
                    }
                };
                match reported {
                    Some(reported) => {
                        let of = of(reported.serial);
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
            None => {
                let of = of(self.serial);
                if KEEPS && *stands == of && rows.len() == workers.len() {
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

    const HELD_PART: usize = 3;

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
        match self.counted() {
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

    /// The claim is never waited for: a decision that finds it taken converts nothing and writes
    /// its own records from its own snapshot. A decision the rows outlast converts nothing.
    #[inline(never)]
    fn convert(
        &self,
        workers: &[Arc<dyn Worker>],
        loads: &Arc<LoadSnapshot>,
        live: &Live<'_>,
        held: &Held,
    ) -> Option<Arc<Reported>> {
        if held
            .as_deref()
            .is_some_and(|reported| reported.outlasts(live.now_micros))
        {
            return None;
        }
        let claim = self.converting.try_lock()?;
        let again = self.reported.load();
        if let Some(reported) = again.as_ref().filter(|reported| reported.is_of(loads)) {
            return Some(Arc::clone(reported));
        }
        // The same rule again, for rows another decision left since `held` was read.
        if again
            .as_deref()
            .is_some_and(|reported| reported.outlasts(live.now_micros))
        {
            return None;
        }
        let mut all = true;
        let scored_table = loads.scored_rows();
        let check_unread = self.regular && loads.has_unread() && !self.states.is_empty();
        let unread_table = loads.unread_table();
        let mut unread = vec![None; usize::from(check_unread) * self.fixed.len()];
        let (mut any_unread, mut unread_covered) = (false, check_unread);
        let rows = self
            .fixed
            .iter()
            .zip(workers)
            .enumerate()
            .map(|(at, (fixed, worker))| {
                let mut row = *fixed;
                let scored = match self.states.get(at) {
                    state if live.row.window() => windowed_row(state, worker, loads, &mut row),
                    Some(state) if state.load_key().slot().is_some() => {
                        scored_table.get_arc(state.load_key(), worker)
                    }
                    _ => loads.scored_row_for(worker.as_ref()),
                };
                if let Some(scored) = scored {
                    if check_unread {
                        let hit = unread_table.get(self.states[at].load_key(), worker.as_ref());
                        unread[at] = hit;
                        any_unread |= hit.is_some();
                        unread_covered &= hit.is_some();
                    }
                    if let Some(sampled_at_micros) =
                        live.clock.micros_from_anchor(scored.oldest_packed)
                    {
                        apply_scored_row(scored, sampled_at_micros, &mut row);
                    } else {
                        all &= report_into_slow(worker, loads, live.clock, &mut row);
                    }
                } else {
                    all = false;
                }
                row
            })
            .collect();
        let mut cells = SignalCells::default();
        if !self.signals.is_empty() {
            self.write_cells(workers, loads, live.clock, &mut cells);
        }
        unread.truncate(usize::from(any_unread) * unread.len());
        let converted = Arc::new(Reported {
            snapshot: Arc::downgrade(loads),
            since_micros: live.now_micros,
            rows,
            all,
            unread: unread.into_boxed_slice(),
            unread_covered: any_unread && unread_covered,
            cells,
            serial: serial(),
        });
        self.reported.store(Some(Arc::clone(&converted)));
        self.reported_snapshot
            .store(Arc::as_ptr(loads) as usize, Ordering::Release);
        self.conversions.fetch_add(1, Ordering::Relaxed);
        drop(claim);
        Some(converted)
    }

    /// The record [`Self::write`] would write at `position` for one decision, `None` past the end
    /// of the list; for a caller that reads a few workers and not the whole list.
    #[must_use]
    pub fn read(
        &self,
        workers: &[Arc<dyn Worker>],
        live: &Live<'_>,
        position: u32,
    ) -> Option<Candidate> {
        let at = position as usize;
        let fixed = self.fixed.get(at)?;
        let worker = workers.get(at)?;
        if let Some(loads) = live.loads {
            return self.read_with_loads(fixed, worker, live, loads);
        }
        #[cfg(test)]
        RECORDS_WRITTEN.with(|written| written.set(written.get() + 1));
        if live.rest {
            let mut row = *fixed;
            row.health = Health {
                healthy: true,
                ..Health::default()
            };
            return Some(row);
        }
        let (health, in_flight) = object_stated(worker.as_ref());
        if live.verdicts.is_some() || live.counts_sessions() {
            return read_extra_fields(fixed, worker, live, health, in_flight);
        }
        let mut row = *fixed;
        row.health = health;
        row.in_flight = in_flight;
        Some(row)
    }

    #[inline(never)]
    #[expect(
        clippy::unnecessary_wraps,
        reason = "matches PoolRecords::read sret layout for a tail call"
    )]
    fn read_with_loads(
        &self,
        fixed: &Candidate,
        worker: &Arc<dyn Worker>,
        live: &Live<'_>,
        loads: &Arc<LoadSnapshot>,
    ) -> Option<Candidate> {
        let at = fixed.position as usize;
        let mut row;
        let from_reported =
            if self.reported_snapshot.load(Ordering::Acquire) == Arc::as_ptr(loads) as usize {
                let held = self.reported.load();
                if let Some(src) = held
                    .as_deref()
                    .filter(|reported| reported.is_of(loads))
                    .and_then(|reported| reported.rows.get(at))
                {
                    row = *src;
                    true
                } else {
                    row = *fixed;
                    false
                }
            } else {
                row = *fixed;
                false
            };
        if live.rest {
            live.object_as::<true>(None, worker.as_ref(), &mut row);
        } else {
            live.object_as::<false>(None, worker.as_ref(), &mut row);
        }
        if from_reported {
            live.age(&mut row);
        } else {
            let scored = match self.states.get(at) {
                state if live.row.window() => windowed_row(state, worker, loads, &mut row),
                Some(handle) if handle.load_key().slot().is_some() => {
                    loads.scored_rows().get_arc(handle.load_key(), worker)
                }
                _ => loads.scored_row_for(worker.as_ref()),
            };
            if let Some(scored) = scored {
                if let Some(sampled_at_micros) = live.clock.micros_from_anchor(scored.oldest_packed)
                {
                    apply_scored_row(scored, sampled_at_micros, &mut row);
                    live.stamp(&mut row);
                } else if report_into_slow(worker, loads, live.clock, &mut row) {
                    live.stamp(&mut row);
                }
            }
        }
        Some(row)
    }

    fn write_cells(
        &self,
        workers: &[Arc<dyn Worker>],
        loads: &LoadSnapshot,
        clock: &DecisionClock,
        cells: &mut SignalCells,
    ) {
        cells.blank(self.fixed.len(), self.signals.len());
        for (fixed, worker) in self.fixed.iter().zip(workers) {
            let Some((report, sampled_at, rank_fresh_at)) =
                loads.report_or_kept_fresh_for_worker(worker)
            else {
                continue;
            };
            let ranks = || stated_ranks(&worker.metadata().spec);
            let (columns, position) = (&self.signals, fixed.position);
            write_signals(
                report,
                (sampled_at, rank_fresh_at),
                ranks,
                columns,
                clock,
                position,
                cells,
            );
        }
    }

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
        if let Some(converted) = self.convert(workers, loads, live, &held) {
            return Some(HeldCells(Cells::Converted(converted)));
        }
        let mut own = CELLS.with(Cell::take);
        self.write_cells(workers, loads, live.clock, &mut own);
        Some(HeldCells(Cells::Own(own)))
    }
}

#[inline(never)]
#[expect(
    clippy::unnecessary_wraps,
    reason = "matches PoolRecords::read sret layout for a tail call"
)]
fn read_extra_fields(
    fixed: &Candidate,
    worker: &Arc<dyn Worker>,
    live: &Live<'_>,
    mut health: Health,
    in_flight: u32,
) -> Option<Candidate> {
    if let Some(overloaded) = live
        .verdicts
        .and_then(|v| v.overloaded(live.role, (fixed.id, fixed.dp_rank)))
    {
        health.overloaded = overloaded;
    }
    let session_in_flight = match live.counted_key {
        Some(key) => u16::try_from(worker.routing_key_inflight(key)).unwrap_or(u16::MAX),
        None => fixed.session_in_flight,
    };
    let active_sessions = if live.row.sessions() {
        u16::try_from(worker.routing_key_load()).unwrap_or(u16::MAX)
    } else {
        fixed.active_sessions
    };
    let mut row = *fixed;
    row.health = health;
    row.in_flight = in_flight;
    row.session_in_flight = session_in_flight;
    row.active_sessions = active_sessions;
    Some(row)
}

/// A pushed report counts only the rows it holds, so its own count cannot say a rank is still to
/// report; the object's registration does.
fn whole(report: &WorkerLoadResponse, ranks: impl FnOnce() -> usize) -> bool {
    let listed = report.loads.len();
    let counted = usize::try_from(report.dp_rank_count).unwrap_or(0);
    listed >= counted && (listed <= 1 || listed == ranks())
}

#[derive(Debug)]
pub(crate) struct HeldCells(Cells);

#[derive(Debug)]
enum Cells {
    Listed(Held),
    Converted(Arc<Reported>),
    Own(SignalCells),
}

impl HeldCells {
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
            // A thread that is ending has no buffer to give the cells back to.
            let _ = CELLS.try_with(|cells| cells.set(mem::take(own)));
        }
    }
}

thread_local! {
    static CELLS: Cell<SignalCells> = Cell::new(SignalCells::default());
}

struct Singly<'a> {
    records: &'a PoolRecords,
    workers: &'a [Arc<dyn Worker>],
    live: &'a Live<'a>,
    handles: &'a [Arc<WorkerRuntime>],
    scored_table: Option<ScoredRowTable<'a>>,
    held: Option<Held>,
    converted: OnceCell<Arc<Reported>>,
    has_reported: Cell<bool>,
    use_runtime: bool,
    simple: bool,
}

impl<'a> Singly<'a> {
    #[inline(always)]
    fn new(records: &'a PoolRecords, workers: &'a [Arc<dyn Worker>], live: &'a Live<'a>) -> Self {
        let use_runtime = !live.rest && records.counted().is_some();
        Self::with(use_runtime, records, workers, live)
    }

    #[inline(always)]
    fn standing(
        records: &'a PoolRecords,
        workers: &'a [Arc<dyn Worker>],
        live: &'a Live<'a>,
    ) -> Self {
        debug_assert!(records.states.is_empty() || records.summary.is_some());
        let use_runtime = !live.rest && !records.states.is_empty();
        Self::with(use_runtime, records, workers, live)
    }

    fn rested(
        records: &'a PoolRecords,
        workers: &'a [Arc<dyn Worker>],
        live: &'a Live<'a>,
    ) -> Self {
        debug_assert!(live.rest, "the caller asked: the decision's records rest");
        Self::with(false, records, workers, live)
    }

    #[inline(always)]
    fn with(
        use_runtime: bool,
        records: &'a PoolRecords,
        workers: &'a [Arc<dyn Worker>],
        live: &'a Live<'a>,
    ) -> Self {
        let (held, scored_table) = match live.loads {
            Some(loads) => {
                let held = (records.reported_snapshot.load(Ordering::Acquire)
                    == Arc::as_ptr(loads) as usize)
                    .then(|| records.reported.load())
                    .and_then(|held| {
                        held.as_deref()
                            .is_some_and(|reported| reported.is_of(loads))
                            .then_some(held)
                    });
                let scored_table = held.is_none().then(|| loads.scored_rows());
                (held, scored_table)
            }
            None => (None, None),
        };
        let has_reported = Cell::new(held.is_some());
        Self {
            records,
            workers,
            live,
            handles: &records.states,
            scored_table,
            held,
            converted: OnceCell::new(),
            has_reported,
            use_runtime,
            simple: !live.counts_sessions() && live.verdicts.is_none(),
        }
    }

    #[inline(always)]
    fn held_simple_rows(&self) -> Option<&[Candidate]> {
        if !self.live.rest && self.simple && !self.live.stamps() {
            self.held
                .as_deref()
                .and_then(|held| held.as_deref())
                .map(|reported| reported.rows.as_ref())
        } else {
            None
        }
    }

    #[inline(always)]
    fn write_held_simple(&self, reported: &[Candidate], fixed: &Candidate, row: &mut Candidate) {
        let at = fixed.position as usize;
        let (Some(src), Some(state)) = (reported.get(at), self.handles.get(at)) else {
            *row = *fixed;
            return;
        };
        *row = *src;
        Live::state_as(state.as_ref(), row);
    }

    #[inline(always)]
    fn write_held_object_simple(
        &self,
        reported: &[Candidate],
        fixed: &Candidate,
        row: &mut Candidate,
    ) {
        let at = fixed.position as usize;
        let (Some(src), Some(worker)) = (reported.get(at), self.workers.get(at)) else {
            *row = *fixed;
            return;
        };
        *row = *src;
        #[cfg(test)]
        RECORDS_WRITTEN.with(|written| written.set(written.get() + 1));
        (row.health, row.in_flight) = object_stated(worker.as_ref());
    }

    #[inline(always)]
    fn fast_regular_parts(&self) -> Option<(ScoredRowTable<'a>, i64)> {
        let origin = self.live.clock.origin_packed;
        if !self.live.rest
            && self.use_runtime
            && !self.live.counts_sessions()
            && self.records.regular
            && !self.live.row.window()
            && self.handles.len() == self.workers.len()
            && origin != i64::MIN
        {
            self.scored_table.map(|table| (table, origin))
        } else {
            None
        }
    }

    #[inline(always)]
    fn fast_pair_parts<const REST: bool>(&self) -> Option<(ScoredRowTable<'a>, i64)> {
        let origin = self.live.clock.origin_packed;
        if (REST || (self.use_runtime && self.simple))
            && !self.live.stamps()
            && !self.live.row.window()
            && self.handles.len() == self.workers.len()
            && origin != i64::MIN
        {
            self.scored_table.map(|table| (table, origin))
        } else {
            None
        }
    }

    #[cold]
    #[inline(never)]
    fn convert_whole(&self) {
        if self.has_reported.get() {
            return;
        }
        let Some(loads) = self.live.loads else {
            return;
        };
        let held = self.records.reported.load();
        let reported = match held.as_ref().filter(|reported| reported.is_of(loads)) {
            Some(reported) => Some(Arc::clone(reported)),
            None => self.records.convert(self.workers, loads, self.live, &held),
        };
        if let Some(reported) = reported {
            if self.converted.set(reported).is_ok() {
                self.has_reported.set(true);
            }
        }
    }

    #[cold]
    #[inline(never)]
    fn apply_slow_report(&self, worker: &Arc<dyn Worker>, row: &mut Candidate) {
        if let Some(loads) = self.live.loads {
            if report_into_slow(worker, loads, self.live.clock, row) {
                self.live.age(row);
            }
        }
    }

    #[inline(always)]
    fn write_fast_regular<const CAN_WIDEN: bool, const STAMPS: bool, const VERDICTS: bool>(
        &self,
        table: ScoredRowTable<'a>,
        origin_packed: i64,
        fixed: &Candidate,
        row: &mut Candidate,
    ) {
        if CAN_WIDEN && self.has_reported.get() {
            let at = fixed.position as usize;
            let Some(worker) = self.workers.get(at) else {
                *row = *fixed;
                return;
            };
            self.write_reported::<false>(at, fixed, worker, row);
            return;
        }
        let at = fixed.position as usize;
        let (Some(worker), Some(state)) = (self.workers.get(at), self.handles.get(at)) else {
            *row = *fixed;
            return;
        };
        let state = state.as_ref();
        let key = state.load_key();
        let in_flight = state.load();
        *row = *fixed;
        #[cfg(test)]
        RECORDS_WRITTEN.with(|written| written.set(written.get() + 1));
        row.health = Health {
            healthy: true,
            ..Health::default()
        };
        row.in_flight = u32::try_from(in_flight).unwrap_or(u32::MAX);
        if VERDICTS {
            if let Some(overloaded) = self
                .live
                .verdicts
                .and_then(|v| v.overloaded(self.live.role, (row.id, row.dp_rank)))
            {
                row.health.overloaded = overloaded;
            }
        }
        let scored = if key.slot().is_some() {
            table.get_arc(key, worker)
        } else {
            self.live
                .loads
                .and_then(|loads| loads.scored_row_for(worker.as_ref()))
        };
        if let Some(scored) = scored {
            if let Some(sampled_at_micros) =
                DecisionClock::micros_from_origin(origin_packed, scored.oldest_packed)
            {
                apply_scored_row_regular::<STAMPS>(
                    scored,
                    sampled_at_micros,
                    self.live.now_micros,
                    row,
                );
            } else {
                self.apply_slow_report(worker, row);
            }
        }
    }

    #[inline(always)]
    fn write_fast_regular_once<const STAMPS: bool>(
        &self,
        table: ScoredRowTable<'a>,
        origin_packed: i64,
        fixed: &Candidate,
        row: &mut Candidate,
        written: &mut [u32],
        mark: u32,
    ) {
        if let Some(slot) = written.get_mut(fixed.position as usize) {
            if *slot == mark {
                return;
            }
            *slot = mark;
        }
        self.write_fast_regular::<true, STAMPS, false>(table, origin_packed, fixed, row);
    }

    #[inline(always)]
    fn write_fast_pair<const REST: bool>(
        &self,
        table: ScoredRowTable<'a>,
        origin_packed: i64,
        fixed: &Candidate,
        row: &mut Candidate,
    ) {
        let at = fixed.position as usize;
        let (Some(worker), Some(state)) = (self.workers.get(at), self.handles.get(at)) else {
            *row = *fixed;
            return;
        };
        let state = state.as_ref();
        let key = state.load_key();
        *row = *fixed;
        if REST {
            row.health = Health {
                healthy: true,
                ..Health::default()
            };
        } else {
            Live::state_as(state, row);
        }
        let scored = if key.slot().is_some() {
            table.get_arc(key, worker)
        } else {
            self.live
                .loads
                .and_then(|loads| loads.scored_row_for(worker.as_ref()))
        };
        if let Some(scored) = scored {
            if let Some(sampled_at_micros) =
                DecisionClock::micros_from_origin(origin_packed, scored.oldest_packed)
            {
                apply_scored_row(scored, sampled_at_micros, row);
            } else {
                self.apply_slow_report(worker, row);
            }
        }
    }

    #[inline]
    fn write(&self, fixed: &Candidate, row: &mut Candidate) {
        if self.live.rest {
            self.write_as::<true>(fixed, row);
        } else {
            self.write_as::<false>(fixed, row);
        }
    }

    #[inline(always)]
    fn write_once(&self, fixed: &Candidate, row: &mut Candidate, written: &mut [u32], mark: u32) {
        if let Some(slot) = written.get_mut(fixed.position as usize) {
            if *slot == mark {
                return;
            }
            *slot = mark;
        }
        self.write(fixed, row);
    }

    #[inline(always)]
    fn write_live<const REST: bool>(
        &self,
        at: usize,
        worker: &Arc<dyn Worker>,
        row: &mut Candidate,
    ) {
        if REST {
            self.live.object_as::<true>(None, worker.as_ref(), row);
        } else if self.use_runtime {
            if let Some(state) = self.handles.get(at) {
                if self.simple {
                    Live::state_as(state.as_ref(), row);
                } else {
                    self.live
                        .object_as::<false>(Some(state.as_ref()), worker.as_ref(), row);
                }
            } else {
                self.live.object_as::<false>(None, worker.as_ref(), row);
            }
        } else {
            self.live.object_as::<false>(None, worker.as_ref(), row);
        }
    }

    #[inline(always)]
    fn write_reported<const REST: bool>(
        &self,
        at: usize,
        fixed: &Candidate,
        worker: &Arc<dyn Worker>,
        row: &mut Candidate,
    ) {
        let reported = match self.held.as_deref().and_then(|held| held.as_deref()) {
            Some(reported) => reported.rows.get(at),
            None => self
                .converted
                .get()
                .and_then(|reported| reported.rows.get(at)),
        };
        if let Some(reported) = reported {
            *row = *reported;
            self.write_live::<REST>(at, worker, row);
            self.live.age(row);
        } else {
            *row = *fixed;
            self.write_live::<REST>(at, worker, row);
        }
    }

    #[inline(always)]
    fn write_as<const REST: bool>(&self, fixed: &Candidate, row: &mut Candidate) {
        let at = fixed.position as usize;
        let Some(worker) = self.workers.get(at) else {
            *row = *fixed;
            return;
        };
        if self.live.loads.is_none() {
            *row = *fixed;
            self.write_live::<REST>(at, worker, row);
            return;
        }
        if self.has_reported.get() {
            self.write_reported::<REST>(at, fixed, worker, row);
            return;
        }
        *row = *fixed;
        self.write_live::<REST>(at, worker, row);
        let scored = match (self.scored_table, self.handles.get(at)) {
            (_, state) if self.live.row.window() => self
                .live
                .loads
                .and_then(|loads| windowed_row(state, worker, loads, row)),
            (Some(table), Some(h)) if h.load_key().slot().is_some() => {
                table.get_arc(h.load_key(), worker)
            }
            _ => self
                .live
                .loads
                .and_then(|loads| loads.scored_row_for(worker.as_ref())),
        };
        if let Some(scored) = scored {
            if let Some(sampled_at_micros) =
                self.live.clock.micros_from_anchor(scored.oldest_packed)
            {
                apply_scored_row(scored, sampled_at_micros, row);
                self.live.age(row);
            } else {
                self.apply_slow_report(worker, row);
            }
        }
    }
}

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
    /// With `sessions`, which session counts the rows carry: a decision that reads neither is
    /// handed zero in both, which only the copy puts back.
    keyed: bool,
    sessions: bool,
}

#[cfg(feature = "in-process")]
#[derive(Clone, Copy)]
pub(crate) enum KeptPrep {
    Standing(bool),
    Copied(bool),
    Unreported,
}

#[cfg(feature = "in-process")]
#[derive(Debug, Default)]
pub(crate) struct KeptRows {
    rows: Vec<Candidate>,
    stands: Standing,
    rested: bool,
}

#[cfg(feature = "in-process")]
impl KeptRows {
    /// Stamping only (`pair_class`, `has_capacity`, `has_room`); other writes use [`Self::taken`].
    #[inline(always)]
    pub(crate) fn stamp_rows(&mut self) -> &mut [Candidate] {
        &mut self.rows
    }

    #[inline]
    pub(crate) fn taken(&mut self) -> &mut Vec<Candidate> {
        self.stands = Standing::default();
        self.rested = false;
        &mut self.rows
    }
}

#[derive(Debug, Default)]
struct Buffers {
    rows: Vec<Candidate>,
    written: Vec<u32>,
    stamp: u32,
    whole: Vec<Candidate>,
    stands: Standing,
    scratch: Scratch,
}

impl Buffers {
    #[inline(always)]
    fn stamped(&mut self, len: usize) -> (&mut [Candidate], &mut [u32], u32, &mut Scratch) {
        if self.rows.len() < len {
            self.rows.resize(len, Candidate::default());
        }
        if self.written.len() < len {
            self.written.resize(len, 0);
        }
        self.stamp = self.stamp.wrapping_add(1);
        if self.stamp == 0 {
            self.written.fill(0);
            self.stamp = 1;
        }
        (
            &mut self.rows[..len],
            &mut self.written[..len],
            self.stamp,
            &mut self.scratch,
        )
    }

    #[inline(always)]
    fn write_whole<'f>(
        &mut self,
        pool: &'f PoolRecords,
        workers: &[Arc<dyn Worker>],
        live: &Live<'f>,
    ) -> (&mut [Candidate], PoolFacts<'f>, &mut Scratch) {
        let (rows, facts) =
            pool.write_over::<true, false>(workers, live, &mut self.whole, &mut self.stands);
        (rows, facts, &mut self.scratch)
    }

    #[inline(always)]
    fn write_held<'f>(
        &mut self,
        pool: &'f PoolRecords,
        workers: &[Arc<dyn Worker>],
        live: &Live<'f>,
        places: &[u32],
    ) -> (&mut [Candidate], PoolFacts<'f>, &mut Scratch) {
        let (rows, facts) =
            pool.write_held(workers, live, &mut self.whole, &mut self.stands, places);
        (rows, facts, &mut self.scratch)
    }

    #[inline(always)]
    fn ready<const ALONE: bool>(&mut self, live: &Live<'_>) -> (&mut Vec<Candidate>, &mut Scratch) {
        if live.unread {
            self.scratch.unread(true);
            if ALONE && live.first_alone {
                self.scratch.first_alone(true);
            }
        }
        (&mut self.rows, &mut self.scratch)
    }
}

thread_local! {
    static BUFFERS: Rc<RefCell<Buffers>> = Rc::new(RefCell::new(Buffers::default()));
}

#[inline]
fn with_buffers<T>(decide: impl FnOnce(&mut Buffers) -> T) -> T {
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

//! The store's leases, one file per decider behind its own mutex (its turn); lock one turn at a
//! time, before other store locks except the restore lock. Under a turn a holder may take a
//! stage's lock, the engine's sessions table, the journal's lock and the worker objects' lock, and
//! a restore the workers', health's and loads' tables in that order; no path holding one of these
//! then locks a turn.

#[cfg(feature = "controller")]
use std::sync::atomic::Ordering::{AcqRel, Acquire};
use std::{
    fmt,
    ops::{Deref, DerefMut},
    sync::{
        atomic::{
            fence, AtomicBool, AtomicU64, AtomicUsize,
            Ordering::{Relaxed, Release, SeqCst},
        },
        Arc,
    },
    thread,
    time::{Duration, Instant},
};

use arc_swap::Guard;
use parking_lot::{Mutex, MutexGuard, RwLock, RwLockReadGuard};

use super::{takes_dispatch, Key, Leases, MemoryStore};
#[cfg(feature = "controller")]
use crate::tracking::lease;
use crate::{
    engine::decision_slot::DecisionSlot,
    store::{
        leases::{LeaseState, Sides},
        snapshot::StoreSnapshot,
        GatewayId,
    },
    tracking::lease::{LeaseId, Said},
};

pub(super) type Notifier<Store, World> =
    Box<dyn Fn(&Store, &World, &Sides, Said, Option<DecisionSlot>) + Send + Sync>;

#[derive(Default)]
pub(super) struct OneLoad(Option<Guard<Arc<StoreSnapshot>>>);

impl OneLoad {
    pub(super) fn world(&mut self, store: &MemoryStore) -> &StoreSnapshot {
        self.0.get_or_insert_with(|| store.world.load())
    }
}

#[derive(Clone, Copy)]
enum Entry {
    Said(Said),
    #[cfg(feature = "controller")]
    TakenBack(super::DecodeIssue, lease::ReleaseReason),
}

const _: () = assert!(size_of::<Entry>() == size_of::<Said>());

#[cfg(feature = "controller")]
mod cross {
    use std::sync::OnceLock;

    use super::{Arc, AtomicU64, AtomicUsize, GatewayId, Instant, Mutex};
    use crate::engine::{
        framework::{Binding, Engine},
        view::Phase,
    };

    pub(super) const ABANDON_ENDED: usize = 1 << 0;
    pub(super) const ABANDON_NEWER: usize = 1 << 1;
    pub(super) const ABANDON_DONE: usize = 1 << 2;
    const PHASES: [Phase; 4] = [Phase::Single, Phase::Prefill, Phase::Decode, Phase::Encode];

    /// One marked retry's search for an earlier waiting lease of `(gateway, request)` up to `max_gen`.
    #[derive(Clone, Copy)]
    pub(crate) struct Ask {
        pub(crate) gateway: GatewayId,
        pub(crate) request: u64,
        pub(crate) max_gen: u64,
        pub(crate) now: Instant,
    }

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    #[repr(usize)]
    pub(super) enum RetryEnd {
        None = 0,
        Ended = ABANDON_ENDED,
        NewerLease = ABANDON_NEWER,
    }

    /// Deferred cross-file abandon shared across busy files until `files_left` reaches zero and
    /// `ABANDON_DONE` is set in `state`.
    pub(super) struct Abandon {
        pub(super) ask: Ask,
        pub(super) files_left: AtomicUsize,
        pub(super) state: AtomicUsize,
    }

    #[derive(Default)]
    pub(super) struct AbandonQueues {
        pub(super) queued: Vec<Arc<Abandon>>,
        pub(super) draining: Vec<Arc<Abandon>>,
    }

    #[derive(Default)]
    pub(super) struct FileAbandons {
        pub(super) count: AtomicUsize,
        pub(super) queues: Mutex<AbandonQueues>,
    }

    /// Store-wide cross-file retry state; `active_until` bounds scans to `DISPATCH_TTL` after a
    /// pinning change or waiting-lease restore (`0` = inactive, else micros from store origin + 1).
    #[derive(Default)]
    pub(in crate::store::memory) struct Cross {
        pub(super) active_until: AtomicU64,
        pub(super) pending_abandons: AtomicUsize,
        pub(super) deferred_again: OnceLock<Box<dyn Fn(bool) + Send + Sync>>,
    }

    /// Whether a model and phase must stay on the model's decider.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub(crate) struct Pinning {
        pub(crate) by_reports: bool,
        pub(crate) affinity: bool,
    }

    pub(crate) fn model_pinning(engine: &Engine, model: &str, phase: Phase) -> Pinning {
        let admitted = engine.admitted();
        let has_limits = admitted.is_some_and(|on| on.has_load_limits());
        let trues_up = admitted.is_some_and(|on| on.trues_up());
        let has_sessions = |binding: &Binding| binding.sessions.is_some();
        let taker_sessions = || {
            engine.matches_requests()
                && engine.taker_places(model, phase).any(|idx| {
                    u32::try_from(idx)
                        .ok()
                        .and_then(|pos| engine.binding_at(pos))
                        .is_some_and(has_sessions)
                })
        };
        let sessions = engine.needs_for_phase(phase).headers
            && engine
                .binding(model, phase)
                .map_or_else(taker_sessions, has_sessions);
        let needs = engine.needs();
        let counts = (needs.session_in_flight || needs.active_sessions) && {
            let model_needs = engine.needs_for(model, phase);
            model_needs.session_in_flight || model_needs.active_sessions
        };
        Pinning {
            by_reports: engine.refuses_by_reports(model, phase),
            affinity: sessions
                || (has_limits && engine.admission_for(model, phase).is_some())
                || (trues_up && engine.admits_for(model, phase))
                || counts,
        }
    }

    fn binding_pinned(engine: &Engine, binding: &Binding) -> [bool; 4] {
        PHASES.map(|phase| {
            let pin = model_pinning(engine, &binding.model, phase);
            pin.by_reports || pin.affinity
        })
    }

    pub(in crate::store::memory) fn pinning_changed(old: &Engine, new: &Engine) -> bool {
        let (mut any_pinned, mut differs) = (false, false);
        for idx in 0_u32.. {
            match (old.binding_at(idx), new.binding_at(idx)) {
                (Some(prev), Some(next)) => {
                    let prev_pin = binding_pinned(old, prev);
                    let next_pin = binding_pinned(new, next);
                    any_pinned |= prev_pin.contains(&true) || next_pin.contains(&true);
                    differs |= prev.model != next.model
                        || prev.plan != next.plan
                        || prev.sessions.is_some() != next.sessions.is_some()
                        || prev_pin != next_pin
                        || PHASES.iter().any(|&phase| {
                            old.binding(&prev.model, phase).is_some()
                                != new.binding(&next.model, phase).is_some()
                        });
                }
                (Some(binding), None) => {
                    any_pinned |= binding_pinned(old, binding).contains(&true);
                    differs = true;
                }
                (None, Some(binding)) => {
                    any_pinned |= binding_pinned(new, binding).contains(&true);
                    differs = true;
                }
                (None, None) => return any_pinned && differs,
            }
        }
        false
    }
}

#[cfg(feature = "controller")]
pub(crate) use cross::Ask;
#[cfg(feature = "controller")]
pub(super) use cross::{pinning_changed, Cross};
#[cfg(feature = "controller")]
use cross::{Abandon, FileAbandons, RetryEnd, ABANDON_DONE, ABANDON_ENDED, ABANDON_NEWER};

type Handed = (GatewayId, LeaseId, Entry);

mod ring {
    use std::sync::Arc;

    use crossbeam_queue::ArrayQueue;

    use super::{Handed, MemoryStore};

    pub(super) fn ends() -> (Hands, Reader) {
        let frames = Arc::new(ArrayQueue::new(MemoryStore::HANDOVER));
        (Hands(Arc::clone(&frames)), Reader(frames))
    }

    pub(super) struct Hands(Arc<ArrayQueue<Handed>>);

    impl Hands {
        pub(super) fn write(&self, frame: Handed) -> Result<(), Handed> {
            self.0.push(frame)
        }

        pub(super) fn waits(&self) -> bool {
            !self.0.is_empty()
        }

        #[cfg(feature = "controller")]
        pub(super) fn waiting(&self) -> u64 {
            self.0.len() as u64
        }
    }

    pub(super) struct Reader(Arc<ArrayQueue<Handed>>);

    impl Reader {
        pub(super) fn pop(&mut self) -> Option<Handed> {
            self.0.pop()
        }

        pub(super) fn waits(&self) -> bool {
            !self.0.is_empty()
        }
    }
}

#[repr(align(128))]
struct Shown {
    hands: ring::Hands,
    watched: AtomicBool,
}

#[repr(align(128))]
struct Progress {
    taken: AtomicU64,
    applied: AtomicU64,
}

#[repr(align(128))]
struct Working {
    at_work: AtomicUsize,
}

pub(super) struct Behind {
    leases: Leases,
    ring: ring::Reader,
}

pub(super) struct File {
    turn: Mutex<Behind>,
    next_due: Arc<super::NextDue>,
    #[cfg(feature = "controller")]
    abandons: FileAbandons,
    shown: Shown,
    working: Working,
    progress: Progress,
    name: Option<DecisionSlot>,
    #[cfg(debug_assertions)]
    holder: AtomicUsize,
}

impl File {
    fn new(leases: Leases, name: Option<DecisionSlot>) -> Self {
        let (hands, ring) = ring::ends();
        let next_due = Arc::clone(&leases.next_due);
        Self {
            #[cfg(feature = "controller")]
            abandons: FileAbandons::default(),
            turn: Mutex::new(Behind { leases, ring }),
            next_due,
            shown: Shown {
                hands,
                watched: AtomicBool::new(false),
            },
            working: Working {
                at_work: AtomicUsize::new(0),
            },
            progress: Progress {
                taken: AtomicU64::new(0),
                applied: AtomicU64::new(0),
            },
            name,
            #[cfg(debug_assertions)]
            holder: AtomicUsize::new(0),
        }
    }

    fn sweep_needed(&self, now: Instant) -> bool {
        self.next_due.reached(now) || self.shown.hands.waits()
    }

    pub(super) fn take(&self) -> Turn<'_> {
        #[cfg(debug_assertions)]
        assert_ne!(
            self.holder.load(SeqCst),
            me(),
            "the turn of the leases' file is taken first or not at all: its holder took it again"
        );
        let behind = self.turn.lock();
        #[cfg(debug_assertions)]
        self.holder.store(me(), SeqCst);
        Turn {
            behind,
            #[cfg(debug_assertions)]
            file: self,
        }
    }

    pub(super) fn try_take(&self) -> Option<Turn<'_>> {
        let behind = self.turn.try_lock()?;
        #[cfg(debug_assertions)]
        self.holder.store(me(), SeqCst);
        Some(Turn {
            behind,
            #[cfg(debug_assertions)]
            file: self,
        })
    }

    #[inline(always)]
    fn begin_work(&self) {
        let was = self.working.at_work.swap(me(), SeqCst);
        debug_assert_eq!(was, 0, "one thread works at a file");
    }

    #[inline(always)]
    fn leave_work(&self) {
        self.working.at_work.store(0, SeqCst);
    }

    #[inline(always)]
    fn may_act(&self) -> bool {
        let worker = self.working.at_work.load(SeqCst);
        worker == 0 || worker == me()
    }

    #[cfg(feature = "controller")]
    fn try_take_if_idle(&self) -> Option<Turn<'_>> {
        if self.may_act() {
            self.try_take()
        } else {
            None
        }
    }

    #[inline(always)]
    fn has_worker(&self) -> bool {
        self.working.at_work.load(SeqCst) != 0
    }
}

/// This thread's mark: the address of a cell of its own, never 0.
fn me() -> usize {
    thread_local!(static CELL: u8 = const { 0 });
    CELL.with(|cell| std::ptr::from_ref(cell).addr())
}

#[must_use]
struct SweepAsked<'a> {
    file: &'a File,
    at: usize,
}

pub(super) struct Turn<'a> {
    behind: MutexGuard<'a, Behind>,
    #[cfg(debug_assertions)]
    file: &'a File,
}

#[cfg(debug_assertions)]
impl Drop for Turn<'_> {
    fn drop(&mut self) {
        self.file.holder.store(0, SeqCst);
    }
}

impl Deref for Turn<'_> {
    type Target = Leases;

    fn deref(&self) -> &Leases {
        &self.behind.leases
    }
}

impl DerefMut for Turn<'_> {
    fn deref_mut(&mut self) -> &mut Leases {
        &mut self.behind.leases
    }
}

/// What a look says of its thread's watch ([`AtWork::look`]): whether it holds, and whether the
/// look applied a frame.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum LookOutcome {
    Ended,
    /// A lease is on file and the look applied no frame: the watch holds, and the thread owes the
    /// file its next look, by [`AtWork::look`] or by its next job.
    Quiet,
    Fed,
}

/// A decider's place at its file ([`MemoryStore::at_work`]).
pub struct AtWork {
    store: Arc<MemoryStore>,
    file: usize,
    working: bool,
    watching: bool,
}

impl AtWork {
    /// Applies the frames handed to this thread's file if its turn is free; a decider calls it for
    /// each request before the decision reads the rows' counts.
    pub fn apply(&self) {
        if let Some(mut turn) = self.store.files[self.file].try_take() {
            self.store.applied(self.file, &mut turn);
        }
    }

    /// Applies what waits at this thread's file and at each watched file, for a decision under a
    /// stage that [`refuses_by_reports`](crate::engine::Filter::refuses_by_reports).
    pub fn apply_waiting(&self) {
        drop(self.store.turn_of(self.file));
        let files = 0..self.store.files.len();
        for at in files.filter(|at| *at != self.file) {
            // `SeqCst`: read in the one order of the watch flag's writes.
            if self.store.files[at].shown.watched.load(SeqCst) {
                drop(self.store.turn_of(at));
            }
        }
    }

    /// With no watch the mark comes first; with one the turn does, and the mark is written under
    /// it.
    pub fn work(&mut self) {
        if !self.working {
            self.working = true;
            if self.watching {
                self.store.begin_watched(self.file);
            } else {
                self.store.begin(self.file);
            }
        }
    }

    /// Called when the thread has no job: leaves its work, applies what was handed and says whether
    /// its watch holds and so whether it owes the file another look ([`LookOutcome`]).
    #[must_use = "a thread that keeps its watch owes its file the next look"]
    pub fn look(&mut self) -> LookOutcome {
        if self.working {
            self.working = false;
            self.store.leave(self.file);
        }
        match self.store.looked(self.file) {
            LookOutcome::Ended if self.watching => self.end_watch(),
            LookOutcome::Ended => LookOutcome::Ended,
            stands => {
                if !self.watching {
                    self.watching = true;
                    self.watch_flag().store(true, SeqCst);
                }
                stands
            }
        }
    }

    /// The flag is cleared first and the file looked at once more: a hand that read the old flag
    /// left its frame in the ring for this look.
    pub(crate) fn end_watch(&mut self) -> LookOutcome {
        self.watch_flag().store(false, SeqCst);
        fence(SeqCst);
        let found = self.store.looked(self.file);
        if found == LookOutcome::Ended {
            self.watching = false;
        } else {
            self.watch_flag().store(true, SeqCst);
        }
        found
    }

    /// The thread waits for its next job and owes its file no look: it ends a watch it keeps and
    /// clears its mark, and what was handed since its last lock is applied before it waits.
    pub fn rest(&mut self) {
        if self.working || self.watching {
            self.working = false;
            if self.watching {
                self.watching = false;
                self.watch_flag().store(false, SeqCst);
            }
            self.store.leave(self.file);
            self.store.settle(self.file);
        }
    }

    fn watch_flag(&self) -> &AtomicBool {
        &self.store.files[self.file].shown.watched
    }
}

impl Drop for AtWork {
    /// A thread that leaves by an unwind looks at nothing: what it left waits for the next apply,
    /// and a notification that unwound is not run again.
    fn drop(&mut self) {
        if self.working || self.watching {
            if self.watching {
                self.watch_flag().store(false, SeqCst);
            }
            self.store.leave(self.file);
            if !thread::panicking() {
                self.store.settle(self.file);
            }
        }
    }
}

impl fmt::Debug for AtWork {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("AtWork").finish_non_exhaustive()
    }
}

/// A stream's hand at the leases' files: what its frames say of its gateway's leases goes through
/// it ([`MemoryStore::hand`]), each frame to the file its lease's id names.
#[derive(Debug)]
pub struct Hand {
    gateway: GatewayId,
    handed: [AtomicU64; DecisionSlot::COUNT / 64],
}

impl Hand {
    /// Opens a stream's hand for `gateway`'s frames.
    #[must_use]
    pub fn new(gateway: GatewayId) -> Self {
        Self {
            gateway,
            handed: Default::default(),
        }
    }

    /// The gateway whose leases the hand's frames name.
    pub fn gateway(&self) -> GatewayId {
        self.gateway
    }

    fn mark(&self, at: usize) {
        let (chunk, bit) = (&self.handed[at / 64], 1 << (at % 64));
        if chunk.load(Relaxed) & bit == 0 {
            chunk.fetch_or(bit, Relaxed);
        }
    }
}

const FULL_RING_YIELDS: u32 = 64;

const FULL_RING_SLEEP: Duration = Duration::from_micros(50);

const STREAK: u64 = 1 << (u64::BITS - 1);

pub(super) struct Files {
    files: Box<[File]>,
    restores: RwLock<()>,
    faults: AtomicU64,
    #[cfg(feature = "controller")]
    pub(super) cross: Cross,
}

impl Files {
    pub(super) fn one(leases: Leases) -> Self {
        Self {
            files: Box::new([File::new(leases, None)]),
            restores: RwLock::new(()),
            faults: AtomicU64::new(0),
            #[cfg(feature = "controller")]
            cross: Cross::default(),
        }
    }

    pub(super) fn of(deciders: usize, before: &Self, leases: impl Fn() -> Leases) -> Self {
        debug_assert!(
            deciders <= DecisionSlot::COUNT,
            "a host names {} deciders at most, not {deciders}",
            DecisionSlot::COUNT
        );
        let names = 0..=u8::MAX;
        let files = names
            .take(deciders.max(1))
            .map(|number| File::new(leases(), Some(DecisionSlot::new(number))))
            .collect();
        Self {
            files,
            restores: RwLock::new(()),
            faults: AtomicU64::new(before.faults.load(Relaxed)),
            #[cfg(feature = "controller")]
            cross: Cross::default(),
        }
    }
}

impl Deref for Files {
    type Target = [File];

    fn deref(&self) -> &[File] {
        &self.files
    }
}

impl MemoryStore {
    /// The frames a file's ring holds: past them a hand waits until a holder applied before it
    /// writes its own.
    pub const HANDOVER: usize = 4_096;

    pub(crate) fn file_of(&self, lease: LeaseId) -> usize {
        let files = self.files.len();
        let named = self.blocks.file_of(lease, files);
        if named < files {
            named
        } else {
            0
        }
    }

    pub(super) fn acting(&self) -> usize {
        let acting = DecisionSlot::acting().map_or(0, |decider| usize::from(decider.number()));
        if acting < self.files.len() {
            acting
        } else {
            0
        }
    }

    /// Given once: the first stays, and the answer says whether this one was kept.
    #[cfg_attr(
        not(any(test, feature = "controller")),
        expect(dead_code, reason = "called by the served controller alone")
    )]
    pub(crate) fn tell_through(
        &self,
        notifier: impl Fn(&MemoryStore, &StoreSnapshot, &Sides, Said, Option<DecisionSlot>)
            + Send
            + Sync
            + 'static,
    ) -> bool {
        self.notifier.set(Box::new(notifier)).is_ok()
    }

    /// `true` for the first of a streak, the one its caller writes a line for.
    #[cfg_attr(
        not(any(test, feature = "controller")),
        expect(dead_code, reason = "called by the served controller alone")
    )]
    pub(crate) fn call_faulted(&self) -> bool {
        let faults = &self.files.faults;
        let first = faults.fetch_or(STREAK, Relaxed) & STREAK == 0;
        faults.fetch_add(1, Relaxed);
        first
    }

    #[cfg_attr(
        not(any(test, feature = "controller")),
        expect(dead_code, reason = "called by the served controller alone")
    )]
    pub(crate) fn call_returned(&self) {
        let faults = &self.files.faults;
        if faults.load(Relaxed) & STREAK != 0 {
            faults.fetch_and(!STREAK, Relaxed);
        }
    }

    /// How many lifecycle calls of a lease panicked and were caught, so that no request lost its
    /// decision and no thread ended.
    pub fn lifecycle_faults(&self) -> u64 {
        self.files.faults.load(Relaxed) & !STREAK
    }

    pub(super) fn tell(&self, at: usize, world: &StoreSnapshot, found: &Sides, said: Said) {
        if let Some(tell) = self.notifier.get() {
            tell(self, world, found, said, self.files[at].name);
        }
    }

    /// Marks the calling thread at work at its file and returns its place, which a decider holds
    /// from a job to an empty queue.
    pub fn at_work(self: &Arc<Self>) -> AtWork {
        // The place exists before its thread's mark does: a first lock
        // that unwinds drops the place, which clears the mark.
        let mut place = AtWork {
            store: Arc::clone(self),
            file: self.acting(),
            working: false,
            watching: false,
        };
        place.work();
        place
    }

    /// Writes the mark, then locks the turn: a hand that read nobody at work and locked is through
    /// first, and one that locks after reads the mark under the turn.
    fn begin(&self, at: usize) {
        self.files[at].begin_work();
        fence(SeqCst);
        drop(self.turn_of(at));
    }

    /// The turn is locked first and the mark written under it, with the apply after the fence, so a
    /// holder that reads this thread at work reads it after that apply.
    fn begin_watched(&self, at: usize) {
        let file = &self.files[at];
        let mut turn = file.take();
        file.begin_work();
        fence(SeqCst);
        self.applied(at, &mut turn);
    }

    fn leave(&self, at: usize) {
        self.files[at].leave_work();
        fence(SeqCst);
    }

    /// The ring is read before the apply, so a frame handed during the apply is applied but not
    /// reported.
    fn looked(&self, at: usize) -> LookOutcome {
        if !self.files[at].may_act() {
            return LookOutcome::Ended;
        }
        let mut turn = self.files[at].take();
        let fed = turn.behind.ring.waits();
        if !self.applied(at, &mut turn) {
            return LookOutcome::Ended;
        }
        if turn.records.is_empty() {
            LookOutcome::Ended
        } else if fed {
            LookOutcome::Fed
        } else {
            LookOutcome::Quiet
        }
    }

    pub(super) fn turn_of(&self, at: usize) -> Turn<'_> {
        let mut turn = self.files[at].take();
        self.applied(at, &mut turn);
        turn
    }

    pub(super) fn restoring_leases(&self) -> RwLockReadGuard<'_, ()> {
        self.files.restores.read()
    }

    #[cfg(feature = "controller")]
    pub(crate) fn try_restore_leases(&self) -> Option<RwLockReadGuard<'_, ()>> {
        self.files.restores.try_read()
    }

    /// The caller keeps `marks` across its polls; a file's mark is the least sum of ring length and
    /// the count taken, read in that order to include frames being applied.
    #[cfg(feature = "controller")]
    pub(crate) fn applied_through(&self, marks: &mut Vec<u64>) -> bool {
        marks.resize(self.files.len(), u64::MAX);
        let mut through = true;
        for (at, (file, mark)) in self.files.iter().zip(marks.iter_mut()).enumerate() {
            let progress = &file.progress;
            let mut capture = || {
                let waiting = file.shown.hands.waiting();
                *mark = (*mark).min(waiting + progress.taken.load(SeqCst));
                *mark
            };
            let reached = |mark| progress.applied.load(SeqCst) >= mark;
            let limit = capture();
            if reached(limit) {
                continue;
            }
            if file.may_act() {
                if let Some(mut turn) = file.try_take().filter(|_| !reached(limit)) {
                    self.apply_frames(at, &mut turn, |taken| taken >= limit);
                }
            }
            through &= reached(capture());
        }
        through
    }

    #[cfg(feature = "controller")]
    pub(crate) fn restores_idle(&self) -> bool {
        self.files.restores.try_write().is_some()
    }

    #[cfg(feature = "controller")]
    #[must_use = "finish the old term before taking the election lease"]
    pub(crate) fn finish_term(&self, stopped: impl Fn() -> bool) -> bool {
        let Some(_exclusive) = self.files.restores.try_write() else {
            return false;
        };
        let expired = Said::Released(None, lease::ReleaseReason::Expired);
        let mut keys = Vec::new();
        for (at, file) in self.files.iter().enumerate() {
            if stopped() {
                return false;
            }
            let Some(mut turn) = file.try_take() else {
                return false;
            };
            if !self.applied(at, &mut turn) {
                return false;
            }
            turn.collect_for_release(&mut keys);
            let mut one = OneLoad::default();
            for key in keys.drain(..) {
                if stopped() {
                    return false;
                }
                self.apply_frame(at, &mut turn, key, expired, &mut one);
            }
        }
        true
    }

    pub(super) fn sweep_turn(&self, at: usize, now: Instant) -> Option<Turn<'_>> {
        let asked = self.sweep_asked(at, now)?;
        self.sweep_taken(asked)
    }

    fn sweep_asked(&self, at: usize, now: Instant) -> Option<SweepAsked<'_>> {
        let file = &self.files[at];
        if !file.sweep_needed(now) || !file.may_act() {
            return None;
        }
        Some(SweepAsked { file, at })
    }

    /// The hint is written first, so a passed file shows its first deadline, or none, instead of a
    /// new first place's mark, which reads as reached at every pass.
    fn sweep_taken<'a>(&'a self, asked: SweepAsked<'a>) -> Option<Turn<'a>> {
        let mut turn = asked.file.take();
        turn.show_due();
        self.applied(asked.at, &mut turn).then_some(turn)
    }

    /// `false` where another thread is at work: what waits is that thread's to apply.
    pub(super) fn applied(&self, at: usize, turn: &mut Turn<'_>) -> bool {
        self.apply_frames(at, turn, |_| false)
    }

    #[inline(always)]
    fn apply_frames(
        &self,
        at: usize,
        turn: &mut Turn<'_>,
        reached_mark: impl Fn(u64) -> bool,
    ) -> bool {
        if !self.files[at].may_act() {
            return false;
        }
        let Behind { leases, ring } = &mut *turn.behind;
        let progress = &self.files[at].progress;
        let mut one = OneLoad::default();
        while ring.waits() {
            // Counted before the pop: a frame out of the ring is never missing from the count.
            let taken = progress.taken.load(Relaxed) + 1;
            progress.taken.store(taken, SeqCst);
            let Some((gateway, lease, entry)) = ring.pop() else {
                progress.taken.store(taken - 1, SeqCst);
                break;
            };
            let key = (gateway, lease);
            match entry {
                Entry::Said(said) => self.apply_frame(at, leases, key, said, &mut one),
                #[cfg(feature = "controller")]
                Entry::TakenBack(issue, reason) => {
                    self.apply_taken_back(at, leases, key, issue, reason, &mut one);
                }
            }
            progress.applied.store(taken, Release);
            if reached_mark(taken) {
                break;
            }
        }
        #[cfg(feature = "controller")]
        if !ring.waits() && self.files[at].abandons.count.load(Acquire) != 0 {
            self.drain_abandons(at, &mut turn.behind, &mut one);
        }
        true
    }

    /// A hand pushes, fences and reads the mark; a leaver clears it, fences and reads the ring
    /// under the turn, so one sees the other. Relies on crossbeam-queue 0.3.14's code, not its
    /// contract.
    #[inline(never)]
    fn settle(&self, at: usize) -> bool {
        if !self.files[at].may_act() {
            return false;
        }
        let mut turn = self.files[at].take();
        self.applied(at, &mut turn)
    }

    /// Ends a stream's hand: each file it handed to is settled once more, so its frames are applied
    /// or left to the thread at work there.
    pub fn hand_back(&self, hand: Hand) {
        for (chunk, bits) in hand.handed.iter().enumerate() {
            let mut bits = bits.load(Relaxed);
            while bits != 0 {
                let at = chunk * 64 + bits.trailing_zeros() as usize;
                bits &= bits - 1;
                if at < self.files.len() {
                    self.settle(at);
                }
            }
        }
    }

    /// A full ring blocks the caller until a holder applied, so no frame is dropped.
    pub fn hand(&self, hand: &Hand, lease: LeaseId, said: Said) {
        self.hand_entry(hand, lease, Entry::Said(said));
    }

    #[cfg(feature = "controller")]
    #[cold]
    pub(crate) fn hand_taken_back(
        &self,
        hand: &Hand,
        lease: LeaseId,
        issue: super::DecodeIssue,
        reason: lease::ReleaseReason,
    ) {
        self.hand_entry(hand, lease, Entry::TakenBack(issue, reason));
    }

    #[inline(always)]
    fn hand_entry(&self, hand: &Hand, lease: LeaseId, entry: Entry) {
        let at = self.file_of(lease);
        let mut looks = 0_u32;
        while !self.try_hand_entry(at, hand, lease, entry) {
            looks = looks.saturating_add(1);
            if looks <= FULL_RING_YIELDS {
                thread::yield_now();
            } else {
                thread::sleep(FULL_RING_SLEEP);
            }
        }
    }

    /// `false` where the ring is full and stays so: a thread at work at the file keeps what its
    /// ring holds.
    #[inline(always)]
    fn try_hand_entry(&self, at: usize, hand: &Hand, lease: LeaseId, entry: Entry) -> bool {
        let file = &self.files[at];
        let frame = (hand.gateway, lease, entry);
        loop {
            match file.shown.hands.write(frame) {
                Ok(()) => break,
                Err(_) if self.settle(at) => {}
                Err(_) => return false,
            }
        }
        hand.mark(at);
        if file.shown.watched.load(Relaxed) {
            return true;
        }
        // The hand's half of the hand-over ([`Self::settle`]).
        fence(SeqCst);
        if !file.has_worker() {
            self.settle(at);
        }
        true
    }

    pub(super) fn apply_frame(
        &self,
        at: usize,
        leases: &mut Leases,
        key: Key,
        said: Said,
        one: &mut OneLoad,
    ) {
        // Read before the change, for a release that can end the decode.
        #[cfg(feature = "controller")]
        let first = match said {
            Said::Released(None | Some(lease::Side::Decode), _) => leases.replaced_decode(&key),
            _ => None,
        };
        let found = match said {
            Said::Dispatched(dispatch, when) => leases
                .dispatched(self.counts(), &key, dispatch, when)
                .filter(|found| takes_dispatch(found, dispatch.side)),
            Said::Completed(outcome) => leases.end_side(&key, outcome.side, LeaseState::Completed),
            Said::Released(side, reason) => leases.released(&key, side, reason),
        };
        if let Some(found) = found {
            self.tell(at, one.world(self), &found, said);
            #[cfg(feature = "controller")]
            if let (Some(first), Said::Released(_, reason)) = (first, said) {
                let chosen = Sides {
                    decode: Some(first),
                    ..found
                };
                let alone = Said::Released(Some(lease::Side::Decode), reason);
                self.tell(at, one.world(self), &chosen, alone);
            }
        } else {
            self.missed(at, leases, key, said, one);
        }
    }

    #[cold]
    #[inline(never)]
    fn missed(&self, at: usize, leases: &mut Leases, key: Key, said: Said, one: &mut OneLoad) {
        match said {
            Said::Dispatched(dispatch, when) => {
                let filed = leases.filed_again(self.counts(), &key, dispatch, when);
                if let Some(found) = filed {
                    self.tell(at, one.world(self), &found, said);
                }
            }
            Said::Completed(_) | Said::Released(..) => leases.forgotten(&key),
        }
    }
}

#[cfg(feature = "controller")]
impl MemoryStore {
    pub(super) fn activate_cross(&self, until: Instant) {
        let deadline = super::micros(self.origin, until).saturating_add(1);
        self.files.cross.active_until.fetch_max(deadline, Release);
    }

    fn cross_active(&self, now: Instant) -> bool {
        let until = self.files.cross.active_until.load(Acquire);
        until != 0 && super::micros(self.origin, now).saturating_add(1) <= until
    }

    #[cold]
    #[inline(never)]
    fn drain_abandons(&self, at: usize, behind: &mut Behind, one: &mut OneLoad) {
        let (file_abandons, cross) = (&self.files[at].abandons, &self.files.cross);
        while !behind.ring.waits() && file_abandons.count.load(Acquire) != 0 {
            let mut queues = file_abandons.queues.lock();
            if queues.queued.is_empty() {
                break;
            }
            queues.draining = std::mem::take(&mut queues.queued);
            let items = queues.draining.clone();
            drop(queues);
            for abandon in &items {
                let outcome = self.end_retry(at, &mut behind.leases, abandon.ask, one);
                if outcome != RetryEnd::None {
                    abandon.state.fetch_or(outcome as usize, Release);
                }
                if abandon.files_left.fetch_sub(1, AcqRel) == 1 {
                    let flags = abandon.state.load(Acquire);
                    if flags & ABANDON_NEWER == 0 {
                        if let Some(count) = cross.deferred_again.get() {
                            count(flags & ABANDON_ENDED != 0);
                        }
                    }
                    abandon.state.fetch_or(ABANDON_DONE, Release);
                }
            }
            file_abandons.queues.lock().draining.clear();
            file_abandons.count.fetch_sub(items.len(), Release);
            cross.pending_abandons.fetch_sub(items.len(), Release);
        }
    }

    fn try_apply(&self, at: usize) {
        if let Some(mut turn) = self.files[at].try_take_if_idle() {
            self.applied(at, &mut turn);
        }
    }

    fn end_retry(&self, at: usize, leases: &mut Leases, ask: Ask, one: &mut OneLoad) -> RetryEnd {
        match leases.end_asked_again(ask) {
            Ok(Some(found)) => {
                self.tell_abandoned(at, one.world(self), &found);
                RetryEnd::Ended
            }
            Ok(None) => RetryEnd::None,
            Err(()) => RetryEnd::NewerLease,
        }
    }

    pub(crate) fn count_asked_again(&self, count: impl Fn(bool) + Send + Sync + 'static) {
        let _ = self.files.cross.deferred_again.set(Box::new(count));
    }

    #[cold]
    pub(crate) fn asked_again(&self, ask: Ask) -> Result<Option<bool>, ()> {
        let check = |at, mut turn: Turn<'_>| {
            self.applied(at, &mut turn)
                .then(|| self.end_retry(at, &mut turn, ask, &mut OneLoad::default()))
        };
        let own = self.acting();
        let mut ended = false;
        match check(own, self.files[own].take()) {
            Some(RetryEnd::Ended) if ask.max_gen == u64::MAX => return Ok(Some(true)),
            Some(RetryEnd::Ended) => ended = true,
            Some(RetryEnd::NewerLease) | None => return Err(()),
            Some(RetryEnd::None) => {}
        }
        let mut busy = Vec::new();
        if self.cross_active(ask.now) {
            for at in (0..self.files.len()).filter(|&at| at != own) {
                let got = self.files[at].try_take_if_idle();
                match got.and_then(|turn| check(at, turn)) {
                    Some(RetryEnd::None) => {}
                    Some(RetryEnd::Ended) if ask.max_gen == u64::MAX => return Ok(Some(true)),
                    Some(RetryEnd::Ended) => ended = true,
                    Some(RetryEnd::NewerLease) => return Err(()),
                    None => busy.push(at),
                }
            }
        }
        if busy.is_empty() {
            return Ok(Some(ended));
        }
        let abandon = Arc::new(Abandon {
            ask,
            files_left: AtomicUsize::new(busy.len()),
            state: AtomicUsize::new(if ended { ABANDON_ENDED } else { 0 }),
        });
        self.files
            .cross
            .pending_abandons
            .fetch_add(busy.len(), SeqCst);
        for &at in &busy {
            let file_abandons = &self.files[at].abandons;
            let mut queues = file_abandons.queues.lock();
            queues.queued.push(Arc::clone(&abandon));
            file_abandons.count.fetch_add(1, SeqCst);
        }
        fence(SeqCst);
        for at in busy {
            self.try_apply(at);
        }
        let flags = abandon.state.load(Acquire);
        if flags & ABANDON_DONE != 0 && flags & ABANDON_NEWER == 0 {
            Ok(None)
        } else {
            Err(())
        }
    }

    pub(crate) fn abandon_pending(&self, gateway: GatewayId, request: u64) -> bool {
        if self.files.cross.pending_abandons.load(Acquire) == 0 {
            return false;
        }
        let is_pending = |abandon: &Arc<Abandon>| {
            abandon.ask.gateway == gateway
                && abandon.ask.request == request
                && abandon.state.load(Acquire) & ABANDON_DONE == 0
        };
        (0..self.files.len()).any(|at| {
            let file_abandons = &self.files[at].abandons;
            if file_abandons.count.load(Acquire) == 0 {
                return false;
            }
            self.try_apply(at);
            let queues = file_abandons.queues.lock();
            queues.queued.iter().any(is_pending) || queues.draining.iter().any(is_pending)
        })
    }
}

#[cfg(test)]
#[path = "../../../tests/unit/store/memory/turn/tests.rs"]
mod tests;

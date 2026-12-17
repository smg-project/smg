//! The store's leases, split into one file per decider, each behind its own mutex: its turn.
//! Only the turn's holder writes a file. A session never writes a lease: it hands what a frame
//! says of it to the ring of the file the lease's id names ([`MemoryStore::file_of`],
//! [`MemoryStore::hand`]), as a `Decide` stream hands the release of a decision it stops at its
//! send. Whoever applies at a file applies everything handed to it, in the order handed, before it
//! reads a record, ends a dispatch deadline or issues: the engine is notified of one lease's events
//! in their order whoever applies them.
//!
//! While a decider is at work at its file ([`MemoryStore::at_work`]) no other thread applies
//! there: it applies at the points [`AtWork`] lists, so the file's cache lines stay with one
//! thread. A decider that looks at its file between jobs keeps a watch while the file holds a
//! lease, through the jobs after ([`AtWork::look`]): hands leave their frames for its next look,
//! within its host's period, so in a lull another file's decision reads what that apply writes up
//! to a period late: a worker's count (high for a lease that ended, low on a target a dispatch
//! moved a lease to) and a stage's record of lease events. With no watch and no thread at work,
//! whoever locks the turn applies: the hand itself, or the gateways' sweep
//! ([`MemoryStore::expire`]). The sweep, a stream's end ([`MemoryStore::hand_back`]), a hand
//! that finds the ring full and a reconnect's wait for its reports
//! ([`MemoryStore::applied_through`]) also apply at a watched file while its decider waits. So a
//! frame of a lease on file waits one period at most, except behind a thread that left its work by
//! an unwind or rested on its watch: what it left waits for the file's next apply.
//!
//! A decision reads its own file after everything handed to it; what another file books lags by
//! that file's next apply. A decision under a stage that may refuse on a count or on its record of
//! lease events first applies what waits ([`AtWork::apply_waiting`]).
//!
//! # Invariants
//!
//! - Lock one turn at a time, before other store locks except the restore lock. Only
//!   `MemoryStore::every_turn` holds them all, in the files' order.
//! - Under a turn: the world's load (no lock), a stage's own lock, the engine's sessions table,
//!   the journal's lock where it records a term, and the worker objects' lock the notifier reads.
//! - A standby's restore locks the store's workers', health's and loads' tables under its turns,
//!   in that order; no path locks one of those, or the locks above, and then a turn.
//! - A controller's lifecycle call runs under a turn, or after it where a decision gives its own
//!   lease up: it is bounded and calls no method of the store's leases.
//! - A registration that takes its key's pins along holds the workers lock over the engine's
//!   sessions table, each shard a leaf under it; the worker objects' lock is a leaf too.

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

/// Notifies the engine of a frame applied to a lease on file. It is handed
/// the world the frame's run loaded ([`OneLoad`]), the lease as it was
/// before the frame (both sides), what the frame said, and the decider
/// whose file the lease is on, where the store's host named its deciders.
/// A controller's notifier holds the replica's worker objects.
pub(super) type Notifier<Store, World> =
    Box<dyn Fn(&Store, &World, &Sides, Said, Option<DecisionSlot>) + Send + Sync>;

/// One load of the store's world for a run of notifications (the frames an apply finds in the
/// ring, the leases an issue ends, the leases a sweep ends in a file), loaded at the run's first
/// notification and held to its last: a run that notifies nothing loads no world. Each run builds
/// its own, so one hold of a turn may load twice. The load does not decide who is notified: the
/// controller's notifier goes by the generation in force at each notification, and loads the
/// current world itself where a generation started after the run's load (`lease_words::told`). A
/// caller passes none in: that would cost every lock a build and a drop.
#[derive(Default)]
pub(super) struct OneLoad(Option<Guard<Arc<StoreSnapshot>>>);

impl OneLoad {
    /// The world this run notifies under.
    pub(super) fn world(&mut self, store: &MemoryStore) -> &StoreSnapshot {
        self.0.get_or_insert_with(|| store.world.load())
    }
}

/// A ring entry of a lease: what a frame said of it, or the controller's
/// own take-back of a decode call's issue. No frame carries the second
/// and no host says it: only `MemoryStore::hand_taken_back` writes it.
#[derive(Clone, Copy)]
enum Entry {
    /// What a frame said, or a stream's release.
    Said(Said),
    /// One issue of a decode call taken back, and the reason.
    #[cfg(feature = "controller")]
    TakenBack(super::DecodeIssue, lease::ReleaseReason),
}

// The take-back fits in the room a `Said` leaves: no ring slot is wider
// for it.
const _: () = assert!(size_of::<Entry>() == size_of::<Said>());

/// A ring slot: the gateway, the lease, and its entry.
type Handed = (GatewayId, LeaseId, Entry);

/// A file's ring by its two ends. The queue is private to this module:
/// the rest of the file writes through the writing end, pops through the
/// reading end it holds behind the turn, and reaches the queue no other
/// way.
mod ring {
    use std::sync::Arc;

    use crossbeam_queue::ArrayQueue;

    use super::{Handed, MemoryStore};

    /// A ring of [`MemoryStore::HANDOVER`] frames, written in place and
    /// popped in the order they were handed. The ends are two types, so a
    /// hand can write a frame and pop none.
    pub(super) fn ends() -> (Hands, Reader) {
        let frames = Arc::new(ArrayQueue::new(MemoryStore::HANDOVER));
        (Hands(Arc::clone(&frames)), Reader(frames))
    }

    /// The writing end, shared by every hand.
    pub(super) struct Hands(Arc<ArrayQueue<Handed>>);

    impl Hands {
        /// Writes `frame` behind what waits, or gives it back where the
        /// ring is full. It wakes no thread: none sleeps at a ring
        /// ([`MemoryStore::hand`] says who applies).
        pub(super) fn write(&self, frame: Handed) -> Result<(), Handed> {
            self.0.push(frame)
        }

        /// Whether a frame waits.
        pub(super) fn waits(&self) -> bool {
            !self.0.is_empty()
        }

        /// How many frames wait.
        #[cfg(feature = "controller")]
        pub(super) fn waiting(&self) -> u64 {
            self.0.len() as u64
        }
    }

    /// The reading end. It lives behind the file's turn, so only the
    /// turn's holder pops a frame.
    pub(super) struct Reader(Arc<ArrayQueue<Handed>>);

    impl Reader {
        /// The oldest waiting frame.
        pub(super) fn pop(&mut self) -> Option<Handed> {
            self.0.pop()
        }

        /// Whether a frame waits: a look's read before its apply
        /// ([`MemoryStore::looked`]).
        pub(super) fn waits(&self) -> bool {
            !self.0.is_empty()
        }
    }
}

/// What a hand reads of a file at each frame, on cache lines of its own:
/// no thread writes them while the file's decider keeps its watch.
#[repr(align(128))]
struct Shown {
    /// The ring's writing end.
    hands: ring::Hands,
    /// Whether the file's decider keeps its watch ([`AtWork::look`]): a hand that reads `true`
    /// leaves its frame in the ring. Written only where a watch starts or ends.
    watched: AtomicBool,
}

/// How many of a file's frames were taken from its ring and how many of them were applied,
/// written only under the turn. Off the hands' lines: a hand never reads them.
#[repr(align(128))]
struct Progress {
    taken: AtomicU64,
    applied: AtomicU64,
}

/// Who is at work at a file, on cache lines of its own. A hand at a file
/// with no watch reads it at each frame, and the file's decider writes it
/// at each job that ends a wait, so it is kept off the lines every hand
/// reads ([`Shown`]), which no decider writes at a job. It is kept off the
/// turn's lines too, which the turn's holder writes at each issue and
/// apply: sharing a line with them, a controller with one decider served 6
/// to 8 per cent fewer decisions a second in a timed pair of runs.
#[repr(align(128))]
struct Working {
    /// The mark ([`me`]) of the file's one thread at work (its decider with a job), 0 if none. Only
    /// [`File::begin_work`], [`File::leave_work`], [`File::may_act`], [`File::has_worker`] use it.
    at_work: AtomicUsize,
}

/// What the turn guards: the file's leases and its ring's reading end.
pub(super) struct Behind {
    leases: Leases,
    ring: ring::Reader,
}

/// One decider's file of leases behind its turn, with the ring of what is
/// handed to it.
pub(super) struct File {
    /// The turn: its holder writes the file.
    turn: Mutex<Behind>,
    /// When a sweep next asks the file, written under `turn`
    /// ([`super::NextDue`]).
    next_due: Arc<super::NextDue>,
    /// What a hand reads at each frame.
    shown: Shown,
    /// Who is at work at the file: what a hand reads where the file has
    /// no watch.
    working: Working,
    progress: Progress,
    /// The decider whose file this is, where the store's host named its
    /// deciders: the engine is notified of a lease's events under it.
    name: Option<DecisionSlot>,
    /// The thread that holds the turn; 0 for none.
    #[cfg(debug_assertions)]
    holder: AtomicUsize,
}

impl File {
    fn new(leases: Leases, name: Option<DecisionSlot>) -> Self {
        let (hands, ring) = ring::ends();
        let next_due = Arc::clone(&leases.next_due);
        Self {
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

    /// Whether this file may hold work for a sweep at `now`: its deadline
    /// hint is reached, or its ring holds a frame. Read with no turn held
    /// ([`MemoryStore::sweep_asked`]).
    fn sweep_needed(&self, now: Instant) -> bool {
        self.next_due.reached(now) || self.shown.hands.waits()
    }

    /// Locks the turn and applies nothing: for a caller that applies
    /// itself ([`MemoryStore::applied`]), one that reads or raises the
    /// term, which no handed frame changes, a hold of every turn
    /// (`every_turn`: a term's rise, a standby's restore), and an
    /// operator's snapshot of the leases, which shows the file as its last
    /// holder left it.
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

    /// The turn if it is free, with nothing applied. `None` where a thread
    /// holds it: what is handed after that holder's lock waits for the
    /// next lock that applies.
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

    /// Writes the calling thread's mark ([`me`]): it works at this file.
    /// One thread at most works at a file.
    #[inline(always)]
    fn begin_work(&self) {
        let was = self.working.at_work.swap(me(), SeqCst);
        debug_assert_eq!(was, 0, "one thread works at a file");
    }

    /// Clears the mark of the thread at work at this file.
    #[inline(always)]
    fn leave_work(&self) {
        self.working.at_work.store(0, SeqCst);
    }

    /// Whether the calling thread may act at this file: no thread is at
    /// work there, or the caller is that thread. Asked with no turn held,
    /// it lets a caller pass a file whose decider works without waiting
    /// for its turn. An apply goes by a read under the turn
    /// ([`MemoryStore::applied`]).
    #[inline(always)]
    fn may_act(&self) -> bool {
        let worker = self.working.at_work.load(SeqCst);
        worker == 0 || worker == me()
    }

    /// Whether a thread is at work at this file: what a hand reads where
    /// the file has no watch.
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

/// The yes of a sweep's first read of one file
/// ([`MemoryStore::sweep_asked`]): the file may hold work for the sweep
/// and no other thread was at work there. It holds no turn and no lock,
/// so either may have changed since; the second step reads who is at work
/// again under the turn ([`MemoryStore::sweep_taken`]).
#[must_use]
struct SweepAsked<'a> {
    file: &'a File,
    at: usize,
}

/// The turn, held.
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

/// What a look says of its thread's watch ([`AtWork::look`]): whether it
/// holds, and whether the look applied a frame. Its host sets the time to
/// its next look by it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum LookOutcome {
    /// The thread keeps no watch and may wait with no bound: the file holds no lease, or another
    /// thread is at work there and what waits is that thread's.
    Ended,
    /// A lease is on file and the look applied no frame: the watch holds, and the thread owes the
    /// file its next look, by [`AtWork::look`] or by its next job.
    Quiet,
    /// A lease is on file and the look applied a frame: the watch holds as
    /// under [`LookOutcome::Quiet`], over a file whose frames flow.
    Fed,
}

/// A decider's place at its file ([`MemoryStore::at_work`]). While its thread works, hands leave
/// their frames to it. It locks its turn as the first step of its work, applies where it finds
/// the turn free at each request it takes, whatever its answer ([`AtWork::apply`]), and applies
/// at each issue and after it gives up an answer its stream refused. With no job it either looks
/// ([`AtWork::look`]), keeping its watch while the file holds a lease and owing the file its next
/// look within its host's period, or rests ([`AtWork::rest`]). Resting or dropping its place, it
/// leaves its work, ends a watch it keeps and, unless it unwinds, locks the turn once more: what
/// was handed since its last lock is applied before it waits, and hands apply in place from there.
pub struct AtWork {
    store: Arc<MemoryStore>,
    file: usize,
    working: bool,
    /// Whether the file shows this thread's watch ([`Shown::watched`]):
    /// from a look that found a lease on file to the watch's end.
    watching: bool,
}

impl AtWork {
    /// Applies what is handed if the turn is free: a decider's look at
    /// each request it takes, before the decision reads the rows' counts.
    /// Where the turn is held the request goes on and nothing is applied:
    /// what is handed waits for the next lock that applies, such as the
    /// decision's issue (a refused request has none). Another file's
    /// decision under a stage that may refuse by a report of leases holds
    /// this turn for one read ([`Self::apply_waiting`]), as the sweep
    /// holds it for a pass: a look that meets either misses, and this
    /// thread's own decision under such a stage locks the turn again with
    /// a wait.
    pub fn apply(&self) {
        if let Some(mut turn) = self.store.files[self.file].try_take() {
            self.store.applied(self.file, &mut turn);
        }
    }

    /// Applies what waits at this thread's own file and at each other file that shows a watch, for
    /// a decision under a stage that may refuse on a count it is shown or on its record of the
    /// leases' events ([`refuses_by_reports`](crate::engine::Filter::refuses_by_reports)). Its own
    /// file comes first, by a lock that waits, as [`Self::apply`] only tried it. Each watched
    /// file's turn is locked whatever its thread does; where no thread works there, this caller
    /// applies. A thread that took up a job on its watch wrote its mark under the turn, with its
    /// apply after the mark ([`AtWork::work`]): read at work under the turn, it has applied what
    /// its watch kept. Each wait is one hold of a turn, by an apply or an issue, never by a job. An
    /// unwatched file is not locked: its hands applied in place or left their frames to a thread at
    /// work there. A watch a look ended saw no lease on file, so a frame it missed moves no count
    /// but for a late dispatch filing a remembered lease again; a rest or a dropped place may leave
    /// one of a lease on file.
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

    /// The thread has a job again: it writes its mark and locks its turn,
    /// the first step of its work. With no watch the mark comes first; with
    /// one the turn does, and the mark is written under it
    /// (`MemoryStore::begin_watched` says why). A watch it keeps holds
    /// through the job, and a job starts none: hands read a thread with no
    /// watch by its mark.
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

    /// The thread has no job: it leaves its work, applies what was handed
    /// since its last lock and says where its watch stands, and so what it
    /// owes the file ([`LookOutcome`]). A watch starts here where the file
    /// holds a lease and the thread kept none.
    #[must_use = "a thread that keeps its watch owes its file the next look"]
    pub fn look(&mut self) -> LookOutcome {
        if self.working {
            self.working = false;
            self.store.leave(self.file);
        }
        match self.store.looked(self.file) {
            // A watch ends by clearing its flag, then one more look. A
            // thread that kept none has no flag to clear.
            LookOutcome::Ended if self.watching => self.end_watch(),
            LookOutcome::Ended => LookOutcome::Ended,
            stands => {
                if !self.watching {
                    // A hand that read no flag read who is at work after its fence: it
                    // applied in place, or the look above applied its frame.
                    self.watching = true;
                    self.watch_flag().store(true, SeqCst);
                }
                stands
            }
        }
    }

    /// Ends the watch of a thread whose look found no lease on file, and
    /// says where the watch stands after all. The flag is cleared first
    /// and the file looked at once more after it. A hand that read the old
    /// flag left its frame in the ring: this look applies it, or finds no
    /// lease on file and the frame names none. A lease it finds, filed by
    /// another thread since the first look, keeps the watch: its frames
    /// may wait in the ring.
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

    /// The thread waits for its next job and owes its file no look: it
    /// ends a watch it keeps and clears its mark, and what was handed since
    /// its last lock is applied before it waits. Hands apply in place from
    /// there. A thread that kept no watch leaves no frame behind: its hands
    /// read who is at work, with a fence on both sides. One that ends a
    /// watch here clears the flag over leases on file: a hand that read
    /// the old flag may leave a frame of one after this lock, for the
    /// file's next apply: the next hand's, which applies in place, or the
    /// sweep's pass.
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

    /// The flag of this place's watch, as its file shows it.
    fn watch_flag(&self) -> &AtomicBool {
        &self.store.files[self.file].shown.watched
    }
}

impl Drop for AtWork {
    /// A thread that leaves by an unwind looks at nothing: what it left
    /// waits for the next apply, and a notification that unwound is not
    /// run again under it. A watch it keeps ends either way, as at a rest
    /// ([`AtWork::rest`]): hands apply in place.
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

/// A stream's hand at the leases' files: what its frames say of its
/// gateway's leases goes through it ([`MemoryStore::hand`]), each frame to
/// the file its lease's id names. It holds no ring: the store it is
/// handed through owns the files whose rings hold its frames.
#[derive(Debug)]
pub struct Hand {
    gateway: GatewayId,
    /// The files the hand handed to, one bit per file: its stream's end
    /// looks at each once more ([`MemoryStore::hand_back`]).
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

    /// Notes that the hand handed to the file at `at`.
    fn mark(&self, at: usize) {
        let (chunk, bit) = (&self.handed[at / 64], 1 << (at % 64));
        if chunk.load(Relaxed) & bit == 0 {
            chunk.fetch_or(bit, Relaxed);
        }
    }
}

/// How many times a hand at a full ring yields between looks before it
/// sleeps between them ([`MemoryStore::hand`]).
const FULL_RING_YIELDS: u32 = 64;

/// How long a hand at a full ring sleeps between its looks once it has
/// yielded [`FULL_RING_YIELDS`] times: well under a decision's budget.
const FULL_RING_SLEEP: Duration = Duration::from_micros(50);

/// The bit of the files' fault count that says the last lifecycle call
/// panicked: a streak of faults writes one line.
const STREAK: u64 = 1 << (u64::BITS - 1);

/// The store's files of leases, one per decider.
pub(super) struct Files {
    files: Box<[File]>,
    restores: RwLock<()>,
    /// The lifecycle calls that panicked, below a bit ([`STREAK`]) that says the last call did
    /// ([`MemoryStore::lifecycle_faults`]).
    faults: AtomicU64,
}

impl Files {
    /// One file with no decider named: the store of a host that names
    /// none.
    pub(super) fn one(leases: Leases) -> Self {
        Self {
            files: Box::new([File::new(leases, None)]),
            restores: RwLock::new(()),
            faults: AtomicU64::new(0),
        }
    }

    /// One file per decider, each over the leases `leases` makes: a host
    /// names [`DecisionSlot::COUNT`] deciders at most. The fault count carries over.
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
    /// The frames a file's ring holds: past them a hand waits until a
    /// holder applied before it writes its own.
    pub const HANDOVER: usize = 1_024;

    /// The file a lease's id names
    /// ([`Blocks::file_of`](super::blocks::Blocks::file_of)): an id of the
    /// leading term by its block's byte, an id of a kept term by that
    /// term's table, any other id by its block modulo the files.
    pub(crate) fn file_of(&self, lease: LeaseId) -> usize {
        let files = self.files.len();
        let named = self.blocks.file_of(lease, files);
        if named < files {
            named
        } else {
            0
        }
    }

    /// The file of the decider the calling thread acts as; the first for
    /// a thread that names none and for a name past the files.
    pub(super) fn acting(&self) -> usize {
        let acting = DecisionSlot::acting().map_or(0, |decider| usize::from(decider.number()));
        if acting < self.files.len() {
            acting
        } else {
            0
        }
    }

    /// Gives the store the controller's notifier: what notifies the engine
    /// of a frame applied to a lease on file. Given once: the first stays,
    /// and the answer says whether this one was kept.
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

    /// A lifecycle call the controller made for a lease panicked and was
    /// held: counted. `true` for the first of a streak, the one its caller
    /// writes a line for.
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

    /// A lifecycle call the controller made for a lease returned: a streak
    /// of faults ends. One load where no streak is open, so a call that
    /// returns writes nothing the deciders share.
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

    /// How many lifecycle calls of a lease panicked and were held: each
    /// cost no request its decision and ended no thread.
    pub fn lifecycle_faults(&self) -> u64 {
        self.files.faults.load(Relaxed) & !STREAK
    }

    /// Notifies the engine of what `said` did to the lease as `found` held
    /// it, on the file at `at`: under `world` and the file's decider's name.
    pub(super) fn tell(&self, at: usize, world: &StoreSnapshot, found: &Sides, said: Said) {
        if let Some(tell) = self.notifier.get() {
            tell(self, world, found, said, self.files[at].name);
        }
    }

    /// The calling thread's place at its file, at work: a decider's, from
    /// a job to an empty queue. The file is that of the decider the thread
    /// acts as ([`DecisionSlot::acting`]), and one thread at a time works
    /// at a file.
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

    /// The calling thread writes its mark at the file at `at`, then locks the turn: the first step
    /// of its work. A hand that read nobody at work and locked the turn is through before this
    /// thread acts, and one that locks it after this step reads the mark under the turn. A thread
    /// that keeps its watch over the file begins by [`Self::begin_watched`].
    fn begin(&self, at: usize) {
        self.files[at].begin_work();
        fence(SeqCst);
        drop(self.turn_of(at));
    }

    /// [`Self::begin`] for a thread that keeps its watch over the file at `at`. What the watch kept
    /// was handed while nobody worked, and a decision that may refuse by a report of leases reads
    /// after it ([`AtWork::apply_waiting`]). So the turn is locked first and the mark written under
    /// it, with the apply after the fence: whoever holds the turn and reads this thread at work
    /// reads it after that apply. The fence is still its half of the hand-over ([`Self::settle`]).
    fn begin_watched(&self, at: usize) {
        let file = &self.files[at];
        let mut turn = file.take();
        file.begin_work();
        fence(SeqCst);
        self.applied(at, &mut turn);
    }

    /// The thread at work at the file at `at` leaves its work: it clears
    /// its mark, with a fence after the write. The lock that follows, its
    /// look ([`Self::looked`]) or its last apply, is the leaver's half of
    /// the hand-over ([`Self::settle`]).
    fn leave(&self, at: usize) {
        self.files[at].leave_work();
        fence(SeqCst);
    }

    /// A look at the file at `at` by its own decider with no job: applies what waits under the turn
    /// and says where the watch stands. The ring is read before the apply, so a frame handed during
    /// the apply is applied but not reported: the time to the next look then grows once where it
    /// would have fallen. [`LookOutcome::Ended`] where the file holds no lease or another thread is
    /// at work there.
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

    /// The turn of the file at `at`, with everything handed applied where
    /// the caller may act at that file ([`Self::applied`]).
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

    /// Whether each file applied the frames handed before the first call with `marks`.
    /// The mark is the least sum of ring length and the count taken, read in that order to
    /// include frames being applied. A poll may apply up to the mark if the turn is free.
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

    /// The closed fence keeps new batches out. A busy file defers the rest to the next pass.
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

    /// The turn of the file at `at` for a sweep at `now`, with everything
    /// handed applied: the sweep's whole admission to a file, in two steps
    /// ([`Self::sweep_asked`], [`Self::sweep_taken`]). `None` where either
    /// step passes the file.
    pub(super) fn sweep_turn(&self, at: usize, now: Instant) -> Option<Turn<'_>> {
        let asked = self.sweep_asked(at, now)?;
        self.sweep_taken(asked)
    }

    /// The first step of a sweep's admission to the file at `at`: a read with no turn held, so the
    /// sweep locks no turn of a file where it finds another thread at work. `None` where the file's
    /// hint and ring say that it holds no work for a sweep at `now` ([`File::sweep_needed`]), or
    /// another thread is at work there ([`File::may_act`]).
    fn sweep_asked(&self, at: usize, now: Instant) -> Option<SweepAsked<'_>> {
        let file = &self.files[at];
        if !file.sweep_needed(now) || !file.may_act() {
            return None;
        }
        Some(SweepAsked { file, at })
    }

    /// The second step: locks the file's turn (waiting where another thread holds it), writes the
    /// file's hint ([`Leases::show_due`]) and applies what was handed ([`Self::applied`]). `None`
    /// where that apply finds another thread at work under the turn. The hint is written first, so
    /// a file passed there shows its first deadline, or none, instead of a new first place's mark,
    /// which reads as reached at every pass ([`super::NextDue`]).
    fn sweep_taken<'a>(&'a self, asked: SweepAsked<'a>) -> Option<Turn<'a>> {
        let mut turn = asked.file.take();
        turn.show_due();
        self.applied(asked.at, &mut turn).then_some(turn)
    }

    /// Applies what waits at the file at `at`, under its turn, where the
    /// caller may act as its decider: the thread at work at the file, or
    /// any thread while none is, read under the turn. `false` where
    /// another thread is at work: what waits is that thread's to apply,
    /// so no thread acts as a decider beside it. The engine is notified of
    /// the frames it finds under one load of the world ([`OneLoad`]).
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
        true
    }

    /// Applies what waits at the file at `at` unless another thread is at work there, read first
    /// with no turn held (its turn is not taken from it) and again under the turn; says whether it
    /// did. A hand at an unwatched file ends its half of the hand-over here, as does a thread
    /// that rests or drops its place without an unwind. Inlined, it costs each hand 3 instructions.
    ///
    /// # Invariants
    /// - A hand pushes its frame, fences (`SeqCst`) and reads the mark; a leaver clears its mark,
    ///   fences and reads the ring under the turn ([`Self::leave`]). No test tells fence from none.
    /// - Both reads missing would put each fence before the other in C++20's one `SeqCst` order,
    ///   so the leaver's lock finds the frame, or the hand reads the cleared mark or a later one.
    /// - The ring's pair is its tail: a push's exchange, an empty pop's load; a pop waits for a
    ///   moved tail's slot. `crossbeam-queue` 0.3.14's code, not its contract: reread on an update.
    /// - A thread that begins work writes its mark, fences, then locks ([`Self::begin`]): its first
    ///   lock finds the frame of a hand that missed the mark, a later lock one that read it.
    /// - One that begins on its watch marks and fences under the turn, then applies
    ///   ([`Self::begin_watched`]): that apply is the first lock for a hand that read no flag yet.
    #[inline(never)]
    fn settle(&self, at: usize) -> bool {
        if !self.files[at].may_act() {
            return false;
        }
        let mut turn = self.files[at].take();
        self.applied(at, &mut turn)
    }

    /// A stream's end: each file it handed to is looked at once more, so
    /// what it handed is applied before its session leaves, or is left to
    /// the thread at work there. A decider gives back the hand of a refused
    /// answer's release too: it is the thread at work at its file, so it
    /// applies. A hand dropped without this call loses nothing: its frames
    /// wait for the next apply.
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

    /// Writes what a frame said of `lease` into the ring of the file the lease's id names. Where
    /// the file's decider keeps its watch the frame waits for its next lock, one period of its host
    /// away at most. The flag is read with no fence after the write, so a hand can read the old
    /// flag after a watch's last look: its frame then names no lease on file (or, after a rest on
    /// the watch, [`AtWork::rest`], may name one) and waits for the file's next apply; where
    /// another thread files that lease after the look, that apply is the next hand's, in place, or
    /// the sweep's next pass. With no watch, whoever may act at the file next applies the frame: a
    /// thread at work there, or this caller where none is.
    ///
    /// A full ring blocks the caller until a holder applied, so no frame is dropped: it applies
    /// where no thread is at work, else waits, yielding then sleeping, for that thread's first look
    /// at a request it takes, whatever its answer, that finds the turn free.
    pub fn hand(&self, hand: &Hand, lease: LeaseId, said: Said) {
        self.hand_entry(hand, lease, Entry::Said(said));
    }

    /// Hands the file `lease`'s id names the take-back of `issue`, one
    /// issue of a decode call, under `reason`: what a `Decide` stream hands
    /// for an answer of that call that is not sent. It goes the way of
    /// [`Self::hand`], so whoever may act at the file applies it, and no
    /// stage hears it beside its decider at work. Where that issue is still
    /// current the side returns to chosen and its engine hears the decode
    /// side's release. Where the side moved since, by a dispatch, a
    /// repeat's take-back or a later issue, nothing moves and the engine is
    /// not notified.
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

    /// [`Self::hand`] for either kind of ring entry, inlined: a frame keeps
    /// the loop of a hand with one kind of entry, and the take-back pays
    /// its copy on a path few answers take.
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

    /// Writes an entry of `lease` into the file's ring and marks the hand.
    /// `false` where the ring is full and stays so: a thread at work at the
    /// file keeps what its ring holds.
    #[inline(always)]
    fn try_hand_entry(&self, at: usize, hand: &Hand, lease: LeaseId, entry: Entry) -> bool {
        let file = &self.files[at];
        let frame = (hand.gateway, lease, entry);
        loop {
            match file.shown.hands.write(frame) {
                Ok(()) => break,
                // The caller applies where no thread is at work, and
                // looks again: a thread at work keeps what its ring holds.
                Err(_) if self.settle(at) => {}
                Err(_) => return false,
            }
        }
        hand.mark(at);
        // A watched file: the frame is its decider's. The flag shares its
        // cache line only with the ring's writing end, and no decider
        // writes it at a job.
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

    /// Applies what one frame said of the lease under `key` on the file at `at`: reads the record,
    /// changes it and notifies the engine of the sides the record held as the frame found it. A
    /// lease not on file is no error and notifies nothing (its deadline ended it, or its gateway
    /// decided the request itself); nor does a dispatch on a side an earlier dispatch moved, or a
    /// frame on an ended side of a pair's lease. A dispatch at an index where a chosen side's pick
    /// holds no target moves nothing and is handed on all the same. [`Self::missed`] may notify,
    /// all the same, two dispatches that moved no side: one naming a lease the file remembers after
    /// its deadline ended it, and one on a side that ending took while the pair's other side was in
    /// flight. A release that ends the side a decode call issued ends the chosen side it replaced
    /// too, and the engine hears it as the release of a still-chosen decode, named alone: the
    /// session table hears it, under the verdict the first decision stated, and no stage does.
    pub(super) fn apply_frame(
        &self,
        at: usize,
        leases: &mut Leases,
        key: Key,
        said: Said,
        one: &mut OneLoad,
    ) {
        // Read before the change, for a release that can end the decode:
        // one that names it, or no side.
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

    /// A frame under `key` on the file at `at` that moved no side: a dispatch may file again a
    /// lease the file remembers after its deadline, or take up a side of the pair on file
    /// ([`Leases::filed_again`] says when), the engine handed the answer, its named side released
    /// as abandoned (`Sides::filed_again_by`); a release or an end only forgets a remembered lease
    /// ([`Leases::forgotten`]). Cold: a frame that found its lease reads none of this.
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

#[cfg(test)]
#[path = "../../../tests/unit/store/memory/turn/tests.rs"]
mod tests;

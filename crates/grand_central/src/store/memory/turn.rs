//! The store's leases, split into one file per decider, each behind a
//! mutex of its own: its turn. Only the turn's holder writes a file. A
//! session never writes a lease: it hands what a frame says of the lease
//! to the lease's file. A `Decide` stream hands the release of a decision
//! it stops at its send the same way; what is said below of a session
//! holds for every hand.
//!
//! # Which file
//!
//! A decider issues into its own file, and a lease's id names that file
//! for as long as the lease can be on file ([`MemoryStore::file_of`]): a
//! frame finds its lease's file by the id, with no turn held. A session
//! reads its frame whole and hands what it says to that file's ring
//! ([`MemoryStore::hand`]). Whoever applies at a file applies everything
//! handed to it before it reads a record, ends a dispatch deadline or
//! issues, in the order the frames were handed, so the engine is notified
//! of one lease's events in their order whoever applies them. A ring is
//! written in place, holds [`MemoryStore::HANDOVER`] frames and never
//! grows; a hand that finds it full blocks ([`MemoryStore::hand`]).
//!
//! # Who applies
//!
//! A decider with a job is at work at its file ([`MemoryStore::at_work`])
//! and applies what is handed to it at the points [`AtWork`] lists. While
//! it is at work no other thread applies at its file: a thread that holds the
//! turn and finds the decider at work applies nothing, and what was
//! handed waits for the decider's next lock. So a file's cache lines stay
//! with the one thread that reads them.
//!
//! A decider that waits for a job keeps a watch while its file holds a
//! lease ([`AtWork::look`]): it looks at the file again within its host's
//! period, and a hand leaves its frame in the ring for that look. The
//! watch starts at a look that finds a lease on file and holds through
//! the jobs after it. A hand reads it from a flag the decider writes only
//! where a watch starts or ends, so a hand to a watched file writes the
//! ring and reads nothing a decider writes at a job. The price is a lag
//! in a lull: a frame handed while the decider waits is applied at most
//! one period later, and another file's decision reads what that apply
//! writes that much later: its worker's count (high for a lease that
//! ended, low on a target a dispatch moved a lease to) and what a stage
//! keeps of a lease's events. A look says whether it applied a frame
//! ([`LookOutcome`]), and its host sets the time to the next look by
//! that: short while frames flow, longer over a quiet file.
//!
//! A watch ends where a look finds no lease on file
//! ([`AtWork::end_watch`]), and where its thread rests or drops its place
//! ([`AtWork::rest`]), leases on file or none. A frame handed against the
//! old flag waits for the file's next apply; [`MemoryStore::hand`] says
//! what it can name and when that apply comes.
//!
//! With no watch at a file and no thread at work there, whoever locks the
//! turn applies: the hand itself, as at a file no decider was started
//! for, and the gateways' sweep, which ends the file's leases past their
//! dispatch deadline ([`MemoryStore::expire`]). The sweep applies at a
//! watched file too while its decider waits, and so do a stream's end
//! ([`MemoryStore::hand_back`]) and a hand that finds the ring full. So a
//! frame of a lease on file waits one period at most, except behind a
//! thread that left its work by an unwind or rested on its watch: what it
//! left waits for the next apply.
//!
//! # The hand-over, where a file shows no watch
//!
//! A frame handed while the file's decider leaves its work waits on no
//! lull: the leaver's last lock finds it, or the hand reads the cleared
//! mark the leaver wrote, or a later mark. A hand at a watched file reads
//! the watch flag and no mark: its frame waits for the watching thread's
//! next apply, and nothing below is asked there.
//!
//! The proof rests on the language's memory model. It asks nothing of a
//! processor's own ordering, and no test tells a fence from none. A hand
//! writes its frame, passes a `SeqCst` fence and reads who is at work
//! ([`MemoryStore::hand`]). A thread that leaves its work clears its mark,
//! passes such a fence and reads the ring under the turn
//! ([`MemoryStore::settle`]). Two pairs of a write and a read cross. The
//! ring's pair is the queue's tail: a push has moved the tail by an atomic
//! exchange before it returns, and a pop reports an empty ring only by a
//! read of the tail. Both are facts of `crossbeam-queue` 0.3.14's code,
//! not of its documented contract: on a version change, read its push and
//! its pop again. The other pair is the at-work mark: the leaver stores
//! it and the hand loads it.
//!
//! Atomics follow the C++20 model, which keeps one total order of every
//! `SeqCst` operation and fence. Where a read takes a value older than a
//! write of the same object, a fence before the read in its thread comes
//! in that order before a fence after the write in its thread. Suppose
//! both reads missed. The leaver read the tail as it was before the
//! hand's push, so the leaver's fence comes before the hand's. The hand
//! read the leaver still at work, a value older than the leaver's store,
//! so the hand's fence comes before the leaver's. One order cannot hold
//! both, so one read sees the other's write. A pop that reads a moved
//! tail waits for the slot's stamp and takes the frame. A hand that reads
//! nobody at work locks the turn and applies what waits; where a thread
//! began work since, the frame is left to that thread. That thread wrote
//! its mark, passed a fence of its own and locked the turn
//! ([`MemoryStore::begin`]): its first lock finds the frame of a hand that
//! missed the mark, and a later one the frame of a hand that read it. A
//! thread that begins while it keeps its watch already holds the turn as it
//! writes the mark and passes the fence, and applies under it
//! ([`MemoryStore::begin_watched`]): that apply takes the place of the
//! other's first lock, for a hand that read no watch flag yet. None of it
//! leans on the orderings the queue gives its own reads and writes.
//!
//! # Decisions and other files
//!
//! A decision reads its own file after everything handed to it. A row
//! that another file's leases book lags by that file's next apply: a
//! worker's count is one atomic per row, stepped under the turn of the
//! file that books it, and a stage's own record of a lease's events is
//! written where the lease's frame is applied. A stage that places by
//! either places elsewhere. A stage that may refuse on a count it is
//! shown, or on the lease events it was notified of, has its decision
//! first apply what waits ([`AtWork::apply_waiting`]): at its own file by
//! a lock that waits, and at each other file that shows a watch. Which
//! stages may is their answer to
//! [`Filter::refuses_by_reports`](crate::engine::framework::Filter::refuses_by_reports):
//! a stage that does not answer may, as a plugin's or a host's own. Each
//! built-in stage of this crate answers no, and one that comes to refuse on
//! a count or on its record must answer yes.
//!
//! # Lock order
//!
//! Written here once: a file's turn is locked first or not at all, and
//! one turn at a time. The term's rise holds every turn, in the files'
//! order (`set_term`, `follow_term`), and so does a standby's restore,
//! from its start until it has read the ids on file
//! ([`MemoryStore::restore_from`]). Under a turn come the world's load (no
//! lock), a stage's own lock, the engine's sessions table, the journal's
//! lock where it records a term (`Journal::term_rose`,
//! `Journal::term_followed`), and the lock of the worker objects the
//! engine's notifier reads, a leaf lock. A standby's restore locks the
//! store's tables under its turns too: the workers', the health's and the
//! loads', in that order. No path locks one of those and then a turn. So
//! a controller's lifecycle call runs under a turn, or after it where a
//! decision gives its own lease up: it is bounded and calls no method of
//! the store's leases. A registration that takes its key's pins along
//! holds the workers lock over the engine's sessions table, each shard a
//! leaf under it. A debug build marks the thread that holds a turn and
//! panics on a second lock of it by that thread.

use std::{
    fmt,
    ops::{Deref, DerefMut},
    sync::{
        atomic::{
            fence, AtomicBool, AtomicU64, AtomicUsize,
            Ordering::{Relaxed, SeqCst},
        },
        Arc, OnceLock,
    },
    thread,
    time::{Duration, Instant},
};

use arc_swap::Guard;
use parking_lot::{Mutex, MutexGuard};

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
type Teller =
    Arc<dyn Fn(&MemoryStore, &StoreSnapshot, &Sides, Said, Option<DecisionSlot>) + Send + Sync>;

/// One load of the store's world for a run of notifications, loaded at
/// the run's first and held to its last. A run is one loop's: the frames
/// an apply finds in the ring, the leases an issue ends, the leases a
/// sweep ends in a file. So a run that notifies nothing loads no world,
/// and one that notifies many loads one. Each run builds its own, so one
/// hold of a turn may load twice. The load does not decide who is
/// notified: the controller's notifier goes by the generation in force at
/// each notification, and loads the current world itself where a
/// generation started after the run's load (`lease_words::told`). A
/// caller passes none in: that would cost every lock a build and a drop,
/// whatever the lock found.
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
/// and no host says it: only [`MemoryStore::hand_taken_back`] writes it.
#[derive(Clone, Copy)]
enum Word {
    /// What a frame said, or a stream's release.
    Said(Said),
    /// One issue of a decode call taken back, and the reason.
    #[cfg(feature = "controller")]
    TakenBack(super::DecodeIssue, lease::ReleaseReason),
}

// The take-back fits in the room a `Said` leaves: no ring slot is wider
// for it.
const _: () = assert!(size_of::<Word>() == size_of::<Said>());

/// A ring entry: the gateway, the lease, and what was said of it.
type Handed = (GatewayId, LeaseId, Word);

/// A file's ring by its two ends. The queue is private to this module:
/// the rest of the file writes through the writing end, takes through the
/// reading end it holds behind the turn, and reaches the queue no other
/// way.
mod ring {
    use std::sync::Arc;

    use crossbeam_queue::ArrayQueue;

    use super::{Handed, MemoryStore};

    /// A ring of [`MemoryStore::HANDOVER`] frames, written in place and
    /// taken in the order they were handed. The ends are two types, so a
    /// hand can write a frame and take none.
    pub(super) fn ends() -> (Hands, Taker) {
        let frames = Arc::new(ArrayQueue::new(MemoryStore::HANDOVER));
        (Hands(Arc::clone(&frames)), Taker(frames))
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
    }

    /// The reading end. It lives behind the file's turn, so only the
    /// turn's holder takes a frame.
    pub(super) struct Taker(Arc<ArrayQueue<Handed>>);

    impl Taker {
        /// The oldest waiting frame.
        pub(super) fn take(&mut self) -> Option<Handed> {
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
    /// Whether the file's decider keeps its watch: with a job or without,
    /// it applies what the ring holds within its host's period
    /// ([`AtWork::look`]). A hand that reads `true` leaves its frame in
    /// the ring. Written where a watch starts and where it ends.
    watched: AtomicBool,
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
    /// The mark ([`me`]) of the thread at work at the file, 0 for none: at
    /// most one, the file's decider with a job. Read and written only by
    /// [`File::begin_work`], [`File::leave_work`], [`File::may_act`] and
    /// [`File::has_worker`].
    at_work: AtomicUsize,
}

/// What the turn guards: the file's leases and its ring's reading end.
pub(super) struct Behind {
    leases: Leases,
    ring: ring::Taker,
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
    /// The thread keeps no watch: the file holds no lease, and a watch it
    /// kept has ended (its flag cleared first, then one more look). Hands
    /// apply in place, and the thread may wait with no bound. Also
    /// returned where another thread is at work at the file: what waits
    /// there is that thread's.
    Ended,
    /// A lease is on file and the look applied no frame: the watch holds
    /// over a quiet file. Hands leave their frames in the ring, and the
    /// thread owes the file its next look, by [`AtWork::look`] or by its
    /// next job.
    Quiet,
    /// A lease is on file and the look applied a frame: the watch holds as
    /// under [`LookOutcome::Quiet`], over a file whose frames flow.
    Fed,
}

/// A decider's place at its file ([`MemoryStore::at_work`]). While its
/// thread works, hands leave what they hand to that file to it. It locks
/// its turn as the first step of its work, applies where it finds the
/// turn free at each request it takes, whatever its answer
/// ([`AtWork::apply`]), and applies at each issue and after it gives up
/// an answer its stream refused. A thread with no job looks at its file
/// ([`AtWork::look`]) and keeps its watch while the file holds a lease:
/// hands still leave their frames to it, and it owes the file its next
/// look within its host's period. A thread that rests ([`AtWork::rest`])
/// or drops its place leaves its work, ends a watch it keeps and, unless
/// it unwinds, locks the turn once more: what was handed after its last
/// lock is applied before the thread waits, and hands apply in place from
/// there. A thread that rests after each job never looks, and keeps no
/// watch.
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

    /// Applies what waits at this thread's own file and at each other file
    /// that shows a watch, for a decision under a stage that may refuse on
    /// a count it is shown or on its record of the leases' events: the
    /// stage then reads what a hand would have applied in place. Its own
    /// file comes first, by a lock that waits: the look at this request
    /// only tried the turn ([`Self::apply`]), and another file's decision
    /// under such a stage may have held it then. It then locks each
    /// watched file's turn, whatever that file's thread does. Where no
    /// thread works there, this caller applies, as any thread may. A
    /// thread that took up a job while it kept its watch wrote its mark
    /// under the turn, with its apply after the mark ([`AtWork::work`]):
    /// read at work under the turn, it has applied what its watch kept,
    /// and what is handed from there is its own. Each wait is one hold of
    /// a file's turn, by an apply or an issue, never by a job.
    pub fn apply_waiting(&self) {
        drop(self.store.turn_of(self.file));
        let files = 0..self.store.files.len();
        for at in files.filter(|at| *at != self.file) {
            // `SeqCst`: read in the one order of the watch flag's writes.
            // A file that shows no watch holds nothing for this decision:
            // its hands applied in place or left their frames to a thread
            // at work there, and a watch ended by a look found no lease on
            // file, so a frame its last look missed moves no count, but for
            // a late dispatch that files again a lease the file remembers
            // (`MemoryStore::missed`). A watch ended by a rest or a dropped
            // place may leave a frame of a lease on file to the file's next
            // apply. Its turn is not locked.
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
                    // A hand that read no flag read who is at work after
                    // its fence: it applied in place, or the look above
                    // applied its frame. The watch starts with nothing
                    // left behind it.
                    self.watching = true;
                    self.word().store(true, SeqCst);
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
        self.word().store(false, SeqCst);
        fence(SeqCst);
        let found = self.store.looked(self.file);
        if found == LookOutcome::Ended {
            self.watching = false;
        } else {
            self.word().store(true, SeqCst);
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
                self.word().store(false, SeqCst);
            }
            self.store.leave(self.file);
            self.store.settle(self.file);
        }
    }

    /// The flag of this place's watch, as its file shows it.
    fn word(&self) -> &AtomicBool {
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
                self.word().store(false, SeqCst);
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
/// handed through owns the files that take its frames.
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
        let (word, bit) = (&self.handed[at / 64], 1 << (at % 64));
        if word.load(Relaxed) & bit == 0 {
            word.fetch_or(bit, Relaxed);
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

/// The store's files of leases, one per decider, and the notifier the
/// engine hears their events through.
pub(super) struct Files {
    files: Box<[File]>,
    /// The controller's notifier, given once.
    teller: OnceLock<Teller>,
    /// The lifecycle calls that panicked, below a bit that says the last
    /// call did ([`MemoryStore::lifecycle_faults`]): read beside the
    /// notifier at each notification, written at a fault and at the first
    /// return after one.
    faults: AtomicU64,
}

impl Files {
    /// One file with no decider named: the store of a host that names
    /// none.
    pub(super) fn one(leases: Leases) -> Self {
        Self {
            files: Box::new([File::new(leases, None)]),
            teller: OnceLock::new(),
            faults: AtomicU64::new(0),
        }
    }

    /// One file per decider, each over the leases `leases` makes: a host
    /// names [`DecisionSlot::COUNT`] deciders at most. The notifier and the
    /// fault count of the files `before` carry over.
    pub(super) fn of(deciders: usize, before: &Self, leases: impl Fn() -> Leases) -> Self {
        let names = 0..=u8::MAX;
        let files = names
            .take(deciders.max(1))
            .map(|number| File::new(leases(), Some(DecisionSlot::new(number))))
            .collect();
        Self {
            files,
            teller: before.teller.clone(),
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
        teller: impl Fn(&MemoryStore, &StoreSnapshot, &Sides, Said, Option<DecisionSlot>)
            + Send
            + Sync
            + 'static,
    ) -> bool {
        self.files.teller.set(Arc::new(teller)).is_ok()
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
        if let Some(tell) = self.files.teller.get() {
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

    /// The calling thread writes its mark at the file at `at`, then locks
    /// the turn: the first step of its work. A hand that read nobody at
    /// work and locked the turn is through before this thread acts, and
    /// one that locks it after this step reads the mark under the turn. A
    /// thread that keeps its watch over the file begins by
    /// [`Self::begin_watched`].
    fn begin(&self, at: usize) {
        self.files[at].begin_work();
        fence(SeqCst);
        drop(self.turn_of(at));
    }

    /// [`Self::begin`] for a thread that keeps its watch over the file at
    /// `at`. Its hands read the watch flag and not who works, so what the
    /// watch kept was handed while nobody worked: a hand at a file with no
    /// watch would have applied it in place, and a decision that may
    /// refuse by a report of leases reads after it
    /// ([`AtWork::apply_waiting`]). So the turn is locked first, and the
    /// mark is written under it, with the lock's apply after its fence:
    /// whoever holds the turn and reads this thread at work reads it after
    /// that apply. The fence is still the worker's half of the hand-over
    /// ([`Self::settle`]): a hand that read no watch flag yet, and nobody
    /// at work, wrote its frame before the mark.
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

    /// A look at the file at `at` by its own decider with no job: what
    /// waits is applied under the turn, and the answer is where the watch
    /// stands after it: whether the file holds a lease, and whether this
    /// look applied a frame. The look reads the ring under its turn before
    /// the apply, which every lock shares and which counts no frame. A
    /// frame handed while the look applies is applied all the same and not
    /// reported: the time to the next look then grows once where it would
    /// have fallen. [`LookOutcome::Ended`] too where another thread is at
    /// work there: what waits is that thread's.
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

    /// The turn of the file at `at` for a sweep at `now`, with everything
    /// handed applied: the sweep's whole admission to a file, in two steps
    /// ([`Self::sweep_asked`], [`Self::sweep_taken`]). `None` where either
    /// step passes the file.
    pub(super) fn sweep_turn(&self, at: usize, now: Instant) -> Option<Turn<'_>> {
        let asked = self.sweep_asked(at, now)?;
        self.sweep_taken(asked)
    }

    /// The first step of a sweep's admission to the file at `at`: a read
    /// with no turn held, so that the sweep locks no turn of a file where
    /// it finds another thread at work. `None` where the file's hint and
    /// ring say that it holds no work for a sweep at `now`
    /// ([`File::sweep_needed`]), or another thread is at work there
    /// ([`File::may_act`]).
    fn sweep_asked(&self, at: usize, now: Instant) -> Option<SweepAsked<'_>> {
        let file = &self.files[at];
        if !file.sweep_needed(now) || !file.may_act() {
            return None;
        }
        Some(SweepAsked { file, at })
    }

    /// The second step, after the first read's yes. It locks the file's
    /// turn, waiting where another thread holds it, writes the file's hint
    /// under it ([`Leases::show_due`]), and applies what was handed
    /// ([`Self::applied`]). `None` where that apply's read under the turn
    /// finds another thread at work: the file is that thread's. The hint
    /// is written before that read: a file passed there shows its first
    /// deadline, or none, instead of a new first place's mark, which reads
    /// as reached at every pass ([`super::NextDue`]).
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
        if !self.files[at].may_act() {
            return false;
        }
        let Behind { leases, ring } = &mut *turn.behind;
        let mut one = OneLoad::default();
        while let Some((gateway, lease, word)) = ring.take() {
            let key = (gateway, lease);
            match word {
                Word::Said(said) => self.apply_frame(at, leases, key, said, &mut one),
                #[cfg(feature = "controller")]
                Word::TakenBack(issue, reason) => {
                    self.apply_taken_back(at, leases, key, issue, reason, &mut one);
                }
            }
        }
        true
    }

    /// Applies what waits at the file at `at` where the caller finds no
    /// thread at work, and says whether it did: a hand at a file with no
    /// watch ends its half of the hand-over here, and so does a thread that
    /// leaves its work to rest or drops its place without an unwind, where
    /// one that leaves to look ends it in [`Self::looked`] (the module
    /// doc's proof). A thread at work is
    /// read first, with no turn held: its turn is not taken from it, and
    /// its next lock applies what waits. A thread that began work
    /// meanwhile is read under the turn, and what waits is left to it.
    ///
    /// Kept out of line: inlined into a hand it costs each hand three
    /// instructions, by count.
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
        for (word, bits) in hand.handed.iter().enumerate() {
            let mut bits = bits.load(Relaxed);
            while bits != 0 {
                let at = word * 64 + bits.trailing_zeros() as usize;
                bits &= bits - 1;
                if at < self.files.len() {
                    self.settle(at);
                }
            }
        }
    }

    /// Writes what a frame said of `lease` into the ring of the file the
    /// lease's id names. Where the file's decider keeps its watch the frame
    /// stays there: the decider applies it at its next lock, one period of
    /// its host away at most. The watch flag is read with no fence after
    /// the ring's write, so a hand can read the old flag after a watch's
    /// last look: its frame then names no lease on file, and waits for the
    /// file's next apply. Where another thread files that lease after the
    /// look, that apply is the next hand's, which applies in place, or the
    /// sweep's next pass. After a thread rested on its watch
    /// ([`AtWork::rest`]) such a frame may name a lease on file, and waits
    /// for the same applies. With no watch a frame is applied by whoever
    /// may act at the file next: a thread at work there, or this caller
    /// where none is.
    ///
    /// A full ring blocks its caller until a holder applied, so no frame is
    /// dropped: the caller applies where no thread is at work, and waits
    /// for the one that is, which looks at its ring at each request it
    /// takes, whatever its answer. The caller's thread is held for that
    /// wait, to the first such look that finds the file's turn free: it
    /// yields `FULL_RING_YIELDS` times, then sleeps `FULL_RING_SLEEP`
    /// between its looks, so a slow decision costs its waiting hands no
    /// core.
    pub fn hand(&self, hand: &Hand, lease: LeaseId, said: Said) {
        self.hand_word(hand, lease, Word::Said(said));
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
        self.hand_word(hand, lease, Word::TakenBack(issue, reason));
    }

    /// [`Self::hand`] for either kind of ring entry, inlined: a frame keeps
    /// the loop of a hand with one kind of entry, and the take-back pays
    /// its copy on a path few answers take.
    #[inline(always)]
    fn hand_word(&self, hand: &Hand, lease: LeaseId, word: Word) {
        let at = self.file_of(lease);
        let mut looks = 0_u32;
        while !self.try_hand_word(at, hand, lease, word) {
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
    fn try_hand_word(&self, at: usize, hand: &Hand, lease: LeaseId, word: Word) -> bool {
        let file = &self.files[at];
        let frame = (hand.gateway, lease, word);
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

    /// Applies what one frame said of the lease under `key` on the file at
    /// `at`: reads the record, changes it and notifies the engine. A lease
    /// not on file is no error and notifies nothing: its dispatch deadline
    /// ended it, or its gateway decided that request itself. Neither does
    /// a dispatch on a side an earlier dispatch moved, nor a frame on a
    /// side of a pair's lease that ended: the notification is of the sides
    /// the record held as the frame found it. A dispatch at an index where
    /// a chosen side's pick holds no target moves nothing and is handed on
    /// all the same.
    ///
    /// The engine is notified all the same of two dispatches that moved no
    /// side here ([`Self::missed`]): one that names a lease the file
    /// remembers after its deadline ended it, and one on a side that ending
    /// took while the pair's other side was in flight. Only there is the
    /// file asked what it remembers: a frame that found its lease reads
    /// none of it.
    ///
    /// A side a decode call issued takes the place of the chosen side the
    /// pair's first decision filed. A release that ends the issued side
    /// ends that chosen side too, and the engine hears it as the release
    /// of a still-chosen decode, named alone: the session table hears it,
    /// under the verdict the first decision stated, and no stage does.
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

    /// What a frame that found no lease to move asks of the leases the file
    /// remembers after their deadline ended them, under `key` on the file
    /// at `at`.
    ///
    /// - **A dispatch** files such a lease again ([`Leases::filed_again`]),
    ///   and the engine is handed the lease as that ending left it: its
    ///   notifier reads there that the dispatch filed it again.
    /// - **A release or an end** says no send of it will come: the file
    ///   forgets it ([`Leases::forgotten`]), and nothing is notified.
    ///
    /// A frame that moved no side of a lease on file comes here too: one on
    /// a side the lease does not hold, or on a side that had ended. Its
    /// dispatch files nothing over that lease and notifies nothing, with
    /// one exception. A side the deadline's pass ended while the pair's
    /// other side was in flight is taken up again on file
    /// ([`Leases::taken_up`]), and the engine is handed the lease as it
    /// was, that side released as abandoned: its notifier notifies the
    /// side's issue again before the dispatch. What a pair's lease keeps of
    /// a dispatch that names the encode side was written already
    /// ([`Leases::dispatched_side`]).
    ///
    /// Cold and out of line: only here does a frame read what the file
    /// remembers, so a frame that found its lease pays nothing for it.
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

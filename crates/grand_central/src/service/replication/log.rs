//! The log: the last replicated writes of one store, each at its position
//! and under its term, in one ring and one order of positions.

use std::{
    collections::{vec_deque, VecDeque},
    fmt, mem,
    sync::{
        atomic::{AtomicU64, Ordering},
        Arc,
    },
};
#[cfg(feature = "controller")]
use std::{
    sync::OnceLock,
    thread::{self, ThreadId},
};

use parking_lot::Mutex;
#[cfg(feature = "controller")]
use parking_lot::RwLock;

use crate::{
    engine::view::WorkerId,
    store::{Journal, MembershipChange, Position, WorkerRow, WorkerStatus},
};

/// One replicated write, as the store told it.
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub enum Event {
    /// A membership write.
    Member {
        /// The membership epoch the write made.
        epoch: u64,
        change: MembershipChange,
        /// The committed row, absent on removal.
        row: Option<Arc<WorkerRow>>,
        /// The old incarnation on removal or replacement.
        left: Option<Arc<WorkerRow>>,
    },
    /// The worker's status and overload veto, without a copy of the row.
    Status {
        /// The membership epoch the write made.
        epoch: u64,
        id: WorkerId,
        from: WorkerStatus,
        to: WorkerStatus,
        overloaded: bool,
        /// Watches filter on the models served at the time of the write.
        models: Arc<[String]>,
    },
    /// The first position of a term (no row): a follower learns the term before the leader's
    /// next write. A standby journals one for an older leader's load row ([`AdoptionGuard::mark`]).
    Term,
    /// A generation applied, by its number; told to no watch. The log holds the number, never the
    /// spec the generation runs from.
    Generation { generation: u64 },
    /// One limit in the generation's list of active limits. Only the sender keeps its rows.
    RateLimits {
        /// The policy generation at the sample.
        generation: u64,
        /// Zero-based across admissions, in policy order.
        limit: usize,
    },
}

/// An event at its place in the history.
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub struct Entry {
    pub at: Position,
    pub event: Event,
}

/// A reader's place is no longer the log's, or never was: it starts again
/// from a snapshot.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[expect(clippy::exhaustive_structs, reason = "no field: its name is its value")]
pub struct LogPositionLost;

/// Why a store does not lead a term its replica took ([`Log::leads`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum NotLeading {
    /// The log has seen no term that high: the store is told the term next
    /// and leads it from there. A moment.
    NotYet,
    /// The store follows the given term, at or above the one asked: no write of its own stands
    /// under the asked term from here (its take started no lead, or it followed another history).
    Follows(u64),
    /// The store leads the later term given: the take that was asked about
    /// is over.
    Past(u64),
}

/// What one reader of the watched kinds keeps between its reads
/// ([`Log::read_if_moved`]): the state of those kinds its last read reached
/// the end of, or none. The reader keeps it and hands it back, nothing
/// else. It is no place of the log: a restart moves the log past it and
/// writes no entry.
#[derive(Debug, Default)]
pub struct ReadStamp(Option<u64>);

/// The ring: the retained events, oldest first.
struct Kept {
    events: VecDeque<Entry>,
    /// The place before the oldest retained event: the last one the ring let go, a restart's
    /// place, or the place before every write.
    floor: Position,
    /// Where the ring's line of places started: the place before every write, or the last
    /// restart's. The ring let go every number from it up to the floor's ([`Log::passed`]).
    #[cfg(feature = "controller")]
    since: u64,
    /// Last copy or policy since limits first applied or a snapshot's cut, even if removed
    /// before sampling. A policy after the removal counts too: only the latest one carries a
    /// document.
    #[cfg(feature = "controller")]
    spending: Option<u64>,
    /// Last copy or policy with limits since a snapshot's cut.
    #[cfg(feature = "controller")]
    limited: Option<u64>,
}

impl Kept {
    fn of(capacity: usize) -> Self {
        Self {
            events: VecDeque::with_capacity(capacity),
            floor: Position::default(),
            #[cfg(feature = "controller")]
            since: 0,
            #[cfg(feature = "controller")]
            spending: None,
            #[cfg(feature = "controller")]
            limited: None,
        }
    }

    /// Whether the ring has `at` under its term: a retained event, or the
    /// place before the oldest, which a compare answers and no search.
    /// `until` is how many retained events stand at or before the position
    /// of `at` ([`Kept::until`]), and where the ring retains the place it
    /// is the last of them.
    fn has_at(&self, at: Position, until: usize) -> bool {
        at == self.floor
            || until
                .checked_sub(1)
                .and_then(|last| self.events.get(last))
                .is_some_and(|entry| entry.at == at)
    }

    /// The retained events from the one at index `from` on, oldest first.
    fn events_from(&self, from: usize) -> vec_deque::Iter<'_, Entry> {
        self.events.range(from..)
    }

    /// How many retained events stand at or before position `seq`: the
    /// index of the first one after it, searched from the head
    /// ([`first_after`]). A reader stands near the head, and its search
    /// takes steps by its distance from there, not by the ring's size.
    fn until(&self, seq: u64) -> usize {
        first_after(self.events.len(), |index| {
            self.events
                .get(index)
                .is_some_and(|entry| entry.at.seq <= seq)
        })
    }

    #[cfg(feature = "controller")]
    fn record_spending(&mut self, entry: &Entry, limited: impl FnOnce(u64) -> bool) {
        let limits = match entry.event {
            Event::RateLimits { .. } => true,
            Event::Generation { generation } => limited(generation),
            _ => return,
        };
        if limits {
            self.limited = Some(entry.at.seq);
        }
        if limits || self.spending.is_some() {
            self.spending = Some(entry.at.seq);
        }
    }

    /// Appends, letting the oldest go at `capacity`.
    fn push(&mut self, capacity: usize, entry: Entry) {
        if self.events.len() >= capacity {
            // The event the ring lets go is the place before its oldest.
            if let Some(gone) = self.events.pop_front() {
                self.floor = gone.at;
            }
        }
        self.events.push_back(entry);
    }

    fn start(&mut self, at: Position) {
        self.events.clear();
        self.floor = at;
        #[cfg(feature = "controller")]
        {
            self.since = at.seq;
            self.spending = None;
            self.limited = None;
        }
    }

    /// Limits may have stood before the cut in entries this ring never held.
    fn restart(&mut self, at: Position) {
        self.start(at);
        #[cfg(feature = "controller")]
        {
            self.spending = Some(at.seq);
        }
    }
}

/// The first index below `len` where `before` is false, where every true index comes ahead of
/// every false one; `len` where none is false. Searched back from the end by doubling offsets,
/// then by halves: one look where none is false, at most twice the steps of a whole-row search.
fn first_after(len: usize, mut before: impl FnMut(usize) -> bool) -> usize {
    // Every place before `lo` stands before, and none from `hi` on does.
    let (mut lo, mut hi) = (0, len);
    let mut back = 1;
    while lo < hi {
        let look = len.saturating_sub(back);
        if before(look) {
            lo = look + 1;
            break;
        }
        hi = look;
        back *= 2;
    }
    while lo < hi {
        let mid = lo + (hi - lo) / 2;
        if before(mid) {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    lo
}

struct Ring {
    /// Retained membership, status, term and generation events.
    watched: Kept,
    // The door writes synchronously, one call at a time. A probe on another
    // thread can evict its entry before the call returns.
    #[cfg(feature = "controller")]
    reply: Option<(ThreadId, Option<Entry>)>,
    /// The last write, with its term.
    head: Position,
    /// The leader's position reserved for a standby's next write.
    adopting: Option<Position>,
    /// Count of adoptions, wrapping: a guard gives up the pending place only while its own was the
    /// last; a guard lives one apply, never 2^32 more. Beside `leads`, a `u32` adds no size.
    adoptions: u32,
    /// The store leads from takeover until it follows another history.
    leads: bool,
    /// Whether no standby can follow the log ([`Log::kept_alone`]).
    alone: bool,
    /// The highest number taken under no term; later ones are past it ([`Ring::fresh`]) even after
    /// a restart lowered the head, so such a number names one write while the log lives.
    unnamed: u64,
    /// The place before the store's first write: the default, or the number its run drew
    /// ([`Log::starting_after`]). [`Log::first`] says while a reader can still join there.
    first: Position,
}

impl Ring {
    /// Whether a reader continues from `at` ([`Ring::after`]).
    fn continues(&self, at: Position) -> bool {
        self.after(at).is_some()
    }

    /// The retained events after `at`, oldest first. `None` unless the log has that place under
    /// that term and every event after it is retained; a place before the floor is `None` with no
    /// search, and any other costs one search.
    fn after(&self, at: Position) -> Option<vec_deque::Iter<'_, Entry>> {
        if at.seq < self.watched.floor.seq {
            return None;
        }
        let from = self.watched.until(at.seq);
        self.watched
            .has_at(at, from)
            .then(|| self.watched.events_from(from))
    }

    /// The number of a place under no term that would stand at `seq`:
    /// `seq`, or the first past every number such a place took before.
    fn fresh(&mut self, seq: u64) -> u64 {
        self.unnamed = seq.max(self.unnamed + 1);
        self.unnamed
    }

    /// Starts the places after `first`, under no term: the head, the
    /// ring's floor and the first place. The store's own line
    /// takes the number too and keeps a higher one it stood at: no write
    /// under no term is numbered at a place the log said was its first.
    fn start_after(&mut self, first: u64) {
        let at = Position {
            seq: first,
            term: 0,
        };
        self.watched.start(at);
        self.head = at;
        self.first = at;
        self.unnamed = self.unnamed.max(first);
    }
}

#[cfg(feature = "controller")]
type LimitReader = Box<dyn Fn(u64) -> bool + Send + Sync>;

/// The log of one store: its last replicated writes ([`Event`]) in one ring and one order of
/// positions. A reader keeps its place for as long as the ring holds what follows it.
///
/// A slot is at most 120 bytes. A membership event's rows stand apart (a replacement has two), 376
/// bytes a row and its strings: about 0.57 KB an event at a short URL, one model and no label,
/// pairing descriptor or encode offer, so 4,096 such events are about 2.3 MB. A pairing descriptor
/// (192 bytes) and a provider's key (64 bytes), each with strings, are shared by a row's copies.
///
/// # Invariants
/// - The log assumes a term is taken once, by one run of one store. The store's own writes are
///   under the log's term from its take until it follows another history, else under no term.
/// - A place under no term is the store's own: no other history continues from it ([`Log::holds`]),
///   and its number is past every earlier one under no term, even after a restart lowered the head.
/// - The store writes through [`Journal`] under its own locks, one push under the log's lock; a
///   read copies at most [`Log::BATCH`] entries under that lock and holds it across nothing else.
/// - The listener is told a write once its store has let its locks go ([`Log::on_watched`]).
/// - Fields are `repr(C)`, the lock first, so a read addresses the ring off the log's own pointer;
///   on a 64-bit target the order costs no padding. The build asserts both.
#[repr(C)]
pub struct Log {
    ring: Mutex<Ring>,
    /// The highest term the log has seen: the store's takes, the events it
    /// applied, the place it restarted at.
    term: AtomicU64,
    /// How many events are retained.
    watched: usize,
    /// Told that the watched kinds moved, once a write of them is released.
    told: Option<Box<dyn Fn() + Send + Sync>>,
    /// How often the watched kinds moved (a write, a mark, a restart), under the log's lock; a
    /// reader that keeps a [`ReadStamp`] loads it under no lock.
    moves: AtomicU64,
    /// The highest count of moves told: `told` is owed a telling while
    /// `moves` is past it, and is told under no lock.
    told_at: AtomicU64,
    /// The highest term the store's own take started here ([`Journal::led`]).
    led: AtomicU64,
    #[cfg(feature = "controller")]
    promotion: RwLock<()>,
    #[cfg(feature = "controller")]
    has_limits: OnceLock<LimitReader>,
}

// The layout the log's doc states: the lock is the first field, and on a
// 64-bit target the declared order leaves no padding between the fields.
const _: () = {
    assert!(mem::offset_of!(Log, ring) == 0);
    #[cfg(target_pointer_width = "64")]
    {
        let fields = size_of::<Mutex<Ring>>()
            + 4 * size_of::<AtomicU64>()
            + size_of::<usize>()
            + size_of::<Option<Box<dyn Fn() + Send + Sync>>>();
        #[cfg(feature = "controller")]
        let fields = fields + size_of::<RwLock<()>>() + size_of::<OnceLock<LimitReader>>();
        assert!(size_of::<Log>() == fields);
    }
};

impl fmt::Debug for Log {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Log")
            .field("head", &self.head())
            .field("floor", &self.floor())
            .field("watched", &self.watched)
            .finish_non_exhaustive()
    }
}

impl Log {
    /// The most entries one read copies out, whatever its reader asks: the
    /// longest a reader holds the log's lock.
    pub const BATCH: usize = 256;

    /// A log that retains the last `watched` writes (at least one). It
    /// carries no load row.
    pub fn new(watched: usize) -> Self {
        let watched = watched.max(1);
        Self {
            ring: Mutex::new(Ring {
                watched: Kept::of(watched),
                #[cfg(feature = "controller")]
                reply: None,
                head: Position::default(),
                adopting: None,
                adoptions: 0,
                leads: false,
                alone: false,
                unnamed: 0,
                first: Position::default(),
            }),
            term: AtomicU64::new(0),
            watched,
            told: None,
            moves: AtomicU64::new(0),
            told_at: AtomicU64::new(0),
            led: AtomicU64::new(0),
            #[cfg(feature = "controller")]
            promotion: RwLock::new(()),
            #[cfg(feature = "controller")]
            has_limits: OnceLock::new(),
        }
    }

    /// Calls `told` after a write of the watched kinds and after a
    /// restart: how a reader of those kinds learns the log moved without
    /// polling it. `told` runs under no lock of the log or of the store: a
    /// store's write is told once the store has let its locks go
    /// ([`Journal::released`]), so what `told` wakes holds no writer back.
    /// It is handed no place, so a telling takes no lock of the log: its
    /// reader reads the head itself ([`Log::head`]), which stands at or
    /// after each write told. Writes that landed together may be told
    /// once.
    #[must_use]
    pub fn on_watched(mut self, told: impl Fn() + Send + Sync + 'static) -> Self {
        self.told = Some(Box::new(told));
        self
    }

    /// The log with its places starting after `first`: the number a run
    /// draws, so that a place of another run names no write of this one.
    /// The head is that place under no term, and the next
    /// write follows it: from there the log is its store's whole history
    /// ([`Log::first`]). The number is one of the store's own line: after
    /// a restart below it, a write under no term is numbered past it.
    #[must_use]
    pub fn starting_after(mut self, first: u64) -> Self {
        self.ring.get_mut().start_after(first);
        self
    }

    /// The log of a replica whose lease lives in its own process. No other
    /// replica can see that lease, so no standby follows the log
    /// ([`Log::alone`]).
    #[must_use]
    pub fn kept_alone(mut self) -> Self {
        self.ring.get_mut().alone = true;
        self
    }

    /// Whether no standby can follow the log ([`Log::kept_alone`]).
    pub fn alone(&self) -> bool {
        self.ring.lock().alone
    }

    /// The last write, with its term; the default before any. It is where
    /// a cut of the rows stands: the rows are as that write left them.
    pub fn head(&self) -> Position {
        self.ring.lock().head
    }

    /// Bind one store. The reader runs under the ring lock and must take no other lock.
    #[cfg(feature = "controller")]
    pub(crate) fn track_limits(&self, has_limits: impl Fn(u64) -> bool + Send + Sync + 'static) {
        let _ = self.has_limits.set(Box::new(has_limits));
    }

    #[cfg(feature = "controller")]
    pub(crate) fn spending_through(&self) -> Option<u64> {
        self.ring.lock().watched.spending
    }

    #[cfg(feature = "controller")]
    pub(crate) fn limited_through(&self) -> Option<u64> {
        self.ring.lock().watched.limited
    }

    /// The earliest place a reader continues from: every event after it is
    /// retained.
    pub fn floor(&self) -> Position {
        self.ring.lock().watched.floor
    }

    /// The place before the store's first write, where a reader that holds
    /// nothing joins the log: while the log is its store's whole history
    /// and retains every write. `None` once the ring let its first write
    /// go, and after a restart at another place (what the store held at a
    /// snapshot is no event here): that reader starts from a snapshot.
    pub fn first(&self) -> Option<Position> {
        let ring = self.ring.lock();
        let first = ring.first;
        (ring.watched.floor == first).then_some(first)
    }

    /// The highest term the log has seen: the store's last take, or a later
    /// term it applied an event of or restarted at. The store's own writes
    /// are under it while the store leads, and under no term otherwise.
    pub fn term(&self) -> u64 {
        self.term.load(Ordering::Relaxed)
    }

    /// The term the store followed, `None` while the store leads the log's
    /// term and its own writes stand under it. The store follows before
    /// its first take (term `0`) and once it applied an event or restarted
    /// at a snapshot. A take at or below a term the log has seen starts no
    /// lead and leaves that term here: the store writes under no term
    /// until it takes a later one.
    pub fn followed(&self) -> Option<u64> {
        let ring = self.ring.lock();
        (!ring.leads).then(|| self.term.load(Ordering::Relaxed))
    }

    /// Whether the store leads `term`, in one read under the log's lock:
    /// the log's term is `term` and the store's own writes stand under it.
    /// A refusal carries the term the log stands at, so no caller reads the log again for it.
    ///
    /// It may be asked under an object's lock and the store's membership lock: this read takes
    /// the log's lock alone, and no holder of the log's lock takes one of those two. A write that
    /// names its term meets the same test again under the take of the log's lock that gives its
    /// event a place ([`Journal::member`], [`Journal::status`]).
    pub fn leads(&self, term: u64) -> Result<(), NotLeading> {
        let ring = self.ring.lock();
        self.leads_in(&ring, term)
    }

    /// [`Log::leads`] under a hold of the log's lock.
    fn leads_in(&self, ring: &Ring, term: u64) -> Result<(), NotLeading> {
        let seen = self.term.load(Ordering::Relaxed);
        if seen < term {
            Err(NotLeading::NotYet)
        } else if !ring.leads {
            Err(NotLeading::Follows(seen))
        } else if seen == term {
            Ok(())
        } else {
            Err(NotLeading::Past(seen))
        }
    }

    /// Whether a reader that another store's history left at `at`
    /// continues from it: the log has that position under that term, so
    /// the two share the history before it (the replication contract's
    /// rejoin rule), and every event after it is retained. The log has a
    /// place while the ring retains its event, and as the place before the
    /// ring's oldest event, which is the place before every write until
    /// the ring lets its first go. Refused: another term at the position,
    /// a position past the head or one the log let go, and a position that
    /// names no term (nobody led term `0`: two stores may each hold a write
    /// of their own there, and so may one store before and after its
    /// process restarts, since a number under no term lives as long as the
    /// log and no longer).
    pub fn holds(&self, at: Position) -> bool {
        (at.term != 0 || at.seq == 0) && self.ring.lock().continues(at)
    }

    /// Whether a standby's log stands behind `at` and may come to hold it
    /// by the events it applies: a place past the head, under a term no
    /// lower than the head's, and no further past the head than the writes
    /// the log retains. A leader numbers its writes one after the other
    /// and its terms never fall, so a later place under a lower term is
    /// another history's. A leader whose log let go a write after this
    /// head restores the standby from a snapshot, and the log restarts at
    /// another place. A place that names no term is no leader's
    /// ([`Log::holds`]). A controller's watch asks it, and no other build
    /// of the crate.
    #[cfg(feature = "controller")]
    pub(crate) fn behind(&self, at: Position) -> bool {
        let head = self.ring.lock().head;
        at.term != 0
            && at.term >= head.term
            && at
                .seq
                .checked_sub(head.seq)
                .and_then(|ahead| usize::try_from(ahead).ok())
                .is_some_and(|ahead| (1..=self.watched).contains(&ahead))
    }

    /// Whether this log's own line of places passed `at` and the ring
    /// retains it no more: a place under a term, numbered from where the
    /// line started up to the ring's floor. The line starts at the place
    /// before every write, and again at a restart's place: what the log
    /// numbered before a restart is no part of it. A reader at a passed
    /// place followed this history and fell behind the ring. A place
    /// before the line's start, past the head or under no term is not one:
    /// it may be another history's, and a place the log cannot tell reads
    /// as that. A place of another run whose number falls inside the
    /// passed range reads as passed: its odds are that range over the
    /// places a run's start is drawn from. A controller's watch asks it,
    /// and no other build of the crate.
    #[cfg(feature = "controller")]
    pub(crate) fn passed(&self, at: Position) -> bool {
        let ring = self.ring.lock();
        at.term != 0 && (ring.watched.since..ring.watched.floor.seq).contains(&at.seq)
    }

    /// The writes after `after`, oldest first, into `out` (cleared first):
    /// at most `at_most` and never more than [`Log::BATCH`], and all under
    /// one term, so a batch splits where the term changed. Nothing when
    /// none followed.
    ///
    /// `after` is where the reader stands: the place [`Log::holds`]
    /// accepted or a cut's, then the `at` of the last entry it read.
    /// [`LogPositionLost`] unless the log has that position under that term and
    /// retains every event after it: whatever befell the log between two
    /// reads (the ring let the place go, the log restarted at a snapshot),
    /// a reader is served the history it stands in or nothing.
    pub fn read(
        &self,
        after: Position,
        at_most: usize,
        out: &mut Vec<Entry>,
    ) -> Result<(), LogPositionLost> {
        self.batch(after, at_most, out)?;
        Ok(())
    }

    /// [`Log::read`] for a reader that comes back whether or not the log
    /// moved, a watch's stream. `stamp` is what that one reader keeps
    /// between its reads, and `after` is where it stands. While the log
    /// stands as the read that set the stamp left it, nothing is read
    /// (`out` is cleared) and no lock of the log is taken: the reader was
    /// handed every entry after its place.
    ///
    /// A read sets the stamp where it reached the end of the log, under the lock every move takes
    /// (a write, a mark, a restart). A read that stopped short, at a full batch or a term change,
    /// sets none. A reader that is [`LogPositionLost`] hears it at its first read after a move.
    pub fn read_if_moved(
        &self,
        stamp: &mut ReadStamp,
        after: Position,
        at_most: usize,
        out: &mut Vec<Entry>,
    ) -> Result<(), LogPositionLost> {
        if stamp.0 == Some(self.moves.load(Ordering::Acquire)) {
            out.clear();
            return Ok(());
        }
        stamp.0 = self.batch(after, at_most, out)?;
        Ok(())
    }

    /// One batch for [`Log::read`] and [`Log::read_if_moved`]. Where it
    /// reached the end of what the log holds, it says how often the log
    /// had moved by then: a [`ReadStamp`] of the state it read.
    fn batch(
        &self,
        after: Position,
        at_most: usize,
        out: &mut Vec<Entry>,
    ) -> Result<Option<u64>, LogPositionLost> {
        out.clear();
        let at_most = at_most.min(Self::BATCH);
        let ring = self.ring.lock();
        let Some(mut events) = ring.after(after) else {
            return Err(LogPositionLost);
        };
        let mut batch_term = None;
        let mut ended = false;
        while out.len() < at_most {
            let Some(entry) = events.next() else {
                ended = true;
                break;
            };
            if batch_term.is_some_and(|of_batch| of_batch != entry.at.term) {
                break;
            }
            batch_term = Some(entry.at.term);
            out.push(entry.clone());
        }
        // Loaded under the lock still, which every move takes: the count
        // names the state this batch read.
        Ok(ended.then(|| self.moves.load(Ordering::Relaxed)))
    }

    /// One write journaled. `by` is the place a standby's applier holds ([`Log::adopt`]): the write
    /// lands there while the guard holds it; a write of the store's own (`by` none) ends the hold.
    /// `under` is the term its writer names, tested under the take of the lock that places the
    /// write, so no term ends between test and stamp: where the store does not lead it, nothing is
    /// appended, no hold ends, and the answer is no. Every other write answers yes, one let go too.
    fn push(&self, by: Option<Position>, under: Option<u64>, event: Event) -> bool {
        debug_assert!(
            by.is_none() || under.is_none(),
            "a write names an applier's place or a term, never both"
        );
        let mut ring = self.ring.lock();
        if under.is_some_and(|term| self.leads_in(&ring, term).is_err()) {
            return false;
        }
        let held = ring.adopting.take();
        let lands = by.filter(|at| held == Some(*at));
        // The hold ended first: the write is let go while the store follows (a snapshot puts its
        // tables right); if the store took a term since, its tables took the row under its own lead
        // and the write stands as its own. A term's start wrote no row and is let go either way.
        if let (Some(at), None) = (by, lands) {
            if !self.took_since(&ring, at) || matches!(event, Event::Term) {
                return true;
            }
        }
        let at = match lands {
            Some(at) => {
                self.follow(&mut ring, at);
                at
            }
            // The log lock keeps a leader's terms in position order.
            None => {
                let term = self.own(&ring);
                let mut seq = ring.head.seq + 1;
                if term == 0 {
                    // A generation applied under no term takes no place:
                    // the take that starts a term tells the standing one.
                    if matches!(event, Event::Generation { .. }) {
                        return true;
                    }
                    // Its number is the write's whole name: past the head,
                    // and past every own write a restart left above it.
                    seq = ring.fresh(seq);
                }
                Position { seq, term }
            }
        };
        #[cfg(feature = "controller")]
        if let Some((writer, reply)) = &mut ring.reply {
            if under.is_some() && reply.is_none() && *writer == thread::current().id() {
                *reply = Some(Entry {
                    at,
                    event: event.clone(),
                });
            }
        }
        self.append(&mut ring, at, event);
        true
    }

    #[cfg(feature = "controller")]
    pub(crate) fn recorded<T>(&self, write: impl FnOnce() -> Option<T>) -> Option<(T, Entry)> {
        self.ring.lock().reply = Some((thread::current().id(), None));
        let result = write();
        let (_, entry) = self.ring.lock().reply.take()?;
        Some((result?, entry?))
    }

    /// The term of a write of the store's own: the log's while the store
    /// leads it, none otherwise. A store that follows another history, or
    /// never led, writes under no term: after a snapshot's place the term
    /// it led already named other writes.
    fn own(&self, ring: &Ring) -> u64 {
        if ring.leads {
            self.term.load(Ordering::Relaxed)
        } else {
            0
        }
    }

    /// Whether the store took a term since the place `at` was asked for:
    /// it leads a term above the place's. A guard is refused a place under
    /// a term below the log's ([`Log::adopt`]), so the log's term rose
    /// past it since, and by a take: the store leads.
    fn took_since(&self, ring: &Ring, at: Position) -> bool {
        ring.leads && at.term < self.term.load(Ordering::Relaxed)
    }

    /// The store follows the history `at` stands in, a leader's event that
    /// landed or a snapshot's place: the term it led is over, and no later
    /// take is at or below the term it followed.
    fn follow(&self, ring: &mut Ring, at: Position) {
        ring.leads = false;
        self.term.fetch_max(at.term, Ordering::Relaxed);
    }

    fn append(&self, ring: &mut Ring, at: Position, event: Event) {
        ring.head = at;
        let entry = Entry { at, event };
        #[cfg(feature = "controller")]
        ring.watched.record_spending(&entry, |generation| {
            self.has_limits.get().is_some_and(|read| read(generation))
        });
        ring.watched.push(self.watched, entry);
        self.moved(ring);
    }

    /// Notes that the watched kinds moved: a write of them, a mark, a
    /// restart. `_held` is the log's lock, held: the count moves under it,
    /// so a batch read under that lock names the state it read. The move
    /// is told under no lock, and the count alone owes it ([`Log::tell`]).
    fn moved(&self, _held: &Ring) {
        self.moves.fetch_add(1, Ordering::Release);
    }

    /// Tells the listener if the watched kinds moved since its last telling; called under no lock
    /// of the log or the store. Of racing callers, each that raises `told_at` to `moves` tells: no
    /// move goes untold, and one that raises nothing tells nothing. `moves` is loaded first, so the
    /// reader a telling wakes finds the log past its [`ReadStamp`] unless it read past that move
    /// already; then a later move owes a telling of its own.
    fn tell(&self) {
        let Some(told) = &self.told else {
            return;
        };
        let moves = self.moves.load(Ordering::Acquire);
        if self.told_at.fetch_max(moves, Ordering::AcqRel) < moves {
            told();
        }
    }

    /// Publish a sample in one turn so no reader sees a head inside its baseline.
    /// `leads` reads the fence under the lock: a release leaves the log leading.
    #[cfg(feature = "controller")]
    pub(crate) fn publish_limits(
        &self,
        term: u64,
        generation: u64,
        limits: &[usize],
        leads: impl FnOnce() -> bool,
    ) -> Option<u64> {
        let mut ring = self.ring.lock();
        self.leads_in(&ring, term).ok()?;
        if !leads() {
            return None;
        }
        ring.adopting = None;
        let first = ring.head.seq + 1;
        for (&limit, seq) in limits.iter().zip(first..) {
            self.append(
                &mut ring,
                Position { seq, term },
                Event::RateLimits { generation, limit },
            );
        }
        drop(ring);
        self.tell();
        Some(first)
    }

    /// Keep a new take out of cleanup without holding the journal over callbacks.
    /// A take holds every lease file, so cleanup may only try those locks.
    #[cfg(feature = "controller")]
    pub(crate) fn finish_before_take(&self, led: u64, finish: impl FnOnce() -> bool) -> bool {
        let _guard = self.promotion.read();
        self.led.load(Ordering::Relaxed) == led && finish()
    }

    /// A take between restoring the rows and installing the counters wins.
    #[cfg(feature = "controller")]
    pub(crate) fn restore_limits(&self, at: Position, install: impl FnOnce() -> bool) -> bool {
        let ring = self.ring.lock();
        !ring.leads && ring.head == at && install()
    }

    /// A standby's application of the leader's event at `at`: while the returned guard stands, the
    /// applier's write that names that place ([`Journal::member`], [`Journal::status`]) is
    /// journaled there under the leader's term, so a position and its term name one history on
    /// every replica that holds them. In a store that follows, a write of its own meanwhile stands
    /// under no term and ends the hold, so the event does not land ([`AdoptionGuard::landed`]).
    /// Once an event lands, the term the store led is over: its own writes stand under no term
    /// until it takes a term again.
    ///
    /// # Errors
    /// [`LogPositionLost`], where a leader's history does not continue:
    /// - `at` is not the position right after the head (a gap or a replay);
    /// - `at` names no term, a term below one the log has seen, or the term this store leads;
    /// - the head is under no term at a number above `0`: the store's own write, or the place its
    ///   run drew, from which a leader's first position is taken by [`Log::join`].
    pub fn adopt(&self, at: Position) -> Result<AdoptionGuard<'_>, LogPositionLost> {
        let mut ring = self.ring.lock();
        let unled = ring.head.term == 0 && ring.head.seq != 0;
        let term = self.term.load(Ordering::Relaxed);
        let own = ring.leads && at.term == term;
        if unled || own || at.term == 0 || at.seq != ring.head.seq + 1 || at.term < term {
            return Err(LogPositionLost);
        }
        ring.adopting = Some(at);
        ring.adoptions = ring.adoptions.wrapping_add(1);
        Ok(AdoptionGuard {
            log: self,
            at,
            nth: ring.adoptions,
        })
    }

    /// Joins the history of the leader this store follows from its start: `at` is that history's
    /// first position, the start of the leader's first term. A log still at the place its run drew
    /// is refused a guard there ([`Log::adopt`]), so it starts after the place before `at`, as
    /// its leader did ([`Log::starting_after`]), and journals `at`, which writes no row. From here
    /// the log is its leader's history from the first place on ([`Log::first`]). It follows the
    /// term, so a take of that term again starts no lead. A write of its own under no term is
    /// numbered past both the first place and the place its run drew. The listener is told at the
    /// end, under no lock of the log.
    ///
    /// Refused, with the log as it was, once the log holds a write or restarted at a snapshot, and
    /// for `at` under no term or with no place before it.
    pub fn join(&self, at: Position) -> Result<(), LogPositionLost> {
        let mut ring = self.ring.lock();
        let Some(first) = at.seq.checked_sub(1) else {
            return Err(LogPositionLost);
        };
        if ring.head != ring.first || at.term == 0 {
            return Err(LogPositionLost);
        }
        ring.start_after(first);
        ring.adopting = None;
        self.follow(&mut ring, at);
        self.append(&mut ring, at, Event::Term);
        drop(ring);
        self.tell();
        Ok(())
    }

    /// Start again at `at`, the position of a snapshot this store was
    /// restored from: nothing is retained, the head is `at`,
    /// and the next write follows it. A reader that stood anywhere else is
    /// [`LogPositionLost`] at its next read, and the listener is told. The
    /// store follows the snapshot's leader from here: the term it led is over,
    /// so a late write of its own takes no position that term wrote before the
    /// restart, and none a write of its own took under no term: it is numbered
    /// past both.
    ///
    /// Refused as an event of that term would be ([`Log::adopt`]): a place
    /// under no term, a term below the highest the log has seen, and the
    /// term the store leads. The log is then as it was.
    pub fn restart(&self, at: Position) -> Result<(), LogPositionLost> {
        self.restart_untold(at)?;
        self.tell();
        Ok(())
    }

    /// [`Log::restart`] with its telling left out: for a store that
    /// restores inside its own locks and tells at their release
    /// ([`Journal::released`]).
    fn restart_untold(&self, at: Position) -> Result<(), LogPositionLost> {
        let mut ring = self.ring.lock();
        let term = self.term.load(Ordering::Relaxed);
        if at.term == 0 || at.term < term || (ring.leads && at.term == term) {
            return Err(LogPositionLost);
        }
        ring.watched.restart(at);
        ring.head = at;
        ring.adopting = None;
        self.follow(&mut ring, at);
        self.moved(&ring);
        Ok(())
    }
}

/// One leader's event being applied to a standby's store ([`Log::adopt`]).
/// The place is this guard's own to give up: an applier that keeps one
/// binding for its guards makes the next guard before the last one drops,
/// and the last one leaves the next one's place.
#[derive(Debug)]
#[must_use = "the place is given up when the guard drops"]
pub struct AdoptionGuard<'a> {
    log: &'a Log,
    at: Position,
    /// Which of the log's adoptions this is.
    nth: u32,
}

impl AdoptionGuard<'_> {
    /// Whether the applier's write landed: the head is the adopted
    /// position. A term's start writes no row, and the store's door for it
    /// journals the place alone ([`Journal::term_followed`]). A store that
    /// journaled nothing there is not the leader's twin: its tables did
    /// not take the event, or a write of its own ended the hold first.
    pub fn landed(&self) -> bool {
        self.log.head() == self.at
    }

    /// Applies a leader's event that writes nothing to this store, the
    /// first position of a term: the place alone is journaled, and the next
    /// event follows it. A standby marks the place of a load row too: its
    /// store keeps no load row. The listener is told at its end, under no
    /// lock of the log.
    pub fn mark(&self) {
        self.record(Event::Term, || true);
    }

    #[cfg(any(feature = "controller", test))]
    pub(crate) fn rate_limits(
        &self,
        generation: u64,
        limit: usize,
        install: impl FnOnce() -> bool,
    ) -> bool {
        self.record(Event::RateLimits { generation, limit }, install)
    }

    fn record(&self, event: Event, install: impl FnOnce() -> bool) -> bool {
        let mut ring = self.log.ring.lock();
        let Some(at) = self.pending(&mut ring) else {
            return false;
        };
        if !install() {
            return false;
        }
        self.log.follow(&mut ring, at);
        self.log.append(&mut ring, at, event);
        drop(ring);
        self.log.tell();
        true
    }

    /// The place this guard asked for, taken from the log: none once a
    /// write took it or a later guard asked for its own.
    fn pending(&self, ring: &mut Ring) -> Option<Position> {
        if ring.adoptions == self.nth {
            ring.adopting.take()
        } else {
            None
        }
    }
}

impl Drop for AdoptionGuard<'_> {
    fn drop(&mut self) {
        // A place no write took is not kept for a later one.
        let mut ring = self.log.ring.lock();
        self.pending(&mut ring);
    }
}

impl Journal for Log {
    fn member(
        &self,
        at: Option<Position>,
        term: Option<u64>,
        epoch: u64,
        change: MembershipChange,
        row: Option<&WorkerRow>,
        left: Option<&WorkerRow>,
    ) -> bool {
        // A status has its own call and entry kind; kept as a membership entry it would have no
        // wire form (no watch is told one, and a standby sent one stops). So nothing is appended,
        // no applier's hold ends, and the answer is no.
        if matches!(change, MembershipChange::StatusChanged { .. }) {
            return false;
        }
        // The rows are copied before the log's lock is taken.
        let copy = |row: &WorkerRow| Arc::new(row.clone());
        self.push(
            at,
            term,
            Event::Member {
                epoch,
                change,
                row: row.map(copy),
                left: left.map(copy),
            },
        )
    }

    fn status(
        &self,
        at: Option<Position>,
        term: Option<u64>,
        epoch: u64,
        id: WorkerId,
        from: WorkerStatus,
        to: WorkerStatus,
        overloaded: bool,
        models: Arc<[String]>,
    ) -> bool {
        // The list is shared as it was handed: no row is copied here.
        self.push(
            at,
            term,
            Event::Status {
                epoch,
                id,
                from,
                to,
                overloaded,
                models,
            },
        )
    }

    fn generation(&self, at: Option<Position>, generation: u64) {
        // A generation names no term: it is never refused.
        self.push(at, None, Event::Generation { generation });
    }

    fn term_rose(&self, term: u64) {
        #[cfg(feature = "controller")]
        let _guard = self.promotion.write();
        let mut ring = self.ring.lock();
        if term <= self.term.load(Ordering::Relaxed) {
            return;
        }
        self.term.store(term, Ordering::Relaxed);
        self.led.store(term, Ordering::Relaxed);
        // The store took a lease: it applies no more of another leader's
        // events, and the term starts with a position of its own.
        ring.adopting = None;
        ring.leads = true;
        let at = Position {
            seq: ring.head.seq + 1,
            term,
        };
        self.append(&mut ring, at, Event::Term);
    }

    fn term_followed(&self, at: Position) {
        self.push(Some(at), None, Event::Term);
    }

    fn head(&self) -> Position {
        Log::head(self)
    }

    fn followed(&self) -> Option<u64> {
        Log::followed(self)
    }

    fn led(&self) -> Option<u64> {
        Some(self.led.load(Ordering::Relaxed))
    }

    fn released(&self) {
        self.tell();
    }

    fn restart(&self, at: Position) -> bool {
        self.restart_untold(at).is_ok()
    }
}

#[cfg(test)]
#[path = "../../../tests/unit/service/replication/log/tests.rs"]
mod tests;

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
    time::Instant,
};

use parking_lot::Mutex;
#[cfg(feature = "controller")]
use parking_lot::RwLock;

#[cfg(feature = "controller")]
use crate::service::elector::{Fence, Take};
use crate::{
    engine::view::WorkerId,
    store::{Journal, MembershipChange, Position, WorkerRow, WorkerStatus},
};

/// One replicated write, as the store told it.
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub enum Event {
    Member {
        epoch: u64,
        change: MembershipChange,
        row: Option<Arc<WorkerRow>>,
        left: Option<Arc<WorkerRow>>,
    },
    Status {
        epoch: u64,
        id: WorkerId,
        from: WorkerStatus,
        to: WorkerStatus,
        overloaded: bool,
        models: Arc<[String]>,
    },
    /// The first position of a term (no row): a follower learns the term before the leader's
    /// next write. A standby journals one for an older leader's load row ([`AdoptionGuard::mark`]).
    Term,
    /// A generation applied, by its number only (never its spec); told to no watch.
    Generation { generation: u64 },
    RateLimits {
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

/// A reader's place is not one the log holds: the reader starts again from a snapshot.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[expect(clippy::exhaustive_structs, reason = "no field: its name is its value")]
pub struct LogPositionLost;

/// Why a store does not lead a term its replica took ([`Log::leads`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum NotLeading {
    NotYet,
    Follows(u64),
    Past(u64),
}

/// What one reader of the watched kinds keeps between its reads ([`Log::read_if_moved`]): the state
/// its last read reached the end of, or none, and the restart its first read saw. A read after a
/// restart is [`LogPositionLost`], even from a place the new history holds.
#[derive(Debug, Default)]
pub struct ReadStamp(Option<u64>, Option<u64>);

#[cfg(feature = "controller")]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum JoinPlace {
    Held(Position),
    Missing,
    OtherTake,
    Unvouched,
}

struct Kept {
    events: VecDeque<Entry>,
    floor: Position,
    #[cfg(feature = "controller")]
    takes: Vec<(u64, Take)>,
    #[cfg(feature = "controller")]
    since: u64,
    /// Last copy or policy since limits first applied or a snapshot's cut, even if removed before
    /// sampling; a policy after the removal counts too (only the latest carries a document).
    #[cfg(feature = "controller")]
    spending: Option<u64>,
    #[cfg(feature = "controller")]
    limited: Option<u64>,
}

impl Kept {
    fn of(capacity: usize) -> Self {
        Self {
            events: VecDeque::with_capacity(capacity),
            floor: Position::default(),
            #[cfg(feature = "controller")]
            takes: Vec::new(),
            #[cfg(feature = "controller")]
            since: 0,
            #[cfg(feature = "controller")]
            spending: None,
            #[cfg(feature = "controller")]
            limited: None,
        }
    }

    fn has_at(&self, at: Position, until: usize) -> bool {
        at == self.floor
            || until
                .checked_sub(1)
                .and_then(|last| self.events.get(last))
                .is_some_and(|entry| entry.at == at)
    }

    fn events_from(&self, from: usize) -> vec_deque::Iter<'_, Entry> {
        self.events.range(from..)
    }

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

    #[cfg(feature = "controller")]
    fn take_for(&self, term: u64) -> Option<&Take> {
        self.takes.iter().rfind(|(t, _)| *t == term).map(|(_, k)| k)
    }

    /// Whether `term` is known to be of another take than the one a reader states.
    #[cfg(feature = "controller")]
    fn of_another(&self, term: u64, by: Option<&Take>) -> bool {
        by.is_some_and(|by| self.take_for(term).is_some_and(|take| take != by))
    }

    #[cfg(feature = "controller")]
    fn note_take(&mut self, term: u64, take: Take) {
        let ok = term != 0 && term >= self.floor.term && !take.holder.is_empty() && take.stamp != 0;
        if ok && self.take_for(term).is_none() {
            self.takes.push((term, take));
        }
    }

    fn push(&mut self, capacity: usize, entry: Entry) {
        if self.events.len() >= capacity {
            if let Some(gone) = self.events.pop_front() {
                self.floor = gone.at;
                #[cfg(feature = "controller")]
                self.takes.retain(|(term, _)| *term >= self.floor.term);
            }
        }
        self.events.push_back(entry);
    }

    fn start(&mut self, at: Position) {
        self.events.clear();
        self.floor = at;
        #[cfg(feature = "controller")]
        {
            self.takes.clear();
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

/// Requires every true index to come ahead of every false one; returns `len` where none is false.
fn first_after(len: usize, mut before: impl FnMut(usize) -> bool) -> usize {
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
    watched: Kept,
    // The door writes synchronously, one call at a time. A probe on another
    // thread can evict its entry before the call returns.
    #[cfg(feature = "controller")]
    reply: Option<(ThreadId, Option<Entry>)>,
    head: Position,
    adopting: Option<Position>,
    /// Wrapping count: a guard gives up the pending place only while its own was the last.
    adoptions: u32,
    landed: Option<u32>,
    restarts: u64,
    /// Term reused by a same-term restart from another or unverified take (see [`Log::holds`]).
    reused: u64,
    #[cfg(feature = "controller")]
    retired: u64,
    #[cfg(feature = "controller")]
    fence: Option<Arc<Fence>>,
    /// The thread in the membership door's turn, and whether the lease refused it a write there.
    #[cfg(feature = "controller")]
    writer: Option<(ThreadId, bool)>,
    #[cfg(feature = "controller")]
    wrote: (u64, Option<TurnReply>),
    leads: bool,
    alone: bool,
    /// The highest number taken under no term; later ones are past it ([`Ring::fresh`]) even after
    /// a restart lowered the head, so such a number names one write while the log lives.
    unnamed: u64,
    first: Position,
}

impl Ring {
    fn holds(&self, at: Position) -> bool {
        (at == Position::default() || (at.term != 0 && self.reused != at.term))
            && self.continues(at)
    }

    fn continues(&self, at: Position) -> bool {
        self.after(at).is_some()
    }

    fn after(&self, at: Position) -> Option<vec_deque::Iter<'_, Entry>> {
        if at.seq < self.watched.floor.seq {
            return None;
        }
        let from = self.watched.until(at.seq);
        self.watched
            .has_at(at, from)
            .then(|| self.watched.events_from(from))
    }

    fn fresh(&mut self, seq: u64) -> u64 {
        self.unnamed = seq.max(self.unnamed + 1);
        self.unnamed
    }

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

    #[cfg(feature = "controller")]
    fn lease_held(&self, term: u64) -> bool {
        let open = |fence: &Arc<Fence>| fence.leader_term(Instant::now()) == Some(term);
        self.fence.as_ref().is_none_or(open)
    }
}

#[cfg(feature = "controller")]
type LimitReader = Box<dyn Fn(u64) -> bool + Send + Sync>;
#[cfg(feature = "controller")]
type TurnReply = (Position, u64, Option<Take>);

/// The last replicated writes of one store ([`Event`]s), each at its position and under its term.
#[repr(C)]
pub struct Log {
    ring: Mutex<Ring>,
    term: AtomicU64,
    watched: usize,
    told: Option<Box<dyn Fn() + Send + Sync>>,
    moves: AtomicU64,
    told_at: AtomicU64,
    led: AtomicU64,
    #[cfg(feature = "controller")]
    promotion: RwLock<()>,
    #[cfg(feature = "controller")]
    has_limits: OnceLock<LimitReader>,
}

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
    /// The most entries one read copies out, whatever its reader asks: the longest a reader holds
    /// the log's lock.
    pub const BATCH: usize = 256;

    /// A log that retains the last `watched` writes (at least one).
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
                landed: None,
                restarts: 0,
                reused: 0,
                #[cfg(feature = "controller")]
                retired: 0,
                #[cfg(feature = "controller")]
                fence: None,
                #[cfg(feature = "controller")]
                writer: None,
                #[cfg(feature = "controller")]
                wrote: (0, None),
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

    /// Writes that landed together may be told once: `told`'s reader reads the head, not a count.
    #[must_use]
    pub fn on_watched(mut self, told: impl Fn() + Send + Sync + 'static) -> Self {
        self.told = Some(Box::new(told));
        self
    }

    /// The log whose first write comes after place `first`, a number drawn per run, so a place of
    /// another run names no write of this one.
    #[must_use]
    pub fn starting_after(mut self, first: u64) -> Self {
        self.ring.get_mut().start_after(first);
        self
    }

    /// The log of a replica whose lease lives in its own process.
    #[must_use]
    pub fn kept_alone(mut self) -> Self {
        self.ring.get_mut().alone = true;
        self
    }

    /// Whether no standby can follow the log ([`Log::kept_alone`]).
    pub fn alone(&self) -> bool {
        self.ring.lock().alone
    }

    /// The last write, with its term; the default before any.
    pub fn head(&self) -> Position {
        self.ring.lock().head
    }

    /// Bind one store. The reader runs under the ring lock and must take no other lock.
    #[cfg(feature = "controller")]
    pub(crate) fn track_limits(&self, has_limits: impl Fn(u64) -> bool + Send + Sync + 'static) {
        let _ = self.has_limits.set(Box::new(has_limits));
    }

    #[cfg(feature = "controller")]
    pub(crate) fn fenced_by(&self, fence: Arc<Fence>) {
        self.ring.lock().fence = Some(fence);
    }

    #[cfg(feature = "controller")]
    pub(crate) fn spending_through(&self) -> Option<u64> {
        self.ring.lock().watched.spending
    }

    #[cfg(feature = "controller")]
    pub(crate) fn limited_through(&self) -> Option<u64> {
        self.ring.lock().watched.limited
    }

    /// The earliest place a reader continues from: every event after it is retained.
    pub fn floor(&self) -> Position {
        self.ring.lock().watched.floor
    }

    /// The place before the store's first write; `None` once the ring let that write go, or after
    /// a restart at another place: a reader that holds nothing then starts from a snapshot.
    pub fn first(&self) -> Option<Position> {
        let ring = self.ring.lock();
        let first = ring.first;
        (ring.watched.floor == first).then_some(first)
    }

    /// The highest term the log has seen: the store's last take, or a later term it applied an
    /// event of or restarted at.
    pub fn term(&self) -> u64 {
        self.term.load(Ordering::Relaxed)
    }

    /// The term the store followed, `None` while the store leads the log's term and its own writes
    /// stand under it.
    pub fn followed(&self) -> Option<u64> {
        let ring = self.ring.lock();
        (!ring.leads).then(|| self.term.load(Ordering::Relaxed))
    }

    /// May be asked under an object's lock and the store's membership lock: no holder of the log's
    /// lock takes either of those.
    pub fn leads(&self, term: u64) -> Result<(), NotLeading> {
        let ring = self.ring.lock();
        self.leads_in(&ring, term)
    }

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

    #[cfg(feature = "controller")]
    pub(crate) fn start_turn(&self) {
        let mut ring = self.ring.lock();
        let restarts = ring.restarts;
        (ring.writer, ring.wrote) = (Some((thread::current().id(), false)), (restarts, None));
    }

    #[cfg(feature = "controller")]
    pub(crate) fn admits(&self, term: u64) -> bool {
        let ring = self.ring.lock();
        let refused = ring.writer.is_some_and(|(_, refused)| refused);
        self.leads_in(&ring, term).is_ok() && ring.lease_held(term) && !refused
    }

    /// Whether a reader that another store's history left at `at` can continue here: the log holds
    /// that position under that term and retains every event after it.
    /// False under a term reused by a different or unverified take's restart; reads still work.
    pub fn holds(&self, at: Position) -> bool {
        self.ring.lock().holds(at)
    }

    /// [`Log::holds`], unless `at` is known to be of another take than the one the reader states.
    #[cfg(feature = "controller")]
    pub(crate) fn holds_of(&self, at: Position, by: Option<&Take>) -> bool {
        let ring = self.ring.lock();
        ring.holds(at) && !ring.watched.of_another(at.term, by)
    }

    #[cfg(feature = "controller")]
    pub(crate) fn behind(&self, at: Position, by: Option<&Take>) -> bool {
        let ring = self.ring.lock();
        let head = ring.head;
        at.term != 0
            && !ring.watched.of_another(at.term, by)
            && at.term != ring.reused
            && at.term >= head.term
            && at
                .seq
                .checked_sub(head.seq)
                .and_then(|ahead| usize::try_from(ahead).ok())
                .is_some_and(|ahead| (1..=self.watched).contains(&ahead))
    }

    #[cfg(feature = "controller")]
    pub(crate) fn passed(&self, at: Position) -> bool {
        let ring = self.ring.lock();
        at.term != 0 && (ring.watched.since..ring.watched.floor.seq).contains(&at.seq)
    }

    /// The writes after `after`, oldest first, into `out` (cleared first): at most `at_most` and
    /// never more than [`Log::BATCH`], all under one term, so a batch splits where the term
    /// changed.
    pub fn read(
        &self,
        after: Position,
        at_most: usize,
        out: &mut Vec<Entry>,
    ) -> Result<(), LogPositionLost> {
        self.batch(after, &mut None, at_most, out)?;
        Ok(())
    }

    /// [`Log::read`] for a reader that comes back whether or not the log moved (a watch's stream).
    /// The first read pins the restart on `stamp`; a later restart yields [`LogPositionLost`].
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
        stamp.0 = self.batch(after, &mut stamp.1, at_most, out)?;
        Ok(())
    }

    fn batch(
        &self,
        after: Position,
        restarts: &mut Option<u64>,
        at_most: usize,
        out: &mut Vec<Entry>,
    ) -> Result<Option<u64>, LogPositionLost> {
        out.clear();
        let at_most = at_most.min(Self::BATCH);
        let ring = self.ring.lock();
        if *restarts.get_or_insert(ring.restarts) != ring.restarts {
            return Err(LogPositionLost);
        }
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

    /// Where the store does not lead `under`, nothing is appended, no hold ends, and the answer is
    /// false; every other write answers true, even one let go.
    fn push(&self, by: Option<Position>, under: Option<u64>, event: Event) -> bool {
        debug_assert!(
            by.is_none() || under.is_none(),
            "a write names an applier's place or a term, never both"
        );
        let mut ring = self.ring.lock();
        if under.is_some_and(|term| self.leads_in(&ring, term).is_err()) {
            return false;
        }
        // Nothing sends a refused connect signal or a veto's end again: they ask the term alone.
        #[cfg(feature = "controller")]
        if under.is_some_and(|term| !ring.lease_held(term))
            && !matches!(&event, Event::Status { from, to, .. }
                if from == to || *to != WorkerStatus::Draining)
        {
            if let Some((writer, refused)) = &mut ring.writer {
                *refused |= *writer == thread::current().id();
            }
            return false;
        }
        let held = ring.adopting.take();
        let lands = by.filter(|at| held == Some(*at));
        // A term's start wrote no row and is let go either way.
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
                if let Event::Member { epoch, .. } | Event::Status { epoch, .. } = &event {
                    ring.wrote.1 = Some((at, *epoch, ring.watched.take_for(at.term).cloned()));
                }
            }
        }
        self.append(&mut ring, at, event);
        ring.landed = lands.map(|_| ring.adoptions);
        true
    }

    #[cfg(feature = "controller")]
    pub(crate) fn recorded<T>(&self, write: impl FnOnce() -> Option<T>) -> Option<(T, Entry)> {
        self.ring.lock().reply = Some((thread::current().id(), None));
        let result = write();
        let (_, entry) = self.ring.lock().reply.take()?;
        Some((result?, entry?))
    }

    fn own(&self, ring: &Ring) -> u64 {
        if ring.leads {
            self.term.load(Ordering::Relaxed)
        } else {
            0
        }
    }

    fn took_since(&self, ring: &Ring, at: Position) -> bool {
        ring.leads && at.term < self.term.load(Ordering::Relaxed)
    }

    fn follow(&self, ring: &mut Ring, at: Position) {
        ring.leads = false;
        self.term.fetch_max(at.term, Ordering::Relaxed);
        #[cfg(feature = "controller")]
        if ring.watched.take_for(at.term).is_none() {
            RESTORE_TAKE.with(|s| match s.borrow().as_ref() {
                Some((l, t, n)) if std::ptr::eq(*l, self) && *n == at.term => {
                    ring.watched.note_take(at.term, t.clone());
                }
                _ => {}
            });
        }
    }

    fn append(&self, ring: &mut Ring, at: Position, event: Event) {
        ring.head = at;
        ring.landed = None;
        let entry = Entry { at, event };
        #[cfg(feature = "controller")]
        ring.watched.record_spending(&entry, |generation| {
            self.has_limits.get().is_some_and(|read| read(generation))
        });
        ring.watched.push(self.watched, entry);
        self.moved(ring);
    }

    /// The count moves under the log's lock, so a batch read under that lock names the state it
    /// read.
    fn moved(&self, _held: &Ring) {
        self.moves.fetch_add(1, Ordering::Release);
    }

    /// `moves` is loaded first, so the reader a telling wakes finds the log past its [`ReadStamp`]
    /// unless it already read past that move.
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

    /// A take holds every lease file, so cleanup may only try those locks.
    #[cfg(feature = "controller")]
    pub(crate) fn finish_before_take(&self, led: u64, finish: impl FnOnce() -> bool) -> bool {
        let _guard = self.promotion.read();
        self.led.load(Ordering::Relaxed) == led && self.leads(led).is_err() && finish()
    }

    /// A take between restoring the rows and installing the counters wins.
    #[cfg(feature = "controller")]
    pub(crate) fn restore_limits(&self, at: Position, install: impl FnOnce() -> bool) -> bool {
        let ring = self.ring.lock();
        !ring.leads && ring.head == at && install()
    }

    /// Starts a standby's application of the leader's event at `at`: while the returned guard
    /// stands, the applier's write is journaled at `at` under the leader's term.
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
    /// first position, the start of the leader's first term.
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

    /// Starts again at `at`, the position of a snapshot this store was restored from: nothing is
    /// retained, the head is `at`, and the listener is told.
    pub fn restart(&self, at: Position) -> Result<(), LogPositionLost> {
        self.restart_untold(at)?;
        self.tell();
        Ok(())
    }

    fn restart_untold(&self, at: Position) -> Result<(), LogPositionLost> {
        let mut ring = self.ring.lock();
        let term = self.term.load(Ordering::Relaxed);
        if at.term == 0 || at.term < term || (ring.leads && at.term == term) {
            return Err(LogPositionLost);
        }
        #[cfg(feature = "controller")]
        let take = RESTORE_TAKE.with(|s| match s.borrow().as_ref() {
            Some((l, t, n)) if std::ptr::eq(*l, self) && *n == at.term => Some(t.clone()),
            _ => None,
        });
        #[cfg(feature = "controller")]
        let same = ring.retired != term
            && at.seq >= ring.head.seq
            && matches!((ring.watched.take_for(term), &take), (Some(w), Some(s)) if w == s);
        #[cfg(not(feature = "controller"))]
        let same = false;
        if at.term == term && !same {
            ring.reused = term;
        }
        ring.watched.restart(at);
        #[cfg(feature = "controller")]
        if let Some(take) = take {
            ring.watched.note_take(at.term, take);
        }
        ring.head = at;
        ring.adopting = None;
        ring.landed = None;
        ring.restarts = ring.restarts.wrapping_add(1);
        self.follow(&mut ring, at);
        self.moved(&ring);
        Ok(())
    }
}

#[cfg(feature = "controller")]
thread_local! {
    static RESTORE_TAKE: std::cell::RefCell<Option<(*const Log, Take, u64)>> =
        const { std::cell::RefCell::new(None) };
}

#[cfg(feature = "controller")]
impl Log {
    pub(crate) const fn stamp_at(restarts: u64) -> ReadStamp {
        ReadStamp(None, Some(restarts))
    }

    /// Scopes `by` (the take and term) to restarts, joins, and adoptions on the calling thread.
    pub(crate) fn restoring_as<R>(&self, by: Option<&(Take, u64)>, f: impl FnOnce() -> R) -> R {
        struct Reset(Option<(*const Log, Take, u64)>);
        impl Drop for Reset {
            fn drop(&mut self) {
                RESTORE_TAKE.with(|s| s.replace(self.0.take()));
            }
        }
        let next = by.map(|(t, n)| (std::ptr::from_ref(self), t.clone(), *n));
        let _reset = Reset(RESTORE_TAKE.with(|s| s.replace(next)));
        f()
    }

    pub(crate) fn note_take(&self, term: u64, floor: Option<Position>, followed: bool, take: Take) {
        let mut ring = self.ring.lock();
        let ok = !followed || self.leads_in(&ring, term).is_err();
        if ok && floor.is_none_or(|at| ring.watched.floor == at) {
            ring.watched.note_take(term, take);
        }
    }

    /// The take that wrote `term`, or `None` if restarted since `at` or evicted.
    pub(crate) fn writer(&self, at: u64, term: u64, seq: Option<u64>) -> Option<Option<Take>> {
        let ring = self.ring.lock();
        if at == ring.restarts && (term == 0 || term >= ring.watched.floor.term) {
            return Some(ring.watched.take_for(term).cloned());
        }
        let (w, _, t) = ring.wrote.1.as_ref()?;
        (*w == Position { seq: seq?, term }).then(|| t.clone())
    }

    pub(crate) fn note_reply(&self, epoch: u64, at: Position) -> Option<Position> {
        let mut ring = self.ring.lock();
        if ring.restarts == ring.wrote.0 && (at.term == 0 || at.term >= ring.watched.floor.term) {
            ring.wrote.1 = Some((at, epoch, ring.watched.take_for(at.term).cloned()));
            return Some(at);
        }
        let (w, wrote_epoch, _) = ring.wrote.1.as_ref()?;
        (*wrote_epoch == epoch).then_some(*w)
    }

    pub(crate) fn retire_lead(&self, term: u64, closed: impl FnOnce() -> bool) -> bool {
        let mut ring = self.ring.lock();
        let retired = self.leads_in(&ring, term).is_ok() && closed();
        if retired {
            (ring.leads, ring.retired) = (false, term);
        }
        retired
    }

    pub(crate) fn retired_lead(&self, term: u64) -> bool {
        let ring = self.ring.lock();
        term != 0 && ring.retired == term && self.leads_in(&ring, term).is_err()
    }

    pub(crate) fn head_and_restarts(&self) -> (Position, u64) {
        let ring = self.ring.lock();
        (ring.head, ring.restarts)
    }

    pub(crate) fn cut_at<T>(&self, cut: impl Fn() -> T) -> (u64, Arc<T>) {
        loop {
            let before = self.ring.lock().restarts;
            let made = cut();
            if self.ring.lock().restarts == before {
                return (before, Arc::new(made));
            }
        }
    }

    pub(crate) fn place_with_take(&self) -> (Position, Option<Take>) {
        let ring = self.ring.lock();
        if ring.watched.floor == ring.first && ring.head == ring.first {
            return (Position::default(), None);
        }
        (ring.head, ring.watched.take_for(ring.head.term).cloned())
    }

    pub(crate) fn join_at(&self, at: Position, t: u64, led: &Take, by: Option<&Take>) -> JoinPlace {
        use JoinPlace::{Held, Missing, OtherTake, Unvouched};
        let ring = self.ring.lock();
        let own = || (at.term == t && self.leads_in(&ring, t).is_ok()).then_some(led);
        match (ring.watched.take_for(at.term).or_else(own), by) {
            _ if at == Position::default() && ring.watched.floor == ring.first => Held(ring.first),
            _ if at.term == 0 || !ring.continues(at) => Missing,
            (Some(w), Some(s)) if w == s => Held(at),
            (Some(_), Some(_)) => OtherTake,
            _ => Unvouched,
        }
    }
}

/// An applier that keeps one binding for its guards makes the next guard before the last one drops,
/// and the last one leaves the next one's place.
#[derive(Debug)]
#[must_use = "the place is given up when the guard drops"]
pub struct AdoptionGuard<'a> {
    log: &'a Log,
    at: Position,
    nth: u32,
}

impl AdoptionGuard<'_> {
    /// Whether the applier's write landed: the head is the adopted position.
    pub fn landed(&self) -> bool {
        let ring = self.log.ring.lock();
        ring.head == self.at && ring.landed == Some(self.nth)
    }

    /// Applies a leader's event that writes nothing to this store, the first position of a term:
    /// the place alone is journaled.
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
        ring.landed = Some(self.nth);
        drop(ring);
        self.log.tell();
        true
    }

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
        // A status as a membership entry would have no wire form (no watch is told one, and a
        // standby sent one stops).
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

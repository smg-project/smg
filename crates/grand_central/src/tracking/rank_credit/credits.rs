//! The tally of the sends to each rank since its last report: `Credits`,
//! built of one credit a rank and the table that finds a rank's.

#[cfg(feature = "in-process")]
use std::sync::atomic::AtomicU64;
use std::{
    collections::VecDeque,
    sync::{
        atomic::{AtomicBool, Ordering},
        Arc,
    },
};

use arc_swap::ArcSwap;
use parking_lot::Mutex;

use super::{table::RankTable, HeldSends, RankCredit, RankKey, SendSize};
#[cfg(feature = "in-process")]
use crate::engine::decision::Share;
use crate::{
    engine::{decision::Target, view::WorkerId},
    tracking::lease::{Lease, Membership, Side},
};

/// How many workers a tally keeps a note of ([`Credits::forget`]): the
/// ones its newest membership changes named. A worker that a change named
/// ahead of this many others has none of its own: the next row of a rank
/// of it counts its ended sends behind the latest instant of a note that
/// went ([`Dropped`]), which is no earlier than its own was.
pub(super) const DROPPED_KEPT: usize = 1_024;

/// The workers a tally's membership changes named, each beside the
/// instant the next row of a rank of it counts its ended sends behind
/// ([`Credits::forget`]).
#[derive(Debug, Default)]
pub(super) struct Dropped {
    /// The notes of the newest [`DROPPED_KEPT`] workers, oldest first.
    pub(super) notes: VecDeque<(WorkerId, u64)>,
    /// The latest instant of a note that left the list for a newer one:
    /// zero while none has. A worker with no note stands behind it, so
    /// the end of a send decided ahead of a change whose note went still
    /// takes nothing. A worker no change named stands behind it too: no
    /// send to that worker was decided so early.
    pub(super) floor: u64,
}

impl Dropped {
    /// The instant the note of `worker` states, where a membership change
    /// named the worker and the list still keeps its note. Where it
    /// keeps none, the latest instant of a note that went: zero while
    /// every note stands. The note stays for the next reader: two threads
    /// that enter a rank of the worker at once read one instant.
    pub(super) fn behind(&self, worker: WorkerId) -> u64 {
        let noted = self.notes.iter().rev().find(|(noted, _)| *noted == worker);
        noted.map_or(self.floor, |&(_, since)| since)
    }
}

/// One send as a tally takes it ([`Credits::sent`]): the rank it landed
/// on, its instant on the engine's clock and its size. A placement that
/// owes its send under no lease states the three, as a lease's dispatch
/// states them of its lease and its target ([`Credits::dispatched`]).
#[cfg(feature = "in-process")]
#[derive(Clone, Copy, Debug)]
pub(crate) struct RankSend {
    /// The worker and the rank of it the send went to.
    pub(in crate::tracking) rank: (WorkerId, u16),
    pub(in crate::tracking) at_micros: u64,
    pub(in crate::tracking) size: SendSize,
    /// The share of the prompt the send's decision said that worker
    /// holds, as a lease's dispatch states its pick's: none where the
    /// decision stated none. A tally reads none of it: a count that
    /// credits a send's remainder does.
    pub(in crate::tracking) share: Share,
}

#[cfg(feature = "in-process")]
impl RankSend {
    /// The rank the send went to and its prompt's tokens, stated or
    /// estimated: what an admission's load limit counts of it, as it counts a
    /// lease's dispatch ([`Lease::prompt_size`]).
    pub(crate) const fn counted(&self) -> ((WorkerId, u16), u32) {
        (self.rank, self.size.0 & SendSize::MOST)
    }

    /// The tokens of its prompt that the send's decision said its worker
    /// holds, by the share it states of the send's size, stated or
    /// estimated: what a count that credits a send's remainder reads of
    /// it, and an admission's load limit that reads the tokens left to
    /// prefill. A profile's count takes a send of no stated size whole all
    /// the same ([`DispatchCredit`](crate::tracking::DispatchCredit)).
    pub(crate) fn held(&self) -> u32 {
        self.share.held_of(self.size.read())
    }
}

/// The since-report dispatch credit of a load scorer: per rank row, the
/// dispatches no report reflects yet. A decision and a dispatch to a rank the
/// tally knows load the table without a shared write (a read-write lock's
/// reader count is one, and eight deciders queued on it); a rank's first
/// dispatch and a membership change replace the table whole, which is rare.
/// Within a row the dispatches take per-thread lanes: deciders that read the
/// same minimum book the same rank, and one lock there queued them too.
#[derive(Debug)]
pub(crate) struct Credits {
    pub(crate) tally: ArcSwap<RankTable>,
    /// Fast lock-free indicator that `tally` currently holds at least one
    /// rank row, so hot-path readers can skip `ArcSwap::load` while idle.
    has_entries: AtomicBool,
    /// The workers a membership change named, each beside the instant
    /// the next row of a rank of it counts its ended sends behind
    /// ([`Self::forget`]): the newest [`DROPPED_KEPT`] of them, oldest
    /// first. Written where a membership change is told and read where a
    /// row is entered, and on no road of a decision or a send to a rank
    /// the tally knows.
    pub(super) dropped: Mutex<Dropped>,
    /// The mark of each row the tally enters from here on
    /// ([`RankCredit::copied`]): the generation of the newest engine
    /// whose count took a copy that is told this tally's later words
    /// ([`Self::copy_told`]), and zero where none did. Written under
    /// the notes' lock, ahead of the first row a copy's walk reads. A
    /// row's entry reads it under that lock, and a send and an end
    /// under a load limit read it under their lane's
    /// ([`RankCredit::record_told`]). The count that holds the tally
    /// records a send and an end through the tally, which hands its rows
    /// this mark ([`Self::record_told`], [`Self::send_ended`]).
    #[cfg(feature = "in-process")]
    pub(super) copied: AtomicU64,
}

impl Default for Credits {
    fn default() -> Self {
        Self {
            tally: ArcSwap::from_pointee(RankTable::default()),
            has_entries: AtomicBool::new(false),
            dropped: Mutex::default(),
            #[cfg(feature = "in-process")]
            copied: AtomicU64::new(0),
        }
    }
}

impl Credits {
    /// Whether the tally currently holds at least one rank row.
    #[inline(always)]
    pub(crate) fn has_entries(&self) -> bool {
        self.has_entries.load(Ordering::Acquire)
    }

    /// Dispatches no report reflects yet on `worker`, over every rank of it.
    pub(crate) fn held(&self, worker: WorkerId) -> usize {
        self.tally
            .load()
            .iter()
            .filter(|((id, _), _)| *id == worker)
            .map(|(_, since)| since.sends())
            .sum()
    }

    /// Dispatches no report reflects yet on one rank of `worker`.
    pub(crate) fn held_at(&self, worker: WorkerId, dp_rank: u16) -> usize {
        self.tally
            .load()
            .get(&(worker, dp_rank))
            .map_or(0, |since| since.sends())
    }

    /// The entry of `rank`, entered where the tally did not know the rank.
    /// `None` where a membership change took the rank away meanwhile.
    pub(super) fn entry(&self, rank: RankKey) -> Option<Arc<RankCredit>> {
        if let Some(since) = self.tally.load().get(&rank) {
            return Some(Arc::clone(since));
        }
        // A rank of a worker that a membership change named stands
        // behind that change's note: the end of a send decided ahead of
        // the change takes nothing here. A rank of a worker no change
        // named starts at zero, and every send it records ends here.
        // The note is read and the row laid under the notes' lock, which
        // a change holds from its removal of a row to that row's note
        // ([`Self::forget`]): a row laid between those two would stand
        // behind the note before.
        let dropped = self.dropped.lock();
        let since = dropped.behind(rank.0);
        self.tally.rcu(|tally| {
            if tally.contains_key(&rank) {
                return Arc::clone(tally);
            }
            let mut next = RankTable::clone(tally);
            let row = RankCredit::behind(since);
            // A row laid behind a copy that is told on is born marked.
            #[cfg(feature = "in-process")]
            row.copied()
                .store(self.copied.load(Ordering::Relaxed), Ordering::Relaxed);
            next.insert(rank, Arc::new(row));
            Arc::new(next)
        });
        self.has_entries.store(true, Ordering::Release);
        drop(dropped);
        self.tally.load().get(&rank).map(Arc::clone)
    }

    /// The tally without the ranks `gone` names: the table laid anew where a
    /// rank goes and kept as it stands where none does, as a membership change
    /// is rare and a decision never waits on it.
    ///
    /// The worker of each rank that goes is noted beside an instant: the
    /// change's own, where its host states one, and no earlier than the
    /// instant the rank's row counted its sends through
    /// ([`RankCredit::dropped_at`]). The change's instant is read on the
    /// engine's clock, `now`, behind the removal. A dispatch that found
    /// a row ahead of the removal may record on it behind the row's own
    /// instant: its lease was issued at or ahead of that read, so its
    /// end takes nothing of the worker's next row either. A host with
    /// no clock hands one that reads zero, and states no instant. A
    /// row that stands for a rank of the worker again counts its ended
    /// sends behind the noted instant ([`Self::entry`]). So the end of
    /// a send the dropped row took takes
    /// nothing of it, and neither does the end of a send that no row
    /// took, one dispatched while the worker was away. The tally keeps
    /// the notes of [`DROPPED_KEPT`] workers.
    ///
    /// One send is left to the note's wrong side: one decided ahead of
    /// the change and sent behind its removal of the rows, as across a
    /// leave and a return or a resize, counts on the new row, and its
    /// end takes nothing there.
    ///
    /// `named` is the worker the change names, noted beside the change's
    /// instant where its host states one: a worker that held no row has
    /// a note too, and the end of a send decided ahead of the change
    /// takes nothing of a row that stands for it behind the change.
    ///
    /// The notes' lock is held from the removal to the last note, and a
    /// rank's first send lays its row under that lock too
    /// ([`Self::entry`]): no row stands for a worker between its row's
    /// removal and its note.
    pub(super) fn forget(
        &self,
        gone: impl Fn(&RankKey) -> bool,
        named: Option<WorkerId>,
        now: &dyn Fn() -> u64,
    ) {
        let mut dropped = self.dropped.lock();
        let stood = self.tally.rcu(|tally| {
            // A change that takes no rank keeps the table it found.
            if !tally.keys().any(&gone) {
                return Arc::clone(tally);
            }
            Arc::new(tally.retained(|rank, _| !gone(rank)))
        });
        self.has_entries
            .store(!self.tally.load().is_empty(), Ordering::Release);
        let at_micros = now();
        for (rank, row) in stood.iter().filter(|(rank, _)| gone(rank)) {
            Self::note(&mut dropped, rank.0, row.dropped_at().max(at_micros));
        }
        if let Some(worker) = named.filter(|_| at_micros != 0) {
            Self::note(&mut dropped, worker, at_micros);
        }
    }

    /// Notes `worker` beside `since` among the workers a membership
    /// change named, or raises the note the worker has: a note never
    /// goes back. The oldest note leaves a full list, and the floor
    /// keeps its instant ([`Dropped`]).
    fn note(dropped: &mut Dropped, worker: WorkerId, since: u64) {
        let noted = dropped.notes.iter().position(|(noted, _)| *noted == worker);
        let was = noted.and_then(|at| dropped.notes.remove(at));
        let since = was.map_or(since, |(_, was)| was.max(since));
        if dropped.notes.len() == DROPPED_KEPT {
            let gone = dropped.notes.pop_front();
            dropped.floor = gone.map_or(dropped.floor, |(_, gone)| dropped.floor.max(gone));
        }
        dropped.notes.push_back((worker, since));
    }

    /// Takes the notes that the `standing` tallies keep, beside its own:
    /// of each worker the latest instant, and the highest floor
    /// ([`Dropped`]). A count that takes rows over takes these with them,
    /// the map of a count under its own settings or a copy
    /// ([`Self::copy_fullest`]). So a worker that a membership change
    /// named ahead of the take-over stands behind its note here too, and
    /// the end of a send decided ahead of that change takes nothing of
    /// the worker's next row. One list's lock is held at a time.
    pub(crate) fn take_notes<'a>(&self, standing: impl Iterator<Item = &'a Self>) {
        for credits in standing.filter(|credits| !std::ptr::eq(*credits, self)) {
            let (notes, floor) = {
                let theirs = credits.dropped.lock();
                (theirs.notes.clone(), theirs.floor)
            };
            let mut own = self.dropped.lock();
            own.floor = own.floor.max(floor);
            for (worker, since) in notes {
                Self::note(&mut own, worker, since);
            }
        }
    }

    /// Takes over what `standing` holds, the tally of a count under the
    /// same two settings: its notes first ([`Self::take_notes`]), then
    /// its table as it stands. From here on both tallies credit and
    /// release the same entries, and each enters a rank the other never
    /// saw in a table of its own
    /// ([`DispatchCredit::succeed`](crate::tracking::dispatch_credit::DispatchCredit::succeed)).
    pub(in crate::tracking) fn succeed(&self, standing: &Self) {
        self.take_notes(std::iter::once(standing));
        let table = standing.tally.load_full();
        let non_empty = !table.is_empty();
        self.tally.store(table);
        self.has_entries.store(non_empty, Ordering::Release);
    }

    /// Reads every send each row holds as ended ([`RankCredit::end_held`]):
    /// what a count does whose rows took no end until now, one that an
    /// engine's first load limit reads or one laid from a count that took
    /// none
    /// ([`DispatchCredit::ends_from`](crate::tracking::dispatch_credit::DispatchCredit::ends_from)).
    #[cfg(feature = "in-process")]
    pub(crate) fn end_held(&self) {
        for (_, row) in self.tally.load().iter() {
            row.end_held();
        }
    }

    /// Holds from here on a copy of what the `standing` tallies hold: of
    /// each rank, the dispatches of the tally that holds the most there.
    /// A tally takes every dispatch its engine is told and lets go by
    /// time: a dispatch of its lanes at its own instant, a folded one with
    /// its fold. The fullest row of a rank is the one that counts the most
    /// at its own read, and no more is said of it: it can lack a dispatch
    /// another row of the rank still holds. One an earlier copy missed,
    /// which a row that came of that copy lacks too; one a row whose
    /// folds take no more let go ([`RankCredit::settle_held`]); or one
    /// this row let go where another row, read through other instants,
    /// keeps it, in a lane or in a fold. Every standing row of a rank is
    /// read, one row's lanes held at a time for the read of its
    /// dispatches alone, and the longest read is the one copied
    /// ([`Self::longest_read`]). The rows are compared by
    /// what was read under their locks, since the choice is handed the
    /// reads and no row: a release that crosses the copy takes no dispatch
    /// between the choice of a row and its read. The reads of a rank's
    /// rows are of different instants: a dispatch told between two of them
    /// is in the copy only where the longest read holds it. The folds of
    /// the row read enter first, as they stand
    /// ([`RankCredit::hold_folds`]). The dispatches of each of its lanes
    /// then enter the same lane here, at their instants and their sizes
    /// ([`RankCredit::hold_lane`]): what lands later folds in the copy as
    /// it folds in the row read. What this tally held until then is let
    /// go, and it shares no row with the standing ones.
    pub(crate) fn copy_fullest<'a>(&self, standing: impl Iterator<Item = &'a Self>) {
        let standing: Vec<&Self> = standing.collect();
        // The standing notes come first: a row laid here for a worker
        // that a change named ahead of the copy stands behind its note.
        self.take_notes(standing.iter().copied());
        let tallies: Vec<_> = standing
            .iter()
            .map(|credits| credits.tally.load_full())
            .collect();
        let mut next = RankTable::default();
        for (at, tally) in tallies.iter().enumerate() {
            for (rank, since) in tally.iter() {
                // A rank is entered where the first tally that holds it is
                // read, from the fullest row any tally holds of it.
                if tallies[..at].iter().any(|read| read.contains_key(rank)) {
                    continue;
                }
                let later = tallies[at + 1..].iter();
                let rows = std::iter::once(since).chain(later.filter_map(|tally| tally.get(rank)));
                let copy = RankCredit::default();
                // The ended sends of the row read go with its sends.
                copy.hold(&Self::longest_read(rows.map(|row| row.held_sends())));
                next.insert(*rank, Arc::new(copy));
            }
        }
        let non_empty = !next.is_empty();
        self.tally.store(Arc::new(next));
        self.has_entries.store(non_empty, Ordering::Release);
    }

    /// Holds on `copy` a copy of what this tally holds, and marks each
    /// row it read for `generation`, the copy's engine's: the count that
    /// holds this tally hands on to the copy each later word whose road
    /// names an older engine
    /// ([`DispatchCredit::copy_told`](crate::tracking::dispatch_credit::DispatchCredit::copy_told)).
    /// A row is read and marked under one hold of its locks
    /// ([`RankCredit::copy_marked`]): a word is in the copy or finds the
    /// mark, and never both. The copy's table stands ahead of the first
    /// mark, so a word handed on finds its row. The walk holds the
    /// notes' lock, which a rank's first send holds ([`Self::entry`]):
    /// no row is laid here across the walk, and each one laid behind it
    /// is born marked. What the copy held until then is let go.
    #[cfg(feature = "in-process")]
    pub(crate) fn copy_told(&self, copy: &Self, generation: u64) {
        copy.take_notes(std::iter::once(self));
        let _notes = self.dropped.lock();
        let held = self.tally.load_full();
        let mut laid = RankTable::default();
        for (rank, _) in held.iter() {
            laid.insert(*rank, Arc::new(RankCredit::default()));
        }
        let non_empty = !laid.is_empty();
        let laid = Arc::new(laid);
        copy.tally.store(Arc::clone(&laid));
        copy.has_entries.store(non_empty, Ordering::Release);
        self.copied.store(generation, Ordering::Relaxed);
        for (rank, row) in held.iter() {
            if let Some(copy) = laid.get(rank) {
                row.copy_marked(generation, copy);
            }
        }
    }

    /// The row a word handed on lands on ([`Self::copy_told`]): the
    /// row of `rank`, entered where the tally does not know the rank
    /// and its row is `listed`, by the test the send's own dispatch
    /// asks. An end says no and enters nothing.
    #[cfg(feature = "in-process")]
    pub(crate) fn row_told(&self, rank: RankKey, listed: bool) -> Option<Arc<RankCredit>> {
        let known = self.tally.load().get(&rank).cloned();
        known.or_else(|| listed.then(|| self.entry(rank)).flatten())
    }

    /// Records on `row`, a row of this tally, a send that a document with
    /// a load limit counts ([`RankCredit::record_told`]): the row reads
    /// this tally's mark, and the row's own mark comes back. Built into
    /// each caller, as the row's record is.
    #[cfg(feature = "in-process")]
    #[inline(always)]
    pub(in crate::tracking) fn record_told(
        &self,
        row: &RankCredit,
        at_micros: u64,
        size: SendSize,
        ended: impl FnOnce() -> bool,
    ) -> u64 {
        row.record_told(at_micros, size, ended, &self.copied)
    }

    /// [`Self::record_told`] of a send that is not born ended, which the
    /// row records out of line ([`RankCredit::record_marked`]).
    #[cfg(feature = "in-process")]
    #[inline(always)]
    pub(in crate::tracking) fn record_marked(
        &self,
        row: &RankCredit,
        at_micros: u64,
        size: SendSize,
    ) -> u64 {
        row.record_marked(at_micros, size, &self.copied)
    }

    /// One send of `row`, a row of this tally, ended
    /// ([`RankCredit::send_ended`]): the row reads this tally's mark, and
    /// the row's own mark comes back. Built into each caller.
    #[inline(always)]
    pub(in crate::tracking) fn send_ended(
        &self,
        row: &RankCredit,
        tokens: u32,
        sent_micros: u64,
        takes: impl FnOnce() -> bool,
    ) -> u64 {
        #[cfg(feature = "in-process")]
        {
            row.send_ended(tokens, sent_micros, takes, &self.copied)
        }
        #[cfg(not(feature = "in-process"))]
        {
            let _ = self;
            row.send_ended(tokens, sent_micros, takes)
        }
    }

    /// Whether no count took a copy of this tally that is told its later
    /// words ([`Self::copy_told`]): the tally's mark stands at zero.
    #[inline(always)]
    pub(in crate::tracking) fn unmarked(&self) -> bool {
        #[cfg(feature = "in-process")]
        {
            self.copied.load(Ordering::Relaxed) == 0
        }
        #[cfg(not(feature = "in-process"))]
        {
            let _ = self;
            true
        }
    }

    /// The longest of `reads`, as it was read: of two as long, the
    /// earlier. A read is one row's folds and the dispatches of each of
    /// its lanes, and it is as long as the dispatches it counts, folded or
    /// not.
    ///
    /// Where no read counts a dispatch, the one whose ended sends count
    /// behind the latest instant: a row that holds no send still states
    /// the instant its last release counted through, or its worker's
    /// note. The copy stands behind it, so the end of a send that a
    /// report let go takes nothing of the copy either.
    pub(super) fn longest_read(reads: impl Iterator<Item = HeldSends>) -> HeldSends {
        let counted = |(folds, lanes, _, _, _): &HeldSends| {
            let singles: usize = lanes.iter().map(Vec::len).sum();
            folds.sends() as usize + singles
        };
        let since = |(_, _, [(_, since), _], _, _): &HeldSends| *since;
        let longest = reads.reduce(|longest, read| {
            let (most, more) = (counted(&longest), counted(&read));
            let later = more == 0 && most == 0 && since(&read) > since(&longest);
            if more > most || later {
                read
            } else {
                longest
            }
        });
        longest.unwrap_or_default()
    }

    /// Credits the rank a dispatch landed on. `credit` is handed the
    /// rank's entry with the dispatch's instant and its size
    /// ([`SendSize::of`]): the tokens its lease states, and where it
    /// states none its text's bytes over four as an estimate. `credit`
    /// records it ([`RankCredit::record`]). A count of sends records the
    /// size as it is, a profile's and the one a `least-load` built by
    /// hand keeps: the entry counts a send of no stated tokens as one of
    /// no stated size and keeps its estimate, and each reader prices it.
    /// `resident-work` keeps a tally of its own and records its mean
    /// there: a credit of no tokens would read its worker as free until
    /// that worker's next report.
    ///
    /// A rank the tally does not know is entered only where `present`
    /// says its row still stands, so a late dispatch enters no rank
    /// behind a removal. A rank the tally knows takes the dispatch
    /// unasked: a removal forgets the worker's entries, and a join of the
    /// id forgets what entered under it since.
    ///
    /// Built into each caller. An engine counts a send by one of two
    /// loops, and runs each a second time where an admission's load limits
    /// follow the counts. Left to the compiler, the two copies of a loop
    /// shared this function out of line: 15 instructions a dispatch,
    /// counted with Callgrind.
    #[inline(always)]
    pub(crate) fn dispatched(
        &self,
        lease: &Lease,
        target: &Target,
        side: Side,
        since_decision_micros: u32,
        present: impl FnOnce() -> bool,
        credit: impl FnOnce(&RankCredit, u64, SendSize),
    ) -> RankKey {
        // The decode side of a pair target is the pair's decode rank; the
        // target itself is the prefill. The credit dates from the dispatch,
        // so a report sampled while a queue held the decision does not
        // release it.
        let rank: RankKey = match side {
            Side::Decode => target.pair.map_or((target.id, target.dp_rank), |p| {
                (p.decode_id, p.decode_dp_rank)
            }),
            Side::Single | Side::Prefill | Side::Encode => (target.id, target.dp_rank),
        };
        let dispatched_micros = lease.issued_micros + u64::from(since_decision_micros);
        let size = || SendSize::of(lease);
        self.credit_rank(rank, dispatched_micros, size, present, credit);
        rank
    }

    /// Credits the rank `sent` landed on, with its instant and its size:
    /// the send of a placement that holds no lease
    /// ([`RankSend`]), credited by the function a lease's dispatch is
    /// credited by ([`Self::dispatched`]). `present` and `credit` are that
    /// function's.
    #[cfg(feature = "in-process")]
    pub(crate) fn sent(
        &self,
        sent: RankSend,
        present: impl FnOnce() -> bool,
        credit: impl FnOnce(&RankCredit, u64, SendSize),
    ) {
        self.credit_rank(sent.rank, sent.at_micros, || sent.size, present, credit);
    }

    /// Credits `rank` with a send at `at_micros`, of the size `size`
    /// answers where an entry takes the send: the one way a send enters a
    /// tally, for a lease's dispatch and for the send of a placement that
    /// holds no lease alike.
    // In line: a lease's dispatch is this body in its own, as it was
    // written there.
    #[inline(always)]
    pub(super) fn credit_rank(
        &self,
        rank: RankKey,
        at_micros: u64,
        size: impl FnOnce() -> SendSize,
        present: impl FnOnce() -> bool,
        credit: impl FnOnce(&RankCredit, u64, SendSize),
    ) {
        // A rank the tally knows is credited on its own entry; the first
        // dispatch to a rank enters it (another dispatch may have entered it
        // meanwhile: the entry the map holds is the one credited).
        if let Some(since) = self.tally.load().get(&rank) {
            credit(since, at_micros, size());
            return;
        }
        if !present() {
            return;
        }
        if let Some(since) = self.entry(rank) {
            credit(&since, at_micros, size());
        }
    }

    /// Drops the ranks a membership change takes away, and at a join the
    /// ranks held under the joining id. For a host that states no instant
    /// of the change ([`Self::membership_at`]).
    pub(crate) fn membership(&self, change: &Membership<'_>) {
        self.membership_at(change, &|| 0);
    }

    /// [`Self::membership`] with the engine's clock, `now`, which reads
    /// zero where its host states no instant. The change's instant is
    /// read on it behind the removal, and the worker a leave or a join
    /// names is noted beside it ([`Self::forget`]).
    pub(crate) fn membership_at(&self, change: &Membership<'_>, now: &dyn Fn() -> u64) {
        match change {
            // Every rank of the worker goes with it. A resized worker's ranks
            // are a new set: what a vanished rank held would never release,
            // and a kept rank's next report is one interval away. Rare, so a
            // walk over the tally is cheaper than a second index per worker.
            Membership::Removed(id)
            | Membership::Replaced { old: id, .. }
            | Membership::Resized(id) => {
                self.forget(|(worker, _)| worker == id, Some(*id), now);
            }
            // A join drops what a dispatch told behind the id's removal
            // entered: the worker that joins took none of those sends. A
            // send to the joining worker told ahead of this word goes with
            // them: an id alone does not tell the two apart. A join that
            // finds no rank of its id copies no map, and notes its worker
            // under the same hold of the notes' lock.
            Membership::Added(id) => {
                self.forget(|(worker, _)| worker == id, Some(*id), now);
            }
            // A snapshot (every worker of every pool, after a resync) stands
            // for removals that may never have arrived: only its ids keep a
            // tally. Rare, so a sorted copy is cheaper than a scan per row.
            Membership::Snapshot(ids) => {
                let mut sorted: Vec<u64> = ids.iter().map(|w| w.0).collect();
                sorted.sort_unstable();
                let gone = |(worker, _): &RankKey| sorted.binary_search(&worker.0).is_err();
                self.forget(gone, None, now);
            }
            Membership::Relabelled(_) | Membership::Left { .. } => {}
        }
    }
}

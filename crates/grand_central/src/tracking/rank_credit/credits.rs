//! The tally of the sends to each rank since its last report: `Credits`,
//! built of one credit a rank and the table that finds a rank's.

#[cfg(feature = "in-process")]
use std::sync::atomic::AtomicU64;
#[cfg(any(feature = "in-process", feature = "controller", test))]
use std::sync::atomic::Ordering;
use std::{collections::VecDeque, sync::Arc};
#[cfg(any(feature = "controller", test))]
use std::{
    collections::{hash_map::Entry, HashMap},
    sync::atomic::{AtomicBool, AtomicUsize},
};

use arc_swap::ArcSwap;
use parking_lot::Mutex;

#[cfg(any(feature = "controller", test))]
use super::MAX_PREFILL_WINDOW_MICROS;
use super::{table::RankTable, HeldSends, RankCredit, RankKey, SendSize};
#[cfg(feature = "in-process")]
use crate::engine::decision::Share;
use crate::{
    engine::{decision::Target, view::WorkerId},
    tracking::lease::{Lease, Membership, Side},
};

/// How many workers' notes a tally keeps ([`Credits::forget`]): the most
/// recently noted. An older note leaves for [`Dropped::floor`].
pub(super) const DROPPED_KEPT: usize = 1_024;

/// The workers a tally's membership changes named, each beside the
/// instant the next row of a rank of it counts its ended sends behind
/// ([`Credits::forget`]). A worker whose note left stands behind `floor`,
/// no earlier than its note was, so the end of a send decided at or before
/// that note still takes nothing. A worker no change named stands behind
/// it too: this assumes no send to it was decided so early.
#[derive(Debug, Default)]
pub(super) struct Dropped {
    /// The notes of the newest [`DROPPED_KEPT`] workers, oldest first.
    pub(super) notes: VecDeque<(WorkerId, u64)>,
    /// The latest instant of a note that left the list for a newer one:
    /// zero while none has.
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
    /// The share of the prompt the send's decision said that worker holds, none where
    /// it stated none. Read by a count that credits a send's remainder, not a tally.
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

/// Per-rank list of `(lease_id, start_micros, raw_duration_micros)` provisional
/// prefill reservations so spec-reload copies can recompute deadlines under the
/// destination profile's `sent_ttl_ms`.
#[cfg(any(feature = "controller", test))]
type ProvisionalShard = Mutex<HashMap<RankKey, Vec<(u64, u64, u64)>>>;

/// Sharded provisional prefill reservations for controller-issued leases that
/// have not yet reported dispatch or release. Shared across [`Credits::succeed`]
/// so a lease issued before a same-settings reload retires cleanly under the
/// succeeding engine. Publishing `row.set_provisional_prefill` runs while the
/// shard mutex is held, serializing concurrent reserve/retire updates per rank.
#[cfg(any(feature = "controller", test))]
#[derive(Debug, Default)]
struct ProvisionalPrefills {
    active: AtomicUsize,
    keys: AtomicUsize,
    shards: [ProvisionalShard; 8],
}

#[cfg(any(feature = "controller", test))]
impl ProvisionalPrefills {
    #[inline(always)]
    fn shard(rank: RankKey) -> usize {
        ((rank.0 .0 as usize) ^ usize::from(rank.1)) & 7
    }

    #[inline(always)]
    fn effective_until(start: u64, raw_dur: u64, ttl_micros: u64) -> u64 {
        let dur = raw_dur.min(MAX_PREFILL_WINDOW_MICROS).min(ttl_micros);
        if dur == 0 {
            0
        } else {
            start.saturating_add(dur)
        }
    }

    fn reserve(
        &self,
        rank: RankKey,
        lease_id: u64,
        at_micros: u64,
        raw_dur: u64,
        ttl_micros: u64,
        row: &RankCredit,
    ) {
        let raw_dur = raw_dur.min(MAX_PREFILL_WINDOW_MICROS);
        let mut map = self.shards[Self::shard(rank)].lock();
        let entries = match map.entry(rank) {
            Entry::Occupied(entry) => entry.into_mut(),
            Entry::Vacant(entry) => {
                self.keys.fetch_add(1, Ordering::Relaxed);
                entry.insert(Vec::new())
            }
        };
        let before = entries.len();
        entries.retain(|&(id, start, dur)| {
            id != lease_id && Self::effective_until(start, dur, ttl_micros) > at_micros
        });
        entries.push((lease_id, at_micros, raw_dur));
        let after = entries.len();
        if after > before {
            self.active.fetch_add(after - before, Ordering::Relaxed);
        } else if before > after {
            self.active.fetch_sub(before - after, Ordering::Relaxed);
        }
        let max_until = entries
            .iter()
            .map(|&(_, start, dur)| Self::effective_until(start, dur, ttl_micros))
            .max()
            .unwrap_or(0);
        row.set_provisional_prefill(max_until);
    }

    fn retire(&self, rank: RankKey, lease_id: u64, ttl_micros: u64, tally: &ArcSwap<RankTable>) {
        if self.active.load(Ordering::Relaxed) == 0 {
            return;
        }
        let mut map = self.shards[Self::shard(rank)].lock();
        let Some(entries) = map.get_mut(&rank) else {
            return;
        };
        let before = entries.len();
        entries.retain(|&(id, _, _)| id != lease_id);
        let removed = before - entries.len();
        if removed == 0 {
            return;
        }
        self.active.fetch_sub(removed, Ordering::Relaxed);
        let max_until = entries
            .iter()
            .map(|&(_, start, dur)| Self::effective_until(start, dur, ttl_micros))
            .max()
            .unwrap_or(0);
        // Keep the emptied Vec in the map so subsequent reserve/retire cycles
        // stay allocation-free after warm-up; `forget` reaps departed ranks.
        if let Some(row) = tally.load().get(&rank) {
            row.set_provisional_prefill(max_until);
        }
    }

    fn forget(&self, gone: &impl Fn(&RankKey) -> bool) {
        if self.keys.load(Ordering::Relaxed) == 0 {
            return;
        }
        let mut removed = 0usize;
        let mut removed_keys = 0usize;
        for shard in &self.shards {
            let mut map = shard.lock();
            map.retain(|rank, entries| {
                if gone(rank) {
                    removed += entries.len();
                    removed_keys += 1;
                    false
                } else {
                    true
                }
            });
        }
        if removed > 0 {
            self.active.fetch_sub(removed, Ordering::Relaxed);
        }
        if removed_keys > 0 {
            self.keys.fetch_sub(removed_keys, Ordering::Relaxed);
        }
    }

    fn copy_into(&self, dst: &Self, dst_ttl_micros: u64, tally: &RankTable) -> bool {
        if self.active.load(Ordering::Relaxed) == 0 || dst_ttl_micros == 0 {
            return false;
        }
        let mut copied_any = false;
        for (idx, shard) in self.shards.iter().enumerate() {
            let src_map = shard.lock();
            if src_map.is_empty() {
                continue;
            }
            let mut dst_map = dst.shards[idx].lock();
            let mut added = 0usize;
            let mut added_keys = 0usize;
            for (&rank, entries) in src_map.iter() {
                if entries.is_empty() {
                    continue;
                }
                if let Some(row) = tally.get(&rank) {
                    let was_new = !dst_map.contains_key(&rank);
                    let dst_entries = dst_map.entry(rank).or_default();
                    if was_new {
                        added_keys += 1;
                    }
                    for &(id, start, raw_dur) in entries {
                        if let Some(existing) =
                            dst_entries.iter_mut().find(|(eid, _, _)| *eid == id)
                        {
                            let old_u =
                                Self::effective_until(existing.1, existing.2, dst_ttl_micros);
                            let new_u = Self::effective_until(start, raw_dur, dst_ttl_micros);
                            if new_u > old_u {
                                existing.1 = start;
                                existing.2 = raw_dur;
                            }
                        } else {
                            dst_entries.push((id, start, raw_dur));
                            added += 1;
                        }
                    }
                    let max_until = dst_entries
                        .iter()
                        .map(|&(_, start, dur)| Self::effective_until(start, dur, dst_ttl_micros))
                        .max()
                        .unwrap_or(0);
                    row.set_provisional_prefill(max_until);
                    copied_any = true;
                }
            }
            if added > 0 {
                dst.active.fetch_add(added, Ordering::Relaxed);
            }
            if added_keys > 0 {
                dst.keys.fetch_add(added_keys, Ordering::Relaxed);
            }
        }
        copied_any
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
    /// The notes of the workers membership changes named ([`Dropped`]). Not
    /// locked on the road of a decision or of a send to a rank the tally knows.
    pub(super) dropped: Mutex<Dropped>,
    /// Each new row's mark is the generation of the newest engine whose copy
    /// gets this tally's later words ([`Self::copy_told_under`]), or zero if none.
    #[cfg(feature = "in-process")]
    pub(super) copied: AtomicU64,
    /// Fast-path flag: true once any provisional reservation has been recorded
    /// or inherited on this tally, avoiding `ArcSwap` guard acquisition when none
    /// have ever existed.
    #[cfg(any(feature = "controller", test))]
    has_provisional: AtomicBool,
    /// Provisional prefill deadlines for controller-issued leases not yet dispatched.
    #[cfg(any(feature = "controller", test))]
    provisional: ArcSwap<ProvisionalPrefills>,
}

impl Default for Credits {
    fn default() -> Self {
        Self {
            tally: ArcSwap::from_pointee(RankTable::default()),
            dropped: Mutex::default(),
            #[cfg(feature = "in-process")]
            copied: AtomicU64::new(0),
            #[cfg(any(feature = "controller", test))]
            has_provisional: AtomicBool::new(false),
            #[cfg(any(feature = "controller", test))]
            provisional: ArcSwap::from_pointee(ProvisionalPrefills::default()),
        }
    }
}

impl Credits {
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

    /// Extend `rank`'s committed active prefill window by `raw_duration_micros` from `at_micros`.
    /// Creates the rank's entry only if `present` returns true.
    #[cfg(test)]
    #[inline]
    pub(crate) fn book_prefill(
        &self,
        rank: RankKey,
        at_micros: u64,
        raw_duration_micros: u64,
        ttl_micros: u64,
        present: impl FnOnce() -> bool,
    ) {
        if at_micros == 0 || raw_duration_micros == 0 {
            return;
        }
        if let Some(since) = self.tally.load().get(&rank) {
            since.book_prefill(at_micros, raw_duration_micros, ttl_micros);
            return;
        }
        if !present() {
            return;
        }
        if let Some(since) = self.entry(rank) {
            since.book_prefill(at_micros, raw_duration_micros, ttl_micros);
        }
    }

    /// Record a provisional prefill window for controller lease `lease_id` on `rank`.
    /// Retired without disturbing other sends when the lease dispatches, redirects, or is
    /// abandoned ([`Self::retire_prefill`]).
    #[cfg(any(feature = "controller", test))]
    #[inline]
    pub(crate) fn reserve_prefill(
        &self,
        rank: RankKey,
        lease_id: u64,
        at_micros: u64,
        raw_duration_micros: u64,
        ttl_micros: u64,
        present: impl FnOnce() -> bool,
    ) {
        if at_micros == 0 || raw_duration_micros == 0 || ttl_micros == 0 {
            return;
        }
        let row = if let Some(since) = self.tally.load().get(&rank) {
            Arc::clone(since)
        } else if present() {
            let Some(since) = self.entry(rank) else {
                return;
            };
            since
        } else {
            return;
        };
        if !self.has_provisional.load(Ordering::Relaxed) {
            self.has_provisional.store(true, Ordering::Relaxed);
        }
        self.provisional.load().reserve(
            rank,
            lease_id,
            at_micros,
            raw_duration_micros,
            ttl_micros,
            &row,
        );
    }

    /// Retire the provisional prefill reservation for controller lease `lease_id` on `rank`.
    /// Single relaxed load when no provisional reservations exist on this tally.
    #[cfg(any(feature = "controller", test))]
    #[inline]
    pub(crate) fn retire_prefill(&self, rank: RankKey, lease_id: u64, ttl_micros: u64) {
        if !self.has_provisional.load(Ordering::Relaxed) {
            return;
        }
        self.provisional
            .load()
            .retire(rank, lease_id, ttl_micros, &self.tally);
    }

    /// The entry of `rank`, entered where the tally did not know the rank.
    /// `None` where a membership change took the rank away meanwhile. A
    /// rank of a worker a change named stands behind its note or the floor
    /// ([`Dropped::behind`]): the end of a send decided at or before that
    /// instant takes nothing here.
    pub(super) fn entry(&self, rank: RankKey) -> Option<Arc<RankCredit>> {
        if let Some(since) = self.tally.load().get(&rank) {
            return Some(Arc::clone(since));
        }
        // The note is read and the row laid under the notes' lock, which
        // `forget` holds from a row's removal to its note: a row laid between
        // those two would stand behind the note before.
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
        drop(dropped);
        self.tally.load().get(&rank).map(Arc::clone)
    }

    /// The tally without the ranks `gone` names: the table laid anew only where
    /// a rank goes. Each removed rank's worker is noted no earlier than either
    /// its row's [`RankCredit::dropped_at`] or the change's instant, `now()`.
    /// A row that stands for the worker again counts its ended sends behind
    /// the note ([`Self::entry`]): the end of a send the removed row took, or
    /// of one no row took while the worker was away, takes nothing of it.
    /// One send lands on the note's wrong side: one decided ahead of the
    /// change and sent after the removal (a leave and return, a resize)
    /// counts on the new row, and its end takes nothing there.
    /// With no clock the note may predate the change, so the end of a send
    /// decided between them can count on the new row.
    ///
    /// # Invariants
    /// - `named` is noted no earlier than `now()` even with no row,
    ///   unless `now()` reads zero (a host with no clock).
    /// - With a clock `now()` is read after removal: a dispatch that found the row first may record
    ///   past its `dropped_at`, but was leased by that read: its end takes nothing of the next row.
    /// - The notes' lock is held from the removal to the last note, and [`Self::entry`]
    ///   lays rows under it: no replacement row stands between a removal and its note.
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
        #[cfg(any(feature = "controller", test))]
        if self.has_provisional.load(Ordering::Relaxed) {
            self.provisional.load().forget(&gone);
        }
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
    /// ([`Self::copy_fullest_under`]). So a worker that a membership change
    /// noted ahead of the take-over stands behind its note here too, and
    /// the end of a send decided at or before that note takes nothing of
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
        #[cfg(any(feature = "controller", test))]
        {
            self.provisional.store(standing.provisional.load_full());
            if standing.has_provisional.load(Ordering::Relaxed) {
                self.has_provisional.store(true, Ordering::Relaxed);
            }
        }
        self.tally.store(standing.tally.load_full());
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

    /// Replaces this tally's rows with a copy of the `standing` tallies': their
    /// notes taken first beside its own ([`Self::take_notes`]), then of each rank
    /// the row whose read counts the most ([`Self::longest_read`]). That row can
    /// lack a dispatch another row of the rank holds: one an earlier copy missed,
    /// one a row let go when its folds took no more ([`RankCredit::settle_held`]),
    /// or one it let go that another row, read through other instants, keeps. Rows
    /// are read one row's lanes at a time and compared by their reads, so a release
    /// that crosses the copy takes no dispatch between the choice and the read;
    /// a dispatch told between two reads is in the copy only where the longest
    /// read holds it. The folds enter first, then each lane's dispatches enter
    /// the same lane at their instants and sizes ([`RankCredit::hold_lane`]),
    /// so what lands later folds in the copy as in the row read. No row is shared.
    #[cfg(test)]
    pub(crate) fn copy_fullest<'a>(&self, standing: impl Iterator<Item = &'a Self>) {
        self.copy_fullest_under(u64::MAX, standing);
    }

    pub(crate) fn copy_fullest_under<'a>(
        &self,
        dst_ttl_micros: u64,
        standing: impl Iterator<Item = &'a Self>,
    ) {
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
                let rows: Vec<&RankCredit> = std::iter::once(since)
                    .chain(later.filter_map(|tally| tally.get(rank)))
                    .map(Arc::as_ref)
                    .collect();
                let helds: Vec<HeldSends> = rows.into_iter().map(|row| row.held_sends()).collect();
                let longest_idx = Self::longest_read_index(&helds);
                let copy = RankCredit::default();
                // The ended sends of the row read go with its sends.
                if let Some(longest) = helds.get(longest_idx) {
                    copy.hold(longest);
                }
                for (idx, held) in helds.iter().enumerate() {
                    copy.restore_prefill_from(held, dst_ttl_micros, idx != longest_idx);
                }
                next.insert(*rank, Arc::new(copy));
            }
        }
        let next = Arc::new(next);
        #[cfg(any(feature = "controller", test))]
        {
            let fresh = Arc::new(ProvisionalPrefills::default());
            let mut any = false;
            for credits in &standing {
                if credits.has_provisional.load(Ordering::Relaxed)
                    && credits
                        .provisional
                        .load()
                        .copy_into(&fresh, dst_ttl_micros, &next)
                {
                    any = true;
                }
            }
            self.provisional.store(fresh);
            self.has_provisional.store(any, Ordering::Relaxed);
        }
        self.tally.store(next);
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
    #[cfg(all(feature = "in-process", test))]
    pub(crate) fn copy_told(&self, copy: &Self, generation: u64) {
        self.copy_told_under(copy, generation, u64::MAX);
    }

    #[cfg(feature = "in-process")]
    pub(crate) fn copy_told_under(&self, copy: &Self, generation: u64, dst_ttl_micros: u64) {
        copy.take_notes(std::iter::once(self));
        let _notes = self.dropped.lock();
        let held = self.tally.load_full();
        let mut laid = RankTable::default();
        for (rank, _) in held.iter() {
            laid.insert(*rank, Arc::new(RankCredit::default()));
        }
        let laid = Arc::new(laid);
        copy.tally.store(Arc::clone(&laid));
        // Set the tally's mark under the notes' lock before the copy reads
        // its first row. A send or end that sees zero under a lane lock
        // skips the row's mark, so the copy must still read that row.
        self.copied.store(generation, Ordering::Relaxed);
        for (rank, row) in held.iter() {
            if let Some(copy) = laid.get(rank) {
                row.copy_marked(generation, dst_ttl_micros, copy);
            }
        }
        #[cfg(any(feature = "controller", test))]
        {
            let fresh = Arc::new(ProvisionalPrefills::default());
            let any = self.has_provisional.load(Ordering::Relaxed)
                && self
                    .provisional
                    .load()
                    .copy_into(&fresh, dst_ttl_micros, &laid);
            copy.provisional.store(fresh);
            copy.has_provisional.store(any, Ordering::Relaxed);
        }
    }

    /// The row a word handed on lands on ([`Self::copy_told_under`]): the
    /// row of `rank`, entered where the tally does not know the rank
    /// and its row is `listed`, by the test the send's own dispatch
    /// asks. An end says no and enters nothing.
    #[cfg(feature = "in-process")]
    pub(crate) fn row_told(&self, rank: RankKey, listed: bool) -> Option<Arc<RankCredit>> {
        let known = self.tally.load().get(&rank).cloned();
        known.or_else(|| listed.then(|| self.entry(rank)).flatten())
    }

    /// Records on `row`, a row of this tally, a send that a document with
    /// a load limit counts ([`RankCredit::record_told_with_prefill`]): the row reads
    /// this tally's mark, and the row's own mark comes back. Built into
    /// each caller, as the row's record is.
    #[cfg(feature = "in-process")]
    #[inline(always)]
    pub(in crate::tracking) fn record_told(
        &self,
        row: &RankCredit,
        at_micros: u64,
        size: SendSize,
        prefill: Option<(u64, u64, u64)>,
        ended: impl FnOnce() -> bool,
    ) -> u64 {
        row.record_told_with_prefill(at_micros, size, prefill, ended, &self.copied)
    }

    /// [`Self::record_told`] of a send that is not born ended, which the
    /// row records out of line ([`RankCredit::record_marked_with_prefill`]).
    #[cfg(feature = "in-process")]
    #[inline(always)]
    pub(in crate::tracking) fn record_marked(
        &self,
        row: &RankCredit,
        at_micros: u64,
        size: SendSize,
        prefill: Option<(u64, u64, u64)>,
    ) -> u64 {
        row.record_marked_with_prefill(at_micros, size, prefill, &self.copied)
    }

    /// One send of `row`, a row of this tally, ended
    /// ([`RankCredit::send_ended`]): the row reads this tally's mark, and
    /// the row's own mark comes back. Built into each caller.
    #[cfg(feature = "in-process")]
    #[inline(always)]
    pub(in crate::tracking) fn send_ended(
        &self,
        row: &RankCredit,
        tokens: u32,
        sent_micros: u64,
        takes: impl FnOnce() -> bool,
    ) -> u64 {
        row.send_ended(tokens, sent_micros, takes, &self.copied)
    }

    /// Whether no count took a copy of this tally that is told its later
    /// words ([`Self::copy_told_under`]): the tally's mark stands at zero.
    #[cfg(feature = "in-process")]
    #[inline(always)]
    pub(in crate::tracking) fn unmarked(&self) -> bool {
        self.copied.load(Ordering::Relaxed) == 0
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
    pub(super) fn longest_read_index(reads: &[HeldSends]) -> usize {
        let counted = |(folds, lanes, _, _): &HeldSends| {
            let singles: usize = lanes.iter().map(Vec::len).sum();
            folds.sends() as usize + singles
        };
        let since = |(_, _, [(_, since), _], _): &HeldSends| *since;
        let mut best = 0usize;
        for (idx, read) in reads.iter().enumerate().skip(1) {
            let (most, more) = (counted(&reads[best]), counted(read));
            let later = more == 0 && most == 0 && since(read) > since(&reads[best]);
            if more > most || later {
                best = idx;
            }
        }
        best
    }

    #[cfg(test)]
    pub(crate) fn provisional_key_count_for_test(&self) -> usize {
        self.provisional
            .load()
            .shards
            .iter()
            .map(|shard| shard.lock().len())
            .sum()
    }

    #[cfg(test)]
    pub(super) fn longest_read(reads: impl Iterator<Item = HeldSends>) -> HeldSends {
        let reads: Vec<HeldSends> = reads.collect();
        let best = Self::longest_read_index(&reads);
        reads.into_iter().nth(best).unwrap_or_default()
    }

    /// Credits the rank a dispatch landed on and always returns it. `credit` gets
    /// the rank's entry, the dispatch's instant and its size ([`SendSize::of`]:
    /// the lease's tokens, else its text's bytes over four as an estimate), and records
    /// it ([`RankCredit::record`]). A profile's count and a hand-built `least-load`'s
    /// record the size as it is unless the profile credits the remainder of a stated size.
    /// Both keep an estimate marked as one for each reader to price. For an unstated size,
    /// `resident-work` records its mean in a tally of its own, as a credit of no tokens
    /// could read the worker as free until its next report. A rank the tally does not know
    /// is entered only where `present` says its row still stands, so a late dispatch enters
    /// no rank behind a removal `present` sees. A known rank takes the dispatch unasked:
    /// a removal forgets the worker's entries, and a join of the id forgets what entered
    /// under it since. Inlined: out of line it cost 15 instructions a dispatch (Callgrind).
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
        // The decode side of a pair target is the pair's decode rank. The
        // credit dates from the dispatch, so a report sampled while a queue
        // held the decision does not release it.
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
    /// read on it behind the removal, and when it is nonzero the worker a
    /// leave or a join names is noted no earlier than it ([`Self::forget`]).
    pub(crate) fn membership_at(&self, change: &Membership<'_>, now: &dyn Fn() -> u64) {
        match change {
            // Every rank goes, a resized worker's too: a vanished rank's credit
            // would never release, a kept rank's next report is one interval
            // away. Rare, so a walk over the tally beats an index per worker.
            Membership::Removed(id)
            | Membership::Replaced { old: id, .. }
            | Membership::Resized(id) => {
                self.forget(|(worker, _)| worker == id, Some(*id), now);
            }
            // Drops what late dispatches entered under the id after its
            // removal; a send to the joining worker told ahead of this word
            // goes too, as an id alone does not tell the two apart.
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

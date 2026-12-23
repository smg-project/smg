#[cfg(feature = "in-process")]
use std::sync::atomic::{AtomicU64, Ordering};
use std::{collections::VecDeque, sync::Arc};

use arc_swap::ArcSwap;
use parking_lot::{Mutex, MutexGuard};

use super::{table::RankTable, HeldSends, RankCredit, RankKey, SendSize};
#[cfg(feature = "in-process")]
use crate::engine::decision::Share;
use crate::{
    engine::{decision::Target, view::WorkerId},
    tracking::lease::{Lease, Membership, Side},
};

pub(super) const DROPPED_KEPT: usize = 1_024;

/// A worker whose note left stands behind `floor`; a worker no change named stands behind it too,
/// which assumes no send to it was decided so early.
#[derive(Debug, Default)]
pub(super) struct Dropped {
    pub(super) notes: VecDeque<(WorkerId, u64)>,
    pub(super) floor: u64,
}

impl Dropped {
    pub(super) fn behind(&self, worker: WorkerId) -> u64 {
        let noted = self.notes.iter().rev().find(|(noted, _)| *noted == worker);
        noted.map_or(self.floor, |&(_, since)| since)
    }
}

#[cfg(feature = "in-process")]
#[derive(Clone, Copy, Debug)]
pub(crate) struct RankSend {
    pub(in crate::tracking) rank: (WorkerId, u16),
    pub(in crate::tracking) at_micros: u64,
    pub(in crate::tracking) size: SendSize,
    pub(in crate::tracking) share: Share,
}

#[cfg(feature = "in-process")]
impl RankSend {
    pub(crate) const fn counted(&self) -> ((WorkerId, u16), u32) {
        (self.rank, self.size.0 & SendSize::MOST)
    }

    pub(crate) fn held(&self) -> u32 {
        self.share.held_of(self.size.read())
    }
}

#[cfg(feature = "in-process")]
static NEXT_CREDITS_ID: AtomicU64 = AtomicU64::new(1);

#[derive(Debug)]
pub(crate) struct Credits {
    pub(crate) tally: ArcSwap<RankTable>,
    pub(super) dropped: Mutex<Dropped>,
    /// Zero where no engine's copy gets this tally's later words.
    #[cfg(feature = "in-process")]
    pub(super) copied: AtomicU64,
    #[cfg(feature = "in-process")]
    id: u64,
}

impl Default for Credits {
    fn default() -> Self {
        Self {
            tally: ArcSwap::from_pointee(RankTable::default()),
            dropped: Mutex::default(),
            #[cfg(feature = "in-process")]
            copied: AtomicU64::new(0),
            #[cfg(feature = "in-process")]
            id: NEXT_CREDITS_ID.fetch_add(1, Ordering::Relaxed),
        }
    }
}

impl Credits {
    #[cfg(feature = "in-process")]
    #[inline(always)]
    pub(crate) fn id(&self) -> u64 {
        self.id
    }
    pub(crate) fn held(&self, worker: WorkerId) -> usize {
        self.tally
            .load()
            .iter()
            .filter(|((id, _), _)| *id == worker)
            .map(|(_, since)| since.sends())
            .sum()
    }

    pub(crate) fn held_at(&self, worker: WorkerId, dp_rank: u16) -> usize {
        self.tally
            .load()
            .get(&(worker, dp_rank))
            .map_or(0, |since| since.sends())
    }

    /// Returns the row standing under `dropped` (never a post-unlock replacement row).
    pub(super) fn entry(&self, rank: RankKey) -> Option<Arc<RankCredit>> {
        if let Some(since) = self.tally.load().get(&rank) {
            return Some(Arc::clone(since));
        }
        // The note is read and the row laid under the notes' lock, which `forget` holds from a
        // row's removal to its note; a row laid between would stand behind the old note.
        let dropped = self.dropped.lock();
        self.insert_under(dropped, rank)
    }

    fn insert_under(
        &self,
        dropped: MutexGuard<'_, Dropped>,
        rank: RankKey,
    ) -> Option<Arc<RankCredit>> {
        let since = dropped.behind(rank.0);
        self.tally.rcu(|tally| {
            if tally.contains_key(&rank) {
                return Arc::clone(tally);
            }
            let mut next = RankTable::clone(tally);
            let row = RankCredit::behind(since);
            #[cfg(feature = "in-process")]
            row.copied()
                .store(self.copied.load(Ordering::Relaxed), Ordering::Relaxed);
            next.insert(rank, Arc::new(row));
            Arc::new(next)
        });
        let snapshot = self.tally.load();
        drop(dropped);
        #[cfg(test)]
        super::tests::pause_after_insert_unlock();
        snapshot.get(&rank).map(Arc::clone)
    }

    /// The notes' lock is held from the removal to the last note, and `now()` is read after the
    /// removal, so no replacement row stands between a removal and its note.
    pub(super) fn forget(
        &self,
        gone: impl Fn(&RankKey) -> bool,
        named: Option<WorkerId>,
        now: &dyn Fn() -> u64,
    ) {
        let mut dropped = self.dropped.lock();
        let stood = self.tally.rcu(|tally| {
            if !tally.keys().any(&gone) {
                return Arc::clone(tally);
            }
            Arc::new(tally.retained(|rank, _| !gone(rank)))
        });
        let at_micros = now();
        for (rank, row) in stood.iter().filter(|(rank, _)| gone(rank)) {
            Self::note(&mut dropped, rank.0, row.dropped_at().max(at_micros));
        }
        if let Some(worker) = named.filter(|_| at_micros != 0) {
            Self::note(&mut dropped, worker, at_micros);
        }
    }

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

    /// One list's lock is held at a time.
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

    pub(in crate::tracking) fn succeed(&self, standing: &Self) {
        self.take_notes(std::iter::once(standing));
        self.tally.store(standing.tally.load_full());
    }

    #[cfg(feature = "in-process")]
    pub(crate) fn end_held(&self) {
        let _notes = self.dropped.lock();
        for (_, row) in self.tally.load().iter() {
            row.end_held();
        }
    }

    #[cfg(not(feature = "in-process"))]
    pub(crate) fn copy_fullest<'a>(&self, standing: impl Iterator<Item = &'a Self>) {
        let standing: Vec<&Self> = standing.collect();
        self.take_notes(standing.iter().copied());
        let tallies: Vec<_> = standing
            .iter()
            .map(|credits| credits.tally.load_full())
            .collect();
        let mut next = RankTable::default();
        for (at, tally) in tallies.iter().enumerate() {
            for (rank, since) in tally.iter() {
                if tallies[..at].iter().any(|read| read.contains_key(rank)) {
                    continue;
                }
                let later = tallies[at + 1..].iter();
                let rows = std::iter::once(since).chain(later.filter_map(|tally| tally.get(rank)));
                let copy = RankCredit::default();
                copy.hold(&Self::longest_read(rows.map(|row| row.held_sends())));
                next.insert(*rank, Arc::new(copy));
            }
        }
        self.tally.store(Arc::new(next));
    }

    #[cfg(all(test, feature = "in-process"))]
    pub(crate) fn copy_fullest<'a>(&self, standing: impl Iterator<Item = &'a Self>) {
        let _ = self.copy_fullest_tracked(standing);
    }

    #[cfg(feature = "in-process")]
    pub(crate) fn copy_fullest_tracked<'a>(
        &self,
        standing: impl Iterator<Item = &'a Self>,
    ) -> Vec<(RankKey, usize, (u64, u64))> {
        let standing: Vec<&Self> = standing.collect();
        self.take_notes(standing.iter().copied());
        let tallies: Vec<_> = standing
            .iter()
            .map(|credits| credits.tally.load_full())
            .collect();
        let mut next = RankTable::default();
        let mut winners = Vec::new();
        for (at, tally) in tallies.iter().enumerate() {
            for (rank, since) in tally.iter() {
                if tallies[..at].iter().any(|read| read.contains_key(rank)) {
                    continue;
                }
                let later = tallies[at + 1..]
                    .iter()
                    .enumerate()
                    .filter_map(|(offset, tally)| Some((at + 1 + offset, tally.get(rank)?)));
                let mut best = (at, since.held_sends_with_seq());
                for (idx, row) in later {
                    let read = row.held_sends_with_seq();
                    if Self::is_longer(&read.0, &best.1 .0) {
                        best = (idx, read);
                    }
                }
                let copy = RankCredit::default();
                copy.hold(&best.1 .0);
                next.insert(*rank, Arc::new(copy));
                winners.push((*rank, best.0, best.1 .1));
            }
        }
        self.tally.store(Arc::new(next));
        winners
    }

    #[cfg(feature = "in-process")]
    pub(crate) fn copy_told(&self, copy: &Self, generation: u64) -> Vec<(RankKey, (u64, u64))> {
        copy.take_notes(std::iter::once(self));
        let _notes = self.dropped.lock();
        let held = self.tally.load_full();
        let mut laid = RankTable::default();
        for (rank, _) in held.iter() {
            laid.insert(*rank, Arc::new(RankCredit::default()));
        }
        let laid = Arc::new(laid);
        copy.tally.store(Arc::clone(&laid));
        // Set the tally's mark under the notes' lock before the copy reads its first row: a send or
        // end that sees zero under a lane lock skips the row's mark.
        self.copied.store(generation, Ordering::Relaxed);
        let mut copied = Vec::new();
        for (rank, row) in held.iter() {
            if let Some(copy) = laid.get(rank) {
                copied.push((*rank, row.copy_marked(generation, copy)));
            }
        }
        copied
    }

    #[cfg(feature = "in-process")]
    pub(crate) fn row_told(&self, rank: RankKey, listed: bool) -> Option<Arc<RankCredit>> {
        let known = self.tally.load().get(&rank).cloned();
        known.or_else(|| listed.then(|| self.entry(rank)).flatten())
    }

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

    #[cfg(feature = "in-process")]
    #[inline(always)]
    pub(in crate::tracking) fn record_told_seq(
        &self,
        row: &RankCredit,
        at_micros: u64,
        size: SendSize,
        ended: impl FnOnce() -> bool,
    ) -> (u64, u64) {
        row.record_told_seq(at_micros, size, ended, &self.copied)
    }

    #[cfg(feature = "in-process")]
    #[inline(always)]
    pub(in crate::tracking) fn record_marked_seq(
        &self,
        row: &RankCredit,
        at_micros: u64,
        size: SendSize,
    ) -> (u64, u64) {
        row.record_marked_seq(at_micros, size, &self.copied)
    }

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

    #[cfg(feature = "in-process")]
    #[inline(always)]
    pub(in crate::tracking) fn unmarked(&self) -> bool {
        self.copied.load(Ordering::Relaxed) == 0
    }

    fn is_longer(read: &HeldSends, longest: &HeldSends) -> bool {
        let counted = |(folds, lanes, _): &HeldSends| {
            let singles: usize = lanes.iter().map(Vec::len).sum();
            folds.sends() as usize + singles
        };
        let since = |(_, _, [(_, since), _]): &HeldSends| *since;
        let (most, more) = (counted(longest), counted(read));
        more > most || (more == 0 && most == 0 && since(read) > since(longest))
    }

    #[cfg(any(test, not(feature = "in-process")))]
    pub(super) fn longest_read(reads: impl Iterator<Item = HeldSends>) -> HeldSends {
        reads
            .reduce(|longest, read| {
                if Self::is_longer(&read, &longest) {
                    read
                } else {
                    longest
                }
            })
            .unwrap_or_default()
    }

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
        // The credit dates from the dispatch, so a report sampled while a queue held the decision
        // does not release it.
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

    #[cfg(feature = "in-process")]
    pub(crate) fn sent(
        &self,
        sent: RankSend,
        present: impl FnOnce() -> bool,
        credit: impl FnOnce(&RankCredit, u64, SendSize),
    ) {
        self.credit_rank(sent.rank, sent.at_micros, || sent.size, present, credit);
    }

    #[inline(always)]
    pub(super) fn credit_rank(
        &self,
        rank: RankKey,
        at_micros: u64,
        size: impl FnOnce() -> SendSize,
        present: impl FnOnce() -> bool,
        credit: impl FnOnce(&RankCredit, u64, SendSize),
    ) {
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

    pub(crate) fn membership(&self, change: &Membership<'_>) {
        self.membership_at(change, &|| 0);
    }

    pub(crate) fn membership_at(&self, change: &Membership<'_>, now: &dyn Fn() -> u64) {
        match change {
            // Every rank goes, a resized worker's too: a vanished rank's credit would never
            // release.
            Membership::Removed(id)
            | Membership::Replaced { old: id, .. }
            | Membership::Resized(id) => {
                self.forget(|(worker, _)| worker == id, Some(*id), now);
            }
            // A send to the joining worker told ahead of this word goes too, as an id alone does
            // not tell it from a late dispatch.
            Membership::Added(id) => {
                self.forget(|(worker, _)| worker == id, Some(*id), now);
            }
            // A snapshot stands for removals that may never have arrived: only its ids keep a
            // tally.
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

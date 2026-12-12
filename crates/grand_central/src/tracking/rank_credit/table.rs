//! The table that finds a rank's credit: `RankTable`, and its slots as a
//! decision's row loop takes them.

use std::{hash::BuildHasher, sync::Arc};

use rustc_hash::FxBuildHasher;

use super::{RankCredit, RankKey};

/// A slot of a [`RankTable`]: a rank beside its entry, or free.
type RankSlot = Option<(RankKey, Arc<RankCredit>)>;

/// A tally's entries by rank, as a decision's row loop reads them. Each slot
/// holds a rank beside its entry: a read starts at the slot the pair's hash
/// names and walks to the rank or to a free slot, where a general map's
/// probe of a group of slots cost a least-load decision about 3 % at 72
/// rows. At most half of the slots are held, so a walk ends.
#[derive(Clone, Debug, Default)]
pub(crate) struct RankTable {
    /// A power of two of slots, or none.
    slots: Box<[RankSlot]>,
    held: usize,
}

/// A [`RankTable`]'s slots, taken once ahead of a decision's row loop. The
/// loop finds each row's entry among them and loads the table's own words
/// at no row. A read through the table loads them anew at every row: the
/// loop calls a release, which may write memory for all the compiler knows.
#[derive(Clone, Copy)]
pub(crate) struct RankRows<'a> {
    slots: &'a [RankSlot],
}

impl<'a> RankRows<'a> {
    #[inline(always)]
    pub(crate) fn get(&self, rank: &RankKey) -> Option<&'a Arc<RankCredit>> {
        // A count nothing was sent under answers before it hashes.
        if self.slots.is_empty() {
            return None;
        }
        let mask = self.slots.len() - 1;
        let mut at = RankTable::start(rank) & mask;
        loop {
            match self.slots.get(at)? {
                Some((held, since)) if held == rank => return Some(since),
                Some(_) => at = (at + 1) & mask,
                None => return None,
            }
        }
    }
}

impl RankTable {
    /// The slot a walk for `rank` starts at, before the table's mask: the
    /// hash a map takes of the pair, so ids a program states in a pattern
    /// start apart.
    #[inline(always)]
    pub(super) fn start(rank: &RankKey) -> usize {
        FxBuildHasher.hash_one(rank) as usize
    }

    #[inline(always)]
    pub(crate) fn get(&self, rank: &RankKey) -> Option<&Arc<RankCredit>> {
        self.rows().get(rank)
    }

    /// The table's slots as a row loop takes them, once ahead of its rows.
    #[inline(always)]
    pub(crate) fn rows(&self) -> RankRows<'_> {
        RankRows { slots: &self.slots }
    }

    pub(crate) fn contains_key(&self, rank: &RankKey) -> bool {
        self.get(rank).is_some()
    }

    #[inline(always)]
    pub(crate) fn is_empty(&self) -> bool {
        self.held == 0
    }

    pub(crate) fn iter(&self) -> impl Iterator<Item = &(RankKey, Arc<RankCredit>)> {
        self.slots.iter().flatten()
    }

    pub(crate) fn keys(&self) -> impl Iterator<Item = &RankKey> {
        self.iter().map(|(rank, _)| rank)
    }

    /// Enters `since` under `rank`, which the table does not hold.
    pub(super) fn insert(&mut self, rank: RankKey, since: Arc<RankCredit>) {
        if (self.held + 1) * 2 > self.slots.len() {
            let entries = std::mem::take(&mut self.slots);
            self.slots = vec![None; (entries.len() * 2).max(4)].into();
            self.held = 0;
            for (rank, since) in entries.into_vec().into_iter().flatten() {
                self.insert(rank, since);
            }
        }
        let mask = self.slots.len() - 1;
        let mut at = Self::start(&rank) & mask;
        while self.slots[at].is_some() {
            at = (at + 1) & mask;
        }
        self.slots[at] = Some((rank, since));
        self.held += 1;
    }

    /// The table of the entries `stays` keeps, laid anew in as many slots,
    /// and in none where no entry stays: a walk stops at a free slot, so
    /// none is freed in place.
    pub(super) fn retained(
        &self,
        mut stays: impl FnMut(&RankKey, &Arc<RankCredit>) -> bool,
    ) -> Self {
        let mut next = Self {
            slots: vec![None; self.slots.len()].into(),
            held: 0,
        };
        for (rank, since) in self.iter() {
            if stays(rank, since) {
                next.insert(*rank, Arc::clone(since));
            }
        }
        if next.held == 0 {
            next.slots = Box::default();
        }
        next
    }
}

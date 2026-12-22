use std::{hash::BuildHasher, sync::Arc};

use rustc_hash::FxBuildHasher;

use super::{RankCredit, RankKey};

type RankSlot = Option<(RankKey, Arc<RankCredit>)>;

/// At most half of the slots are held, so a walk to the rank or a free slot ends.
#[derive(Clone, Debug, Default)]
pub(crate) struct RankTable {
    /// A power of two of slots, or none.
    slots: Box<[RankSlot]>,
    held: usize,
}

/// Taken once ahead of a decision's row loop: a read through the table reloads its words at every
/// row, since the loop calls a release the compiler assumes may write memory.
#[derive(Clone, Copy)]
pub(crate) struct RankRows<'a> {
    slots: &'a [RankSlot],
}

impl<'a> RankRows<'a> {
    #[inline(always)]
    pub(crate) fn is_empty(&self) -> bool {
        self.slots.is_empty()
    }

    #[inline(always)]
    pub(crate) fn get(&self, rank: &RankKey) -> Option<&'a Arc<RankCredit>> {
        if self.slots.is_empty() {
            return None;
        }
        self.get_non_empty(rank)
    }

    #[inline(always)]
    pub(crate) fn get_non_empty(&self, rank: &RankKey) -> Option<&'a Arc<RankCredit>> {
        debug_assert!(!self.slots.is_empty());
        let mask = self.slots.len().wrapping_sub(1);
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
    #[inline(always)]
    pub(super) fn start(rank: &RankKey) -> usize {
        FxBuildHasher.hash_one(rank) as usize
    }

    #[inline(always)]
    pub(crate) fn get(&self, rank: &RankKey) -> Option<&Arc<RankCredit>> {
        self.rows().get(rank)
    }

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

    /// A walk stops at a free slot, so no slot is freed in place; the table is laid anew.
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

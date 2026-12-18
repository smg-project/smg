//! The table's layout, and what only a shard of it shows: the tests and
//! the other tests' readings that must see a shard.

use std::{
    mem::{size_of, size_of_val},
    ptr,
};

use super::{
    super::{Told, PLAIN},
    *,
};

impl<const N: usize> Tenants<N> {
    /// The capacity of each shard's map.
    pub(in crate::engine::framework::limits) fn capacities(
        &self,
    ) -> impl Iterator<Item = usize> + '_ {
        self.shards
            .iter()
            .map(|shard| shard.0.lock().counters.capacity())
    }

    /// Uncounted passes past the bound in `tenant`'s shard.
    pub(in crate::engine::framework::limits) fn uncounted_beside(&self, tenant: u64) -> u64 {
        self.shard(tenant).0.lock().past_bound
    }

    /// Counts one pass past the bound in `tenant`'s shard.
    pub(in crate::engine::framework::limits) fn pass_uncounted_beside(&self, tenant: u64) {
        self.shard(tenant).0.lock().past_bound = 1;
    }

    /// What `tenant`'s counter has spent, read without a refill.
    pub(in crate::engine::framework::limits) fn spent(&self, tenant: u64) -> Option<[f64; N]> {
        let shard = self.shard(tenant).0.lock();
        shard.counters.get(&tenant).map(|counter| counter.spent)
    }

    /// The tokens told in `tenant`'s shard.
    pub(in crate::engine::framework::limits) fn told_beside(&self, tenant: u64) -> Told {
        self.shard(tenant).0.lock().told
    }

    /// Where a shard's pass count ends, in bytes from the shard's start.
    pub(in crate::engine::framework::limits) fn pass_count_ends() -> usize {
        let shard = Shard::<N>::default();
        let counted = shard.0.lock();
        let passed = &counted.judged.passed;
        ptr::from_ref(passed) as usize - ptr::from_ref(&shard) as usize + size_of_val(passed)
    }
}

/// The readings of the save and take-over tests, which run only under `controller`.
#[cfg(feature = "controller")]
impl<const N: usize> Tenants<N> {
    /// The places the table's counters hold.
    pub(in crate::engine::framework::limits) fn places(&self) -> usize {
        self.held.load(Relaxed)
    }

    /// Holds the lock of the shard at `index` until the value is dropped.
    pub(in crate::engine::framework::limits) fn hold_shard(&self, index: usize) -> impl Sized + '_ {
        self.shards[index].0.lock()
    }

    pub(in crate::engine::framework::limits) fn shard_is_empty(&self, index: usize) -> bool {
        self.shards[index].0.lock().counters.is_empty()
    }

    pub(in crate::engine::framework::limits) fn shard_is_locked(&self, index: usize) -> bool {
        self.shards[index].0.is_locked()
    }
}

/// The three unused per-kind sums fit in the plain shard's cache line.
#[test]
fn a_slot_by_kind_takes_sixty_four_bytes_and_one_with_no_kind_thirty_two() {
    assert_eq!(size_of::<Counter<EVERY>>(), 56);
    assert_eq!(size_of::<(u64, Counter<EVERY>)>(), 64);
    assert_eq!(size_of::<(u64, Counter<PLAIN>)>(), 32);
    assert_eq!(size_of::<Shard<PLAIN>>(), 128);
    assert_eq!(size_of::<Shard<EVERY>>(), 256);
}

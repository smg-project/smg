use std::{
    mem::{size_of, size_of_val},
    ptr,
};

use super::{
    super::{Told, PLAIN},
    *,
};

impl<const N: usize> Tenants<N> {
    pub(in crate::engine::framework::limits) fn capacities(
        &self,
    ) -> impl Iterator<Item = usize> + '_ {
        self.shards
            .iter()
            .map(|shard| shard.0.lock().counters.capacity())
    }

    pub(in crate::engine::framework::limits) fn uncounted_beside(&self, tenant: u64) -> u64 {
        u64::from(self.shard(tenant).0.lock().past_bound)
    }

    pub(in crate::engine::framework::limits) fn pass_uncounted_beside(&self, tenant: u64) {
        self.shard(tenant).0.lock().past_bound = true;
    }

    pub(in crate::engine::framework::limits) fn spent(&self, tenant: u64) -> Option<[f64; N]> {
        if tenant == 0 {
            return Some(self.fallbacks[0].lock().0.spent);
        }
        let shard = self.shard(tenant).0.lock();
        shard.counters.get(&tenant).map(|counter| counter.spent)
    }

    pub(in crate::engine::framework::limits) fn past_bound_spent(&self) -> [f64; N] {
        self.fallbacks[1].lock().0.spent
    }

    pub(in crate::engine::framework::limits) fn told_beside(&self, tenant: u64) -> Told {
        self.shard(tenant).0.lock().told
    }

    pub(in crate::engine::framework::limits) fn pass_count_ends() -> usize {
        let shard = Shard::<N>::default();
        let counted = shard.0.lock();
        let passed = &counted.judged.passed;
        ptr::from_ref(passed) as usize - ptr::from_ref(&shard) as usize + size_of_val(passed)
    }
}

#[cfg(feature = "controller")]
impl<const N: usize> Tenants<N> {
    pub(in crate::engine::framework::limits) fn places(&self) -> usize {
        self.held.load(Relaxed)
    }

    pub(in crate::engine::framework::limits) fn hold_shard(&self, index: usize) -> impl Sized + '_ {
        self.shards[index].0.lock()
    }

    pub(in crate::engine::framework::limits) fn shard_is_empty(&self, index: usize) -> bool {
        self.shards[index].0.lock().counters.is_empty()
    }

    pub(in crate::engine::framework::limits) fn shard_is_locked(&self, index: usize) -> bool {
        self.shards[index].0.is_locked()
    }

    pub(in crate::engine::framework::limits) fn dirty_is_empty(&self, index: usize) -> bool {
        self.shards[index]
            .0
            .lock()
            .dirty
            .as_deref()
            .is_some_and(Vec::is_empty)
    }

    pub(in crate::engine::framework::limits) fn dirty_is_reset(&self) -> bool {
        self.shards[0].0.lock().dirty.is_none()
    }

    pub(in crate::engine::framework::limits) fn set_over_bound(&self, key: u64, at: Option<u64>) {
        let mut shard = self.shard(key).0.lock();
        if let Some(refilled_at) = at {
            assert!(
                shard
                    .counters
                    .insert(
                        key,
                        Counter {
                            spent: [1.0; N],
                            refilled_at,
                        },
                    )
                    .is_none(),
                "over-bound test key must be distinct from active tenants"
            );
        } else {
            assert!(
                shard.counters.remove(&key).is_some(),
                "over-bound test key must be present when cleared"
            );
        }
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

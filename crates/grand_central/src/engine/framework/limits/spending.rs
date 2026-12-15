//! A sample is outstanding spending on the decision clock. Reporting totals stay local.

use std::mem;

use super::{
    Amount, Counter, Counters, Limit, RateLimitBy, Relaxed, Slot, Tenants, SHARDS, TENANTS,
};

impl Limit {
    /// What every build agrees on about the budget: each field of its amounts, not the document.
    pub(crate) fn fixed_budget_digest(&self) -> Option<String> {
        if self.follows() {
            return None;
        }
        let mut hash = blake3::Hasher::new();
        for Amount {
            whole,
            bucket,
            a_micro,
            stated,
        } in &self.budget.0
        {
            for value in [whole.get(), bucket.get(), a_micro.get(), *stated] {
                hash.update(&value.to_be_bytes());
            }
        }
        Some(format!("blake3:{}", hash.finalize()))
    }

    pub(crate) fn amount_mask(&self) -> u32 {
        self.budget
            .states()
            .into_iter()
            .rev()
            .fold(0, |mask, set| (mask << 1) | u32::from(set))
    }

    pub(crate) fn valid_refund_mask(&self, mask: u32) -> bool {
        match self.by {
            RateLimitBy::Tenant => mask >> SHARDS == 0,
            RateLimitBy::Admission => mask == 0,
        }
    }

    fn pack<const N: usize>(
        &self,
        mut counter: Counter<N>,
        now: u64,
        spent: &mut Vec<f64>,
    ) -> bool {
        counter.refill(&self.budget, now);
        let values = counter
            .spent
            .into_iter()
            .zip(self.budget.states())
            .filter_map(|(value, set)| set.then_some(value));
        if self.by == RateLimitBy::Tenant && values.clone().all(|value| value == 0.0) {
            return false;
        }
        spent.extend(values);
        true
    }

    fn unpack<const N: usize>(&self, values: &[f64], age: u64, now: u64) -> Counter<N> {
        let mut counter = Counter::<N>::default();
        let mut values = values.iter();
        for (place, set) in counter.spent.iter_mut().zip(self.budget.states()) {
            if set {
                *place = values.next().copied().unwrap_or_default();
            }
        }
        counter.refill(&self.budget, age);
        counter.refilled_at = now;
        counter
    }

    pub(crate) fn refilled_to(&self, old: &[f64], elapsed: u64, new: &[f64]) -> bool {
        let rates = self
            .budget
            .0
            .iter()
            .filter(|amount| amount.stated.is_finite());
        let refill = rates.map(|amount| elapsed as f64 * amount.a_micro.get());
        // Refusals can round once per microsecond. A whole request or token must still count.
        let rounding = (elapsed as f64 + 4.0) * f64::EPSILON;
        old.len() == new.len()
            && old
                .iter()
                .zip(refill.cycle())
                .zip(new)
                .all(|((&was, paid), &now)| {
                    let expected = (was - paid).max(0.0);
                    expected == now
                        || (expected > 0.0
                            && now > 0.0
                            && (expected - now).abs() <= (was * rounding).min(0.5))
                })
    }
}

/// Read each shard separately. A sweep and new charges can cross a scan.
/// Every counter is projected to one instant, last: `now`, or the latest
/// refill the scan found where a charge refilled a counter after `now`. A
/// counter dated earlier than its own refill would be paid that interval
/// twice by the copy's age.
pub(crate) fn sample(limit: &Limit, now: u64) -> Option<(Vec<u64>, Vec<f64>, u32, u64)> {
    match &limit.state().counters {
        Slot::Plain(counters) => sample_from(counters, limit, now),
        Slot::ByKind(counters) => sample_from(counters, limit, now),
    }
}

fn sample_from<const N: usize>(
    counters: &Counters<N>,
    limit: &Limit,
    now: u64,
) -> Option<(Vec<u64>, Vec<f64>, u32, u64)> {
    let mut spent = Vec::new();
    let tenants = match counters {
        Counters::Admission(whole) => {
            let counter = whole.lock().0;
            let at = now.max(counter.refilled_at);
            limit.pack(counter, at, &mut spent);
            return Some((Vec::new(), spent, 0, at));
        }
        Counters::Tenants(tenants) => tenants,
    };
    let mut rows = Vec::with_capacity(tenants.held.load(Relaxed));
    let mut blocked = 0;
    for (index, shard) in tenants.shards.iter().enumerate() {
        let shard = shard.0.lock();
        if shard.past_bound != 0 || shard.inherited {
            blocked |= 1 << index;
        }
        if rows.len() + shard.counters.len() > TENANTS {
            return None;
        }
        rows.extend(shard.counters.iter().map(|(&key, &counter)| (key, counter)));
    }
    rows.sort_unstable_by_key(|&(key, _)| key);
    let at = rows
        .iter()
        .fold(now, |at, (_, counter)| at.max(counter.refilled_at));
    let mut keys = Vec::with_capacity(rows.len());
    spent.reserve(rows.len() * limit.amount_mask().count_ones() as usize);
    for (key, counter) in rows {
        if limit.pack(counter, at, &mut spent) {
            keys.push(key);
        }
    }
    Some((keys, spent, blocked, at))
}

struct Rows<'a> {
    keys: &'a [u64],
    spent: &'a [f64],
    refund_mask: u32,
    age: u64,
    now: u64,
    width: usize,
}

impl Rows<'_> {
    fn prepare<const N: usize>(&self, limit: &Limit) -> Option<Counters<N>> {
        let row = |values: &[f64]| limit.unpack(values, self.age, self.now);
        let mut prepared = Counters::new(limit.by());
        match &mut prepared {
            Counters::Admission(whole) => whole.get_mut().0 = row(self.spent),
            Counters::Tenants(tenants) => {
                for (&key, amounts) in self.keys.iter().zip(self.spent.chunks_exact(self.width)) {
                    let shard = tenants.shards[Tenants::<N>::index(key)].0.get_mut();
                    if shard.counters.insert(key, row(amounts)).is_some() {
                        return None;
                    }
                }
                for (index, shard) in tenants.shards.iter_mut().enumerate() {
                    shard.0.get_mut().inherited = self.refund_mask & (1 << index) != 0;
                }
                *tenants.held.get_mut() = self.keys.len();
            }
        }
        Some(prepared)
    }
}

/// Build maps and check even repaid rows for duplicate keys before locking the journal.
pub(crate) struct Replacement(Slot);

impl Replacement {
    pub(crate) fn prepare(
        limit: &Limit,
        keys: &[u64],
        spent: &[f64],
        refund_mask: u32,
        age: u64,
        now: u64,
    ) -> Option<Self> {
        let width = limit.amount_mask().count_ones() as usize;
        if width == 0
            || !limit.valid_refund_mask(refund_mask)
            || spent.iter().any(|value| !value.is_finite() || *value < 0.0)
        {
            return None;
        }
        match limit.by() {
            RateLimitBy::Tenant => {
                if keys.len() > TENANTS || keys.contains(&0) || spent.len() != keys.len() * width {
                    return None;
                }
            }
            RateLimitBy::Admission => {
                if !keys.is_empty() || !(spent.is_empty() || spent.len() == width) {
                    return None;
                }
            }
        }
        let rows = Rows {
            keys,
            spent,
            refund_mask,
            age,
            now,
            width,
        };
        let slot = if limit.counts_by_kind() {
            Slot::ByKind(rows.prepare(limit)?)
        } else {
            Slot::Plain(rows.prepare(limit)?)
        };
        Some(Self(slot))
    }

    /// Read `now` after publishing this policy so an older sweep cannot refill the copy.
    pub(crate) fn install(self, limit: &Limit, now: u64) -> bool {
        match (&limit.state().counters, self.0) {
            (Slot::Plain(held), Slot::Plain(new)) => Self::install_in(limit, held, new, now),
            (Slot::ByKind(held), Slot::ByKind(new)) => Self::install_in(limit, held, new, now),
            _ => false,
        }
    }

    fn install_in<const N: usize>(
        limit: &Limit,
        held: &Counters<N>,
        mut new: Counters<N>,
        now: u64,
    ) -> bool {
        limit.settle_in(&new, now);
        match (held, &mut new) {
            (Counters::Admission(whole), Counters::Admission(new)) => {
                whole.lock().0 = new.get_mut().0;
            }
            (Counters::Tenants(tenants), Counters::Tenants(new)) => {
                let mut locked = tenants.shards.each_ref().map(|shard| shard.0.lock());
                for (held, next) in locked.iter_mut().zip(&mut new.shards) {
                    let next = next.0.get_mut();
                    mem::swap(&mut held.counters, &mut next.counters);
                    held.inherited = next.inherited;
                }
                tenants.held.store(*new.held.get_mut(), Relaxed);
            }
            _ => return false,
        }
        true
    }
}

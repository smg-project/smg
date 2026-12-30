use super::{
    tenants::{Drained, SHARDS},
    Amount, Budget, Counter, Counters, Limit, RateLimitBy, Slot, AMOUNTS, TENANTS, TIME,
};

fn amount_bits(amount: &Amount) -> [u64; 4] {
    [
        amount.whole.get().to_bits(),
        amount.bucket.get().to_bits(),
        amount.a_micro.get().to_bits(),
        amount.stated.to_bits(),
    ]
}

fn same_budget(left: &Budget, right: &Budget) -> bool {
    left.0
        .iter()
        .zip(&right.0)
        .all(|(left, right)| amount_bits(left) == amount_bits(right))
}

fn hash_budget(hash: &mut blake3::Hasher, budget: &Budget) {
    for amount in &budget.0 {
        for bits in amount_bits(amount) {
            hash.update(&bits.to_be_bytes());
        }
    }
}

fn row_refilled_to(budget: &Budget, old: &[f64], elapsed: u64, new: &[f64], rounding: f64) -> bool {
    let rates = budget
        .0
        .iter()
        .filter(|amount| amount.stated.is_finite())
        .map(|amount| elapsed as f64 * amount.a_micro.get());
    old.iter().zip(rates).zip(new).all(|((&was, paid), &now)| {
        let expected = (was - paid).max(0.0);
        expected == now
            || (expected > 0.0 && now > 0.0 && (expected - now).abs() <= (was * rounding).min(0.5))
    })
}

impl Limit {
    /// What every build agrees on about the budget: each field of its amounts, and of each named
    /// tenant's that differs, not the document. Cached on `Named`: only a limit that does not follow
    /// has a digest, and its budgets never move.
    pub(crate) fn fixed_budget_digest(&self) -> Option<String> {
        if self.follows() {
            return None;
        }
        let digest = || {
            let mut hash = blake3::Hasher::new();
            hash_budget(&mut hash, &self.budget);
            if let Some(named) = &self.named {
                let mut entries: Vec<_> = named
                    .slots
                    .iter()
                    .copied()
                    .filter(|&(tenant, _)| tenant != 0)
                    .collect();
                entries.sort_unstable_by_key(|&(tenant, _)| tenant);
                for (tenant, place) in entries {
                    let Some(budget) = named.budgets.get(place) else {
                        continue;
                    };
                    if !same_budget(budget, &self.budget) {
                        hash.update(&tenant.to_be_bytes());
                        hash_budget(&mut hash, budget);
                    }
                }
            }
            format!("blake3:{}", hash.finalize())
        };
        Some(match &self.named {
            Some(named) => named.digest.get_or_init(digest).clone(),
            None => digest(),
        })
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
        budget: &Budget,
        mut counter: Counter<N>,
        now: u64,
        spent: &mut Vec<f64>,
    ) -> bool {
        counter.refill(budget, now);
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

    fn unpack<const N: usize>(
        &self,
        budget: &Budget,
        values: &[f64],
        age: u64,
        now: u64,
    ) -> Counter<N> {
        let mut counter = Counter::<N>::default();
        let mut values = values.iter();
        for (place, set) in counter.spent.iter_mut().zip(self.budget.states()) {
            if set {
                *place = values.next().copied().unwrap_or_default();
            }
        }
        counter.refill(budget, age);
        counter.refilled_at = now.min(TIME);
        counter
    }

    pub(crate) fn refilled_to(&self, keys: &[u64], old: &[f64], elapsed: u64, new: &[f64]) -> bool {
        let width = self.amount_mask().count_ones() as usize;
        if width == 0 || old.len() != new.len() {
            return false;
        }
        // Refusals can round once per microsecond. A whole request or token must still count.
        let rounding = (elapsed as f64 + 4.0) * f64::EPSILON;
        match self.by {
            RateLimitBy::Admission => {
                keys.is_empty()
                    && old.len() == width
                    && row_refilled_to(&self.budget, old, elapsed, new, rounding)
            }
            RateLimitBy::Tenant => {
                let tail =
                    keys.len().checked_add(2).and_then(|n| n.checked_mul(width)) == Some(old.len());
                (keys.len().checked_mul(width) == Some(old.len()) || tail)
                    && keys
                        .iter()
                        .copied()
                        .chain([0, 0].into_iter().take(usize::from(tail) * 2))
                        .zip(old.chunks_exact(width).zip(new.chunks_exact(width)))
                        .all(|(key, (old, new))| {
                            row_refilled_to(self.budget_of(key), old, elapsed, new, rounding)
                        })
            }
        }
    }
}

pub(crate) fn reset_dirty(limit: &Limit) {
    match &limit.state().counters {
        Slot::Plain(Counters::Tenants(t)) => t.reset_dirty(),
        Slot::ByKind(Counters::Tenants(t)) => t.reset_dirty(),
        _ => {}
    }
}

type SampledRows = (Vec<u64>, Vec<f64>, u32, u64);

#[derive(Clone, Copy)]
pub(crate) enum Track<'a> {
    Off,
    Restart,
    Since {
        base_seq: u64,
        refund_mask: u32,
        at: u64,
        fallbacks: &'a [f64],
    },
}

#[derive(Debug, PartialEq)]
pub(crate) enum Sampled {
    Unchanged,
    Whole(SampledRows),
    Delta(u64, SampledRows),
}

/// Every counter is projected to one instant: `now`, or the latest refill the scan found after
/// `now`; a counter dated before its own refill would be paid that interval twice.
pub(crate) fn sample(limit: &Limit, now: u64) -> Option<SampledRows> {
    match sample_delta(limit, now, Track::Off)? {
        Sampled::Whole(rows) => Some(rows),
        _ => None,
    }
}

pub(crate) fn sample_delta(limit: &Limit, now: u64, mode: Track<'_>) -> Option<Sampled> {
    match &limit.state().counters {
        Slot::Plain(counters) => sample_from(counters, limit, now, mode),
        Slot::ByKind(counters) => sample_from(counters, limit, now, mode),
    }
}

fn fallbacks_unchanged<const N: usize>(
    limit: &Limit,
    fallbacks: [Counter<N>; 2],
    at: u64,
    prev_at: u64,
    prev_fb: &[f64],
) -> bool {
    let check_at = at.max(prev_at);
    let mut cur = [0.0; 2 * AMOUNTS.len()];
    let mut len = 0;
    for mut fb in fallbacks {
        fb.refill(&limit.budget, check_at);
        for (value, set) in fb.spent.into_iter().zip(limit.budget.states()) {
            if set {
                cur[len] = value;
                len += 1;
            }
        }
    }
    let cur = &cur[..len];
    if prev_fb.is_empty() {
        cur.iter().all(|&v| v == 0.0)
    } else {
        limit.refilled_to(&[], prev_fb, check_at - prev_at, cur)
    }
}

fn pack_fallbacks<const N: usize>(
    limit: &Limit,
    fallbacks: [Counter<N>; 2],
    at: u64,
    spent: &mut Vec<f64>,
) {
    let start = spent.len();
    for mut fallback in fallbacks {
        fallback.refill(&limit.budget, at);
        let values = fallback.spent.into_iter().zip(limit.budget.states());
        spent.extend(values.filter_map(|(value, set)| set.then_some(value)));
    }
    if spent[start..].iter().all(|&value| value == 0.0) {
        spent.truncate(start);
    }
}

fn sample_from<const N: usize>(
    counters: &Counters<N>,
    limit: &Limit,
    now: u64,
    mode: Track<'_>,
) -> Option<Sampled> {
    let mut spent = Vec::new();
    let tenants = match counters {
        Counters::Admission(whole) => {
            let counter = whole.lock().0;
            let at = now.max(counter.refilled_at & TIME);
            limit.pack(&limit.budget, counter, at, &mut spent);
            return Some(Sampled::Whole((Vec::new(), spent, 0, at)));
        }
        Counters::Tenants(tenants) => tenants,
    };
    if let Track::Since {
        base_seq,
        refund_mask,
        at: prev_at,
        fallbacks: prev_fb,
    } = mode
    {
        match tenants.drain_dirty(refund_mask) {
            Drained::Unchanged(fallbacks) => {
                let at = fallbacks
                    .into_iter()
                    .fold(now, |a, c| a.max(c.refilled_at & TIME));
                if fallbacks_unchanged(limit, fallbacks, at, prev_at, prev_fb) {
                    return Some(Sampled::Unchanged);
                }
                pack_fallbacks(limit, fallbacks, at, &mut spent);
                return Some(Sampled::Delta(
                    base_seq,
                    (Vec::new(), spent, refund_mask, at),
                ));
            }
            Drained::Rows(rows, refund_mask, fallbacks) => {
                let at = rows
                    .iter()
                    .filter_map(|r| r.1)
                    .chain(fallbacks)
                    .fold(now, |a, c| a.max(c.refilled_at & TIME));
                let width = limit.amount_mask().count_ones() as usize;
                let mut keys = Vec::with_capacity(rows.len());
                spent.reserve((rows.len() + 2) * width);
                for (key, c) in rows {
                    if !c.is_some_and(|c| limit.pack(limit.budget_of(key), c, at, &mut spent)) {
                        spent.resize(spent.len() + width, 0.0);
                    }
                    keys.push(key);
                }
                pack_fallbacks(limit, fallbacks, at, &mut spent);
                return Some(Sampled::Delta(base_seq, (keys, spent, refund_mask, at)));
            }
            Drained::Fallback => {}
        }
    }
    let (rows, blocked, fallbacks) = tenants.rows(!matches!(mode, Track::Off))?;
    let at = rows
        .iter()
        .map(|(_, counter)| *counter)
        .chain(fallbacks)
        .fold(now, |at, counter| at.max(counter.refilled_at & TIME));
    let mut keys = Vec::with_capacity(rows.len());
    spent.reserve((rows.len() + 2) * limit.amount_mask().count_ones() as usize);
    for (key, counter) in rows {
        if limit.pack(limit.budget_of(key), counter, at, &mut spent) {
            keys.push(key);
        }
    }
    pack_fallbacks(limit, fallbacks, at, &mut spent);
    Some(Sampled::Whole((keys, spent, blocked, at)))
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
        let mut prepared = Counters::new(limit.by());
        match &mut prepared {
            Counters::Admission(whole) => {
                whole.get_mut().0 = limit.unpack(&limit.budget, self.spent, self.age, self.now);
            }
            Counters::Tenants(tenants) => {
                let rows = self
                    .keys
                    .iter()
                    .copied()
                    .zip(self.spent.chunks_exact(self.width))
                    .map(|(key, values)| {
                        (
                            key,
                            limit.unpack(limit.budget_of(key), values, self.age, self.now),
                        )
                    });
                let mut tail = self.spent[self.keys.len() * self.width..].chunks_exact(self.width);
                let unpack = |v| limit.unpack(&limit.budget, v, self.age, self.now);
                let fb = std::array::from_fn(|_| tail.next().map_or_else(Counter::default, unpack));
                if !tenants.fill(rows, fb, self.refund_mask) {
                    return None;
                }
            }
        }
        Some(prepared)
    }
}

enum Mode {
    Whole(Slot),
    Delta(Slot),
}

/// Build maps and check even repaid rows for duplicate keys before locking the journal.
pub(crate) struct Replacement(Mode);

impl Replacement {
    pub(crate) fn prepare(
        limit: &Limit,
        keys: &[u64],
        spent: &[f64],
        refund_mask: u32,
        age: u64,
        now: u64,
        delta: bool,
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
                if keys.len() > TENANTS
                    || keys.contains(&0)
                    || (spent.len() != keys.len() * width
                        && spent.len() != (keys.len() + 2) * width)
                {
                    return None;
                }
            }
            RateLimitBy::Admission => {
                if delta || !keys.is_empty() || !(spent.is_empty() || spent.len() == width) {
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
        let make = if delta { Mode::Delta } else { Mode::Whole };
        Some(Self(make(slot)))
    }

    /// Read `now` after publishing this policy so an older sweep cannot refill the copy.
    pub(crate) fn install(self, limit: &Limit, now: u64) -> bool {
        use Counters::Tenants as T;
        use Slot::{ByKind, Plain};
        match (&limit.state().counters, self.0) {
            (Plain(h), Mode::Whole(Plain(n))) => Self::install_in(limit, h, n, now),
            (ByKind(h), Mode::Whole(ByKind(n))) => Self::install_in(limit, h, n, now),
            (Plain(T(t)), Mode::Delta(Plain(T(mut p)))) => t.apply_delta(&mut p, limit, now),
            (ByKind(T(t)), Mode::Delta(ByKind(T(mut p)))) => t.apply_delta(&mut p, limit, now),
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
            (Counters::Tenants(tenants), Counters::Tenants(new)) => tenants.take_over(new),
            _ => return false,
        }
        true
    }
}

//! Pack all four inflight counts in one `AtomicU64` so a single CAS validates the counts and
//! claims a slot even when different classes compete. Each `u16` lane is indexed by [`Class`],
//! from low to high bits in `Class::ALL` order.

use std::sync::atomic::{AtomicU64, Ordering};

use super::Class;

pub(super) fn unpack(packed: u64) -> [u16; 4] {
    [
        (packed & 0xFFFF) as u16,
        ((packed >> 16) & 0xFFFF) as u16,
        ((packed >> 32) & 0xFFFF) as u16,
        ((packed >> 48) & 0xFFFF) as u16,
    ]
}

pub(super) fn pack(counts: [u16; 4]) -> u64 {
    u64::from(counts[0])
        | (u64::from(counts[1]) << 16)
        | (u64::from(counts[2]) << 32)
        | (u64::from(counts[3]) << 48)
}

/// Hold back only unused reservations of higher classes. Each slot used against a reservation
/// reduces its hold by one. A class's own reservation never reduces its headroom.
pub(super) fn slots_available_to(
    counts: [u16; 4],
    reserved: [u16; 4],
    capacity: u16,
    class: Class,
) -> u16 {
    let used_total: u16 = counts.iter().copied().fold(0, u16::saturating_add);
    let unavailable_to_us: u16 = Class::ALL
        .iter()
        .filter(|&&c| c > class)
        .map(|&c| reserved[c as usize].saturating_sub(counts[c as usize]))
        .fold(0, u16::saturating_add);
    capacity
        .saturating_sub(used_total)
        .saturating_sub(unavailable_to_us)
}

fn capacity_of(capacity_and_resizes: u64) -> u16 {
    (capacity_and_resizes & 0xFFFF) as u16
}

fn after_resize(capacity_and_resizes: u64, new_capacity: u16) -> u64 {
    (capacity_and_resizes & !0xFFFF).wrapping_add(1 << 16) | u64::from(new_capacity)
}

/// Capacity, then the reservations in [`Class::ALL`] order.
type Limits = (u16, [u16; 4]);

pub struct SlotPool {
    /// Capacity in the low 16 bits, the count of resizes above them.
    capacity_and_resizes: AtomicU64,
    inflight_packed: AtomicU64,
    reserved_packed: AtomicU64,
}

impl SlotPool {
    /// Supply reservations in [`Class::ALL`] order.
    pub fn new(capacity: u16, reserved: [u16; 4]) -> Self {
        Self {
            capacity_and_resizes: AtomicU64::new(u64::from(capacity)),
            inflight_packed: AtomicU64::new(0),
            reserved_packed: AtomicU64::new(pack(reserved)),
        }
    }

    pub fn inflight(&self, class: Class) -> u16 {
        unpack(self.inflight_packed.load(Ordering::Acquire))[class as usize]
    }

    pub fn capacity(&self) -> u16 {
        capacity_of(self.capacity_and_resizes.load(Ordering::Acquire))
    }

    /// Every state a resize passes through admits no class more than the side before or the
    /// side after. The reservations change in one store, before the capacity on growth and
    /// after it on a shrink, so the one state between pairs the smaller capacity with the
    /// larger side's reservations.
    pub fn resize(&self, new_capacity: u16, new_reserved: [u16; 4]) {
        let current = self.capacity_and_resizes.load(Ordering::Acquire);
        let resized = after_resize(current, new_capacity);
        let capacity = (&self.capacity_and_resizes, resized);
        let reserved = (&self.reserved_packed, pack(new_reserved));
        let order = if new_capacity > capacity_of(current) {
            [reserved, capacity]
        } else {
            [capacity, reserved]
        };
        for (word, value) in order {
            word.store(value, Ordering::Release);
            #[cfg(test)]
            resize_states::after_store(self);
        }
    }

    /// Returns the previous capacity.
    #[deprecated(
        since = "1.18.0",
        note = "use `resize`, which orders the capacity and reservation writes"
    )]
    pub fn set_capacity(&self, new_capacity: u16) -> u16 {
        let mut current = self.capacity_and_resizes.load(Ordering::Acquire);
        loop {
            match self.capacity_and_resizes.compare_exchange_weak(
                current,
                after_resize(current, new_capacity),
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(previous) => return capacity_of(previous),
                Err(observed) => current = observed,
            }
        }
    }

    pub fn reserved(&self, class: Class) -> u16 {
        unpack(self.reserved_packed.load(Ordering::Acquire))[class as usize]
    }

    #[deprecated(
        since = "1.18.0",
        note = "use `resize`, which orders the capacity and reservation writes"
    )]
    pub fn set_reserved(&self, class: Class, new_reserved: u16) {
        self.reserved_packed
            .update(Ordering::AcqRel, Ordering::Acquire, |packed| {
                let mut reserved = unpack(packed);
                reserved[class as usize] = new_reserved;
                pack(reserved)
            });
    }

    /// Return a state the pool was in: the reservations are one word, and a resize between the
    /// loads forces a reread. Acquire keeps the second load of capacity after the reservations.
    fn limits(&self) -> Limits {
        loop {
            let before = self.capacity_and_resizes.load(Ordering::Acquire);
            #[cfg(test)]
            between_reads::run(self);
            let reserved = unpack(self.reserved_packed.load(Ordering::Acquire));
            if self.capacity_and_resizes.load(Ordering::Acquire) == before {
                return (capacity_of(before), reserved);
            }
        }
    }

    /// Return `false` when the reservation guard leaves no headroom. Reread capacity and
    /// reservations on each CAS retry to avoid reusing a stale ceiling after a shrink.
    pub fn try_acquire(&self, class: Class) -> bool {
        let lane = class as usize;
        let mut cur = self.inflight_packed.load(Ordering::Acquire);
        loop {
            let (capacity, reserved) = self.limits();
            let mut counts = unpack(cur);
            if slots_available_to(counts, reserved, capacity, class) == 0 {
                return false;
            }
            counts[lane] = counts[lane].saturating_add(1);
            let new = pack(counts);
            match self.inflight_packed.compare_exchange_weak(
                cur,
                new,
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => return true,
                Err(observed) => cur = observed,
            }
        }
    }

    /// Starvation may claim unused reservations. The total capacity limit still applies
    /// and must be reread on every retry, as in [`Self::try_acquire`].
    pub fn try_acquire_ignoring_reservations(&self, class: Class) -> bool {
        let lane = class as usize;
        let mut cur = self.inflight_packed.load(Ordering::Acquire);
        loop {
            let capacity = self.capacity();
            let mut counts = unpack(cur);
            let used_total: u16 = counts.iter().copied().fold(0, u16::saturating_add);
            if used_total >= capacity {
                return false;
            }
            counts[lane] = counts[lane].saturating_add(1);
            match self.inflight_packed.compare_exchange_weak(
                cur,
                pack(counts),
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => return true,
                Err(observed) => cur = observed,
            }
        }
    }

    /// Release one acquired slot. At zero, skip the CAS to avoid both underflow and the
    /// cache invalidation even an unchanged write would cause.
    pub fn release(&self, class: Class) {
        let lane = class as usize;
        let mut cur = self.inflight_packed.load(Ordering::Acquire);
        loop {
            let counts = unpack(cur);
            if counts[lane] == 0 {
                return;
            }
            let mut new_counts = counts;
            new_counts[lane] -= 1;
            match self.inflight_packed.compare_exchange_weak(
                cur,
                pack(new_counts),
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => return,
                Err(observed) => cur = observed,
            }
        }
    }
}

/// Lets a test land a resize between a reader's loads of capacity and of reservations.
#[cfg(test)]
mod between_reads {
    use std::cell::Cell;

    use super::{Limits, SlotPool};

    thread_local! {
        static RESIZE: Cell<Option<Limits>> = const { Cell::new(None) };
    }

    pub(super) fn resize_to(new_capacity: u16, new_reserved: [u16; 4]) {
        RESIZE.set(Some((new_capacity, new_reserved)));
    }

    pub(super) fn run(pool: &SlotPool) {
        if let Some((new_capacity, new_reserved)) = RESIZE.take() {
            pool.resize(new_capacity, new_reserved);
        }
    }
}

/// Lets a test read the pool, as `limits` does, after each store of a resize.
#[cfg(test)]
mod resize_states {
    use std::cell::Cell;

    use super::{Limits, SlotPool};

    thread_local! {
        static SEEN: Cell<Option<Vec<Limits>>> = const { Cell::new(None) };
    }

    pub(super) fn start() {
        SEEN.set(Some(Vec::new()));
    }

    pub(super) fn after_store(pool: &SlotPool) {
        if let Some(mut seen) = SEEN.take() {
            seen.push(pool.limits());
            SEEN.set(Some(seen));
        }
    }

    pub(super) fn finish() -> Vec<Limits> {
        SEEN.take().unwrap_or_default()
    }
}

#[cfg(test)]
#[path = "../../../tests/unit/middleware/scheduler/slots/tests.rs"]
mod tests;

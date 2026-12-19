//! Pack all four inflight counts in one `AtomicU64` so a single CAS validates the counts and
//! claims a slot even when different classes compete. Each `u16` lane is indexed by [`Class`],
//! from low to high bits in `Class::ALL` order.

use std::sync::atomic::{AtomicU16, AtomicU64, Ordering};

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

pub struct SlotPool {
    capacity: AtomicU16,
    inflight_packed: AtomicU64,
    reserved: [AtomicU16; 4],
}

impl SlotPool {
    /// Supply reservations in [`Class::ALL`] order.
    pub fn new(capacity: u16, reserved: [u16; 4]) -> Self {
        Self {
            capacity: AtomicU16::new(capacity),
            inflight_packed: AtomicU64::new(0),
            reserved: reserved.map(AtomicU16::new),
        }
    }

    pub fn inflight(&self, class: Class) -> u16 {
        unpack(self.inflight_packed.load(Ordering::Acquire))[class as usize]
    }

    pub fn capacity(&self) -> u16 {
        self.capacity.load(Ordering::Acquire)
    }

    /// Capacity and reservations are separate atomics. Publish reservations first on growth
    /// so new slots aren't exposed before higher classes can claim their share. On shrink,
    /// lower capacity first. `slots_available_to` saturates, so temporary excess reservations
    /// can restrict admissions without creating extra headroom.
    ///
    /// Returns whether the pool grew.
    pub fn resize(&self, new_capacity: u16, new_reserved: [u16; 4]) -> bool {
        let grows = new_capacity > self.capacity();
        if grows {
            for class in Class::ALL {
                self.set_reserved(class, new_reserved[class as usize]);
            }
            self.set_capacity(new_capacity);
        } else {
            self.set_capacity(new_capacity);
            for class in Class::ALL {
                self.set_reserved(class, new_reserved[class as usize]);
            }
        }
        grows
    }

    /// Returns the previous capacity.
    fn set_capacity(&self, new_capacity: u16) -> u16 {
        self.capacity.swap(new_capacity, Ordering::AcqRel)
    }

    pub fn reserved(&self, class: Class) -> u16 {
        self.reserved[class as usize].load(Ordering::Acquire)
    }

    fn set_reserved(&self, class: Class, new_reserved: u16) {
        self.reserved[class as usize].store(new_reserved, Ordering::Release);
    }

    fn snapshot_reserved(&self) -> [u16; 4] {
        [
            self.reserved[0].load(Ordering::Relaxed),
            self.reserved[1].load(Ordering::Relaxed),
            self.reserved[2].load(Ordering::Relaxed),
            self.reserved[3].load(Ordering::Relaxed),
        ]
    }

    /// Return `false` when the reservation guard leaves no headroom. Reread capacity and
    /// reservations on each CAS retry to avoid reusing a stale ceiling after a shrink.
    pub fn try_acquire(&self, class: Class) -> bool {
        let lane = class as usize;
        let mut cur = self.inflight_packed.load(Ordering::Acquire);
        loop {
            let capacity = self.capacity.load(Ordering::Acquire);
            let reserved = self.snapshot_reserved();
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
            let capacity = self.capacity.load(Ordering::Acquire);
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

#[cfg(test)]
#[path = "../../../tests/unit/middleware/scheduler/slots/tests.rs"]
mod tests;

//! This read takes each file's turn alone, as a decision does: whatever takes that file's turn
//! meanwhile waits for one pass over the file.

use std::{cmp::Ordering, collections::BinaryHeap, time::Instant};

use rustc_hash::{FxHashMap, FxHashSet};

use super::{Leases, MemoryStore};
use crate::{
    engine::view::WorkerId,
    store::{GatewayId, Sides},
    tracking::lease::{Lease, Side},
};

pub(crate) const SIDES_A_TURN: usize = 4_096;

pub(crate) const GATEWAYS_A_TURN: usize = SIDES_A_TURN;

#[derive(Clone, Copy, Debug)]
pub(crate) struct SideOnFile {
    pub(crate) issued_at: Instant,
    pub(crate) gateway: GatewayId,
    pub(crate) lease: Lease,
    pub(crate) request: u64,
    pub(crate) worker: WorkerId,
    pub(crate) dp_rank: u16,
    pub(crate) waits_until: Option<Instant>,
}

type Place = (Instant, u64, u64, bool);

impl SideOnFile {
    /// The rank is the one its pick holds at the side's own index, and 0 where it holds none there.
    fn of(sides: &Sides, side: Side) -> Option<Self> {
        let record = &sides.record;
        let (lease, state) = sides.side(side)?;
        let target = sides.target_of(side, lease.target_index);
        Some(Self {
            issued_at: record.issued_at,
            gateway: record.gateway,
            lease,
            request: record.request,
            worker: lease.booked,
            dp_rank: target.map_or(0, |(_, rank)| rank),
            waits_until: state.is_issued().then_some(record.dispatch_deadline),
        })
    }

    fn place(&self) -> Place {
        let decode = self.lease.side == Side::Decode;
        (self.issued_at, self.gateway.0, self.lease.id.0, decode)
    }
}

impl PartialEq for SideOnFile {
    fn eq(&self, other: &Self) -> bool {
        self.place() == other.place()
    }
}

impl Eq for SideOnFile {}

impl PartialOrd for SideOnFile {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for SideOnFile {
    fn cmp(&self, other: &Self) -> Ordering {
        self.place().cmp(&other.place())
    }
}

struct Kept<'a> {
    sides: BinaryHeap<SideOnFile>,
    most: usize,
    workers: Option<&'a FxHashSet<WorkerId>>,
    left_out: bool,
}

impl<'a> Kept<'a> {
    fn new(most: usize, workers: Option<&'a FxHashSet<WorkerId>>) -> Self {
        Self {
            sides: BinaryHeap::with_capacity(most),
            most,
            workers,
            left_out: false,
        }
    }

    fn done(&self) -> bool {
        self.most == 0 && self.left_out
    }

    fn pass(&mut self, leases: &Leases, sides: usize) {
        let mut left = sides;
        for (key, held) in &leases.records {
            let record = &held.record;
            let worth = if record.decode.is_some() { 2 } else { 1 };
            let Some(rest) = left.checked_sub(worth) else {
                self.left_out = true;
                break;
            };
            left = rest;
            let decode = record
                .decode
                .and_then(|_| leases.decodes.get(held.decode, key));
            let own = record
                .state
                .is_live()
                .then_some((Side::Prefill, record.target));
            let other = decode
                .filter(|decode| decode.side.state.is_live())
                .map(|decode| (Side::Decode, decode.side.target));
            let mut parts = None;
            for (side, worker) in own.into_iter().chain(other) {
                let (gateway, id) = (record.gateway.0, record.lease.id.0);
                let place = (record.issued_at, gateway, id, side == Side::Decode);
                if self.takes(place, worker) {
                    let parts = parts.get_or_insert_with(|| Sides {
                        record: *record,
                        decode: decode.map(|decode| decode.side),
                    });
                    self.keep(SideOnFile::of(parts, side));
                } else if self.done() {
                    return;
                }
            }
        }
    }

    fn takes(&mut self, place: Place, worker: WorkerId) -> bool {
        if self.workers.is_some_and(|told| !told.contains(&worker)) {
            return false;
        }
        if self.sides.len() < self.most {
            return true;
        }
        self.left_out = true;
        let youngest = self.sides.peek();
        youngest.is_some_and(|youngest| place < youngest.place())
    }

    fn keep(&mut self, side: Option<SideOnFile>) {
        let Some(side) = side else { return };
        if self.sides.len() < self.most {
            self.sides.push(side);
        } else if let Some(mut youngest) = self.sides.peek_mut() {
            *youngest = side;
        }
    }
}

impl MemoryStore {
    /// With `(0, None)`, any live side or incomplete pass must still set `left_out`.
    pub(crate) fn longest_on_file(
        &self,
        most: usize,
        workers: Option<&FxHashSet<WorkerId>>,
    ) -> (Vec<SideOnFile>, bool) {
        let mut kept = Kept::new(most, workers);
        for file in self.files.iter() {
            kept.pass(&file.take(), SIDES_A_TURN);
            if kept.done() {
                break;
            }
        }
        (kept.sides.into_sorted_vec(), kept.left_out)
    }

    /// Reads only the gateways already in `counts`: each gains its leases with a side in flight.
    pub(crate) fn in_flight_by_gateway(&self, counts: &mut FxHashMap<GatewayId, u32>) {
        for file in self.files.iter() {
            let mut named = counts.iter_mut();
            while named.len() > 0 {
                let leases = file.take();
                for (gateway, total) in named.by_ref().take(GATEWAYS_A_TURN) {
                    if let Some(flying) = leases.in_flight.get(gateway) {
                        *total = total.saturating_add(*flying);
                    }
                }
            }
        }
    }
}

#[cfg(test)]
#[path = "../../../tests/unit/store/memory/on_file/tests.rs"]
mod tests;

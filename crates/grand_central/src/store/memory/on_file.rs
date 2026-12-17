//! The sides in flight on the store's files as an operator's snapshot
//! reads them, the longest on file first.
//!
//! **This read takes the turn a decision takes.** It takes each file's turn
//! alone, in the files' order, and applies nothing under it. Whatever takes
//! that file's turn meanwhile waits for one pass over the file. That is its
//! deciding thread at an issue, a session's frame that is applied in place,
//! and the deadline sweep. Nothing of another file waits.
//!
//! A frame handed and not applied yet is not read: a file is told as the
//! last holder of its turn left it.
//!
//! Under a turn the pass does one compare a side, and one lookup more where
//! the caller names workers. It copies a kept side's plain fields into a
//! heap sized before the first turn. It builds no row, allocates nothing
//! and takes no other lock.
//!
//! The pass reads a file as far as [`SIDES_A_TURN`] sides, so the hold is
//! bounded whatever the file holds. A longer file is read that far, from
//! its table's start and in its table's order: no read goes on where
//! another stopped. That order is no order of age, and it moves as leases
//! are filed and leave. The rest of the file is not seen, and the read
//! says so: the longest on file are then those of the part read.
//!
//! A snapshot reads one thing more here, and by no pass: each gateway's
//! leases in flight, which every file keeps as its leases are filed and
//! end ([`MemoryStore::in_flight_by_gateway`]). Under a file's turn that
//! read looks the gateways it is asked up, one at a time, as far as
//! [`GATEWAYS_A_TURN`] of them a hold.

use std::{cmp::Ordering, collections::BinaryHeap, time::Instant};

use rustc_hash::{FxHashMap, FxHashSet};

use super::{Leases, MemoryStore};
use crate::{
    engine::view::WorkerId,
    store::{GatewayId, Sides},
    tracking::lease::{Lease, Side},
};

/// How far a pass reads one file under one hold of its turn, in sides: a
/// single's record counts one and a pair's two, whatever state its sides
/// are in. A file that holds more is read that far, in its table's order,
/// and the read says a side was left out. The bound is set by the hold of
/// a turn: a pass that far was measured under a millisecond.
pub(crate) const SIDES_A_TURN: usize = 4_096;

/// How many gateways one hold of a file's turn looks up in the file's
/// count of leases in flight. It is as many as a pass reads sides, so no
/// hold of a turn grows with a fleet.
pub(crate) const GATEWAYS_A_TURN: usize = SIDES_A_TURN;

/// One side in flight of a lease on file: issued or dispatched.
#[derive(Clone, Copy, Debug)]
pub(crate) struct SideOnFile {
    /// When the side's lease was issued: a pair's two sides share it.
    pub(crate) issued_at: Instant,
    pub(crate) gateway: GatewayId,
    /// The side's own lease.
    pub(crate) lease: Lease,
    /// The fingerprint of the request's id.
    pub(crate) request: u64,
    /// The worker the side books and the rank it books there.
    pub(crate) worker: WorkerId,
    pub(crate) dp_rank: u16,
    /// The dispatch deadline of a side that waits for its dispatch, and
    /// none for a dispatched side.
    pub(crate) waits_until: Option<Instant>,
}

/// Where a side stands in the order a cut keeps. The instant its lease was
/// issued comes first, then its gateway, then its lease's id, a pair's
/// decode side behind its prefill side.
type Place = (Instant, u64, u64, bool);

impl SideOnFile {
    /// The side `side` of the lease `sides` holds, as it stands: `None`
    /// for a side the lease has none of. The rank is the one its pick
    /// holds at the side's own index, and 0 where it holds none there.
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

/// The sides one read keeps: the longest on file of those it met, the
/// youngest of them at the heap's top.
struct Kept<'a> {
    sides: BinaryHeap<SideOnFile>,
    /// How many sides the read keeps at most.
    most: usize,
    /// The workers whose sides are told, where the caller names any.
    workers: Option<&'a FxHashSet<WorkerId>>,
    /// Whether a side in flight was met and not kept, or a record was not
    /// read.
    left_out: bool,
}

impl<'a> Kept<'a> {
    /// Room for `most` sides, made before a turn is taken.
    fn new(most: usize, workers: Option<&'a FxHashSet<WorkerId>>) -> Self {
        Self {
            sides: BinaryHeap::with_capacity(most),
            most,
            workers,
            left_out: false,
        }
    }

    /// One pass over the file `leases`, under its turn: as far as `sides`
    /// sides' worth of its records, a single's record one and a pair's
    /// two. A lease's two parts are copied once where a side of it is
    /// kept, and never else.
    fn pass(&mut self, leases: &Leases, sides: usize) {
        let mut left = sides;
        for (key, held) in &leases.records {
            let record = &held.record;
            let worth = if record.decode.is_some() { 2 } else { 1 };
            let Some(rest) = left.checked_sub(worth) else {
                // The file holds a record this pass does not read.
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
                }
            }
        }
    }

    /// Whether the side at `place` on `worker` is kept. Its worker is one
    /// the caller names, and where the heap is full it is longer on file
    /// than the youngest kept.
    fn takes(&mut self, place: Place, worker: WorkerId) -> bool {
        if self.workers.is_some_and(|told| !told.contains(&worker)) {
            return false;
        }
        if self.sides.len() < self.most {
            return true;
        }
        // Full: one side is left out, this one or the youngest kept.
        self.left_out = true;
        let youngest = self.sides.peek();
        youngest.is_some_and(|youngest| place < youngest.place())
    }

    /// Keeps `side`, in the youngest's place where the heap is full.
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
    /// The sides in flight on file, the longest on file first: `most` of
    /// them at most, and whether one was left out. Sides issued at one
    /// instant come by gateway, then by lease id, a pair's prefill side
    /// first. With `workers`, the sides on those workers alone.
    ///
    /// Operator snapshots and the standby's refund check take one turn per file.
    /// With `(0, None)`, any live side or incomplete pass must still set `left_out`.
    pub(crate) fn longest_on_file(
        &self,
        most: usize,
        workers: Option<&FxHashSet<WorkerId>>,
    ) -> (Vec<SideOnFile>, bool) {
        let mut kept = Kept::new(most, workers);
        for file in self.files.iter() {
            kept.pass(&file.take(), SIDES_A_TURN);
        }
        (kept.sides.into_sorted_vec(), kept.left_out)
    }

    /// Each named gateway's leases with a side in flight, over every file:
    /// `counts` names the gateways, and each gains what a file keeps of it
    /// ([`Leases::flown`]). A lease counts once: a pair with either side in
    /// flight is one. A gateway `counts` does not name is not read.
    ///
    /// One caller: an operator's snapshot that asks the gateways slice. No
    /// lease is read. Under a file's turn the read looks the named
    /// gateways up in the file's own count, [`GATEWAYS_A_TURN`] of them a
    /// hold, and lets the turn go before the next run. A file's number is
    /// exact at its own turn, and two files are read at two instants.
    /// Where no gateway is named, no turn is taken.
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

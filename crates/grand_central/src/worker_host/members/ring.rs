//! The hash ring a worker host lays over a generation's members: the ring
//! a gateway keeps of a model's workers, laid again by a host that decides
//! for gateways. A gateway's frame states where its request stands on the
//! gateway's own ring (`RequestFacts.ring_positions` of the wire
//! contract). A decision lent this ring walks from that place, and reaches
//! the worker the gateway's own walk reaches ([`LentRing`]).
//!
//! The recipe is the contract's, and both rings are laid by it. A worker
//! takes 150 points. Point `n` of a worker stands at the position of the
//! text made of the worker's address, a `#` and `n` in decimal. A text's
//! position is the BLAKE3 hash of its bytes, the first 8 bytes read as a
//! little-endian number. The owner of a place is the worker of the first
//! point at or past it, the ring wrapping to its lowest point, and a walk
//! goes on from there and asks each worker once. Two points at one place
//! stand in no stated order: here the worker that stands first among the
//! generation's lists comes first.
//!
//! The address is the one the worker's object answers
//! ([`Worker::url`]): a row's registration key, as the host laid the
//! object from it.
//!
//! Laying the ring hashes 150 texts a worker and sorts the points: the
//! first decision of a generation that reads the ring pays it, once.

use std::sync::Arc;

use blake3::Hasher;
use rustc_hash::FxHashSet;
use smg_worker::identity::basic::Worker;

use crate::{
    engine::{LentList, WorkerId},
    policies::consistent_hashing::LentRing,
};

/// The points a worker takes on the ring.
const POINTS: u16 = 150;

/// The workers a walk marks with no allocation: a ring of more marks them
/// in a list made for the walk.
const MARKED_IN_PLACE: usize = 256;

/// Where a text stands on the ring, by the hash of its bytes: the first 8
/// bytes, read as a little-endian number.
fn position_of(hashed: &Hasher) -> u64 {
    let mut first = [0; 8];
    hashed.finalize_xof().fill(&mut first);
    u64::from_le_bytes(first)
}

/// Where point `number` of the worker at `address` stands: the position of
/// the address, a `#` and the number in decimal.
fn point_of(address: &str, number: u16) -> u64 {
    // A point's number is under 1,000: three digits at most, the high one
    // first, and no zero ahead of the first.
    let digits = [number / 100, number / 10 % 10, number % 10].map(|digit| b'0' + digit as u8);
    let from = match number {
        0..10 => 2,
        10..100 => 1,
        _ => 0,
    };
    let mut hashed = Hasher::new();
    hashed.update(address.as_bytes());
    hashed.update(b"#");
    hashed.update(&digits[from..]);
    position_of(&hashed)
}

/// The hash ring over a generation's members ([`Members::ring`]): each
/// worker's points in the ring's order, and what a walk names a worker by.
///
/// A walk names a worker by its address ([`LentRing::walk`]) or by the id
/// its host states of it ([`LentRing::walk_ids`]): the id the lists of the
/// same generation carry at the worker's place, so a decision over one of
/// those lists finds the worker's row by it. A worker of which the host
/// states no id is named by its address's id
/// ([`WorkerId::from_address`]), as its list's records name it.
///
/// One ring serves every list of its generation: a walk passes over a
/// worker that the list a decision reads does not hold.
///
/// [`Members::ring`]: super::Members::ring
#[derive(Debug)]
pub(crate) struct MembersRing {
    /// The points in the ring's order: a place, and its worker's place
    /// among [`Self::workers`].
    points: Box<[(u64, u32)]>,
    /// The ring's workers, each once: the object whose address the points
    /// were hashed from, and the id a walk names it by.
    workers: Box<[(Arc<dyn Worker>, WorkerId)]>,
}

impl MembersRing {
    /// The ring over the workers of `lists`, a generation's lists: each
    /// worker once, by its address. The first list that holds an address
    /// states its id.
    pub(super) fn over<'a>(lists: impl Iterator<Item = LentList<'a>>) -> Self {
        let mut workers: Vec<(Arc<dyn Worker>, WorkerId)> = Vec::new();
        let mut laid = FxHashSet::default();
        for list in lists {
            for (at, worker) in list.workers.iter().enumerate() {
                if !laid.insert(worker.url()) {
                    continue;
                }
                let stated = list.facts.and_then(|facts| facts.get(at)?.id);
                let id = stated.unwrap_or_else(|| WorkerId::from_address(worker.url()));
                workers.push((Arc::clone(worker), id));
            }
        }
        let mut points = Vec::with_capacity(workers.len() * usize::from(POINTS));
        for (at, (worker, _)) in (0_u32..).zip(&workers) {
            let address = worker.url();
            points.extend((0..POINTS).map(|number| (point_of(address, number), at)));
        }
        // By the place, and at one place by the worker's own: the order
        // two points at one place stand in is this ring's to choose.
        points.sort_unstable();
        Self {
            points: points.into(),
            workers: workers.into(),
        }
    }

    /// The walk both of the trait's walks make: the ring's workers
    /// clockwise from `position`, each asked once, by its place among the
    /// ring's workers, until `take` takes one or every worker was asked.
    fn walk_from(&self, position: u64, mut take: impl FnMut(usize) -> bool) {
        let points = &self.points;
        let start = points.partition_point(|&(at, _)| at < position);
        let mut in_place = [0_u64; MARKED_IN_PLACE / 64];
        let mut listed;
        let marks: &mut [u64] = if self.workers.len() <= MARKED_IN_PLACE {
            &mut in_place
        } else {
            listed = vec![0_u64; self.workers.len().div_ceil(64)];
            &mut listed
        };
        let mut left = self.workers.len();
        for &(_, worker) in points[start..].iter().chain(&points[..start]) {
            if left == 0 {
                return;
            }
            let worker = worker as usize;
            let (word, bit) = (worker / 64, 1_u64 << (worker % 64));
            if marks[word] & bit != 0 {
                continue;
            }
            marks[word] |= bit;
            left -= 1;
            if take(worker) {
                return;
            }
        }
    }
}

impl LentRing for MembersRing {
    fn position(&self, key: &str) -> u64 {
        let mut hashed = Hasher::new();
        hashed.update(key.as_bytes());
        position_of(&hashed)
    }

    fn walk(&self, position: u64, take: &mut dyn FnMut(&str) -> bool) {
        self.walk_from(position, |worker| take(self.workers[worker].0.url()));
    }

    fn walk_ids(&self, position: u64, take: &mut dyn FnMut(WorkerId) -> bool) {
        self.walk_from(position, |worker| take(self.workers[worker].1));
    }
}

#[cfg(test)]
#[path = "../../../tests/unit/worker_host/members/ring/tests.rs"]
mod tests;

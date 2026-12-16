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
//! first decision of a generation that reads the ring pays it, once. A
//! ring laid over the one its host kept of an earlier generation hashes
//! the workers that joined alone and copies the points of the rest
//! ([`MembersRing::over`]).
//!
//! [`Worker::url`]: smg_worker::identity::basic::Worker::url

use std::fmt;

use blake3::Hasher;
use rustc_hash::{FxHashMap, FxHashSet};

use crate::{
    engine::{LentList, WorkerId},
    policies::consistent_hashing::LentRing,
};

/// The points a worker takes on the ring.
const POINTS: u16 = 150;

/// The workers a walk marks with no allocation: a ring of more marks them
/// in a list made for the walk.
const MARKED_IN_PLACE: usize = 256;

/// Where a worker of an earlier ring stands in the ring laid over it, for
/// a worker that left: no place.
const GONE: u32 = u32::MAX;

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

/// The points of `before`, an earlier ring's, whose workers stay: each
/// under the place `moved` gives its worker, in the ring's order. `moved`
/// holds a place for each worker that ring names, [`GONE`] for one that
/// left.
///
/// A point stands by its place as it stood. Two points at one place stand
/// by their workers' places, which may have changed their order: where two
/// met, the list is sorted again.
fn carried(before: &[(u64, u32)], moved: &[u32]) -> Vec<(u64, u32)> {
    let mut points = Vec::with_capacity(before.len());
    let mut met = false;
    for &(place, worker) in before {
        let at = moved[worker as usize];
        if at == GONE {
            continue;
        }
        met |= points.last().is_some_and(|&(last, _)| last == place);
        points.push((place, at));
    }
    if met {
        points.sort_unstable();
    }
    points
}

/// `kept` and `joined`, each in the ring's order, as one list in that
/// order. The kept points that stand between two joined ones are copied
/// as one run: a ring that few workers joined costs one copy of its
/// points and no compare a point.
fn merged(kept: Vec<(u64, u32)>, joined: Vec<(u64, u32)>) -> Box<[(u64, u32)]> {
    if kept.is_empty() {
        return joined.into();
    }
    if joined.is_empty() {
        return kept.into();
    }
    let mut points = Vec::with_capacity(kept.len() + joined.len());
    let mut rest = kept.as_slice();
    for point in joined {
        let (ahead, behind) = rest.split_at(rest.partition_point(|kept| *kept < point));
        points.extend_from_slice(ahead);
        points.push(point);
        rest = behind;
    }
    points.extend_from_slice(rest);
    points.into()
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
pub(crate) struct MembersRing {
    /// The points in the ring's order: a place, and its worker's place
    /// among [`Self::workers`].
    points: Box<[(u64, u32)]>,
    /// The ring's workers, each once: the address the points were hashed
    /// from, and the id a walk names it by. No worker's object: the host
    /// keeps a ring past its generation, and a worker that left must not
    /// stay alive by it.
    workers: Box<[(Box<str>, WorkerId)]>,
}

/// How many workers and points, and no address: one may hold a credential.
impl fmt::Debug for MembersRing {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("MembersRing")
            .field("workers", &self.workers.len())
            .field("points", &self.points.len())
            .finish_non_exhaustive()
    }
}

impl MembersRing {
    /// The ring over the workers of `lists`, a generation's lists: each
    /// worker once, by its address. The first list that holds an address
    /// states its id.
    ///
    /// `before` is a ring the host laid of an earlier generation, where it
    /// kept one. A worker's points are its address's on every ring, so a
    /// worker both rings hold keeps the points it had ([`Self::kept_for`]).
    /// Only a worker that joined is hashed, and its points are laid among
    /// the kept ones in the ring's order ([`merged`]). The ring is the one
    /// a lay over no ring gives, point for point.
    pub(super) fn over<'a>(
        lists: impl Iterator<Item = LentList<'a>>,
        before: Option<&Self>,
    ) -> Self {
        let mut workers: Vec<(Box<str>, WorkerId)> = Vec::new();
        let mut laid = FxHashSet::default();
        for list in lists {
            for (at, worker) in list.workers.iter().enumerate() {
                if !laid.insert(worker.url()) {
                    continue;
                }
                let stated = list.facts.and_then(|facts| facts.get(at)?.id);
                let id = stated.unwrap_or_else(|| WorkerId::from_address(worker.url()));
                workers.push((worker.url().into(), id));
            }
        }
        let mut stays = vec![false; workers.len()];
        let kept = before.map_or_else(Vec::new, |before| before.kept_for(&workers, &mut stays));
        let joiners = stays.iter().filter(|stays| !**stays).count();
        let mut joined = Vec::with_capacity(joiners * usize::from(POINTS));
        for (at, (address, _)) in (0_u32..).zip(&workers) {
            if stays[at as usize] {
                continue;
            }
            joined.extend((0..POINTS).map(|number| (point_of(address, number), at)));
        }
        // By the place, and at one place by the worker's own: the order
        // two points at one place stand in is this ring's to choose.
        joined.sort_unstable();
        Self {
            points: merged(kept, joined),
            workers: workers.into(),
        }
    }

    /// The points this ring holds of the workers that stand among
    /// `workers`, the workers of a ring laid over it: each under its
    /// worker's place there, in the ring's order. `stays` is told which of
    /// `workers` they are, place for place.
    fn kept_for(&self, workers: &[(Box<str>, WorkerId)], stays: &mut [bool]) -> Vec<(u64, u32)> {
        let places: FxHashMap<&str, u32> = (0_u32..)
            .zip(workers)
            .map(|(at, (address, _))| (&**address, at))
            .collect();
        // Where each worker of this ring stands among them.
        let place_of = |address: &str| places.get(address).copied();
        let moved: Vec<u32> = self
            .workers
            .iter()
            .map(|(address, _)| place_of(address).unwrap_or(GONE))
            .collect();
        // No worker stays: a carry would read every point to keep none.
        if moved.iter().all(|&at| at == GONE) {
            return Vec::new();
        }
        for &at in &moved {
            if let Some(stays) = stays.get_mut(at as usize) {
                *stays = true;
            }
        }
        carried(&self.points, &moved)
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
        self.walk_from(position, |worker| take(&self.workers[worker].0));
    }

    fn walk_ids(&self, position: u64, take: &mut dyn FnMut(WorkerId) -> bool) {
        self.walk_from(position, |worker| take(self.workers[worker].1));
    }
}

#[cfg(test)]
#[path = "../../../tests/unit/worker_host/members/ring/tests.rs"]
mod tests;

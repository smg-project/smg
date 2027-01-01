//! Follows the gateway's ring wire contract: 150 points per address, hash `address#n` with decimal
//! `n` from zero, no padding; position is the first eight BLAKE3 bytes little-endian.

use std::fmt;
#[cfg(feature = "controller")]
use std::{hash::BuildHasher, sync::Arc};

use blake3::Hasher;
#[cfg(feature = "controller")]
use rustc_hash::FxBuildHasher;
use rustc_hash::{FxHashMap, FxHashSet};

use crate::{
    engine::{LentList, WorkerId},
    policies::consistent_hashing::LentRing,
};

const POINTS: u16 = 150;

const SMALL_WALK: usize = 8;

const MARKED_WORDS: usize = 16;
const MARKED_IN_PLACE: usize = MARKED_WORDS * 64;

const GONE: u32 = u32::MAX;

fn position_of(hashed: &Hasher) -> u64 {
    let mut first = [0; 8];
    hashed.finalize_xof().fill(&mut first);
    u64::from_le_bytes(first)
}

fn point_of(address: &str, number: u16) -> u64 {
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

/// `moved` must map each old worker to its new index or [`GONE`]. Remapping preserves
/// point order except at collisions, where the new list order can break ties differently.
fn carried(before: &[(u64, u32)], moved: &[u32]) -> Vec<(u64, u32)> {
    #[cfg(test)]
    COUNTS.with(|c| c[0].set(c[0].get() + before.len()));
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

/// [`LentRing::walk_ids`] must use the same ids as the list records so the decision can locate each
/// row.
pub(crate) struct MembersRing {
    points: Box<[(u64, u32)]>,
    /// Keep addresses and ids only. A ring retained beyond its generation must not keep
    /// departed worker objects alive.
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
    /// Points depend only on the address, so reuse them from `before`; the result must match a
    /// fresh ring point for point.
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
        #[cfg(test)]
        COUNTS.with(|c| c[1].set(c[1].get() + joiners));
        let mut joined = Vec::with_capacity(joiners * usize::from(POINTS));
        for (at, (address, _)) in (0_u32..).zip(&workers) {
            if stays[at as usize] {
                continue;
            }
            joined.extend((0..POINTS).map(|number| (point_of(address, number), at)));
        }
        joined.sort_unstable();
        Self {
            points: merged(kept, joined),
            workers: workers.into(),
        }
    }

    fn kept_for(&self, workers: &[(Box<str>, WorkerId)], stays: &mut [bool]) -> Vec<(u64, u32)> {
        let places: FxHashMap<&str, u32> = (0_u32..)
            .zip(workers)
            .map(|(at, (address, _))| (&**address, at))
            .collect();
        let place_of = |address: &str| places.get(address).copied();
        let moved: Vec<u32> = self
            .workers
            .iter()
            .map(|(address, _)| place_of(address).unwrap_or(GONE))
            .collect();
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

    fn walk_from(&self, position: u64, mut take: impl FnMut(usize) -> bool) {
        if self.workers.is_empty() {
            return;
        }
        let points = &self.points;
        let start = points.partition_point(|&(at, _)| at < position);
        let mut iter = points[start..].iter().chain(&points[..start]);
        let mut seen = [0_usize; SMALL_WALK];
        let mut seen_len = 0;
        for &(_, worker) in iter.by_ref() {
            let worker = worker as usize;
            if seen[..seen_len].contains(&worker) {
                continue;
            }
            seen[seen_len] = worker;
            seen_len += 1;
            if take(worker) || seen_len == self.workers.len() {
                return;
            }
            if seen_len == SMALL_WALK {
                break;
            }
        }
        let mut in_place = [0_u64; MARKED_WORDS];
        let mut listed;
        let marks: &mut [u64] = if self.workers.len() <= MARKED_IN_PLACE {
            &mut in_place
        } else {
            listed = vec![0_u64; self.workers.len().div_ceil(64)];
            &mut listed
        };
        for &worker in &seen {
            marks[worker / 64] |= 1_u64 << (worker % 64);
        }
        let mut left = self.workers.len().saturating_sub(SMALL_WALK);
        for &(_, worker) in iter {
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

#[cfg(feature = "controller")]
impl MembersRing {
    /// Carry from a larger ring off-thread only when the target spans at least 1/4 of it.
    const CARRY_MAX_RATIO: usize = 4;
    pub(crate) fn carry_within(&self, count: usize) -> bool {
        self.workers.len() <= count.saturating_mul(Self::CARRY_MAX_RATIO)
    }

    pub(crate) fn key(&self) -> (usize, u64) {
        Self::key_of(self.workers.iter().map(|(u, id)| (&**u, *id)))
    }

    pub(crate) fn lists_key(lists: &[LentList<'_>; 4]) -> (usize, u64) {
        Self::key_of(Self::list_workers(lists))
    }

    pub(crate) fn carry_or_over(lists: [LentList<'_>; 4], before: Option<&Arc<Self>>) -> Arc<Self> {
        if let Some(ring) = before.filter(|r| r.same_workers(&lists)) {
            return Arc::clone(ring);
        }
        Arc::new(Self::over(lists.into_iter(), before.map(Arc::as_ref)))
    }

    pub(crate) fn same_ring(&self, other: &Self) -> bool {
        let w = other.workers.iter().map(|(u, id)| (&**u, *id));
        self.same_set(other.workers.len(), w)
    }

    pub(crate) fn same_workers(&self, lists: &[LentList<'_>; 4]) -> bool {
        #[cfg(test)]
        COUNTS.with(|c| c[2].set(c[2].get() + 1));
        let n = lists.iter().map(|l| l.workers.len()).sum();
        self.same_set(n, Self::list_workers(lists))
    }

    fn same_set<'a>(&self, len: usize, workers: impl Iterator<Item = (&'a str, WorkerId)>) -> bool {
        if len != self.workers.len() {
            return false;
        }
        let mut rest: Option<FxHashMap<&str, WorkerId>> = None;
        let mut at = 0;
        for (url, id) in workers {
            if rest.is_none() && (&*self.workers[at].0, self.workers[at].1) == (url, id) {
                at += 1;
            } else if rest
                .get_or_insert_with(|| self.workers[at..].iter().map(|(u, i)| (&**u, *i)).collect())
                .remove(url)
                != Some(id)
            {
                return false;
            }
        }
        true
    }

    fn key_of<'a>(workers: impl Iterator<Item = (&'a str, WorkerId)>) -> (usize, u64) {
        let hash = |(n, s), p| (n + 1, u64::wrapping_add(s, FxBuildHasher.hash_one(p)));
        workers.fold((0, 0_u64), hash)
    }

    fn list_workers<'a>(lists: &'a [LentList<'a>; 4]) -> impl Iterator<Item = (&'a str, WorkerId)> {
        lists.iter().flat_map(|l| {
            l.workers.iter().enumerate().map(|(i, w)| {
                let id = l.facts.and_then(|f| f.get(i)?.id);
                let id = id.unwrap_or_else(|| WorkerId::from_address(w.url()));
                (w.url(), id)
            })
        })
    }
}

#[cfg(test)]
thread_local! {
    static COUNTS: [std::cell::Cell<usize>; 3] = const { [const { std::cell::Cell::new(0) }; 3] };
}
#[cfg(all(test, feature = "controller"))]
pub(crate) fn take_ring_counts() -> [usize; 3] {
    COUNTS.with(|c| c.each_ref().map(|x| x.replace(0)))
}

#[cfg(test)]
#[path = "../../../tests/unit/worker_host/members/ring/tests.rs"]
mod tests;

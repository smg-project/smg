//! Per-rank active-KV baselines and positive advances for multi-rank decode
//! workers.
//!
//! A multi-rank decode worker's [`LoadRow`] carries the oldest rank's sample
//! instant so freshness checks never hide a stale rank, while its
//! `active_kv_tokens` sums every rank. When a fresher rank reports a newly
//! landed prompt before a stale sibling updates, that prompt sits in both the
//! summed `active_kv_tokens` and the un-released dispatch credit until the
//! oldest rank advances.
//!
//! This tracker records per-sub-rank `(sampled_at_micros, active_kv_tokens)`
//! baselines and retains only positive KV deltas from ranks sampled strictly
//! after the report's `oldest_micros`, keyed by the observed [`SnapshotKey`].
//! It lives beside [`Credits::tally`](super::Credits) so observing reports
//! never populates `tally` ahead of a dispatch and keeps
//! [`RankCredit`](super::RankCredit) at its pinned 640-byte layout.

use std::{
    collections::VecDeque,
    sync::atomic::{AtomicBool, Ordering},
};

use parking_lot::Mutex;
use rustc_hash::FxHashMap;

use super::RankKey;
use crate::engine::view::LoadRow;

/// Recent multi-rank decode snapshots retained per worker so concurrent
/// decisions reading older and newer snapshots each reconcile against the
/// advances reflected in their own row.
#[cfg(any(feature = "in-process", test))]
const RECENT_SNAPSHOTS: usize = 8;

/// Identifies one converted multi-rank decode [`LoadRow`] using fields already
/// present on [`Candidate`](crate::engine::view::Candidate) and [`LoadRow`],
/// avoiding any growth of `Candidate`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct SnapshotKey {
    pub(crate) oldest_micros: u64,
    pub(crate) active_kv_tokens: u32,
    pub(crate) running: u32,
    pub(crate) queued: u32,
    pub(crate) kv_usage_permille: u16,
    pub(crate) active_kv_permille: u16,
}

impl SnapshotKey {
    #[inline(always)]
    pub(crate) const fn of(oldest_micros: u64, load: &LoadRow) -> Self {
        Self {
            oldest_micros,
            active_kv_tokens: load.active_kv_tokens,
            running: load.running,
            queued: load.queued,
            kv_usage_permille: load.kv_usage_permille,
            active_kv_permille: load.active_kv_permille,
        }
    }
}

#[derive(Clone, Debug)]
struct ObservedSnapshot {
    key: SnapshotKey,
    /// Positive `(at_micros, delta_tokens)` advances reflected in this
    /// snapshot strictly after `key.oldest_micros`, sorted ascending by
    /// `at_micros`.
    advances: Vec<(u64, u64)>,
}

#[derive(Clone, Debug, Default)]
struct DecodeRankKv {
    /// Latest `(sampled_at_micros, active_kv_tokens)` observed per DP sub-rank.
    #[cfg(any(feature = "in-process", test))]
    ranks: FxHashMap<i32, (u64, u64)>,
    /// Unreleased positive active-KV deltas `(dp_rank, at_micros, delta_tokens)`
    /// still represented in the latest observed multi-rank report strictly
    /// after its `oldest_micros`, sorted ascending by `at_micros`.
    #[cfg(any(feature = "in-process", test))]
    active_advances: Vec<(i32, u64, u64)>,
    /// Recent multi-rank snapshots with non-empty advances.
    recent: VecDeque<ObservedSnapshot>,
}

/// Side-table owned by [`Credits`](super::Credits) that tracks per-sub-rank
/// active-KV baselines and positive KV advances for multi-rank decode workers.
///
/// # Lock Ordering
/// `workers` is strictly a leaf lock: no method here acquires any
/// [`RankCredit`](super::RankCredit) lane lock, fold lock, or `Credits::dropped`
/// lock.
#[derive(Debug, Default)]
pub(crate) struct DecodeKvTracker {
    /// Fast-path guard for `LeastLoad`: true only while at least one tracked
    /// worker has an observed snapshot with unreleased positive KV advances.
    has_advances: AtomicBool,
    /// True once any multi-rank decode worker is stored; lets membership
    /// cleanup and reload copies skip the mutex on non-decode pools.
    tracked: AtomicBool,
    workers: Mutex<Option<FxHashMap<RankKey, DecodeRankKv>>>,
}

impl DecodeKvTracker {
    #[inline(always)]
    pub(crate) fn has_advances(&self) -> bool {
        self.has_advances.load(Ordering::Acquire)
    }

    fn refresh_has_advances(&self, map: &FxHashMap<RankKey, DecodeRankKv>) {
        let any = map.values().any(|state| !state.recent.is_empty());
        self.has_advances.store(any, Ordering::Release);
    }

    /// Records a multi-rank decode report's per-sub-rank `(dp_rank,
    /// sampled_at_micros, active_kv_tokens)` samples and updates any positive
    /// KV deltas strictly fresher than `snapshot.oldest_micros`.
    ///
    /// Idempotent across repeated conversions of the same snapshot and safe
    /// against out-of-order stale snapshots (which leave baselines intact).
    #[cfg(any(feature = "in-process", test))]
    pub(crate) fn observe(
        &self,
        rank: RankKey,
        snapshot: SnapshotKey,
        rank_samples: &[(i32, u64, u64)],
        has_held_credit: bool,
    ) {
        let mut guard = self.workers.lock();
        let map = guard.get_or_insert_with(FxHashMap::default);
        self.tracked.store(true, Ordering::Release);
        let state = map.entry(rank).or_default();

        let has_newer = rank_samples.iter().any(|&(dp_rank, at_micros, _)| {
            state
                .ranks
                .get(&dp_rank)
                .is_none_or(|&(prev_at, _)| at_micros > prev_at)
        });
        let rank_set_changed = state.ranks.len() != rank_samples.len()
            || rank_samples
                .iter()
                .any(|&(dp_rank, _, _)| !state.ranks.contains_key(&dp_rank));

        if !has_newer && !rank_set_changed {
            return;
        }

        state
            .active_advances
            .retain(|&(_, at_micros, _)| at_micros > snapshot.oldest_micros);
        if rank_set_changed {
            state
                .ranks
                .retain(|dp_rank, _| rank_samples.iter().any(|&(r, _, _)| r == *dp_rank));
            state
                .active_advances
                .retain(|&(dp_rank, _, _)| rank_samples.iter().any(|&(r, _, _)| r == dp_rank));
        }

        for &(dp_rank, at_micros, active_kv) in rank_samples {
            match state.ranks.get(&dp_rank).copied() {
                Some((prev_at, prev_kv)) => {
                    if at_micros <= prev_at {
                        continue;
                    }
                    if active_kv > prev_kv {
                        if at_micros > snapshot.oldest_micros {
                            state
                                .active_advances
                                .push((dp_rank, at_micros, active_kv - prev_kv));
                        }
                    } else if active_kv < prev_kv {
                        // Requests finished on this rank: trim older positive
                        // advances for this rank by the drop so total tracked
                        // advances never exceed the rank's current active KV.
                        let mut drop_left = prev_kv - active_kv;
                        for &mut (adv_rank, _, ref mut delta) in &mut state.active_advances {
                            if adv_rank != dp_rank || drop_left == 0 {
                                continue;
                            }
                            let take = (*delta).min(drop_left);
                            *delta -= take;
                            drop_left -= take;
                        }
                        state.active_advances.retain(|&(_, _, delta)| delta > 0);
                    }
                    state.ranks.insert(dp_rank, (at_micros, active_kv));
                }
                None => {
                    state.ranks.insert(dp_rank, (at_micros, active_kv));
                    if at_micros > snapshot.oldest_micros && active_kv > 0 {
                        state.active_advances.push((dp_rank, at_micros, active_kv));
                    }
                }
            }
        }

        state
            .active_advances
            .sort_unstable_by_key(|&(_, at_micros, _)| at_micros);

        if !state.active_advances.is_empty() {
            let advances: Vec<(u64, u64)> = state
                .active_advances
                .iter()
                .map(|&(_, at, delta)| (at, delta))
                .collect();
            if let Some(existing) = state.recent.iter_mut().find(|s| s.key == snapshot) {
                existing.advances = advances;
            } else {
                if state.recent.len() >= RECENT_SNAPSHOTS {
                    state.recent.pop_front();
                }
                state.recent.push_back(ObservedSnapshot {
                    key: snapshot,
                    advances,
                });
            }
        }

        if !has_held_credit {
            state.recent.retain(|s| {
                s.advances
                    .iter()
                    .any(|&(at, _)| at > snapshot.oldest_micros)
            });
        }

        self.refresh_has_advances(map);
    }

    /// Returns the advances belonging to `snapshot` whose sample cutoff exceeds
    /// `oldest_through`, and prunes any stored snapshots whose advances are all
    /// covered by `oldest_through` (called right after `release_held` under
    /// `RankCredit`'s lane locks).
    pub(crate) fn advances_and_prune(
        &self,
        rank: RankKey,
        snapshot: SnapshotKey,
        oldest_through: u64,
        through: &impl Fn(u64) -> u64,
    ) -> Vec<(u64, u64)> {
        let mut guard = self.workers.lock();
        let Some(map) = guard.as_mut() else {
            return Vec::new();
        };
        let Some(state) = map.get_mut(&rank) else {
            return Vec::new();
        };
        let advances = state
            .recent
            .iter()
            .find(|s| s.key == snapshot)
            .map(|s| {
                s.advances
                    .iter()
                    .copied()
                    .filter(|&(at, _)| through(at) > oldest_through)
                    .collect()
            })
            .unwrap_or_default();
        let before = state.recent.len();
        state.recent.retain(|s| {
            s.advances
                .iter()
                .any(|&(at, _)| through(at) > oldest_through)
        });
        if state.recent.len() != before {
            self.refresh_has_advances(map);
        }
        advances
    }

    /// Removes entries matching `gone` on worker removal, resize, or resync.
    pub(crate) fn forget(&self, gone: impl Fn(&RankKey) -> bool) {
        if !self.tracked.load(Ordering::Acquire) {
            return;
        }
        let mut guard = self.workers.lock();
        if let Some(map) = guard.as_mut() {
            map.retain(|rank, _| !gone(rank));
            self.refresh_has_advances(map);
            if map.is_empty() {
                self.tracked.store(false, Ordering::Release);
            }
        }
    }

    /// Copies tracked state from `other` during spec reload (`succeed`,
    /// `copy_fullest`, `copy_told`), acquiring one lock at a time.
    pub(crate) fn copy_from(&self, other: &Self) {
        if !other.tracked.load(Ordering::Acquire) {
            return;
        }
        let cloned = {
            let guard = other.workers.lock();
            guard.clone()
        };
        if let Some(cloned) = cloned {
            let mut guard = self.workers.lock();
            let target = guard.get_or_insert_with(FxHashMap::default);
            for (rank, state) in cloned {
                target.entry(rank).or_insert(state);
            }
            self.refresh_has_advances(target);
            if !target.is_empty() {
                self.tracked.store(true, Ordering::Release);
            }
        }
    }
}

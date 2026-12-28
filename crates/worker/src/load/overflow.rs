//! Precomputed per-(model, side) pressure and local-overflow target indexes
//! maintained in [`super::state::LoadSnapshot`] whenever worker load changes.

use std::{collections::BTreeSet, num::NonZeroU32, sync::Arc};

use super::map::PersistentMap;
use crate::{runtime::DecodeMembers, worker::WorkerType};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum OverflowSide {
    Prefill,
    Decode,
}

impl OverflowSide {
    #[inline]
    pub(super) const fn from_worker_type(worker_type: WorkerType) -> Option<Self> {
        match worker_type {
            WorkerType::Prefill => Some(Self::Prefill),
            WorkerType::Decode => Some(Self::Decode),
            WorkerType::Regular | WorkerType::Encode => None,
        }
    }
}

#[cfg_attr(test, derive(Debug))]
#[derive(Clone)]
pub(super) struct OverflowSample {
    pub(super) side: OverflowSide,
    pub(super) models: Arc<[Arc<str>]>,
    pub(super) member_tag: u64,
    pub(super) slot: NonZeroU32,
    pub(super) kv_permille: u16,
    pub(super) reported_load: u32,
    pub(super) local_overflow: bool,
}

/// Ordered pressure and local-overflow candidate index for one `(model, side)` pool.
#[derive(Clone, Default)]
pub struct OverflowSideIndex {
    count: u32,
    xor: u64,
    sum: u64,
    by_kv: Arc<BTreeSet<(u16, NonZeroU32)>>,
    by_load: Arc<BTreeSet<(u32, NonZeroU32)>>,
    targets_by_kv: Arc<BTreeSet<(u16, u32, NonZeroU32)>>,
}

impl std::fmt::Debug for OverflowSideIndex {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("OverflowSideIndex")
            .field("count", &self.count)
            .field("targets", &self.targets_by_kv.len())
            .finish()
    }
}

impl OverflowSideIndex {
    #[inline]
    fn is_empty(&self) -> bool {
        self.count == 0
    }

    #[inline]
    pub(super) const fn matches_members(&self, members: DecodeMembers) -> bool {
        let (count, xor, sum) = members.parts();
        self.count == count && self.xor == xor && self.sum == sum
    }

    fn add(&mut self, sample: &OverflowSample) {
        self.count = self.count.saturating_add(1);
        self.xor ^= sample.member_tag;
        self.sum = self.sum.wrapping_add(sample.member_tag);
        Arc::make_mut(&mut self.by_kv).insert((sample.kv_permille, sample.slot));
        Arc::make_mut(&mut self.by_load).insert((sample.reported_load, sample.slot));
        if sample.local_overflow {
            Arc::make_mut(&mut self.targets_by_kv).insert((
                sample.kv_permille,
                sample.reported_load,
                sample.slot,
            ));
        }
    }

    fn sub(&mut self, sample: &OverflowSample) {
        self.count = self.count.saturating_sub(1);
        self.xor ^= sample.member_tag;
        self.sum = self.sum.wrapping_sub(sample.member_tag);
        Arc::make_mut(&mut self.by_kv).remove(&(sample.kv_permille, sample.slot));
        Arc::make_mut(&mut self.by_load).remove(&(sample.reported_load, sample.slot));
        if sample.local_overflow {
            Arc::make_mut(&mut self.targets_by_kv).remove(&(
                sample.kv_permille,
                sample.reported_load,
                sample.slot,
            ));
        }
    }

    /// Scored members ordered by ascending `(kv_usage_permille, slot)`.
    #[inline]
    pub fn by_kv(&self) -> impl Iterator<Item = (u16, NonZeroU32)> + '_ {
        self.by_kv.iter().copied()
    }

    /// Scored members ordered by ascending `(running + queued, slot)`.
    #[inline]
    pub fn by_load(&self) -> impl Iterator<Item = (u32, NonZeroU32)> + '_ {
        self.by_load.iter().copied()
    }

    /// Scored `supports_local_overflow=true` members ordered by ascending
    /// `(kv_usage_permille, running + queued, slot)`.
    #[inline]
    pub fn targets_by_kv(&self) -> impl Iterator<Item = (u16, u32, NonZeroU32)> + '_ {
        self.targets_by_kv.iter().copied()
    }
}

#[derive(Clone, Default)]
struct OverflowModelBucket {
    prefill: OverflowSideIndex,
    decode: OverflowSideIndex,
}

impl OverflowModelBucket {
    fn side_mut(&mut self, side: OverflowSide) -> &mut OverflowSideIndex {
        match side {
            OverflowSide::Prefill => &mut self.prefill,
            OverflowSide::Decode => &mut self.decode,
        }
    }

    fn is_empty(&self) -> bool {
        self.prefill.is_empty() && self.decode.is_empty()
    }
}

#[derive(Clone, Default)]
pub(super) struct OverflowPools {
    by_model: PersistentMap<OverflowModelBucket>,
}

impl OverflowPools {
    #[inline]
    pub(super) fn is_empty(&self) -> bool {
        self.by_model.is_empty()
    }

    pub(super) fn insert(&mut self, sample: &OverflowSample) {
        for model in sample.models.iter() {
            if let Some(bucket) = self.by_model.get_mut(model.as_ref()) {
                bucket.side_mut(sample.side).add(sample);
            } else {
                let mut bucket = OverflowModelBucket::default();
                bucket.side_mut(sample.side).add(sample);
                self.by_model.upsert(model.as_ref(), bucket, |_| {});
            }
        }
    }

    pub(super) fn remove(&mut self, sample: &OverflowSample) {
        for model in sample.models.iter() {
            let empty = if let Some(bucket) = self.by_model.get_mut(model.as_ref()) {
                bucket.side_mut(sample.side).sub(sample);
                bucket.is_empty()
            } else {
                false
            };
            if empty {
                self.by_model.remove(model.as_ref());
            }
        }
    }

    #[inline]
    pub(super) fn side_index(
        &self,
        model: &str,
        worker_type: WorkerType,
        members: DecodeMembers,
    ) -> Option<&OverflowSideIndex> {
        let side = OverflowSide::from_worker_type(worker_type)?;
        let bucket = self.by_model.get(model)?;
        let index = match side {
            OverflowSide::Prefill => &bucket.prefill,
            OverflowSide::Decode => &bucket.decode,
        };
        index.matches_members(members).then_some(index)
    }
}

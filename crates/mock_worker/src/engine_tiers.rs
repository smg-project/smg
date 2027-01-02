//! Opt-in tiers around the engine's device cache: Host (`CPU`) copies of its blocks, and caps on
//! single cache groups.

use std::{
    collections::{BTreeSet, HashMap, HashSet},
    mem,
    sync::Arc,
};

use smg_grpc_client::common_proto::{
    kv_cache_event::Data, KvBlocksRemoved, KvBlocksStored, KvCacheEvent, KvCacheTier,
};

const HOST_TIER: i32 = KvCacheTier::Host as i32;

/// The default turns every tier off.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct TierParams {
    /// Blocks the Host tier holds. It takes a copy of each block the device evicts, and a request
    /// restores them at the shared tier's cost, counted as `restored_tokens` even where a single
    /// cache group lacks the block on the device.
    pub host_cache_blocks: usize,
    /// Copy each block to Host as a request computes it too, even one the device already holds.
    pub host_write_through: bool,
    /// Device blocks each cache group may hold, by group index. When blocks become idle, a group
    /// past its cap evicts its oldest idle blocks that other groups keep. Main groups are skipped.
    pub group_cache_blocks: Vec<Option<usize>>,
}

/// The cache groups that hold a block on each tier: bit `g` is group `g`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct BlockCopies {
    pub device: u8,
    pub host: u8,
}

struct HostBlock(u64, u8, Arc<KvBlocksStored>);

#[derive(Default)]
pub(crate) struct HostTier {
    /// The stored event of each device block, naming no group: what a Host copy is announced with.
    device: HashMap<u64, Arc<KvBlocksStored>>,
    blocks: HashMap<u64, HostBlock>,
    lru: BTreeSet<(u64, u64)>,
    tick: u64,
    changed: BTreeSet<u64>,
}

impl HostTier {
    pub(crate) fn remember(&mut self, key: u64, stored: KvBlocksStored) {
        self.device.insert(key, Arc::new(stored));
    }

    pub(crate) fn forget(&mut self, key: u64) {
        self.device.remove(&key);
    }

    pub(crate) fn groups_of(&self, key: u64) -> u8 {
        self.blocks.get(&key).map_or(0, |b| b.1)
    }

    /// Marks blocks as used, the first of `keys` to be evicted first.
    pub(crate) fn touch(&mut self, keys: impl Iterator<Item = u64>) {
        for key in keys {
            if let Some(b) = self.blocks.get_mut(&key) {
                self.lru.remove(&(b.0, key));
                self.tick += 1;
                b.0 = self.tick;
                self.lru.insert((self.tick, key));
            }
        }
    }

    /// Copies blocks (each with its groups, oldest first) from the device, then evicts past
    /// `cap`. `spec` gives a group's kind and window.
    pub(crate) fn copy(
        &mut self,
        lanes: &[(u64, u8)],
        cap: usize,
        spec: impl Fn(u32) -> (String, Option<u32>),
    ) -> Vec<Data> {
        let mut out = Vec::new();
        // Newest first puts parents first: a relay takes a child's salt from its parent.
        for &(k, g) in lanes.iter().rev().filter(|l| l.1 != 0) {
            if let Some(s) = self.device.get(&k) {
                let init = || HostBlock(0, 0, Arc::clone(s));
                let b = self.blocks.entry(k).or_insert_with(init);
                out.extend(groups_in(g & !b.1).map(|i| host_stored(&b.2, i, spec(i))));
                b.1 |= g;
                self.changed.insert(k);
            }
        }
        self.touch(lanes.iter().filter(|l| l.1 != 0).map(|l| l.0));
        while let Some((_, k)) = (self.blocks.len() > cap)
            .then(|| self.lru.pop_first())
            .flatten()
        {
            out.extend(groups_in(self.groups_of(k)).map(|i| host_removed(k, i)));
            self.blocks.remove(&k);
            self.changed.insert(k);
        }
        out
    }

    /// The blocks evicted and the groups of those copied since the last call.
    pub(crate) fn take_changes(&mut self) -> (Vec<u64>, Vec<(u64, u8)>) {
        let (mut evicted, mut copied) = (Vec::new(), Vec::new());
        for k in mem::take(&mut self.changed) {
            match self.blocks.get(&k) {
                Some(b) => copied.push((k, b.1)),
                None => evicted.push(k),
            }
        }
        (evicted, copied)
    }
}

fn groups_in(groups: u8) -> impl Iterator<Item = u32> {
    (0..u8::BITS).filter(move |group| groups & (1 << group) != 0)
}

fn host_stored(base: &KvBlocksStored, group: u32, spec: (String, Option<u32>)) -> Data {
    let mut s = base.clone();
    s.blocks.iter_mut().for_each(|b| b.cache_level = Some(1));
    (s.tier, s.medium, s.group_idx) = (Some(HOST_TIER), Some("CPU".into()), Some(group));
    (s.kv_cache_spec_kind, s.kv_cache_spec_sliding_window) = (Some(spec.0), spec.1);
    Data::Stored(s)
}

fn host_removed(key: u64, group: u32) -> Data {
    Data::Removed(KvBlocksRemoved {
        block_hashes: vec![key as i64],
        cache_level: Some(1),
        tier: Some(HOST_TIER),
        medium: Some("CPU".into()),
        group_idx: Some(group),
        ..Default::default()
    })
}

/// Drops transient `(hash, group)` Host store+removal pairs in one batch.
pub(crate) fn coalesce(kv: &mut Vec<KvCacheEvent>, sp: &mut [(usize, Vec<u32>)], id: &mut u64) {
    let (mut at, mut drop) = (HashMap::new(), HashSet::new());
    for (i, ev) in kv.iter().enumerate() {
        match &ev.data {
            Some(Data::Stored(s)) if s.medium.is_some() => {
                _ = at.insert((s.blocks[0].block_hash, s.group_idx), i);
            }
            Some(Data::Removed(r)) if r.medium.is_some() => {
                if let Some(p) = at.remove(&(r.block_hashes[0], r.group_idx)) {
                    drop.extend([p, i]);
                }
            }
            _ => {}
        }
    }
    let (mut r, mut w, mut s) = (0, 0, 0);
    if let Some(base) = (!drop.is_empty()).then(|| kv[0].event_id) {
        kv.retain_mut(|ev| {
            let keep = !drop.contains(&r);
            if keep {
                if let Some((p, _)) = sp.get_mut(s).filter(|(p, _)| *p == r) {
                    (*p, s) = (w, s + 1);
                }
                (ev.event_id, w) = (base + w as u64, w + 1);
            }
            r += 1;
            keep
        });
        *id -= drop.len() as u64;
    }
}

#[cfg(test)]
impl HostTier {
    pub(crate) fn remembered(&self) -> usize {
        self.device.len()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_block_is_kept_in_mind_only_while_a_tier_holds_it() {
        let mut tier = HostTier::default();
        for key in [1, 2] {
            tier.remember(key, KvBlocksStored::default());
        }
        let spec = |_: u32| ("full_attention".to_string(), None);
        let events = tier.copy(&[(1, 1), (2, 1)], 1, spec);
        assert_eq!(events.len(), 3, "two stores and a removal: {events:?}");
        tier.forget(1);
        tier.forget(2);
        assert_eq!(tier.remembered(), 0);
        assert_eq!((tier.blocks.len(), tier.lru.len()), (1, 1));
        assert_eq!(tier.take_changes(), (vec![1], vec![(2, 1)]));
        assert_eq!(tier.take_changes(), (Vec::new(), Vec::new()));
    }

    #[test]
    fn copying_an_empty_group_mask_leaves_host_lru_order_unchanged() {
        let mut tier = HostTier::default();
        for key in [1, 2, 3] {
            tier.remember(key, KvBlocksStored::default());
        }
        let spec = |_: u32| ("full_attention".to_string(), None);
        let _ = tier.copy(&[(1, 1), (2, 1)], 2, spec);
        let _ = tier.take_changes();
        assert!(tier.copy(&[(1, 0)], 2, spec).is_empty());
        let _ = tier.copy(&[(3, 1)], 2, spec);
        assert_eq!(tier.take_changes(), (vec![1], vec![(3, 1)]));
    }

    #[test]
    fn coalesce_ignores_device_stores_and_removals() {
        use smg_grpc_client::common_proto::KvBlock;
        let stored = |medium: Option<&str>| {
            Data::Stored(KvBlocksStored {
                blocks: vec![KvBlock {
                    block_hash: 7,
                    ..Default::default()
                }],
                medium: medium.map(str::to_string),
                group_idx: Some(0),
                ..Default::default()
            })
        };
        let removed = |medium: Option<&str>| {
            Data::Removed(KvBlocksRemoved {
                block_hashes: vec![7],
                medium: medium.map(str::to_string),
                group_idx: Some(0),
                ..Default::default()
            })
        };
        for (a, b) in [
            (stored(None), removed(Some("CPU"))),
            (stored(Some("CPU")), removed(None)),
        ] {
            let mut kv = vec![
                KvCacheEvent {
                    event_id: 1,
                    data: Some(a),
                },
                KvCacheEvent {
                    event_id: 2,
                    data: Some(b),
                },
            ];
            let mut id = 2;
            coalesce(&mut kv, &mut [], &mut id);
            assert_eq!((kv.len(), id), (2, 2));
        }
    }
}

//! Opt-in tiers around the engine's device cache: Host (`CPU`) copies of its blocks, and caps on
//! single cache groups.

use std::{
    collections::{BTreeSet, HashMap},
    mem,
    sync::Arc,
};

use smg_grpc_client::common_proto::{
    kv_cache_event::Data, KvBlocksRemoved, KvBlocksStored, KvCacheTier,
};

const HOST_MEDIUM: &str = "CPU";
const HOST_CACHE_LEVEL: i32 = 1;

/// The default turns every tier off.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct TierParams {
    /// Blocks the Host tier holds. It takes a copy of each block the device evicts, and a request
    /// restores them at the shared tier's cost, counted as `restored_tokens` even where a single
    /// cache group lacks the block on the device.
    pub host_cache_blocks: usize,
    /// Copy each block to Host as a request computes it too, even one the device already holds.
    pub host_write_through: bool,
    /// Device blocks each cache group may hold, by group index. When a pass ends, a group past it
    /// evicts idle blocks that the other groups keep. The main group's entry is not read.
    pub group_cache_blocks: Vec<Option<usize>>,
}

/// The cache groups that hold a block on each tier: bit `g` is group `g`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct BlockCopies {
    pub device: u8,
    pub host: u8,
}

struct HostBlock {
    tick: u64,
    groups: u8,
    stored: Arc<KvBlocksStored>,
}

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
        self.blocks.get(&key).map_or(0, |block| block.groups)
    }

    /// Marks blocks as used, the first of `keys` to be evicted first.
    pub(crate) fn touch(&mut self, keys: impl Iterator<Item = u64>) {
        for key in keys {
            if let Some(block) = self.blocks.get_mut(&key) {
                self.lru.remove(&(block.tick, key));
                self.tick += 1;
                block.tick = self.tick;
                self.lru.insert((self.tick, key));
            }
        }
    }

    /// Copies blocks (each with its groups, oldest first) from the device, then evicts past
    /// `capacity`. `spec` gives a group's kind and window.
    pub(crate) fn copy(
        &mut self,
        lanes: &[(u64, u8)],
        capacity: usize,
        spec: impl Fn(u32) -> (String, Option<u32>),
    ) -> Vec<Data> {
        let mut events = Vec::new();
        // Newest first puts parents first: a relay takes a child's salt from its parent.
        for &(key, groups) in lanes.iter().rev().filter(|(_, groups)| *groups != 0) {
            let Some(stored) = self.device.get(&key) else {
                continue;
            };
            let block = self.blocks.entry(key).or_insert_with(|| HostBlock {
                tick: 0,
                groups: 0,
                stored: Arc::clone(stored),
            });
            for group in groups_in(groups & !block.groups) {
                events.push(Data::Stored(host_stored(&block.stored, group, spec(group))));
            }
            block.groups |= groups;
            self.changed.insert(key);
        }
        self.touch(
            lanes
                .iter()
                .filter(|(_, groups)| *groups != 0)
                .map(|&(key, _)| key),
        );
        while self.blocks.len() > capacity {
            let Some((_, key)) = self.lru.pop_first() else {
                break;
            };
            events.extend(groups_in(self.groups_of(key)).map(|group| host_removed(key, group)));
            self.blocks.remove(&key);
            self.changed.insert(key);
        }
        events
    }

    /// The blocks evicted and the groups of those copied since the last call.
    pub(crate) fn take_changes(&mut self) -> (Vec<u64>, Vec<(u64, u8)>) {
        let (held, evicted): (Vec<u64>, Vec<u64>) = mem::take(&mut self.changed)
            .into_iter()
            .partition(|key| self.blocks.contains_key(key));
        let copied = held.into_iter().map(|key| (key, self.groups_of(key)));
        (evicted, copied.collect())
    }
}

fn groups_in(groups: u8) -> impl Iterator<Item = u32> {
    (0..u8::BITS).filter(move |group| groups & (1 << group) != 0)
}

fn host_stored(
    stored: &KvBlocksStored,
    group: u32,
    (kind, window): (String, Option<u32>),
) -> KvBlocksStored {
    let mut stored = stored.clone();
    for block in &mut stored.blocks {
        block.cache_level = Some(HOST_CACHE_LEVEL);
    }
    stored.tier = Some(KvCacheTier::Host as i32);
    stored.medium = Some(HOST_MEDIUM.to_string());
    stored.group_idx = Some(group);
    stored.kv_cache_spec_kind = Some(kind);
    stored.kv_cache_spec_sliding_window = window;
    stored
}

fn host_removed(key: u64, group: u32) -> Data {
    Data::Removed(KvBlocksRemoved {
        block_hashes: vec![key as i64],
        cache_level: Some(HOST_CACHE_LEVEL),
        tier: Some(KvCacheTier::Host as i32),
        medium: Some(HOST_MEDIUM.to_string()),
        group_idx: Some(group),
        ..Default::default()
    })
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
}

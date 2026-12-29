//! Precomputed per-(model, side) pressure and local-overflow target indexes
//! maintained in [`super::state::LoadSnapshot`] whenever worker load changes.

use std::{cmp::Ordering, num::NonZeroU32, sync::Arc};

use super::map::PersistentMap;
use crate::{runtime::DecodeMembers, worker::WorkerType};

/// Max AVL tree height for up to 2^32 entries is 45; 48 leaves headroom with zero heap allocation.
const ITER_STACK_CAP: usize = 48;

#[derive(Clone)]
struct Node<K: Copy> {
    key: K,
    height: u8,
    left: Option<Arc<Node<K>>>,
    right: Option<Arc<Node<K>>>,
}

impl<K: Copy> Node<K> {
    #[inline]
    fn leaf(key: K) -> Arc<Self> {
        Arc::new(Self {
            key,
            height: 1,
            left: None,
            right: None,
        })
    }

    #[inline]
    fn refresh(&mut self) {
        self.height = 1 + node_height(self.left.as_deref()).max(node_height(self.right.as_deref()));
    }
}

#[inline]
fn node_height<K: Copy>(node: Option<&Node<K>>) -> u8 {
    node.map_or(0, |n| n.height)
}

#[inline]
fn balance_factor<K: Copy>(node: &Node<K>) -> i16 {
    i16::from(node_height(node.left.as_deref())) - i16::from(node_height(node.right.as_deref()))
}

fn rotate_left<K: Copy>(root: &mut Arc<Node<K>>) {
    let mut right = {
        let r = Arc::make_mut(root);
        let Some(right) = r.right.take() else {
            return;
        };
        right
    };
    let mid = Arc::make_mut(&mut right).left.take();
    {
        let r = Arc::make_mut(root);
        r.right = mid;
        r.refresh();
    }
    let old_root = std::mem::replace(root, right);
    let new_root = Arc::make_mut(root);
    new_root.left = Some(old_root);
    new_root.refresh();
}

fn rotate_right<K: Copy>(root: &mut Arc<Node<K>>) {
    let mut left = {
        let r = Arc::make_mut(root);
        let Some(left) = r.left.take() else {
            return;
        };
        left
    };
    let mid = Arc::make_mut(&mut left).right.take();
    {
        let r = Arc::make_mut(root);
        r.left = mid;
        r.refresh();
    }
    let old_root = std::mem::replace(root, left);
    let new_root = Arc::make_mut(root);
    new_root.right = Some(old_root);
    new_root.refresh();
}

fn rebalance<K: Copy>(root: &mut Arc<Node<K>>) {
    Arc::make_mut(root).refresh();
    let bf = balance_factor(root);
    if bf > 1 {
        if root.left.as_deref().is_some_and(|l| balance_factor(l) < 0) {
            if let Some(left) = Arc::make_mut(root).left.as_mut() {
                rotate_left(left);
            }
        }
        rotate_right(root);
    } else if bf < -1 {
        if root.right.as_deref().is_some_and(|r| balance_factor(r) > 0) {
            if let Some(right) = Arc::make_mut(root).right.as_mut() {
                rotate_right(right);
            }
        }
        rotate_left(root);
    }
}

fn insert_node<K: Copy + Ord>(slot: &mut Option<Arc<Node<K>>>, key: K) -> bool {
    let Some(node) = slot else {
        *slot = Some(Node::leaf(key));
        return true;
    };
    let inserted = match key.cmp(&node.key) {
        Ordering::Equal => return false,
        Ordering::Less => insert_node(&mut Arc::make_mut(node).left, key),
        Ordering::Greater => insert_node(&mut Arc::make_mut(node).right, key),
    };
    if inserted {
        rebalance(node);
    }
    inserted
}

fn contains_node<K: Copy + Ord>(mut cur: Option<&Node<K>>, key: K) -> bool {
    while let Some(node) = cur {
        match key.cmp(&node.key) {
            Ordering::Equal => return true,
            Ordering::Less => cur = node.left.as_deref(),
            Ordering::Greater => cur = node.right.as_deref(),
        }
    }
    false
}

fn pop_min_node<K: Copy>(slot: &mut Option<Arc<Node<K>>>) -> Option<K> {
    let is_min = slot.as_deref()?.left.is_none();
    if is_min {
        let node = slot.take()?;
        let key = node.key;
        slot.clone_from(&node.right);
        return Some(key);
    }
    let node = slot.as_mut()?;
    let key = pop_min_node(&mut Arc::make_mut(node).left)?;
    rebalance(node);
    Some(key)
}

fn remove_present_node<K: Copy + Ord>(slot: &mut Option<Arc<Node<K>>>, key: K) {
    let Some(ord) = slot.as_deref().map(|n| key.cmp(&n.key)) else {
        return;
    };
    match ord {
        Ordering::Less => {
            if let Some(node) = slot.as_mut() {
                remove_present_node(&mut Arc::make_mut(node).left, key);
                rebalance(node);
            }
        }
        Ordering::Greater => {
            if let Some(node) = slot.as_mut() {
                remove_present_node(&mut Arc::make_mut(node).right, key);
                rebalance(node);
            }
        }
        Ordering::Equal => {
            let Some(cur) = slot.as_deref() else {
                return;
            };
            if cur.left.is_none() {
                *slot = cur.right.clone();
                return;
            }
            if cur.right.is_none() {
                *slot = cur.left.clone();
                return;
            }
            if let Some(node) = slot.as_mut() {
                if let Some(succ) = pop_min_node(&mut Arc::make_mut(node).right) {
                    Arc::make_mut(node).key = succ;
                    rebalance(node);
                }
            }
        }
    }
}

/// Structurally shared ordered set: snapshots clone in O(1), and single-key updates copy only
/// O(log N) nodes on the modified path while sharing untouched subtrees via `Arc`.
struct PersistentOrdSet<K: Copy> {
    root: Option<Arc<Node<K>>>,
    len: usize,
}

impl<K: Copy> Default for PersistentOrdSet<K> {
    fn default() -> Self {
        Self { root: None, len: 0 }
    }
}

impl<K: Copy> Clone for PersistentOrdSet<K> {
    #[inline]
    fn clone(&self) -> Self {
        Self {
            root: self.root.clone(),
            len: self.len,
        }
    }
}

impl<K: Copy + Ord> PersistentOrdSet<K> {
    #[inline]
    fn len(&self) -> usize {
        self.len
    }

    fn insert(&mut self, key: K) -> bool {
        if insert_node(&mut self.root, key) {
            self.len += 1;
            true
        } else {
            false
        }
    }

    fn remove(&mut self, key: K) -> bool {
        if !contains_node(self.root.as_deref(), key) {
            return false;
        }
        remove_present_node(&mut self.root, key);
        self.len -= 1;
        true
    }

    #[inline]
    fn iter(&self) -> OrdSetIter<'_, K> {
        let mut iter = OrdSetIter {
            stack: [None; ITER_STACK_CAP],
            top: 0,
        };
        iter.push_left(self.root.as_deref());
        iter
    }
}

struct OrdSetIter<'a, K: Copy> {
    stack: [Option<&'a Node<K>>; ITER_STACK_CAP],
    top: usize,
}

impl<'a, K: Copy> OrdSetIter<'a, K> {
    #[inline]
    fn push_left(&mut self, mut cur: Option<&'a Node<K>>) {
        while let Some(node) = cur {
            if self.top < ITER_STACK_CAP {
                self.stack[self.top] = Some(node);
                self.top += 1;
            }
            cur = node.left.as_deref();
        }
    }
}

impl<K: Copy> Iterator for OrdSetIter<'_, K> {
    type Item = K;

    #[inline]
    fn next(&mut self) -> Option<Self::Item> {
        if self.top == 0 {
            return None;
        }
        self.top -= 1;
        let node = self.stack[self.top]?;
        self.push_left(node.right.as_deref());
        Some(node.key)
    }
}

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

impl OverflowSample {
    #[inline]
    pub(super) fn same_membership(&self, other: &Self) -> bool {
        self.side == other.side
            && self.slot == other.slot
            && self.member_tag == other.member_tag
            && (Arc::ptr_eq(&self.models, &other.models)
                || self.models.as_ref() == other.models.as_ref())
    }

    #[inline]
    pub(super) fn same_values(&self, other: &Self) -> bool {
        self.kv_permille == other.kv_permille
            && self.reported_load == other.reported_load
            && self.local_overflow == other.local_overflow
    }
}

/// Ordered pressure and local-overflow candidate index for one `(model, side)` pool.
#[derive(Clone, Default)]
pub struct OverflowSideIndex {
    count: u32,
    xor: u64,
    sum: u64,
    by_kv: PersistentOrdSet<(u16, NonZeroU32)>,
    by_load: PersistentOrdSet<(u32, NonZeroU32)>,
    targets_by_kv: PersistentOrdSet<(u16, u32, NonZeroU32)>,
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
        match sample.side {
            OverflowSide::Decode => {
                self.by_kv.insert((sample.kv_permille, sample.slot));
            }
            OverflowSide::Prefill => {
                self.by_load.insert((sample.reported_load, sample.slot));
            }
        }
        if sample.local_overflow {
            self.targets_by_kv
                .insert((sample.kv_permille, sample.reported_load, sample.slot));
        }
    }

    fn sub(&mut self, sample: &OverflowSample) {
        self.count = self.count.saturating_sub(1);
        self.xor ^= sample.member_tag;
        self.sum = self.sum.wrapping_sub(sample.member_tag);
        match sample.side {
            OverflowSide::Decode => {
                self.by_kv.remove((sample.kv_permille, sample.slot));
            }
            OverflowSide::Prefill => {
                self.by_load.remove((sample.reported_load, sample.slot));
            }
        }
        if sample.local_overflow {
            self.targets_by_kv
                .remove((sample.kv_permille, sample.reported_load, sample.slot));
        }
    }

    fn update_in_place(&mut self, old: &OverflowSample, new: &OverflowSample) {
        match new.side {
            OverflowSide::Decode => {
                if old.kv_permille != new.kv_permille {
                    self.by_kv.remove((old.kv_permille, old.slot));
                    self.by_kv.insert((new.kv_permille, new.slot));
                }
            }
            OverflowSide::Prefill => {
                if old.reported_load != new.reported_load {
                    self.by_load.remove((old.reported_load, old.slot));
                    self.by_load.insert((new.reported_load, new.slot));
                }
            }
        }
        let target_changed = old.local_overflow != new.local_overflow
            || (new.local_overflow
                && (old.kv_permille != new.kv_permille || old.reported_load != new.reported_load));
        if target_changed {
            if old.local_overflow {
                self.targets_by_kv
                    .remove((old.kv_permille, old.reported_load, old.slot));
            }
            if new.local_overflow {
                self.targets_by_kv
                    .insert((new.kv_permille, new.reported_load, new.slot));
            }
        }
    }

    /// Scored decode members ordered by ascending `(kv_usage_permille, slot)`.
    #[inline]
    pub fn by_kv(&self) -> impl Iterator<Item = (u16, NonZeroU32)> + '_ {
        self.by_kv.iter()
    }

    /// Scored prefill members ordered by ascending `(running + queued, slot)`.
    #[inline]
    pub fn by_load(&self) -> impl Iterator<Item = (u32, NonZeroU32)> + '_ {
        self.by_load.iter()
    }

    /// Scored `supports_local_overflow=true` members ordered by ascending
    /// `(kv_usage_permille, running + queued, slot)`.
    #[inline]
    pub fn targets_by_kv(&self) -> impl Iterator<Item = (u16, u32, NonZeroU32)> + '_ {
        self.targets_by_kv.iter()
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

    pub(super) fn replace(&mut self, old: &OverflowSample, new: &OverflowSample) {
        if std::ptr::eq(old, new) {
            return;
        }
        if old.same_membership(new) {
            if old.same_values(new) {
                return;
            }
            for model in new.models.iter() {
                if let Some(bucket) = self.by_model.get_mut(model.as_ref()) {
                    bucket.side_mut(new.side).update_in_place(old, new);
                }
            }
            return;
        }
        self.remove(old);
        self.insert(new);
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

#[cfg(test)]
mod tests {
    use std::collections::HashSet;

    use super::*;

    fn collect_ptrs<K: Copy>(node: Option<&Node<K>>, out: &mut HashSet<usize>) {
        if let Some(n) = node {
            out.insert(std::ptr::from_ref(n) as usize);
            collect_ptrs(n.left.as_deref(), out);
            collect_ptrs(n.right.as_deref(), out);
        }
    }

    fn assert_avl_valid<K: Copy + Ord + std::fmt::Debug>(node: Option<&Node<K>>) -> u8 {
        let Some(n) = node else {
            return 0;
        };
        let lh = assert_avl_valid(n.left.as_deref());
        let rh = assert_avl_valid(n.right.as_deref());
        assert_eq!(n.height, 1 + lh.max(rh));
        assert!((i16::from(lh) - i16::from(rh)).abs() <= 1);
        if let Some(l) = n.left.as_deref() {
            assert!(l.key < n.key);
        }
        if let Some(r) = n.right.as_deref() {
            assert!(n.key < r.key);
        }
        n.height
    }

    #[test]
    fn persistent_ord_set_maintains_order_balance_and_structural_sharing() {
        let mut set = PersistentOrdSet::default();
        for i in 1u32..=512 {
            let kv = ((i * 37) % 1000) as u16;
            assert!(set.insert((kv, NonZeroU32::new(i).unwrap())));
        }
        assert!(!set.insert((37, NonZeroU32::new(1).unwrap())));
        assert_eq!(set.len(), 512);
        assert_avl_valid(set.root.as_deref());

        let held = set.clone();
        let mut held_ptrs = HashSet::new();
        collect_ptrs(held.root.as_deref(), &mut held_ptrs);
        assert_eq!(held_ptrs.len(), 512);

        // Single-worker update while a reader retains `held` must share almost every subtree.
        assert!(set.remove((37, NonZeroU32::new(1).unwrap())));
        assert!(set.insert((999, NonZeroU32::new(1).unwrap())));
        assert_eq!(set.len(), 512);
        assert_avl_valid(set.root.as_deref());

        let mut next_ptrs = HashSet::new();
        collect_ptrs(set.root.as_deref(), &mut next_ptrs);
        let shared = held_ptrs.intersection(&next_ptrs).count();
        let max_path_copies = usize::from(node_height(held.root.as_deref())) * 4;
        assert!(
            shared >= 512 - max_path_copies,
            "expected structural sharing (>= {}), got {shared} shared nodes",
            512 - max_path_copies
        );

        let held_items: Vec<_> = held.iter().collect();
        let next_items: Vec<_> = set.iter().collect();
        assert!(held_items.windows(2).all(|w| w[0] < w[1]));
        assert!(next_items.windows(2).all(|w| w[0] < w[1]));
        assert!(held_items.contains(&(37, NonZeroU32::new(1).unwrap())));
        assert!(!held_items.contains(&(999, NonZeroU32::new(1).unwrap())));
        assert!(!next_items.contains(&(37, NonZeroU32::new(1).unwrap())));
        assert!(next_items.contains(&(999, NonZeroU32::new(1).unwrap())));

        for item in next_items {
            assert!(set.remove(item));
        }
        assert_eq!(set.len(), 0);
        assert!(set.root.is_none());
    }

    #[test]
    fn overflow_pools_replace_shares_root_on_noop_and_updates_only_changed_side() {
        let models: Arc<[Arc<str>]> = Arc::from([Arc::from("m")]);
        let mut pools = OverflowPools::default();
        let mut samples = Vec::new();
        for i in 1u32..=256 {
            let sample = OverflowSample {
                side: OverflowSide::Decode,
                models: Arc::clone(&models),
                member_tag: u64::from(i),
                slot: NonZeroU32::new(i).unwrap(),
                kv_permille: ((i * 17) % 1000) as u16,
                reported_load: i % 5,
                local_overflow: true,
            };
            pools.insert(&sample);
            samples.push(sample);
        }
        let held = pools.clone();

        // Identical sample must leave the persistent tree roots pointer-identical.
        let mut noop = held.clone();
        noop.replace(&samples[0], &samples[0]);
        let held_bucket = held.by_model.get("m").unwrap();
        let noop_bucket = noop.by_model.get("m").unwrap();
        assert!(Arc::ptr_eq(
            held_bucket.decode.by_kv.root.as_ref().unwrap(),
            noop_bucket.decode.by_kv.root.as_ref().unwrap()
        ));
        assert!(Arc::ptr_eq(
            held_bucket.decode.targets_by_kv.root.as_ref().unwrap(),
            noop_bucket.decode.targets_by_kv.root.as_ref().unwrap()
        ));

        // Load-only change on Decode must share `by_kv` root and structurally share `targets_by_kv`.
        let mut load_only = held.clone();
        let mut updated = samples[0].clone();
        updated.reported_load = 42;
        load_only.replace(&samples[0], &updated);
        let load_bucket = load_only.by_model.get("m").unwrap();
        assert!(Arc::ptr_eq(
            held_bucket.decode.by_kv.root.as_ref().unwrap(),
            load_bucket.decode.by_kv.root.as_ref().unwrap()
        ));
        let mut old_ptrs = HashSet::new();
        let mut new_ptrs = HashSet::new();
        collect_ptrs(
            held_bucket.decode.targets_by_kv.root.as_deref(),
            &mut old_ptrs,
        );
        collect_ptrs(
            load_bucket.decode.targets_by_kv.root.as_deref(),
            &mut new_ptrs,
        );
        assert!(old_ptrs.intersection(&new_ptrs).count() >= 220);
    }
}

//! Persistent string-keyed map whose snapshots clone in O(1); a write copies only the nodes on the
//! changed key's path, and unshared nodes mutate in place.

#[cfg(any(test, feature = "test-util"))]
use std::cell::Cell;
use std::{hash::BuildHasher, sync::Arc};

use rustc_hash::FxBuildHasher;

use crate::sync_barrier::SyncArc;

const BITS: u32 = 4;
const ARITY: usize = 1 << BITS;
const MASK: usize = ARITY - 1;
const MAX_DEPTH: usize = (u64::BITS / BITS) as usize;

#[cfg(any(test, feature = "test-util"))]
thread_local!(pub static URL_LOOKUPS: Cell<usize> = const { Cell::new(0) });

#[inline]
fn hash_key(key: &str) -> u64 {
    let mut hash = FxBuildHasher.hash_one(key);
    hash ^= hash >> 33;
    hash = hash.wrapping_mul(0xff51_afd7_ed55_8ccd);
    hash ^= hash >> 33;
    hash
}

#[inline]
fn branch_index(hash: u64, shift: u32) -> usize {
    ((hash >> shift) as usize) & MASK
}

#[derive(Clone)]
struct Leaf<V> {
    hash: u64,
    key: Arc<str>,
    value: V,
}

#[derive(Clone)]
struct Collision<V> {
    hash: u64,
    entries: Vec<(Arc<str>, V)>,
}

type Children<V> = [Option<Arc<Node<V>>>; ARITY];

#[derive(Clone)]
enum Node<V> {
    Branch(Children<V>),
    Leaf(Leaf<V>),
    Collision(Collision<V>),
}

fn leaf_node<V>(hash: u64, key: Arc<str>, value: V) -> Arc<Node<V>> {
    Arc::new(Node::Leaf(Leaf { hash, key, value }))
}

fn collision_node<V>(hash: u64, entries: Vec<(Arc<str>, V)>) -> Arc<Node<V>> {
    Arc::new(Node::Collision(Collision { hash, entries }))
}

fn clone_branch_with<V>(
    children: &[Option<Arc<Node<V>>>; ARITY],
    idx: usize,
    replacement: Option<Arc<Node<V>>>,
) -> Arc<Node<V>> {
    let mut next = std::array::from_fn(|i| if i == idx { None } else { children[i].clone() });
    next[idx] = replacement;
    Arc::new(Node::Branch(next))
}

pub(super) struct PersistentMap<V> {
    root: Option<SyncArc<Node<V>>>,
    len: usize,
}

impl<V> Default for PersistentMap<V> {
    fn default() -> Self {
        Self { root: None, len: 0 }
    }
}

impl<V> Clone for PersistentMap<V> {
    fn clone(&self) -> Self {
        Self {
            root: self.root.clone(),
            len: self.len,
        }
    }
}

#[cfg(any(test, feature = "test-util"))]
impl<V: Clone + Send + Sync + 'static> FromIterator<(Arc<str>, V)> for PersistentMap<V> {
    fn from_iter<I: IntoIterator<Item = (Arc<str>, V)>>(iter: I) -> Self {
        let mut map = Self::default();
        for (key, value) in iter {
            map.upsert(&key, value, |_| {});
        }
        map
    }
}

impl<V> PersistentMap<V> {
    #[inline]
    pub(super) fn len(&self) -> usize {
        self.len
    }

    #[inline]
    pub(super) fn is_empty(&self) -> bool {
        self.len == 0
    }

    #[inline]
    pub(super) fn get(&self, key: &str) -> Option<&V> {
        #[cfg(any(test, feature = "test-util"))]
        URL_LOOKUPS.set(URL_LOOKUPS.get() + 1);
        Some(get_in(self.root.as_deref()?, hash_key(key), key)?.1)
    }

    #[inline]
    pub(super) fn contains_key(&self, key: &str) -> bool {
        self.root
            .as_deref()
            .is_some_and(|r| get_in(r, hash_key(key), key).is_some())
    }

    #[inline]
    pub(super) fn key(&self, key: &str) -> Option<Arc<str>> {
        Some(Arc::clone(
            get_in(self.root.as_deref()?, hash_key(key), key)?.0,
        ))
    }

    #[cfg(test)]
    fn get_hashed(&self, hash: u64, key: &str) -> Option<&V> {
        Some(get_in(self.root.as_deref()?, hash, key)?.1)
    }
}

impl<V: Clone + Send + Sync + 'static> PersistentMap<V> {
    fn with_root<R>(&mut self, f: impl FnOnce(&mut Option<Arc<Node<V>>>) -> R) -> R {
        struct Restore<'a, V: Send + Sync + 'static> {
            slot: &'a mut Option<SyncArc<Node<V>>>,
            root: Option<Arc<Node<V>>>,
        }
        impl<V: Send + Sync + 'static> Drop for Restore<'_, V> {
            fn drop(&mut self) {
                *self.slot = self.root.take().map(SyncArc::from_arc);
            }
        }
        let mut guard = Restore {
            root: self.root.take().map(SyncArc::into_arc),
            slot: &mut self.root,
        };
        f(&mut guard.root)
    }

    pub(super) fn get_mut(&mut self, key: &str) -> Option<&mut V> {
        self.get_mut_hashed(hash_key(key), key)
    }

    fn get_mut_hashed(&mut self, hash: u64, key: &str) -> Option<&mut V> {
        let root = self.root.as_mut()?;
        let mut remaining = hash;
        if root.strong_count() != 1 {
            get_in_shifted(root, hash, remaining, key)?;
            let cloned = (**root).clone();
            *root = SyncArc::from_arc(Arc::new(cloned));
        }
        let mut cur = match root.get_mut()? {
            Node::Branch(children) => {
                let next = children[(remaining as usize) & MASK].as_mut()?;
                remaining >>= BITS;
                next
            }
            Node::Leaf(leaf) => {
                return (leaf.hash == hash && &*leaf.key == key).then_some(&mut leaf.value);
            }
            Node::Collision(bucket) => {
                return (bucket.hash == hash)
                    .then(|| {
                        bucket
                            .entries
                            .iter_mut()
                            .find(|(k, _)| &**k == key)
                            .map(|(_, value)| value)
                    })
                    .flatten();
            }
        };
        loop {
            if Arc::strong_count(cur) != 1 {
                get_in_shifted(cur, hash, remaining, key)?;
                return get_mut_present(cur, remaining, key);
            }
            match Arc::make_mut(cur) {
                Node::Branch(children) => {
                    cur = children[(remaining as usize) & MASK].as_mut()?;
                    remaining >>= BITS;
                }
                Node::Leaf(leaf) => {
                    return (leaf.hash == hash && &*leaf.key == key).then_some(&mut leaf.value);
                }
                Node::Collision(bucket) => {
                    return (bucket.hash == hash)
                        .then(|| {
                            bucket
                                .entries
                                .iter_mut()
                                .find(|(k, _)| &**k == key)
                                .map(|(_, value)| value)
                        })
                        .flatten();
                }
            }
        }
    }

    pub(super) fn upsert(&mut self, key: &str, value: V, mut on_replace: impl FnMut(&V)) {
        self.upsert_hashed(hash_key(key), key, value, &mut on_replace);
    }

    fn upsert_hashed(&mut self, hash: u64, key: &str, value: V, on_replace: &mut impl FnMut(&V)) {
        if self.with_root(|root| upsert_node(root, hash, key, value, 0, on_replace)) {
            self.len += 1;
        }
    }

    pub(super) fn remove(&mut self, key: &str) -> bool {
        self.remove_hashed(hash_key(key), key)
    }

    fn remove_hashed(&mut self, hash: u64, key: &str) -> bool {
        if !self.with_root(|root| remove_node(root, hash, hash, key)) {
            return false;
        }
        self.len -= 1;
        true
    }

    pub(super) fn retain(&mut self, mut keep: impl FnMut(&Arc<str>, &mut V) -> bool) {
        let mut removed = 0usize;
        self.with_root(|root| retain_node(root, &mut keep, &mut removed));
        self.len -= removed;
    }
}

#[inline]
fn get_in<'a, V>(node: &'a Node<V>, hash: u64, key: &str) -> Option<(&'a Arc<str>, &'a V)> {
    get_in_shifted(node, hash, hash, key)
}

#[inline]
fn get_in_shifted<'a, V>(
    mut node: &'a Node<V>,
    hash: u64,
    mut remaining: u64,
    key: &str,
) -> Option<(&'a Arc<str>, &'a V)> {
    loop {
        match node {
            Node::Branch(children) => {
                node = children[(remaining as usize) & MASK].as_deref()?;
                remaining >>= BITS;
            }
            Node::Leaf(leaf) => {
                return (leaf.hash == hash && &*leaf.key == key)
                    .then_some((&leaf.key, &leaf.value));
            }
            Node::Collision(bucket) => {
                return (bucket.hash == hash)
                    .then(|| {
                        bucket
                            .entries
                            .iter()
                            .find(|(k, _)| &**k == key)
                            .map(|(k, value)| (k, value))
                    })
                    .flatten();
            }
        }
    }
}

fn upsert_node<V: Clone>(
    slot: &mut Option<Arc<Node<V>>>,
    hash: u64,
    key: &str,
    value: V,
    shift: u32,
    on_replace: &mut impl FnMut(&V),
) -> bool {
    let Some(existing) = slot else {
        *slot = Some(leaf_node(hash, Arc::from(key), value));
        return true;
    };
    match Arc::get_mut(existing) {
        Some(Node::Branch(children)) => {
            let idx = branch_index(hash, shift);
            upsert_node(
                &mut children[idx],
                hash,
                key,
                value,
                shift + BITS,
                on_replace,
            )
        }
        Some(Node::Leaf(leaf)) if leaf.hash == hash && &*leaf.key == key => {
            on_replace(&leaf.value);
            leaf.value = value;
            false
        }
        Some(Node::Collision(bucket)) if bucket.hash == hash => {
            if let Some((_, old)) = bucket.entries.iter_mut().find(|(k, _)| &**k == key) {
                on_replace(old);
                *old = value;
                false
            } else {
                bucket.entries.push((Arc::from(key), value));
                true
            }
        }
        _ => {
            let (next, inserted) = upsert_shared(existing, hash, key, value, shift, on_replace);
            *slot = Some(next);
            inserted
        }
    }
}

fn upsert_shared<V: Clone>(
    existing: &Arc<Node<V>>,
    hash: u64,
    key: &str,
    value: V,
    shift: u32,
    on_replace: &mut impl FnMut(&V),
) -> (Arc<Node<V>>, bool) {
    match existing.as_ref() {
        Node::Branch(children) => {
            let idx = branch_index(hash, shift);
            let (new_child, inserted) = match &children[idx] {
                Some(child) => upsert_shared(child, hash, key, value, shift + BITS, on_replace),
                None => (leaf_node(hash, Arc::from(key), value), true),
            };
            (clone_branch_with(children, idx, Some(new_child)), inserted)
        }
        Node::Leaf(leaf) if leaf.hash == hash && &*leaf.key == key => {
            on_replace(&leaf.value);
            (leaf_node(hash, Arc::clone(&leaf.key), value), false)
        }
        Node::Leaf(leaf) if leaf.hash == hash => (
            collision_node(
                hash,
                vec![
                    (Arc::clone(&leaf.key), leaf.value.clone()),
                    (Arc::from(key), value),
                ],
            ),
            true,
        ),
        Node::Collision(bucket) if bucket.hash == hash => {
            let mut entries = bucket.entries.clone();
            let inserted = if let Some((_, old)) = entries.iter_mut().find(|(k, _)| &**k == key) {
                on_replace(old);
                *old = value;
                false
            } else {
                entries.push((Arc::from(key), value));
                true
            };
            (collision_node(hash, entries), inserted)
        }
        Node::Leaf(Leaf { hash: other, .. }) | Node::Collision(Collision { hash: other, .. }) => (
            split_nodes(
                Arc::clone(existing),
                *other,
                leaf_node(hash, Arc::from(key), value),
                hash,
                shift,
            ),
            true,
        ),
    }
}

fn split_nodes<V>(
    a: Arc<Node<V>>,
    a_hash: u64,
    b: Arc<Node<V>>,
    b_hash: u64,
    shift: u32,
) -> Arc<Node<V>> {
    let idx_a = branch_index(a_hash, shift);
    let idx_b = branch_index(b_hash, shift);
    let mut children: [Option<Arc<Node<V>>>; ARITY] = std::array::from_fn(|_| None);
    if idx_a == idx_b {
        children[idx_a] = Some(split_nodes(a, a_hash, b, b_hash, shift + BITS));
    } else {
        children[idx_a] = Some(a);
        children[idx_b] = Some(b);
    }
    Arc::new(Node::Branch(children))
}

#[inline]
fn get_mut_present<'a, V: Clone>(
    mut cur: &'a mut Arc<Node<V>>,
    mut remaining: u64,
    key: &str,
) -> Option<&'a mut V> {
    loop {
        match Arc::make_mut(cur) {
            Node::Branch(children) => {
                cur = children[(remaining as usize) & MASK].as_mut()?;
                remaining >>= BITS;
            }
            Node::Leaf(leaf) => return Some(&mut leaf.value),
            Node::Collision(bucket) => {
                return bucket
                    .entries
                    .iter_mut()
                    .find(|(k, _)| &**k == key)
                    .map(|(_, value)| value);
            }
        }
    }
}

fn remove_node<V: Clone>(
    slot: &mut Option<Arc<Node<V>>>,
    hash: u64,
    remaining: u64,
    key: &str,
) -> bool {
    let Some(existing) = slot else {
        return false;
    };
    match Arc::get_mut(existing) {
        Some(Node::Branch(children)) => {
            let idx = (remaining as usize) & MASK;
            if !remove_node(&mut children[idx], hash, remaining >> BITS, key) {
                return false;
            }
            collapse_branch(slot);
            true
        }
        Some(Node::Leaf(leaf)) => {
            if leaf.hash == hash && &*leaf.key == key {
                *slot = None;
                true
            } else {
                false
            }
        }
        Some(Node::Collision(bucket)) => {
            if bucket.hash != hash {
                return false;
            }
            let Some(pos) = bucket.entries.iter().position(|(k, _)| &**k == key) else {
                return false;
            };
            bucket.entries.swap_remove(pos);
            collapse_collision(slot);
            true
        }
        None => match remove_shared(existing, hash, remaining, key) {
            Some(next) => {
                *slot = next;
                true
            }
            None => false,
        },
    }
}

#[inline(never)]
fn remove_shared<V: Clone>(
    mut node: &Node<V>,
    hash: u64,
    mut remaining: u64,
    key: &str,
) -> Option<Option<Arc<Node<V>>>> {
    let mut trail: [Option<(&Children<V>, u8)>; MAX_DEPTH] = [None; MAX_DEPTH];
    let mut depth = 0usize;
    let mut replacement = loop {
        match node {
            Node::Branch(children) => {
                let idx = (remaining as usize) & MASK;
                let child = children[idx].as_deref()?;
                trail[depth] = Some((children, idx as u8));
                depth += 1;
                node = child;
                remaining >>= BITS;
            }
            Node::Leaf(leaf) => {
                if leaf.hash == hash && &*leaf.key == key {
                    break None;
                }
                return None;
            }
            Node::Collision(bucket) => {
                break remove_collision_shared(bucket, hash, key)?;
            }
        }
    };
    for (children, idx) in trail[..depth].iter().rev().flatten().copied() {
        replacement = Some(branch_after_remove(children, usize::from(idx), replacement));
    }
    Some(replacement)
}

#[cold]
#[inline(never)]
fn remove_collision_shared<V: Clone>(
    bucket: &Collision<V>,
    hash: u64,
    key: &str,
) -> Option<Option<Arc<Node<V>>>> {
    if bucket.hash != hash {
        return None;
    }
    let pos = bucket.entries.iter().position(|(k, _)| &**k == key)?;
    let mut entries = bucket.entries.clone();
    entries.swap_remove(pos);
    let next = if entries.len() == 1 {
        let (k, v) = entries.pop()?;
        leaf_node(bucket.hash, k, v)
    } else {
        collision_node(bucket.hash, entries)
    };
    Some(Some(next))
}

#[inline]
fn branch_after_remove<V>(
    children: &Children<V>,
    idx: usize,
    replacement: Option<Arc<Node<V>>>,
) -> Arc<Node<V>> {
    if matches!(replacement.as_deref(), Some(Node::Branch(_))) {
        return clone_branch_with(children, idx, replacement);
    }
    let mut other: Option<&Arc<Node<V>>> = None;
    for (i, child) in children.iter().enumerate() {
        if i == idx {
            continue;
        }
        if let Some(c) = child.as_ref() {
            if other.is_some() {
                return clone_branch_with(children, idx, replacement);
            }
            other = Some(c);
        }
    }
    match (other, replacement) {
        (Some(c), None) if !matches!(c.as_ref(), Node::Branch(_)) => Arc::clone(c),
        (None, Some(c)) => c,
        (_, replacement) => clone_branch_with(children, idx, replacement),
    }
}

fn retain_node<V: Clone>(
    slot: &mut Option<Arc<Node<V>>>,
    keep: &mut impl FnMut(&Arc<str>, &mut V) -> bool,
    removed: &mut usize,
) {
    let Some(existing) = slot else {
        return;
    };
    match Arc::make_mut(existing) {
        Node::Branch(children) => {
            for child in children.iter_mut() {
                retain_node(child, keep, removed);
            }
            collapse_branch(slot);
        }
        Node::Leaf(leaf) => {
            if !keep(&leaf.key, &mut leaf.value) {
                *slot = None;
                *removed += 1;
            }
        }
        Node::Collision(bucket) => {
            let before = bucket.entries.len();
            bucket.entries.retain_mut(|(k, v)| keep(k, v));
            *removed += before - bucket.entries.len();
            collapse_collision(slot);
        }
    }
}

fn collapse_branch<V>(slot: &mut Option<Arc<Node<V>>>) {
    let only = match slot.as_deref() {
        Some(Node::Branch(children)) => {
            let mut iter = children.iter().enumerate().filter(|(_, c)| c.is_some());
            match (iter.next(), iter.next()) {
                (None, _) => None,
                (Some((_, Some(c))), None) if matches!(c.as_ref(), Node::Branch(_)) => return,
                (Some((idx, _)), None) => Some(idx),
                _ => return,
            }
        }
        _ => return,
    };
    match only {
        None => *slot = None,
        Some(idx) => {
            if let Some(Node::Branch(children)) = slot.as_mut().and_then(Arc::get_mut) {
                *slot = children[idx].take();
            }
        }
    }
}

fn collapse_collision<V>(slot: &mut Option<Arc<Node<V>>>) {
    let Some(node) = slot.as_mut().and_then(Arc::get_mut) else {
        return;
    };
    let Node::Collision(bucket) = node else {
        return;
    };
    match bucket.entries.len() {
        0 => *slot = None,
        1 => {
            if let Some((key, value)) = bucket.entries.pop() {
                *node = Node::Leaf(Leaf {
                    hash: bucket.hash,
                    key,
                    value,
                });
            }
        }
        _ => {}
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shared_snapshots_preserve_old_values_and_share_untouched_subtrees() {
        let mut map: PersistentMap<u64> = (0..512u64)
            .map(|i| (Arc::<str>::from(format!("http://w{i}:8080")), i))
            .collect();
        assert_eq!(map.len(), 512);
        let snap1 = map.clone();

        let mut replaced = None;
        map.upsert("http://w42:8080", 9_999, |old| replaced = Some(*old));
        assert_eq!(replaced, Some(42));
        assert_eq!(snap1.get("http://w42:8080"), Some(&42));
        assert_eq!(map.get("http://w42:8080"), Some(&9_999));

        if let (Some(Node::Branch(old_root)), Some(Node::Branch(new_root))) =
            (snap1.root.as_deref(), map.root.as_deref())
        {
            let shared = old_root
                .iter()
                .zip(new_root.iter())
                .filter(|(a, b)| matches!((a, b), (Some(a), Some(b)) if Arc::ptr_eq(a, b)))
                .count();
            assert_eq!(shared, ARITY - 1);
        } else {
            panic!("expected branch roots at 512 entries");
        }

        let snap2 = map.clone();
        *map.get_mut("http://w100:8080").expect("present") = 7_777;
        assert_eq!(snap1.get("http://w100:8080"), Some(&100));
        assert_eq!(snap2.get("http://w100:8080"), Some(&100));
        assert_eq!(map.get("http://w100:8080"), Some(&7_777));

        let snap3 = map.clone();
        assert!(map.remove("http://w0:8080"));
        assert!(!map.remove("http://missing:8080"));
        assert_eq!(map.len(), 511);
        assert_eq!(snap3.len(), 512);
        assert_eq!(snap3.get("http://w0:8080"), Some(&0));
        assert_eq!(map.get("http://w0:8080"), None);

        let snap4 = map.clone();
        map.retain(|_, v| *v % 2 == 0);
        assert_eq!(snap4.get("http://w1:8080"), Some(&1));
        assert!(map.get("http://w1:8080").is_none());
        assert_eq!(map.get("http://w2:8080"), Some(&2));
    }

    #[test]
    fn handles_identical_and_high_bit_colliding_hashes() {
        let mut map = PersistentMap::default();
        // Exact 64-bit collision across three keys, plus one differing only at bit 63.
        let h = 0x1234_5678_9abc_def0_u64;
        let h_msb = h ^ (1u64 << 63);
        map.upsert_hashed(h, "a", 1u64, &mut |_| {});
        map.upsert_hashed(h, "b", 2u64, &mut |_| {});
        map.upsert_hashed(h, "c", 3u64, &mut |_| {});
        map.upsert_hashed(h_msb, "d", 4u64, &mut |_| {});
        assert_eq!(map.len(), 4);

        let snap = map.clone();
        let mut old = None;
        map.upsert_hashed(h, "b", 20u64, &mut |prev| old = Some(*prev));
        assert_eq!(old, Some(2));
        assert_eq!(snap.get_hashed(h, "b"), Some(&2));
        assert_eq!(map.get_hashed(h, "b"), Some(&20));
        assert_eq!(map.get_hashed(h_msb, "d"), Some(&4));

        assert!(map.remove_hashed(h, "a"));
        assert!(map.remove_hashed(h, "c"));
        assert_eq!(map.get_hashed(h, "b"), Some(&20));
        assert_eq!(snap.get_hashed(h, "a"), Some(&1));
        assert!(map.remove_hashed(h, "b"));
        assert!(map.remove_hashed(h_msb, "d"));
        assert!(map.is_empty());
        assert!(map.root.is_none());
    }

    #[test]
    fn removing_all_entries_collapses_root_to_none() {
        let mut map: PersistentMap<u64> = (0..128u64)
            .map(|i| (Arc::<str>::from(format!("http://w{i}:8080")), i))
            .collect();
        let held = map.clone();
        for i in 0..128u64 {
            assert!(map.remove(&format!("http://w{i}:8080")));
        }
        assert!(map.is_empty());
        assert!(map.root.is_none());
        assert_eq!(held.len(), 128);
        assert_eq!(held.get("http://w127:8080"), Some(&127));
    }

    #[test]
    fn unshared_snapshot_sharing_subtrees_with_older_snapshot_preserves_older_snapshot() {
        let s1: PersistentMap<u64> = (0..64u64)
            .map(|i| (Arc::<str>::from(format!("http://w{i}:8080")), i))
            .collect();
        let held_s1 = s1.clone();
        let mut s2 = s1;
        s2.upsert("http://w0:8080", 100, |_| {});
        s2.upsert("http://w63:8080", 200, |_| {});
        assert_eq!(held_s1.get("http://w0:8080"), Some(&0));
        assert_eq!(held_s1.get("http://w63:8080"), Some(&63));
        assert_eq!(s2.get("http://w0:8080"), Some(&100));
        assert_eq!(s2.get("http://w63:8080"), Some(&200));
    }

    #[test]
    fn shared_snapshot_misses_never_clone_root_or_shared_subtrees() {
        let mut empty: PersistentMap<u64> = PersistentMap::default();
        assert!(empty.get_mut("missing").is_none());
        assert!(!empty.remove("missing"));
        assert!(empty.root.is_none());

        let mut single: PersistentMap<u64> = PersistentMap::default();
        single.upsert_hashed(0x1234, "only", 7, &mut |_| {});
        let single_snap = single.clone();
        assert!(single.get_mut_hashed(0x1234, "other").is_none());
        assert!(single.get_mut_hashed(0x9999, "only").is_none());
        assert!(!single.remove_hashed(0x1234, "other"));
        assert!(!single.remove_hashed(0x9999, "only"));
        assert!(SyncArc::ptr_eq(
            single.root.as_ref().expect("root"),
            single_snap.root.as_ref().expect("snap root"),
        ));

        let mut map: PersistentMap<u64> = (0..512u64)
            .map(|i| (Arc::<str>::from(format!("http://w{i}:8080")), i))
            .collect();
        let snap = map.clone();
        let snap_root = snap.root.as_ref().expect("snap root").clone();

        assert!(map.get_mut("http://missing:8080").is_none());
        assert!(SyncArc::ptr_eq(
            map.root.as_ref().expect("root"),
            &snap_root
        ));
        assert!(!map.remove("http://missing:8080"));
        assert_eq!(map.len(), 512);
        assert!(SyncArc::ptr_eq(
            map.root.as_ref().expect("root"),
            &snap_root
        ));

        *map.get_mut("http://w0:8080").expect("present") = 9_000;
        let unshared_root_ptr = SyncArc::as_ptr(map.root.as_ref().expect("unshared root")) as usize;
        assert_ne!(unshared_root_ptr, SyncArc::as_ptr(&snap_root) as usize);

        let w0_slot = branch_index(hash_key("http://w0:8080"), 0);
        let shared_key = (1..512u64)
            .map(|i| format!("http://w{i}:8080"))
            .find(|k| branch_index(hash_key(k), 0) != w0_slot)
            .expect("key in another root slot");
        let shared_slot = branch_index(hash_key(&shared_key), 0);
        let miss_in_shared_slot = (0..10_000u64)
            .map(|i| format!("http://absent{i}:8080"))
            .find(|k| branch_index(hash_key(k), 0) == shared_slot)
            .expect("missing key in shared slot");

        let shared_child_before = match map.root.as_deref() {
            Some(Node::Branch(children)) => {
                Arc::as_ptr(children[shared_slot].as_ref().expect("shared child")) as usize
            }
            _ => panic!("expected branch root"),
        };

        assert!(map.get_mut(&miss_in_shared_slot).is_none());
        assert!(!map.remove(&miss_in_shared_slot));
        assert_eq!(
            SyncArc::as_ptr(map.root.as_ref().expect("root")) as usize,
            unshared_root_ptr
        );
        match map.root.as_deref() {
            Some(Node::Branch(children)) => assert_eq!(
                Arc::as_ptr(children[shared_slot].as_ref().expect("shared child")) as usize,
                shared_child_before,
            ),
            _ => panic!("expected branch root"),
        }

        let old_val = *snap.get(&shared_key).expect("in snap");
        *map.get_mut(&shared_key).expect("present") = old_val + 10_000;
        assert_eq!(
            SyncArc::as_ptr(map.root.as_ref().expect("root")) as usize,
            unshared_root_ptr
        );
        assert_eq!(snap.get(&shared_key), Some(&old_val));
        assert_eq!(map.get(&shared_key), Some(&(old_val + 10_000)));

        let second_shared_key = (1..512u64)
            .map(|i| format!("http://w{i}:8080"))
            .find(|k| branch_index(hash_key(k), 0) == shared_slot && k != &shared_key)
            .expect("second key in shared slot");
        let snap2 = map.clone();
        *map.get_mut("http://w0:8080").expect("present") = 9_001;
        let root_before_rm = SyncArc::as_ptr(map.root.as_ref().expect("root")) as usize;
        assert!(map.remove(&second_shared_key));
        assert_eq!(
            SyncArc::as_ptr(map.root.as_ref().expect("root")) as usize,
            root_before_rm
        );
        assert!(map.get(&second_shared_key).is_none());
        assert!(snap2.get(&second_shared_key).is_some());
    }

    #[test]
    fn get_mut_and_remove_cover_collisions_and_shared_branch_collapse_cases() {
        assert_eq!(MAX_DEPTH, 16);
        let h = 0xaaaa_bbbb_cccc_dddd_u64;
        let mut col = PersistentMap::default();
        col.upsert_hashed(h, "a", 1u64, &mut |_| {});
        col.upsert_hashed(h, "b", 2u64, &mut |_| {});
        col.upsert_hashed(h, "c", 3u64, &mut |_| {});

        assert!(col.get_mut_hashed(h ^ 0x10, "a").is_none());
        assert!(col.get_mut_hashed(h, "missing").is_none());
        assert!(!col.remove_hashed(h ^ 0x10, "a"));
        assert!(!col.remove_hashed(h, "missing"));
        *col.get_mut_hashed(h, "b").expect("unshared collision hit") = 20;
        assert_eq!(col.get_hashed(h, "b"), Some(&20));

        let col_snap = col.clone();
        assert!(col.get_mut_hashed(h ^ 0x10, "a").is_none());
        assert!(col.get_mut_hashed(h, "missing").is_none());
        assert!(!col.remove_hashed(h ^ 0x10, "a"));
        assert!(!col.remove_hashed(h, "missing"));
        assert!(SyncArc::ptr_eq(
            col.root.as_ref().expect("root"),
            col_snap.root.as_ref().expect("snap root"),
        ));

        *col.get_mut_hashed(h, "a").expect("shared collision hit") = 10;
        assert_eq!(col.get_hashed(h, "a"), Some(&10));
        assert_eq!(col_snap.get_hashed(h, "a"), Some(&1));

        let col_snap2 = col.clone();
        assert!(col.remove_hashed(h, "c"));
        assert!(matches!(col.root.as_deref(), Some(Node::Collision(_))));
        assert_eq!(col_snap2.get_hashed(h, "c"), Some(&3));
        let col_snap3 = col.clone();
        assert!(col.remove_hashed(h, "b"));
        assert!(matches!(col.root.as_deref(), Some(Node::Leaf(_))));
        assert_eq!(col.get_hashed(h, "a"), Some(&10));
        assert_eq!(col_snap3.get_hashed(h, "b"), Some(&20));

        let mut a = PersistentMap::default();
        a.upsert_hashed(0x01, "k1", 1u64, &mut |_| {});
        a.upsert_hashed(0x02, "k2", 2u64, &mut |_| {});
        let a_snap = a.clone();
        assert!(a.remove_hashed(0x01, "k1"));
        assert!(matches!(a.root.as_deref(), Some(Node::Leaf(_))));
        assert_eq!(a.get_hashed(0x02, "k2"), Some(&2));
        assert_eq!(a_snap.get_hashed(0x01, "k1"), Some(&1));

        let mut b = PersistentMap::default();
        b.upsert_hashed(0x11, "b1", 1u64, &mut |_| {});
        b.upsert_hashed(0x21, "b2", 2u64, &mut |_| {});
        b.upsert_hashed(0x02, "k2", 3u64, &mut |_| {});
        let b_snap = b.clone();
        assert!(b.remove_hashed(0x02, "k2"));
        assert!(matches!(b.root.as_deref(), Some(Node::Branch(_))));
        assert_eq!(b.get_hashed(0x11, "b1"), Some(&1));
        assert_eq!(b.get_hashed(0x21, "b2"), Some(&2));
        assert_eq!(b_snap.get_hashed(0x02, "k2"), Some(&3));

        let mut c = PersistentMap::default();
        c.upsert_hashed(0x100, "c1", 1u64, &mut |_| {});
        c.upsert_hashed(0x200, "c2", 2u64, &mut |_| {});
        let c_snap = c.clone();
        assert!(c.remove_hashed(0x100, "c1"));
        assert!(matches!(c.root.as_deref(), Some(Node::Leaf(_))));
        assert_eq!(c.get_hashed(0x200, "c2"), Some(&2));
        assert_eq!(c_snap.get_hashed(0x100, "c1"), Some(&1));

        let mut d = PersistentMap::default();
        d.upsert_hashed(0x10, "d1", 1u64, &mut |_| {});
        d.upsert_hashed(0x20, "d2", 2u64, &mut |_| {});
        d.upsert_hashed(0x30, "d3", 3u64, &mut |_| {});
        let d_snap = d.clone();
        assert!(d.remove_hashed(0x10, "d1"));
        assert!(matches!(d.root.as_deref(), Some(Node::Branch(_))));
        assert_eq!(d.get_hashed(0x20, "d2"), Some(&2));
        assert_eq!(d.get_hashed(0x30, "d3"), Some(&3));
        assert_eq!(d_snap.get_hashed(0x10, "d1"), Some(&1));

        let mut u = PersistentMap::default();
        u.upsert_hashed(0x55, "only", 9u64, &mut |_| {});
        assert!(!u.remove_hashed(0x65, "only"));
        assert!(!u.remove_hashed(0x55, "other"));
        assert_eq!(u.len(), 1);
        assert_eq!(u.get_hashed(0x55, "only"), Some(&9));
    }

    #[test]
    fn randomized_upsert_get_mut_remove_matches_std_hashmap_with_snapshots() {
        let mut state = 0x9e37_79b9_7f4a_7c15_u64;
        let mut next = || {
            state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
            let mut z = state;
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            z ^ (z >> 31)
        };

        let keys: Vec<String> = (0..128).map(|i| format!("http://w{i}:8080")).collect();
        let mut map: PersistentMap<u64> = PersistentMap::default();
        let mut oracle: std::collections::HashMap<String, u64> = std::collections::HashMap::new();
        let mut snapshots: Vec<(PersistentMap<u64>, std::collections::HashMap<String, u64>)> =
            Vec::new();

        for step in 0..2_000u64 {
            let idx = (next() as usize) % keys.len();
            let key = &keys[idx];
            match next() % 5 {
                0 | 1 => {
                    let val = next();
                    let mut old = None;
                    map.upsert(key, val, |prev| old = Some(*prev));
                    assert_eq!(old, oracle.insert(key.clone(), val));
                }
                2 => {
                    let val = next();
                    let got = map.get_mut(key);
                    let exp = oracle.get_mut(key);
                    match (got, exp) {
                        (Some(g), Some(e)) => {
                            assert_eq!(*g, *e);
                            *g = val;
                            *e = val;
                        }
                        (None, None) => {}
                        _ => panic!("get_mut presence mismatch at step {step} for {key}"),
                    }
                }
                3 => {
                    assert_eq!(map.remove(key), oracle.remove(key).is_some());
                }
                _ => {
                    if snapshots.len() < 16 {
                        snapshots.push((map.clone(), oracle.clone()));
                    } else {
                        let slot = (next() as usize) % snapshots.len();
                        snapshots[slot] = (map.clone(), oracle.clone());
                    }
                }
            }
            assert_eq!(map.len(), oracle.len());
            if step % 200 == 0 {
                for k in &keys {
                    assert_eq!(map.get(k), oracle.get(k));
                }
            }
        }

        for (snap, expected) in &snapshots {
            assert_eq!(snap.len(), expected.len());
            for k in &keys {
                assert_eq!(snap.get(k), expected.get(k));
            }
        }
    }

    #[test]
    fn depth_16_shared_and_partially_shared_leaf_and_collision_paths() {
        let h1 = 0x0_u64;
        let h2 = 0x1000_0000_0000_0000_u64;

        let mut full = PersistentMap::default();
        full.upsert_hashed(h1, "k1", 1u64, &mut |_| {});
        full.upsert_hashed(h2, "k2", 2u64, &mut |_| {});
        let full_snap = full.clone();
        assert!(!full.remove_hashed(h1, "missing"));
        assert!(SyncArc::ptr_eq(
            full.root.as_ref().expect("root"),
            full_snap.root.as_ref().expect("snap root"),
        ));
        assert!(full.remove_hashed(h1, "k1"));
        assert!(matches!(full.root.as_deref(), Some(Node::Leaf(_))));
        assert_eq!(full.get_hashed(h2, "k2"), Some(&2));
        assert_eq!(full_snap.get_hashed(h1, "k1"), Some(&1));

        let mut map = PersistentMap::default();
        map.upsert_hashed(h1, "k1", 1u64, &mut |_| {});
        map.upsert_hashed(h2, "k2", 2u64, &mut |_| {});
        let snap = map.clone();
        *map.get_mut_hashed(h2, "k2").expect("k2") = 20;

        assert!(map.get_mut_hashed(h1, "missing").is_none());
        assert!(!map.remove_hashed(h1, "missing"));
        *map.get_mut_hashed(h1, "k1").expect("shared depth-16 k1") = 10;
        assert_eq!(snap.get_hashed(h1, "k1"), Some(&1));
        assert_eq!(map.get_hashed(h1, "k1"), Some(&10));

        let snap2 = map.clone();
        *map.get_mut_hashed(h2, "k2").expect("k2") = 21;
        assert!(map.remove_hashed(h1, "k1"));
        assert!(matches!(map.root.as_deref(), Some(Node::Leaf(_))));
        assert_eq!(map.get_hashed(h2, "k2"), Some(&21));
        assert_eq!(snap2.get_hashed(h1, "k1"), Some(&10));

        let mut col = PersistentMap::default();
        col.upsert_hashed(h1, "a", 1u64, &mut |_| {});
        col.upsert_hashed(h1, "b", 2u64, &mut |_| {});
        col.upsert_hashed(h2, "k2", 3u64, &mut |_| {});
        let col_snap = col.clone();
        *col.get_mut_hashed(h2, "k2").expect("k2") = 30;

        assert!(col.get_mut_hashed(h1, "missing").is_none());
        assert!(!col.remove_hashed(h1, "missing"));
        assert!(col.remove_hashed(h1, "a"));
        assert_eq!(col.get_hashed(h1, "a"), None);
        assert_eq!(col.get_hashed(h1, "b"), Some(&2));
        assert_eq!(col.get_hashed(h2, "k2"), Some(&30));
        assert_eq!(col_snap.get_hashed(h1, "a"), Some(&1));
        assert_eq!(col_snap.get_hashed(h2, "k2"), Some(&3));
    }
}

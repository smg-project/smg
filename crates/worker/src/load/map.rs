//! Persistent string-keyed map whose snapshots clone in O(1); a write copies only the nodes on the
//! changed key's path, and unshared nodes mutate in place.

#[cfg(any(test, feature = "test-util"))]
use std::cell::Cell;
use std::{hash::BuildHasher, sync::Arc};

use rustc_hash::FxBuildHasher;

const BITS: u32 = 4;
const ARITY: usize = 1 << BITS;
const MASK: usize = ARITY - 1;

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

#[derive(Clone)]
enum Node<V> {
    Branch([Option<Arc<Node<V>>>; ARITY]),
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
    root: Option<Arc<Node<V>>>,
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
impl<V: Clone> FromIterator<(Arc<str>, V)> for PersistentMap<V> {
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

impl<V: Clone> PersistentMap<V> {
    pub(super) fn get_mut(&mut self, key: &str) -> Option<&mut V> {
        let hash = hash_key(key);
        get_in(self.root.as_deref()?, hash, key)?;
        let mut node = Arc::make_mut(self.root.as_mut()?);
        let mut remaining = hash;
        loop {
            match node {
                Node::Branch(children) => {
                    let child = children[(remaining as usize) & MASK].as_mut()?;
                    node = Arc::make_mut(child);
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
        if upsert_node(&mut self.root, hash, key, value, 0, on_replace) {
            self.len += 1;
        }
    }

    pub(super) fn remove(&mut self, key: &str) -> bool {
        self.remove_hashed(hash_key(key), key)
    }

    fn remove_hashed(&mut self, hash: u64, key: &str) -> bool {
        if self
            .root
            .as_deref()
            .and_then(|root| get_in(root, hash, key))
            .is_none()
        {
            return false;
        }
        remove_node(&mut self.root, hash, key, 0);
        self.len -= 1;
        true
    }

    pub(super) fn retain(&mut self, mut keep: impl FnMut(&Arc<str>, &mut V) -> bool) {
        let mut removed = 0usize;
        retain_node(&mut self.root, &mut keep, &mut removed);
        self.len -= removed;
    }
}

#[inline]
fn get_in<'a, V>(mut node: &'a Node<V>, hash: u64, key: &str) -> Option<(&'a Arc<str>, &'a V)> {
    let mut remaining = hash;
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

fn remove_node<V: Clone>(slot: &mut Option<Arc<Node<V>>>, hash: u64, key: &str, shift: u32) {
    let Some(existing) = slot else {
        return;
    };
    match Arc::make_mut(existing) {
        Node::Branch(children) => {
            let idx = branch_index(hash, shift);
            remove_node(&mut children[idx], hash, key, shift + BITS);
            collapse_branch(slot);
        }
        Node::Leaf(_) => *slot = None,
        Node::Collision(bucket) => {
            if let Some(pos) = bucket.entries.iter().position(|(k, _)| &**k == key) {
                bucket.entries.swap_remove(pos);
            }
            collapse_collision(slot);
        }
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
}

//! Persistent 64-way hash trie with O(1) snapshot clones and copy-on-write per-key updates.

use std::{
    array,
    hash::{BuildHasher, Hash},
    sync::Arc,
};

use rustc_hash::FxBuildHasher;

const BITS: u32 = 6;
const ARITY: usize = 1 << BITS;
const MASK: usize = ARITY - 1;
const BUCKET_SPLIT: usize = 4;

#[inline(always)]
fn hash_key<K: Hash>(key: &K) -> u64 {
    let x = FxBuildHasher.hash_one(key);
    x ^ (x >> 32)
}

#[derive(Clone, Debug)]
enum Slot<K, V> {
    Empty,
    One(K, V),
    Bucket(Arc<[(K, V)]>),
    Branch(Arc<Node<K, V>>),
}

type Node<K, V> = [Slot<K, V>; ARITY];

#[derive(Clone, Debug)]
pub(super) struct PersistentMap<K, V>(Option<Arc<Node<K, V>>>);

impl<K, V> Default for PersistentMap<K, V> {
    fn default() -> Self {
        Self(None)
    }
}

impl<K: Copy + Eq + Hash, V: Clone> PersistentMap<K, V> {
    pub(super) fn is_empty(&self) -> bool {
        self.0.is_none()
    }

    #[inline(always)]
    pub(super) fn get(&self, key: &K) -> Option<&V> {
        node_get(self.0.as_deref()?, hash_key(key), key)
    }

    pub(super) fn contains(&self, key: &K) -> bool {
        self.get(key).is_some()
    }

    pub(super) fn for_each(&self, f: &mut impl FnMut(&K, &V)) {
        if let Some(root) = &self.0 {
            visit(root, f);
        }
    }

    pub(super) fn insert(&mut self, key: K, value: V) {
        let root = self
            .0
            .get_or_insert_with(|| Arc::new(array::from_fn(|_| Slot::Empty)));
        insert_in(Arc::make_mut(root), hash_key(&key), 0, key, value);
    }

    pub(super) fn remove(&mut self, key: &K) {
        let h = hash_key(key);
        let Some(root) = self.0.as_mut() else { return };
        if node_get(root, h, key).is_some() && remove_in(Arc::make_mut(root), h, 0, key) {
            self.0 = None;
        }
    }
}

impl<K: Copy + Eq + Hash, V: Clone> Extend<(K, V)> for PersistentMap<K, V> {
    fn extend<T: IntoIterator<Item = (K, V)>>(&mut self, iter: T) {
        iter.into_iter().for_each(|(k, v)| self.insert(k, v));
    }
}

#[inline(always)]
fn node_get<'a, K: Eq, V>(mut node: &'a Node<K, V>, mut shifted: u64, key: &K) -> Option<&'a V> {
    loop {
        match &node[(shifted as usize) & MASK] {
            Slot::One(k, v) if k == key => return Some(v),
            Slot::One(..) | Slot::Empty => return None,
            Slot::Bucket(es) => return es.iter().find(|(k, _)| k == key).map(|(_, v)| v),
            Slot::Branch(child) => (node, shifted) = (child, shifted >> BITS),
        }
    }
}

fn visit<K, V>(node: &Node<K, V>, f: &mut impl FnMut(&K, &V)) {
    for slot in node {
        match slot {
            Slot::Empty => {}
            Slot::One(k, v) => f(k, v),
            Slot::Bucket(es) => es.iter().for_each(|(k, v)| f(k, v)),
            Slot::Branch(child) => visit(child, f),
        }
    }
}

fn insert_in<K: Copy + Eq + Hash, V: Clone>(
    node: &mut Node<K, V>,
    hash: u64,
    shift: u32,
    key: K,
    value: V,
) {
    let slot = &mut node[((hash >> shift) as usize) & MASK];
    match slot {
        Slot::Empty => *slot = Slot::One(key, value),
        Slot::One(k, v) if *k == key => *v = value,
        Slot::One(ok, ov) => *slot = Slot::Bucket(Arc::from([(*ok, ov.clone()), (key, value)])),
        Slot::Bucket(es) => {
            let pos = es.iter().position(|(k, _)| *k == key);
            if pos.is_some() || es.len() < BUCKET_SPLIT || shift + BITS >= 64 {
                let mut next = es.to_vec();
                match pos {
                    Some(p) => next[p].1 = value,
                    None => next.push((key, value)),
                }
                *es = Arc::from(next);
                return;
            }
            let mut child = array::from_fn(|_| Slot::Empty);
            for (k, v) in es.iter().cloned() {
                insert_in(&mut child, hash_key(&k), shift + BITS, k, v);
            }
            insert_in(&mut child, hash, shift + BITS, key, value);
            *slot = Slot::Branch(Arc::new(child));
        }
        Slot::Branch(child) => insert_in(Arc::make_mut(child), hash, shift + BITS, key, value),
    }
}

fn remove_in<K: Copy + Eq, V: Clone>(
    node: &mut Node<K, V>,
    hash: u64,
    shift: u32,
    key: &K,
) -> bool {
    let slot = &mut node[((hash >> shift) as usize) & MASK];
    match slot {
        Slot::One(k, _) if k == key => *slot = Slot::Empty,
        Slot::Bucket(es) => {
            if let Some(p) = es.iter().position(|(k, _)| k == key) {
                *slot = if es.len() == 2 {
                    Slot::One(es[1 - p].0, es[1 - p].1.clone())
                } else {
                    let mut next = es.to_vec();
                    next.swap_remove(p);
                    Slot::Bucket(Arc::from(next))
                };
            }
        }
        Slot::Branch(child) => {
            if remove_in(Arc::make_mut(child), hash, shift + BITS, key) {
                *slot = Slot::Empty;
            }
        }
        _ => {}
    }
    node.iter().all(|s| matches!(s, Slot::Empty))
}

#[cfg(test)]
#[path = "../../../../tests/unit/engine/framework/admission/table/tests.rs"]
mod tests;

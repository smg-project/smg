//! Persistent 64-way hash trie with O(1) snapshot clones and copy-on-write per-key updates.

use std::{
    array,
    borrow::Borrow,
    hash::{BuildHasher, Hash},
    sync::Arc,
};

use rustc_hash::FxBuildHasher;

const BITS: u32 = 6;
const ARITY: usize = 1 << BITS;
const BUCKET_SPLIT: usize = 4;

#[inline(always)]
fn hash_key<K: Hash + ?Sized>(key: &K) -> u64 {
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

impl<K: Clone + Eq + Hash, V: Clone> PersistentMap<K, V> {
    pub(super) fn is_empty(&self) -> bool {
        self.0.is_none()
    }
    #[inline(always)]
    pub(super) fn get<Q: Eq + Hash + ?Sized>(&self, key: &Q) -> Option<&V>
    where
        K: Borrow<Q>,
    {
        let (mut node, mut shifted) = (self.0.as_deref()?, hash_key(key));
        loop {
            match &node[(shifted as usize) & (ARITY - 1)] {
                Slot::One(k, v) if k.borrow() == key => return Some(v),
                Slot::One(..) | Slot::Empty => return None,
                Slot::Bucket(es) => {
                    return es.iter().find(|(k, _)| k.borrow() == key).map(|(_, v)| v)
                }
                Slot::Branch(child) => (node, shifted) = (child, shifted >> BITS),
            }
        }
    }
    pub(super) fn contains<Q: Eq + Hash + ?Sized>(&self, key: &Q) -> bool
    where
        K: Borrow<Q>,
    {
        self.get(key).is_some()
    }
    pub(super) fn for_each(&self, f: &mut impl FnMut(&K, &V)) {
        if let Some(root) = &self.0 {
            visit(root, f);
        }
    }
    pub(super) fn insert(&mut self, key: K, value: V) {
        let r = self
            .0
            .get_or_insert_with(|| Arc::new(array::from_fn(|_| Slot::Empty)));
        insert_in(Arc::make_mut(r), (hash_key(&key), 0), (key, value));
    }
    pub(super) fn remove(&mut self, key: &K) {
        if let Some(r) = self.get(key).is_some().then_some(self.0.as_mut()).flatten() {
            if remove_in(Arc::make_mut(r), (hash_key(key), 0), key) {
                self.0 = None;
            }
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

fn insert_in<K: Clone + Eq + Hash, V: Clone>(n: &mut Node<K, V>, (h, s): (u64, u32), kv: (K, V)) {
    let (key, value) = kv;
    let slot = &mut n[((h >> s) as usize) & (ARITY - 1)];
    match slot {
        Slot::Empty => *slot = Slot::One(key, value),
        Slot::One(k, v) if *k == key => *v = value,
        Slot::One(ok, ov) => {
            *slot = Slot::Bucket(Arc::from([(ok.clone(), ov.clone()), (key, value)]));
        }
        Slot::Bucket(es) => {
            if let Some(p) = es.iter().position(|(k, _)| *k == key) {
                let mut next = es.to_vec();
                next[p].1 = value;
                *es = Arc::from(next);
            } else if es.len() < BUCKET_SPLIT || s + BITS >= 64 {
                *es = es.iter().cloned().chain([(key, value)]).collect();
            } else {
                let mut child = array::from_fn(|_| Slot::Empty);
                for (k, v) in es.iter().cloned().chain([(key, value)]) {
                    insert_in(&mut child, (hash_key(&k), s + BITS), (k, v));
                }
                *slot = Slot::Branch(Arc::new(child));
            }
        }
        Slot::Branch(child) => insert_in(Arc::make_mut(child), (h, s + BITS), (key, value)),
    }
}

fn remove_in<K: Clone + Eq, V: Clone>(n: &mut Node<K, V>, (h, s): (u64, u32), key: &K) -> bool {
    let slot = &mut n[((h >> s) as usize) & (ARITY - 1)];
    match slot {
        Slot::One(k, _) if k == key => *slot = Slot::Empty,
        Slot::Bucket(es) => {
            if let Some(p) = es.iter().position(|(k, _)| k == key) {
                *slot = if es.len() == 2 {
                    Slot::One(es[1 - p].0.clone(), es[1 - p].1.clone())
                } else {
                    Slot::Bucket(es[..p].iter().chain(&es[p + 1..]).cloned().collect())
                };
            }
        }
        Slot::Branch(c) => {
            if remove_in(Arc::make_mut(c), (h, s + BITS), key) {
                *slot = Slot::Empty;
            }
        }
        _ => {}
    }
    n.iter().all(|s| matches!(s, Slot::Empty))
}

#[cfg(test)]
#[path = "../../../../tests/unit/engine/framework/admission/table/tests.rs"]
pub(super) mod tests;

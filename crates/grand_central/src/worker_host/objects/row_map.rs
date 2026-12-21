//! Persistent 16-way HAMT keyed by `WorkerId` for wait-free `ArcSwap` lookups and `O(log N)`
//! path-copied updates.

use std::{borrow::Borrow, slice, sync::Arc};

use crate::engine::view::WorkerId;

const BITS: u32 = 4;
const MASK: u64 = (1 << BITS) - 1;

/// SplitMix64 finalizer: bijection on `u64`, so distinct keys cannot collide and depth is <= 16.
fn hash_key(id: WorkerId) -> u64 {
    let mut x = id.0;
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}

#[inline]
fn bit_at(hash: u64, shift: u32) -> u16 {
    1u16 << (((hash >> shift) & MASK) as u32)
}

#[inline]
fn slot_index(bitmap: u16, bit: u16) -> usize {
    (bitmap & (bit - 1)).count_ones() as usize
}

enum Slot<V> {
    Leaf(WorkerId, Arc<V>),
    Branch(Arc<Node<V>>),
}

impl<V> Clone for Slot<V> {
    fn clone(&self) -> Self {
        match self {
            Self::Leaf(key, value) => Self::Leaf(*key, Arc::clone(value)),
            Self::Branch(child) => Self::Branch(Arc::clone(child)),
        }
    }
}

struct Node<V> {
    bitmap: u16,
    slots: Box<[Slot<V>]>,
}

impl<V> Node<V> {
    fn new(bitmap: u16, slots: Box<[Slot<V>]>) -> Arc<Self> {
        Arc::new(Self { bitmap, slots })
    }

    fn singleton(key: WorkerId, value: Arc<V>) -> Arc<Self> {
        Self::new(bit_at(hash_key(key), 0), Box::new([Slot::Leaf(key, value)]))
    }

    fn replace_slot(&self, idx: usize, slot: Slot<V>) -> Arc<Self> {
        let mut slots = self.slots.to_vec();
        slots[idx] = slot;
        Self::new(self.bitmap, slots.into_boxed_slice())
    }

    fn insert_slot(&self, idx: usize, bit: u16, slot: Slot<V>) -> Arc<Self> {
        let mut slots = self.slots.to_vec();
        slots.insert(idx, slot);
        Self::new(self.bitmap | bit, slots.into_boxed_slice())
    }

    fn remove_slot(&self, idx: usize, bit: u16) -> Arc<Self> {
        let mut slots = self.slots.to_vec();
        slots.remove(idx);
        Self::new(self.bitmap & !bit, slots.into_boxed_slice())
    }

    fn pair(a: (WorkerId, u64, Arc<V>), b: (WorkerId, u64, Arc<V>), shift: u32) -> Arc<Self> {
        let (b1, b2) = (bit_at(a.1, shift), bit_at(b.1, shift));
        if b1 == b2 {
            let child = Self::pair(a, b, shift + BITS);
            return Self::new(b1, Box::new([Slot::Branch(child)]));
        }
        let ordered = if b1 < b2 {
            [Slot::Leaf(a.0, a.2), Slot::Leaf(b.0, b.2)]
        } else {
            [Slot::Leaf(b.0, b.2), Slot::Leaf(a.0, a.2)]
        };
        Self::new(b1 | b2, Box::new(ordered))
    }

    fn insert(
        &self,
        key: WorkerId,
        hash: u64,
        shift: u32,
        val: Arc<V>,
    ) -> (Arc<Self>, Option<Arc<V>>) {
        let bit = bit_at(hash, shift);
        let idx = slot_index(self.bitmap, bit);
        if self.bitmap & bit == 0 {
            return (self.insert_slot(idx, bit, Slot::Leaf(key, val)), None);
        }
        match &self.slots[idx] {
            Slot::Leaf(k, v) if *k == key => (
                self.replace_slot(idx, Slot::Leaf(key, val)),
                Some(Arc::clone(v)),
            ),
            Slot::Leaf(k, v) => {
                let child = Self::pair(
                    (*k, hash_key(*k), Arc::clone(v)),
                    (key, hash, val),
                    shift + BITS,
                );
                (self.replace_slot(idx, Slot::Branch(child)), None)
            }
            Slot::Branch(child) => {
                let (next, old) = child.insert(key, hash, shift + BITS, val);
                (self.replace_slot(idx, Slot::Branch(next)), old)
            }
        }
    }

    fn remove_at(&self, idx: usize, bit: u16) -> Option<Slot<V>> {
        if self.slots.len() == 1 {
            return None;
        }
        if self.slots.len() == 2 {
            if let Slot::Leaf(k, v) = &self.slots[1 - idx] {
                return Some(Slot::Leaf(*k, Arc::clone(v)));
            }
        }
        Some(Slot::Branch(self.remove_slot(idx, bit)))
    }

    fn remove(&self, key: WorkerId, hash: u64, shift: u32) -> Option<(Option<Slot<V>>, Arc<V>)> {
        let bit = bit_at(hash, shift);
        if self.bitmap & bit == 0 {
            return None;
        }
        let idx = slot_index(self.bitmap, bit);
        match &self.slots[idx] {
            Slot::Leaf(k, v) => (*k == key).then(|| (self.remove_at(idx, bit), Arc::clone(v))),
            Slot::Branch(child) => {
                let (child_res, removed) = child.remove(key, hash, shift + BITS)?;
                let next = match child_res {
                    None => self.remove_at(idx, bit),
                    Some(slot @ Slot::Leaf(..)) if self.slots.len() == 1 => Some(slot),
                    Some(slot) => Some(Slot::Branch(self.replace_slot(idx, slot))),
                };
                Some((next, removed))
            }
        }
    }
}

pub(super) struct RowMap<V> {
    root: Option<Arc<Node<V>>>,
    len: usize,
}

impl<V> Clone for RowMap<V> {
    fn clone(&self) -> Self {
        Self::of(self.root.as_ref().map(Arc::clone), self.len)
    }
}

impl<V> Default for RowMap<V> {
    fn default() -> Self {
        Self { root: None, len: 0 }
    }
}

impl<V> RowMap<V> {
    fn of(root: Option<Arc<Node<V>>>, len: usize) -> Self {
        Self { root, len }
    }

    pub(super) fn len(&self) -> usize {
        self.len
    }

    pub(super) fn is_empty(&self) -> bool {
        self.len == 0
    }

    #[cfg(test)]
    pub(super) fn shares_root(&self, other: &Self) -> bool {
        match (&self.root, &other.root) {
            (None, None) => true,
            (Some(a), Some(b)) => Arc::ptr_eq(a, b),
            _ => false,
        }
    }

    pub(super) fn get<Q: Borrow<WorkerId> + ?Sized>(&self, key: &Q) -> Option<&V> {
        let key = *key.borrow();
        let mut node = self.root.as_deref()?;
        let mut hash = hash_key(key);
        loop {
            let bit = bit_at(hash, 0);
            if node.bitmap & bit == 0 {
                return None;
            }
            match &node.slots[slot_index(node.bitmap, bit)] {
                Slot::Leaf(k, v) => return (*k == key).then_some(v.as_ref()),
                Slot::Branch(child) => {
                    node = child;
                    hash >>= BITS;
                }
            }
        }
    }

    #[must_use]
    pub(super) fn insert(&self, key: WorkerId, value: Arc<V>) -> (Self, Option<Arc<V>>) {
        let Some(root) = &self.root else {
            return (Self::of(Some(Node::singleton(key, value)), 1), None);
        };
        let (next, old) = root.insert(key, hash_key(key), 0, value);
        (
            Self::of(Some(next), self.len + usize::from(old.is_none())),
            old,
        )
    }

    #[must_use]
    pub(super) fn remove(&self, key: WorkerId) -> Option<(Self, Arc<V>)> {
        let root = self.root.as_ref()?;
        let (slot, removed) = root.remove(key, hash_key(key), 0)?;
        let root = match slot {
            None => None,
            Some(Slot::Branch(node)) => Some(node),
            Some(Slot::Leaf(k, v)) => Some(Node::singleton(k, v)),
        };
        Some((Self::of(root, self.len - 1), removed))
    }

    pub(super) fn iter(&self) -> RowIter<'_, V> {
        let mut stack = Vec::with_capacity(4);
        if let Some(root) = &self.root {
            stack.push(root.slots.iter());
        }
        RowIter { stack }
    }

    pub(super) fn keys(&self) -> impl Iterator<Item = &WorkerId> {
        self.iter().map(|(key, _)| key)
    }

    #[cfg(feature = "controller")]
    pub(super) fn values(&self) -> impl Iterator<Item = &V> {
        self.iter().map(|(_, value)| value)
    }
}

impl<'a, V> IntoIterator for &'a RowMap<V> {
    type Item = (&'a WorkerId, &'a V);
    type IntoIter = RowIter<'a, V>;

    fn into_iter(self) -> Self::IntoIter {
        self.iter()
    }
}

pub(super) struct RowIter<'a, V> {
    stack: Vec<slice::Iter<'a, Slot<V>>>,
}

impl<'a, V> Iterator for RowIter<'a, V> {
    type Item = (&'a WorkerId, &'a V);

    fn next(&mut self) -> Option<Self::Item> {
        while let Some(top) = self.stack.last_mut() {
            let Some(slot) = top.next() else {
                self.stack.pop();
                continue;
            };
            match slot {
                Slot::Leaf(key, value) => return Some((key, value.as_ref())),
                Slot::Branch(child) => self.stack.push(child.slots.iter()),
            }
        }
        None
    }
}

#[cfg(test)]
#[path = "../../../tests/unit/worker_host/objects/row_map/tests.rs"]
mod tests;

use std::{
    collections::{HashMap, HashSet},
    sync::Arc,
};

use super::{bit_at, hash_key, Node, RowMap, Slot};
use crate::engine::view::WorkerId;

#[test]
fn row_map_shares_unrelated_subtrees_and_collapses_deep_collisions() {
    fn key_for_hash(mut z: u64) -> WorkerId {
        z ^= (z >> 31) ^ (z >> 62);
        z = z.wrapping_mul(0x3196_42b2_d24d_8ec3);
        z ^= z >> 27;
        z ^= z >> 54;
        z = z.wrapping_mul(0x96de_1b17_3f11_9089);
        z ^= z >> 30;
        z ^= z >> 60;
        WorkerId(z)
    }

    let empty = RowMap::<u64>::default();
    assert!(empty.is_empty());
    assert_eq!(empty.len(), 0);
    assert!(empty.get(&WorkerId(1)).is_none());
    assert!(empty.remove(WorkerId(1)).is_none());
    assert_eq!(empty.iter().count(), 0);

    let mut map = empty;
    let mut values = Vec::new();
    for i in 1..=512u64 {
        let v = Arc::new(i);
        let (next, old) = map.insert(WorkerId(i), Arc::clone(&v));
        assert!(old.is_none());
        map = next;
        values.push((WorkerId(i), v));
    }
    assert_eq!(map.len(), 512);
    assert!(!map.is_empty());
    let cloned = map.clone();
    assert!(cloned.shares_root(&map));
    assert_eq!(cloned.len(), 512);
    let seen: HashMap<WorkerId, u64> = (&map).into_iter().map(|(&k, &v)| (k, v)).collect();
    assert_eq!(seen.len(), 512);
    let key_set: HashSet<WorkerId> = map.keys().copied().collect();
    assert_eq!(key_set.len(), 512);
    #[cfg(feature = "controller")]
    {
        let value_set: HashSet<u64> = map.values().copied().collect();
        assert_eq!(value_set.len(), 512);
        assert!(value_set.contains(&1));
        assert!(value_set.contains(&512));
    }
    for (k, v) in &values {
        assert_eq!(map.get(k), Some(v.as_ref()));
        assert_eq!(cloned.get(k), Some(v.as_ref()));
        assert_eq!(seen.get(k), Some(&**v));
        assert!(key_set.contains(k));
    }
    drop(cloned);

    let mutated_key = WorkerId(10_000);
    let mutated_nibble = hash_key(mutated_key) & 0xf;
    let (after_insert, old) = map.insert(mutated_key, Arc::new(10_000));
    assert!(old.is_none());
    assert_eq!(after_insert.len(), 513);
    let mut checked_unrelated = 0usize;
    for (k, v) in &values {
        if hash_key(*k) & 0xf != mutated_nibble {
            assert_eq!(Arc::strong_count(v), 2);
            checked_unrelated += 1;
        }
    }
    assert!(checked_unrelated > 400);

    let (after_replace, old) = after_insert.insert(mutated_key, Arc::new(20_000));
    assert_eq!(old.as_deref().copied(), Some(10_000));
    assert_eq!(after_replace.len(), 513);
    assert_eq!(after_replace.get(&mutated_key).copied(), Some(20_000));
    assert!(after_replace.remove(WorkerId(99_999)).is_none());

    let (after_remove, removed) = after_replace.remove(mutated_key).expect("remove hit");
    assert_eq!(*removed, 20_000);
    assert_eq!(after_remove.len(), 512);
    assert!(after_remove.get(&mutated_key).is_none());
    drop((after_insert, after_replace, after_remove));

    let base_hash = 0x0123_4567_89ab_cdef_u64;
    let k1 = key_for_hash(base_hash);
    let k2 = key_for_hash(base_hash ^ (1 << 60));
    let k3 = key_for_hash(base_hash ^ (1 << 56));
    let k4 = key_for_hash(base_hash ^ (1 << 4));
    assert_eq!(hash_key(k1), base_hash);
    assert_eq!(hash_key(k2), base_hash ^ (1 << 60));
    assert_eq!(hash_key(k3), base_hash ^ (1 << 56));
    assert_eq!(hash_key(k4), base_hash ^ (1 << 4));
    for high in [
        1u64 << 62,
        1u64 << 63,
        (1u64 << 62) | (1u64 << 63),
        u64::MAX,
    ] {
        assert_eq!(hash_key(key_for_hash(high)), high);
    }

    let (deep, _) = RowMap::<u64>::default().insert(k1, Arc::new(1));
    let (deep, _) = deep.insert(k2, Arc::new(2));
    let (deep, _) = deep.insert(k3, Arc::new(3));
    let (deep, _) = deep.insert(k4, Arc::new(4));
    assert_eq!(deep.len(), 4);
    assert_eq!(deep.get(&k1).copied(), Some(1));
    assert_eq!(deep.get(&k2).copied(), Some(2));
    assert_eq!(deep.get(&k3).copied(), Some(3));
    assert_eq!(deep.get(&k4).copied(), Some(4));
    assert!(deep.remove(key_for_hash(base_hash ^ (2 << 60))).is_none());

    let (deep, removed) = deep.remove(k4).expect("remove sibling of branch");
    assert_eq!(*removed, 4);
    assert_eq!(deep.get(&k1).copied(), Some(1));
    assert_eq!(deep.get(&k2).copied(), Some(2));
    assert_eq!(deep.get(&k3).copied(), Some(3));

    let (deep, removed) = deep.remove(k2).expect("remove deep leaf");
    assert_eq!(*removed, 2);
    assert_eq!(deep.get(&k1).copied(), Some(1));
    assert_eq!(deep.get(&k3).copied(), Some(3));

    let (deep, removed) = deep.remove(k3).expect("collapse to singleton");
    assert_eq!(*removed, 3);
    assert_eq!(deep.len(), 1);
    assert_eq!(deep.get(&k1).copied(), Some(1));
    let root = deep.root.as_deref().expect("singleton root");
    assert_eq!(root.slots.len(), 1);
    assert!(matches!(root.slots[0], Slot::Leaf(k, _) if k == k1));

    let (deep, removed) = deep.remove(k1).expect("drain to empty");
    assert_eq!(*removed, 1);
    assert!(deep.is_empty());
    assert_eq!(deep.len(), 0);
}

#[test]
fn node_insert_slot_preserves_existing_bit_and_adds_disjoint_bit() {
    let single = Node::singleton(WorkerId(1), Arc::new(10u64));
    let bit = single.bitmap;

    let other = if bit == 1 { 2 } else { 1 };
    let idx = usize::from(other > bit);
    let added = single.insert_slot(idx, other, Slot::Leaf(WorkerId(2), Arc::new(20)));
    assert_eq!(added.bitmap, bit | other);
    assert_eq!(added.bitmap.count_ones() as usize, added.slots.len());
    assert_eq!(added.slots.len(), 2);
    assert!(matches!(&added.slots[1 - idx], Slot::Leaf(k, v) if *k == WorkerId(1) && **v == 10));
    assert!(matches!(&added.slots[idx], Slot::Leaf(k, v) if *k == WorkerId(2) && **v == 20));

    let third = 1u16
        << (0..16u32)
            .find(|s| (added.bitmap & (1u16 << s)) == 0)
            .expect("unused bit");
    let third_idx = (added.bitmap & (third - 1)).count_ones() as usize;
    let triple = added.insert_slot(third_idx, third, Slot::Leaf(WorkerId(3), Arc::new(30)));
    assert_eq!(triple.bitmap, bit | other | third);
    assert_eq!(triple.bitmap.count_ones() as usize, triple.slots.len());
    assert_eq!(triple.slots.len(), 3);
    assert!(matches!(&triple.slots[third_idx], Slot::Leaf(k, v) if *k == WorkerId(3) && **v == 30));
}

#[test]
fn node_pair_orders_less_greater_and_recursively_splits_equal_bits() {
    let lo_hash = 0x0000_0000_0000_0012_u64;
    let hi_hash = 0x0000_0000_0000_0035_u64;
    let (a, b) = (WorkerId(10), WorkerId(20));

    let asc = Node::pair((a, lo_hash, Arc::new(1u64)), (b, hi_hash, Arc::new(2)), 0);
    assert_eq!(asc.bitmap, bit_at(lo_hash, 0) | bit_at(hi_hash, 0));
    assert_eq!(asc.slots.len(), 2);
    assert!(matches!(&asc.slots[0], Slot::Leaf(k, v) if *k == a && **v == 1));
    assert!(matches!(&asc.slots[1], Slot::Leaf(k, v) if *k == b && **v == 2));

    let desc = Node::pair((a, hi_hash, Arc::new(1u64)), (b, lo_hash, Arc::new(2)), 0);
    assert_eq!(desc.bitmap, bit_at(hi_hash, 0) | bit_at(lo_hash, 0));
    assert_eq!(desc.slots.len(), 2);
    assert!(matches!(&desc.slots[0], Slot::Leaf(k, v) if *k == b && **v == 2));
    assert!(matches!(&desc.slots[1], Slot::Leaf(k, v) if *k == a && **v == 1));

    let eq_hi = 0x0000_0000_0000_0082_u64;
    let eq_lo = 0x0000_0000_0000_0012_u64;
    let nested = Node::pair((a, eq_hi, Arc::new(3u64)), (b, eq_lo, Arc::new(4)), 0);
    assert_eq!(nested.bitmap, bit_at(eq_hi, 0));
    assert_eq!(nested.slots.len(), 1);
    let Slot::Branch(child) = &nested.slots[0] else {
        panic!("equal shift nibble must recurse into a branch");
    };
    assert_eq!(child.bitmap, bit_at(eq_hi, 4) | bit_at(eq_lo, 4));
    assert_eq!(child.slots.len(), 2);
    assert!(matches!(&child.slots[0], Slot::Leaf(k, v) if *k == b && **v == 4));
    assert!(matches!(&child.slots[1], Slot::Leaf(k, v) if *k == a && **v == 3));
}

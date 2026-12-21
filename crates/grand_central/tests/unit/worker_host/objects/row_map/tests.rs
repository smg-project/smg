use std::{collections::HashMap, sync::Arc};

use super::{hash_key, RowMap};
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
    let seen: HashMap<WorkerId, u64> = map.iter().map(|(&k, &v)| (k, v)).collect();
    assert_eq!(seen.len(), 512);
    for (k, v) in &values {
        assert_eq!(map.get(k), Some(v.as_ref()));
        assert_eq!(seen.get(k), Some(&**v));
    }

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

    let (deep, removed) = deep.remove(k1).expect("drain to empty");
    assert_eq!(*removed, 1);
    assert!(deep.is_empty());
    assert_eq!(deep.len(), 0);
}

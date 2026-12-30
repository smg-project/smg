use std::{
    hash::{Hash, Hasher},
    sync::Arc,
};

use super::{PersistentMap, Slot, ARITY};
use crate::engine::view::WorkerId;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Collide(u64);

impl Hash for Collide {
    fn hash<H: Hasher>(&self, state: &mut H) {
        0x1234_5678_9abc_def0_u64.hash(state);
    }
}

pub(in super::super) fn shared_root_slots<K: Eq, V>(
    a: &PersistentMap<K, V>,
    b: &PersistentMap<K, V>,
    same: impl Fn(&V, &V) -> bool,
) -> usize {
    let (Some(ra), Some(rb)) = (a.0.as_deref(), b.0.as_deref()) else {
        return 0;
    };
    ra.iter()
        .zip(rb)
        .filter(|(a, b)| match (a, b) {
            (Slot::Branch(a), Slot::Branch(b)) => Arc::ptr_eq(a, b),
            (Slot::Bucket(a), Slot::Bucket(b)) => Arc::ptr_eq(a, b),
            (Slot::One(ka, va), Slot::One(kb, vb)) => ka == kb && same(va, vb),
            (Slot::Empty, Slot::Empty) => true,
            _ => false,
        })
        .count()
}

fn count<K: Copy + Eq + Hash, V: Clone>(map: &PersistentMap<K, V>) -> usize {
    let mut n = 0;
    map.for_each(&mut |_, _| n += 1);
    n
}

#[test]
fn shared_snapshots_preserve_old_values_and_share_untouched_root_slots() {
    let mut map: PersistentMap<WorkerId, u64> = PersistentMap::default();
    assert!(map.is_empty());
    assert!(!map.contains(&WorkerId(0)));
    map.remove(&WorkerId(0));
    assert!(map.is_empty());

    for i in 0..512_u64 {
        map.insert(WorkerId(i), i);
    }
    assert_eq!(count(&map), 512);
    let snap = map.clone();

    map.insert(WorkerId(42), 9_999);
    assert_eq!(count(&map), 512);
    assert_eq!(snap.get(&WorkerId(42)), Some(&42));
    assert_eq!(map.get(&WorkerId(42)), Some(&9_999));

    assert_eq!(shared_root_slots(&snap, &map, PartialEq::eq), ARITY - 1);

    map.remove(&WorkerId(0));
    map.remove(&WorkerId(99_999));
    assert_eq!(count(&map), 511);
    assert_eq!(count(&snap), 512);
    assert_eq!(snap.get(&WorkerId(0)), Some(&0));
    assert_eq!(map.get(&WorkerId(0)), None);
    assert!(snap.contains(&WorkerId(0)));
    assert!(!map.contains(&WorkerId(0)));
}

#[test]
fn handles_hash_collisions_splits_and_full_collapse() {
    let mut map: PersistentMap<Collide, u64> = PersistentMap::default();
    for i in 0..8_u64 {
        map.insert(Collide(i), i * 10);
    }
    assert_eq!(count(&map), 8);
    let snap = map.clone();

    map.insert(Collide(3), 333);
    assert_eq!(snap.get(&Collide(3)), Some(&30));
    assert_eq!(map.get(&Collide(3)), Some(&333));

    for i in 0..8_u64 {
        map.remove(&Collide(i));
    }
    assert!(map.is_empty());
    assert!(map.0.is_none());
    assert_eq!(count(&snap), 8);
    for i in 0..8_u64 {
        assert_eq!(snap.get(&Collide(i)), Some(&(i * 10)));
    }

    let mut wide: PersistentMap<WorkerId, u64> = PersistentMap::default();
    for i in 0..4096_u64 {
        wide.insert(WorkerId(i), i);
    }
    assert_eq!(count(&wide), 4096);
    for i in 0..4096_u64 {
        assert_eq!(wide.get(&WorkerId(i)), Some(&i));
    }
    for i in 0..4096_u64 {
        wide.remove(&WorkerId(i));
    }
    assert!(wide.is_empty());
    assert!(wide.0.is_none());
}

#[test]
fn supports_arc_str_keys_and_borrowed_str_lookups() {
    let mut map: PersistentMap<Arc<str>, Arc<u64>> = PersistentMap::default();
    for i in 0..64_u64 {
        map.insert(Arc::from(format!("model-{i}")), Arc::new(i));
    }
    let snap = map.clone();
    map.insert(Arc::from("model-extra"), Arc::new(999));

    assert!(!snap.contains("model-extra"));
    assert!(map.contains("model-extra"));
    assert_eq!(map.get("model-extra").map(|v| **v), Some(999));
    for i in 0..64_u64 {
        let name = format!("model-{i}");
        assert_eq!(snap.get(name.as_str()).map(|v| **v), Some(i));
        assert_eq!(map.get(name.as_str()).map(|v| **v), Some(i));
    }
    assert_eq!(shared_root_slots(&snap, &map, Arc::ptr_eq), ARITY - 1);

    let key: Arc<str> = Arc::from("model-extra");
    map.remove(&key);
    assert!(!map.contains("model-extra"));
}

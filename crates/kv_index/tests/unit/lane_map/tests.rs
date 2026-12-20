use rustc_hash::FxHashMap;

use super::*;

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0 = x;
        x.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }
}

fn at(n: u64) -> BlockRef {
    BlockRef {
        run: (n % 1000) as u32,
        offset: (n % 97) as u32,
    }
}

#[test]
fn matches_a_hash_map_under_random_operations() {
    let mut rng = Rng(20261005);
    let mut table = ChainBlockMap::default();
    let mut model: FxHashMap<SequenceHash, BlockRef> = FxHashMap::default();
    let key = |r: &mut Rng| {
        let n = r.next() % 6000;
        SequenceHash(if n.is_multiple_of(7) {
            n << 40
        } else {
            n.wrapping_mul(0x9E37_79B9)
        })
    };
    for step in 0..200_000u64 {
        match rng.next() % 10 {
            0..=3 => {
                let k = key(&mut rng);
                let v = at(rng.next());
                assert_eq!(
                    table.insert(k, v),
                    model.insert(k, v),
                    "insert at step {step}"
                );
            }
            4..=5 => {
                let k = key(&mut rng);
                assert_eq!(table.remove(k), model.remove(&k), "remove at step {step}");
            }
            6 => {
                let keys: Vec<SequenceHash> =
                    (0..(rng.next() % 40)).map(|_| key(&mut rng)).collect();
                let mut removed = 0usize;
                table.remove_all(&keys, |_| removed += 1);
                let expected = keys.iter().filter(|k| model.remove(k).is_some()).count();
                assert_eq!(removed, expected, "batch removal at step {step}");
            }
            7 => {
                let keys: Vec<SequenceHash> =
                    (0..(rng.next() % 60)).map(|_| key(&mut rng)).collect();
                let first = at(rng.next());
                table.insert_run(keys.iter().copied(), first, |_, _| {});
                for (index, k) in keys.iter().enumerate() {
                    model.insert(
                        *k,
                        BlockRef {
                            run: first.run,
                            offset: first.offset + index as u32,
                        },
                    );
                }
            }
            _ => {
                let k = key(&mut rng);
                assert_eq!(table.get(k), model.get(&k).copied(), "get at step {step}");
                assert_eq!(table.contains_key(k), model.contains_key(&k));
            }
        }
        assert_eq!(table.len(), model.len(), "len at step {step}");
        assert!(table.len() * 4 <= table.capacity() * 3 || table.capacity() == 0);
    }
    let mut seen: Vec<(SequenceHash, BlockRef)> = table.iter().collect();
    seen.sort_by_key(|(k, _)| k.0);
    let mut expected: Vec<(SequenceHash, BlockRef)> = model.iter().map(|(k, v)| (*k, *v)).collect();
    expected.sort_by_key(|(k, _)| k.0);
    assert_eq!(seen, expected);
    let drained: FxHashMap<SequenceHash, BlockRef> = table.into_iter().collect();
    assert_eq!(drained, model);
}

#[test]
fn probe_lengths_at_three_quarters_load() {
    let mut rng = Rng(7);
    let mut table = ChainBlockMap::default();
    let keys: Vec<SequenceHash> = (0..24_000).map(|_| SequenceHash(rng.next())).collect();
    for (index, key) in keys.iter().enumerate() {
        table.insert(*key, at(index as u64));
    }
    assert_eq!(table.capacity(), 32_768);
    let mask = table.mask();
    let mut hit = [0usize; 65];
    let mut miss = [0usize; 65];
    for key in &keys {
        let home = table.home(table.mixed(key.0));
        let found = table.probe(key.0).expect("present");
        hit[(found.wrapping_sub(home) & mask).min(64)] += 1;
    }
    for _ in 0..24_000 {
        let key = rng.next();
        let home = table.home(table.mixed(key));
        let empty = table.probe(key).expect_err("absent");
        miss[(empty.wrapping_sub(home) & mask).min(64)] += 1;
    }
    let mean = |h: &[usize; 65]| {
        h.iter().enumerate().map(|(d, n)| d * n).sum::<usize>() as f64
            / h.iter().sum::<usize>() as f64
    };
    let tail = |h: &[usize; 65], d: usize| {
        h[d..].iter().sum::<usize>() as f64 / h.iter().sum::<usize>() as f64
    };
    assert!(
        mean(&hit) < 4.0,
        "hit probe mean {:.2} (>4: {:.1}%, >16: {:.2}%)",
        mean(&hit),
        100.0 * tail(&hit, 5),
        100.0 * tail(&hit, 17)
    );
    assert!(
        mean(&miss) < 16.0,
        "insert probe mean {:.2} (>4: {:.1}%, >16: {:.2}%)",
        mean(&miss),
        100.0 * tail(&miss, 5),
        100.0 * tail(&miss, 17)
    );
}

#[test]
fn empty_map_answers_without_slots() {
    let mut table = ChainBlockMap::default();
    assert_eq!(table.capacity(), 0);
    assert!(table.get(SequenceHash(1)).is_none());
    assert!(table.remove(SequenceHash(1)).is_none());
    table.remove_all(&[SequenceHash(1), SequenceHash(2)], |_| {
        panic!("nothing to remove")
    });
    table.insert_run(std::iter::empty(), at(0), |_, _| {});
    assert!(table.is_empty());
    assert!(table.insert(SequenceHash(1), at(1)).is_none());
    assert_eq!(table.capacity(), MIN_SLOTS);
    assert_eq!(table.len(), 1);
}

#[test]
fn a_home_slot_does_not_follow_from_the_key_alone() {
    let inv = keyed::cases::inverse(0x9E37_79B9_7F4A_7C15);
    let keys: Vec<u64> = (1..=512u64).map(|j| j.wrapping_mul(inv)).collect();
    for word in keyed::cases::words(16) {
        let mut map = ChainBlockMap {
            key_xor: word,
            ..ChainBlockMap::default()
        };
        for (index, &key) in keys.iter().enumerate() {
            assert_eq!(map.insert(SequenceHash(key), at(index as u64)), None);
        }
        let homes: std::collections::HashSet<usize> =
            keys.iter().map(|&key| map.home(map.mixed(key))).collect();
        assert!(
            homes.len() * 2 > keys.len(),
            "{} homes for {} keys",
            homes.len(),
            keys.len()
        );
        for (index, &key) in keys.iter().enumerate() {
            assert_eq!(map.get(SequenceHash(key)), Some(at(index as u64)));
        }
    }
}

/// Under each of a fixed set of map words, after inserts that grow the table and removals that
/// shift it, `iter` gives back the keys that are left, each with its place, and `places` gives
/// the same places in the same order.
#[test]
fn iter_gives_back_the_keys_and_places_their_places() {
    for word in keyed::cases::words(16) {
        let mut rng = Rng(word | 1);
        let mut map = ChainBlockMap {
            key_xor: word,
            ..ChainBlockMap::default()
        };
        let mut model: FxHashMap<SequenceHash, BlockRef> = FxHashMap::default();
        let keys: Vec<SequenceHash> = [0, 1, u64::MAX, word]
            .into_iter()
            .chain((0..600).map(|_| rng.next()))
            .map(SequenceHash)
            .collect();
        for (index, &key) in keys.iter().enumerate() {
            assert_eq!(
                map.insert(key, at(index as u64)),
                model.insert(key, at(index as u64))
            );
        }
        for key in keys.iter().skip(1).step_by(3) {
            assert_eq!(map.remove(*key), model.remove(key));
        }
        let seen: Vec<(SequenceHash, BlockRef)> = map.iter().collect();
        assert_eq!(seen.len(), model.len());
        let places: Vec<BlockRef> = seen.iter().map(|&(_, place)| place).collect();
        assert_eq!(map.places().collect::<Vec<_>>(), places);
        assert_eq!(seen.into_iter().collect::<FxHashMap<_, _>>(), model);
    }
}

fn assert_table_invariants(map: &ChainBlockMap) {
    assert_eq!(map.slots.len(), map.tags.len());
    let mut occupied = 0usize;
    for (slot, &tag) in map.slots.iter().zip(map.tags.iter()) {
        if tag == VACANT {
            assert_eq!(slot.run, EMPTY);
        } else {
            assert_ne!(slot.run, EMPTY);
            assert_eq!(tag, fingerprint(slot.mixed));
            occupied += 1;
        }
    }
    assert_eq!(map.len(), occupied);
    assert_eq!(map.is_empty(), occupied == 0);
    assert_eq!(map.iter().count(), occupied);
    assert_eq!(map.places().count(), occupied);
}

fn keys_at_home(map: &ChainBlockMap, target_home: usize, count: usize) -> Vec<SequenceHash> {
    let mut found = Vec::with_capacity(count);
    let mut raw = 1u64;
    while found.len() < count {
        if map.home(map.mixed(raw)) == target_home {
            found.push(SequenceHash(raw));
        }
        raw += 1;
    }
    found
}

#[test]
fn backward_shift_wraparound_preserves_probe_chains_and_len() {
    for via_batch in [false, true] {
        let mut map = ChainBlockMap {
            key_xor: 0x1234_5678_9ABC_DEF0,
            ..ChainBlockMap::default()
        };
        map.reserve(1);
        assert_eq!(map.capacity(), MIN_SLOTS);
        let h14 = keys_at_home(&map, MIN_SLOTS - 2, 2);
        let h15 = keys_at_home(&map, MIN_SLOTS - 1, 3);
        let h0 = keys_at_home(&map, 0, 3);
        let h1 = keys_at_home(&map, 1, 1);

        let entries = [
            (h14[0], at(10)),
            (h15[0], at(11)),
            (h15[1], at(12)),
            (h14[1], at(13)),
            (h0[0], at(14)),
            (h1[0], at(15)),
            (h0[1], at(16)),
        ];
        for &(k, v) in &entries {
            assert_eq!(map.insert(k, v), None);
        }
        assert_eq!(map.capacity(), MIN_SLOTS);
        assert_table_invariants(&map);

        let mut model: FxHashMap<SequenceHash, BlockRef> = entries.into_iter().collect();
        let remove_order = [h15[0], h14[0], h0[0], h15[2], h0[2]];
        if via_batch {
            let mut removed = Vec::new();
            map.remove_all(&remove_order, |r| removed.push(r));
            let expected: Vec<BlockRef> = remove_order
                .iter()
                .filter_map(|k| model.remove(k))
                .collect();
            assert_eq!(removed, expected);
            assert_table_invariants(&map);
        } else {
            for &k in &remove_order {
                assert_eq!(map.remove(k), model.remove(&k));
                assert_table_invariants(&map);
            }
        }
        for (&k, &v) in &model {
            assert_eq!(map.get(k), Some(v));
        }
        assert_eq!(map.get(h15[0]), None);
        assert_eq!(map.get(h14[0]), None);

        let mut leapfrog = ChainBlockMap {
            key_xor: 0x1234_5678_9ABC_DEF0,
            ..ChainBlockMap::default()
        };
        leapfrog.reserve(1);
        assert_eq!(leapfrog.insert(h14[0], at(1)), None);
        assert_eq!(leapfrog.insert(h15[0], at(2)), None);
        assert_eq!(leapfrog.insert(h14[1], at(3)), None);
        assert_eq!(leapfrog.probe(h14[0].0), Ok(MIN_SLOTS - 2));
        assert_eq!(leapfrog.probe(h15[0].0), Ok(MIN_SLOTS - 1));
        assert_eq!(leapfrog.probe(h14[1].0), Ok(0));
        if via_batch {
            let mut removed = Vec::new();
            leapfrog.remove_all(&[h14[0]], |r| removed.push(r));
            assert_eq!(removed, vec![at(1)]);
        } else {
            assert_eq!(leapfrog.remove(h14[0]), Some(at(1)));
        }
        assert_eq!(leapfrog.probe(h14[1].0), Ok(MIN_SLOTS - 2));
        assert_eq!(leapfrog.probe(h15[0].0), Ok(MIN_SLOTS - 1));
        assert_eq!(leapfrog.tags[0], VACANT);
        assert_eq!(leapfrog.slots[0].run, EMPTY);
        assert_table_invariants(&leapfrog);
        leapfrog.reserve(32);
        assert_eq!(leapfrog.get(h14[1]), Some(at(3)));
        assert_eq!(leapfrog.get(h15[0]), Some(at(2)));
        assert_eq!(leapfrog.get(h14[0]), None);
        assert_table_invariants(&leapfrog);
    }
}

#[test]
fn remove_and_remove_all_keep_len_exact_across_absent_present_and_drain() {
    let mut map = ChainBlockMap::default();
    let keys: Vec<SequenceHash> = (1..=96u64).map(SequenceHash).collect();
    let absent: Vec<SequenceHash> = (1001..=1096u64).map(SequenceHash).collect();

    let mut moved = Vec::new();
    map.insert_run(
        keys.iter().copied(),
        BlockRef { run: 7, offset: 0 },
        |o, n| {
            moved.push((o, n));
        },
    );
    assert!(moved.is_empty());
    assert_eq!(map.len(), 96);
    assert_table_invariants(&map);

    map.insert_run(
        keys.iter().copied(),
        BlockRef { run: 7, offset: 0 },
        |o, n| {
            moved.push((o, n));
        },
    );
    assert!(moved.is_empty());
    assert_eq!(map.len(), 96);

    map.insert_run(
        keys[..12].iter().copied(),
        BlockRef { run: 9, offset: 10 },
        |o, n| moved.push((o, n)),
    );
    assert_eq!(moved.len(), 12);
    assert_eq!(map.len(), 96);
    assert_table_invariants(&map);

    map.remove_all(&absent, |_| panic!("absent key must not fire"));
    assert_eq!(map.len(), 96);
    assert_eq!(map.remove(absent[0]), None);
    assert_eq!(map.len(), 96);

    assert_eq!(map.remove(keys[0]), Some(BlockRef { run: 9, offset: 10 }));
    assert_eq!(map.len(), 95);
    assert_eq!(map.remove(keys[1]), Some(BlockRef { run: 9, offset: 11 }));
    assert_eq!(map.len(), 94);
    assert_table_invariants(&map);

    let mut mixed_batch = Vec::new();
    mixed_batch.extend_from_slice(&keys[2..80]);
    mixed_batch.extend_from_slice(&absent[..20]);
    mixed_batch.push(keys[2]);
    let mut removed = 0usize;
    map.remove_all(&mixed_batch, |_| removed += 1);
    assert_eq!(removed, 78);
    assert_eq!(map.len(), 16);
    assert_table_invariants(&map);

    let mut drain_batch = Vec::new();
    drain_batch.extend_from_slice(&keys[80..]);
    drain_batch.extend_from_slice(&absent[..30]);
    let mut drained = 0usize;
    map.remove_all(&drain_batch, |_| drained += 1);
    assert_eq!(drained, 16);
    assert_eq!(map.len(), 0);
    assert!(map.is_empty());
    assert_table_invariants(&map);

    assert_eq!(map.remove(keys[80]), None);
    map.remove_all(&keys, |_| panic!("drained map must not fire"));
    assert_eq!(map.len(), 0);
}

#[test]
fn remove_all_and_insert_run_keep_len_exact_on_callback_unwind() {
    let mut map = ChainBlockMap::default();
    let keys: Vec<SequenceHash> = (1..=16u64).map(SequenceHash).collect();
    for (i, &k) in keys.iter().enumerate() {
        map.insert(k, at(i as u64));
    }

    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let mut seen = 0usize;
        map.remove_all(&keys, |_| {
            seen += 1;
            assert!(seen != 5, "stop remove_all");
        });
    }));
    assert!(result.is_err());
    assert_eq!(map.len(), 11);
    assert_table_invariants(&map);
    for (i, &k) in keys[5..].iter().enumerate() {
        assert_eq!(map.get(k), Some(at((i + 5) as u64)));
    }

    let mut insert_keys: Vec<SequenceHash> = (100..105u64).map(SequenceHash).collect();
    insert_keys.push(keys[5]);
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        map.insert_run(
            insert_keys.iter().copied(),
            BlockRef { run: 42, offset: 0 },
            |_, _| panic!("stop insert_run"),
        );
    }));
    assert!(result.is_err());
    assert_eq!(map.len(), 16);
    assert_table_invariants(&map);
}

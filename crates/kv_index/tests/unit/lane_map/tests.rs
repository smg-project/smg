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
    let val_len = match &map.vals {
        Vals::Compact(v) => v.len(),
        Vals::Wide(v) => v.len(),
    };
    assert_eq!(map.keys.len(), val_len);
    let occupied = map.keys.iter().filter(|&&k| k != 0).count() + usize::from(map.zero.is_some());
    assert_eq!(map.len(), occupied);
    assert_eq!(map.is_empty(), occupied == 0);
    assert_eq!(map.iter().count(), occupied);
    assert_eq!(map.places().count(), occupied);
}

fn keys_at_home(map: &ChainBlockMap, target_home: usize, count: usize) -> Vec<SequenceHash> {
    let mut found = Vec::with_capacity(count);
    let mut raw = 1u64;
    while found.len() < count {
        let mixed = map.mixed(raw);
        if mixed != 0 && map.home(mixed) == target_home {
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
        assert_eq!(leapfrog.keys[0], 0);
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
    for wide in [false, true] {
        let mut map = ChainBlockMap::default();
        let base_run = if wide { MAX_COMPACT_RUN + 1 } else { 42 };
        let keys: Vec<SequenceHash> = (1..=16u64).map(SequenceHash).collect();
        for (i, &k) in keys.iter().enumerate() {
            map.insert(
                k,
                BlockRef {
                    run: base_run,
                    offset: i as u32,
                },
            );
        }
        assert_eq!(matches!(map.vals, Vals::Wide(_)), wide);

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
            assert_eq!(
                map.get(k),
                Some(BlockRef {
                    run: base_run,
                    offset: (i + 5) as u32,
                })
            );
        }

        let mut insert_keys: Vec<SequenceHash> = (100..105u64).map(SequenceHash).collect();
        insert_keys.push(keys[5]);
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            map.insert_run(
                insert_keys.iter().copied(),
                BlockRef {
                    run: base_run + 1,
                    offset: 0,
                },
                |_, _| panic!("stop insert_run"),
            );
        }));
        assert!(result.is_err());
        assert_eq!(map.len(), 16);
        assert_table_invariants(&map);
    }
}

const MAX_COMPACT_RUN: u32 = u32::MAX >> OFFSET_BITS;

fn key_for_home(map: &ChainBlockMap, home: usize, salt: u64) -> SequenceHash {
    let shift = 64 - MIN_SLOTS.trailing_zeros();
    let mixed = ((home as u64) << shift) | (salt & ((1u64 << shift) - 1)).max(1);
    let key = SequenceHash(map.key(mixed));
    assert_eq!(map.mixed(key.0), mixed);
    key
}

#[test]
fn mixed_zero_key_all_operations_grow_and_clear() {
    let mut map = ChainBlockMap::default();
    let k0 = SequenceHash(map.key(0));
    assert_eq!(map.mixed(k0.0), 0);

    assert_eq!(map.capacity(), 0);
    assert!(!map.contains_key(k0));
    assert_eq!(map.get(k0), None);
    assert_eq!(map.remove(k0), None);
    map.remove_all(&[k0], |_| panic!("empty map must not remove zero key"));
    assert_eq!(map.capacity(), 0);

    let first = BlockRef { run: 7, offset: 3 };
    let second = BlockRef { run: 9, offset: 11 };
    assert_eq!(map.insert(k0, first), None);
    assert_eq!(map.len(), 1);
    assert!(map.contains_key(k0));
    assert_eq!(map.get(k0), Some(first));
    assert_eq!(format!("{map:?}"), "ChainBlockMap { len: 1, slots: 16 }");
    assert_eq!(map.insert(k0, second), Some(first));
    assert_eq!(map.len(), 1);
    assert_eq!(map.get(k0), Some(second));

    for i in 1..=11u64 {
        assert_eq!(map.insert(SequenceHash(map.key(i)), at(i)), None);
    }
    assert_eq!(map.len(), 12);
    assert_eq!(map.capacity(), MIN_SLOTS);
    assert_eq!(map.insert(SequenceHash(map.key(12)), at(12)), None);
    assert_eq!(map.capacity(), MIN_SLOTS * 2);

    for i in 13..=30u64 {
        let k = SequenceHash(map.key(i));
        assert_eq!(map.insert(k, at(i)), None);
    }
    assert!(map.capacity() >= 64);
    assert_eq!(map.len(), 31);
    assert_eq!(map.get(k0), Some(second));
    let items: FxHashMap<SequenceHash, BlockRef> = map.iter().collect();
    assert_eq!(items.len(), 31);
    assert_eq!(items.get(&k0), Some(&second));
    assert_eq!(map.places().count(), 31);

    assert_eq!(map.remove(k0), Some(second));
    assert_eq!(map.len(), 30);
    assert!(!map.contains_key(k0));
    assert_eq!(map.get(k0), None);
    assert_eq!(map.remove(k0), None);

    let k1 = SequenceHash(map.key(101));
    let mut moved = Vec::new();
    let run_first = BlockRef { run: 42, offset: 5 };
    map.insert_run([k0, k1, k0].into_iter(), run_first, |old, new| {
        moved.push((old, new));
    });
    assert_eq!(
        moved,
        vec![(
            BlockRef { run: 42, offset: 5 },
            BlockRef { run: 42, offset: 7 }
        )]
    );
    moved.clear();
    map.insert_run(
        [k0, k1].into_iter(),
        BlockRef { run: 42, offset: 7 },
        |old, new| moved.push((old, new)),
    );
    assert_eq!(
        moved,
        vec![(
            BlockRef { run: 42, offset: 6 },
            BlockRef { run: 42, offset: 8 }
        )]
    );
    moved.clear();
    map.insert_run(
        [k1].into_iter(),
        BlockRef { run: 42, offset: 8 },
        |old, new| moved.push((old, new)),
    );
    assert!(moved.is_empty());
    assert_eq!(map.get(k0), Some(BlockRef { run: 42, offset: 7 }));
    assert_eq!(map.len(), 32);

    let mut batch_removed = Vec::new();
    map.remove_all(&[k0, k1, k0], |at| batch_removed.push(at));
    assert_eq!(
        batch_removed,
        vec![
            BlockRef { run: 42, offset: 7 },
            BlockRef { run: 42, offset: 8 }
        ]
    );
    assert_eq!(map.len(), 30);
    assert_eq!(map.get(k0), None);

    assert_eq!(map.insert(k0, first), None);
    let cleared = std::mem::take(&mut map);
    assert_eq!(cleared.get(k0), Some(first));
    assert!(map.is_empty());
    assert_eq!(map.capacity(), 0);
    let k0_after = SequenceHash(map.key(0));
    assert_eq!(map.get(k0_after), None);
    assert_eq!(map.insert(k0_after, second), None);
    assert_eq!(map.get(k0_after), Some(second));
    assert_eq!(map.len(), 1);
}

#[test]
fn compact_to_wide_exact_boundaries_with_zero_and_wraparound() {
    let mut map = ChainBlockMap::default();
    let k0 = SequenceHash(map.key(0));
    let max_compact = BlockRef {
        run: MAX_COMPACT_RUN,
        offset: OFFSET_MASK,
    };
    assert_eq!(MAX_COMPACT_RUN, 1_048_575);
    assert_eq!(OFFSET_MASK, 4_095);
    assert_eq!(map.insert(k0, max_compact), None);
    assert!(matches!(map.vals, Vals::Compact(_)));

    let w14 = key_for_home(&map, 14, 1);
    let w15a = key_for_home(&map, 15, 2);
    let w15b = key_for_home(&map, 15, 3);
    let w0 = key_for_home(&map, 0, 4);
    assert_eq!(map.insert(w14, max_compact), None);
    assert_eq!(
        map.insert(
            w15a,
            BlockRef {
                run: 1_048_575,
                offset: 0
            }
        ),
        None
    );
    assert_eq!(
        map.insert(
            w15b,
            BlockRef {
                run: 0,
                offset: 4_095
            }
        ),
        None
    );
    assert_eq!(
        map.insert(
            w0,
            BlockRef {
                run: 12,
                offset: 34
            }
        ),
        None
    );
    assert!(matches!(map.vals, Vals::Compact(_)));
    assert_eq!(map.get(w14), Some(max_compact));

    let wide_run = BlockRef {
        run: 1_048_576,
        offset: 0,
    };
    let k_wide = key_for_home(&map, 15, 5);
    assert_eq!(map.insert(k_wide, wide_run), None);
    assert!(matches!(map.vals, Vals::Wide(_)));
    assert_eq!(map.get(k0), Some(max_compact));
    assert_eq!(map.get(w14), Some(max_compact));
    assert_eq!(
        map.get(w15a),
        Some(BlockRef {
            run: 1_048_575,
            offset: 0
        })
    );
    assert_eq!(
        map.get(w15b),
        Some(BlockRef {
            run: 0,
            offset: 4_095
        })
    );
    assert_eq!(
        map.get(w0),
        Some(BlockRef {
            run: 12,
            offset: 34
        })
    );
    assert_eq!(map.get(k_wide), Some(wide_run));

    let k_max = SequenceHash(map.key(999));
    let u32_max_ref = BlockRef {
        run: u32::MAX,
        offset: u32::MAX,
    };
    assert_eq!(map.insert(k_max, u32_max_ref), None);
    assert_eq!(map.get(k_max), Some(u32_max_ref));
    assert_eq!(map.get(k_wide), Some(wide_run));

    for i in 10..40u64 {
        let k = SequenceHash(map.key(i * 17));
        assert_eq!(
            map.insert(
                k,
                BlockRef {
                    run: 2_000_000 + i as u32,
                    offset: 5_000 + i as u32,
                }
            ),
            None
        );
    }
    assert!(map.capacity() >= 64);
    assert!(matches!(map.vals, Vals::Wide(_)));
    assert_eq!(map.get(k0), Some(max_compact));
    assert_eq!(map.get(k_max), Some(u32_max_ref));
    assert_eq!(
        map.remove(w15a),
        Some(BlockRef {
            run: 1_048_575,
            offset: 0
        })
    );
    assert_eq!(
        map.get(w15b),
        Some(BlockRef {
            run: 0,
            offset: 4_095
        })
    );
    assert_eq!(map.get(k_wide), Some(wide_run));
    let mut removed = Vec::new();
    map.remove_all(&[k0, k_max, w15b], |r| removed.push(r));
    assert_eq!(
        removed,
        vec![
            max_compact,
            u32_max_ref,
            BlockRef {
                run: 0,
                offset: 4_095
            }
        ]
    );

    let mut off_map = ChainBlockMap::default();
    let ko1 = SequenceHash(off_map.key(1));
    let ko2 = SequenceHash(off_map.key(2));
    assert_eq!(
        off_map.insert(
            ko1,
            BlockRef {
                run: 1,
                offset: 4_095
            }
        ),
        None
    );
    assert!(matches!(off_map.vals, Vals::Compact(_)));
    assert_eq!(
        off_map.insert(
            ko2,
            BlockRef {
                run: 1,
                offset: 4_096
            }
        ),
        None
    );
    assert!(matches!(off_map.vals, Vals::Wide(_)));
    assert_eq!(
        off_map.get(ko1),
        Some(BlockRef {
            run: 1,
            offset: 4_095
        })
    );
    assert_eq!(
        off_map.get(ko2),
        Some(BlockRef {
            run: 1,
            offset: 4_096
        })
    );

    let mut fit_run_map = ChainBlockMap::default();
    let f_keys: Vec<SequenceHash> = (1..=4u64)
        .map(|i| SequenceHash(fit_run_map.key(i)))
        .collect();
    fit_run_map.insert_run(
        f_keys.iter().copied(),
        BlockRef {
            run: MAX_COMPACT_RUN,
            offset: 4_092,
        },
        |_, _| panic!("fresh compact run must not report moves"),
    );
    assert!(matches!(fit_run_map.vals, Vals::Compact(_)));
    assert_eq!(
        fit_run_map.get(f_keys[3]),
        Some(BlockRef {
            run: MAX_COMPACT_RUN,
            offset: 4_095,
        })
    );

    let mut run_map = ChainBlockMap::default();
    let r_keys: Vec<SequenceHash> = (1..=4u64).map(|i| SequenceHash(run_map.key(i))).collect();
    assert_eq!(
        run_map.insert(
            r_keys[0],
            BlockRef {
                run: 8,
                offset: 4_094
            }
        ),
        None
    );
    assert_eq!(
        run_map.insert(r_keys[1], BlockRef { run: 5, offset: 1 }),
        None
    );
    let mut moved = Vec::new();
    run_map.insert_run(
        r_keys.iter().copied(),
        BlockRef {
            run: 8,
            offset: 4_094,
        },
        |old, new| moved.push((old, new)),
    );
    assert!(matches!(run_map.vals, Vals::Wide(_)));
    assert_eq!(
        moved,
        vec![(
            BlockRef { run: 5, offset: 1 },
            BlockRef {
                run: 8,
                offset: 4_095
            }
        )]
    );
    for (idx, &k) in r_keys.iter().enumerate() {
        assert_eq!(
            run_map.get(k),
            Some(BlockRef {
                run: 8,
                offset: 4_094 + idx as u32,
            })
        );
    }

    let mut empty_wide = ChainBlockMap::default();
    let ke = SequenceHash(empty_wide.key(77));
    let both_wide = BlockRef {
        run: 1_048_576,
        offset: 4_096,
    };
    assert_eq!(empty_wide.insert(ke, both_wide), None);
    assert!(matches!(empty_wide.vals, Vals::Wide(_)));
    assert_eq!(empty_wide.get(ke), Some(both_wide));
}

#[test]
fn wide_mode_batches_cover_prefetch_zero_moves_and_drain() {
    let mut map = ChainBlockMap::default();
    let k0 = SequenceHash(map.key(0));
    let mut keys: Vec<SequenceHash> = (1..=31u64).map(|i| SequenceHash(map.key(i))).collect();
    keys.insert(10, k0);
    let first = BlockRef {
        run: MAX_COMPACT_RUN + 5,
        offset: 4_090,
    };
    let mut moved = Vec::new();
    map.insert_run(keys.iter().copied(), first, |o, n| moved.push((o, n)));
    assert!(matches!(map.vals, Vals::Wide(_)));
    assert!(moved.is_empty());
    assert_eq!(map.len(), 32);
    assert_table_invariants(&map);

    map.insert_run(keys.iter().copied(), first, |o, n| moved.push((o, n)));
    assert!(moved.is_empty());

    let next_first = BlockRef {
        run: MAX_COMPACT_RUN + 6,
        offset: 5_000,
    };
    map.insert_run(keys[..16].iter().copied(), next_first, |o, n| {
        moved.push((o, n));
    });
    assert_eq!(moved.len(), 16);
    assert_eq!(
        moved[10],
        (
            BlockRef {
                run: first.run,
                offset: first.offset + 10
            },
            BlockRef {
                run: next_first.run,
                offset: next_first.offset + 10
            }
        )
    );
    assert_table_invariants(&map);

    let absent: Vec<SequenceHash> = (1000..1020u64).map(|i| SequenceHash(map.key(i))).collect();
    let mut batch = Vec::new();
    batch.extend_from_slice(&keys);
    batch.extend_from_slice(&absent);
    batch.push(k0);
    let mut removed = Vec::new();
    map.remove_all(&batch, |at| removed.push(at));
    assert_eq!(removed.len(), 32);
    assert_eq!(
        removed[10],
        BlockRef {
            run: next_first.run,
            offset: next_first.offset + 10
        }
    );
    assert_eq!(
        removed[31],
        BlockRef {
            run: first.run,
            offset: first.offset + 31
        }
    );
    assert!(map.is_empty());
    assert_table_invariants(&map);
}

#[test]
fn backward_shift_wraparound_in_compact_and_wide() {
    for start_wide in [false, true] {
        for remove_order in [[0, 1, 2, 3, 4], [1, 0, 3, 2, 4], [2, 1, 0, 4, 3]] {
            let mut map = ChainBlockMap::default();
            let base_run = if start_wide { 1_048_576 } else { 3 };
            let keys = [
                key_for_home(&map, 14, 1),
                key_for_home(&map, 14, 2),
                key_for_home(&map, 15, 3),
                key_for_home(&map, 15, 4),
                key_for_home(&map, 0, 5),
            ];
            let mut model: FxHashMap<SequenceHash, BlockRef> = FxHashMap::default();
            for (i, &k) in keys.iter().enumerate() {
                let v = BlockRef {
                    run: base_run + i as u32,
                    offset: i as u32,
                };
                assert_eq!(map.insert(k, v), None);
                model.insert(k, v);
            }
            assert_eq!(map.capacity(), MIN_SLOTS);
            assert_eq!(matches!(map.vals, Vals::Wide(_)), start_wide);

            for &idx in &remove_order {
                let k = keys[idx];
                assert_eq!(map.remove(k), model.remove(&k));
                assert_eq!(map.len(), model.len());
                for &check_k in &keys {
                    assert_eq!(map.get(check_k), model.get(&check_k).copied());
                    assert_eq!(map.contains_key(check_k), model.contains_key(&check_k));
                }
            }
            assert!(map.is_empty());
        }
    }
}

#[test]
fn randomized_compact_wide_and_zero_matches_fxhashmap() {
    for (seed, wide_step) in [(20261220u64, 15_000u64), (20261221u64, 0u64)] {
        let mut rng = Rng(seed);
        let mut table = ChainBlockMap::default();
        let mut model: FxHashMap<SequenceHash, BlockRef> = FxHashMap::default();
        let k0 = SequenceHash(table.key(0));
        let draw_key = |r: &mut Rng| {
            let n = r.next() % 1000;
            if n < 30 {
                k0
            } else {
                SequenceHash(n.wrapping_mul(0x9E37_79B9_7F4A_7C15))
            }
        };
        let draw_ref = |r: &mut Rng, wide: bool| {
            if wide && r.next().is_multiple_of(3) {
                BlockRef {
                    run: MAX_COMPACT_RUN + 1 + (r.next() % 500_000) as u32,
                    offset: OFFSET_MASK + 1 + (r.next() % 10_000) as u32,
                }
            } else if r.next().is_multiple_of(19) {
                BlockRef {
                    run: MAX_COMPACT_RUN,
                    offset: OFFSET_MASK,
                }
            } else {
                at(r.next())
            }
        };
        let mut rehashes = 0usize;
        for step in 0..40_000u64 {
            let wide = step >= wide_step;
            let cap_before = table.capacity();
            let occupied_before = table.len() - usize::from(table.zero.is_some());
            match rng.next() % 10 {
                0..=3 => {
                    let k = draw_key(&mut rng);
                    let v = draw_ref(&mut rng, wide);
                    assert_eq!(table.insert(k, v), model.insert(k, v), "step {step}");
                }
                4..=5 => {
                    let k = draw_key(&mut rng);
                    assert_eq!(table.remove(k), model.remove(&k), "step {step}");
                }
                6 => {
                    let keys: Vec<SequenceHash> =
                        (0..(rng.next() % 32)).map(|_| draw_key(&mut rng)).collect();
                    let mut got = Vec::new();
                    table.remove_all(&keys, |r| got.push(r));
                    let expected: Vec<BlockRef> =
                        keys.iter().filter_map(|k| model.remove(k)).collect();
                    assert_eq!(got, expected, "step {step}");
                }
                7 => {
                    let keys: Vec<SequenceHash> =
                        (0..(rng.next() % 24)).map(|_| draw_key(&mut rng)).collect();
                    let first = if wide && rng.next().is_multiple_of(2) {
                        BlockRef {
                            run: (rng.next() % 100) as u32,
                            offset: OFFSET_MASK.saturating_sub(2),
                        }
                    } else {
                        at(rng.next())
                    };
                    let mut got_moved = Vec::new();
                    table.insert_run(keys.iter().copied(), first, |old, new| {
                        got_moved.push((old, new));
                    });
                    let mut exp_moved = Vec::new();
                    for (idx, &k) in keys.iter().enumerate() {
                        let v = BlockRef {
                            run: first.run,
                            offset: first.offset + idx as u32,
                        };
                        if let Some(old) = model.insert(k, v) {
                            if old != v {
                                exp_moved.push((old, v));
                            }
                        }
                    }
                    assert_eq!(got_moved, exp_moved, "step {step}");
                }
                _ => {
                    let k = draw_key(&mut rng);
                    assert_eq!(table.get(k), model.get(&k).copied(), "step {step}");
                    assert_eq!(table.contains_key(k), model.contains_key(&k));
                }
            }
            assert_eq!(table.len(), model.len(), "len at step {step}");
            assert!(table.len() * 4 <= table.capacity() * 3 || table.capacity() == 0);
            let grew = table.capacity() != cap_before;
            if grew && occupied_before > 0 {
                rehashes += 1;
            }
            if grew || step % 250 == 0 {
                assert_eq!(table.iter().collect::<Vec<_>>(), checked_iter(&table));
                assert_table_invariants(&table);
            }
        }
        assert!(
            rehashes > 0,
            "randomized loop must rehash an already-populated table"
        );
        let seen: Vec<(SequenceHash, BlockRef)> = table.iter().collect();
        assert_eq!(seen, checked_iter(&table));
        assert_table_invariants(&table);
        let places: Vec<BlockRef> = seen.iter().map(|&(_, p)| p).collect();
        assert_eq!(table.places().collect::<Vec<_>>(), places);
        assert_eq!(seen.into_iter().collect::<FxHashMap<_, _>>(), model);
    }
}

#[test]
fn mixed_separates_keys_differing_by_one_bit() {
    for word in [0x5EED_u64].into_iter().chain(keyed::cases::words(16)) {
        let map = ChainBlockMap {
            key_xor: word,
            ..ChainBlockMap::default()
        };
        let zero_mixed = map.mixed(0);
        let word_mixed = map.mixed(word);
        for bit in 0..64 {
            let delta = 1u64 << bit;
            assert_ne!(
                zero_mixed,
                map.mixed(delta),
                "word {word:#x} collided mixed(0) and mixed(1<<{bit})"
            );
            assert_ne!(
                word_mixed,
                map.mixed(word ^ delta),
                "word {word:#x} collided mixed(word) and mixed(word^(1<<{bit}))"
            );
        }
    }
}

#[test]
fn sequential_keys_spread_across_home_slots() {
    for word in keyed::cases::words(16) {
        let mut map = ChainBlockMap {
            key_xor: word,
            ..ChainBlockMap::default()
        };
        map.reserve(512);
        assert_eq!(map.capacity(), 1024);
        let homes: std::collections::HashSet<usize> =
            (0u64..512).map(|key| map.home(map.mixed(key))).collect();
        assert!(
            homes.len() * 2 > 512,
            "word {word:#x} mapped 512 sequential keys into {} of {} home slots",
            homes.len(),
            map.capacity()
        );
        for key in 0u64..512 {
            assert_eq!(map.insert(SequenceHash(key), at(key)), None);
        }
        for key in 0u64..512 {
            assert_eq!(map.get(SequenceHash(key)), Some(at(key)));
        }
    }
}

/// Checked-index backward-shift deletion oracle without mask-folded writes.
fn checked_remove_at<V: Copy>(keys: &mut [u64], vals: &mut [V], shift: u32, mut hole: usize) -> V {
    let removed = vals[hole];
    let mask = keys.len() - 1;
    let first = (hole + 1) & mask;
    let first_key = keys[first];
    if first_key == 0 {
        keys[hole] = 0;
        return removed;
    }
    if (first_key >> shift) as usize != first {
        keys[hole] = first_key;
        vals[hole] = vals[first];
        hole = first;
    }
    let mut next = first;
    loop {
        next = (next + 1) & mask;
        let key = keys[next];
        if key == 0 {
            break;
        }
        let home = (key >> shift) as usize;
        if (next.wrapping_sub(home) & mask) >= (next.wrapping_sub(hole) & mask) {
            keys[hole] = key;
            vals[hole] = vals[next];
            hole = next;
        }
    }
    keys[hole] = 0;
    removed
}

/// Table-order iteration oracle indexing each slot through `enumerate` and `val_at`.
fn checked_iter(map: &ChainBlockMap) -> Vec<(SequenceHash, BlockRef)> {
    let slot = map.keys.iter().enumerate().filter(|&(_, &k)| k != 0);
    map.zero
        .into_iter()
        .map(|v| (0u64, v))
        .chain(slot.map(|(i, &k)| (k, map.val_at(i))))
        .map(|(k, v)| (SequenceHash(map.key(k)), v))
        .collect()
}

fn verify_remove_at_against_oracle<V: Copy + PartialEq + std::fmt::Debug>(
    keys: &[u64],
    vals: &[V],
    shift: u32,
    hole: usize,
) {
    let mut keys_actual = keys.to_vec();
    let mut keys_oracle = keys.to_vec();
    let mut vals_actual = vals.to_vec();
    let mut vals_oracle = vals.to_vec();
    let actual = ChainBlockMap::remove_at(&mut keys_actual, &mut vals_actual, shift, hole);
    let expected = checked_remove_at(&mut keys_oracle, &mut vals_oracle, shift, hole);
    assert_eq!(
        (actual, &keys_actual, &vals_actual),
        (expected, &keys_oracle, &vals_oracle)
    );
}

#[test]
fn empty_map_and_empty_batch_slice_guards() {
    let mut empty = ChainBlockMap::default();
    assert_eq!(empty.capacity(), 0);
    assert_eq!(empty.iter().collect::<Vec<_>>(), checked_iter(&empty));
    assert!(empty.places().next().is_none());
    assert_eq!(empty.get(SequenceHash(1)), None);
    assert_eq!(empty.remove(SequenceHash(1)), None);
    let mut seen_removed = 0usize;
    empty.remove_all(&[SequenceHash(1), SequenceHash(2)], |_| seen_removed += 1);
    assert_eq!(seen_removed, 0);
    empty.insert_run(std::iter::empty(), at(0), |_, _| {
        panic!("empty insert_run moved a key")
    });
    assert!(empty.is_empty());

    let mut zero = None;
    let mut len = 0usize;
    ChainBlockMap::remove_all_in(
        (&mut [], &mut [] as &mut [u32]),
        (&mut zero, &mut len, 64, 0),
        &[SequenceHash(7)],
        |_| seen_removed += 1,
    );
    assert_eq!(seen_removed, 0);

    let zero_mixed = SequenceHash(keyed::unfinalize(0));
    for batch in [Vec::new(), vec![zero_mixed], vec![SequenceHash(7)]] {
        let panicked = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let mut z = None;
            let mut n = 0usize;
            ChainBlockMap::insert_run_in(
                (&mut [], &mut [] as &mut [u32]),
                (&mut z, &mut n, 60, 0),
                batch.into_iter(),
                0u32,
                |_, _| {},
            );
        }));
        assert!(
            panicked.is_err(),
            "insert_run_in must panic on empty slices"
        );
    }
}

#[test]
fn slot_home_bounds_across_power_of_two_capacities() {
    for bits in 4u32..=16 {
        let cap = 1usize << bits;
        let shift = 64 - bits;
        assert_eq!(slot_home(0, shift), 0);
        assert_eq!(slot_home(1u64 << shift, shift), 1);
        assert_eq!(slot_home(u64::MAX, shift), cap - 1);
    }
}

#[test]
fn insert_run_widens_on_run_id_overflow_alone() {
    let mut map = ChainBlockMap::default();
    let first_run = MAX_COMPACT_RUN + 1;
    let keys = [SequenceHash(11), SequenceHash(22), SequenceHash(33)];
    let mut moved = Vec::new();
    map.insert_run(
        keys.iter().copied(),
        BlockRef {
            run: first_run,
            offset: 5,
        },
        |old, new| moved.push((old, new)),
    );
    assert!(moved.is_empty());
    assert!(matches!(map.vals, Vals::Wide(_)));
    for (idx, &k) in keys.iter().enumerate() {
        assert_eq!(
            map.get(k),
            Some(BlockRef {
                run: first_run,
                offset: 5 + idx as u32,
            })
        );
    }

    let next_run = MAX_COMPACT_RUN + 2;
    let update = [keys[1], SequenceHash(44)];
    map.insert_run(
        update.iter().copied(),
        BlockRef {
            run: next_run,
            offset: 1,
        },
        |old, new| moved.push((old, new)),
    );
    assert_eq!(
        moved,
        vec![(
            BlockRef {
                run: first_run,
                offset: 6,
            },
            BlockRef {
                run: next_run,
                offset: 1,
            },
        )]
    );
    assert_eq!(
        map.get(keys[1]),
        Some(BlockRef {
            run: next_run,
            offset: 1,
        })
    );
    assert_eq!(
        map.get(SequenceHash(44)),
        Some(BlockRef {
            run: next_run,
            offset: 2,
        })
    );
    assert_eq!(map.iter().collect::<Vec<_>>(), checked_iter(&map));
    assert_table_invariants(&map);
}

#[test]
fn single_entry_and_wrapped_cluster_deletion_in_compact_and_wide() {
    for wide in [false, true] {
        let val = if wide {
            BlockRef {
                run: MAX_COMPACT_RUN + 1,
                offset: OFFSET_MASK + 1,
            }
        } else {
            BlockRef { run: 9, offset: 3 }
        };

        let mut zero_only = ChainBlockMap::default();
        let zero_key = SequenceHash(zero_only.key(0));
        zero_only.insert(zero_key, val);
        assert_eq!(zero_only.len(), 1);
        assert_eq!(matches!(zero_only.vals, Vals::Wide(_)), wide);
        assert_eq!(
            zero_only.iter().collect::<Vec<_>>(),
            checked_iter(&zero_only)
        );
        let mut removed = Vec::new();
        zero_only.remove_all(&[zero_key], |r| removed.push(r));
        assert_eq!(removed, vec![val]);
        assert!(zero_only.is_empty());
        assert_table_invariants(&zero_only);

        for target_slot in [0usize, MIN_SLOTS - 1] {
            let mut single = ChainBlockMap::default();
            single.reserve(1);
            let k = key_for_home(&single, target_slot, 1);
            single.insert(k, val);
            assert_eq!(matches!(single.vals, Vals::Wide(_)), wide);
            assert_eq!(single.probe(k.0), Ok(target_slot));
            assert_eq!(single.iter().collect::<Vec<_>>(), checked_iter(&single));

            match &single.vals {
                Vals::Compact(vs) => {
                    verify_remove_at_against_oracle(&single.keys, vs, single.shift, target_slot);
                }
                Vals::Wide(vs) => {
                    verify_remove_at_against_oracle(&single.keys, vs, single.shift, target_slot);
                }
            }

            // Exercise the real compact (`u32`) and wide (`BlockRef`) deletion paths end-to-end.
            assert_eq!(single.remove(k), Some(val));
            assert!(single.is_empty());
            assert_table_invariants(&single);
        }
    }

    let mut wrap = ChainBlockMap::default();
    wrap.reserve(1);
    let last = wrap.capacity() - 1;
    let cluster = keys_at_home(&wrap, last, 5);
    for (i, &k) in cluster.iter().enumerate() {
        wrap.insert(
            k,
            BlockRef {
                run: 3,
                offset: i as u32,
            },
        );
    }
    assert_eq!(wrap.iter().collect::<Vec<_>>(), checked_iter(&wrap));
    match &wrap.vals {
        Vals::Compact(vs) => verify_remove_at_against_oracle(&wrap.keys, vs, wrap.shift, last),
        Vals::Wide(vs) => verify_remove_at_against_oracle(&wrap.keys, vs, wrap.shift, last),
    }

    // Masking loop-carried writes must never wrap an out-of-bounds initial hole into slot zero.
    let oob_compact = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let mut ks = [0u64; MIN_SLOTS];
        let mut vs = [0u32; MIN_SLOTS];
        ChainBlockMap::remove_at(&mut ks, &mut vs, 60, MIN_SLOTS);
    }));
    let oob_wide = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let mut ks = [0u64; MIN_SLOTS];
        let mut vs = [BlockRef { run: 0, offset: 0 }; MIN_SLOTS];
        ChainBlockMap::remove_at(&mut ks, &mut vs, 60, MIN_SLOTS);
    }));
    let oob_ref = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let mut ks = [0u64; MIN_SLOTS];
        let mut vs = [0u32; MIN_SLOTS];
        checked_remove_at(&mut ks, &mut vs, 60, MIN_SLOTS);
    }));
    assert!(oob_compact.is_err() && oob_wide.is_err() && oob_ref.is_err());

    #[cfg(debug_assertions)]
    {
        let mismatch = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let mut ks = [0u64; MIN_SLOTS];
            let mut vs = [0u32; MIN_SLOTS + 1];
            ChainBlockMap::remove_at(&mut ks, &mut vs, 60, 0);
        }));
        assert!(
            mismatch.is_err(),
            "remove_at must assert equal slice lengths in debug builds"
        );
    }
}

#[test]
fn mix_prefetch_handles_empty_singleton_and_past_end_home() {
    let raw_key = keyed::unfinalize(8u64 << 60);
    assert_eq!(slot_home(keyed::finalize(raw_key), 60), 8);
    assert_eq!(
        ChainBlockMap::mix_prefetch(&[0u64; 8], &[0u32; 8], 60, 0, raw_key),
        8u64 << 60
    );
    assert_eq!(
        ChainBlockMap::mix_prefetch(&[1u64], &[2u32], 60, 0, raw_key),
        8u64 << 60
    );
    assert_eq!(
        ChainBlockMap::mix_prefetch(&[], &[] as &[u32], 60, 0, raw_key),
        8u64 << 60
    );
}

#[test]
fn random_remove_at_matches_checked_oracle() {
    let mut rng = Rng(0x1415_8001);
    for &bits in &[4u32, 5, 6, 7] {
        let cap = 1usize << bits;
        let shift = 64 - bits;
        let mask = cap - 1;
        for _ in 0..1_500 {
            let mut ks = vec![0u64; cap];
            let mut vs = vec![0u32; cap];
            let count = 1 + (rng.next() as usize % (cap * 3 / 4));
            let mut live = Vec::with_capacity(count);
            for i in 0..count {
                let mut m = rng.next();
                if m == 0 {
                    m = 1;
                }
                // Pin a third of keys to home 0 or `mask` to force wraparound shifts.
                if rng.next().is_multiple_of(3) {
                    let h = if rng.next().is_multiple_of(2) {
                        mask
                    } else {
                        0
                    };
                    m = ((h as u64) << shift) | (m & ((1u64 << shift) - 1)).max(1);
                }
                let mut idx = (m >> shift) as usize & mask;
                let mut dup = false;
                while ks[idx] != 0 {
                    if ks[idx] == m {
                        dup = true;
                        break;
                    }
                    idx = (idx + 1) & mask;
                }
                if !dup {
                    ks[idx] = m;
                    vs[idx] = (i as u32) + 1;
                    live.push(idx);
                }
            }
            let hole = live[rng.next() as usize % live.len()];
            verify_remove_at_against_oracle(&ks, &vs, shift, hole);
        }
    }
}

#[test]
fn insert_and_remove_answer_for_a_twin() {
    assert!(size_of::<ChainBlockMap>() <= 80);
    let mut map = ChainBlockMap::new();
    let [first, twin] = [1, 2].map(SequenceHash);
    map.insert(first, at(7));
    for taken in ["removed", "inserted"] {
        assert_eq!(
            map.name_again([twin].into_iter(), (at(7), 3), |_, _| false),
            0
        );
        assert_eq!(map.find(twin), Some((at(7), Some(3))));
        assert_eq!((map.len(), map.get(first)), (2, Some(at(7))));
        assert_eq!(format!("{map:?}"), "ChainBlockMap { len: 2, slots: 16 }");
        if taken == "removed" {
            assert_eq!(map.remove(twin), Some(at(7)));
            assert_eq!((map.len(), map.get(twin)), (1, None));
        } else {
            assert_eq!(map.insert(twin, at(9)), Some(at(7)));
            assert_eq!((map.len(), map.find(twin)), (2, Some((at(9), None))));
        }
    }
    // Intra-span twin relocation returns move count 1.
    let mut span = ChainBlockMap::new();
    span.insert(SequenceHash(1), BlockRef { run: 0, offset: 0 });
    span.insert(SequenceHash(2), BlockRef { run: 0, offset: 1 });
    assert_eq!(
        span.name_again(
            [SequenceHash(3), SequenceHash(3)].into_iter(),
            (BlockRef { run: 0, offset: 0 }, 1),
            |_, _| false,
        ),
        1
    );
    assert_eq!(
        span.find(SequenceHash(3)),
        Some((BlockRef { run: 0, offset: 1 }, Some(1)))
    );
}

#[test]
fn retain_twins_shrinks_capacity_and_scales_next_sweep_threshold() {
    let mut map = ChainBlockMap::new();
    map.insert(SequenceHash(1), at(0));
    let keys: Vec<SequenceHash> = (100..600).map(SequenceHash).collect();
    map.name_again(keys.into_iter(), (at(0), 1), |_, _| false);
    assert!(map.twins.as_ref().unwrap().map.capacity() >= 512);
    map.retain_twins(|(loc, ..), _| loc.offset == 0);
    let ts = map.twins.as_ref().unwrap();
    assert_eq!(ts.map.len(), 1);
    assert!(ts.map.capacity() <= 256);
    assert_eq!(ts.sweep_at, 64);

    let live: Vec<SequenceHash> = (1_000..1_100).map(SequenceHash).collect();
    map.name_again(live.into_iter(), (at(0), 1), |_, _| false);
    map.twins.as_mut().unwrap().evictions = 50;
    map.retain_twins(|_, _| true);
    let ts = map.twins.as_ref().unwrap();
    assert_eq!(ts.sweep_at, (ts.map.len() * 2) as u32);
    assert_eq!(ts.evictions, 0);

    for k in 2..=120u64 {
        map.insert(SequenceHash(k), at(k));
    }
    map.twins.as_mut().unwrap().evictions = 999;
    map.retain_twins(|(loc, ..), _| loc.offset == 0);
    let ts = map.twins.as_ref().unwrap();
    assert_eq!(ts.sweep_at, (map.len * 2) as u32);
    assert_eq!(ts.evictions, 0);

    // At sweep_at = 240, evict threshold is 240 / 2 = 120 (> 64): 64 evictions must not sweep yet,
    // while reaching 120 evictions sweeps cleanly.
    map.trim_twins(64, |_, _| false);
    assert!(map.twins.is_some());
    map.trim_twins(56, |_, _| false);
    assert!(map.twins.is_none());

    let mut trimmed = ChainBlockMap::new();
    trimmed.insert(SequenceHash(1), at(0));
    let batch: Vec<SequenceHash> = (200..264).map(SequenceHash).collect();
    trimmed.name_again(batch.into_iter(), (at(0), 1), |_, _| false);
    trimmed.trim_twins(0, |_, _| false);
    assert!(trimmed.twins.is_none());

    trimmed.name_again([SequenceHash(300)].into_iter(), (at(0), 1), |_, _| false);
    trimmed.trim_twins(64, |_, _| false);
    assert!(trimmed.twins.is_none());

    // Store-side `reborn` growth also triggers a sweep and resets `reborn` and `evictions`.
    trimmed.name_again([SequenceHash(301)].into_iter(), (at(0), 1), |_, _| false);
    trimmed.twins.as_mut().unwrap().evictions = 42;
    trimmed.note_reborn((1..=64).map(|i| (at(i), 1)));
    let mut swept = false;
    trimmed.trim_twins(0, |_, r| {
        swept = r.len() == 64;
        true
    });
    assert!(swept);
    assert!(trimmed.reborn().unwrap().is_empty());
    assert_eq!(trimmed.twins.as_ref().unwrap().evictions, 0);
}

#[test]
fn name_again_handles_mixed_zero_unchanged_forwarded_and_moved() {
    let mut map = ChainBlockMap::new();
    let zero_key = SequenceHash(map.key(0));
    map.insert(zero_key, at(5));
    map.name_again([zero_key].into_iter(), (at(5), 1), |_, _| {
        panic!("unchanged")
    });
    assert_eq!(map.find(zero_key), Some((at(5), None)));
    map.name_again([zero_key].into_iter(), (at(6), 1), |_, _| false);
    assert_eq!(map.find(zero_key), Some((at(6), None)));
    map.name_again([zero_key].into_iter(), (at(7), 2), |_, _| true);
    assert_eq!(map.find(zero_key), Some((at(7), Some(2))));
    assert_eq!(map.len, 0);
}

#[test]
fn name_again_widens_at_the_exact_compact_offset_boundary() {
    let mut map = ChainBlockMap::new();
    let max_compact = (1u32 << OFFSET_BITS) - 1;
    let [k0, k1, k2] = [10, 11, 12].map(SequenceHash);
    map.insert(
        k0,
        BlockRef {
            run: 0,
            offset: max_compact - 2,
        },
    );
    map.name_again(
        [k0, k1, k2].into_iter(),
        (
            BlockRef {
                run: 0,
                offset: max_compact - 2,
            },
            1,
        ),
        |_, _| false,
    );
    assert!(matches!(map.vals, Vals::Compact(_)));

    let mut wide = ChainBlockMap::new();
    wide.insert(
        k0,
        BlockRef {
            run: 0,
            offset: max_compact - 1,
        },
    );
    wide.name_again(
        [k0, k1, k2].into_iter(),
        (
            BlockRef {
                run: 0,
                offset: max_compact - 1,
            },
            1,
        ),
        |_, _| false,
    );
    assert!(matches!(wide.vals, Vals::Wide(_)));
    assert_eq!(
        wide.get(k2),
        Some(BlockRef {
            run: 0,
            offset: max_compact + 1
        })
    );
}

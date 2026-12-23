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
        Vals::CompactGen(v) => v.len(),
        Vals::Wide(v) => v.len(),
    };
    assert_eq!(map.keys.len(), val_len);
    let occupied = map.keys.iter().filter(|&&k| k != 0).count() + usize::from(map.zero.is_some());
    assert_eq!(map.len(), occupied);
    assert_eq!(map.is_empty(), occupied == 0);
    assert_eq!(map.iter().count(), occupied);
    assert_eq!(map.places().count(), occupied);
    assert_eq!(map.places_tracked().count(), occupied);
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
        for step in 0..40_000u64 {
            let wide = step >= wide_step;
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
        }
        let seen: Vec<(SequenceHash, BlockRef)> = table.iter().collect();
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

#[test]
fn tracked_compact_to_compact_gen_to_wide_preserves_generations_zero_and_grow() {
    let mut map = ChainBlockMap::default();
    let k0 = SequenceHash(map.key(0));
    let k1 = SequenceHash(map.key(1));
    let k2 = SequenceHash(map.key(2));
    let k3 = SequenceHash(map.key(3));
    let k_wide = SequenceHash(map.key(4));

    assert_eq!(map.get_tracked(k0), None);
    assert_eq!(map.remove_tracked(k0), None);

    let g0 = TrackedRef {
        at: BlockRef {
            run: MAX_COMPACT_RUN,
            offset: OFFSET_MASK,
        },
        generation: 0,
    };
    let g0_b = TrackedRef {
        at: BlockRef { run: 7, offset: 9 },
        generation: 0,
    };
    assert_eq!(map.insert_tracked(k0, g0), None);
    assert_eq!(map.insert_tracked(k1, g0_b), None);
    assert!(matches!(map.vals, Vals::Compact(_)));
    assert_eq!(map.get_tracked(k0), Some(g0));
    assert_eq!(map.get_tracked(k1), Some(g0_b));

    let g1 = TrackedRef {
        at: BlockRef {
            run: MAX_COMPACT_RUN,
            offset: 4_090,
        },
        generation: 1,
    };
    let g_max = TrackedRef {
        at: BlockRef {
            run: 42,
            offset: OFFSET_MASK,
        },
        generation: u32::MAX,
    };
    assert_eq!(map.insert_tracked(k2, g1), None);
    assert!(matches!(map.vals, Vals::CompactGen(_)));
    assert_eq!(map.insert_tracked(k3, g_max), None);
    assert!(matches!(map.vals, Vals::CompactGen(_)));
    assert_eq!(map.get_tracked(k0), Some(g0));
    assert_eq!(map.get_tracked(k1), Some(g0_b));
    assert_eq!(map.get_tracked(k2), Some(g1));
    assert_eq!(map.get_tracked(k3), Some(g_max));

    for i in 10..40u64 {
        let k = SequenceHash(map.key(i * 13));
        let entry = TrackedRef {
            at: BlockRef {
                run: 100 + i as u32,
                offset: i as u32,
            },
            generation: (i as u32) * 7,
        };
        assert_eq!(map.insert_tracked(k, entry), None);
    }
    assert!(matches!(map.vals, Vals::CompactGen(_)));
    assert!(map.capacity() >= 64);
    assert_eq!(map.get_tracked(k0), Some(g0));
    assert_eq!(map.get_tracked(k1), Some(g0_b));
    assert_eq!(map.get_tracked(k2), Some(g1));
    assert_eq!(map.get_tracked(k3), Some(g_max));
    assert_table_invariants(&map);

    let wide_entry = TrackedRef {
        at: BlockRef {
            run: MAX_COMPACT_RUN + 1,
            offset: OFFSET_MASK + 1,
        },
        generation: 0xDEAD_BEEF,
    };
    assert_eq!(map.insert_tracked(k_wide, wide_entry), None);
    assert!(matches!(map.vals, Vals::Wide(_)));
    assert_eq!(map.get_tracked(k0), Some(g0));
    assert_eq!(map.get_tracked(k1), Some(g0_b));
    assert_eq!(map.get_tracked(k2), Some(g1));
    assert_eq!(map.get_tracked(k3), Some(g_max));
    assert_eq!(map.get_tracked(k_wide), Some(wide_entry));
    assert_eq!(map.remove_tracked(k3), Some(g_max));
    assert_eq!(map.remove_tracked(k0), Some(g0));
    assert_table_invariants(&map);

    let mut direct_wide = ChainBlockMap::default();
    let kw = SequenceHash(direct_wide.key(5));
    assert_eq!(direct_wide.insert_tracked(kw, wide_entry), None);
    assert!(matches!(direct_wide.vals, Vals::Wide(_)));
    assert_eq!(direct_wide.get_tracked(kw), Some(wide_entry));
}

#[test]
fn tracked_batches_and_places_preserve_generations_across_all_modes() {
    let mut map = ChainBlockMap::default();
    let k0 = SequenceHash(map.key(0));
    let mut keys: Vec<SequenceHash> = (1..=15u64).map(|i| SequenceHash(map.key(i))).collect();
    keys.insert(3, k0);

    let gen0 = TrackedRef {
        at: BlockRef { run: 11, offset: 0 },
        generation: 0,
    };
    let mut moved = Vec::new();
    map.insert_run_tracked(keys.iter().copied(), gen0, |o, n| moved.push((o, n)));
    assert!(matches!(map.vals, Vals::Compact(_)));
    assert!(moved.is_empty());

    let gen1 = TrackedRef {
        at: BlockRef { run: 11, offset: 0 },
        generation: 1,
    };
    map.insert_run_tracked(keys.iter().copied(), gen1, |o, n| moved.push((o, n)));
    assert!(matches!(map.vals, Vals::CompactGen(_)));
    assert_eq!(moved.len(), keys.len());
    for (i, &(old, new)) in moved.iter().enumerate() {
        assert_eq!(
            old,
            TrackedRef {
                at: BlockRef {
                    run: 11,
                    offset: i as u32
                },
                generation: 0
            }
        );
        assert_eq!(
            new,
            TrackedRef {
                at: BlockRef {
                    run: 11,
                    offset: i as u32
                },
                generation: 1
            }
        );
    }

    moved.clear();
    map.insert_run_tracked(keys.iter().copied(), gen1, |o, n| moved.push((o, n)));
    assert!(moved.is_empty());

    let places: Vec<TrackedRef> = map.places_tracked().collect();
    assert_eq!(places.len(), keys.len());
    assert_eq!(places[0], map.get_tracked(k0).unwrap());
    assert!(places.iter().all(|p| p.generation == 1 && p.at.run == 11));
    assert_eq!(
        places.iter().map(|p| p.at).collect::<Vec<_>>(),
        map.iter().map(|(_, at)| at).collect::<Vec<_>>()
    );

    let mut removed = Vec::new();
    map.remove_all_tracked(&keys[..6], |entry| removed.push(entry));
    assert_eq!(removed.len(), 6);
    for (i, &entry) in removed.iter().enumerate() {
        assert_eq!(
            entry,
            TrackedRef {
                at: BlockRef {
                    run: 11,
                    offset: i as u32
                },
                generation: 1
            }
        );
    }
    assert_eq!(
        map.remove_tracked(keys[6]),
        Some(TrackedRef {
            at: BlockRef { run: 11, offset: 6 },
            generation: 1,
        })
    );
    assert_table_invariants(&map);

    let wide_first = TrackedRef {
        at: BlockRef {
            run: 11,
            offset: OFFSET_MASK - 1,
        },
        generation: u32::MAX,
    };
    moved.clear();
    map.insert_run_tracked(keys[7..].iter().copied(), wide_first, |o, n| {
        moved.push((o, n));
    });
    assert!(matches!(map.vals, Vals::Wide(_)));
    assert_eq!(moved.len(), keys.len() - 7);
    for (i, &(old, new)) in moved.iter().enumerate() {
        assert_eq!(old.generation, 1);
        assert_eq!(new.generation, u32::MAX);
        assert_eq!(new.at.offset, OFFSET_MASK - 1 + i as u32);
    }
    let mut wide_removed = Vec::new();
    map.remove_all_tracked(&keys[7..], |entry| wide_removed.push(entry));
    assert_eq!(wide_removed.len(), keys.len() - 7);
    assert!(wide_removed.iter().all(|e| e.generation == u32::MAX));
    assert!(map.is_empty());
    assert_table_invariants(&map);
}

#[test]
fn randomized_tracked_operations_across_compact_gen_and_wide() {
    let mut rng = Rng(20261222);
    let mut table = ChainBlockMap::default();
    let mut model: FxHashMap<SequenceHash, TrackedRef> = FxHashMap::default();
    let k0 = SequenceHash(table.key(0));
    let draw_key = |r: &mut Rng| {
        let n = r.next() % 512;
        if n < 16 {
            k0
        } else {
            SequenceHash(n.wrapping_mul(0x9E37_79B9_7F4A_7C15))
        }
    };
    for step in 0..20_000u64 {
        let gen_val = if step < 4_000 {
            0
        } else if rng.next().is_multiple_of(5) {
            u32::MAX
        } else {
            (rng.next() % 17) as u32
        };
        let wide = step >= 12_000 && rng.next().is_multiple_of(4);
        let draw_entry = |r: &mut Rng| TrackedRef {
            at: if wide {
                BlockRef {
                    run: MAX_COMPACT_RUN + 1 + (r.next() % 100) as u32,
                    offset: OFFSET_MASK + 1 + (r.next() % 100) as u32,
                }
            } else {
                at(r.next())
            },
            generation: gen_val,
        };
        match rng.next() % 10 {
            0..=3 => {
                let k = draw_key(&mut rng);
                let v = draw_entry(&mut rng);
                assert_eq!(
                    table.insert_tracked(k, v),
                    model.insert(k, v),
                    "step {step}"
                );
            }
            4..=5 => {
                let k = draw_key(&mut rng);
                assert_eq!(table.remove_tracked(k), model.remove(&k), "step {step}");
            }
            6 => {
                let keys: Vec<SequenceHash> =
                    (0..(rng.next() % 24)).map(|_| draw_key(&mut rng)).collect();
                let mut got = Vec::new();
                table.remove_all_tracked(&keys, |r| got.push(r));
                let expected: Vec<TrackedRef> =
                    keys.iter().filter_map(|k| model.remove(k)).collect();
                assert_eq!(got, expected, "step {step}");
            }
            7 => {
                let keys: Vec<SequenceHash> =
                    (0..(rng.next() % 16)).map(|_| draw_key(&mut rng)).collect();
                let first = draw_entry(&mut rng);
                let mut got_moved = Vec::new();
                table.insert_run_tracked(keys.iter().copied(), first, |o, n| {
                    got_moved.push((o, n));
                });
                let mut exp_moved = Vec::new();
                for (idx, &k) in keys.iter().enumerate() {
                    let v = TrackedRef {
                        at: BlockRef {
                            run: first.at.run,
                            offset: first.at.offset + idx as u32,
                        },
                        generation: first.generation,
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
                assert_eq!(table.get_tracked(k), model.get(&k).copied(), "step {step}");
            }
        }
        assert_eq!(table.len(), model.len(), "step {step}");
    }
    assert_table_invariants(&table);
    let mut got_places: Vec<(u32, u32, u32)> = table
        .places_tracked()
        .map(|e| (e.at.run, e.at.offset, e.generation))
        .collect();
    got_places.sort_unstable();
    let mut exp_places: Vec<(u32, u32, u32)> = model
        .values()
        .map(|e| (e.at.run, e.at.offset, e.generation))
        .collect();
    exp_places.sort_unstable();
    assert_eq!(got_places, exp_places);
}

#[test]
fn stale_parent_flag_defaults_false_and_resets_on_default() {
    let mut map = ChainBlockMap::default();
    assert!(!map.saw_stale_parent());
    map.mark_stale_parent();
    assert!(map.saw_stale_parent());
    let fresh = std::mem::take(&mut map);
    assert!(fresh.saw_stale_parent());
    assert!(!map.saw_stale_parent());
}

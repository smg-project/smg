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

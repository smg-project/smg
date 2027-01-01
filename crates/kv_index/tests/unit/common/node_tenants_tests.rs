use std::{
    hash::BuildHasher,
    sync::{
        atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering},
        mpsc, Arc, Barrier,
    },
    thread,
    time::Duration,
};

use super::super::{
    intern_tenant, NodeTenants, TenantHashBuilder, TenantId, MATCHED_TENANTS_CAP, TENANT_ROW_WRITES,
};

#[test]
fn node_tenants_finds_a_key_by_handle_and_by_name() {
    let name = "http://nt-by-handle-and-by-name:8000";
    let other_name = "http://nt-by-handle-and-by-name:8001";
    let map = NodeTenants::new();
    let key = intern_tenant(name);
    let other = intern_tenant(other_name);
    let own: TenantId = Arc::from(name);
    let other_own: TenantId = Arc::from(other_name);
    assert!(!Arc::ptr_eq(&own, &key));
    let finds = |stamp: u64| {
        assert_eq!(map.get(&key), Some(stamp));
        assert_eq!(map.get(name), Some(stamp));
        assert_eq!(map.get(&own), Some(stamp));
        assert!(map.contains_key(&key) && map.contains_key(name) && map.contains_key(&own));
    };
    let misses_other = || {
        assert_eq!(map.get(&other), None);
        assert_eq!(map.get(other_name), None);
        assert_eq!(map.get(&other_own), None);
        assert!(!map.contains_key(&other) && !map.contains_key(other_name));
        assert!(!map.contains_key(&other_own));
    };

    map.insert(key.clone(), 7);
    assert_eq!(map.capacity(), 0, "one tenant is held inline");
    finds(7);
    misses_other();

    assert_eq!(map.insert(other.clone(), 9), None);
    assert!(
        map.capacity() > 0,
        "a second tenant promotes to the hash map"
    );
    finds(7);
    assert_eq!(map.get(&other), Some(9));
    assert_eq!(map.get(other_name), Some(9));
    assert_eq!(map.get(&other_own), Some(9));
    assert_eq!(map.insert(key.clone(), 8), Some(7));
    finds(8);

    assert_eq!(map.remove(&other_own).map(|(_, stamp)| stamp), Some(9));
    assert_eq!(map.capacity(), 0, "one tenant left demotes to inline");
    finds(8);
    misses_other();

    assert_eq!(map.remove(name).map(|(_, stamp)| stamp), Some(8));
    assert!(map.is_empty());
}

#[test]
fn colliding_keys_stay_distinct_in_node_tenants() {
    let hasher = TenantHashBuilder::default();
    let name_a = "http://nt-collide-0:8000";
    let hash_a = hasher.hash_one(name_a);
    let name_b = (1_u32..)
        .map(|i| format!("http://nt-collide-{i}:8000"))
        .find(|cand| {
            let h = hasher.hash_one(cand.as_str());
            (h >> 55) == (hash_a >> 55) && (h & 0xf) == (hash_a & 0xf)
        })
        .expect("collision on top 9 bits and low 4 bucket bits");

    let key_a = intern_tenant(name_a);
    let key_b = intern_tenant(&name_b);
    let own_b: TenantId = Arc::from(name_b.as_str());
    let tenants = NodeTenants::new();
    tenants.insert(key_a.clone(), 11);
    assert_eq!(tenants.get(&key_b), None);
    assert_eq!(tenants.get(name_b.as_str()), None);
    assert_eq!(tenants.get(&own_b), None);
    tenants.insert(key_b.clone(), 22);
    assert!(tenants.capacity() > 0);
    assert_eq!(tenants.iter().count(), 2);
    assert_eq!(tenants.get(&key_a), Some(11));
    assert_eq!(tenants.get(&key_b), Some(22));
    assert_eq!(tenants.get(name_a), Some(11));
    assert_eq!(tenants.get(name_b.as_str()), Some(22));
    assert_eq!(tenants.get(&own_b), Some(22));
    assert_eq!(tenants.remove(name_a).map(|(_, v)| v), Some(11));
    assert_eq!(tenants.capacity(), 0);
    assert_eq!(tenants.get(&key_a), None);
    assert_eq!(tenants.get(name_a), None);
    assert_eq!(tenants.get(&key_b), Some(22));
    assert_eq!(tenants.get(name_b.as_str()), Some(22));
    assert_eq!(tenants.get(&own_b), Some(22));
}

#[test]
fn node_tenants_updates_stamps_under_a_held_read_guard() {
    let written = || TENANT_ROW_WRITES.with(std::cell::Cell::get);
    let inline_map = NodeTenants::new();
    let t1 = intern_tenant("http://node-tenants-race-1:8000");
    let t2 = intern_tenant("http://node-tenants-race-2:8000");
    assert_eq!(inline_map.insert(t1.clone(), 7), None);
    let before_inline = written();
    let inline_guard = inline_map.ensure_zero_guard(&t1);
    drop(inline_guard);
    assert_eq!(written() - before_inline, 0);
    assert_eq!(inline_map.get(&t1), Some(7));

    assert!(!inline_map.write_lock().upsert_locked(&t1, 0, |v| {
        v.store(19, Ordering::Relaxed);
    }));
    assert_eq!(inline_map.get(&t1), Some(19));
    assert!(inline_map.write_lock().upsert_locked(&t2, 23, |_| {}));
    assert!(!inline_map.write_lock().upsert_locked(&t2, 0, |v| {
        v.store(29, Ordering::Relaxed);
    }));
    assert_eq!(inline_map.get(&t2), Some(29));

    let (done_tx, done_rx) = mpsc::channel();
    let read_guard = inline_map.read_lock();
    let (worker_result, recv_result) = thread::scope(|scope| {
        let worker = scope.spawn(|| {
            assert!(inline_map.touch_existing(&t1, 31));
            assert_eq!(inline_map.get(&t1), Some(31));
            assert_eq!(inline_map.insert(t2.clone(), 37), Some(29));
            assert_eq!(inline_map.get(&t2), Some(37));
            assert!(!inline_map.upsert_max(&t1, 41));
            assert_eq!(inline_map.get(&t1), Some(41));
            assert!(!inline_map.upsert_max(&t1, 10));
            assert_eq!(inline_map.get(&t1), Some(41));
            inline_map.restamp_drawn(&t1, 43, || panic!("a second draw"));
            assert_eq!(inline_map.get(&t1), Some(43));
            inline_map.restamp_drawn(&t1, 42, || 44);
            assert_eq!(inline_map.get(&t1), Some(43));
            assert!(inline_map.first_key().is_some());
            let touched = inline_map.touch_first(53).expect("touch_first");
            assert_eq!(inline_map.get(&touched), Some(53));
            let _existing_zero = inline_map.ensure_zero_guard(&t1);
            let _ = done_tx.send(());
        });
        let recv_result = done_rx.recv_timeout(Duration::from_secs(2));
        drop(read_guard);
        (worker.join(), recv_result)
    });
    worker_result.expect("shared-lock updates panicked");
    recv_result.expect("shared-lock updates blocked on a held read guard");

    let t3 = intern_tenant("http://node-tenants-race-3:8000");
    inline_map.restamp_drawn(&t3, 88, || 89);
    assert!(!inline_map.contains_key(&t3));
    assert_eq!(inline_map.insert(t3.clone(), 88), None);
    assert_eq!(inline_map.get(&t3), Some(88));

    for _ in 0..64 {
        assert!(inline_map.insert(t1.clone(), 5).is_some());
        let start = Barrier::new(2);
        let (old_a, old_b) = thread::scope(|scope| {
            let a = scope.spawn(|| {
                start.wait();
                inline_map.insert(t1.clone(), 10).expect("a replaced")
            });
            let b = scope.spawn(|| {
                start.wait();
                inline_map.insert(t1.clone(), 12).expect("b replaced")
            });
            (a.join().unwrap(), b.join().unwrap())
        });
        let mut seen = [old_a, old_b, inline_map.get(&t1).expect("final")];
        seen.sort_unstable();
        assert_eq!(seen, [5, 10, 12]);
    }
}

#[test]
fn promotion_demotion_preserves_stamps_and_single_visibility() {
    struct SignalOnDrop<'a> {
        done: &'a AtomicBool,
        failed: &'a AtomicBool,
    }
    impl Drop for SignalOnDrop<'_> {
        fn drop(&mut self) {
            self.done.store(true, Ordering::Release);
            if thread::panicking() {
                self.failed.store(true, Ordering::Release);
            }
        }
    }

    let map = NodeTenants::new();
    let t0 = intern_tenant("http://nt-promote-demote-0:8000");
    let t1 = intern_tenant("http://nt-promote-demote-1:8000");
    let t2 = intern_tenant("http://nt-promote-demote-2:8000");
    let t3 = intern_tenant("http://nt-promote-demote-3:8000");
    map.insert(t0.clone(), 1);

    let rounds: u64 = if cfg!(miri) { 40 } else { 10_000 };
    let min_work: usize = if cfg!(miri) { 10 } else { 100 };
    let failed = AtomicBool::new(false);
    let stop = AtomicBool::new(false);
    let churn_done = AtomicBool::new(false);
    let reader_done = AtomicBool::new(false);
    let upserter_done = AtomicBool::new(false);
    let transitions = AtomicUsize::new(0);
    let reader_checks = AtomicUsize::new(0);
    let upserter_checks = AtomicUsize::new(0);
    let start = Barrier::new(4);

    thread::scope(|scope| {
        let stamper = scope.spawn(|| {
            let _signal = SignalOnDrop {
                done: &stop,
                failed: &failed,
            };
            start.wait();
            let mut prev_seen = 1u64;
            let mut stamp = 2u64;
            while !failed.load(Ordering::Acquire)
                && (stamp <= rounds
                    || (!churn_done.load(Ordering::Acquire)
                        && transitions.load(Ordering::Acquire) < min_work)
                    || (!reader_done.load(Ordering::Acquire)
                        && reader_checks.load(Ordering::Acquire) < min_work)
                    || (!upserter_done.load(Ordering::Acquire)
                        && upserter_checks.load(Ordering::Acquire) < min_work))
            {
                assert!(map.touch_existing(&t0, stamp), "t0 vanished at {stamp}");
                let got = map.get(&t0).expect("t0 missing on get");
                assert!(
                    got >= stamp && got >= prev_seen,
                    "stamp regressed: got {got}, expected >= max({stamp}, {prev_seen})"
                );
                prev_seen = got;
                stamp += 1;
            }
        });
        let churn = scope.spawn(|| {
            let _signal = SignalOnDrop {
                done: &churn_done,
                failed: &failed,
            };
            start.wait();
            let mut done = 0usize;
            while !failed.load(Ordering::Acquire)
                && (!stop.load(Ordering::Acquire) || done < min_work)
            {
                assert!(map.upsert_max(&t1, 10));
                assert!(map.capacity() > 0, "expected Inline -> Many promotion");
                assert!(map.upsert_max(&t2, 20));
                assert!(map.upsert_max(&t3, 30));
                assert!(map.remove(&t3).is_some());
                assert!(map.remove(&t2).is_some());
                assert!(map.remove(&t1).is_some());
                assert_eq!(map.capacity(), 0, "expected Many -> Inline demotion");
                done += 1;
                transitions.store(done, Ordering::Release);
            }
        });
        let reader = scope.spawn(|| {
            let _signal = SignalOnDrop {
                done: &reader_done,
                failed: &failed,
            };
            start.wait();
            let mut done = 0usize;
            while !failed.load(Ordering::Acquire)
                && (!stop.load(Ordering::Acquire) || done < min_work)
            {
                assert!(!map.is_empty(), "is_empty was true while t0 owned node");
                let iter_count = map.iter().filter(|entry| entry.key() == &t0).count();
                assert_eq!(iter_count, 1, "iter saw t0 {iter_count} times");
                let mut named = t0.clone();
                let matched = map.tenants_of_hit(&mut named);
                assert_eq!(named, t0);
                let matched_count = matched
                    .iter()
                    .filter(|id| id.as_ref() == t0.as_ref())
                    .count();
                assert_eq!(
                    matched_count, 1,
                    "matched_tenants saw t0 {matched_count} times"
                );
                done += 1;
                reader_checks.store(done, Ordering::Release);
            }
        });
        let upserter = scope.spawn(|| {
            let _signal = SignalOnDrop {
                done: &upserter_done,
                failed: &failed,
            };
            start.wait();
            let mut stamp = 1u64;
            let mut done = 0usize;
            while !failed.load(Ordering::Acquire)
                && (!stop.load(Ordering::Acquire) || done < min_work)
            {
                assert!(!map.upsert_max(&t0, stamp), "upsert_max re-attached t0");
                stamp += 1;
                done += 1;
                upserter_checks.store(done, Ordering::Release);
            }
        });
        stamper.join().unwrap();
        churn.join().unwrap();
        reader.join().unwrap();
        upserter.join().unwrap();
    });
    assert!(
        transitions.load(Ordering::Acquire) >= min_work,
        "expected >= {min_work} promote/demote transitions"
    );
    assert!(reader_checks.load(Ordering::Acquire) >= min_work);
    assert!(upserter_checks.load(Ordering::Acquire) >= min_work);
    assert!(map.get(&t0).expect("t0 final") >= rounds);
}

#[test]
fn a_hit_names_the_tenant_it_came_with_while_that_one_holds_the_node() {
    let key = |i: usize| intern_tenant(&format!("nt-of-hit-{i}"));
    let empty = NodeTenants::new();
    assert!(empty.read_guard().is_empty());
    assert!(empty.read_guard().tenants_of_hit(&mut key(0)).is_empty());
    let mut empty_out = [const { None }; MATCHED_TENANTS_CAP];
    assert_eq!(empty.capture_hit_keys(&mut key(0), &mut empty_out), 0);
    for count in [1, 2, MATCHED_TENANTS_CAP, 3 * MATCHED_TENANTS_CAP] {
        let map = NodeTenants::new();
        for i in 0..count {
            map.insert(key(i), 1);
        }
        assert!(!map.read_guard().is_empty());
        for i in 0..=count {
            let mut named = key(i);
            let listed = map.tenants_of_hit(&mut named);
            assert_eq!(listed.len(), count.min(MATCHED_TENANTS_CAP));
            assert!(map.contains_key(&named), "{named} of {count}");
            assert!(i == count || named == key(i), "{named} for {i} of {count}");

            let mut guard_named = key(i);
            let guard_listed = map.read_guard().tenants_of_hit(&mut guard_named);
            assert_eq!(guard_listed, listed);
            assert_eq!(guard_named, named);

            let mut cap_named = key(i);
            let mut out = [const { None }; MATCHED_TENANTS_CAP];
            let cap_len = map.capture_hit_keys(&mut cap_named, &mut out);
            assert_eq!(cap_len, listed.len());
            assert_eq!(cap_named, named);
            let cap_ids: Vec<TenantId> = out[..cap_len]
                .iter()
                .map(|k| TenantId::from(k.as_ref().expect("slot").clone()))
                .collect();
            assert_eq!(cap_ids, listed);
        }
    }
}

#[test]
fn for_each_key_mut_visits_empty_inline_and_many_entries() {
    let mut map = NodeTenants::new();
    let t1 = intern_tenant("http://nt-foreach-1:8000");
    let t2 = intern_tenant("http://nt-foreach-2:8000");
    let t3 = intern_tenant("http://nt-foreach-3:8000");

    let mut keys = Vec::new();
    map.for_each_key_mut(|key| keys.push(key.to_string()));
    assert!(keys.is_empty());

    map.insert(t1.clone(), 1);
    map.for_each_key_mut(|key| keys.push(key.to_string()));
    assert_eq!(keys, ["http://nt-foreach-1:8000"]);
    keys.clear();

    map.insert(t2.clone(), 2);
    map.insert(t3.clone(), 3);
    map.for_each_key_mut(|key| keys.push(key.to_string()));
    keys.sort();
    assert_eq!(
        keys,
        [
            "http://nt-foreach-1:8000",
            "http://nt-foreach-2:8000",
            "http://nt-foreach-3:8000",
        ]
    );
}

#[test]
fn restamp_keeps_the_newest_draw_and_lowers_a_stamp_ahead_of_the_clock() {
    let key = intern_tenant("http://restamp:8000");
    let other = intern_tenant("http://restamp:8001");
    let absent = intern_tenant("http://restamp:8002");
    // Each case: the stamp before, the draws in order, the stamp after, the draws taken.
    let cases: [(u64, &[u64], u64, usize); 6] = [
        (5, &[10], 10, 1),                // an older stamp: one draw, stored
        (10, &[10], 10, 1),               // an equal stamp: one draw, nothing to lower
        (12, &[10, 13], 12, 2),           // a later draw landed first: it stands
        (u64::MAX, &[10, 11, 12], 12, 3), // ahead of the clock: lowered, the last draw stands
        (11, &[10, 11, 12], 11, 3), // level with the second draw, which the clock has passed since
        (u64::MAX - 1, &[0, 1, 2], 2, 3),
    ];
    for many in [false, true] {
        for (before, draws, after, taken) in cases {
            let map = NodeTenants::new();
            map.insert(key.clone(), before);
            if many {
                map.insert(other.clone(), 1);
            }
            assert_eq!(map.capacity() > 0, many);
            let mut drawn = 0;
            let mut next = || {
                drawn += 1;
                draws[drawn - 1]
            };
            map.restamp(&absent, &mut next);
            map.restamp(&key, &mut next);
            assert_eq!(
                (map.get(&key), drawn),
                (Some(after), taken),
                "{before} {draws:?}"
            );
            assert!(!map.contains_key(&absent));
            assert_eq!(map.get(&other), many.then_some(1));
        }
    }

    // While a lowering lookup is parked between read and write, the stamp is lowered and raised
    // back to `u64::MAX` (ABA). The stalled lookup never writes its stale first draw: once it
    // acquires the write lock it draws again and stores that later draw.
    let map = NodeTenants::new();
    map.insert(key.clone(), u64::MAX);
    let (seen_tx, seen_rx) = mpsc::channel();
    let guard = map.read_lock();
    thread::scope(|scope| {
        let worker = scope.spawn(|| {
            let mut drawn = 0_usize;
            map.restamp(&key, || {
                drawn += 1;
                if drawn == 2 {
                    seen_tx.send(()).expect("notify");
                }
                [10, 11, 30][drawn - 1]
            });
            assert_eq!(drawn, 3);
        });
        seen_rx
            .recv_timeout(Duration::from_secs(2))
            .expect("worker reached lowering path");
        for _ in 0..1_000_000 {
            if map.is_write_locked() {
                break;
            }
            thread::yield_now();
        }
        assert!(map.is_write_locked(), "worker never waited for write lock");
        let slot = guard.get(&key).expect("slot");
        slot.store(22, Ordering::Relaxed);
        slot.fetch_max(u64::MAX, Ordering::Relaxed);
        assert_eq!(slot.load(Ordering::Relaxed), u64::MAX);
        drop(guard);
        worker.join().expect("worker panicked");
    });
    assert_eq!(map.get(&key), Some(30));
}

#[test]
fn restamp_reads_the_stamp_again_under_the_write_lock() {
    let key = intern_tenant("http://nt-restamp-again:8000");
    // A stamp, what another thread leaves of it between the two locks of a restamp that draws 10, 11
    // and 20, and where it ends: only a stamp ahead of the last draw is lowered.
    let cases = [
        (1_000, 1_000, 20),
        (1_000, u64::MAX, 20),
        (1_000, 15, 15),
        (12, 12, 12),
    ];
    for (stamp, left, expected) in cases {
        let map = NodeTenants::new();
        map.insert(key.clone(), stamp);
        let mut draws = [10, 11, 20].into_iter();
        map.restamp(&key, || {
            let draw = draws.next().expect("draw");
            if draw == 11 {
                assert!(!map.is_write_locked(), "drew again under the wrong lock");
                map.insert(key.clone(), left);
            }
            draw
        });
        assert_eq!(map.get(&key), Some(expected), "{stamp} left at {left}");
    }
}

#[test]
fn restamp_race_with_promote_demote_and_removal() {
    struct StopOnDrop<'a>(&'a AtomicBool);
    impl Drop for StopOnDrop<'_> {
        fn drop(&mut self) {
            self.0.store(true, Ordering::Release);
        }
    }

    let t0 = intern_tenant("http://nt-restamp-race-0:8000");
    let t1 = intern_tenant("http://nt-restamp-race-1:8000");
    let t2 = intern_tenant("http://nt-restamp-race-2:8000");

    // Foreign restamp sees `u64::MAX` under the read lock while another thread queues on the write
    // lock to remove `t0` and demote `Many -> Inline`: restamp must not re-insert `t0` or drop `t1`.
    let map = NodeTenants::new();
    map.insert(t0.clone(), u64::MAX);
    map.insert(t1.clone(), 77);
    let (tx, rx) = mpsc::channel();
    thread::scope(|scope| {
        let (map_ref, t0_ref) = (&map, &t0);
        let remover = scope.spawn(move || {
            rx.recv_timeout(Duration::from_secs(2)).expect("notified");
            map_ref.remove(t0_ref).map(|(_, v)| v)
        });
        let worker = scope.spawn(|| {
            let mut draws = 0usize;
            map.restamp(&t0, || {
                draws += 1;
                if draws == 2 {
                    tx.send(()).expect("notify remover");
                    for _ in 0..1_000_000 {
                        if map.is_write_locked() {
                            break;
                        }
                        thread::yield_now();
                    }
                }
                [10, 11, 12][draws - 1]
            });
            draws
        });
        let removed = remover.join().expect("remover panicked");
        let draws = worker.join().expect("worker panicked");
        assert!(
            matches!((draws, removed), (2, Some(u64::MAX)) | (3, Some(12))),
            "unexpected removal-race outcome: draws={draws} removed={removed:?}"
        );
    });
    assert!(!map.contains_key(&t0), "restamp re-inserted removed t0");
    assert_eq!(map.get(&t1), Some(77), "t1 lost during demote+restamp race");
    assert_eq!(map.capacity(), 0, "did not demote to inline");

    // Concurrent restamps with periodic foreign `u64::MAX` injections racing promote/demote churn.
    let map2 = NodeTenants::new();
    map2.insert(t0.clone(), u64::MAX);
    let clock = AtomicU64::new(100);
    let iters = if cfg!(miri) { 30 } else { 10_000 };
    let stop = AtomicBool::new(false);
    let start = Barrier::new(3);
    thread::scope(|scope| {
        let r1 = scope.spawn(|| {
            let _stop = StopOnDrop(&stop);
            start.wait();
            for _ in 0..iters {
                let before = clock.load(Ordering::Relaxed);
                map2.restamp(&t0, || clock.fetch_add(1, Ordering::Relaxed));
                let after = map2.get(&t0).expect("t0 present");
                assert!(
                    after >= before,
                    "restamp regressed: after={after} < before={before}"
                );
            }
        });
        let r2 = scope.spawn(|| {
            let _stop = StopOnDrop(&stop);
            start.wait();
            while !stop.load(Ordering::Acquire) {
                let before = clock.load(Ordering::Relaxed);
                map2.restamp(&t0, || clock.fetch_add(1, Ordering::Relaxed));
                let after = map2.get(&t0).expect("t0 present");
                assert!(
                    after >= before,
                    "restamp r2 regressed: after={after} < before={before}"
                );
            }
        });
        let churn = scope.spawn(|| {
            let _stop = StopOnDrop(&stop);
            start.wait();
            let mut step = 0u32;
            while !stop.load(Ordering::Acquire) {
                map2.insert(t1.clone(), 1);
                map2.insert(t2.clone(), 2);
                if step.is_multiple_of(16) {
                    map2.touch_existing(&t0, u64::MAX);
                }
                map2.remove(&t2);
                map2.remove(&t1);
                step = step.wrapping_add(1);
            }
        });
        r1.join().unwrap();
        r2.join().unwrap();
        churn.join().unwrap();
    });
    map2.restamp(&t0, || clock.fetch_add(1, Ordering::Relaxed));
    let final_ts = map2.get(&t0).expect("t0 final");
    assert!((100..u64::MAX).contains(&final_ts));
}

#[test]
fn node_tenants_shrinks_sparse_many_table_with_hysteresis_and_snapshots_sorted() {
    // `capacity()` leaves out tombstoned slots, and how many removals leave depends on the group
    // width of the target, so it is exact only right after a resize. Elsewhere, bound it.

    // 1. A table at the floor of 14 slots stays there down to two owners.
    let small = NodeTenants::new();
    let small_keys: Vec<_> = (0..8)
        .map(|i| intern_tenant(&format!("http://nt-small-{i}:8000")))
        .collect();
    for (i, key) in small_keys.iter().enumerate() {
        small.insert(key.clone(), i as u64 + 1);
    }
    assert_eq!(small.capacity(), 14);
    for key in &small_keys[..6] {
        assert!(small.remove(key).is_some());
    }
    assert!(small.capacity() > 7, "len=2 must stay at the floor");

    // 2. Exact shrink boundaries: cap 56 stays 56 at len=14, where the target of `2 * (14 + 1)`
    // slots still needs 64 buckets, halves to 28 at len=13, halves to 14 at len=6, stays there at
    // len=2, demotes to 0 at len=1.
    let map = NodeTenants::new();
    let keys: Vec<_> = (0..30)
        .map(|i| intern_tenant(&format!("http://nt-shrink-{i}:8000")))
        .collect();
    for (i, key) in keys.iter().enumerate() {
        map.insert(key.clone(), i as u64 + 100);
    }
    assert_eq!(map.capacity(), 56);
    for key in &keys[..16] {
        assert!(map.remove(key).is_some());
    }
    assert!(map.capacity() > 28, "len=14 at cap=56 must not shrink");
    assert!(map.remove(&keys[16]).is_some());
    assert_eq!(map.capacity(), 28, "len=13 at cap=56 must halve to 28");

    // Hysteresis at shrink boundary (13 <-> 14): alternating insert/remove never resizes.
    for _ in 0..64 {
        assert_eq!(map.insert(keys[16].clone(), 200), None);
        assert!((15..=28).contains(&map.capacity()));
        assert!(map.remove(&keys[16]).is_some());
        assert!((15..=28).contains(&map.capacity()));
    }

    // Hysteresis at grow boundary (28 <-> 29): grows once 28 -> 56, then never shrinks back on 29 -> 28.
    for key in &keys[1..=16] {
        map.insert(key.clone(), 300);
    }
    assert_eq!(map.capacity(), 56);
    for _ in 0..64 {
        assert!(map.remove(&keys[1]).is_some());
        assert!((29..=56).contains(&map.capacity()));
        assert_eq!(map.insert(keys[1].clone(), 300), None);
        assert!((29..=56).contains(&map.capacity()));
    }

    for key in &keys[1..24] {
        assert!(map.remove(key).is_some());
    }
    assert_eq!(map.capacity(), 14, "len=6 must halve to 14");
    for key in &keys[24..28] {
        assert!(map.remove(key).is_some());
    }
    assert!((2..=14).contains(&map.capacity()), "len=2 stays at floor");
    assert!(map.remove(&keys[28]).is_some());
    assert_eq!(map.capacity(), 0, "len=1 demotes to inline");
    assert_eq!(map.get(&keys[29]), Some(129));
    assert!(map.remove(&keys[29]).is_some());
    assert!(map.is_empty());

    // 3. Large peak (1,000 -> 2): shrinks from 1,792 slots down to 14.
    let big = NodeTenants::new();
    let big_keys: Vec<_> = (0..1_000)
        .map(|i| intern_tenant(&format!("http://nt-big-{i}:8000")))
        .collect();
    for (i, key) in big_keys.iter().enumerate() {
        big.insert(key.clone(), i as u64 + 1);
    }
    assert!(big.capacity() >= 1_000);
    for key in &big_keys[2..] {
        assert!(big.remove(key).is_some());
    }
    assert!(big.capacity() <= 14);
    assert_eq!(big.get(&big_keys[0]), Some(1));
    assert_eq!(big.get(&big_keys[1]), Some(2));

    // 4. `snapshot_sorted` across empty, inline, and many states; the stamps rise in another order
    // than the names.
    let snap_map = NodeTenants::new();
    assert!(snap_map.snapshot_sorted().is_empty());
    let z = intern_tenant("http://snap-z:8000");
    let a = intern_tenant("http://snap-a:8000");
    let m = intern_tenant("http://snap-m:8000");
    snap_map.insert(z.clone(), 30);
    assert_eq!(snap_map.snapshot_sorted(), vec![(Arc::clone(&z), 30)]);
    snap_map.insert(a.clone(), 20);
    snap_map.insert(m.clone(), 10);
    assert_eq!(
        snap_map.snapshot_sorted(),
        vec![
            (Arc::clone(&a), 20),
            (Arc::clone(&m), 10),
            (Arc::clone(&z), 30),
        ]
    );
}

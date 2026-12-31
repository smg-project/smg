use std::sync::Barrier;

use openai_protocol::worker::WorkerStatus;
use smg_worker::{identity::basic::WorkerType, test_support::no_health_check};

use super::*;
use crate::{
    policies::{
        get_healthy_worker_indices, test_support::make_workers, with_pre_admitted, NamedList,
    },
    routers::grpc::backend_client::BasicWorkerBuilder,
};

#[test]
fn test_round_robin_selection() {
    let policy = RoundRobinPolicy::new();
    let workers = make_workers(&["http://w1:8000", "http://w2:8000", "http://w3:8000"]);

    let info = SelectWorkerInfo::default();
    assert_eq!(policy.select_worker(&workers, &info), Some(0));
    assert_eq!(policy.select_worker(&workers, &info), Some(1));
    assert_eq!(policy.select_worker(&workers, &info), Some(2));
    assert_eq!(policy.select_worker(&workers, &info), Some(0));
    assert_eq!(policy.select_worker(&workers, &info), Some(1));
}

#[test]
fn test_round_robin_with_unhealthy_workers() {
    let policy = RoundRobinPolicy::new();
    let workers = make_workers(&["http://w1:8000", "http://w2:8000", "http://w3:8000"]);

    workers[1].set_status(WorkerStatus::NotReady);

    let info = SelectWorkerInfo::default();
    assert_eq!(policy.select_worker(&workers, &info), Some(0));
    assert_eq!(policy.select_worker(&workers, &info), Some(2));
    assert_eq!(policy.select_worker(&workers, &info), Some(0));
    assert_eq!(policy.select_worker(&workers, &info), Some(2));
}

#[test]
fn test_round_robin_reset() {
    let policy = RoundRobinPolicy::new();
    let workers = make_workers(&["http://w1:8000", "http://w2:8000"]);

    let info = SelectWorkerInfo::default();
    assert_eq!(policy.select_worker(&workers, &info), Some(0));
    assert_eq!(policy.select_worker(&workers, &info), Some(1));

    policy.reset();
    assert_eq!(policy.select_worker(&workers, &info), Some(0));
}

fn assert_even_two_pool_coverage(prefill: [usize; 4], decode: [usize; 4]) {
    assert_eq!(
        prefill,
        [10, 10, 10, 10],
        "even two-pool round-robin coverage: prefill"
    );
    assert_eq!(
        decode,
        [10, 10, 10, 10],
        "even two-pool round-robin coverage: decode"
    );
}

fn make_regular_workers(prefix: &str, n: usize) -> Vec<Arc<dyn Worker>> {
    (0..n)
        .map(|i| {
            Arc::new(
                BasicWorkerBuilder::new(format!("http://{prefix}{i}:8000"))
                    .worker_type(WorkerType::Regular)
                    .health_config(no_health_check())
                    .build(),
            ) as Arc<dyn Worker>
        })
        .collect()
}

#[test]
fn test_one_instance_keeps_each_candidate_set_fair() {
    let prefill_workers = make_regular_workers("p", 4);
    let decode_workers = make_regular_workers("d", 4);
    let info = SelectWorkerInfo::default();

    let shared = RoundRobinPolicy::new();
    let mut shared_prefill = [0usize; 4];
    let mut shared_decode = [0usize; 4];
    for _ in 0..40 {
        let p = shared.select_worker(&prefill_workers, &info).unwrap();
        let d = shared.select_worker(&decode_workers, &info).unwrap();
        shared_prefill[p] += 1;
        shared_decode[d] += 1;
    }
    assert_even_two_pool_coverage(shared_prefill, shared_decode);
}

#[test]
fn test_a_set_that_shrinks_and_grows_keeps_rotating() {
    // A health change creates a new set here, starting at shared position 1.
    let workers = make_regular_workers("w", 3);
    let info = SelectWorkerInfo::default();
    let policy = RoundRobinPolicy::new();
    assert_eq!(policy.select_worker(&workers, &info), Some(0));
    workers[1].set_status(WorkerStatus::NotReady);
    assert_eq!(policy.select_worker(&workers, &info), Some(2));
    assert_eq!(policy.select_worker(&workers, &info), Some(0));
    workers[1].set_status(WorkerStatus::Ready);
    assert_eq!(policy.select_worker(&workers, &info), Some(1));
    assert_eq!(policy.select_worker(&workers, &info), Some(2));
}

#[test]
fn test_past_the_cap_a_new_set_evicts_the_least_recently_used() {
    let info = SelectWorkerInfo::default();
    let policy = RoundRobinPolicy::new();
    let hot = make_regular_workers("hot", 2);
    assert_eq!(policy.select_worker(&hot, &info), Some(0));
    let filler: Vec<Vec<Arc<dyn Worker>>> = (0..MAX_TRACKED_SETS + 3)
        .map(|i| make_regular_workers(&format!("f{i}-"), 1))
        .collect();
    for set in &filler[..MAX_TRACKED_SETS - 2] {
        policy.select_worker(set, &info);
    }
    assert_eq!(policy.select_worker(&hot, &info), Some(1));
    for set in &filler[MAX_TRACKED_SETS - 2..] {
        policy.select_worker(set, &info);
    }
    assert_eq!(policy.counters.len(), MAX_TRACKED_SETS);
    assert!(policy
        .counters
        .contains_key(&RoundRobinPolicy::set_key(&hot, &[0, 1])));
    assert!(!policy
        .counters
        .contains_key(&RoundRobinPolicy::set_key(&filler[0], &[0])));
    assert_eq!(policy.select_worker(&hot, &info), Some(0));
}

#[test]
fn test_independent_counters_pass_even_two_pool_coverage() {
    let prefill_workers = make_regular_workers("p", 4);
    let decode_workers = make_regular_workers("d", 4);
    let info = SelectWorkerInfo::default();

    let prefill_policy = RoundRobinPolicy::new();
    let decode_policy = RoundRobinPolicy::new();
    let mut indep_prefill = [0usize; 4];
    let mut indep_decode = [0usize; 4];
    for _ in 0..40 {
        let p = prefill_policy
            .select_worker(&prefill_workers, &info)
            .unwrap();
        let d = decode_policy.select_worker(&decode_workers, &info).unwrap();
        indep_prefill[p] += 1;
        indep_decode[d] += 1;
    }
    assert_even_two_pool_coverage(indep_prefill, indep_decode);
}

#[test]
fn a_set_is_its_handles_in_order() {
    let workers = make_regular_workers("w", 3);
    let key = RoundRobinPolicy::set_key(&workers, &[0, 1, 2]);
    let again: Vec<Arc<dyn Worker>> = workers.iter().map(Arc::clone).collect();
    assert_eq!(key, RoundRobinPolicy::set_key(&again, &[0, 1, 2]));
    let reversed: Vec<Arc<dyn Worker>> = workers.iter().rev().map(Arc::clone).collect();
    assert_ne!(key, RoundRobinPolicy::set_key(&reversed, &[0, 1, 2]));
    assert_ne!(key, RoundRobinPolicy::set_key(&workers, &[0, 2]));
    let replaced = make_regular_workers("w", 3);
    assert_ne!(key, RoundRobinPolicy::set_key(&replaced, &[0, 1, 2]));
}

#[test]
fn a_set_key_is_one_address_word_a_healthy_worker() {
    let workers = make_regular_workers("a-worker-under-a-long-host-name-", 8);
    workers[3].set_status(WorkerStatus::NotReady);
    let healthy = get_healthy_worker_indices(&workers, &SelectWorkerInfo::default());
    assert_eq!(healthy, [0, 1, 2, 4, 5, 6, 7]);
    let mut words = FxHasher::default();
    for &i in &healthy {
        words.write_usize(Arc::as_ptr(&workers[i]).addr());
    }
    assert_eq!(
        RoundRobinPolicy::set_key(&workers, &healthy),
        words.finish()
    );
}

fn pick_named(policy: &RoundRobinPolicy, list: &Arc<[Arc<dyn Worker>]>) -> Option<usize> {
    let info = SelectWorkerInfo {
        named: Some(NamedList {
            list,
            positions: None,
        }),
        ..Default::default()
    };
    policy.select_worker(list, &info)
}

#[test]
fn a_list_named_whole_rotates_by_row_under_its_own_address() {
    let list: Arc<[Arc<dyn Worker>]> = make_regular_workers("w", 3).into();
    let policy = RoundRobinPolicy::new();
    let named: Vec<_> = (0..5).map(|_| pick_named(&policy, &list)).collect();
    assert_eq!(named, [Some(0), Some(1), Some(2), Some(0), Some(1)]);
    assert_eq!(policy.counters.len(), 1);
    assert!(policy
        .counters
        .contains_key(&RoundRobinPolicy::list_key(&list)));
    assert!(!policy
        .counters
        .contains_key(&RoundRobinPolicy::set_key(&list, &[0, 1, 2])));

    let unnamed = RoundRobinPolicy::new();
    let info = SelectWorkerInfo::default();
    let walked: Vec<_> = (0..5)
        .map(|_| unnamed.select_worker(&list, &info))
        .collect();
    assert_eq!(walked, named);
}

#[test]
fn a_refused_row_falls_to_the_admitted_set_and_the_spread_stays_even() {
    let list: Arc<[Arc<dyn Worker>]> = make_regular_workers("w", 4).into();
    list[1].set_status(WorkerStatus::NotReady);
    let policy = RoundRobinPolicy::new();
    // The admitted set's rotation splits three refused turns evenly on top of nine direct picks.
    let mut picks = [0usize; 4];
    for _ in 0..12 {
        picks[pick_named(&policy, &list).unwrap()] += 1;
    }
    assert_eq!(picks, [4, 0, 4, 4]);
}

#[test]
fn a_row_is_asked_by_the_requests_own_admit_rule() {
    let list: Arc<[Arc<dyn Worker>]> = make_regular_workers("w", 3).into();
    list[0].set_overloaded(true);
    let policy = RoundRobinPolicy::new();
    let lifted = SelectWorkerInfo {
        overload_lifted: true,
        named: Some(NamedList {
            list: &list,
            positions: None,
        }),
        ..Default::default()
    };
    let walked: Vec<_> = (0..3)
        .map(|_| policy.select_worker(&list, &lifted))
        .collect();
    assert_eq!(walked, [Some(0), Some(1), Some(2)]);
    assert!(matches!(pick_named(&policy, &list), Some(1 | 2)));
}

#[test]
fn two_narrowings_of_one_list_each_keep_a_set_rotation() {
    let list: Arc<[Arc<dyn Worker>]> = make_regular_workers("w", 4).into();
    let rows = [[0usize, 2], [1, 3]];
    let candidates: [Vec<Arc<dyn Worker>>; 2] =
        rows.map(|rows| rows.iter().map(|&row| Arc::clone(&list[row])).collect());
    let policy = RoundRobinPolicy::new();
    let mut picks = [[0usize; 2]; 2];
    for _ in 0..4 {
        for (which, positions) in rows.iter().enumerate() {
            let info = SelectWorkerInfo {
                named: Some(NamedList {
                    list: &list,
                    positions: Some(&positions[..]),
                }),
                ..Default::default()
            };
            picks[which][policy.select_worker(&candidates[which], &info).unwrap()] += 1;
        }
    }
    assert_eq!(picks, [[2, 2], [2, 2]]);
}

#[test]
fn a_list_published_again_starts_a_rotation_of_its_own() {
    let workers = make_regular_workers("w", 3);
    let first: Arc<[Arc<dyn Worker>]> = workers.clone().into();
    let again: Arc<[Arc<dyn Worker>]> = workers.into();
    let policy = RoundRobinPolicy::new();
    assert_eq!(pick_named(&policy, &first), Some(0));
    assert_eq!(pick_named(&policy, &again), Some(1));
    assert_eq!(pick_named(&policy, &first), Some(1));
    assert_eq!(pick_named(&policy, &again), Some(2));
    assert_eq!(policy.counters.len(), 2);
}

#[test]
fn an_empty_named_list_has_no_pick() {
    let list: Arc<[Arc<dyn Worker>]> = Vec::new().into();
    assert_eq!(pick_named(&RoundRobinPolicy::new(), &list), None);
}

#[test]
fn select_admitted_handles_empty_and_all_unhealthy_without_recording_set() {
    let info = SelectWorkerInfo::default();
    let policy = RoundRobinPolicy::new();
    assert_eq!(policy.select_worker(&[], &info), None);
    assert!(policy.counters.is_empty());
    assert_eq!(policy.tick.load(Ordering::Relaxed), 0);

    for len in [4usize, INLINE_ADMITTED_CAP, INLINE_ADMITTED_CAP + 1] {
        let workers = make_regular_workers("down", len);
        for w in &workers {
            w.set_status(WorkerStatus::NotReady);
        }
        assert_eq!(policy.select_worker(&workers, &info), None);
        assert!(policy.counters.is_empty(), "len={len}");
        assert_eq!(policy.tick.load(Ordering::Relaxed), 0, "len={len}");
    }
}

#[test]
fn select_admitted_matches_reference_parity_across_inline_and_spill_boundaries() {
    let info = SelectWorkerInfo::default();

    // Multi-word inline mixed pool across words 0, 1, and 2.
    let multi_word = make_regular_workers("mw", 130);
    for idx in [0usize, 2, 63, 64, 66, 127, 129] {
        multi_word[idx].set_status(WorkerStatus::NotReady);
    }
    let expected_mw = get_healthy_worker_indices(&multi_word, &info);
    let mw_policy = RoundRobinPolicy::new();
    let mw_picks: Vec<usize> = (0..expected_mw.len() + 3)
        .map(|_| mw_policy.select_worker(&multi_word, &info).unwrap())
        .collect();
    let mw_want: Vec<usize> = (0..expected_mw.len() + 3)
        .map(|step| expected_mw[step % expected_mw.len()])
        .collect();
    assert_eq!(mw_picks, mw_want);
    assert!(mw_policy
        .counters
        .contains_key(&RoundRobinPolicy::set_key(&multi_word, &expected_mw)));

    // Exact inline boundary (1024) with mixed health including word-0 and word-15 bits.
    let at_cap = make_regular_workers("cap", INLINE_ADMITTED_CAP);
    for idx in [0usize, 63, 64, 511, INLINE_ADMITTED_CAP - 2] {
        at_cap[idx].set_status(WorkerStatus::NotReady);
    }
    let expected_cap = get_healthy_worker_indices(&at_cap, &info);
    let cap_policy = RoundRobinPolicy::new();
    assert_eq!(cap_policy.select_worker(&at_cap, &info), Some(1));
    assert_eq!(cap_policy.select_worker(&at_cap, &info), Some(2));
    let cap_key = RoundRobinPolicy::set_key(&at_cap, &expected_cap);
    cap_policy
        .counters
        .get(&cap_key)
        .expect("exact-cap set key recorded")
        .next
        .store(expected_cap.len() - 1, Ordering::Relaxed);
    assert_eq!(
        cap_policy.select_worker(&at_cap, &info),
        Some(INLINE_ADMITTED_CAP - 1)
    );
    assert_eq!(cap_policy.select_worker(&at_cap, &info), Some(1));

    // Over-cap (1025) all-healthy, first-rejected, and middle-rejected pools.
    let spill_len = INLINE_ADMITTED_CAP + 1;
    let spill_all = make_regular_workers("sa", spill_len);
    let sa_policy = RoundRobinPolicy::new();
    assert_eq!(sa_policy.select_worker(&spill_all, &info), Some(0));
    assert_eq!(sa_policy.select_worker(&spill_all, &info), Some(1));
    let all_indices: Vec<usize> = (0..spill_len).collect();
    let sa_key = RoundRobinPolicy::set_key(&spill_all, &all_indices);
    sa_policy
        .counters
        .get(&sa_key)
        .expect("over-cap all-healthy key recorded")
        .next
        .store(spill_len - 1, Ordering::Relaxed);
    assert_eq!(
        sa_policy.select_worker(&spill_all, &info),
        Some(spill_len - 1)
    );
    assert_eq!(sa_policy.select_worker(&spill_all, &info), Some(0));

    let spill_first_down = make_regular_workers("sf", spill_len);
    for idx in [0usize, 500, spill_len - 1] {
        spill_first_down[idx].set_status(WorkerStatus::NotReady);
    }
    let expected_sf = get_healthy_worker_indices(&spill_first_down, &info);
    let sf_policy = RoundRobinPolicy::new();
    assert_eq!(sf_policy.select_worker(&spill_first_down, &info), Some(1));
    assert_eq!(sf_policy.select_worker(&spill_first_down, &info), Some(2));
    let sf_key = RoundRobinPolicy::set_key(&spill_first_down, &expected_sf);
    sf_policy
        .counters
        .get(&sf_key)
        .expect("over-cap first-rejected key recorded")
        .next
        .store(expected_sf.len() - 1, Ordering::Relaxed);
    assert_eq!(
        sf_policy.select_worker(&spill_first_down, &info),
        Some(spill_len - 2)
    );
    assert_eq!(sf_policy.select_worker(&spill_first_down, &info), Some(1));

    let spill_mid_down = make_regular_workers("sm", spill_len);
    spill_mid_down[500].set_status(WorkerStatus::NotReady);
    let expected_sm = get_healthy_worker_indices(&spill_mid_down, &info);
    let sm_policy = RoundRobinPolicy::new();
    assert_eq!(sm_policy.select_worker(&spill_mid_down, &info), Some(0));
    let sm_key = RoundRobinPolicy::set_key(&spill_mid_down, &expected_sm);
    sm_policy
        .counters
        .get(&sm_key)
        .expect("over-cap middle-rejected key recorded")
        .next
        .store(499, Ordering::Relaxed);
    assert_eq!(sm_policy.select_worker(&spill_mid_down, &info), Some(499));
    assert_eq!(sm_policy.select_worker(&spill_mid_down, &info), Some(501));
    sm_policy
        .counters
        .get(&sm_key)
        .unwrap()
        .next
        .store(expected_sm.len() - 1, Ordering::Relaxed);
    assert_eq!(
        sm_policy.select_worker(&spill_mid_down, &info),
        Some(spill_len - 1)
    );
    assert_eq!(sm_policy.select_worker(&spill_mid_down, &info), Some(0));
}

#[test]
fn with_pre_admitted_skips_health_checks_and_rotates_all_indices() {
    let info = SelectWorkerInfo::default();
    let policy = RoundRobinPolicy::new();
    let workers = make_regular_workers("pre", 4);
    workers[1].set_status(WorkerStatus::NotReady);
    workers[2].set_overloaded(true);

    with_pre_admitted(|| {
        assert_eq!(policy.select_worker(&[], &info), None);
        let picks: Vec<_> = (0..6)
            .map(|_| policy.select_worker(&workers, &info))
            .collect();
        assert_eq!(
            picks,
            [Some(0), Some(1), Some(2), Some(3), Some(0), Some(1)]
        );
    });
    assert!(policy
        .counters
        .contains_key(&RoundRobinPolicy::set_key(&workers, &[0, 1, 2, 3])));
}

#[test]
fn touch_skips_rmw_when_up_to_date_and_advances_monotonically() {
    let direct = Rotation::new(0, 2);
    assert!(!direct.touch(1));
    assert!(!direct.touch(2));
    assert_eq!(direct.last_used(), 2);
    assert!(direct.touch(5));
    assert_eq!(direct.last_used(), 5);
    assert!(!direct.touch(5));
    assert!(!direct.touch(3));
    assert_eq!(direct.last_used(), 5);

    let list: Arc<[Arc<dyn Worker>]> = make_regular_workers("hot", 3).into();
    let other = make_regular_workers("other", 1);
    let info = SelectWorkerInfo::default();
    let policy = RoundRobinPolicy::new();
    let key = RoundRobinPolicy::list_key(&list);

    assert_eq!(pick_named(&policy, &list), Some(0));
    assert_eq!(policy.counters.get(&key).unwrap().last_used(), 1);

    for _ in 0..100 {
        assert!(pick_named(&policy, &list).is_some());
    }
    assert_eq!(policy.counters.get(&key).unwrap().last_used(), 1);

    assert_eq!(policy.select_worker(&other, &info), Some(0));
    assert_eq!(policy.tick.load(Ordering::Relaxed), 2);
    assert!(pick_named(&policy, &list).is_some());
    assert_eq!(policy.counters.get(&key).unwrap().last_used(), 2);
}

#[test]
fn concurrent_steady_state_hits_stay_fair_with_unchanged_last_used() {
    let list: Arc<[Arc<dyn Worker>]> = make_regular_workers("steady", 4).into();
    let policy = RoundRobinPolicy::new();
    assert_eq!(pick_named(&policy, &list), Some(0));

    let threads = 8usize;
    let per_thread = 2_000usize;
    let barrier = Barrier::new(threads);
    let counts: Vec<[usize; 4]> = std::thread::scope(|scope| {
        let handles: Vec<_> = (0..threads)
            .map(|_| {
                scope.spawn(|| {
                    let mut local = [0usize; 4];
                    barrier.wait();
                    for _ in 0..per_thread {
                        let idx = pick_named(&policy, &list).unwrap();
                        local[idx] += 1;
                    }
                    local
                })
            })
            .collect();
        handles.into_iter().map(|h| h.join().unwrap()).collect()
    });
    let mut totals = [0usize; 4];
    for local in counts {
        for (slot, n) in totals.iter_mut().zip(local) {
            *slot += n;
        }
    }
    let expected = threads * per_thread / 4;
    assert_eq!(totals, [expected; 4]);
    let rot = policy
        .counters
        .get(&RoundRobinPolicy::list_key(&list))
        .unwrap();
    assert_eq!(rot.last_used(), 1);
    assert!(!rot.touch(policy.tick.load(Ordering::Relaxed)));
}

#[test]
fn concurrent_hits_and_misses_keep_last_used_monotonic_and_fair() {
    let list: Arc<[Arc<dyn Worker>]> = make_regular_workers("mixed", 4).into();
    let policy = RoundRobinPolicy::new();
    assert_eq!(pick_named(&policy, &list), Some(0));

    let selectors = 6usize;
    let missers = 2usize;
    let picks_per_selector = 2_000usize;
    let misses_per_thread = 200usize;
    let miss_sets: Vec<Vec<Vec<Arc<dyn Worker>>>> = (0..missers)
        .map(|t| {
            (0..misses_per_thread)
                .map(|i| make_regular_workers(&format!("m{t}-{i}-"), 1))
                .collect()
        })
        .collect();
    let barrier = Barrier::new(selectors + missers);
    let key = RoundRobinPolicy::list_key(&list);

    let totals = std::thread::scope(|scope| {
        let mut sel_handles = Vec::with_capacity(selectors);
        for _ in 0..selectors {
            sel_handles.push(scope.spawn(|| {
                let mut local = [0usize; 4];
                let mut prev_last_used = 0u64;
                barrier.wait();
                for _ in 0..picks_per_selector {
                    let idx = pick_named(&policy, &list).unwrap();
                    local[idx] += 1;
                    let cur = policy
                        .counters
                        .get(&key)
                        .unwrap()
                        .last_used
                        .load(Ordering::Relaxed);
                    assert!(
                        cur >= prev_last_used,
                        "last_used regressed from {prev_last_used} to {cur}"
                    );
                    prev_last_used = cur;
                }
                local
            }));
        }
        let mut miss_handles = Vec::with_capacity(missers);
        let policy_ref = &policy;
        let barrier_ref = &barrier;
        for sets in &miss_sets {
            miss_handles.push(scope.spawn(move || {
                let info = SelectWorkerInfo::default();
                barrier_ref.wait();
                for set in sets {
                    assert_eq!(policy_ref.select_worker(set, &info), Some(0));
                }
            }));
        }
        for h in miss_handles {
            h.join().unwrap();
        }
        let mut merged = [0usize; 4];
        for h in sel_handles {
            for (slot, n) in merged.iter_mut().zip(h.join().unwrap()) {
                *slot += n;
            }
        }
        merged
    });

    let expected = selectors * picks_per_selector / 4;
    assert_eq!(totals, [expected; 4]);
    let final_tick = policy.tick.load(Ordering::Relaxed);
    assert_eq!(final_tick, 1 + (missers * misses_per_thread) as u64);
    assert!(pick_named(&policy, &list).is_some());
    let rot = policy.counters.get(&key).unwrap();
    assert_eq!(rot.last_used.load(Ordering::Relaxed), final_tick);
}

#[test]
fn concurrent_touch_never_moves_last_used_backwards() {
    let rotation = &Rotation::new(0, 1);
    let threads = 8usize;
    let max_tick = 500u64;
    let barrier = &Barrier::new(threads);

    std::thread::scope(|scope| {
        let handles: Vec<_> = (0..threads)
            .map(|tid| {
                scope.spawn(move || {
                    let mut prev = 1u64;
                    barrier.wait();
                    if tid % 2 == 0 {
                        for t in 1..=max_tick {
                            rotation.touch(t);
                            let cur = rotation.last_used.load(Ordering::Relaxed);
                            assert!(cur >= prev, "tid={tid} regressed {prev} -> {cur}");
                            prev = cur;
                        }
                    } else {
                        for t in (1..=max_tick).rev() {
                            rotation.touch(t);
                            let cur = rotation.last_used.load(Ordering::Relaxed);
                            assert!(cur >= prev, "tid={tid} regressed {prev} -> {cur}");
                            prev = cur;
                        }
                    }
                })
            })
            .collect();
        for h in handles {
            h.join().unwrap();
        }
    });
    assert_eq!(rotation.last_used(), max_tick);
    // Once at max_tick, concurrent touches at <= max_tick execute zero RMWs.
    let stale_updates: usize = std::thread::scope(|scope| {
        let handles: Vec<_> = (0..threads)
            .map(|_| {
                scope.spawn(move || {
                    barrier.wait();
                    (1..=max_tick).filter(|&t| rotation.touch(t)).count()
                })
            })
            .collect();
        handles.into_iter().map(|h| h.join().unwrap()).sum()
    });
    assert_eq!(stale_updates, 0);
    assert_eq!(rotation.last_used(), max_tick);
}

#[cfg(all(
    feature = "jemalloc-stats",
    not(target_env = "msvc"),
    not(target_env = "musl")
))]
#[test]
fn fallback_select_allocates_zero_bytes_across_inline_pre_admitted_and_uniform_spill_paths() {
    use crate::routers::grpc::testing::bytes_allocated_during;

    let probe = bytes_allocated_during(|| {
        drop(std::hint::black_box(Vec::<usize>::with_capacity(16)));
    });
    assert!(
        probe >= 16 * size_of::<usize>() as u64,
        "jemalloc thread.allocatedp probe must observe allocations, got {probe}"
    );

    let info = SelectWorkerInfo::default();
    let policy = RoundRobinPolicy::new();

    let small_healthy = make_regular_workers("sh", 16);
    assert!(policy.select_worker(&small_healthy, &info).is_some());
    let bytes_small = bytes_allocated_during(|| {
        for _ in 0..16 {
            assert!(std::hint::black_box(policy.select_worker(&small_healthy, &info)).is_some());
        }
    });
    assert_eq!(
        bytes_small, 0,
        "16-worker unnamed fallback allocated {bytes_small} bytes"
    );

    let mid_mixed = make_regular_workers("mm", 512);
    for idx in (0..512).step_by(3) {
        mid_mixed[idx].set_status(WorkerStatus::NotReady);
    }
    assert!(policy.select_worker(&mid_mixed, &info).is_some());
    let bytes_mid = bytes_allocated_during(|| {
        for _ in 0..16 {
            assert!(std::hint::black_box(policy.select_worker(&mid_mixed, &info)).is_some());
        }
    });
    assert_eq!(
        bytes_mid, 0,
        "512-worker mixed fallback allocated {bytes_mid} bytes"
    );

    let exact_cap_mixed = make_regular_workers("ec", INLINE_ADMITTED_CAP);
    exact_cap_mixed[0].set_status(WorkerStatus::NotReady);
    exact_cap_mixed[INLINE_ADMITTED_CAP - 1].set_status(WorkerStatus::NotReady);
    assert!(policy.select_worker(&exact_cap_mixed, &info).is_some());
    let bytes_cap = bytes_allocated_during(|| {
        for _ in 0..16 {
            assert!(std::hint::black_box(policy.select_worker(&exact_cap_mixed, &info)).is_some());
        }
    });
    assert_eq!(
        bytes_cap, 0,
        "1024-worker mixed fallback allocated {bytes_cap} bytes"
    );

    let refused_named: Arc<[Arc<dyn Worker>]> = make_regular_workers("rn", 16).into();
    refused_named[0].set_status(WorkerStatus::NotReady);
    // Warm both the named-list key and the admitted-set fallback key.
    for _ in 0..16 {
        assert!(pick_named(&policy, &refused_named).is_some());
    }
    let bytes_refused = bytes_allocated_during(|| {
        for _ in 0..16 {
            assert!(std::hint::black_box(pick_named(&policy, &refused_named)).is_some());
        }
    });
    assert_eq!(
        bytes_refused, 0,
        "named-list refused-row fallback allocated {bytes_refused} bytes"
    );

    let pre_pool = make_regular_workers("pp", 512);
    with_pre_admitted(|| {
        assert!(policy.select_worker(&pre_pool, &info).is_some());
        let bytes_pre = bytes_allocated_during(|| {
            for _ in 0..16 {
                assert!(std::hint::black_box(policy.select_worker(&pre_pool, &info)).is_some());
            }
        });
        assert_eq!(
            bytes_pre, 0,
            "pre-admitted 512-worker select allocated {bytes_pre} bytes"
        );
    });

    let spill_healthy = make_regular_workers("sp-ok", INLINE_ADMITTED_CAP + 1);
    assert!(policy.select_worker(&spill_healthy, &info).is_some());
    let bytes_spill_ok = bytes_allocated_during(|| {
        for _ in 0..16 {
            assert!(std::hint::black_box(policy.select_worker(&spill_healthy, &info)).is_some());
        }
    });
    assert_eq!(
        bytes_spill_ok, 0,
        "1025-worker all-healthy fallback allocated {bytes_spill_ok} bytes"
    );

    let spill_down = make_regular_workers("sp-no", INLINE_ADMITTED_CAP + 1);
    for w in &spill_down {
        w.set_status(WorkerStatus::NotReady);
    }
    let bytes_spill_down = bytes_allocated_during(|| {
        for _ in 0..16 {
            assert_eq!(
                std::hint::black_box(policy.select_worker(&spill_down, &info)),
                None
            );
        }
    });
    assert_eq!(
        bytes_spill_down, 0,
        "1025-worker all-unhealthy fallback allocated {bytes_spill_down} bytes"
    );
}

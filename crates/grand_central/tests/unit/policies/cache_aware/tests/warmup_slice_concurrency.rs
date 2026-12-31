use std::sync::{
    atomic::{AtomicUsize, Ordering},
    Barrier,
};

use super::*;

fn thin_pool(n: usize, thin_count: usize, thin_in_flight: u32) -> Vec<Held> {
    (0..n)
        .map(|i| {
            let thin = i < thin_count;
            let mut held = candidate(
                i as u32,
                if thin { thin_in_flight } else { 2 },
                if thin { 0 } else { 1 },
            );
            held.1.indexed_blocks = if thin { 0 } else { 2_000 + (i as u32 % 500) };
            held
        })
        .collect()
}

#[test]
fn membership_left_preserves_divert_until_while_removed_evicts_it() {
    let slice = warmup(0.25, 1);
    let mut now = facts(16);
    now.now_micros = 1_000;
    let shallow_idle = [sized(0, 2, 7, 64), sized(1, 1, 0, 64), sized(2, 0, 0, 0)];
    let shallow_busy = [sized(0, 2, 7, 64), sized(1, 1, 0, 64), sized(2, 1, 0, 0)];

    assert_eq!(scores(&slice, &now, &shallow_idle), vec![0.0, 0.0, 1.0]);
    slice.divert_until.lock().insert(WorkerId(99), 9_000_000);
    assert!(slice.divert_until.lock().contains_key(&WorkerId(3)));
    assert_eq!(scores(&slice, &now, &shallow_busy), vec![1.0, 1.0, 1.0]);

    let models = [String::from("m_b")];
    slice.on_membership(&Membership::Left {
        id: WorkerId(3),
        models: &models,
    });
    assert!(slice.divert_until.lock().contains_key(&WorkerId(3)));
    assert_eq!(scores(&slice, &now, &shallow_busy), vec![1.0, 1.0, 1.0]);

    slice.on_membership(&Membership::Removed(WorkerId(3)));
    assert!(!slice.divert_until.lock().contains_key(&WorkerId(3)));
    assert_eq!(
        slice.divert_until.lock().get(&WorkerId(99)).copied(),
        Some(9_000_000)
    );
    assert_eq!(scores(&slice, &now, &shallow_busy), vec![0.0, 0.0, 1.0]);
}

#[test]
fn membership_snapshot_retains_live_workers_and_drops_absent_ones() {
    let slice = warmup(0.25, 4);

    slice.on_membership(&Membership::Snapshot(&[WorkerId(1), WorkerId(2)]));
    assert!(slice.divert_until.lock().is_empty());

    {
        let mut until = slice.divert_until.lock();
        for id in 1..=8u64 {
            until.insert(WorkerId(id), 1_000 + id);
        }
    }
    slice.on_membership(&Membership::Snapshot(&[]));
    assert!(slice.divert_until.lock().is_empty());

    {
        let mut until = slice.divert_until.lock();
        for id in 1..=64u64 {
            until.insert(WorkerId(id), 10_000 + id);
        }
    }
    let mut live: Vec<WorkerId> = (1..=32u64).rev().map(|n| WorkerId(n * 2)).collect();
    live.extend([WorkerId(2), WorkerId(64), WorkerId(100), WorkerId(101)]);
    slice.on_membership(&Membership::Snapshot(&live));
    {
        let until = slice.divert_until.lock();
        assert_eq!(until.len(), 32);
        for id in 1..=64u64 {
            if id % 2 == 0 {
                assert_eq!(until.get(&WorkerId(id)).copied(), Some(10_000 + id));
            } else {
                assert!(!until.contains_key(&WorkerId(id)));
            }
        }
    }

    let models = [String::from("m")];
    slice.on_membership(&Membership::Added(WorkerId(2)));
    slice.on_membership(&Membership::Relabelled(WorkerId(2)));
    slice.on_membership(&Membership::Left {
        id: WorkerId(2),
        models: &models,
    });
    assert!(slice.divert_until.lock().contains_key(&WorkerId(2)));
    slice.on_membership(&Membership::Replaced {
        old: WorkerId(2),
        new: WorkerId(200),
    });
    assert!(!slice.divert_until.lock().contains_key(&WorkerId(2)));
    slice.on_membership(&Membership::Resized(WorkerId(4)));
    assert!(!slice.divert_until.lock().contains_key(&WorkerId(4)));
}

#[test]
fn fleet_level_tls_scratch_reuses_buffer_across_sizes_and_above_4096() {
    let make_col = |vals: &[u32]| -> Vec<AffinityFacts> {
        vals.iter()
            .map(|&indexed_blocks| AffinityFacts {
                indexed_blocks,
                ..AffinityFacts::default()
            })
            .collect()
    };
    let make_rev = |n: u32| -> Vec<AffinityFacts> {
        (0..n)
            .rev()
            .map(|indexed_blocks| AffinityFacts {
                indexed_blocks,
                ..AffinityFacts::default()
            })
            .collect()
    };

    assert_eq!(WarmupSlice::fleet_level(&[]), 0);
    assert_eq!(WarmupSlice::fleet_level(&make_col(&[42])), 42);
    assert_eq!(WarmupSlice::fleet_level(&make_col(&[10, 50])), 50);
    assert_eq!(
        WarmupSlice::fleet_level(&make_col(&[50, 10, 40, 20, 30])),
        30
    );

    SIZES.with_borrow_mut(|sizes| *sizes = Vec::new());

    let col_2100 = make_rev(2_100);
    let col_4000 = make_rev(4_000);
    assert_eq!(WarmupSlice::fleet_level(&col_2100), 1_050);
    assert_eq!(SIZES.with_borrow(Vec::capacity), 2_100);
    assert_eq!(WarmupSlice::fleet_level(&col_4000), 2_000);
    assert_eq!(SIZES.with_borrow(Vec::capacity), 4_000);
    let ptr_4000 = SIZES.with_borrow(|v| v.as_ptr() as usize);
    assert_eq!(WarmupSlice::fleet_level(&col_2100), 1_050);
    assert_eq!(SIZES.with_borrow(Vec::capacity), 4_000);
    assert_eq!(SIZES.with_borrow(|v| v.as_ptr() as usize), ptr_4000);
    assert_eq!(WarmupSlice::fleet_level(&col_4000), 2_000);
    assert_eq!(SIZES.with_borrow(|v| v.as_ptr() as usize), ptr_4000);

    let col_4097 = make_rev(4_097);
    assert_eq!(WarmupSlice::fleet_level(&col_4097), 2_048);
    let cap_4097 = SIZES.with_borrow(Vec::capacity);
    let ptr_4097 = SIZES.with_borrow(|v| v.as_ptr() as usize);
    assert_eq!(cap_4097, 4_097);
    assert_eq!(WarmupSlice::fleet_level(&col_4097), 2_048);
    assert_eq!(SIZES.with_borrow(Vec::capacity), cap_4097);
    assert_eq!(SIZES.with_borrow(|v| v.as_ptr() as usize), ptr_4097);
    assert_eq!(WarmupSlice::fleet_level(&make_rev(64)), 32);
    assert_eq!(SIZES.with_borrow(Vec::capacity), cap_4097);
    assert_eq!(SIZES.with_borrow(|v| v.as_ptr() as usize), ptr_4097);
}

#[test]
fn concurrent_eight_thread_warmup_slice_score_and_membership_stay_consistent() {
    let slice = warmup(0.25, 0);
    let pool = thin_pool(64, 4, 0);
    let cands = rows(&pool);
    let aff = column(&pool);
    let kept: Vec<u32> = (0..cands.len() as u32).collect();
    let sliced = AtomicUsize::new(0);
    let barrier = Barrier::new(8);

    std::thread::scope(|scope| {
        for tid in 0..8usize {
            let (slice, cands, aff, kept, sliced, barrier) =
                (&slice, &cands, &aff, &kept, &sliced, &barrier);
            scope.spawn(move || {
                let mut out = vec![0.0f32; kept.len()];
                let mut req = facts(16);
                req.affinity = aff;
                barrier.wait();
                for step in 0..1_000u64 {
                    req.seed = (tid as u64) * 100_000 + step;
                    slice.score(&req, cands, kept, &mut out);
                    let ones: Vec<usize> = out
                        .iter()
                        .enumerate()
                        .filter_map(|(idx, &v)| (v == 1.0).then_some(idx))
                        .collect();
                    if ones.len() == 1 {
                        assert!(ones[0] < 4, "picked warm worker {}", ones[0]);
                        assert!(out.iter().filter(|&&v| v == 0.0).count() == kept.len() - 1);
                        sliced.fetch_add(1, Ordering::Relaxed);
                    } else {
                        assert_eq!(ones.len(), kept.len(), "unexpected score vector: {out:?}");
                    }
                }
                assert!(SIZES.with_borrow(Vec::capacity) >= 64);
            });
        }
    });
    assert_eq!(sliced.load(Ordering::Relaxed), 2_000);

    let synced = warmup(0.25, 1);
    let mut synced_pool = thin_pool(8, 2, 1);
    synced_pool[2].1.overlap_blocks = 7;
    let sync_cands = rows(&synced_pool);
    let sync_aff = column(&synced_pool);
    let sync_kept: Vec<u32> = (0..sync_cands.len() as u32).collect();
    let run_round = |now_micros: u64| -> Vec<usize> {
        let picks = std::sync::Mutex::new(Vec::new());
        let gate = Barrier::new(6);
        std::thread::scope(|scope| {
            for tid in 0..6usize {
                let (synced, sync_cands, sync_aff, sync_kept, picks, gate) =
                    (&synced, &sync_cands, &sync_aff, &sync_kept, &picks, &gate);
                scope.spawn(move || {
                    let mut out = vec![0.0f32; sync_kept.len()];
                    let mut req = facts(16);
                    req.affinity = sync_aff;
                    req.seed = 900 + tid as u64;
                    req.now_micros = now_micros;
                    gate.wait();
                    synced.score(&req, sync_cands, sync_kept, &mut out);
                    let ones: Vec<usize> = out
                        .iter()
                        .enumerate()
                        .filter_map(|(idx, &v)| (v == 1.0).then_some(idx))
                        .collect();
                    if ones.len() == 1 {
                        picks.lock().expect("picks").push(ones[0]);
                    } else {
                        assert_eq!(ones.len(), sync_kept.len());
                    }
                });
            }
        });
        picks.into_inner().expect("picks")
    };

    let mut round1 = run_round(1_000);
    round1.sort_unstable();
    assert_eq!(round1, vec![0, 1], "each busy thin worker diverts once");

    let models = [String::from("m_b")];
    synced.on_membership(&Membership::Left {
        id: WorkerId(1),
        models: &models,
    });
    assert!(run_round(1_500).is_empty(), "Left must not drop cooldown");

    let keep_without_1: Vec<WorkerId> = (2..=8u64).map(WorkerId).collect();
    synced.on_membership(&Membership::Snapshot(&keep_without_1));
    assert_eq!(
        run_round(1_600),
        vec![0],
        "only Snapshot-evicted WorkerId(1) may divert again inside the window"
    );

    let active = warmup(0.25, 1);
    let mut divert_pool = thin_pool(16, 4, 1);
    divert_pool[4].1.overlap_blocks = 7;
    let dcands = rows(&divert_pool);
    let daff = column(&divert_pool);
    let dkept: Vec<u32> = (0..dcands.len() as u32).collect();
    let live_subset: Vec<WorkerId> = (3..=8u64).map(WorkerId).collect();
    let diversions = AtomicUsize::new(0);
    let gate = Barrier::new(8);

    std::thread::scope(|scope| {
        for tid in 0..6usize {
            let (active, dcands, daff, dkept, diversions, gate) =
                (&active, &dcands, &daff, &dkept, &diversions, &gate);
            scope.spawn(move || {
                let mut out = vec![0.0f32; dkept.len()];
                let mut req = facts(16);
                req.affinity = daff;
                gate.wait();
                for step in 0..500u64 {
                    req.seed = (tid as u64) * 10_000 + step;
                    req.now_micros = 1_000 + step * 10_000;
                    active.score(&req, dcands, dkept, &mut out);
                    let ones: Vec<usize> = out
                        .iter()
                        .enumerate()
                        .filter_map(|(idx, &v)| (v == 1.0).then_some(idx))
                        .collect();
                    if ones.len() == 1 {
                        assert!(ones[0] < 4, "diverted to warm worker {}", ones[0]);
                        diversions.fetch_add(1, Ordering::Relaxed);
                    } else {
                        assert_eq!(ones.len(), dkept.len());
                    }
                }
            });
        }
        for mid in 0..2usize {
            let (active, live_subset, models, gate) = (&active, &live_subset, &models, &gate);
            scope.spawn(move || {
                gate.wait();
                for step in 0..500u64 {
                    if (step + mid as u64).is_multiple_of(2) {
                        let id = WorkerId((step % 4) + 1);
                        active.on_membership(&Membership::Left { id, models });
                    } else {
                        active.on_membership(&Membership::Snapshot(live_subset));
                    }
                }
            });
        }
    });
    assert!(
        diversions.load(Ordering::Relaxed) > 0,
        "concurrent phase must perform busy diversions"
    );
    active.on_membership(&Membership::Snapshot(&[]));
    assert!(active.divert_until.lock().is_empty());
}

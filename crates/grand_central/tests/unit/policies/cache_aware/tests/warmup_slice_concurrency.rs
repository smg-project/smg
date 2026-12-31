use std::sync::{
    atomic::{AtomicUsize, Ordering},
    Barrier,
};

use super::*;

fn thin_pool(n: usize, thin_count: usize) -> Vec<Held> {
    (0..n)
        .map(|i| {
            let thin = i < thin_count;
            let mut held = candidate(i as u32, if thin { 0 } else { 2 }, if thin { 0 } else { 1 });
            held.1.indexed_blocks = if thin { 0 } else { 2_000 + (i as u32 % 500) };
            held
        })
        .collect()
}

#[test]
fn membership_left_clears_divert_until_entry() {
    let slice = warmup(0.25, 1);
    let mut now = facts(16);
    now.now_micros = 1_000;
    let shallow_idle = [sized(0, 2, 7, 64), sized(1, 1, 0, 64), sized(2, 0, 0, 0)];
    let shallow_busy = [sized(0, 2, 7, 64), sized(1, 1, 0, 64), sized(2, 1, 0, 0)];

    assert_eq!(scores(&slice, &now, &shallow_idle), vec![0.0, 0.0, 1.0]);
    slice.divert_until.lock().insert(WorkerId(99), 9_000_000);
    assert!(slice.divert_until.lock().contains_key(&WorkerId(3)));

    // Within the diversion window, a busy worker 3 is held back.
    assert_eq!(scores(&slice, &now, &shallow_busy), vec![1.0, 1.0, 1.0]);

    let models = [String::from("m")];
    slice.on_membership(&Membership::Left {
        id: WorkerId(3),
        models: &models,
    });
    assert!(!slice.divert_until.lock().contains_key(&WorkerId(3)));
    assert_eq!(
        slice.divert_until.lock().get(&WorkerId(99)).copied(),
        Some(9_000_000)
    );

    // Once Left cleared the window, a busy diversion can pick worker 3 again.
    assert_eq!(scores(&slice, &now, &shallow_busy), vec![0.0, 0.0, 1.0]);
}

#[test]
fn membership_snapshot_retains_live_workers_and_drops_absent_ones() {
    let slice = warmup(0.25, 4);

    // Empty map + non-empty snapshot stays empty.
    slice.on_membership(&Membership::Snapshot(&[WorkerId(1), WorkerId(2)]));
    assert!(slice.divert_until.lock().is_empty());

    // Non-empty map + empty snapshot clears every entry.
    {
        let mut until = slice.divert_until.lock();
        for id in 1..=8u64 {
            until.insert(WorkerId(id), 1_000 + id);
        }
    }
    slice.on_membership(&Membership::Snapshot(&[]));
    assert!(slice.divert_until.lock().is_empty());

    // Non-empty map + mixed snapshot (with duplicates and extra IDs) retains exact live set.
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

    // Added / Relabelled keep entries; Replaced / Resized drop their target.
    slice.on_membership(&Membership::Added(WorkerId(2)));
    slice.on_membership(&Membership::Relabelled(WorkerId(2)));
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
fn fleet_level_tls_scratch_reuses_up_to_cap_and_releases_oversized_buffer() {
    let make_col = |vals: &[u32]| -> Vec<AffinityFacts> {
        vals.iter()
            .map(|&indexed_blocks| AffinityFacts {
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

    // Reset TLS buffer before checking exact cap boundary.
    SIZES.with_borrow_mut(|sizes| *sizes = Vec::new());

    let at_cap: Vec<AffinityFacts> = (0..MAX_FLEET_SCRATCH_CAP as u32)
        .rev()
        .map(|indexed_blocks| AffinityFacts {
            indexed_blocks,
            ..AffinityFacts::default()
        })
        .collect();
    assert_eq!(
        WarmupSlice::fleet_level(&at_cap),
        (MAX_FLEET_SCRATCH_CAP / 2) as u32
    );
    assert_eq!(SIZES.with_borrow(Vec::capacity), MAX_FLEET_SCRATCH_CAP);

    let over_cap: Vec<AffinityFacts> = (0..=MAX_FLEET_SCRATCH_CAP as u32)
        .rev()
        .map(|indexed_blocks| AffinityFacts {
            indexed_blocks,
            ..AffinityFacts::default()
        })
        .collect();
    assert_eq!(
        WarmupSlice::fleet_level(&over_cap),
        (MAX_FLEET_SCRATCH_CAP / 2) as u32
    );
    assert_eq!(SIZES.with_borrow(Vec::capacity), 0);

    let small: Vec<AffinityFacts> = (0..64u32)
        .rev()
        .map(|indexed_blocks| AffinityFacts {
            indexed_blocks,
            ..AffinityFacts::default()
        })
        .collect();
    assert_eq!(WarmupSlice::fleet_level(&small), 32);
    let cap = SIZES.with_borrow(Vec::capacity);
    assert!((64..=MAX_FLEET_SCRATCH_CAP).contains(&cap), "cap={cap}");
}

#[test]
fn concurrent_eight_thread_warmup_slice_score_and_membership_stay_consistent() {
    let slice = warmup(0.25, 0);
    let pool = thin_pool(64, 4);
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
                let cap = SIZES.with_borrow(Vec::capacity);
                assert!((64..=MAX_FLEET_SCRATCH_CAP).contains(&cap), "cap={cap}");
            });
        }
    });
    assert_eq!(sliced.load(Ordering::Relaxed), 2_000);

    // Concurrent hit diversion + Left/Snapshot membership mutations stay race-free.
    let active = warmup(0.25, 1);
    let mut divert_pool = thin_pool(16, 4);
    divert_pool[4].1.overlap_blocks = 7;
    let dcands = rows(&divert_pool);
    let daff = column(&divert_pool);
    let dkept: Vec<u32> = (0..dcands.len() as u32).collect();
    let live_half: Vec<WorkerId> = (1..=8u64).map(WorkerId).collect();
    let models = [String::from("m")];
    let gate = Barrier::new(8);

    std::thread::scope(|scope| {
        for tid in 0..6usize {
            let (active, dcands, daff, dkept, gate) = (&active, &dcands, &daff, &dkept, &gate);
            scope.spawn(move || {
                let mut out = vec![0.0f32; dkept.len()];
                let mut req = facts(16);
                req.affinity = daff;
                gate.wait();
                for step in 0..500u64 {
                    req.seed = (tid as u64) * 10_000 + step;
                    req.now_micros = 1_000 + step * 10_000;
                    active.score(&req, dcands, dkept, &mut out);
                    let ones = out.iter().filter(|&&v| v == 1.0).count();
                    assert!(ones == 1 || ones == dkept.len());
                }
            });
        }
        for mid in 0..2usize {
            let (active, live_half, models, gate) = (&active, &live_half, &models, &gate);
            scope.spawn(move || {
                gate.wait();
                for step in 0..500u64 {
                    if (step + mid as u64).is_multiple_of(2) {
                        let id = WorkerId((step % 4) + 1);
                        active.on_membership(&Membership::Left { id, models });
                    } else {
                        active.on_membership(&Membership::Snapshot(live_half));
                    }
                }
            });
        }
    });
    active.on_membership(&Membership::Snapshot(&[]));
    assert!(active.divert_until.lock().is_empty());
}

use std::{
    sync::{
        atomic::{AtomicBool, Ordering},
        Arc,
    },
    thread,
    time::Duration,
};

use super::*;
use crate::{
    runtime::{published_word, PoolRoutingSnapshot, PoolRoutingSummary, PublishedRouting},
    test_support::without_runtime_state,
};

fn next_u64(state: &mut u64) -> u64 {
    *state ^= *state << 13;
    *state ^= *state >> 7;
    *state ^= *state << 17;
    *state
}

fn full_scan(workers: &[Arc<dyn Worker>]) -> (u16, u16, u16, u16) {
    let (mut avail, mut over, mut unavail, mut other) = (0u16, 0u16, 0u16, 0u16);
    for worker in workers {
        let rt = worker.runtime_state().expect("basic worker runtime");
        match rt.published_routing() {
            PublishedRouting::Available => avail += 1,
            PublishedRouting::Overloaded => over += 1,
            PublishedRouting::Unavailable => unavail += 1,
            _ => other += 1,
        }
    }
    (avail, over, unavail, other)
}

fn assert_matches_scan(summary: &PoolRoutingSummary, workers: &[Arc<dyn Worker>]) {
    let snap: PoolRoutingSnapshot = summary.snapshot();
    let (avail, over, unavail, other) = full_scan(workers);
    assert_eq!(
        (
            snap.count(PublishedRouting::Available),
            snap.count(PublishedRouting::Overloaded),
            snap.count(PublishedRouting::Unavailable),
            snap.count(PublishedRouting::Other),
        ),
        (avail, over, unavail, other)
    );
    assert_eq!(snap.all_available(), usize::from(avail) == workers.len());
    assert_eq!(snap.any_available(), avail > 0);
    assert_eq!(snap.all_overloaded(), over > 0 && avail == 0 && other == 0);
}

fn test_worker(url: &str) -> Arc<BasicWorker> {
    Arc::new(
        BasicWorkerBuilder::new(url)
            .health_config(no_health_check())
            .circuit_breaker_config(CircuitBreakerConfig {
                failure_threshold: 1,
                timeout_duration: Duration::ZERO,
                ..CircuitBreakerConfig::default()
            })
            .build(),
    )
}

#[test]
fn tripping_breaker_while_overloaded_moves_published_word() {
    let worker = test_worker("http://worker:8000");
    worker.set_status(WorkerStatus::Ready);
    assert!(worker.set_overloaded(true));
    let before = published_word();
    worker.record_circuit_breaker_outcome(false);
    assert!(
        published_word() > before,
        "tripping the breaker while overloaded must move published_word"
    );
    assert_eq!(
        worker
            .runtime_state()
            .expect("basic worker runtime")
            .published_routing(),
        PublishedRouting::Unavailable
    );
}

#[test]
fn published_routing_tracks_overload_unavailability_and_breaker_moves() {
    let worker = test_worker("http://worker:8000");
    let rt = worker.runtime_state().expect("basic worker runtime");

    assert_eq!(rt.published_routing(), PublishedRouting::Other);

    let moves = |write: &dyn Fn(), expected: PublishedRouting| {
        let before = published_word();
        write();
        assert!(published_word() > before, "expected published_word to move");
        assert_eq!(rt.published_routing(), expected);
    };

    moves(
        &|| worker.set_status(WorkerStatus::Ready),
        PublishedRouting::Available,
    );
    moves(
        &|| worker.set_status(WorkerStatus::Pending),
        PublishedRouting::Unavailable,
    );
    moves(
        &|| worker.set_status(WorkerStatus::NotReady),
        PublishedRouting::Unavailable,
    );
    moves(
        &|| worker.set_status(WorkerStatus::Failed),
        PublishedRouting::Unavailable,
    );
    moves(
        &|| worker.set_status(WorkerStatus::Draining),
        PublishedRouting::Unavailable,
    );
    moves(
        &|| worker.set_status(WorkerStatus::Ready),
        PublishedRouting::Available,
    );
    moves(
        &|| assert!(worker.set_overloaded(true)),
        PublishedRouting::Overloaded,
    );
    moves(
        &|| worker.record_circuit_breaker_outcome(false),
        PublishedRouting::Unavailable,
    );
    moves(
        &|| assert!(worker.routing_state().can_execute),
        PublishedRouting::Overloaded,
    );
    moves(
        &|| assert!(worker.set_overloaded(false)),
        PublishedRouting::Available,
    );
    moves(
        &|| assert!(worker.set_stall(Some(StallReason::Unreachable))),
        PublishedRouting::Other,
    );
    moves(
        &|| assert!(worker.set_overloaded(true)),
        PublishedRouting::Overloaded,
    );
    moves(
        &|| assert!(worker.set_overloaded(false)),
        PublishedRouting::Other,
    );
    moves(
        &|| assert!(worker.set_stall(None)),
        PublishedRouting::Available,
    );
    moves(
        &|| worker.record_circuit_breaker_outcome(false),
        PublishedRouting::Other,
    );
    moves(
        &|| assert!(worker.routing_state().can_execute),
        PublishedRouting::Available,
    );
    worker.abort_background_tasks();
    moves(
        &|| assert!(worker.set_overloaded(true)),
        PublishedRouting::Other,
    );
}

#[test]
fn pool_routing_summary_matches_full_scan_after_random_publishes_membership_changes_and_drops() {
    let empty: [Arc<dyn Worker>; 0] = [];
    let empty_summary = PoolRoutingSummary::new(&empty).expect("empty pool summary");
    assert_matches_scan(&empty_summary, &empty);

    let unobservable = without_runtime_state(test_worker("http://custom:8000"));
    assert!(
        PoolRoutingSummary::new(&[unobservable]).is_none(),
        "non-BasicWorker pool must return None"
    );

    let mut state = 0x5EED_CAFE_1234_5678u64;
    let fleet: Vec<Arc<BasicWorker>> = (0..12)
        .map(|i| test_worker(&format!("http://pool-w{i}:8000")))
        .collect();
    let mut retired: Vec<Option<Arc<BasicWorker>>> = vec![None; fleet.len()];
    type TrackedPool = (Vec<Arc<dyn Worker>>, Arc<PoolRoutingSummary>);
    let mut active_pools: Vec<TrackedPool> = Vec::new();

    // Create 8 overlapping pools (> 4 inline slots) including a duplicate-member pool.
    for pool_idx in 0..8 {
        let mut members: Vec<Arc<dyn Worker>> = fleet
            .iter()
            .enumerate()
            .filter(|(i, _)| (*i + pool_idx) % 2 == 0 || pool_idx == 0)
            .map(|(_, w)| Arc::clone(w) as Arc<dyn Worker>)
            .collect();
        if pool_idx == 7 {
            members.push(Arc::clone(&fleet[0]) as Arc<dyn Worker>);
            members.push(Arc::clone(&fleet[0]) as Arc<dyn Worker>);
        }
        let summary = PoolRoutingSummary::new(&members).expect("basic pool summary");
        assert_matches_scan(&summary, &members);
        active_pools.push((members, summary));
    }

    let statuses = [
        WorkerStatus::Pending,
        WorkerStatus::NotReady,
        WorkerStatus::Failed,
        WorkerStatus::Draining,
        WorkerStatus::Ready,
    ];
    let stalls = [
        None,
        Some(StallReason::Unreachable),
        Some(StallReason::Wedged),
    ];

    for step in 0..400 {
        let idx = (next_u64(&mut state) as usize) % fleet.len();
        let w = &fleet[idx];
        match next_u64(&mut state) % 9 {
            0 => w.set_status(statuses[(next_u64(&mut state) as usize) % statuses.len()]),
            1 => {
                let _ = w.set_overloaded(next_u64(&mut state).is_multiple_of(2));
            }
            2 => {
                let _ = w.set_stall(stalls[(next_u64(&mut state) as usize) % stalls.len()]);
            }
            3 => w.record_circuit_breaker_outcome(false),
            4 => {
                let _ = w.routing_state();
            }
            5 => {
                // Simulate same-URL replacement and retired worker marking stale.
                let replacement = test_worker(&format!("http://pool-w{idx}:8000"));
                assert!(replacement.inherit_shared_state_from(w.as_ref()));
                w.abort_background_tasks();
                let _ = w.set_overloaded(next_u64(&mut state).is_multiple_of(2));
                retired[idx] = Some(replacement);
            }
            6 => {
                if let Some(rep) = &retired[idx] {
                    let _ = rep.routing_state();
                }
            }
            7 => {
                // Drop one summary to exercise lazy weak pruning.
                if active_pools.len() > 2 {
                    let drop_at = (next_u64(&mut state) as usize) % active_pools.len();
                    active_pools.swap_remove(drop_at);
                }
            }
            _ => {
                // Membership change: build a new pool from a random subset.
                let members: Vec<Arc<dyn Worker>> = fleet
                    .iter()
                    .filter(|_| next_u64(&mut state).is_multiple_of(2))
                    .map(|w| Arc::clone(w) as Arc<dyn Worker>)
                    .collect();
                let summary = PoolRoutingSummary::new(&members).expect("subset summary");
                assert_matches_scan(&summary, &members);
                active_pools.push((members, summary));
            }
        }

        if step % 5 == 0 {
            for (members, summary) in &active_pools {
                assert_matches_scan(summary, members);
            }
        }
    }

    for (members, summary) in &active_pools {
        assert_matches_scan(summary, members);
    }
}

#[test]
fn pool_routing_summary_stays_exact_under_concurrent_publishes_and_attaches() {
    let fleet: Vec<Arc<BasicWorker>> = (0..16)
        .map(|i| test_worker(&format!("http://conc-w{i}:8000")))
        .collect();
    for w in &fleet {
        w.set_status(WorkerStatus::Ready);
    }
    let dyn_fleet: Vec<Arc<dyn Worker>> = fleet
        .iter()
        .map(|w| Arc::clone(w) as Arc<dyn Worker>)
        .collect();
    let standing = PoolRoutingSummary::new(&dyn_fleet).expect("standing summary");
    let stop = Arc::new(AtomicBool::new(false));

    let kept = thread::scope(|scope| {
        for t in 0..4usize {
            let fleet = &fleet;
            let stop = Arc::clone(&stop);
            scope.spawn(move || {
                let mut rng = (t as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15);
                while !stop.load(Ordering::Relaxed) {
                    let w = &fleet[(next_u64(&mut rng) as usize) % fleet.len()];
                    match next_u64(&mut rng) % 4 {
                        0 => w.set_status(WorkerStatus::Ready),
                        1 => w.set_status(WorkerStatus::NotReady),
                        2 => {
                            let _ = w.set_overloaded(next_u64(&mut rng).is_multiple_of(2));
                        }
                        _ => {
                            let _ = w.set_stall(if next_u64(&mut rng).is_multiple_of(2) {
                                Some(StallReason::Unreachable)
                            } else {
                                None
                            });
                        }
                    }
                }
            });
        }

        let mut kept = Vec::new();
        for round in 0..200 {
            let summary = PoolRoutingSummary::new(&dyn_fleet).expect("concurrent summary");
            let snap = summary.snapshot();
            let sum = usize::from(snap.count(PublishedRouting::Available))
                + usize::from(snap.count(PublishedRouting::Overloaded))
                + usize::from(snap.count(PublishedRouting::Unavailable))
                + usize::from(snap.count(PublishedRouting::Other));
            assert_eq!(sum, dyn_fleet.len(), "counts must always sum to pool len");
            if round % 20 == 0 {
                kept.push(summary);
            }
        }
        stop.store(true, Ordering::Relaxed);
        kept
    });

    assert_matches_scan(&standing, &dyn_fleet);
    for summary in &kept {
        assert_matches_scan(summary, &dyn_fleet);
    }
}

#[test]
fn coherent_pair_never_observes_impossible_torn_state_and_ignores_unrelated_pools() {
    let prefills: Vec<Arc<BasicWorker>> = (0..4)
        .map(|i| test_worker(&format!("http://coh-p{i}:8000")))
        .collect();
    let decodes: Vec<Arc<BasicWorker>> = (0..4)
        .map(|i| test_worker(&format!("http://coh-d{i}:8000")))
        .collect();
    let unrelated = test_worker("http://coh-unrelated:8000");
    for w in &prefills {
        w.set_status(WorkerStatus::NotReady);
    }
    for w in &decodes {
        w.set_status(WorkerStatus::Ready);
        let _ = w.set_overloaded(true);
    }
    unrelated.set_status(WorkerStatus::Ready);

    let prefill_dyn: Vec<Arc<dyn Worker>> = prefills
        .iter()
        .map(|w| Arc::clone(w) as Arc<dyn Worker>)
        .collect();
    let decode_dyn: Vec<Arc<dyn Worker>> = decodes
        .iter()
        .map(|w| Arc::clone(w) as Arc<dyn Worker>)
        .collect();
    let p_sum = PoolRoutingSummary::new(&prefill_dyn).expect("prefill summary");
    let d_sum = PoolRoutingSummary::new(&decode_dyn).expect("decode summary");

    // Unrelated publishes bump published_word but never invalidate coherent_pair.
    let before = published_word();
    let _ = unrelated.set_overloaded(true);
    assert!(published_word() > before);
    let (p, d) = PoolRoutingSummary::coherent_pair(&p_sum, &d_sum).expect("coherent");
    assert!(!p.any_available() && d.all_overloaded());

    // Repeatedly transition (NotReady, Overloaded) -> clear decode -> ready prefill
    // so (prefills any_available && decodes all_overloaded) never exists at any instant.
    let stop = Arc::new(AtomicBool::new(false));
    thread::scope(|scope| {
        let stop_r = Arc::clone(&stop);
        let p_ref = &p_sum;
        let d_ref = &d_sum;
        scope.spawn(move || {
            while !stop_r.load(Ordering::Relaxed) {
                if let Some((p, d)) = PoolRoutingSummary::coherent_pair(p_ref, d_ref) {
                    assert!(
                        !(p.any_available() && d.all_overloaded()),
                        "torn cross-pool snapshot observed: p={p:?} d={d:?}"
                    );
                }
            }
        });
        for _ in 0..2_000 {
            let _ = decodes[0].set_overloaded(false);
            prefills[0].set_status(WorkerStatus::Ready);
            prefills[0].set_status(WorkerStatus::NotReady);
            let _ = decodes[0].set_overloaded(true);
        }
        stop.store(true, Ordering::Relaxed);
    });
}

use std::collections::HashMap;

use openai_protocol::worker::{SchedulerLoadSnapshot, WorkerLoadResponse, WorkerStatus};
use smg_worker::load::state::{one_rank_load, TestFeed};

use super::*;
use crate::policies::{test_support::make_worker, with_pre_admitted};

fn workers_with_loads(loads: &[usize]) -> Vec<Arc<dyn Worker>> {
    loads
        .iter()
        .enumerate()
        .map(|(i, &count)| {
            let worker = make_worker(&format!("http://p2w{i}:8000"));
            for _ in 0..count {
                worker.increment_load();
            }
            worker
        })
        .collect()
}

fn resident_snapshot(running: i32, tokens: i64) -> WorkerLoadResponse {
    WorkerLoadResponse {
        dp_rank_count: 1,
        loads: vec![SchedulerLoadSnapshot {
            dp_rank: 0,
            num_running_reqs: running,
            num_resident_tokens: Some(tokens),
            ..Default::default()
        }],
        ..Default::default()
    }
}

#[test]
fn least_requests_and_resident_tokens_parity_across_pool_shapes() {
    let info = SelectWorkerInfo::default();
    let policies = [
        PowerOfTwoPolicy::new(),
        PowerOfTwoPolicy::with_load_metric(PowerOfTwoLoadMetric::Requests),
        PowerOfTwoPolicy::with_load_metric(PowerOfTwoLoadMetric::LeastRequests),
        PowerOfTwoPolicy::with_load_metric(PowerOfTwoLoadMetric::ResidentTokens {
            request_tokens: 0,
        }),
    ];

    // Empty and all-unhealthy pools return None for every metric.
    let empty: Vec<Arc<dyn Worker>> = Vec::new();
    let all_down = workers_with_loads(&[0, 1, 2]);
    for w in &all_down {
        w.set_status(WorkerStatus::NotReady);
    }
    for policy in &policies {
        assert_eq!(policy.select_worker(&empty, &info), None);
        assert_eq!(policy.select_worker(&all_down, &info), None);
    }

    // Single eligible worker skips scoring (leaves processed count at 0) for LeastRequests and
    // ResidentTokens, both on a 1-worker pool and with unhealthy peers.
    for metric in [
        PowerOfTwoLoadMetric::LeastRequests,
        PowerOfTwoLoadMetric::ResidentTokens { request_tokens: 0 },
    ] {
        let policy = PowerOfTwoPolicy::with_load_metric(metric);
        let one = workers_with_loads(&[3]);
        assert_eq!(policy.select_worker(&one, &info), Some(0));
        assert_eq!(one[0].processed_requests(), 0);

        let mixed = workers_with_loads(&[0, 5, 0]);
        mixed[0].set_status(WorkerStatus::NotReady);
        mixed[2].set_status(WorkerStatus::NotReady);
        assert_eq!(policy.select_worker(&mixed, &info), Some(1));
        assert_eq!(mixed[1].processed_requests(), 0);
    }

    // Tied minimum in-flight loads in LeastRequests pass all tied indices to expected-wait
    // tie-breaking (in both orders, catching `< -> <=` on load comparison).
    for (heavy, light) in [(0usize, 1usize), (1usize, 0usize)] {
        let policy = PowerOfTwoPolicy::with_load_metric(PowerOfTwoLoadMetric::LeastRequests);
        let feed = TestFeed::attached_to(|rx| policy.set_load_receiver(rx));
        let workers = workers_with_loads(&[2, 2, 5]);
        let mut loads = HashMap::new();
        loads.insert(
            format!("http://p2w{heavy}:8000"),
            one_rank_load(50_000, 0.2, 100.0),
        );
        loads.insert(
            format!("http://p2w{light}:8000"),
            one_rank_load(0, 0.1, 100.0),
        );
        feed.publish(&loads);
        for _ in 0..10 {
            assert_eq!(policy.select_worker(&workers, &info), Some(light));
        }
        assert!(workers[light].processed_requests() >= 10);
    }

    // Pre-admitted bypass includes NotReady workers for both LeastRequests and ResidentTokens,
    // while normal admission skips them.
    let lr = PowerOfTwoPolicy::with_load_metric(PowerOfTwoLoadMetric::LeastRequests);
    let lr_workers = workers_with_loads(&[0, 4, 5]);
    lr_workers[0].set_status(WorkerStatus::NotReady);
    assert_eq!(lr.select_worker(&lr_workers, &info), Some(1));
    assert_eq!(
        with_pre_admitted(|| lr.select_worker(&lr_workers, &info)),
        Some(0)
    );

    let rt = PowerOfTwoPolicy::with_load_metric(PowerOfTwoLoadMetric::ResidentTokens {
        request_tokens: 0,
    });
    let rt_feed = TestFeed::attached_to(|rx| rt.set_load_receiver(rx));
    let rt_workers = workers_with_loads(&[0, 0, 0]);
    rt_workers[0].set_status(WorkerStatus::NotReady);
    let mut rt_loads = HashMap::new();
    rt_loads.insert("http://p2w0:8000".to_string(), resident_snapshot(1, 10_000));
    rt_loads.insert(
        "http://p2w1:8000".to_string(),
        resident_snapshot(1, 500_000),
    );
    rt_loads.insert(
        "http://p2w2:8000".to_string(),
        resident_snapshot(1, 100_000),
    );
    rt_feed.publish(&rt_loads);
    assert_eq!(rt.select_worker(&rt_workers, &info), Some(2));
    assert_eq!(
        with_pre_admitted(|| rt.select_worker(&rt_workers, &info)),
        Some(0)
    );
}

#[test]
fn draw_eligible_fallback_reuses_scratch_and_picks_only_eligible_workers() {
    let policy = PowerOfTwoPolicy::new();
    let info = SelectWorkerInfo::default();
    let mut loads = vec![0usize; 300];
    loads[17] = 0;
    loads[100] = 10;
    loads[183] = 5;
    let workers = workers_with_loads(&loads);
    for (i, w) in workers.iter().enumerate() {
        if i != 17 && i != 100 && i != 183 {
            w.set_status(WorkerStatus::NotReady);
        }
    }
    let mut wins = [0usize; 3];
    for _ in 0..300 {
        let pick = policy
            .select_worker(&workers, &info)
            .expect("three eligible workers");
        match pick {
            17 => wins[0] += 1,
            100 => wins[1] += 1,
            183 => wins[2] += 1,
            other => panic!("fallback picked ineligible worker {other}"),
        }
    }
    assert_eq!(
        wins[1], 0,
        "highest-loaded worker 100 must never win a distinct pair: {wins:?}"
    );
    assert!(
        wins[0] > wins[2] && wins[2] > 0,
        "both lower-loaded workers must win with idle worker leading: {wins:?}"
    );

    workers[100].set_status(WorkerStatus::NotReady);
    workers[183].set_status(WorkerStatus::NotReady);
    for _ in 0..32 {
        assert_eq!(policy.select_worker(&workers, &info), Some(17));
    }
    workers[17].set_status(WorkerStatus::NotReady);
    assert_eq!(policy.select_worker(&workers, &info), None);
}

#[test]
fn scratch_clears_between_calls_and_shrinks_above_cap() {
    let info = SelectWorkerInfo::default();

    // Consecutive calls shrinking the pool would panic OOB if scratch were not cleared on drop.
    let lr = PowerOfTwoPolicy::with_load_metric(PowerOfTwoLoadMetric::LeastRequests);
    let rt = PowerOfTwoPolicy::with_load_metric(PowerOfTwoLoadMetric::ResidentTokens {
        request_tokens: 0,
    });
    let big = workers_with_loads(&[0, 0, 0, 0, 0, 0]);
    let small = workers_with_loads(&[0, 0]);
    for policy in [&lr, &rt] {
        assert!(policy.select_worker(&big, &info).is_some());
        let picked = policy.select_worker(&small, &info).expect("small pool");
        assert!(picked < small.len());
    }

    // Over-cap pool (> SCRATCH_CAP) shrinks TLS capacity back to <= SCRATCH_CAP on exit.
    let huge = workers_with_loads(&vec![0; SCRATCH_CAP + 64]);
    for policy in [&lr, &rt] {
        assert!(policy.select_worker(&huge, &info).is_some());
        SCRATCH.with(|cell| {
            let buf = cell.borrow();
            assert!(buf.is_empty());
            assert!(
                buf.capacity() <= SCRATCH_CAP,
                "scratch capacity {} exceeded cap {SCRATCH_CAP}",
                buf.capacity()
            );
        });
    }

    // Unwind inside `with_scratch` still clears and shrinks the TLS buffer.
    let panicked = std::panic::catch_unwind(|| {
        with_scratch(|buf| {
            buf.resize(SCRATCH_CAP + 128, 7);
            panic!("unwind scratch");
        });
    });
    assert!(panicked.is_err());
    SCRATCH.with(|cell| {
        let buf = cell.borrow();
        assert!(buf.is_empty());
        assert!(buf.capacity() <= SCRATCH_CAP);
    });
}

#[cfg(all(
    feature = "jemalloc-stats",
    not(target_env = "msvc"),
    not(target_env = "musl")
))]
#[test]
fn warm_select_worker_allocates_zero_bytes_across_pool_sizes() {
    use crate::routers::grpc::testing::bytes_allocated_during;

    let info = SelectWorkerInfo::default();
    for pool_size in [16usize, 64, 256] {
        let mut loads = vec![4usize; pool_size];
        loads[0] = 1;
        loads[pool_size - 1] = 1;
        let workers = workers_with_loads(&loads);

        // LeastRequests: warm worker 0's tally deque to >= 128 capacity, release via snapshot, then
        // assert 0 B across 64 picks (worker 0 stays cheapest among the tied pair [0, N-1]).
        let lr = PowerOfTwoPolicy::with_load_metric(PowerOfTwoLoadMetric::LeastRequests);
        let lr_feed = TestFeed::attached_to(|rx| lr.set_load_receiver(rx));
        let mut snap = HashMap::new();
        snap.insert(workers[0].url().to_string(), one_rank_load(0, 0.1, 100.0));
        for w in &workers[1..] {
            snap.insert(w.url().to_string(), one_rank_load(10_000_000, 0.1, 100.0));
        }
        lr_feed.publish(&snap);
        for _ in 0..128 {
            assert_eq!(lr.select_worker(&workers, &info), Some(0));
        }
        lr_feed.publish(&snap);
        let lr_bytes = bytes_allocated_during(|| {
            for _ in 0..64 {
                assert_eq!(lr.select_worker(&workers, &info), Some(0));
            }
        });
        assert_eq!(
            lr_bytes, 0,
            "LeastRequests({pool_size}) allocated {lr_bytes} B across 64 warm picks"
        );

        // ResidentTokens: warm worker 0's tally deque, release via snapshot, assert 0 B across 64 picks.
        let rt = PowerOfTwoPolicy::with_load_metric(PowerOfTwoLoadMetric::ResidentTokens {
            request_tokens: 0,
        });
        let rt_feed = TestFeed::attached_to(|rx| rt.set_load_receiver(rx));
        let mut rt_snap = HashMap::new();
        rt_snap.insert(workers[0].url().to_string(), resident_snapshot(0, 0));
        for w in &workers[1..] {
            rt_snap.insert(w.url().to_string(), resident_snapshot(50, 10_000_000));
        }
        rt_feed.publish(&rt_snap);
        for _ in 0..128 {
            assert_eq!(rt.select_worker(&workers, &info), Some(0));
        }
        rt_feed.publish(&rt_snap);
        let rt_bytes = bytes_allocated_during(|| {
            for _ in 0..64 {
                assert_eq!(rt.select_worker(&workers, &info), Some(0));
            }
        });
        assert_eq!(
            rt_bytes, 0,
            "ResidentTokens({pool_size}) allocated {rt_bytes} B across 64 warm picks"
        );

        // draw_eligible fallback (only 2 eligible among pool_size): warm then assert 0 B.
        let fallback_workers = workers_with_loads(&vec![0; pool_size]);
        for (i, w) in fallback_workers.iter().enumerate() {
            if i != 0 && i != pool_size - 1 {
                w.set_status(WorkerStatus::NotReady);
            }
        }
        let p2 = PowerOfTwoPolicy::new();
        let p2_feed = TestFeed::attached_to(|rx| p2.set_load_receiver(rx));
        let mut p2_snap = HashMap::new();
        p2_snap.insert(
            fallback_workers[0].url().to_string(),
            one_rank_load(0, 0.1, 100.0),
        );
        p2_snap.insert(
            fallback_workers[pool_size - 1].url().to_string(),
            one_rank_load(10_000_000, 0.1, 100.0),
        );
        p2_feed.publish(&p2_snap);
        for _ in 0..128 {
            assert_eq!(p2.select_worker(&fallback_workers, &info), Some(0));
        }
        p2_feed.publish(&p2_snap);
        let fb_bytes = bytes_allocated_during(|| {
            for _ in 0..64 {
                assert_eq!(p2.select_worker(&fallback_workers, &info), Some(0));
            }
        });
        assert_eq!(
            fb_bytes, 0,
            "draw_eligible fallback({pool_size}) allocated {fb_bytes} B across 64 warm picks"
        );
    }
}

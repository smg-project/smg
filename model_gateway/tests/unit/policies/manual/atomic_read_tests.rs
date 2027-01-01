use std::{
    sync::{
        atomic::{AtomicBool, AtomicUsize, Ordering},
        mpsc::{self, RecvTimeoutError},
        Arc,
    },
    thread,
    time::{Duration, Instant},
};

use openai_protocol::worker::WorkerStatus;

use super::*;
use crate::policies::{
    test_support::{headers_with_routing_key, make_workers, with_headers},
    with_pre_admitted,
};

#[test]
fn concurrent_hits_peek_pin_and_same_front_pin_do_not_block_under_shard_read_guard() {
    let policy = Arc::new(ManualPolicy::with_config(ManualConfig {
        eviction_interval_secs: 0,
        ..Default::default()
    }));
    let workers = Arc::new(make_workers(&[
        "http://w0:8000",
        "http://w1:8000",
        "http://w2:8000",
    ]));
    let headers = headers_with_routing_key("hot-key");
    let info = with_headers(&headers);
    let (pinned, branch) = policy.select_worker_impl(&workers, &info);
    assert_eq!(branch, ExecutionBranch::Vacant);
    let pinned = pinned.expect("initial pin");
    let pinned_url = workers[pinned].url().to_string();

    // Hold a shared DashMap shard read guard on `"hot-key"`: any exclusive `get_mut` from a
    // second thread on the same shard blocks until this guard is dropped.
    let read_guard = policy
        .routing_map
        .get("hot-key")
        .expect("pinned key must exist");

    let (done_tx, done_rx) = mpsc::channel();
    let policy_t = Arc::clone(&policy);
    let workers_t = Arc::clone(&workers);
    let url_t = pinned_url.clone();
    let worker = thread::spawn(move || {
        let info = SelectWorkerInfo {
            routing_key: Some("hot-key"),
            ..Default::default()
        };
        let (hit_idx, hit_branch) = policy_t.select_worker_impl(&workers_t, &info);
        assert_eq!(hit_idx, Some(pinned));
        assert_eq!(hit_branch, ExecutionBranch::OccupiedHit);

        assert_eq!(
            policy_t.peek_pin(&workers_t, "hot-key", |_| true),
            PinState::Pinned(pinned)
        );
        policy_t.pin_front("hot-key", &url_t);
        let _ = done_tx.send(());
    });

    let wait_res = done_rx.recv_timeout(Duration::from_secs(5));
    // Release the shared guard before joining so even a failing/blocked worker exits cleanly.
    drop(read_guard);
    match wait_res {
        Ok(()) => worker.join().expect("reader thread"),
        Err(RecvTimeoutError::Timeout) => {
            let _ = worker.join();
            panic!("sticky hit / peek_pin / same-front pin_front blocked on shard read guard");
        }
        Err(RecvTimeoutError::Disconnected) => match worker.join() {
            Err(payload) => std::panic::resume_unwind(payload),
            Ok(()) => panic!("worker channel closed without sending completion"),
        },
    }
}

#[test]
fn node_touch_coalesces_within_1ms_and_never_moves_backwards() {
    let mut node = Node::new("http://w0:8000".to_string(), 10_000_000);
    assert_eq!(node.last_access_ns.load(Ordering::Relaxed), 10_000_000);

    // Sub-threshold advance is coalesced (keeps hot cache lines shared).
    node.touch(10_000_000 + TOUCH_COALESCE_NS - 1);
    assert_eq!(node.last_access_ns.load(Ordering::Relaxed), 10_000_000);

    // Exact boundary advances.
    node.touch(10_000_000 + TOUCH_COALESCE_NS);
    assert_eq!(
        node.last_access_ns.load(Ordering::Relaxed),
        10_000_000 + TOUCH_COALESCE_NS
    );

    // Older timestamp never moves `last_access_ns` backwards.
    node.touch(5_000_000);
    assert_eq!(
        node.last_access_ns.load(Ordering::Relaxed),
        10_000_000 + TOUCH_COALESCE_NS
    );

    // Mutable touch advances immediately even by 1 ns and never moves backwards.
    node.touch_mut(10_000_000 + TOUCH_COALESCE_NS + 1);
    assert_eq!(
        node.last_access_ns.load(Ordering::Relaxed),
        10_000_000 + TOUCH_COALESCE_NS + 1
    );
    node.touch_mut(1_000_000);
    assert_eq!(
        node.last_access_ns.load(Ordering::Relaxed),
        10_000_000 + TOUCH_COALESCE_NS + 1
    );
}

#[test]
fn all_unhealthy_and_pre_admitted_and_pin_front_dedup_preserve_exact_parity() {
    let policy = ManualPolicy::with_config(ManualConfig {
        eviction_interval_secs: 0,
        ..Default::default()
    });
    let workers = make_workers(&["http://w0:8000", "http://w1:8000"]);
    let info = SelectWorkerInfo {
        routing_key: Some("k-unhealthy"),
        ..Default::default()
    };

    let (idx, branch) = policy.select_worker_impl(&workers, &info);
    assert_eq!(branch, ExecutionBranch::Vacant);
    let idx = idx.expect("initial pick");
    let before_ns = policy
        .routing_map
        .get("k-unhealthy")
        .expect("entry")
        .last_access_ns
        .load(Ordering::Relaxed);

    // When every worker is unhealthy, `select_worker_impl` returns `NoHealthyWorkers` without
    // advancing `last_access_ns`.
    for w in &workers {
        w.set_status(WorkerStatus::NotReady);
    }
    thread::sleep(Duration::from_millis(5));
    assert_eq!(
        policy.select_worker_impl(&workers, &info),
        (None, ExecutionBranch::NoHealthyWorkers)
    );
    let after_unhealthy_ns = policy
        .routing_map
        .get("k-unhealthy")
        .expect("entry")
        .last_access_ns
        .load(Ordering::Relaxed);
    assert_eq!(after_unhealthy_ns, before_ns);

    // Inside `with_pre_admitted`, even an unhealthy pinned worker is admitted on the fast path.
    let pre = with_pre_admitted(|| policy.select_worker_impl(&workers, &info));
    assert_eq!(pre, (Some(idx), ExecutionBranch::OccupiedHit));
    let after_pre_ns = policy
        .routing_map
        .get("k-unhealthy")
        .expect("entry")
        .last_access_ns
        .load(Ordering::Relaxed);
    assert!(after_pre_ns > before_ns);

    // Empty worker pool returns `NoHealthyWorkers` without touching entries.
    assert_eq!(
        policy.select_worker_impl(&[], &info),
        (None, ExecutionBranch::NoHealthyWorkers)
    );

    // `pin_front` still deduplicates if a node ever held duplicate URLs at indices 0 and 1.
    policy.routing_map.insert(
        RoutingId::new("dup-key"),
        Node {
            candi_worker_urls: vec!["http://w0:8000".to_string(), "http://w0:8000".to_string()],
            last_access_ns: AtomicU64::new(0),
        },
    );
    policy.entries.fetch_add(1, Ordering::Relaxed);
    policy.pin_front("dup-key", "http://w0:8000");
    assert_eq!(
        policy
            .routing_map
            .get("dup-key")
            .expect("dup-key")
            .candi_worker_urls,
        vec!["http://w0:8000".to_string()]
    );
}

#[test]
fn evict_idle_handles_zero_ttl_duration_max_and_clock_ahead_of_snapshot() {
    let policy = ManualPolicy::with_config(ManualConfig {
        eviction_interval_secs: 0,
        ..Default::default()
    });
    let workers = make_workers(&["http://w0:8000"]);
    let info = SelectWorkerInfo {
        routing_key: Some("k-ttl"),
        ..Default::default()
    };
    policy.select_worker(&workers, &info);

    // Concurrent touch stamped after `now` snapshot is kept for any non-zero TTL.
    let future = Instant::now() + Duration::from_secs(10);
    policy
        .routing_map
        .get("k-ttl")
        .expect("k-ttl")
        .touch(elapsed_ns(policy.origin, future));
    assert_eq!(
        evict_idle(
            &policy.routing_map,
            &policy.entries,
            policy.origin,
            Duration::from_secs(1),
            policy.origin,
        ),
        0
    );

    // `Duration::MAX` keeps every entry without u64 nanosecond overflow.
    assert_eq!(
        evict_idle(
            &policy.routing_map,
            &policy.entries,
            policy.origin,
            Duration::MAX,
            future + Duration::from_secs(3600),
        ),
        0
    );

    // `Duration::ZERO` evicts even when `now <= last_access`.
    assert_eq!(
        evict_idle(
            &policy.routing_map,
            &policy.entries,
            policy.origin,
            Duration::ZERO,
            policy.origin,
        ),
        1
    );
    assert_eq!(policy.entry_count(), 0);
    assert!(policy.routing_map.is_empty());
}

#[test]
fn concurrent_hot_key_readers_with_eviction_and_failover_stay_consistent() {
    struct StopOnDrop(Arc<AtomicBool>);
    impl Drop for StopOnDrop {
        fn drop(&mut self) {
            self.0.store(true, Ordering::Release);
        }
    }
    struct StopOnUnwind(Arc<AtomicBool>);
    impl Drop for StopOnUnwind {
        fn drop(&mut self) {
            if thread::panicking() {
                self.0.store(true, Ordering::Release);
            }
        }
    }

    let policy = Arc::new(ManualPolicy::with_config(ManualConfig {
        eviction_interval_secs: 0,
        ..Default::default()
    }));
    let workers = Arc::new(make_workers(&[
        "http://w0:8000",
        "http://w1:8000",
        "http://w2:8000",
        "http://w3:8000",
    ]));

    // Seed shared hot keys across Single and PD roles.
    for (role, key) in [
        (WorkerRole::Single, "hot-single"),
        (WorkerRole::Prefill, "hot-pd"),
        (WorkerRole::Decode, "hot-pd"),
    ] {
        let info = SelectWorkerInfo {
            routing_key: Some(key),
            role,
            ..Default::default()
        };
        assert!(policy.select_worker(&workers, &info).is_some());
    }

    let arrived = Arc::new(AtomicUsize::new(0));
    let stop = Arc::new(AtomicBool::new(false));
    let wait_start = |arrived: &AtomicUsize, stop: &AtomicBool| {
        arrived.fetch_add(1, Ordering::AcqRel);
        while arrived.load(Ordering::Acquire) < 8 && !stop.load(Ordering::Acquire) {
            thread::yield_now();
        }
    };
    thread::scope(|scope| {
        let _scope_stop = StopOnUnwind(Arc::clone(&stop));
        // 6 reader threads hammering hot keys concurrently via `select_worker` and `peek_pin`.
        for tid in 0..6usize {
            let (policy, workers, arrived, stop) = (
                Arc::clone(&policy),
                Arc::clone(&workers),
                Arc::clone(&arrived),
                Arc::clone(&stop),
            );
            scope.spawn(move || {
                let _abort = StopOnUnwind(Arc::clone(&stop));
                wait_start(&arrived, &stop);
                let mut iter = 0usize;
                let mut max_seen_ns = 0u64;
                while !stop.load(Ordering::Acquire) || iter < 64 {
                    let (role, key) = match (iter + tid) % 3 {
                        0 => (WorkerRole::Single, "hot-single"),
                        1 => (WorkerRole::Prefill, "hot-pd"),
                        _ => (WorkerRole::Decode, "hot-pd"),
                    };
                    let info = SelectWorkerInfo {
                        routing_key: Some(key),
                        role,
                        ..Default::default()
                    };
                    let idx = policy
                        .select_worker(&workers, &info)
                        .expect("at least 3 workers stay healthy");
                    assert!(idx < workers.len());
                    if iter.is_multiple_of(4) {
                        let _ = policy.peek_pin(&workers, "hot-single", |i| {
                            info.admits(workers[i].routing_state())
                        });
                    }
                    if let Some(entry) = policy.routing_map.get("hot-single") {
                        let cur = entry.last_access_ns.load(Ordering::Relaxed);
                        assert!(cur >= max_seen_ns, "last_access_ns moved backwards");
                        max_seen_ns = cur;
                    }
                    iter += 1;
                }
            });
        }

        // 1 writer toggling `w0` health (driving OccupiedMiss failover), calling `pin_front`, and
        // inserting churn keys.
        {
            let (policy, workers, arrived, stop) = (
                Arc::clone(&policy),
                Arc::clone(&workers),
                Arc::clone(&arrived),
                Arc::clone(&stop),
            );
            scope.spawn(move || {
                let _signal = StopOnDrop(Arc::clone(&stop));
                wait_start(&arrived, &stop);
                for round in 0..160usize {
                    let status = if round.is_multiple_of(2) {
                        WorkerStatus::NotReady
                    } else {
                        WorkerStatus::Ready
                    };
                    workers[0].set_status(status);
                    policy.pin_front("hot-single", workers[1 + (round % 2)].url());
                    let transient = format!("churn-{round}");
                    let info = SelectWorkerInfo {
                        routing_key: Some(&transient),
                        ..Default::default()
                    };
                    assert!(policy.select_worker(&workers, &info).is_some());
                }
                workers[0].set_status(WorkerStatus::Ready);
            });
        }

        // 1 evictor running concurrent `evict_idle` passes while readers and writer operate.
        {
            let (policy, arrived, stop) =
                (Arc::clone(&policy), Arc::clone(&arrived), Arc::clone(&stop));
            scope.spawn(move || {
                let _abort = StopOnUnwind(Arc::clone(&stop));
                wait_start(&arrived, &stop);
                let mut passes = 0usize;
                while !stop.load(Ordering::Acquire) || passes < 16 {
                    let _ = evict_idle(
                        &policy.routing_map,
                        &policy.entries,
                        policy.origin,
                        Duration::from_secs(60),
                        Instant::now(),
                    );
                    passes += 1;
                    thread::yield_now();
                }
            });
        }
    });

    assert_eq!(policy.entry_count(), policy.routing_map.len());
}

#[cfg(all(
    feature = "jemalloc-stats",
    not(target_env = "msvc"),
    not(target_env = "musl")
))]
#[test]
fn occupied_hit_peek_pin_and_same_front_pin_allocate_zero_bytes() {
    use crate::routers::grpc::testing::bytes_allocated_during;

    let policy = ManualPolicy::with_config(ManualConfig {
        eviction_interval_secs: 0,
        ..Default::default()
    });
    let urls: Vec<String> = (0..128).map(|i| format!("http://w{i}:8000")).collect();
    let url_refs: Vec<&str> = urls.iter().map(String::as_str).collect();
    let workers = make_workers(&url_refs);

    let single_info = SelectWorkerInfo {
        routing_key: Some("conv-single-zero-alloc"),
        ..Default::default()
    };
    let prefill_info = SelectWorkerInfo {
        routing_key: Some("conv-prefill-short"),
        role: WorkerRole::Prefill,
        ..Default::default()
    };
    // Exact `STACK_KEY_CAP` boundary: `"decode:"` (7 B) + 121 B == 128 B.
    let exact_decode_key = "d".repeat(STACK_KEY_CAP - WorkerRole::Decode.routing_id_prefix().len());
    let decode_exact_info = SelectWorkerInfo {
        routing_key: Some(&exact_decode_key),
        role: WorkerRole::Decode,
        ..Default::default()
    };
    // Overflow above `STACK_KEY_CAP`: `"prefill:"` (8 B) + 121 B == 129 B.
    let long_prefill_key =
        "p".repeat(STACK_KEY_CAP + 1 - WorkerRole::Prefill.routing_id_prefix().len());
    let prefill_long_info = SelectWorkerInfo {
        routing_key: Some(&long_prefill_key),
        role: WorkerRole::Prefill,
        ..Default::default()
    };

    // Warm up pins and any one-time thread/metric state.
    let pinned_single = policy
        .select_worker_impl(&workers, &single_info)
        .0
        .expect("single pin");
    let pinned_prefill = policy
        .select_worker_impl(&workers, &prefill_info)
        .0
        .expect("prefill pin");
    let pinned_decode = policy
        .select_worker_impl(&workers, &decode_exact_info)
        .0
        .expect("decode exact pin");
    let pinned_long = policy
        .select_worker_impl(&workers, &prefill_long_info)
        .0
        .expect("prefill long pin");

    let mut single_res = (None, ExecutionBranch::Vacant);
    let single_bytes = bytes_allocated_during(|| {
        single_res = policy.select_worker_impl(&workers, &single_info);
    });
    assert_eq!(
        single_res,
        (Some(pinned_single), ExecutionBranch::OccupiedHit)
    );
    assert_eq!(single_bytes, 0, "Single OccupiedHit must allocate 0 bytes");

    let mut prefill_res = (None, ExecutionBranch::Vacant);
    let prefill_bytes = bytes_allocated_during(|| {
        prefill_res = policy.select_worker_impl(&workers, &prefill_info);
    });
    assert_eq!(
        prefill_res,
        (Some(pinned_prefill), ExecutionBranch::OccupiedHit)
    );
    assert_eq!(
        prefill_bytes, 0,
        "short Prefill OccupiedHit must allocate 0 bytes"
    );

    let mut decode_res = (None, ExecutionBranch::Vacant);
    let decode_bytes = bytes_allocated_during(|| {
        decode_res = policy.select_worker_impl(&workers, &decode_exact_info);
    });
    assert_eq!(
        decode_res,
        (Some(pinned_decode), ExecutionBranch::OccupiedHit)
    );
    assert_eq!(
        decode_bytes, 0,
        "exact STACK_KEY_CAP Decode OccupiedHit must allocate 0 bytes"
    );

    // > STACK_KEY_CAP fallback still produces exact OccupiedHit parity.
    assert_eq!(
        policy.select_worker_impl(&workers, &prefill_long_info),
        (Some(pinned_long), ExecutionBranch::OccupiedHit)
    );

    let mut peek_res = PinState::Vacant;
    let peek_bytes = bytes_allocated_during(|| {
        peek_res = policy.peek_pin(&workers, "conv-single-zero-alloc", |i| {
            single_info.admits(workers[i].routing_state())
        });
    });
    assert_eq!(peek_res, PinState::Pinned(pinned_single));
    assert_eq!(peek_bytes, 0, "peek_pin must allocate 0 bytes");

    let front_url = workers[pinned_single].url().to_string();
    let alt_url = workers[(pinned_single + 1) % workers.len()]
        .url()
        .to_string();
    let pin_front_bytes = bytes_allocated_during(|| {
        policy.pin_front("conv-single-zero-alloc", &front_url);
    });
    assert_eq!(
        pin_front_bytes, 0,
        "pin_front on already-front URL must allocate 0 bytes"
    );

    // Two distinct candidates `[front_url, alt_url]`: pinning `front_url` again also stays
    // zero-alloc on the shared-read fast path.
    policy.pin_front("conv-two-cands", &alt_url);
    policy.pin_front("conv-two-cands", &front_url);
    let two_cand_bytes = bytes_allocated_during(|| {
        policy.pin_front("conv-two-cands", &front_url);
    });
    assert_eq!(
        two_cand_bytes, 0,
        "pin_front on already-front URL with a distinct backup candidate must allocate 0 bytes"
    );
}

#[cfg(not(miri))]
use std::time::Instant;
use std::{
    sync::{
        atomic::{AtomicBool, AtomicUsize, Ordering},
        mpsc,
    },
    time::Duration,
};

use super::super::{lock, Claimed, Control, LanePool, LanePoolConfig, KEEP_CAPACITY};

#[cfg(not(miri))]
const WAIT_DEADLINE: Duration = Duration::from_secs(5);

struct FinishFlag<'a>(&'a AtomicBool);

impl Drop for FinishFlag<'_> {
    fn drop(&mut self) {
        self.0.store(true, Ordering::Release);
    }
}

struct ThreadGuard<'scope> {
    stop: Option<&'scope AtomicBool>,
    handle: Option<std::thread::ScopedJoinHandle<'scope, ()>>,
}

impl<'scope> ThreadGuard<'scope> {
    fn new(
        stop: Option<&'scope AtomicBool>,
        handle: std::thread::ScopedJoinHandle<'scope, ()>,
    ) -> Self {
        Self {
            stop,
            handle: Some(handle),
        }
    }

    fn is_finished(&self) -> bool {
        self.handle
            .as_ref()
            .is_none_or(std::thread::ScopedJoinHandle::is_finished)
    }

    fn unpark(&self) {
        if let Some(handle) = &self.handle {
            handle.thread().unpark();
        }
    }

    fn finish(mut self) {
        if let Some(stop) = self.stop {
            stop.store(true, Ordering::SeqCst);
        }
        if let Some(handle) = self.handle.take() {
            handle.thread().unpark();
            handle.join().expect("lane thread panicked");
        }
    }
}

impl Drop for ThreadGuard<'_> {
    fn drop(&mut self) {
        if let Some(stop) = self.stop {
            stop.store(true, Ordering::SeqCst);
        }
        if let Some(handle) = self.handle.take() {
            handle.thread().unpark();
            let _ = handle.join();
        }
    }
}

#[test]
fn metrics_sums_busy_and_idle_nanoseconds_across_all_lanes() {
    let pool: LanePool<(), u32> = LanePool::new(LanePoolConfig {
        lanes: 3,
        max_workers: 1,
        depth_cap: 4,
        batch: 4,
        steal_after: 0,
    });
    pool.lanes[0].busy_ns.store(7, Ordering::Relaxed);
    pool.lanes[1].busy_ns.store(5, Ordering::Relaxed);
    pool.lanes[2].busy_ns.store(3, Ordering::Relaxed);
    pool.lanes[0].idle_ns.store(11, Ordering::Relaxed);
    pool.lanes[1].idle_ns.store(13, Ordering::Relaxed);
    pool.lanes[2].idle_ns.store(17, Ordering::Relaxed);

    let metrics = pool.metrics();
    assert_eq!(metrics.busy_ns, 15);
    assert_eq!(metrics.idle_ns, 41);
}

#[test]
fn make_ready_clears_a_parked_peer_flag_past_unparked_lanes() {
    let pool: LanePool<(), u32> = LanePool::new(LanePoolConfig {
        lanes: 3,
        max_workers: 4,
        depth_cap: 4,
        batch: 4,
        steal_after: 0,
    });
    pool.lanes[0].serving.store(true, Ordering::SeqCst);
    pool.lanes[2].parked.store(true, Ordering::SeqCst);

    pool.enqueue(0, 0, 1).unwrap();
    assert!(!pool.lanes[0].parked.load(Ordering::SeqCst));
    assert!(!pool.lanes[1].parked.load(Ordering::SeqCst));
    assert!(
        !pool.lanes[2].parked.load(Ordering::SeqCst),
        "make_ready must skip unparked lane 1 and clear parked lane 2"
    );

    pool.lanes[1].parked.store(true, Ordering::SeqCst);
    pool.lanes[2].parked.store(true, Ordering::SeqCst);
    pool.enqueue(0, 1, 2).unwrap();
    assert!(!pool.lanes[1].parked.load(Ordering::SeqCst));
    assert!(
        pool.lanes[2].parked.load(Ordering::SeqCst),
        "make_ready must wake one parked peer per ready worker"
    );
}

#[test]
fn park_lane_marks_lane_parked_and_blocks_until_unparked() {
    const MAX_SPURIOUS_RETRIES: usize = 64;
    let pool: LanePool<(), u32> = LanePool::new(LanePoolConfig {
        lanes: 1,
        max_workers: 1,
        depth_cap: 4,
        batch: 4,
        steal_after: 0,
    });
    let release = AtomicBool::new(false);
    let finished = AtomicBool::new(false);
    let park_returns = AtomicUsize::new(0);
    let (done_tx, done_rx) = mpsc::channel();
    std::thread::scope(|scope| {
        let (pool, release, finished, park_returns) = (&pool, &release, &finished, &park_returns);
        let guard = ThreadGuard::new(
            Some(release),
            scope.spawn(move || {
                let _finish = FinishFlag(finished);
                let mut returns = 0;
                while !release.load(Ordering::Acquire) && returns < MAX_SPURIOUS_RETRIES {
                    pool.park_lane(0, Duration::from_secs(30));
                    returns += 1;
                    park_returns.store(returns, Ordering::SeqCst);
                }
                let _ = done_tx.send(());
            }),
        );
        let mut parked = false;
        #[cfg(not(miri))]
        let deadline = Instant::now() + WAIT_DEADLINE;
        while !finished.load(Ordering::Acquire) && !guard.is_finished() {
            #[cfg(not(miri))]
            if Instant::now() >= deadline {
                break;
            }
            let returns_before = park_returns.load(Ordering::SeqCst);
            if pool.lanes[0].parked.load(Ordering::SeqCst) {
                std::thread::yield_now();
                if pool.lanes[0].parked.load(Ordering::SeqCst)
                    && park_returns.load(Ordering::SeqCst) == returns_before
                    && !finished.load(Ordering::Acquire)
                {
                    parked = true;
                    break;
                }
            } else {
                std::thread::yield_now();
            }
        }
        if finished.load(Ordering::Acquire) || guard.is_finished() {
            guard.finish();
            panic!(
                "lane thread exited before unpark (park_lane returned {} times)",
                park_returns.load(Ordering::SeqCst)
            );
        }
        assert!(
            parked,
            "park_lane must mark the lane parked while ready is empty (returned {} times)",
            park_returns.load(Ordering::SeqCst)
        );
        release.store(true, Ordering::Release);
        guard.unpark();
        done_rx
            .recv_timeout(Duration::from_secs(2))
            .expect("unparked lane should exit park_lane promptly");
        guard.finish();
    });
    assert!(!pool.lanes[0].parked.load(Ordering::SeqCst));
}

#[test]
fn enqueue_wakes_a_parked_lane_before_its_park_timeout() {
    const ROUNDS: u32 = 8;
    const MAX_PARK_RETURNS: usize = 4;
    let pool: LanePool<(), u32> = LanePool::new(LanePoolConfig {
        lanes: 1,
        max_workers: 1,
        depth_cap: 4,
        batch: 4,
        steal_after: 0,
    });
    let stop = AtomicBool::new(false);
    let finished = AtomicBool::new(false);
    let park_returns = AtomicUsize::new(0);
    let (step_tx, step_rx) = mpsc::channel();
    let (done_tx, done_rx) = mpsc::channel();
    std::thread::scope(|scope| {
        let (pool, stop, finished, park_returns) = (&pool, &stop, &finished, &park_returns);
        let guard = ThreadGuard::new(
            Some(stop),
            scope.spawn(move || {
                let _finish = FinishFlag(finished);
                pool.run_lane(
                    0,
                    &mut (
                        |_claimed: Claimed<'_, ()>, event: u32| {
                            park_returns.store(0, Ordering::SeqCst);
                            let _ = step_tx.send(event);
                        },
                        || {
                            if stop.load(Ordering::SeqCst) {
                                Control::Stop
                            } else {
                                Control::Continue
                            }
                        },
                        || {
                            if stop.load(Ordering::SeqCst) {
                                return Control::Stop;
                            }
                            pool.park_lane(0, Duration::from_secs(30));
                            let returns = park_returns.fetch_add(1, Ordering::SeqCst) + 1;
                            if stop.load(Ordering::SeqCst)
                                || (returns >= MAX_PARK_RETURNS
                                    && lock(&pool.lanes[0].ready).is_empty())
                            {
                                Control::Stop
                            } else {
                                Control::Continue
                            }
                        },
                    ),
                );
                let _ = done_tx.send(());
            }),
        );
        for round in 0..ROUNDS {
            let mut parked = false;
            #[cfg(not(miri))]
            let deadline = Instant::now() + WAIT_DEADLINE;
            while park_returns.load(Ordering::SeqCst) < MAX_PARK_RETURNS
                && !finished.load(Ordering::Acquire)
                && !guard.is_finished()
            {
                #[cfg(not(miri))]
                if Instant::now() >= deadline {
                    break;
                }
                let returns_before = park_returns.load(Ordering::SeqCst);
                if pool.lanes[0].parked.load(Ordering::SeqCst) {
                    std::thread::yield_now();
                    if pool.lanes[0].parked.load(Ordering::SeqCst)
                        && park_returns.load(Ordering::SeqCst) == returns_before
                        && !finished.load(Ordering::Acquire)
                    {
                        parked = true;
                        break;
                    }
                } else {
                    std::thread::yield_now();
                }
            }
            if finished.load(Ordering::Acquire) || guard.is_finished() {
                guard.finish();
                panic!(
                    "lane thread exited before parking on round {round} (returned {} times)",
                    park_returns.load(Ordering::SeqCst)
                );
            }
            assert!(
                parked,
                "park_lane must mark the lane parked before enqueue (returned {} times)",
                park_returns.load(Ordering::SeqCst)
            );
            pool.enqueue(0, 0, round).unwrap();
            let received = step_rx
                .recv_timeout(Duration::from_secs(2))
                .expect("enqueue must wake the parked lane before its park timeout");
            assert_eq!(received, round);
        }
        stop.store(true, Ordering::SeqCst);
        guard.unpark();
        done_rx
            .recv_timeout(Duration::from_secs(2))
            .expect("lane thread should stop promptly");
        guard.finish();
    });
    let metrics = pool.metrics();
    assert_eq!(metrics.applied, u64::from(ROUNDS));
    assert_eq!(metrics.queued, 0);
}

#[test]
fn steal_masks_out_a_lanes_own_stale_stealable_bit() {
    let pool: LanePool<(), u32> = LanePool::new(LanePoolConfig {
        lanes: 2,
        max_workers: 2,
        depth_cap: 4,
        batch: 4,
        steal_after: 0,
    });
    pool.enqueue(1, 0, 10).unwrap();
    pool.mark_stealable(1, true);

    let mut seed = 1;
    assert_eq!(pool.steal(1, &mut seed), None);
    assert_eq!(pool.metrics().steals, 0);
    assert_eq!(lock(&pool.lanes[1].ready).len(), 1);
}

#[test]
fn steal_after_fallback_skips_the_calling_lane_and_serving_peers() {
    let pool: LanePool<(), u32> = LanePool::new(LanePoolConfig {
        lanes: 2,
        max_workers: 2,
        depth_cap: 8,
        batch: 4,
        steal_after: 2,
    });
    pool.enqueue(0, 0, 1).unwrap();
    pool.enqueue(0, 0, 2).unwrap();

    let mut seed = 1;
    assert_eq!(pool.steal(0, &mut seed), None);
    assert_eq!(pool.metrics().steals, 0);
    assert_eq!(lock(&pool.lanes[0].ready).len(), 1);

    pool.enqueue(1, 1, 3).unwrap();
    pool.enqueue(1, 1, 4).unwrap();
    pool.lanes[1].serving.store(true, Ordering::SeqCst);

    assert_eq!(pool.steal(0, &mut seed), None);
    assert_eq!(pool.metrics().steals, 0);
    assert_eq!(lock(&pool.lanes[1].ready).len(), 1);
}

#[test]
fn steal_advances_past_stale_and_contended_victims_in_the_bitmap() {
    let pool: LanePool<(), u32> = LanePool::new(LanePoolConfig {
        lanes: 3,
        max_workers: 2,
        depth_cap: 4,
        batch: 4,
        steal_after: 0,
    });
    pool.mark_stealable(1, true);
    pool.enqueue(2, 0, 99).unwrap();
    pool.mark_stealable(2, true);

    let mut seed = 1;
    assert_eq!(pool.steal(0, &mut seed), Some(0));
    assert_eq!(pool.metrics().steals, 1);
    assert!(!pool.has_stealable());

    let _held = lock(&pool.lanes[1].ready);
    pool.mark_stealable(1, true);
    pool.enqueue(2, 1, 100).unwrap();
    pool.mark_stealable(2, true);

    assert_eq!(pool.steal(0, &mut seed), Some(1));
    assert_eq!(pool.metrics().steals, 2);
    assert_eq!(pool.stealable[0].load(Ordering::Relaxed), 1u64 << 1);
}

#[test]
fn mid_burst_pops_preserve_worker_queue_capacity() {
    let burst = KEEP_CAPACITY * 2 + 1;
    let partial_batch = KEEP_CAPACITY + 32;
    let pool: LanePool<(), usize> = LanePool::new(LanePoolConfig {
        lanes: 1,
        max_workers: 1,
        depth_cap: burst,
        batch: partial_batch,
        steal_after: 0,
    });
    for event in 0..burst {
        pool.enqueue(0, 0, event).unwrap();
    }
    let peak_capacity = lock(&pool.workers[0].queue).capacity();
    assert!(peak_capacity > KEEP_CAPACITY);

    let mut turns = 0u32;
    pool.run_lane(
        0,
        &mut (
            |_claimed: Claimed<'_, ()>, _event: usize| {},
            || {
                turns += 1;
                if turns == 1 {
                    Control::Continue
                } else {
                    Control::Stop
                }
            },
            || Control::Stop,
        ),
    );
    assert_eq!(pool.depth(0), burst - partial_batch);
    assert_eq!(lock(&pool.workers[0].queue).capacity(), peak_capacity);
}

#[test]
fn draining_a_worker_queue_shrinks_capacity_to_keep_capacity() {
    let burst = KEEP_CAPACITY * 2 + 1;
    let pool: LanePool<(), usize> = LanePool::new(LanePoolConfig {
        lanes: 1,
        max_workers: 1,
        depth_cap: burst,
        batch: burst + 1,
        steal_after: 0,
    });
    for event in 0..burst {
        pool.enqueue(0, 0, event).unwrap();
    }
    let peak_capacity = lock(&pool.workers[0].queue).capacity();
    assert!(peak_capacity > KEEP_CAPACITY);

    pool.run_lane(
        0,
        &mut (
            |_claimed: Claimed<'_, ()>, _event: usize| {},
            || Control::Continue,
            || Control::Stop,
        ),
    );
    assert_eq!(pool.depth(0), 0);
    assert_eq!(pool.metrics().applied, burst as u64);
    let drained_capacity = lock(&pool.workers[0].queue).capacity();
    assert!(
        (KEEP_CAPACITY..peak_capacity).contains(&drained_capacity),
        "expected {KEEP_CAPACITY} <= capacity < {peak_capacity}, got {drained_capacity}"
    );
}

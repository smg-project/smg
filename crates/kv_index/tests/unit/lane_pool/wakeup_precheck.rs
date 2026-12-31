#[cfg(not(miri))]
use std::time::Instant;
use std::{
    sync::{
        atomic::{AtomicBool, AtomicU64, Ordering},
        mpsc,
    },
    time::Duration,
};

use super::super::{lock, Claimed, Control, LanePool, LanePoolConfig};

const LONG_PARK: Duration = Duration::from_secs(30);
#[cfg(not(miri))]
const WAIT_DEADLINE: Duration = Duration::from_secs(5);

struct LaneGuards<'scope> {
    stop: &'scope AtomicBool,
    handles: Vec<std::thread::ScopedJoinHandle<'scope, ()>>,
}

impl<'scope> LaneGuards<'scope> {
    fn new(stop: &'scope AtomicBool) -> Self {
        Self {
            stop,
            handles: Vec::new(),
        }
    }

    fn push(&mut self, handle: std::thread::ScopedJoinHandle<'scope, ()>) {
        self.handles.push(handle);
    }

    fn finish(mut self) {
        self.stop.store(true, Ordering::SeqCst);
        for handle in &self.handles {
            handle.thread().unpark();
        }
        for handle in self.handles.drain(..) {
            handle.join().expect("lane thread panicked");
        }
    }
}

impl Drop for LaneGuards<'_> {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::SeqCst);
        for handle in &self.handles {
            handle.thread().unpark();
        }
        for handle in self.handles.drain(..) {
            let _ = handle.join();
        }
    }
}

fn wait_until(mut ready: impl FnMut() -> bool, what: &str) {
    #[cfg(not(miri))]
    let deadline = Instant::now() + WAIT_DEADLINE;
    while !ready() {
        #[cfg(not(miri))]
        assert!(Instant::now() < deadline, "timed out waiting for {what}");
        std::thread::yield_now();
    }
}

#[test]
fn take_parked_clears_target_or_single_parked_peer() {
    let pool: LanePool<(), u32> = LanePool::new(LanePoolConfig {
        lanes: 4,
        max_workers: 4,
        depth_cap: 4,
        batch: 1,
        steal_after: 0,
    });

    pool.lanes[0].parked.store(true, Ordering::SeqCst);
    pool.lanes[1].parked.store(true, Ordering::SeqCst);
    pool.enqueue(0, 0, 1).unwrap();
    assert!(!pool.lanes[0].parked.load(Ordering::SeqCst));
    assert!(
        pool.lanes[1].parked.load(Ordering::SeqCst),
        "waking a parked target must leave peers parked"
    );

    pool.lanes[1].parked.store(false, Ordering::SeqCst);
    pool.lanes[2].parked.store(true, Ordering::SeqCst);
    pool.lanes[3].parked.store(true, Ordering::SeqCst);
    pool.enqueue(0, 1, 2).unwrap();
    assert!(!pool.lanes[0].parked.load(Ordering::SeqCst));
    assert!(!pool.lanes[1].parked.load(Ordering::SeqCst));
    assert!(!pool.lanes[2].parked.load(Ordering::SeqCst));
    assert!(
        pool.lanes[3].parked.load(Ordering::SeqCst),
        "busy target must clear exactly one parked peer"
    );

    pool.lanes[3].parked.store(false, Ordering::SeqCst);
    pool.enqueue(0, 2, 3).unwrap();
    for lane in &pool.lanes {
        assert!(!lane.parked.load(Ordering::SeqCst));
    }
    assert_eq!(lock(&pool.lanes[0].ready).len(), 3);
}

#[test]
fn busy_target_wakes_parked_peer_to_steal_before_park_timeout() {
    const LANES: usize = 8;
    let pool: LanePool<(), u32> = LanePool::new(LanePoolConfig {
        lanes: LANES,
        max_workers: 2,
        depth_cap: 4,
        batch: 1,
        steal_after: 0,
    });
    let stop = AtomicBool::new(false);
    let target_entered = AtomicBool::new(false);
    let release_target = AtomicBool::new(false);
    let (worker0_tx, worker0_rx) = mpsc::channel();
    let (worker1_tx, worker1_rx) = mpsc::channel();

    std::thread::scope(|scope| {
        let mut guards = LaneGuards::new(&stop);
        for lane in 0..LANES {
            let (pool, stop, target_entered, release_target) =
                (&pool, &stop, &target_entered, &release_target);
            let (worker0_tx, worker1_tx) = (worker0_tx.clone(), worker1_tx.clone());
            guards.push(scope.spawn(move || {
                pool.run_lane(
                    lane,
                    &mut (
                        |claimed: Claimed<'_, ()>, event: u32| {
                            if claimed.worker == 0 {
                                target_entered.store(true, Ordering::Release);
                                while !release_target.load(Ordering::Acquire)
                                    && !stop.load(Ordering::Acquire)
                                {
                                    std::thread::yield_now();
                                }
                                let _ = worker0_tx.send((lane, event));
                            } else {
                                let _ = worker1_tx.send((lane, event));
                            }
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
                            pool.park_lane(lane, LONG_PARK);
                            Control::Continue
                        },
                    ),
                );
            }));
        }

        wait_until(
            || {
                (0..LANES).all(|lane| {
                    lock(&pool.lanes[lane].thread).is_some()
                        && pool.lanes[lane].parked.load(Ordering::SeqCst)
                })
            },
            "all lanes parked before enqueueing worker 0",
        );

        pool.enqueue(0, 0, 10).unwrap();
        wait_until(
            || target_entered.load(Ordering::Acquire),
            "lane 0 serving worker 0",
        );
        wait_until(
            || (1..LANES).all(|lane| pool.lanes[lane].parked.load(Ordering::SeqCst)),
            "all peer lanes parked while lane 0 serves worker 0",
        );

        pool.enqueue(0, 1, 42).unwrap();
        let (stealer, event) = worker1_rx
            .recv_timeout(Duration::from_secs(2))
            .expect("busy target must wake a parked peer before its park timeout");
        assert_ne!(stealer, 0, "worker 1 must be stolen by a peer lane");
        assert_eq!(event, 42);
        assert!(pool.metrics().steals >= 1);

        release_target.store(true, Ordering::Release);
        let (owner, event0) = worker0_rx
            .recv_timeout(Duration::from_secs(2))
            .expect("worker 0 must finish once released");
        assert_eq!((owner, event0), (0, 10));
        guards.finish();
    });

    let metrics = pool.metrics();
    assert_eq!(metrics.applied, 2);
    assert_eq!(metrics.queued, 0);
}

#[test]
fn eight_lane_wakeup_under_churn_loses_no_wakeups_or_workers() {
    const LANES: usize = 8;
    const WORKERS: u32 = 32;
    #[cfg(not(miri))]
    const WAVES: u64 = 48;
    #[cfg(miri)]
    const WAVES: u64 = 3;
    const TOTAL_EVENTS: u64 = (WORKERS as u64) * WAVES;

    let pool: LanePool<Vec<u64>, u64> = LanePool::new(LanePoolConfig {
        lanes: LANES,
        max_workers: WORKERS as usize,
        depth_cap: 32,
        batch: 1,
        steal_after: 0,
    });
    let stop = AtomicBool::new(false);
    let applied = AtomicU64::new(0);
    let claims: Vec<AtomicBool> = (0..WORKERS).map(|_| AtomicBool::new(false)).collect();
    let (done_tx, done_rx) = mpsc::channel();

    std::thread::scope(|scope| {
        let mut guards = LaneGuards::new(&stop);
        for lane in 0..LANES {
            let (pool, stop, applied, claims) = (&pool, &stop, &applied, &claims);
            let done_tx = done_tx.clone();
            guards.push(scope.spawn(move || {
                pool.run_lane(
                    lane,
                    &mut (
                        |claimed: Claimed<'_, Vec<u64>>, event: u64| {
                            let worker = claimed.worker as usize;
                            assert!(
                                !claims[worker].swap(true, Ordering::SeqCst),
                                "two lanes inside worker {worker}"
                            );
                            claimed.state.get_or_insert_with(Vec::new).push(event);
                            claims[worker].store(false, Ordering::SeqCst);
                            if applied.fetch_add(1, Ordering::AcqRel) + 1 == TOTAL_EVENTS {
                                let _ = done_tx.send(());
                            }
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
                            pool.park_lane(lane, LONG_PARK);
                            Control::Continue
                        },
                    ),
                );
            }));
        }

        let producers: Vec<_> = (0..2u32)
            .map(|half| {
                let pool = &pool;
                scope.spawn(move || {
                    for wave in 0..WAVES {
                        // Alternate all-lane spread with single-lane bursts so both target and
                        // peer wakeup branches fire under concurrent parking churn.
                        let burst_lane = (wave as usize) % LANES;
                        let single_lane_burst = wave % 3 == 0;
                        for worker in (half..WORKERS).step_by(2) {
                            let target_lane = if single_lane_burst {
                                burst_lane
                            } else {
                                (worker as usize) % LANES
                            };
                            let mut pending = wave;
                            loop {
                                match pool.enqueue(target_lane, worker, pending) {
                                    Ok(()) => break,
                                    Err(full) => {
                                        pending = full.0;
                                        std::thread::yield_now();
                                    }
                                }
                            }
                        }
                        if wave % 4 == 0 {
                            std::thread::sleep(Duration::from_micros(200));
                        } else {
                            std::thread::yield_now();
                        }
                    }
                })
            })
            .collect();

        for producer in producers {
            producer.join().expect("producer panicked");
        }

        done_rx
            .recv_timeout(Duration::from_secs(5))
            .unwrap_or_else(|_| {
                panic!(
                    "lost wakeup or stalled worker: applied {}/{TOTAL_EVENTS} (queued={})",
                    applied.load(Ordering::SeqCst),
                    pool.queued()
                )
            });
        guards.finish();
    });

    let metrics = pool.metrics();
    assert_eq!(metrics.enqueued, TOTAL_EVENTS);
    assert_eq!(metrics.applied, TOTAL_EVENTS);
    assert_eq!(metrics.queued, 0);
    let expected: Vec<u64> = (0..WAVES).collect();
    for worker in 0..WORKERS {
        let seen = lock(&pool.workers[worker as usize].held)
            .clone()
            .unwrap_or_default();
        assert_eq!(seen, expected, "worker {worker} events out of order");
    }
}

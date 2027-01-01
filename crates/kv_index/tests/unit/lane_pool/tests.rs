use std::{
    sync::{
        atomic::{AtomicBool, Ordering},
        Condvar, Mutex, PoisonError,
    },
    time::Duration,
};

use super::{Claimed, Control, LanePool, LanePoolConfig};

mod internal_invariants;
mod wakeup_precheck;

struct Log {
    seen: Vec<u64>,
}

#[test]
fn events_of_a_worker_apply_in_order_under_one_lane_at_a_time() {
    const WORKERS: u32 = 16;
    const EVENTS: u64 = 2_000;
    const LANES: usize = 3;
    let pool: LanePool<Log, u64> = LanePool::new(LanePoolConfig {
        lanes: LANES,
        max_workers: WORKERS as usize,
        depth_cap: 64,
        batch: 8,
        steal_after: 0,
    });
    let produced = AtomicBool::new(false);
    let claims: Vec<AtomicBool> = (0..WORKERS).map(|_| AtomicBool::new(false)).collect();
    std::thread::scope(|scope| {
        for lane in 0..LANES {
            let (pool, produced, claims) = (&pool, &produced, &claims);
            scope.spawn(move || {
                pool.run_lane(
                    lane,
                    &mut (
                        |claimed: Claimed<'_, Log>, event: u64| {
                            let worker = claimed.worker as usize;
                            assert!(
                                !claims[worker].swap(true, Ordering::SeqCst),
                                "two lanes inside worker {worker}"
                            );
                            claimed
                                .state
                                .get_or_insert_with(|| Log { seen: Vec::new() })
                                .seen
                                .push(event);
                            std::thread::yield_now();
                            claims[worker].store(false, Ordering::SeqCst);
                        },
                        || Control::Continue,
                        || {
                            if produced.load(Ordering::SeqCst) && pool.queued() == 0 {
                                return Control::Stop;
                            }
                            // Long enough that progress depends on the producers' wake-ups.
                            pool.park_lane(lane, Duration::from_millis(50));
                            Control::Continue
                        },
                    ),
                );
            });
        }
        let producers: Vec<_> = (0..2u32)
            .map(|half| {
                let pool = &pool;
                scope.spawn(move || {
                    for event in 0..EVENTS {
                        for worker in (half..WORKERS).step_by(2) {
                            let mut pending = event;
                            loop {
                                match pool.enqueue((worker as usize) % LANES, worker, pending) {
                                    Ok(()) => break,
                                    Err(full) => {
                                        pending = full.0;
                                        std::thread::yield_now();
                                    }
                                }
                            }
                        }
                    }
                })
            })
            .collect();
        for producer in producers {
            producer.join().expect("producer");
        }
        produced.store(true, Ordering::SeqCst);
    });
    let metrics = pool.metrics();
    assert_eq!(metrics.enqueued, u64::from(WORKERS) * EVENTS);
    assert_eq!(metrics.applied, u64::from(WORKERS) * EVENTS);
    assert_eq!(metrics.queued, 0);
    assert!(metrics.max_depth <= 64);
    for worker in 0..WORKERS {
        let seen = super::lock(&pool.workers[worker as usize].held)
            .as_ref()
            .map(|log| log.seen.clone())
            .unwrap_or_default();
        assert_eq!(seen, (0..EVENTS).collect::<Vec<_>>(), "worker {worker}");
    }
}

#[test]
fn the_depth_cap_refuses_without_dropping() {
    let pool: LanePool<(), &'static str> = LanePool::new(LanePoolConfig {
        lanes: 1,
        max_workers: 2,
        depth_cap: 2,
        batch: 4,
        steal_after: 0,
    });
    assert!(pool.enqueue(0, 1, "a").is_ok());
    assert!(pool.enqueue(0, 1, "b").is_ok());
    let refused = pool
        .enqueue(0, 1, "c")
        .expect_err("third event is over the cap");
    assert_eq!(refused.0, "c");
    assert_eq!(pool.depth(1), 2);
    assert_eq!(pool.depth(0), 0);
    let metrics = pool.metrics();
    assert_eq!(
        (metrics.enqueued, metrics.rejected, metrics.queued),
        (2, 1, 2)
    );
    assert_eq!(metrics.max_depth, 2);
}

#[test]
fn an_idle_lane_steals_whole_workers_from_a_serving_one() {
    let pool: LanePool<Vec<u32>, u32> = LanePool::new(LanePoolConfig {
        lanes: 2,
        max_workers: 4,
        depth_cap: 16,
        batch: 2,
        steal_after: 0,
    });
    for round in 0..3 {
        for worker in 0..4u32 {
            let home = usize::from(worker >= 2);
            pool.enqueue(1 - home, worker, round * 10 + worker).unwrap();
        }
    }
    let mut order = Vec::new();
    pool.run_lane(
        1,
        &mut (
            |claimed: Claimed<'_, Vec<u32>>, event: u32| {
                claimed.state.get_or_insert_with(Vec::new).push(event);
                order.push((claimed.worker, event));
            },
            || Control::Continue,
            || Control::Stop,
        ),
    );
    assert_eq!(pool.metrics().steals, 0);
    assert_eq!(pool.metrics().applied, 6);
    let lanes_own: Vec<u32> = order.iter().map(|(w, _)| *w).collect();
    assert_eq!(lanes_own, vec![0, 0, 1, 1, 0, 1]);

    #[derive(Default)]
    struct Gate {
        entered: bool,
        lane0_done: bool,
        release: bool,
    }
    struct NotifyDone<'a>(&'a (Mutex<Gate>, Condvar));
    impl Drop for NotifyDone<'_> {
        fn drop(&mut self) {
            let (lock, cvar) = self.0;
            super::lock(lock).lane0_done = true;
            cvar.notify_all();
        }
    }
    struct ReleaseLane0<'a>(&'a (Mutex<Gate>, Condvar));
    impl Drop for ReleaseLane0<'_> {
        fn drop(&mut self) {
            let (lock, cvar) = self.0;
            super::lock(lock).release = true;
            cvar.notify_all();
        }
    }

    let gate = (Mutex::new(Gate::default()), Condvar::new());
    let stolen = Mutex::new(Vec::new());
    std::thread::scope(|scope| {
        let (pool, gate) = (&pool, &gate);
        scope.spawn(move || {
            let _done = NotifyDone(gate);
            pool.run_lane(
                0,
                &mut (
                    |claimed: Claimed<'_, Vec<u32>>, event: u32| {
                        let (lock, cvar) = gate;
                        let mut g = super::lock(lock);
                        if !g.entered {
                            g.entered = true;
                            cvar.notify_all();
                            g = cvar
                                .wait_while(g, |g| !g.release)
                                .unwrap_or_else(PoisonError::into_inner);
                        }
                        drop(g);
                        claimed.state.get_or_insert_with(Vec::new).push(event);
                    },
                    || Control::Continue,
                    || Control::Stop,
                ),
            );
        });
        let _release = ReleaseLane0(gate);
        let entered = {
            let (lock, cvar) = gate;
            let g = cvar
                .wait_while(super::lock(lock), |g| !g.entered && !g.lane0_done)
                .unwrap_or_else(PoisonError::into_inner);
            g.entered
        };
        assert!(entered, "lane 0 exited before entering apply");
        pool.run_lane(
            1,
            &mut (
                |claimed: Claimed<'_, Vec<u32>>, event: u32| {
                    claimed.state.get_or_insert_with(Vec::new).push(event);
                    super::lock(&stolen).push((claimed.worker, event));
                },
                || Control::Continue,
                || Control::Stop,
            ),
        );
        assert!(
            !pool.has_stealable(),
            "stealing the last ready worker must clear the victim's stealable bit"
        );
    });
    let metrics = pool.metrics();
    assert_eq!(metrics.steals, 1, "{metrics:?}");
    assert_eq!(metrics.applied, 12);
    assert_eq!(*super::lock(&stolen), vec![(3, 3), (3, 13), (3, 23)]);
    let worker_two = super::lock(&pool.workers[2].held)
        .clone()
        .unwrap_or_default();
    assert_eq!(worker_two, vec![2, 12, 22]);
}

#[test]
fn a_stalled_lane_is_drained_once_its_backlog_reaches_steal_after() {
    for (steal_after, expect_applied, expect_steals) in [(0usize, 0u64, 0u64), (3, 4, 1)] {
        let pool: LanePool<(), u32> = LanePool::new(LanePoolConfig {
            lanes: 2,
            max_workers: 1,
            depth_cap: 16,
            batch: 8,
            steal_after,
        });
        for event in 0..4u32 {
            pool.enqueue(0, 0, event).unwrap();
        }
        let mut applied = Vec::new();
        let mut turns = 0u32;
        pool.run_lane(
            1,
            &mut (
                |_claimed: Claimed<'_, ()>, event: u32| applied.push(event),
                || Control::Continue,
                || {
                    turns += 1;
                    if turns > 20 {
                        return Control::Stop;
                    }
                    pool.park_lane(1, Duration::from_millis(1));
                    Control::Continue
                },
            ),
        );
        assert_eq!(
            applied.len() as u64,
            expect_applied,
            "steal_after {steal_after}: lane 1 took the stalled lane's backlog"
        );
        if expect_applied > 0 {
            assert_eq!(applied, vec![0, 1, 2, 3], "in order");
        }
        assert_eq!(pool.metrics().steals, expect_steals);
        assert_eq!(pool.metrics().queued, 4 - expect_applied as usize);
    }
}

#[test]
fn a_shallow_backlog_stays_with_its_lane() {
    let pool: LanePool<(), u32> = LanePool::new(LanePoolConfig {
        lanes: 2,
        max_workers: 1,
        depth_cap: 16,
        batch: 8,
        steal_after: 3,
    });
    pool.enqueue(0, 0, 1).unwrap();
    pool.enqueue(0, 0, 2).unwrap();
    let mut turns = 0u32;
    let mut applied = 0u64;
    pool.run_lane(
        1,
        &mut (
            |_claimed: Claimed<'_, ()>, _event: u32| applied += 1,
            || Control::Continue,
            || {
                turns += 1;
                if turns > 5 {
                    return Control::Stop;
                }
                Control::Continue
            },
        ),
    );
    assert_eq!(applied, 0);
    assert_eq!(pool.metrics().steals, 0);
    assert_eq!(pool.depth(0), 2);
}

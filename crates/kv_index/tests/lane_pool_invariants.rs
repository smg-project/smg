//! Public-API invariants of [`LanePool`]: work-stealing across non-zero lanes and multi-word
//! bitmaps, `steal_after` thresholds, stealable hints, queue accounting, and `max_queued`
//! sampling.

use std::sync::{Condvar, Mutex};

use kv_index::{Claimed, Control, LaneHooks, LanePool, LanePoolConfig, PoolMetrics, QueueFull};

#[derive(Default)]
struct GateState {
    entered: bool,
    released: bool,
    exited: bool,
}

struct Gate {
    state: Mutex<GateState>,
    changed: Condvar,
}

struct GateGuard<'a> {
    gate: &'a Gate,
    release: bool,
}

impl Drop for GateGuard<'_> {
    fn drop(&mut self) {
        let mut state = self.gate.state.lock().unwrap_or_else(|e| e.into_inner());
        if self.release {
            state.released = true;
        } else {
            state.exited = true;
        }
        self.gate.changed.notify_all();
    }
}

impl Gate {
    fn new() -> Self {
        Self {
            state: Mutex::new(GateState::default()),
            changed: Condvar::new(),
        }
    }

    fn mark_exit_on_drop(&self) -> GateGuard<'_> {
        GateGuard {
            gate: self,
            release: false,
        }
    }

    fn release_on_drop(&self) -> GateGuard<'_> {
        GateGuard {
            gate: self,
            release: true,
        }
    }

    fn enter_and_wait(&self) {
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        state.entered = true;
        self.changed.notify_all();
        while !state.released {
            state = self.changed.wait(state).unwrap_or_else(|e| e.into_inner());
        }
    }

    fn wait_entered(&self) -> bool {
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        while !state.entered && !state.exited {
            state = self.changed.wait(state).unwrap_or_else(|e| e.into_inner());
        }
        state.entered
    }
}

fn drain_lane<W: Send>(pool: &LanePool<W, u32>, lane: usize) -> Vec<(u32, u32)> {
    run_batches(pool, lane, usize::MAX)
}

fn run_batches<W: Send>(
    pool: &LanePool<W, u32>,
    lane: usize,
    max_batches: usize,
) -> Vec<(u32, u32)> {
    let mut turns = 0usize;
    let mut applied = Vec::new();
    pool.run_lane(
        lane,
        &mut (
            |claimed: Claimed<'_, W>, event: u32| applied.push((claimed.worker, event)),
            || {
                if turns >= max_batches {
                    return Control::Stop;
                }
                turns += 1;
                Control::Continue
            },
            || Control::Stop,
        ),
    );
    applied
}

fn run_lane_pausing_first_apply<W: Send>(
    pool: &LanePool<W, u32>,
    lane: usize,
    gate: &Gate,
    max_batches: Option<usize>,
    mut on_apply: impl FnMut(Claimed<'_, W>, u32),
) {
    let _exit = gate.mark_exit_on_drop();
    let mut signaled = false;
    let mut turns = 0usize;
    pool.run_lane(
        lane,
        &mut (
            |claimed: Claimed<'_, W>, event: u32| {
                if !signaled {
                    signaled = true;
                    gate.enter_and_wait();
                }
                on_apply(claimed, event);
            },
            || {
                if max_batches.is_some_and(|limit| turns >= limit) {
                    return Control::Stop;
                }
                turns += 1;
                Control::Continue
            },
            || Control::Stop,
        ),
    );
}

fn assert_steal_from_serving_lane(lanes: usize, victim: usize, thief: usize) {
    let pool: LanePool<(), u32> = LanePool::new(LanePoolConfig {
        lanes,
        max_workers: 2,
        depth_cap: 8,
        batch: 4,
        steal_after: 0,
    });
    assert!(!pool.has_stealable());
    assert!(pool.enqueue(victim, 0, 10).is_ok());
    assert!(pool.enqueue(victim, 0, 11).is_ok());
    assert!(pool.enqueue(victim, 1, 20).is_ok());
    assert!(pool.enqueue(victim, 1, 21).is_ok());
    assert!(!pool.has_stealable());
    assert_eq!(pool.queued(), 4);

    let gate = Gate::new();
    let mut victim_applied = Vec::new();
    std::thread::scope(|scope| {
        let release = gate.release_on_drop();
        let handle = scope.spawn(|| {
            run_lane_pausing_first_apply(&pool, victim, &gate, None, |claimed, event| {
                victim_applied.push((claimed.worker, event));
            });
        });
        assert!(
            gate.wait_entered(),
            "victim lane {victim} did not enter apply"
        );
        assert!(
            pool.has_stealable(),
            "serving lane {victim} with a queued worker must be marked stealable"
        );

        let stolen = drain_lane(&pool, thief);
        assert_eq!(stolen, vec![(1, 20), (1, 21)]);
        assert_eq!(pool.metrics().steals, 1);
        assert!(
            !pool.has_stealable(),
            "taking the last ready worker from lane {victim} must clear its stealable hint"
        );

        drop(release);
        assert!(handle.join().is_ok(), "victim lane {victim} panicked");
    });

    assert_eq!(victim_applied, vec![(0, 10), (0, 11)]);
    assert_eq!(pool.queued(), 0);
    assert!(!pool.has_stealable());
    let metrics = pool.metrics();
    assert_eq!(metrics.enqueued, 4);
    assert_eq!(metrics.applied, 4);
    assert_eq!(metrics.steals, 1);
}

#[test]
fn events_enqueued_while_worker_is_running_are_rescheduled_without_loss() {
    struct CollectingHooks<'a> {
        gate: &'a Gate,
        signaled: bool,
        applied: Vec<u32>,
    }

    impl LaneHooks<(), u32> for CollectingHooks<'_> {
        fn apply(&mut self, _claimed: Claimed<'_, ()>, event: u32) {
            if !self.signaled {
                self.signaled = true;
                self.gate.enter_and_wait();
            }
            self.applied.push(event);
        }

        fn wait(&mut self) -> Control {
            Control::Stop
        }
    }

    let pool: LanePool<(), u32> = LanePool::new(LanePoolConfig {
        lanes: 1,
        max_workers: 1,
        depth_cap: 4,
        batch: 1,
        steal_after: 0,
    });
    pool.enqueue(0, 0, 1).unwrap();

    let gate = Gate::new();
    let applied = std::thread::scope(|scope| {
        let release = gate.release_on_drop();
        let handle = scope.spawn(|| {
            let _exit = gate.mark_exit_on_drop();
            let mut hooks = CollectingHooks {
                gate: &gate,
                signaled: false,
                applied: Vec::new(),
            };
            pool.run_lane(0, &mut hooks);
            hooks.applied
        });
        assert!(gate.wait_entered());

        // Enqueue after the single-event batch popped event 1 so completion must re-schedule.
        pool.enqueue(0, 0, 2).unwrap();
        pool.enqueue(0, 0, 3).unwrap();
        assert_eq!(pool.depth(0), 2);
        assert_eq!(pool.queued(), 3);

        drop(release);
        handle.join().expect("lane 0 panicked")
    });

    assert_eq!(applied, vec![1, 2, 3]);
    assert_eq!(pool.queued(), 0);
    assert_eq!(pool.depth(0), 0);
    assert_eq!(pool.metrics().applied, 3);
}

#[test]
fn idle_lane_steals_from_busy_nonzero_lane_and_preserves_peer_hints() {
    assert_steal_from_serving_lane(2, 1, 0);

    // Start lane 1 first so lane 0 sets and clears its bit while lane 1's bit is already set.
    let pool: LanePool<(), u32> = LanePool::new(LanePoolConfig {
        lanes: 3,
        max_workers: 4,
        depth_cap: 8,
        batch: 4,
        steal_after: 0,
    });
    pool.enqueue(0, 0, 1).unwrap();
    pool.enqueue(0, 1, 2).unwrap();
    pool.enqueue(1, 2, 3).unwrap();
    pool.enqueue(1, 3, 4).unwrap();

    let gate0 = Gate::new();
    let gate1 = Gate::new();
    std::thread::scope(|scope| {
        let release0 = gate0.release_on_drop();
        let release1 = gate1.release_on_drop();
        let handle1 = scope.spawn(|| {
            run_lane_pausing_first_apply(&pool, 1, &gate1, None, |_, _| {});
        });
        assert!(gate1.wait_entered());
        let handle0 = scope.spawn(|| {
            run_lane_pausing_first_apply(&pool, 0, &gate0, Some(2), |_, _| {});
        });
        assert!(gate0.wait_entered());
        assert!(pool.has_stealable());

        drop(release0);
        handle0.join().expect("lane 0 panicked");
        assert!(
            pool.has_stealable(),
            "draining lane 0 must leave lane 1's stealable bit set"
        );

        let stolen = drain_lane(&pool, 2);
        assert_eq!(stolen, vec![(3, 4)]);
        assert_eq!(pool.metrics().steals, 1);
        assert!(!pool.has_stealable());

        drop(release1);
        handle1.join().expect("lane 1 panicked");
    });

    assert_eq!(pool.queued(), 0);
    assert_eq!(pool.metrics().applied, 4);
    assert!(!pool.has_stealable());
}

#[test]
fn claimed_worker_state_moves_across_steal_and_resets_when_taken() {
    let pool: LanePool<Vec<u32>, u32> = LanePool::new(LanePoolConfig {
        lanes: 2,
        max_workers: 2,
        depth_cap: 8,
        batch: 1,
        steal_after: 0,
    });
    pool.enqueue(1, 0, 1).unwrap();
    pool.enqueue(1, 0, 2).unwrap();
    pool.enqueue(1, 1, 10).unwrap();
    pool.enqueue(1, 1, 20).unwrap();

    // Run one event on each worker so worker 1 has initialized state and sits behind worker 0.
    let mut turns = 0usize;
    pool.run_lane(
        1,
        &mut (
            |claimed: Claimed<'_, Vec<u32>>, event: u32| {
                claimed.state.get_or_insert_with(Vec::new).push(event);
            },
            || {
                if turns >= 2 {
                    return Control::Stop;
                }
                turns += 1;
                Control::Continue
            },
            || Control::Stop,
        ),
    );

    let gate = Gate::new();
    let taken_state = std::thread::scope(|scope| {
        let release = gate.release_on_drop();
        let handle = scope.spawn(|| {
            run_lane_pausing_first_apply(&pool, 1, &gate, None, |claimed, event| {
                claimed.state.get_or_insert_with(Vec::new).push(event);
            });
        });
        assert!(gate.wait_entered());

        let mut extracted = None;
        pool.run_lane(
            0,
            &mut (
                |claimed: Claimed<'_, Vec<u32>>, event: u32| {
                    assert_eq!(claimed.worker, 1);
                    let mut state = claimed
                        .state
                        .take()
                        .expect("worker 1 state must follow steal");
                    state.push(event);
                    extracted = Some(state);
                },
                || Control::Continue,
                || Control::Stop,
            ),
        );

        drop(release);
        handle.join().expect("lane 1 panicked");
        extracted
    });

    assert_eq!(taken_state, Some(vec![10, 20]));
    assert_eq!(pool.metrics().steals, 1);

    pool.enqueue(0, 1, 30).unwrap();
    let mut saw_none = false;
    pool.run_lane(
        0,
        &mut (
            |claimed: Claimed<'_, Vec<u32>>, event: u32| {
                assert_eq!(claimed.worker, 1);
                assert_eq!(event, 30);
                saw_none = claimed.state.is_none();
            },
            || Control::Continue,
            || Control::Stop,
        ),
    );
    assert!(saw_none, "state taken in a prior apply must stay None");
}

#[test]
fn stealing_crosses_64_and_128_lane_bitmap_word_boundaries() {
    assert_steal_from_serving_lane(66, 65, 1);
    assert_steal_from_serving_lane(66, 1, 65);
    assert_steal_from_serving_lane(129, 64, 0);
    assert_steal_from_serving_lane(129, 128, 1);
}

#[test]
fn steal_after_respects_exact_threshold_and_reaches_nonzero_stalled_lanes() {
    let pool: LanePool<(), u32> = LanePool::new(LanePoolConfig {
        lanes: 3,
        max_workers: 1,
        depth_cap: 16,
        batch: 8,
        steal_after: 3,
    });
    pool.enqueue(2, 0, 10).unwrap();
    pool.enqueue(2, 0, 20).unwrap();

    assert!(drain_lane(&pool, 0).is_empty());
    assert_eq!(pool.metrics().steals, 0);
    assert_eq!(pool.depth(0), 2);
    assert_eq!(pool.queued(), 2);
    assert!(!pool.has_stealable());

    // Exact `steal_after` depth on stalled lane 2 must be stolen by lane 0.
    pool.enqueue(2, 0, 30).unwrap();
    let applied = drain_lane(&pool, 0);
    assert_eq!(applied, vec![(0, 10), (0, 20), (0, 30)]);
    assert_eq!(pool.metrics().steals, 1);
    assert_eq!(pool.metrics().applied, 3);
    assert_eq!(pool.queued(), 0);
    assert_eq!(pool.depth(0), 0);

    let disabled: LanePool<(), u32> = LanePool::new(LanePoolConfig {
        lanes: 3,
        max_workers: 1,
        depth_cap: 16,
        batch: 8,
        steal_after: 0,
    });
    for event in 0..4 {
        disabled.enqueue(2, 0, event).unwrap();
    }
    assert!(drain_lane(&disabled, 0).is_empty());
    assert_eq!(disabled.metrics().steals, 0);
    assert_eq!(disabled.depth(0), 4);
}

#[test]
fn has_stealable_tracks_live_enqueues_and_partial_steals() {
    let live: LanePool<(), u32> = LanePool::new(LanePoolConfig {
        lanes: 2,
        max_workers: 2,
        depth_cap: 8,
        batch: 2,
        steal_after: 2,
    });
    assert!(!live.has_stealable());
    live.enqueue(0, 0, 1).unwrap();

    let gate = Gate::new();
    std::thread::scope(|scope| {
        let release = gate.release_on_drop();
        let handle = scope.spawn(|| {
            run_lane_pausing_first_apply(&live, 0, &gate, None, |_, _| {});
        });
        assert!(gate.wait_entered());
        assert!(!live.has_stealable());

        live.enqueue(0, 1, 2).unwrap();
        assert!(live.has_stealable());

        assert_eq!(run_batches(&live, 1, 1), vec![(1, 2)]);
        assert!(!live.has_stealable());

        drop(release);
        handle.join().expect("lane 0 panicked");
    });
    assert!(!live.has_stealable());
    assert_eq!(live.metrics().steals, 1);
    assert_eq!(live.metrics().applied, 2);
    assert_eq!(live.queued(), 0);

    let pair: LanePool<(), u32> = LanePool::new(LanePoolConfig {
        lanes: 2,
        max_workers: 3,
        depth_cap: 8,
        batch: 4,
        steal_after: 0,
    });
    pair.enqueue(0, 0, 10).unwrap();
    pair.enqueue(0, 1, 20).unwrap();
    pair.enqueue(0, 2, 30).unwrap();

    let gate = Gate::new();
    std::thread::scope(|scope| {
        let release = gate.release_on_drop();
        let handle = scope.spawn(|| {
            run_lane_pausing_first_apply(&pair, 0, &gate, None, |_, _| {});
        });
        assert!(gate.wait_entered());
        assert!(pair.has_stealable());

        assert_eq!(run_batches(&pair, 1, 1), vec![(1, 20)]);
        assert!(
            pair.has_stealable(),
            "lane 0 still has worker 2 queued after one steal"
        );
        assert_eq!(run_batches(&pair, 1, 1), vec![(2, 30)]);
        assert!(!pair.has_stealable());

        drop(release);
        handle.join().expect("lane 0 panicked");
    });
    assert_eq!(pair.metrics().steals, 2);
    assert_eq!(pair.metrics().applied, 3);
    assert_eq!(pair.queued(), 0);
    assert!(!pair.has_stealable());

    let stopped: LanePool<(), u32> = LanePool::new(LanePoolConfig {
        lanes: 2,
        max_workers: 2,
        depth_cap: 8,
        batch: 1,
        steal_after: 0,
    });
    stopped.enqueue(0, 0, 1).unwrap();
    stopped.enqueue(0, 0, 2).unwrap();
    stopped.enqueue(0, 1, 3).unwrap();
    assert_eq!(run_batches(&stopped, 0, 1), vec![(0, 1)]);
    assert!(!stopped.has_stealable());
    assert!(drain_lane(&stopped, 1).is_empty());
    assert_eq!(stopped.metrics().steals, 0);
    assert_eq!(stopped.queued(), 2);
}

#[test]
fn queued_depth_and_metrics_track_enqueues_refusals_and_partial_drains() {
    let config = LanePoolConfig {
        lanes: 2,
        max_workers: 4,
        depth_cap: 3,
        batch: 2,
        steal_after: 0,
    };
    let pool: LanePool<(), u32> = LanePool::new(config);
    assert_eq!(*pool.config(), config);
    assert_eq!(pool.queued(), 0);
    assert_eq!(pool.metrics(), PoolMetrics::default());

    pool.enqueue(0, 0, 1).unwrap();
    pool.enqueue(0, 0, 2).unwrap();
    pool.enqueue(1, 1, 10).unwrap();
    pool.enqueue(1, 1, 20).unwrap();
    pool.enqueue(1, 1, 30).unwrap();
    let QueueFull(rejected_event) = pool
        .enqueue(1, 1, 40)
        .expect_err("fourth event exceeds depth_cap");
    assert_eq!(rejected_event, 40);

    assert_eq!(pool.queued(), 5);
    assert_eq!(pool.depth(0), 2);
    assert_eq!(pool.depth(1), 3);
    assert_eq!(pool.depth(2), 0);
    let before_drain = pool.metrics();
    assert_eq!(
        (
            before_drain.enqueued,
            before_drain.applied,
            before_drain.rejected,
            before_drain.steals,
            before_drain.queued,
            before_drain.max_depth,
        ),
        (5, 0, 1, 0, 5, 3)
    );

    assert_eq!(drain_lane(&pool, 0), vec![(0, 1), (0, 2)]);
    assert_eq!(pool.queued(), 3);
    assert_eq!(pool.depth(0), 0);
    assert_eq!(pool.depth(1), 3);
    let after_lane0 = pool.metrics();
    assert_eq!(
        (after_lane0.applied, after_lane0.queued, after_lane0.steals),
        (2, 3, 0)
    );

    assert_eq!(drain_lane(&pool, 1), vec![(1, 10), (1, 20), (1, 30)]);
    assert_eq!(pool.queued(), 0);
    assert_eq!(pool.depth(1), 0);
    let after_all = pool.metrics();
    assert_eq!(
        (
            after_all.enqueued,
            after_all.applied,
            after_all.rejected,
            after_all.queued,
            after_all.max_depth,
        ),
        (5, 5, 1, 0, 3)
    );
}

#[test]
fn max_queued_samples_only_at_256_event_boundaries() {
    let config = LanePoolConfig {
        lanes: 1,
        max_workers: 1,
        depth_cap: 512,
        batch: 2,
        steal_after: 0,
    };

    let pool: LanePool<(), u32> = LanePool::new(config);
    for event in 0..300 {
        pool.enqueue(0, 0, event).unwrap();
    }

    assert_eq!(run_batches(&pool, 0, 1).len(), 2);
    assert_eq!(pool.queued(), 298);
    assert_eq!(pool.metrics().max_queued, 0);

    assert_eq!(run_batches(&pool, 0, 1).len(), 2);
    assert_eq!(pool.queued(), 296);
    assert_eq!(pool.metrics().max_queued, 0);

    assert_eq!(run_batches(&pool, 0, 125).len(), 250);
    assert_eq!(pool.metrics().applied, 254);
    assert_eq!(pool.queued(), 46);
    assert_eq!(pool.metrics().max_queued, 0);

    assert_eq!(run_batches(&pool, 0, 1).len(), 2);
    assert_eq!(pool.metrics().applied, 256);
    assert_eq!(pool.queued(), 44);
    assert_eq!(pool.metrics().max_queued, 44);

    for event in 300..520 {
        pool.enqueue(0, 0, event).unwrap();
    }
    assert_eq!(run_batches(&pool, 0, 128).len(), 256);
    assert_eq!(pool.metrics().applied, 512);
    assert_eq!(pool.queued(), 8);
    assert_eq!(pool.metrics().max_queued, 44);
    assert_eq!(pool.metrics().max_depth, 300);

    // Drain cleanly to 256 so `max_queued` stays 0, then verify non-crossing batches past 256
    // do not sample and crossing 512 does.
    let second: LanePool<(), u32> = LanePool::new(config);
    for event in 0..256 {
        second.enqueue(0, 0, event).unwrap();
    }
    assert_eq!(drain_lane(&second, 0).len(), 256);
    assert_eq!(second.metrics().max_queued, 0);

    for event in 0..50 {
        second.enqueue(0, 0, event).unwrap();
    }
    assert_eq!(run_batches(&second, 0, 1).len(), 2);
    assert_eq!(second.metrics().applied, 258);
    assert_eq!(second.queued(), 48);
    assert_eq!(second.metrics().max_queued, 0);

    for event in 0..260 {
        second.enqueue(0, 0, event).unwrap();
    }
    assert_eq!(run_batches(&second, 0, 127).len(), 254);
    assert_eq!(second.metrics().applied, 512);
    assert_eq!(second.queued(), 54);
    assert_eq!(second.metrics().max_queued, 54);

    let multi: LanePool<(), u32> = LanePool::new(LanePoolConfig {
        lanes: 2,
        max_workers: 2,
        depth_cap: 512,
        batch: 3,
        steal_after: 0,
    });
    for event in 0..260 {
        multi.enqueue(1, 0, event).unwrap();
    }
    for event in 0..3 {
        multi.enqueue(0, 1, event).unwrap();
    }
    assert_eq!(run_batches(&multi, 1, 85).len(), 255);
    assert_eq!(multi.metrics().applied, 255);
    assert_eq!(multi.queued(), 8);
    assert_eq!(multi.metrics().max_queued, 0);

    assert_eq!(run_batches(&multi, 1, 1).len(), 3);
    assert_eq!(multi.metrics().applied, 258);
    assert_eq!(multi.queued(), 5);
    assert_eq!(multi.metrics().max_queued, 5);
}

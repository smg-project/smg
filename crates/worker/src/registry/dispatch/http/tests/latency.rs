//! `cargo test --locked --release -p smg-worker --features runtime --lib --
//! http_dispatch_latency_controls --ignored --nocapture --test-threads=1`
//! Local diagnostics only. Paced CPU includes timer calls; active latency excludes sleeps.
//! No clock calls in the lock comparison's critical sections: profiling is a separate arm.

use std::{
    hint::black_box,
    sync::{Arc, LazyLock},
    thread,
    time::{Duration, Instant},
};

use parking_lot::MutexGuard;
use serde::Serialize;
use serde_json::{json, Value};

use super::super::{DispatchState, HttpDispatchGate, HttpDispatchPermit, HttpDrainState};
use crate::test_support::TimedBarrier;

const OPS: [&str; 7] = [
    "reserve",
    "fork_upload",
    "first_poll",
    "fork_relay",
    "drop_upload",
    "drop_relay",
    "drop_edge",
];
const RATE: usize = 3200;
const REPEATS: usize = 3;

#[expect(
    unsafe_code,
    reason = "read this thread's CPU usage with the platform clock"
)]
fn cpu_ns() -> u64 {
    let mut ts = libc::timespec {
        tv_sec: 0,
        tv_nsec: 0,
    };
    // SAFETY: ts is writable and correctly aligned for clock_gettime.
    let result = unsafe { libc::clock_gettime(libc::CLOCK_THREAD_CPUTIME_ID, &mut ts) };
    assert_eq!(result, 0);
    ts.tv_sec as u64 * 1_000_000_000 + ts.tv_nsec as u64
}

trait Dispatch {
    type Owner;
    fn begin(&mut self, gate: &Arc<HttpDispatchGate>) -> (Self::Owner, Self::Owner);
    fn relay(&mut self, edge: &Self::Owner) -> Self::Owner;
    fn release(&mut self, owner: Self::Owner, index: usize);
}

struct Native;

impl Dispatch for Native {
    type Owner = HttpDispatchPermit;
    fn begin(&mut self, gate: &Arc<HttpDispatchGate>) -> (Self::Owner, Self::Owner) {
        let handoff = Arc::clone(gate).try_reserve().unwrap();
        let upload = handoff.fork_upload();
        (upload, handoff.first_polled())
    }
    fn relay(&mut self, edge: &Self::Owner) -> Self::Owner {
        edge.fork()
    }
    fn release(&mut self, owner: Self::Owner, _: usize) {
        drop(owner);
    }
}

// Same DispatchState transitions and Arc lifetimes in each experimental arm.
// These model successful attempts only; no alternate serving implementation.
const DEFAULT: u8 = 0;
const FAIR: u8 = 1;
const PRECLAIM: u8 = 2;
const PROFILE: u8 = 3;
type Timings = [Vec<[u64; 3]>; OPS.len()];
struct Probe<'a, const MODE: u8>(&'a mut Timings);

impl<const MODE: u8> Probe<'_, MODE> {
    #[inline(always)]
    fn update(
        &mut self,
        gate: &HttpDispatchGate,
        index: usize,
        change: impl FnOnce(&mut DispatchState),
    ) {
        if MODE == PROFILE {
            let start = Instant::now();
            let mut state = gate.inner.lock();
            let acquired = Instant::now();
            change(&mut state);
            let changed = Instant::now();
            drop(state);
            let end = Instant::now();
            self.0[index].push(
                [acquired - start, changed - acquired, end - changed].map(|d| d.as_nanos() as u64),
            );
        } else {
            let mut state = gate.inner.lock();
            change(&mut state);
            if MODE == FAIR {
                MutexGuard::unlock_fair(state);
            }
        }
    }
}

impl<const MODE: u8> Dispatch for Probe<'_, MODE> {
    type Owner = Arc<HttpDispatchGate>;
    fn begin(&mut self, gate: &Self::Owner) -> (Self::Owner, Self::Owner) {
        let edge = Arc::clone(gate);
        self.update(&edge, 0, |s| {
            assert!(s.reserve());
            if MODE == PRECLAIM {
                // Account for both known branches up front. The first poll and
                // each independent owner's release still have their own lock.
                s.add_owner();
                s.add_owner();
            }
        });
        if MODE != PRECLAIM {
            self.update(&edge, 1, DispatchState::add_owner);
        }
        let upload = Arc::clone(&edge);
        self.update(&edge, 2, DispatchState::finish_handoff);
        (upload, edge)
    }
    fn relay(&mut self, edge: &Self::Owner) -> Self::Owner {
        if MODE != PRECLAIM {
            self.update(edge, 3, DispatchState::add_owner);
        }
        Arc::clone(edge)
    }
    fn release(&mut self, owner: Self::Owner, index: usize) {
        self.update(&owner, index, DispatchState::release_owner);
    }
}

// Absolute deadlines keep a late reader from shifting the entire offered schedule.
// Exclude sleep and wakeup overshoot from active latency, but report start lag.
fn wait(until: Instant) -> Instant {
    let delay = until.saturating_duration_since(Instant::now());
    if !delay.is_zero() {
        thread::sleep(delay);
    }
    Instant::now()
}

fn request<D: Dispatch>(
    dispatch: &mut D,
    gate: &Arc<HttpDispatchGate>,
    due: Option<Instant>,
    turn: usize,
) -> Sample {
    let start = due.map_or_else(Instant::now, wait);
    let mut waiting = Duration::ZERO;
    let mut previous_us = 0;
    let mut at = |us: u64| {
        if due.is_some() {
            // Only arrival times are absolute. A late wake must not collapse
            // subsequent upload, header and body events into a tight loop.
            let gap = Duration::from_micros(us - previous_us);
            previous_us = us;
            let before = Instant::now();
            thread::sleep(gap);
            waiting += before.elapsed();
        }
    };
    let (upload, edge) = dispatch.begin(black_box(gate));
    let mut upload = Some(upload);
    if turn % 4 != 0 {
        at(120);
        dispatch.release(upload.take().unwrap(), 4);
    }
    at(450);
    let relay = dispatch.relay(&edge);
    let (first, last) = if turn % 2 == 0 {
        ((relay, 5), (edge, 6))
    } else {
        ((edge, 6), (relay, 5))
    };
    at(750);
    dispatch.release(first.0, first.1);
    at(900);
    dispatch.release(last.0, last.1);
    if let Some(upload) = upload {
        at(1150);
        dispatch.release(upload, 4);
    }
    Sample {
        active_ns: (start.elapsed() - waiting).as_nanos() as u64,
        start_lag_ns: (start - due.unwrap_or(start)).as_nanos() as u64,
        wake_lag_ns: waiting
            .saturating_sub(Duration::from_micros(previous_us))
            .as_nanos() as u64,
    }
}

struct Sample {
    active_ns: u64,
    start_lag_ns: u64,
    // Sum of sleep overshoots between events, separate from arrival lateness.
    wake_lag_ns: u64,
}

#[derive(Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
enum Arm {
    Native,
    Default,
    Fair,
    Preclaim,
    Profile,
}

#[derive(Clone, Copy)]
struct Cell {
    threads: usize,
    paced: bool,
    shared: bool,
    repeat: usize,
    arm: Arm,
}

struct Reader {
    start: Instant,
    end: Instant,
    cpu: u64,
    samples: Vec<Sample>,
    locks: Timings,
}

impl Cell {
    fn reader(
        &self,
        gate: &Arc<HttpDispatchGate>,
        reader: usize,
        barrier: &TimedBarrier,
        origin: &LazyLock<Instant>,
    ) -> Reader {
        let count = if self.paced {
            1024 / self.threads
        } else {
            1024
        };
        let mut samples = Vec::with_capacity(count);
        let mut locks: Timings = std::array::from_fn(|_| {
            Vec::with_capacity(if self.arm == Arm::Profile {
                count.max(64)
            } else {
                0
            })
        });
        let run = |locks: &mut Timings, due, turn| match self.arm {
            Arm::Native => request(&mut Native, gate, due, turn),
            Arm::Default => request(&mut Probe::<DEFAULT>(locks), gate, due, turn),
            Arm::Fair => request(&mut Probe::<FAIR>(locks), gate, due, turn),
            Arm::Preclaim => request(&mut Probe::<PRECLAIM>(locks), gate, due, turn),
            Arm::Profile => request(&mut Probe::<PROFILE>(locks), gate, due, turn),
        };
        barrier.wait();
        for turn in 0..64 {
            black_box(run(&mut locks, None, turn + reader));
        }
        for timings in &mut locks {
            timings.clear();
        }
        black_box(cpu_ns());
        barrier.wait();
        let start = if self.paced { **origin } else { Instant::now() };
        let cpu = cpu_ns();
        for turn in 0..count {
            let due = self.paced.then(|| {
                start
                    + Duration::from_nanos(
                        ((turn * self.threads + reader) * (1_000_000_000 / RATE)) as u64,
                    )
            });
            samples.push(run(&mut locks, due, turn + reader));
        }
        Reader {
            start,
            end: Instant::now(),
            cpu: cpu_ns() - cpu,
            samples,
            locks,
        }
    }

    fn run(self) -> Value {
        let gates: Vec<_> = (0..if self.shared { 1 } else { self.threads })
            .map(|i| HttpDispatchGate::new(i as u64 + 1))
            .collect();
        let barrier = TimedBarrier::new(self.threads);
        let origin: LazyLock<Instant> = LazyLock::new(|| Instant::now() + Duration::from_millis(2));
        let results = thread::scope(|scope| {
            let readers: Vec<_> = (0..self.threads)
                .map(|i| {
                    let (gate, barrier, origin) = (&gates[i % gates.len()], &barrier, &origin);
                    scope.spawn(move || self.reader(gate, i, barrier, origin))
                })
                .collect();
            readers
                .into_iter()
                .map(|r| r.join().unwrap())
                .collect::<Vec<_>>()
        });
        for gate in &gates {
            gate.fence();
            assert_eq!(gate.state(), HttpDrainState::Drained);
            assert_eq!(Arc::strong_count(gate), 1);
        }
        let start = results.iter().map(|r| r.start).min().unwrap();
        let elapsed = results.iter().map(|r| r.end).max().unwrap() - start;
        let cpu: u64 = results.iter().map(|r| r.cpu).sum();
        let count: usize = results.iter().map(|r| r.samples.len()).sum();
        let mut row = json!({
            "arm": self.arm, "threads": self.threads, "shared": self.shared, "paced": self.paced,
            "offered_per_sec": self.paced.then_some(RATE),
            "arrival_interval_ns": self.paced.then_some(1_000_000_000 / RATE),
            "repeat": self.repeat, "attempts": count, "elapsed_ns": elapsed.as_nanos(),
            "ops_per_sec": count as f64 / elapsed.as_secs_f64(), "cpu_ns_per_attempt": cpu as f64 / count as f64,
            "active_ns": summary(results.iter().flat_map(|r| r.samples.iter().map(|s| s.active_ns))),
            "start_lag_ns": summary(results.iter().flat_map(|r| r.samples.iter().map(|s| s.start_lag_ns))),
        });
        if self.paced {
            row["wake_lag_ns"] = summary(
                results
                    .iter()
                    .flat_map(|r| r.samples.iter().map(|s| s.wake_lag_ns)),
            );
            let late = results
                .iter()
                .flat_map(|r| &r.samples)
                .filter(|s| s.start_lag_ns >= (1_000_000_000 / RATE) as u64)
                .count();
            row["starts_late_by_interval"] = json!(late);
        }
        if self.arm == Arm::Profile {
            for (i, name) in OPS.iter().enumerate() {
                assert!(results.iter().all(|r| r.locks[i].len() == r.samples.len()));
                for (j, phase) in ["wait", "held", "unlock"].iter().enumerate() {
                    row["locks_ns"][*name][*phase] = summary(
                        results
                            .iter()
                            .flat_map(|r| r.locks[i].iter().map(move |s| s[j])),
                    );
                }
            }
        }
        row
    }
}

fn summary(values: impl Iterator<Item = u64>) -> Value {
    let mut sorted: Vec<_> = values.collect();
    sorted.sort_unstable();
    let percentile = |p: usize| sorted[(p * sorted.len()).div_ceil(100) - 1];
    json!({"p50": percentile(50), "p99": percentile(99), "max": sorted.last(),
        "sum": sorted.iter().sum::<u64>(), "over_10us": sorted.iter().filter(|&&v| v > 10_000).count()})
}

#[test]
#[ignore = "local timing experiment, not a CI budget"]
#[expect(
    clippy::print_stderr,
    reason = "emit one record per completed timing cell"
)]
fn http_dispatch_latency_controls() {
    for (threads, paced, shared) in [
        (1, false, true),
        (8, false, true),
        (32, false, true),
        (32, false, false),
        (8, true, true),
        (32, true, true),
        (32, true, false),
    ] {
        let mut arms = [
            Arm::Native,
            Arm::Default,
            Arm::Fair,
            Arm::Preclaim,
            Arm::Profile,
        ];
        for repeat in 1..=REPEATS {
            for arm in arms {
                let cell = Cell {
                    threads,
                    paced,
                    shared,
                    repeat,
                    arm,
                };
                eprintln!("LATENCY {}", cell.run());
            }
            arms.rotate_left(2);
        }
    }
}

//! Read-scaling benchmark from 1 to `--threads` (default 64) for three gateway read calls:
//! `find_matches` on a 1-shard, 1,024-slot event index (20 workers holding an 88-block chain)
//! and `match_and_insert_with` hits on warmed token and string trees (workload copied from
//! `match_insert`; no check holds the two files equal). Measures warmed-hit routing calls only,
//! not cold misses, event-index stores, or evictions.
//!
//! Each thread counts in a local so the bench shares no memory a read writes. The ladder runs
//! twice, up and then down with rows reversed, and divides both runs by the row's higher
//! 1-thread reading so a slowed 1-thread point cannot inflate % linear. On a quiet machine a
//! wide gap on a scaling row indicates interference; a contending row can still read two states
//! at low thread counts.
//!
//! Give the process one CPU of an idle core per thread (`taskset -c`): SMT siblings or
//! scheduler sharing read as false scaling loss. Because the workspace denies unsafe code,
//! `pin` invokes `taskset` on `/proc/thread-self`.
//!
//! `RESULT metric=reads_scale` reports the lowest top-thread mean % linear across the three
//! rows and the gap (`spread`) between its two runs. `--lock` serializes reads behind one mutex
//! to verify lost scaling is reported. Without `--bench`, as under
//! `cargo test -p kv-index --bench reads`, smoke mode runs 64 reads per thread per point with
//! no warm-up and no `RESULT`: a check that the rows run, not a measure. Spawn errors,
//! pre-gate aborts, reader panics, non-positive/non-finite intervals, and zero-read points
//! exit non-zero without printing `RESULT`.
#![expect(
    clippy::expect_used,
    reason = "a bench: a set-up step or a poisoned --lock mutex ends the run; no request runs it"
)]
#![expect(
    clippy::print_stdout,
    reason = "a bench: its rows and its result are its standard output"
)]
#![expect(
    clippy::print_stderr,
    reason = "a bench: failure diagnostics are written to standard error"
)]

use std::{
    collections::HashMap,
    fs,
    hint::black_box,
    iter,
    process::{Command, ExitCode},
    sync::{
        atomic::{AtomicBool, Ordering},
        Condvar, Mutex, PoisonError,
    },
    thread,
    time::{Duration, Instant},
};

use clap::Parser;
use kv_index::{
    compute_content_hash, request_prefix_hashes, ChainBlockMap, ContentHash, ShardedChainIndex,
    StoredBlock, TokenTree, Tree,
};

// Copied from `match_insert` (`TENANTS`..`TURN_CHARS`, `tenant`, `mix`, prompt builders):
// keep in sync or the tree rows stop measuring its hit workload.
const TENANTS: usize = 64;
const SYSTEM_TOKENS: usize = 512;
const TURN_TOKENS: usize = 64;
const SYSTEM_CHARS: usize = 2048;
const TURN_CHARS: usize = 256;

const SMOKE_READS: usize = 64;
const ROWS: [&str; 3] = [
    "find_matches/88_blocks/20_holders",
    "token_tree/match_and_insert/hit",
    "string_tree/match_and_insert/hit",
];

#[derive(Parser, Debug)]
#[command(about = "Reads a second from 1 to 64 threads on the event index and both trees")]
struct Args {
    /// The highest thread count, one or more; the CPUs the process may run on cap it.
    #[arg(
        long,
        default_value = "64",
        value_parser = clap::builder::RangedU64ValueParser::<usize>::new().range(1..)
    )]
    threads: usize,
    /// Milliseconds every point counts reads for under `--bench`, one or more, after a warm-up a
    /// quarter as long.
    #[arg(long, default_value = "1000", value_parser = clap::value_parser!(u64).range(1..))]
    millis: u64,
    /// Take one mutex around every read: the bench's check that it reports lost scaling.
    #[arg(long)]
    lock: bool,
    /// Passed by `cargo bench`; without it each thread runs a fixed smoke count per point.
    #[arg(long, hide = true)]
    bench: bool,
}

fn tenant(i: usize) -> String {
    format!("http://worker-{i:03}.inference.svc.cluster.local:8000")
}

fn mix(seed: u64) -> u64 {
    // splitmix64 step: deterministic, well-spread prompt keys.
    let mut z = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

fn token_prompt(turn: u64) -> Vec<u32> {
    let mut tokens: Vec<u32> = (0..SYSTEM_TOKENS as u64)
        .map(|i| (mix(i) % 150_000) as u32)
        .collect();
    tokens.extend((0..TURN_TOKENS as u64).map(|i| (mix(turn << 20 | i) % 150_000) as u32));
    tokens
}

fn text_prompt(turn: u64) -> String {
    const WORDS: [&str; 16] = [
        "the", "model", "answers", "with", "care", "and", "cites", "sources", "when", "asked",
        "about", "numbers", "dates", "names", "or", "places",
    ];
    let mut text = String::with_capacity(SYSTEM_CHARS + TURN_CHARS + 16);
    let mut i = 0u64;
    while text.len() < SYSTEM_CHARS {
        text.push_str(WORDS[(mix(i) % 16) as usize]);
        text.push(' ');
        i += 1;
    }
    text.push_str("\nUser: ");
    let mut j = 0u64;
    while text.len() < SYSTEM_CHARS + TURN_CHARS {
        text.push_str(WORDS[(mix(turn << 20 | j) % 16) as usize]);
        text.push(' ');
        j += 1;
    }
    text
}

fn shared_chain() -> (ShardedChainIndex, Vec<ContentHash>) {
    let index = ShardedChainIndex::new(1, 1024);
    let request: Vec<ContentHash> = (0..88u32)
        .map(|p| compute_content_hash(&[1, 0, p]))
        .collect();
    let blocks: Vec<StoredBlock> = request
        .iter()
        .zip(request_prefix_hashes(&request))
        .map(|(&content_hash, seq_hash)| StoredBlock {
            seq_hash,
            content_hash,
        })
        .collect();
    for w in 0..20 {
        let worker = index.intern_worker(&tenant(w)).expect("worker id");
        let mut map = ChainBlockMap::default();
        index
            .apply_stored(worker, &blocks, None, &mut map)
            .expect("store");
    }
    let scores = index.find_matches(&request, false).scores;
    assert!(scores.len() == 20 && scores.values().all(|&score| score == 88));
    (index, request)
}

fn allowed_cpus() -> Vec<usize> {
    let status = fs::read_to_string("/proc/self/status").unwrap_or_default();
    let list = status
        .lines()
        .find_map(|line| line.strip_prefix("Cpus_allowed_list:"))
        .unwrap_or_default();
    list.trim()
        .split(',')
        .filter_map(|part| {
            let (first, last) = part.split_once('-').unwrap_or((part, part));
            Some(first.parse::<usize>().ok()?..=last.parse().ok()?)
        })
        .flatten()
        .collect()
}

fn pin(cpu: usize) -> bool {
    let Ok(task) = fs::read_link("/proc/thread-self") else {
        return false;
    };
    let Some(id) = task.file_name().and_then(|name| name.to_str()) else {
        return false;
    };
    Command::new("taskset")
        .args(["-cp", &cpu.to_string(), id])
        .output()
        .is_ok_and(|output| output.status.success())
}

/// Holds readers until all arrive; `abort` wakes waiting readers at once on failure.
struct StartGate {
    state: Mutex<GateState>,
    changed: Condvar,
}

#[derive(Default)]
struct GateState {
    arrived: usize,
    released: bool,
    aborted: bool,
}

impl StartGate {
    fn new() -> Self {
        Self {
            state: Mutex::new(GateState::default()),
            changed: Condvar::new(),
        }
    }

    fn is_aborted(&self) -> bool {
        self.state
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .aborted
    }

    fn abort(&self) {
        let mut state = self.state.lock().unwrap_or_else(PoisonError::into_inner);
        state.aborted = true;
        self.changed.notify_all();
    }

    fn reader_wait(&self, target: usize) -> bool {
        let mut state = self.state.lock().unwrap_or_else(PoisonError::into_inner);
        if state.aborted {
            return false;
        }
        state.arrived += 1;
        if state.arrived == target {
            self.changed.notify_all();
        }
        while !state.released && !state.aborted {
            state = self
                .changed
                .wait(state)
                .unwrap_or_else(PoisonError::into_inner);
        }
        state.released && !state.aborted
    }

    fn wait_and_release(&self, target: usize) -> Option<Instant> {
        let mut state = self.state.lock().unwrap_or_else(PoisonError::into_inner);
        while state.arrived < target && !state.aborted {
            state = self
                .changed
                .wait(state)
                .unwrap_or_else(PoisonError::into_inner);
        }
        if state.aborted {
            return None;
        }
        let released = Instant::now();
        state.released = true;
        self.changed.notify_all();
        Some(released)
    }
}

/// Aborts the start gate if a reader unwinds before reaching it.
struct AbortOnDrop<'a> {
    gate: &'a StartGate,
    armed: bool,
}

impl Drop for AbortOnDrop<'_> {
    fn drop(&mut self) {
        if self.armed {
            self.gate.abort();
        }
    }
}

/// Timed mode shares one counting window after warm-up; smoke mode runs a fixed read count per
/// thread so scheduler preemption cannot produce a zero-read sample.
#[derive(Clone, Copy)]
enum Mode {
    Timed(Duration),
    Smoke(usize),
}

/// Explicitly join every scoped reader so `thread::scope` never panics implicitly and masks
/// the error returned to `main`. Returns `None` if any reader panicked.
fn join_readers(readers: Vec<thread::ScopedJoinHandle<'_, u64>>) -> Option<u64> {
    let mut total = 0u64;
    let mut panicked = false;
    for reader in readers {
        match reader.join() {
            Ok(count) => total = total.saturating_add(count),
            Err(_) => panicked = true,
        }
    }
    (!panicked).then_some(total)
}

struct Run<'a> {
    mode: Mode,
    lock: Option<&'a Mutex<()>>,
    cpus: Vec<usize>,
    unpinned: AtomicBool,
}

impl Run<'_> {
    fn read_until<R: Fn(usize)>(&self, flag: &AtomicBool, read: &R, mut i: usize) -> usize {
        if let Some(lock) = self.lock {
            while !flag.load(Ordering::Relaxed) {
                let _held = lock.lock().expect("a reader panicked under the lock");
                if flag.load(Ordering::Relaxed) {
                    break;
                }
                read(i);
                i += 1;
            }
        } else {
            while !flag.load(Ordering::Relaxed) {
                read(i);
                i += 1;
            }
        }
        i
    }

    fn read_n<R: Fn(usize)>(&self, count: usize, read: &R, mut i: usize) -> u64 {
        if let Some(lock) = self.lock {
            for _ in 0..count {
                let _held = lock.lock().expect("a reader panicked under the lock");
                read(i);
                i += 1;
            }
        } else {
            for _ in 0..count {
                read(i);
                i += 1;
            }
        }
        count as u64
    }

    /// Measure reads/s for `threads` readers; starting at index `t` staggers tree prompts.
    fn point<R: Fn(usize) + Sync>(&self, threads: usize, read: &R) -> Result<f64, String> {
        let (counting, stop) = (AtomicBool::new(false), AtomicBool::new(false));
        let gate = StartGate::new();
        thread::scope(|scope| {
            let mut readers = Vec::with_capacity(threads);
            for t in 0..threads {
                let (counting, stop, gate) = (&counting, &stop, &gate);
                match thread::Builder::new().spawn_scoped(scope, move || {
                    let mut guard = AbortOnDrop { gate, armed: true };
                    if gate.is_aborted() {
                        guard.armed = false;
                        return 0u64;
                    }
                    if !self.cpus.get(t).is_some_and(|&cpu| pin(cpu)) {
                        self.unpinned.store(true, Ordering::Relaxed);
                    }
                    let go = gate.reader_wait(threads);
                    guard.armed = false;
                    if !go {
                        return 0u64;
                    }
                    match self.mode {
                        Mode::Timed(_) => {
                            let first = self.read_until(counting, read, t);
                            let last = self.read_until(stop, read, first);
                            (last - first) as u64
                        }
                        Mode::Smoke(reads) => self.read_n(reads, read, t),
                    }
                }) {
                    Ok(reader) => readers.push(reader),
                    Err(err) => {
                        gate.abort();
                        // Join spawned readers so a secondary panic cannot mask the spawn error.
                        let _ = join_readers(readers);
                        return Err(format!("failed to spawn reader {t} of {threads}: {err}"));
                    }
                }
            }
            let Some(released) = gate.wait_and_release(threads) else {
                return if join_readers(readers).is_some() {
                    Err(format!(
                        "start gate aborted before all {threads} readers arrived"
                    ))
                } else {
                    Err(format!(
                        "a reader panicked before the start gate at {threads} threads"
                    ))
                };
            };
            // Timed reads elapsed before join to exclude teardown; smoke measures release to join.
            let timed = match self.mode {
                Mode::Timed(time) => {
                    thread::sleep(time / 4);
                    let start = Instant::now();
                    counting.store(true, Ordering::Release);
                    thread::sleep(time);
                    stop.store(true, Ordering::Release);
                    Some(start.elapsed())
                }
                Mode::Smoke(_) => None,
            };
            let total = join_readers(readers).ok_or_else(|| {
                format!("a reader panicked during measurement at {threads} threads")
            })?;
            let elapsed = timed.unwrap_or_else(|| released.elapsed()).as_secs_f64();
            if !elapsed.is_finite() || elapsed <= 0.0 {
                return Err(format!(
                    "measurement interval must be positive and finite: {elapsed}s"
                ));
            }
            if total == 0 {
                return Err(format!(
                    "zero reads counted in {elapsed:.6}s at {threads} threads"
                ));
            }
            Ok(total as f64 / elapsed)
        })
    }

    fn ladder<R: Fn(usize) + Sync>(
        &self,
        counts: &[usize],
        down: bool,
        read: &R,
    ) -> Result<Vec<f64>, String> {
        let mut rates = vec![0.0; counts.len()];
        let mut order: Vec<usize> = (0..counts.len()).collect();
        if down {
            order.reverse();
        }
        for k in order {
            rates[k] = self.point(counts[k], read)?;
        }
        Ok(rates)
    }
}

fn run_bench() -> Result<(), String> {
    let args = Args::parse();
    let mutex = Mutex::new(());
    let run = Run {
        mode: if args.bench {
            Mode::Timed(Duration::from_millis(args.millis))
        } else {
            Mode::Smoke(SMOKE_READS)
        },
        lock: args.lock.then_some(&mutex),
        cpus: allowed_cpus(),
        unpinned: AtomicBool::new(false),
    };
    // `available_parallelism` reflects affinity and Linux cgroup quota; capping by non-empty
    // `run.cpus.len()` keeps every thread index `t < cap` inside the affinity list.
    let avail = thread::available_parallelism().ok().map(usize::from);
    let cpus = match (run.cpus.len(), avail) {
        (0, Some(n)) => n,
        (0, None) => 1,
        (listed, Some(n)) => listed.min(n),
        (listed, None) => listed,
    };
    let cap = args.threads.min(cpus);
    let mut counts: Vec<usize> = iter::successors(Some(1usize), |n| Some(n * 2))
        .take_while(|&n| n <= cap)
        .collect();
    if counts.last() != Some(&cap) {
        counts.push(cap);
    }

    let (index, request) = shared_chain();
    let lookup = |_: usize| {
        black_box(index.find_matches(black_box(&request), false));
    };
    let tenants: Vec<String> = (0..TENANTS).map(tenant).collect();
    let names: HashMap<&str, &str> = tenants.iter().map(|t| (t.as_str(), t.as_str())).collect();
    let token_tree = TokenTree::new();
    let token_prompts: Vec<Vec<u32>> = (0..TENANTS as u64).map(token_prompt).collect();
    let string_tree = Tree::new();
    let text_prompts: Vec<String> = (0..TENANTS as u64).map(text_prompt).collect();
    for ((tokens, text), tenant) in token_prompts.iter().zip(&text_prompts).zip(&tenants) {
        token_tree.insert_tokens(tokens, tenant);
        string_tree.insert_text(text, tenant);
    }
    let token_hit = |i: usize| {
        let result = token_tree.match_and_insert_with(&token_prompts[i % TENANTS], |r| {
            names.get(r.tenant.as_ref()).copied()
        });
        assert!(result.matched_token_count >= SYSTEM_TOKENS);
    };
    let string_hit = |i: usize| {
        let result = string_tree.match_and_insert_with(&text_prompts[i % TENANTS], |r| {
            names.get(r.tenant.as_ref()).copied()
        });
        assert!(result.matched_char_count >= SYSTEM_CHARS);
    };

    let up = [
        run.ladder(&counts, false, &lookup)?,
        run.ladder(&counts, false, &token_hit)?,
        run.ladder(&counts, false, &string_hit)?,
    ];
    let string_down = run.ladder(&counts, true, &string_hit)?;
    let token_down = run.ladder(&counts, true, &token_hit)?;
    let down = [run.ladder(&counts, true, &lookup)?, token_down, string_down];

    let mode_label = match run.mode {
        Mode::Timed(time) => format!("{} ms a point", time.as_millis()),
        Mode::Smoke(reads) => format!("{reads} reads a thread (smoke)"),
    };
    println!(
        "reads a second, {mode_label}, {cpus} CPUs, threads {}{}",
        if run.unpinned.load(Ordering::Relaxed) {
            "not pinned"
        } else {
            "pinned one a CPU"
        },
        if args.lock {
            ", every read under one lock"
        } else {
            ""
        }
    );
    if cap < args.threads {
        println!(
            "{cpus} CPUs: the ladder stops at {cap} threads, short of the {} asked for",
            args.threads
        );
    }
    let top = counts.len() - 1;
    let (mut lowest, mut apart) = (f64::INFINITY, 0.0);
    for (name, (up, down)) in ROWS.iter().zip(up.iter().zip(&down)) {
        let one = up[0].max(down[0]);
        let percent = |rates: &[f64], k: usize| 100.0 * rates[k] / (counts[k] as f64 * one);
        println!("{name}");
        println!(
            "{:>9} {:>14} {:>14} {:>12} {:>12}",
            "threads", "reads/s up", "reads/s down", "% linear up", "down"
        );
        for (k, threads) in counts.iter().enumerate() {
            println!(
                "{threads:>9} {:>14.0} {:>14.0} {:>12.1} {:>12.1}",
                up[k],
                down[k],
                percent(up, k),
                percent(down, k)
            );
        }
        let (first, second) = (percent(up, top), percent(down, top));
        let mean = (first + second) / 2.0;
        let diff = (first - second).abs();
        if mean < lowest {
            lowest = mean;
            apart = diff;
        }
    }
    if args.bench {
        println!("lowest percent of linear at {cap} threads; its two runs are {apart:.2} apart");
        println!(
            "RESULT metric=reads_scale value={lowest:.2} unit=percent_of_linear \
             spread={apart:.2} threads={cap}"
        );
    } else {
        println!("{SMOKE_READS} reads a thread: smoke run, not a measure");
    }
    Ok(())
}

fn main() -> ExitCode {
    match run_bench() {
        Ok(()) => ExitCode::SUCCESS,
        Err(err) => {
            eprintln!("reads bench failed: {err}");
            ExitCode::FAILURE
        }
    }
}

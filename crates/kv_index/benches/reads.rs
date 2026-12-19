//! Reads a second from 1 to 64 threads: whether the reads a routed request makes hold up as
//! threads are added.
//!
//! Three rows, each one call the gateway makes for a request: `find_matches` on an event index
//! of one shard and 1,024 worker slots in which twenty workers hold the 88-block chain asked
//! for, and the fused match-and-insert of the token tree and of the string tree on trees
//! warmed as `match_insert` warms its own ("hit": a known prompt routed to the tenant it
//! matched). That workload is copied here, and no check holds the two files equal.
//!
//! For each thread count (1, 2, 4 and so on up to `--threads`, and no more than the CPUs the
//! process may run on, affinity and cgroup quota both) that many threads start behind one gate,
//! read through a warm-up, then count their reads for `--millis`. Each thread counts in a local,
//! so the bench shares no memory that a read writes; the main thread times the counting window
//! once and divides the sum of the threads' counts by it. The ladder runs twice, up and then down
//! with the rows turned, and the two runs are printed side by side. The percent of linear at N
//! threads is a run's sum over N times the row's one-thread figure. That figure is the higher of
//! the row's two one-thread readings, one from each run, and both runs are divided by it: a
//! one-thread reading that other work on the machine slowed would, as the divisor, show the row
//! nearer to linear than it is. So at one thread the table shows 100.0 for the higher reading and
//! the other reading's percent of it. On a quiet machine a row that scales reads about the same
//! in both runs, so a wide gap in such a row points to a machine that was not quiet. A row whose
//! readers contend can read two states at a few threads on a quiet machine too, one run well
//! above the other: that gap is the row's own, and no reason to throw the run away.
//!
//! Thread `t` is pinned to the `t`-th CPU the process may run on, so give the process one CPU
//! of an idle core for every thread (`taskset -c`): a thread left to the scheduler can share a
//! CPU with another for part of a point, and the row then reads a loss of scaling that is not
//! its own. The workspace denies unsafe code, so `taskset` pins a thread by its id; where that
//! fails (no `/proc`, no `taskset`) the first line says the threads are not pinned.
//!
//! The last line, `RESULT metric=reads_scale value=<v> unit=percent_of_linear spread=<s>
//! threads=<n>`, reports the lowest percent of linear at the highest thread count over the three
//! rows (the mean of its two runs), how far those two runs are apart, and the capped thread
//! count; the line before it says the same gap. `--lock` takes one mutex around every read, a
//! check of the bench itself: its figures must then fall far below linear. Without `--bench`, as
//! under `cargo test -p kv-index --bench reads`, each thread runs 64 reads a point without a
//! warm-up and no result is printed: a check that the rows run, not a measure.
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

// The workload of `match_insert`, copied: these five constants, `tenant`, `mix` and the two
// prompt builders. A change of it there is made here too, or the tree rows stop being its hit.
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
    /// Passed by `cargo bench`; without it each thread runs a fixed smoke count of reads.
    #[arg(long, hide = true)]
    bench: bool,
}

fn tenant(i: usize) -> String {
    format!("http://worker-{i:03}.inference.svc.cluster.local:8000")
}

fn mix(seed: u64) -> u64 {
    // splitmix64 step: cheap, deterministic, well spread.
    let mut z = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

// The prompts of `match_insert`: 64 tenants share a 512-token (2 KiB) system prompt, each with
// its own 64-token (256-char) user turn.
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

/// The event index as the gateway holds it, one shard of 1,024 worker slots, in which twenty
/// workers hold one 88-block chain; and the request that asks for that chain.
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

/// The CPUs the process may run on, as `/proc/self/status` lists them; empty where it has no
/// such list.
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

/// Pin the calling thread to `cpu`, and say whether it was: `taskset` sets the affinity of the
/// thread whose id `/proc/thread-self` names.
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

/// Cancellable start gate that holds readers until every reader has pinned and arrived, and
/// releases already-spawned readers at once if a later spawn or pre-gate step fails.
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

    /// Register this reader's arrival and wait until main releases or aborts the point.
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

    /// Wait for `target` readers to arrive, then release them; returns the release instant, or
    /// `None` if aborted.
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

/// How a point decides when a reader stops: timed mode uses one shared counting window after a
/// warm-up; smoke mode (without `--bench`) runs a fixed count of reads per thread so scheduler
/// preemption cannot produce an empty sample.
#[derive(Clone, Copy)]
enum Mode {
    Timed(Duration),
    Smoke(usize),
}

/// Join every scoped reader before returning so `thread::scope` never panics during an implicit
/// join and hides the error returned to `main`. Returns `None` if any reader panicked.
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

/// What every point of a run shares: its counting mode, the lock of `--lock`, the CPUs its
/// threads are pinned to, and whether a thread was left unpinned.
struct Run<'a> {
    mode: Mode,
    lock: Option<&'a Mutex<()>>,
    cpus: Vec<usize>,
    unpinned: AtomicBool,
}

impl Run<'_> {
    /// Call `read` until `flag` is set, under the lock where one is given; `i` numbers the
    /// reads.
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

    /// Call `read` `count` times, under the lock where one is given; `i` numbers the reads.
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

    /// Reads a second of `threads` threads that call `read` in a loop. Thread `t` starts at
    /// read `t`, so the threads walk the prompts out of step. In timed mode the two flags are
    /// written once each and the main thread times the counting window once for all threads; in
    /// smoke mode each thread runs a fixed count of reads.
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
                        // Join already-spawned readers before leaving the scope so a secondary
                        // panic cannot trigger a scope panic that hides the spawn error.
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
            // Timed mode reads its clock before the join; smoke readers stop on their own, so
            // smoke mode reads its clock from release after the join.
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

    /// One row's reads a second at each thread count, measured up the ladder or down it and
    /// returned in the ladder's order.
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
    // On Linux, `available_parallelism` returns the smaller of the affinity count and the cgroup
    // CPU quota; intersecting with `run.cpus.len()` keeps every thread `t < cap` within the
    // affinity list.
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
    // The second run in turned order: the rows last to first, each down the ladder.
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
        // The row's one-thread figure: the higher of its two readings divides both runs.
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

//! Per-lookup latency percentiles (p50, p99, p99.9, max) of `ShardedChainIndex::find_matches`
//! on pinned readers alone and beside concurrent 88-block writers on one shard.
//!
//! Pins main, writers and readers to distinct physical cores on one socket (required under
//! `--bench`). Two `Instant::now()` reads bracket each lookup, kept in latencies without
//! subtraction. Under `--bench`, prints empty-loop calibration, runs points forward and in reverse
//! for within-run spread, and prints `RESULT metric=lookup_tail_p99_us` when any point has
//! writers; without `--bench`, each thread runs a fixed smoke count with no `RESULT` line.
#![expect(clippy::print_stdout, reason = "a bench: rows and RESULT go to stdout")]
#![expect(clippy::print_stderr, reason = "a bench: diagnostics go to stderr")]

use std::{
    collections::{BTreeMap, HashSet},
    fs,
    hint::black_box,
    process::{Command, ExitCode},
    sync::{
        atomic::{AtomicBool, Ordering},
        Condvar, Mutex,
    },
    thread,
    time::{Duration, Instant},
};

use clap::Parser;
use kv_index::{
    compute_content_hash, request_prefix_hashes, ChainBlockMap, ContentHash, SequenceHash,
    ShardedChainIndex, StoredBlock,
};

const CHAIN_LEN: usize = 88;
const BLOCKS_PER_CYCLE: u64 = (CHAIN_LEN * 2) as u64;
const MAX_WORKERS: usize = 1024;
const SMOKE_OPS: usize = 64;
const CLOCK_CAL_SAMPLES: usize = 200_000;

#[derive(Parser, Debug)]
#[command(about = "Per-lookup tail latency of find_matches beside concurrent 88-block writers")]
struct Args {
    /// Pinned reader threads; under --bench, 1 + readers + max(writers) must fit on one socket's
    /// distinct physical cores (main, writers, readers) or the run is refused.
    #[arg(long, default_value = "8", value_parser = clap::builder::RangedU64ValueParser::<usize>::new().range(1..))]
    readers: usize,
    /// Comma-separated writer counts to measure (default: 0,1,8).
    #[arg(long, value_delimiter = ',', default_values_t = [0, 1, 8])]
    writers: Vec<usize>,
    /// Measurement window per point in milliseconds under --bench (warmup is a quarter as long).
    #[arg(long, default_value = "500", value_parser = clap::value_parser!(u64).range(1..))]
    millis: u64,
    /// Passed by `cargo bench`; without it runs a fixed-count smoke pass and prints no RESULT.
    #[arg(long, hide = true)]
    bench: bool,
}

struct Placement {
    socket: usize,
    main_cpu: usize,
    writers: Vec<usize>,
    readers: Vec<usize>,
}

fn pin(cpu: usize) -> bool {
    fs::read_link("/proc/thread-self")
        .ok()
        .and_then(|p| p.file_name()?.to_str().map(str::to_owned))
        .is_some_and(|id| {
            Command::new("taskset")
                .args(["-cp", &cpu.to_string(), &id])
                .output()
                .is_ok_and(|o| o.status.success())
        })
}

fn proc_status_field(path: &str, prefix: &str) -> String {
    fs::read_to_string(path)
        .unwrap_or_default()
        .lines()
        .find_map(|l| l.strip_prefix(prefix))
        .unwrap_or_default()
        .trim()
        .to_string()
}

fn nonvol_ctxt() -> u64 {
    proc_status_field("/proc/thread-self/status", "nonvoluntary_ctxt_switches:")
        .parse()
        .unwrap_or(0)
}

fn need_cores(readers: usize, max_w: usize) -> Result<(usize, usize), String> {
    let workers = readers
        .checked_add(max_w)
        .ok_or_else(|| format!("thread count overflow (1M+{readers}R+{max_w}W)"))?;
    let total = workers
        .checked_add(1)
        .ok_or_else(|| format!("thread count overflow (1M+{readers}R+{max_w}W)"))?;
    Ok((workers, total))
}

fn select_placement(readers: usize, max_w: usize) -> Result<Placement, String> {
    let (workers_needed, needed) = need_cores(readers, max_w)?;
    let quota = thread::available_parallelism().ok().map(usize::from);
    let allowed: Vec<usize> = proc_status_field("/proc/self/status", "Cpus_allowed_list:")
        .split(',')
        .filter_map(|p| {
            let (a, b) = p.split_once('-').unwrap_or((p, p));
            Some(a.parse::<usize>().ok()?..=b.parse::<usize>().ok()?)
        })
        .flatten()
        .collect();
    let (mut by_sock, mut seen, mut topo_ok) = (
        BTreeMap::<usize, Vec<usize>>::new(),
        HashSet::new(),
        !allowed.is_empty(),
    );
    for cpu in allowed {
        let rd = |f| {
            fs::read_to_string(format!("/sys/devices/system/cpu/cpu{cpu}/topology/{f}"))
                .ok()?
                .trim()
                .parse()
                .ok()
        };
        match (rd("physical_package_id"), rd("core_id")) {
            (Some(s), Some(c)) if seen.insert((s, c)) => by_sock.entry(s).or_default().push(cpu),
            (Some(_), Some(_)) => {}
            _ => topo_ok = false,
        }
    }
    if quota.is_none_or(|q| q >= needed) && topo_ok {
        if let Some((&socket, cores)) = by_sock.iter().find(|(_, c)| c.len() >= needed) {
            return Ok(Placement {
                socket,
                main_cpu: cores[workers_needed],
                writers: cores[..max_w].to_vec(),
                readers: cores[max_w..workers_needed].to_vec(),
            });
        }
    }
    let socks: Vec<_> = by_sock
        .iter()
        .map(|(k, v)| format!("s{k}:{}", v.len()))
        .collect();
    Err(format!(
        "same-socket placement needs {needed} physical cores on one socket (1M+{readers}R+{max_w}W); quota={quota:?}, topo_ok={topo_ok}, cores=[{}]",
        socks.join(", ")
    ))
}

/// Cancellable start barrier: `(target, (arrived, released, aborted), condvar)`.
struct StartGate(usize, Mutex<(usize, bool, bool)>, Condvar);

impl StartGate {
    fn new(target: usize) -> Self {
        Self(target, Mutex::new((0, false, false)), Condvar::new())
    }
    fn abort(&self) {
        self.1.lock().unwrap_or_else(|e| e.into_inner()).2 = true;
        self.2.notify_all();
    }
    fn thread_wait(&self) -> bool {
        let mut s = self.1.lock().unwrap_or_else(|e| e.into_inner());
        if s.2 {
            return false;
        }
        s.0 += 1;
        if s.0 == self.0 {
            self.2.notify_all();
        }
        while !s.1 && !s.2 {
            s = self.2.wait(s).unwrap_or_else(|e| e.into_inner());
        }
        s.1 && !s.2
    }
    fn wait_and_release(&self) -> Option<Instant> {
        let mut s = self.1.lock().unwrap_or_else(|e| e.into_inner());
        while s.0 < self.0 && !s.2 {
            s = self.2.wait(s).unwrap_or_else(|e| e.into_inner());
        }
        if s.2 {
            return None;
        }
        let now = Instant::now();
        s.1 = true;
        self.2.notify_all();
        Some(now)
    }
}

struct AbortOnDrop<'a>(&'a StartGate, bool);
impl Drop for AbortOnDrop<'_> {
    fn drop(&mut self) {
        if self.1 {
            self.0.abort();
        }
    }
}

/// Returns `[p50, p99, p99.9, max]` in nanoseconds.
fn summarize(sorted: &[u32]) -> Result<[u32; 4], String> {
    let Some(&max) = sorted.last() else {
        return Err("empty sample set".to_string());
    };
    let at = |n: usize, d: usize| {
        let idx = sorted.len().saturating_mul(n).div_ceil(d).max(1) - 1;
        sorted[idx.min(sorted.len() - 1)]
    };
    Ok([at(50, 100), at(99, 100), at(999, 1000), max])
}

fn calibrate_clock() -> Result<[u32; 4], String> {
    let mut buf = vec![1u32; CLOCK_CAL_SAMPLES];
    for _ in 0..10_000 {
        black_box(Instant::now().elapsed());
    }
    for slot in &mut buf {
        let t0 = Instant::now();
        black_box(());
        *slot = t0.elapsed().as_nanos().min(u128::from(u32::MAX)) as u32;
    }
    buf.sort_unstable();
    summarize(&buf)
}

struct Workload {
    index: ShardedChainIndex,
    request: Vec<ContentHash>,
    blocks: Vec<StoredBlock>,
    seq_hashes: Vec<SequenceHash>,
}

struct Point {
    samples: usize,
    rps: f64,
    wbps: f64,
    pct_us: [f64; 4],
    r_nonvol: u64,
}

fn run_while(
    flag: &AtomicBool,
    stop: &AtomicBool,
    mut f: impl FnMut() -> Result<(), String>,
) -> Result<u64, String> {
    let mut n = 0u64;
    while !flag.load(Ordering::Relaxed) && !stop.load(Ordering::Relaxed) {
        if let Err(err) = f() {
            stop.store(true, Ordering::Release);
            return Err(err);
        }
        n += 1;
    }
    Ok(n)
}

fn enter<S>(
    gate: &StartGate,
    cpu: Option<usize>,
    timed: Option<Duration>,
    who: &str,
    init: impl FnOnce() -> S,
) -> Result<Option<S>, String> {
    let mut guard = AbortOnDrop(gate, true);
    if gate.1.lock().unwrap_or_else(|e| e.into_inner()).2 {
        guard.1 = false;
        return Ok(None);
    }
    if let Some(c) = cpu {
        if !pin(c) && timed.is_some() {
            return Err(format!("failed to pin {who} to cpu {c}"));
        }
    }
    let state = init();
    let go = gate.thread_wait();
    guard.1 = false;
    Ok(go.then_some(state))
}

enum JoinErr {
    Cause(String),
    Aborted(String),
}

fn join_all<T>(
    handles: Vec<thread::ScopedJoinHandle<'_, Result<Option<T>, String>>>,
    kind: &str,
) -> Result<Vec<T>, JoinErr> {
    let (mut out, mut cause, mut aborted) = (Vec::with_capacity(handles.len()), None, None);
    for (i, h) in handles.into_iter().enumerate() {
        match h.join() {
            Ok(Ok(Some(v))) => out.push(v),
            Ok(Ok(None)) => {
                _ = aborted.get_or_insert_with(|| format!("{kind} {i} aborted at gate"));
            }
            Ok(Err(e)) => _ = cause.get_or_insert(e),
            Err(_) => _ = cause.get_or_insert_with(|| format!("{kind} {i} panicked")),
        }
    }
    if let Some(e) = cause {
        Err(JoinErr::Cause(e))
    } else if let Some(e) = aborted {
        Err(JoinErr::Aborted(e))
    } else {
        Ok(out)
    }
}

fn join_pair<W, R>(
    wh: Vec<thread::ScopedJoinHandle<'_, Result<Option<W>, String>>>,
    rh: Vec<thread::ScopedJoinHandle<'_, Result<Option<R>, String>>>,
) -> Result<(Vec<W>, Vec<R>), String> {
    match (join_all(wh, "writer"), join_all(rh, "reader")) {
        (Ok(w), Ok(r)) => Ok((w, r)),
        (Err(JoinErr::Cause(e)), _) | (_, Err(JoinErr::Cause(e))) => Err(e),
        (Err(JoinErr::Aborted(e)), _) | (_, Err(JoinErr::Aborted(e))) => Err(e),
    }
}

fn measure_point(
    wl: &Workload,
    workers: &[u32],
    readers: usize,
    placement: Option<&Placement>,
    timed: Option<Duration>,
) -> Result<Point, String> {
    let total = workers
        .len()
        .checked_add(readers)
        .ok_or_else(|| format!("thread count overflow ({readers}R+{}W)", workers.len()))?;
    let (counting, stop, gate) = (
        AtomicBool::new(false),
        AtomicBool::new(false),
        StartGate::new(total),
    );
    let sample_cap = timed.map_or(SMOKE_OPS, |d| {
        (d.as_millis() as usize)
            .saturating_mul(16_000)
            .max(8_000_000)
    });

    thread::scope(|scope| {
        let (mut wh, mut rh) = (
            Vec::with_capacity(workers.len()),
            Vec::with_capacity(readers.min(64)),
        );
        for (i, &wid) in workers.iter().enumerate() {
            let (counting, stop, gate) = (&counting, &stop, &gate);
            let cpu = placement.map(|p| p.writers[i]);
            match thread::Builder::new().spawn_scoped(scope, move || {
                let Some(mut map) = enter(
                    gate,
                    cpu,
                    timed,
                    &format!("writer {i}"),
                    ChainBlockMap::default,
                )?
                else {
                    return Ok(None);
                };
                let mut step = || {
                    wl.index
                        .apply_stored(wid, &wl.blocks, None, &mut map)
                        .map_err(|e| format!("apply_stored: {e:?}"))?;
                    wl.index.apply_removed(wid, &wl.seq_hashes, &mut map);
                    Ok(())
                };
                let cycles = if timed.is_some() {
                    run_while(counting, stop, &mut step)?;
                    run_while(stop, stop, &mut step)?
                } else {
                    for _ in 0..SMOKE_OPS {
                        step()?;
                    }
                    SMOKE_OPS as u64
                };
                if !map.is_empty() {
                    return Err("writer map not empty after cycle".to_string());
                }
                Ok(Some(cycles * BLOCKS_PER_CYCLE))
            }) {
                Ok(h) => wh.push(h),
                Err(e) => {
                    gate.abort();
                    let _ = join_all(wh, "writer");
                    return Err(format!("spawn writer {i}: {e}"));
                }
            }
        }
        for i in 0..readers {
            let (counting, stop, gate) = (&counting, &stop, &gate);
            let cpu = placement.map(|p| p.readers[i]);
            match thread::Builder::new().spawn_scoped(scope, move || {
                // Non-zero fill faults writable pages on this reader's core before the gate.
                let Some(mut buf) = enter(gate, cpu, timed, &format!("reader {i}"), || {
                    vec![1u32; sample_cap]
                })?
                else {
                    return Ok(None);
                };
                let lookup = || -> Result<u32, String> {
                    let t0 = Instant::now();
                    let res = wl.index.find_matches(black_box(&wl.request), false);
                    let holders = black_box(res.scores.len());
                    drop(res);
                    if holders == 0 {
                        return Err("reader saw 0 holders on anchored chain".to_string());
                    }
                    Ok(t0.elapsed().as_nanos().min(u128::from(u32::MAX)) as u32)
                };
                if timed.is_none() {
                    for slot in &mut buf {
                        *slot = lookup()?;
                    }
                    return Ok(Some((buf, 0u64)));
                }
                run_while(counting, stop, || lookup().map(|_| ()))?;
                let c0 = nonvol_ctxt();
                let mut rec = 0usize;
                run_while(stop, stop, || {
                    let slot = buf
                        .get_mut(rec)
                        .ok_or_else(|| format!("reader {i} exceeded buffer {sample_cap}"))?;
                    *slot = lookup()?;
                    rec += 1;
                    Ok(())
                })?;
                let nonvol = nonvol_ctxt().saturating_sub(c0);
                buf.truncate(rec);
                Ok(Some((buf, nonvol)))
            }) {
                Ok(h) => rh.push(h),
                Err(e) => {
                    gate.abort();
                    let _ = join_pair(wh, rh);
                    return Err(format!("spawn reader {i}: {e}"));
                }
            }
        }
        let Some(released) = gate.wait_and_release() else {
            join_pair(wh, rh)?;
            return Err("start gate aborted before all threads arrived".to_string());
        };
        let timed_s = timed.map(|time| {
            thread::sleep(time / 4);
            let start = Instant::now();
            counting.store(true, Ordering::Release);
            thread::sleep(time);
            stop.store(true, Ordering::Release);
            start.elapsed().as_secs_f64()
        });
        let (w_outs, r_outs) = join_pair(wh, rh)?;
        let elapsed_s = timed_s.unwrap_or_else(|| released.elapsed().as_secs_f64());
        if !elapsed_s.is_finite() || elapsed_s <= 0.0 {
            return Err(format!("non-positive interval: {elapsed_s}s"));
        }
        if let Some(i) = w_outs.iter().position(|&b| b == 0) {
            return Err(format!("writer {i} measured zero blocks"));
        }
        let w_blocks: u64 = w_outs.iter().copied().fold(0, u64::saturating_add);
        let (mut all, mut r_nonvol) = (Vec::new(), 0u64);
        for (i, (samples, nv)) in r_outs.into_iter().enumerate() {
            if samples.is_empty() {
                return Err(format!("reader {i} measured zero lookups"));
            }
            all.extend_from_slice(&samples);
            r_nonvol = r_nonvol.saturating_add(nv);
        }
        all.sort_unstable();
        Ok(Point {
            samples: all.len(),
            rps: all.len() as f64 / elapsed_s,
            wbps: w_blocks as f64 / elapsed_s,
            pct_us: summarize(&all)?.map(|v| f64::from(v) / 1e3),
            r_nonvol,
        })
    })
}

fn run_bench() -> Result<(), String> {
    let args = Args::parse();
    let Some(&max_w) = args.writers.iter().max() else {
        return Err("--writers list must not be empty".to_string());
    };
    if max_w.checked_add(1).is_none_or(|n| n > MAX_WORKERS) {
        return Err(format!(
            "writers ({max_w}) plus anchor exceeds MAX_WORKERS ({MAX_WORKERS})"
        ));
    }
    need_cores(args.readers, max_w)?;
    let timed = args.bench.then(|| Duration::from_millis(args.millis));
    let placement = match select_placement(args.readers, max_w) {
        Ok(p) => {
            if !pin(p.main_cpu) && timed.is_some() {
                return Err(format!("failed to pin main thread to cpu {}", p.main_cpu));
            }
            println!(
                "read_tail: readers={} writers={:?} millis={} placement=same-socket (socket {}, main={}, writers={:?}, readers={:?})",
                args.readers, args.writers, if args.bench { args.millis } else { 0 },
                p.socket, p.main_cpu, p.writers, p.readers,
            );
            if timed.is_some() {
                let cal = calibrate_clock()?;
                println!(
                    "clock_cal ({CLOCK_CAL_SAMPLES} empty two-clock iters on cpu {}): p50={}ns p99={}ns p99.9={}ns max={}ns (included in latency, not subtracted)",
                    p.main_cpu, cal[0], cal[1], cal[2], cal[3],
                );
            }
            Some(p)
        }
        Err(reason) if timed.is_some() => return Err(reason),
        Err(reason) => {
            println!(
                "read_tail: readers={} writers={:?} unpinned smoke ({reason})",
                args.readers, args.writers
            );
            None
        }
    };

    let request: Vec<ContentHash> = (0..CHAIN_LEN as u32)
        .map(|pos| compute_content_hash(&[1, 0x5a5a_a5a5, pos]))
        .collect();
    let seq_hashes = request_prefix_hashes(&request);
    let blocks: Vec<StoredBlock> = request
        .iter()
        .zip(&seq_hashes)
        .map(|(&content_hash, &seq_hash)| StoredBlock {
            seq_hash,
            content_hash,
        })
        .collect();
    let index = ShardedChainIndex::new(1, MAX_WORKERS);
    let workers: Vec<u32> = (0..max_w)
        .map(|w| {
            index
                .intern_worker(&format!("worker-{w:03}"))
                .map_err(|e| format!("intern writer {w}: {e:?}"))
        })
        .collect::<Result<_, _>>()?;
    let anchor = index
        .intern_worker("anchor-0")
        .map_err(|e| format!("intern anchor: {e:?}"))?;
    let mut amap = ChainBlockMap::default();
    index
        .apply_stored(anchor, &blocks, None, &mut amap)
        .map_err(|e| format!("anchor store: {e:?}"))?;
    let check = index.find_matches(&request, false).scores;
    if check.len() != 1 || check.get(&anchor) != Some(&(CHAIN_LEN as u32)) {
        return Err("anchor verification failed".to_string());
    }
    let snapshot =
        |idx: &ShardedChainIndex| (idx.current_size(), idx.entry_count(), idx.stats().runs_live);
    let base = snapshot(&index);
    let wl = Workload {
        index,
        request,
        blocks,
        seq_hashes,
    };

    let run_pass = |tag: &str, order: &[usize]| -> Result<Vec<Point>, String> {
        order
            .iter()
            .map(|&w| {
                let rep =
                    measure_point(&wl, &workers[..w], args.readers, placement.as_ref(), timed)?;
                let got = snapshot(&wl.index);
                if got != base {
                    return Err(format!("{tag}: index drifted {got:?} vs {base:?}"));
                }
                if let Some(&wid) = workers[..w]
                    .iter()
                    .find(|&&wid| wl.index.worker_block_count(wid) != 0)
                {
                    return Err(format!("{tag}: writer {wid} still holds blocks"));
                }
                Ok(rep)
            })
            .collect()
    };

    if timed.is_none() {
        for (&w, r) in args.writers.iter().zip(run_pass("smoke", &args.writers)?) {
            let p = r.pct_us;
            println!(
                "smoke W={w:<2} R={} samples={:<5} p50={:6.3}us p99={:6.3}us p99.9={:6.3}us max={:7.3}us r_nonvol={}",
                args.readers, r.samples, p[0], p[1], p[2], p[3], r.r_nonvol,
            );
        }
        println!("{SMOKE_OPS} ops/thread: smoke run complete, not a measure");
        return Ok(());
    }

    let up = run_pass("up", &args.writers)?;
    let rev: Vec<usize> = args.writers.iter().copied().rev().collect();
    let mut down = run_pass("down", &rev)?;
    down.reverse();
    let (mut worst_mean, mut worst_spread, mut worst_w) = (0.0f64, 0.0f64, 0usize);
    for ((&w, u), d) in args.writers.iter().zip(&up).zip(&down) {
        let (up_p, dn_p) = (u.pct_us, d.pct_us);
        let (mean, diff) = ((up_p[1] + dn_p[1]) / 2.0, (up_p[1] - dn_p[1]).abs());
        let pct = if mean > 0.0 { 100.0 * diff / mean } else { 0.0 };
        println!(
            "W={w:<2} R={} samples={}/{} reads/s={:.2}/{:.2}M w_blk/s={:.2}/{:.2}M | p50={:.3}/{:.3}us p99={:.3}/{:.3}us (mean={:.3}us spread={:.3}us {:.1}%) p99.9={:.3}/{:.3}us max={:.3}/{:.3}us r_nonvol={}/{}",
            args.readers, u.samples, d.samples, u.rps / 1e6, d.rps / 1e6, u.wbps / 1e6, d.wbps / 1e6,
            up_p[0], dn_p[0], up_p[1], dn_p[1], mean, diff, pct, up_p[2], dn_p[2], up_p[3], dn_p[3],
            u.r_nonvol, d.r_nonvol,
        );
        if w > 0 && mean >= worst_mean {
            (worst_mean, worst_spread, worst_w) = (mean, diff, w);
        }
    }
    if worst_w > 0 {
        println!(
            "RESULT metric=lookup_tail_p99_us value={worst_mean:.3} unit=microseconds spread={worst_spread:.3} readers={} worst_writers={worst_w}",
            args.readers,
        );
    }
    Ok(())
}

fn main() -> ExitCode {
    match run_bench() {
        Ok(()) => ExitCode::SUCCESS,
        Err(err) => {
            eprintln!("read_tail bench failed: {err}");
            ExitCode::FAILURE
        }
    }
}

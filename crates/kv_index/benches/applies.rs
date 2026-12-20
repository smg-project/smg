//! Concurrent apply-scaling benchmark from 1 to `--threads` (default 64) on `ShardedChainIndex`.
//!
//! Four rows run 88-block store+remove cycles: `shared_chain/1_shard`, `disjoint_chains/1_shard`,
//! `shared_chain/shard_per_engine` (each shard built and warmed on its slot's core when pinned),
//! and `shared_chain/1_shard/writers_beside_8_readers` (8 `find_matches` readers; skipped at
//! `<= 8` active threads). Ladders run up then down; threads pin 1/physical core via `taskset` on
//! `/proc/thread-self` when topology resolves. Under `--bench`, pinning and `--threads` usable
//! physical cores are required (else exit 1), printing `RESULT metric=applies_scale`; else smoke.
#![expect(clippy::print_stdout, reason = "a bench: rows and RESULT go to stdout")]
#![expect(clippy::print_stderr, reason = "a bench: diagnostics go to stderr")]

use std::{
    collections::{BTreeMap, HashSet},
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
    compute_content_hash, request_prefix_hashes, ChainBlockMap, ContentHash, SequenceHash,
    ShardedChainIndex, StoredBlock,
};

const CHAIN_LEN: usize = 88;
const BLOCKS_PER_CYCLE: u64 = (CHAIN_LEN * 2) as u64;
const MAX_WORKERS: usize = 1024;
const READERS: usize = 8;
const SMOKE_OPS: usize = 64;
const APPLY_ROWS: [&str; 3] = [
    "shared_chain/1_shard",
    "disjoint_chains/1_shard",
    "shared_chain/shard_per_engine",
];
const MIXED_ROW: &str = "shared_chain/1_shard/writers_beside_8_readers";

type Base = (usize, usize, usize);
type Chain = (Vec<ContentHash>, Vec<StoredBlock>, Vec<SequenceHash>);
type Shard = (ShardedChainIndex, Vec<u32>, Vec<Chain>, Base);

#[derive(Parser, Debug)]
#[command(about = "Applies a second from 1 to 64 threads on ShardedChainIndex")]
struct Args {
    /// Highest thread count (1..=1023); refused under `--bench` if fewer physical cores exist.
    #[arg(long, default_value = "64", value_parser = clap::builder::RangedU64ValueParser::<usize>::new().range(1..))]
    threads: usize,
    /// Measurement window per point in ms under `--bench` (warm-up is a quarter as long).
    #[arg(long, default_value = "500", value_parser = clap::value_parser!(u64).range(1..))]
    millis: u64,
    /// Serialize every store-and-remove cycle and reader lookup behind one mutex.
    #[arg(long)]
    lock: bool,
    /// Passed by `cargo bench`; without it runs fixed-count smoke ops and prints no RESULT.
    #[arg(long, hide = true)]
    bench: bool,
}

#[derive(Clone, Copy)]
enum Job<'a> {
    W(&'a ShardedChainIndex, u32, &'a Chain),
    R(&'a ShardedChainIndex, &'a [ContentHash]),
}

struct MixedPass(f64, f64, Vec<(f64, f64)>);

fn make_chain(seed: u32) -> Chain {
    let req: Vec<_> = (0..CHAIN_LEN as u32)
        .map(|p| compute_content_hash(&[seed, 0x5a5a_a5a5, p]))
        .collect();
    let seqs = request_prefix_hashes(&req);
    let blocks = req
        .iter()
        .zip(&seqs)
        .map(|(&content_hash, &seq_hash)| StoredBlock {
            seq_hash,
            content_hash,
        })
        .collect();
    (req, blocks, seqs)
}

fn discover_cores() -> (Vec<usize>, Option<usize>, bool, Option<usize>) {
    let quota = thread::available_parallelism().ok().map(usize::from);
    let st = fs::read_to_string("/proc/self/status").unwrap_or_default();
    let list = st
        .lines()
        .find_map(|l| l.strip_prefix("Cpus_allowed_list:"))
        .unwrap_or_default()
        .trim();
    let (mut socks, mut seen, mut ok) = (
        BTreeMap::<usize, Vec<usize>>::new(),
        HashSet::new(),
        !list.is_empty(),
    );
    let mut saw_any = false;
    for part in list.split(',').filter(|p| !p.is_empty()) {
        let (a, b) = part.split_once('-').unwrap_or((part, part));
        let (Ok(lo), Ok(hi)) = (a.parse::<usize>(), b.parse::<usize>()) else {
            ok = false;
            continue;
        };
        if lo > hi {
            ok = false;
            continue;
        }
        for cpu in lo..=hi {
            saw_any = true;
            let rd = |f| {
                fs::read_to_string(format!("/sys/devices/system/cpu/cpu{cpu}/topology/{f}"))
                    .ok()?
                    .trim()
                    .parse()
                    .ok()
            };
            match (rd("physical_package_id"), rd("core_id")) {
                (Some(s), Some(c)) if seen.insert((s, c)) => socks.entry(s).or_default().push(cpu),
                (Some(_), Some(_)) => {}
                _ => ok = false,
            }
        }
    }
    let sock0 = socks.keys().next().copied();
    (
        socks.into_values().flatten().collect(),
        sock0,
        ok && saw_any,
        quota,
    )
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

/// Cancellable start barrier: `(target, (arrived, released, aborted), condvar)`.
struct Gate(usize, Mutex<(usize, bool, bool)>, Condvar);
impl Gate {
    fn new(n: usize) -> Self {
        Self(n, Mutex::new((0, false, false)), Condvar::new())
    }
    fn abort(&self) {
        self.1.lock().unwrap_or_else(PoisonError::into_inner).2 = true;
        self.2.notify_all();
    }
    fn wait(&self) -> bool {
        let mut s = self.1.lock().unwrap_or_else(PoisonError::into_inner);
        if s.2 {
            return false;
        }
        s.0 += 1;
        if s.0 == self.0 {
            self.2.notify_all();
        }
        while !s.1 && !s.2 {
            s = self.2.wait(s).unwrap_or_else(PoisonError::into_inner);
        }
        s.1 && !s.2
    }
    fn release(&self) -> Option<Instant> {
        let mut s = self.1.lock().unwrap_or_else(PoisonError::into_inner);
        while s.0 < self.0 && !s.2 {
            s = self.2.wait(s).unwrap_or_else(PoisonError::into_inner);
        }
        (!s.2).then(|| {
            let now = Instant::now();
            s.1 = true;
            self.2.notify_all();
            now
        })
    }
}

struct AbortGuard<'a>(&'a Gate, bool);
impl Drop for AbortGuard<'_> {
    fn drop(&mut self) {
        if self.1 {
            self.0.abort();
        }
    }
}

fn join_all<T>(
    hs: Vec<thread::ScopedJoinHandle<'_, Result<Option<T>, String>>>,
    k: &str,
) -> Result<Vec<T>, String> {
    let (mut out, mut err) = (Vec::with_capacity(hs.len()), None);
    for (i, h) in hs.into_iter().enumerate() {
        match h.join() {
            Ok(Ok(Some(v))) => out.push(v),
            Ok(Ok(None)) => _ = err.get_or_insert_with(|| format!("{k} {i} aborted")),
            Ok(Err(e)) => _ = err.get_or_insert(e),
            Err(_) => _ = err.get_or_insert_with(|| format!("{k} {i} panicked")),
        }
    }
    err.map_or(Ok(out), Err)
}

fn check_base(idx: &ShardedChainIndex, b: Base, ws: &[u32], lbl: &str) -> Result<(), String> {
    let got = (idx.current_size(), idx.entry_count(), idx.stats().runs_live);
    if got != b {
        return Err(format!("{lbl}: index drifted {got:?} vs {b:?}"));
    }
    if ws.iter().any(|&w| idx.worker_block_count(w) != 0) {
        return Err(format!("{lbl}: writer holds blocks"));
    }
    Ok(())
}

fn cycle(idx: &ShardedChainIndex, w: u32, c: &Chain, m: &mut ChainBlockMap) -> Result<(), String> {
    idx.apply_stored(w, &c.1, None, m)
        .map_err(|e| format!("apply_stored({w}): {e:?}"))?;
    idx.apply_removed(w, &c.2, m);
    Ok(())
}

fn make_shard(n: usize, anchored: bool, lbl: &str) -> Result<Shard, String> {
    let idx = ShardedChainIndex::new(1, MAX_WORKERS);
    let ws: Vec<_> = (0..n)
        .map(|s| {
            idx.intern_worker(&format!("worker-{s:03}"))
                .map_err(|e| format!("intern {s}: {e:?}"))
        })
        .collect::<Result<_, _>>()?;
    let chains = if anchored {
        let c = make_chain(1);
        let anchor = idx
            .intern_worker("anchor-0")
            .map_err(|e| format!("{lbl}: intern anchor: {e:?}"))?;
        idx.apply_stored(anchor, &c.1, None, &mut ChainBlockMap::default())
            .map_err(|e| format!("{lbl}: anchor store: {e:?}"))?;
        let sc = idx.find_matches(&c.0, false).scores;
        if sc.len() != 1 || sc.get(&anchor) != Some(&(CHAIN_LEN as u32)) {
            return Err(format!("{lbl}: anchor failed"));
        }
        vec![c]
    } else {
        (0..n)
            .map(|t| {
                u32::try_from(t)
                    .ok()
                    .and_then(|k| 1000u32.checked_add(k))
                    .map(make_chain)
                    .ok_or_else(|| "seed overflow".to_string())
            })
            .collect::<Result<_, _>>()?
    };
    let b = (idx.current_size(), idx.entry_count(), idx.stats().runs_live);
    let want = if anchored {
        (CHAIN_LEN, CHAIN_LEN, 1)
    } else {
        (0, 0, 0)
    };
    if b != want {
        return Err(format!("{lbl}: state {b:?} != {want:?}"));
    }
    Ok((idx, ws, chains, b))
}

struct Run<'a> {
    timed: Option<Duration>,
    lock: Option<&'a Mutex<()>>,
    cpus: &'a [usize],
}

impl Run<'_> {
    fn exec(
        &self,
        flag: &AtomicBool,
        stop: &AtomicBool,
        cap: Option<usize>,
        step: &mut dyn FnMut() -> Result<(), String>,
    ) -> Result<u64, String> {
        let mut n = 0u64;
        while cap.map_or_else(
            || !flag.load(Ordering::Relaxed) && !stop.load(Ordering::Relaxed),
            |lim| (n as usize) < lim,
        ) {
            let _g = self
                .lock
                .map(|l| l.lock().map_err(|_| "mutex poisoned"))
                .transpose()?;
            if cap.is_none()
                && self.lock.is_some()
                && (flag.load(Ordering::Relaxed) || stop.load(Ordering::Relaxed))
            {
                break;
            }
            if let Err(err) = step() {
                stop.store(true, Ordering::Release);
                return Err(err);
            }
            n = n.checked_add(1).ok_or("op counter overflow")?;
        }
        Ok(n)
    }

    fn measure(&self, jobs: &[(usize, Job<'_>)]) -> Result<(f64, f64), String> {
        let (cnt, stop, gate, timed) = (
            AtomicBool::new(false),
            AtomicBool::new(false),
            Gate::new(jobs.len()),
            self.timed.is_some(),
        );
        thread::scope(|scope| {
            let mut hs = Vec::with_capacity(jobs.len());
            for (i, &(slot, job)) in jobs.iter().enumerate() {
                let (cnt, stop, gate, cpu) = (&cnt, &stop, &gate, self.cpus.get(slot).copied());
                let res = thread::Builder::new().spawn_scoped(scope, move || {
                    let mut g = AbortGuard(gate, true);
                    if gate.1.lock().unwrap_or_else(PoisonError::into_inner).2 {
                        g.1 = false;
                        return Ok(None);
                    }
                    if !cpu.is_some_and(pin) && timed {
                        return Err(format!("failed to pin thread {i} to {cpu:?}"));
                    }
                    let mut map = ChainBlockMap::default();
                    let go = gate.wait();
                    g.1 = false;
                    if !go {
                        return Ok(None);
                    }
                    let mut step = || match job {
                        Job::W(idx, w, c) => cycle(idx, w, c, &mut map),
                        Job::R(idx, req) => {
                            let s = idx.find_matches(black_box(req), false);
                            if s.scores.is_empty() {
                                return Err("reader saw empty scores".into());
                            }
                            black_box(s);
                            Ok(())
                        }
                    };
                    let ops = if timed {
                        let _ = self.exec(cnt, stop, None, &mut step)?;
                        self.exec(stop, stop, None, &mut step)?
                    } else {
                        self.exec(stop, stop, Some(SMOKE_OPS), &mut step)?
                    };
                    match job {
                        Job::W(_, w, _) if !map.is_empty() => {
                            Err(format!("writer {w} map holds {} blocks", map.len()))
                        }
                        Job::W(..) => Ok(Some((
                            true,
                            ops.checked_mul(BLOCKS_PER_CYCLE).ok_or("block overflow")?,
                        ))),
                        Job::R(..) => Ok(Some((false, ops))),
                    }
                });
                match res {
                    Ok(h) => hs.push(h),
                    Err(e) => {
                        gate.abort();
                        let _ = join_all(hs, "thread");
                        return Err(format!("spawn {i}: {e}"));
                    }
                }
            }
            let Some(rel) = gate.release() else {
                join_all(hs, "thread")?;
                return Err("start gate aborted".into());
            };
            let dt = self.timed.map(|t| {
                thread::sleep(t / 4);
                let s = Instant::now();
                cnt.store(true, Ordering::Release);
                thread::sleep(t);
                stop.store(true, Ordering::Release);
                s.elapsed().as_secs_f64()
            });
            let res = join_all(hs, "thread")?;
            let el = dt.unwrap_or_else(|| rel.elapsed().as_secs_f64());
            if !el.is_finite() || el <= 0.0 {
                return Err(format!("non-positive interval: {el}s"));
            }
            let (mut ws, mut rs) = (0u64, 0u64);
            for (i, (is_w, n)) in res.into_iter().enumerate() {
                if n == 0 {
                    return Err(format!(
                        "{} {i} counted zero ops in {el:.6}s",
                        if is_w { "writer" } else { "reader" }
                    ));
                }
                let acc = if is_w { &mut ws } else { &mut rs };
                *acc = acc.checked_add(n).ok_or("total overflow")?;
            }
            Ok((ws as f64 / el, rs as f64 / el))
        })
    }
}

fn build_local_shards(cap: usize, cpus: &[usize], timed: bool) -> Result<Vec<Shard>, String> {
    thread::scope(|scope| {
        let mut hs = Vec::with_capacity(cap);
        for slot in 0..cap {
            let cpu = cpus.get(slot).copied();
            let res = thread::Builder::new().spawn_scoped(scope, move || {
                if !cpu.is_some_and(pin) && timed {
                    return Err(format!("pin shard {slot} builder to {cpu:?} failed"));
                }
                let sh = make_shard(1, true, APPLY_ROWS[2])?;
                let mut m = ChainBlockMap::default();
                // Warm on the owning core so arena and slab pages fault locally.
                cycle(&sh.0, sh.1[0], &sh.2[0], &mut m)?;
                if !m.is_empty() {
                    return Err(format!("shard {slot} warmup map not empty"));
                }
                check_base(&sh.0, sh.3, &sh.1, "shard warmup")?;
                Ok(Some(sh))
            });
            match res {
                Ok(h) => hs.push(h),
                Err(e) => {
                    let _ = join_all(hs, "shard-builder");
                    return Err(format!("spawn shard {slot}: {e}"));
                }
            }
        }
        join_all(hs, "shard-builder")
    })
}

fn power_ladder(cap: usize) -> Vec<usize> {
    let mut c: Vec<_> = iter::successors(Some(1usize), |&n| n.checked_mul(2))
        .take_while(|&n| n <= cap)
        .collect();
    if c.last() != Some(&cap) {
        c.push(cap);
    }
    c
}

fn ladder<T: Default + Clone>(
    cs: &[usize],
    down: bool,
    mut f: impl FnMut(usize) -> Result<T, String>,
) -> Result<Vec<T>, String> {
    let (mut out, mut ord) = (
        vec![T::default(); cs.len()],
        (0..cs.len()).collect::<Vec<_>>(),
    );
    if down {
        ord.reverse();
    }
    for k in ord {
        out[k] = f(cs[k])?;
    }
    Ok(out)
}

fn mixed_pass(run: &Run<'_>, m: &Shard, cap: usize, down: bool) -> Result<MixedPass, String> {
    let (idx, ws, cs, b) = m;
    let (c, wc, ex) = (&cs[0], cap - READERS, 31.min(cap - READERS));
    let rj: Vec<_> = (wc..cap).map(|s| (s, Job::R(idx, &c.0))).collect();
    let multi = || -> Result<f64, String> {
        let mut ms = Vec::with_capacity(ex);
        for &w in &ws[..ex] {
            let mut map = ChainBlockMap::default();
            idx.apply_stored(w, &c.1, None, &mut map)
                .map_err(|e| format!("row 4 setup: {e:?}"))?;
            ms.push((w, map));
        }
        let res = run.measure(&rj);
        let mut left = false;
        for (w, mut map) in ms {
            idx.apply_removed(w, &c.2, &mut map);
            left |= !map.is_empty();
        }
        let rate = res?.1;
        if left {
            return Err("row 4 cleanup: non-empty map".into());
        }
        check_base(idx, *b, &ws[..ex], "row 4").map(|()| rate)
    };
    let pts = || {
        ladder(&power_ladder(wc), down, |w| {
            let mut js: Vec<_> = (0..w).map(|s| (s, Job::W(idx, ws[s], c))).collect();
            js.extend_from_slice(&rj);
            let pair = run.measure(&js)?;
            check_base(idx, *b, &ws[..w], MIXED_ROW).map(|()| pair)
        })
    };
    let (r1, rm, p) = if down {
        let (p, rm, r1) = (pts()?, multi()?, run.measure(&rj)?.1);
        (r1, rm, p)
    } else {
        (run.measure(&rj)?.1, multi()?, pts()?)
    };
    Ok(MixedPass(r1, rm, p))
}

fn run_bench() -> Result<(), String> {
    let args = Args::parse();
    if args.threads.checked_add(1).ok_or("--threads overflow")? > MAX_WORKERS {
        return Err(format!(
            "--threads {} exceeds {}",
            args.threads,
            MAX_WORKERS - 1
        ));
    }
    if args.millis.checked_add(args.millis / 4).is_none() {
        return Err(format!("--millis {} overflows duration", args.millis));
    }
    let (phys, sock0, ok, quota) = discover_cores();
    let usable = phys.len().min(quota.unwrap_or(usize::MAX));
    let cap = if args.bench {
        if !ok || usable < args.threads {
            return Err(format!(
                "need {} physical cores under --bench; found {} (topo_ok={ok}, quota={quota:?})",
                args.threads,
                phys.len()
            ));
        }
        args.threads
    } else {
        args.threads
            .min(if ok && usable > 0 {
                usable
            } else {
                quota.unwrap_or(1)
            })
            .max(1)
    };
    let cpus: &[usize] = if ok && phys.len() >= cap {
        &phys[..cap]
    } else {
        &[]
    };
    if let Some(&c0) = cpus.first() {
        if !pin(c0) && args.bench {
            return Err(format!("failed to pin main to cpu {c0}"));
        }
    }

    let counts = power_ladder(cap);
    let sh1 = make_shard(cap, true, APPLY_ROWS[0])?;
    let sh2 = make_shard(cap, false, APPLY_ROWS[1])?;
    let mixed = (cap > READERS)
        .then(|| make_shard(cap - READERS, true, MIXED_ROW))
        .transpose()?;
    let sh3 = build_local_shards(cap, cpus, args.bench)?;
    // Move main off worker 0's core when a spare or later core exists.
    if let Some(&c) = phys
        .get(cap)
        .or_else(|| cpus.last().filter(|_| cpus.len() > 1))
    {
        let _ = pin(c);
    }

    let mutex = Mutex::new(());
    let run = Run {
        timed: args.bench.then(|| Duration::from_millis(args.millis)),
        lock: args.lock.then_some(&mutex),
        cpus,
    };
    let pass = |row: usize, down: bool| -> Result<Vec<f64>, String> {
        ladder(&counts, down, |n| {
            let js: Vec<_> = match row {
                0 => (0..n)
                    .map(|s| (s, Job::W(&sh1.0, sh1.1[s], &sh1.2[0])))
                    .collect(),
                1 => (0..n)
                    .map(|s| (s, Job::W(&sh2.0, sh2.1[s], &sh2.2[s])))
                    .collect(),
                _ => (0..n)
                    .map(|s| (s, Job::W(&sh3[s].0, sh3[s].1[0], &sh3[s].2[0])))
                    .collect(),
            };
            let rate = run.measure(&js)?.0;
            match row {
                0 => check_base(&sh1.0, sh1.3, &sh1.1[..n], APPLY_ROWS[0])?,
                1 => check_base(&sh2.0, sh2.3, &sh2.1[..n], APPLY_ROWS[1])?,
                _ => {
                    for (s, sh) in sh3[..n].iter().enumerate() {
                        check_base(&sh.0, sh.3, &sh.1, &format!("{}[{s}]", APPLY_ROWS[2]))?;
                    }
                }
            }
            Ok(rate)
        })
    };

    let up = [pass(0, false)?, pass(1, false)?, pass(2, false)?];
    let mu = mixed
        .as_ref()
        .map(|m| mixed_pass(&run, m, cap, false))
        .transpose()?;
    let md = mixed
        .as_ref()
        .map(|m| mixed_pass(&run, m, cap, true))
        .transpose()?;
    let (d3, d2, d1) = (pass(2, true)?, pass(1, true)?, pass(0, true)?);
    let down = [d1, d2, d3];

    let mode = if args.bench {
        format!("{} ms/point", args.millis)
    } else {
        format!("{SMOKE_OPS} ops/thread (smoke)")
    };
    let sock = sock0.map_or_else(|| "unknown".into(), |s| format!("socket {s}"));
    let (pin_s, lock_s) = (
        if cpus.is_empty() {
            "unpinned"
        } else {
            "pinned 1/core"
        },
        if args.lock { ", global --lock" } else { "" },
    );
    println!("applies/s ({CHAIN_LEN} stored + {CHAIN_LEN} removed = {BLOCKS_PER_CYCLE} blocks/cycle), {mode}, {cap} physical cores ({pin_s}), shared shards on {sock}{lock_s}");

    let (top, mut low, mut spread) = (counts.len() - 1, f64::INFINITY, 0.0);
    for (i, name) in APPLY_ROWS.iter().enumerate() {
        let (u, d) = (&up[i], &down[i]);
        let one = u[0].max(d[0]);
        let pct = |r: &[f64], k: usize| 100.0 * r[k] / (counts[k] as f64 * one);
        println!("{name}\n  threads    blocks/s up  blocks/s down  % linear up         down");
        for (k, &t) in counts.iter().enumerate() {
            let (uk, dk, pu, pd) = (u[k], d[k], pct(u, k), pct(d, k));
            println!("{t:>9} {uk:>14.0} {dk:>14.0} {pu:>12.2} {pd:>12.2}");
        }
        let (pu, pd) = (pct(u, top), pct(d, top));
        let (mean, diff) = ((pu + pd) / 2.0, (pu - pd).abs());
        if mean < low {
            (low, spread) = (mean, diff);
        }
    }

    if let (Some(MixedPass(r1u, rmu, pu)), Some(MixedPass(r1d, rmd, pd))) = (&mu, &md) {
        let (wc, mh) = (cap - READERS, 1 + 31.min(cap - READERS));
        let (o1, r1, rm, h) = (
            up[0][0].max(down[0][0]),
            r1u.max(*r1d),
            rmu.max(*rmd),
            format!("r %{mh}h"),
        );
        println!("{MIXED_ROW} (readers alone: 1h={r1u:.0}/{r1d:.0}, {mh}h={rmu:.0}/{rmd:.0} reads/s)\n  writers  w blocks/s up           down  w %lin up      down  w %alone   r reads/s up           down    r %1h {h:>9}");
        for (k, &w) in power_ladder(wc).iter().enumerate() {
            let ((wu, ru), (wd, rd)) = (pu[k], pd[k]);
            let wa = counts.iter().position(|&c| c == w).map_or_else(
                || format!("{:>9}", "-"),
                |i| format!("{:>9.2}", 50.0 * (wu + wd) / up[0][i].max(down[0][i])),
            );
            let (lu, ld, r1p, rmp) = (
                100.0 * wu / (w as f64 * o1),
                100.0 * wd / (w as f64 * o1),
                50.0 * (ru + rd) / r1,
                50.0 * (ru + rd) / rm,
            );
            println!("{w:>9} {wu:>14.0} {wd:>14.0} {lu:>10.2} {ld:>9.2} {wa} {ru:>14.0} {rd:>14.0} {r1p:>8.2} {rmp:>9.2}");
        }
    } else {
        println!("{MIXED_ROW}\nskipped: requires cap > {READERS}, have {cap}");
    }

    if args.bench {
        println!("RESULT metric=applies_scale value={low:.2} unit=percent_of_linear spread={spread:.2} threads={cap}");
    } else {
        println!("{SMOKE_OPS} ops/thread: smoke run complete, not a measure");
    }
    Ok(())
}

fn main() -> ExitCode {
    match run_bench() {
        Ok(()) => ExitCode::SUCCESS,
        Err(err) => {
            eprintln!("applies bench failed: {err}");
            ExitCode::FAILURE
        }
    }
}

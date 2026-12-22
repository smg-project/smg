//! NUMA-aware open-loop Mooncake replay benchmark on `ShardedChainIndex` (0 `unsafe`).
//!
//! Reads an `SMGMCK01` v1 corpus from `--trace` or `SMG_MOONCAKE_TRACE`, falling back to a
//! deterministic synthetic corpus when unset; reports exactness, latencies, drain, and `VmHWM`.
#![expect(clippy::print_stdout, reason = "bench prints metrics and RESULT")]
#![expect(clippy::print_stderr, reason = "bench prints failure diagnostics")]

use std::{
    collections::{BTreeMap, BTreeSet, HashSet},
    env,
    fs::{self, File},
    hint::{black_box, spin_loop},
    io::{self, BufReader, Read},
    path::{Path, PathBuf},
    process::{Command, ExitCode},
    sync::{Condvar, Mutex, PoisonError},
    thread,
    time::{Duration, Instant},
};

use anyhow::{anyhow, ensure, Context, Result};
use clap::{builder::RangedU64ValueParser, Parser, ValueEnum};
use kv_index::{
    compute_content_hash, request_prefix_hashes, ChainBlockMap, ContentHash, ReferenceIndexer,
    SequenceHash, ShardedChainIndex, StoredBlock,
};

const MAX_W: usize = 1024;

#[derive(Clone, Copy, PartialEq, Eq, ValueEnum)]
enum Placement {
    Unpinned,
    NumaLocal,
    NumaLocalAlloc,
}

#[derive(Clone, Copy, PartialEq, Eq, ValueEnum)]
enum QueryMode {
    AllShards,
    LocalFirst,
    ShardLocal,
}

#[derive(Parser)]
#[command(about = "NUMA-aware open-loop Mooncake replay on ShardedChainIndex")]
struct Args {
    #[arg(long)]
    trace: Option<PathBuf>,
    #[arg(long, value_enum, default_value = "numa-local")]
    placement: Placement,
    #[arg(long, value_enum, default_value = "all-shards")]
    query_mode: QueryMode,
    #[arg(long, default_value_t = 1, value_parser = RangedU64ValueParser::<usize>::new().range(1..=64))]
    shards: usize,
    #[arg(long, value_parser = RangedU64ValueParser::<usize>::new().range(1..))]
    lanes: Option<usize>,
    #[arg(long, allow_hyphen_values = true)]
    offered_rate: Option<f64>,
    #[arg(long)]
    exactness: bool,
    #[arg(long, hide = true)]
    bench: bool,
}

/// Cancellable start barrier: `(target, (arrived, start, aborted), condvar)`.
struct Gate(usize, Mutex<(usize, Option<Instant>, bool)>, Condvar);
impl Gate {
    fn abort(&self) {
        self.1.lock().unwrap_or_else(PoisonError::into_inner).2 = true;
        self.2.notify_all();
    }
    fn wait(&self) -> Option<Instant> {
        let mut s = self.1.lock().unwrap_or_else(PoisonError::into_inner);
        if !s.2 {
            s.0 += 1;
            if s.0 == self.0 {
                self.2.notify_all();
            }
            let r = self.2.wait_while(s, |s| s.1.is_none() && !s.2);
            s = r.unwrap_or_else(PoisonError::into_inner);
        }
        (!s.2).then_some(s.1).flatten()
    }
    fn release(&self) -> Option<Instant> {
        let s = self.1.lock().unwrap_or_else(PoisonError::into_inner);
        let r = self.2.wait_while(s, |s| s.0 < self.0 && !s.2);
        let mut s = r.unwrap_or_else(PoisonError::into_inner);
        (!s.2).then(|| {
            let now = Instant::now();
            s.1 = Some(now);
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

#[derive(Clone, Copy)]
enum Op {
    Q(usize, usize),
    S(Option<SequenceHash>, usize, usize),
    R(usize, usize),
    C,
}
type WKey = (u64, u32);
type Slabs = (Vec<ContentHash>, Vec<StoredBlock>, Vec<SequenceHash>);
type Corpus = (String, u64, usize, u64, Slabs, Vec<(u64, WKey, Op)>);
type LaneOut = (
    Vec<u64>,
    Vec<u64>,
    u64,
    usize,
    bool,
    Vec<(usize, u32, WKey)>,
);
type LaneJob = (usize, Option<usize>, Vec<(u64, WKey, Op)>, BTreeSet<WKey>);
type LaneEnv<'a> = (&'a [ShardedChainIndex], usize, &'a Corpus, QueryMode);
type CpuPlan = (Vec<Option<usize>>, Vec<Option<usize>>);
type IdMap = BTreeMap<WKey, u32>;
type Rev = BTreeMap<(usize, u32), WKey>;
type Shards = Vec<ShardedChainIndex>;

fn sh_of(xs: &[ShardedChainIndex], s: usize) -> (&ShardedChainIndex, usize) {
    xs.get(s).map_or((&xs[0], s), |i| (i, 0))
}

fn blk(s: u64, c: u64) -> StoredBlock {
    StoredBlock {
        seq_hash: SequenceHash(s),
        content_hash: ContentHash(c),
    }
}

fn le(b: &[u8]) -> u64 {
    b.iter().rev().fold(0, |a, &x| (a << 8) | u64::from(x))
}

fn rd_u64s(r: &mut BufReader<File>, m: usize) -> Result<Vec<u64>> {
    let mut n = [0u8; 8];
    r.read_exact(&mut n)?;
    let cnt = usize::try_from(le(&n)).context("ovf")?;
    let mut raw = vec![0u8; cnt.checked_mul(m * 8).context("ovf")?];
    r.read_exact(&mut raw)?;
    let cs = raw.as_chunks::<8>().0;
    Ok(cs.iter().map(|c| u64::from_le_bytes(*c)).collect())
}

fn load_smgmck01(path: &Path) -> Result<Corpus> {
    let mut r = BufReader::with_capacity(1 << 20, File::open(path)?);
    let mut h = [0u8; 120];
    r.read_exact(&mut h)?;
    ensure!(&h[0..8] == b"SMGMCK01" && le(&h[8..12]) == 1, "bad magic");
    let (ref_ns, workers) = (le(&h[16..24]).max(1), (le(&h[48..56]) as usize).max(1));
    let s0 = le(&h[88..96]).checked_add(le(&h[96..104])).context("ovf")?;
    let want = s0.checked_add(le(&h[104..112])).context("ovf")?;
    let plen = le(&h[112..120]);
    let got = io::copy(&mut r.by_ref().take(plen), &mut io::sink())?;
    ensure!(got == plen, "truncated path");
    let hs: Vec<_> = rd_u64s(&mut r, 1)?.into_iter().map(ContentHash).collect();
    let br = rd_u64s(&mut r, 2)?;
    let b2 = br.as_chunks::<2>().0;
    let bs: Vec<_> = b2.iter().map(|&[s, c]| blk(s, c)).collect();
    let rs: Vec<_> = rd_u64s(&mut r, 1)?.into_iter().map(SequenceHash).collect();
    let mut nb = [0u8; 8];
    r.read_exact(&mut nb)?;
    let (nops, mut bops, mut prev) = (usize::try_from(le(&nb)).context("ovf")?, 0u64, 0u64);
    let (mut ops, mut p, mut b) = (Vec::with_capacity(nops), [0u8; 21], [0u8; 38]);
    for exp in 0..nops {
        r.read_exact(&mut p)?;
        let (id, dl) = (le(&p[0..4]) as usize, le(&p[4..12]));
        let (wid, k) = (le(&p[12..20]), p[20] as usize);
        ensure!(id == exp && (exp == 0 || dl >= prev) && k < 4, "bad op");
        prev = dl;
        r.read_exact(&mut b[..[12, 38, 24, 12][k]])?;
        let (sl, cap) = (
            &b[[0, 26, 12, 0][k]..],
            [hs.len(), bs.len(), rs.len(), 0][k],
        );
        let (s, l): (usize, usize) = match k {
            3 => (0, 0),
            _ => (le(&sl[..8]).try_into()?, le(&sl[8..12]) as usize),
        };
        ensure!(s.checked_add(l).is_some_and(|e| e <= cap), "slab OOB");
        let dp = if k == 0 { 0 } else { le(&b[..4]) as u32 };
        let par = (k == 1 && b[12] != 0).then_some(SequenceHash(le(&b[13..21])));
        let op = [Op::Q(s, l), Op::S(par, s, l), Op::R(s, l), Op::C][k];
        bops = bops.checked_add(l as u64).context("ovf")?;
        ops.push((dl, (wid, dp), op));
    }
    ensure!(bops == want, "totals mismatch");
    let src = path.display().to_string();
    Ok((src, ref_ns, workers, bops, (hs, bs, rs), ops))
}

fn synthetic(workers: usize, reqs: usize) -> Corpus {
    let (mut hs, mut bs, mut rs, mut ops) = (vec![], vec![], vec![], vec![]);
    let (mut live, mut bops, ref_ns) = (vec![Vec::new(); workers], 0u64, 100_000_000u64);
    for r in 0..reqs {
        let (w, g) = ((r * 7 + 3) % workers, (r / 8) as u32 % 16);
        let dl = (r as u64 * ref_ns) / reqs.max(1) as u64;
        let mk = |p| compute_content_hash(&[if p < 8 { g } else { r as u32 + 16 }, p]);
        let req: Vec<_> = (0..24u32).map(mk).collect();
        let seqs = request_prefix_hashes(&req);
        ops.push((dl, (w as u64, 0), Op::Q(hs.len(), 24)));
        hs.extend_from_slice(&req);
        if !live[w].is_empty() {
            let n = live[w].len();
            ops.push((dl, (w as u64, 0), Op::R(rs.len(), n)));
            rs.extend(live[w].drain(..).rev());
            bops += n as u64;
        }
        ops.push((dl, (w as u64, 0), Op::S(None, bs.len(), 24)));
        bs.extend(req.iter().zip(&seqs).map(|(&c, &s)| blk(s.0, c.0)));
        live[w].extend_from_slice(&seqs);
        bops += 48;
    }
    let src = format!("synthetic({workers}w,{reqs}r)");
    (src, ref_ns, workers, bops, (hs, bs, rs), ops)
}

fn proc_val(prefix: &str) -> String {
    let st = fs::read_to_string("/proc/self/status").unwrap_or_default();
    let v = st.lines().find_map(|l| l.strip_prefix(prefix));
    v.unwrap_or("").trim().to_owned()
}

fn discover_sockets() -> Vec<Vec<usize>> {
    let (mut socks, mut seen) = (BTreeMap::<usize, Vec<usize>>::new(), HashSet::new());
    for part in proc_val("Cpus_allowed_list:").split(',') {
        let (a, b) = part.trim().split_once('-').unwrap_or((part, part));
        if let (Ok(lo), Ok(hi)) = (a.parse::<usize>(), b.parse::<usize>()) {
            for cpu in lo..=hi {
                let t = |f| {
                    let p = format!("/sys/devices/system/cpu/cpu{cpu}/topology/{f}");
                    fs::read_to_string(p).ok()?.trim().parse::<usize>().ok()
                };
                if let (Some(s), Some(c)) = (t("physical_package_id"), t("core_id")) {
                    if seen.insert((s, c)) {
                        socks.entry(s).or_default().push(cpu);
                    }
                }
            }
        }
    }
    socks.into_values().collect()
}

fn pin(cpu: usize) -> bool {
    let link = fs::read_link("/proc/thread-self").ok();
    let tid = link.and_then(|p| p.file_name()?.to_str().map(str::to_owned));
    let a = cpu.to_string();
    let run = |id: String| Command::new("taskset").args(["-cp", &a, &id]).output();
    tid.is_some_and(|id| run(id).is_ok_and(|o| o.status.success()))
}

fn plan_cpus(socks: &[Vec<usize>], sh: usize, lanes: usize, on: bool) -> CpuPlan {
    if !on || socks.is_empty() || socks.iter().map(Vec::len).sum::<usize>() < lanes {
        return (vec![None; sh], vec![None; lanes]);
    }
    let (lps, ns, mut cur) = (lanes / sh, socks.len(), vec![0; socks.len()]);
    let (mut sc, mut lc) = (Vec::with_capacity(sh), Vec::with_capacity(lanes));
    for s in 0..sh {
        let mut got = Vec::with_capacity(lps);
        for k in (0..ns).map(|d| (s + d) % ns) {
            let take = (lps - got.len()).min(socks[k].len() - cur[k]);
            got.extend_from_slice(&socks[k][cur[k]..cur[k] + take]);
            cur[k] += take;
        }
        sc.push(got.first().copied());
        lc.extend(got.into_iter().map(Some));
    }
    (sc, lc)
}

fn build_index(sh: usize, mw: usize, pm: Placement, c: &[Option<usize>]) -> Result<(Shards, bool)> {
    let mk = |n, cpu: Option<usize>| -> Result<(ShardedChainIndex, bool)> {
        let (ok, idx, b) = (
            cpu.is_some_and(pin),
            ShardedChainIndex::new(n, mw),
            [blk(1, 1)],
        );
        for s in 0..n {
            let (w, mut m) = (
                idx.intern_worker_in(s, &format!("warm-{s}"))?,
                ChainBlockMap::default(),
            );
            idx.apply_stored(w, &b, None, &mut m)?;
            idx.remove_worker(w, m);
        }
        Ok((idx, ok))
    };
    let jobs: Vec<_> = match pm {
        Placement::Unpinned => vec![(sh, None)],
        Placement::NumaLocal => vec![(sh, c.first().copied().flatten())],
        Placement::NumaLocalAlloc => (0..sh).map(|s| (1, c.get(s).copied().flatten())).collect(),
    };
    // Build on scoped threads so main's affinity stays untouched and shard slabs fault locally.
    thread::scope(|sc| {
        let hs: Vec<_> = jobs
            .into_iter()
            .map(|(n, x)| sc.spawn(move || mk(n, x)))
            .collect();
        hs.into_iter()
            .try_fold((Vec::with_capacity(sh), true), |(mut out, ok), h| {
                let (idx, p) = h.join().ok().context("panic")??;
                out.push(idx);
                Ok((out, ok && p))
            })
    })
}

fn check_exact(xs: &[ShardedChainIndex], c: &Corpus, rev: &Rev, ids: &IdMap) -> Result<usize> {
    let mut r = ReferenceIndexer::new();
    for &(_, wk, op) in &c.5 {
        match op {
            Op::Q(..) => {}
            Op::S(p, s, l) => r.apply_stored(ids[&wk], &c.4 .1[s..s + l], p)?,
            Op::R(s, l) => r.apply_removed(ids[&wk], &c.4 .2[s..s + l]),
            Op::C => r.apply_cleared(ids[&wk]),
        }
    }
    let mut got = BTreeSet::new();
    for (i, idx) in xs.iter().enumerate() {
        for (w, pos, ch, sh) in idx.debug_blocks() {
            let s = [i, ShardedChainIndex::shard_of(w)][usize::from(xs.len() == 1)];
            let wk = rev.get(&(s, w)).context("unmapped")?;
            got.insert((*ids.get(wk).context("unmapped")?, pos, ch, sh));
        }
    }
    ensure!(got == r.blocks(), "live block mismatch");
    Ok(got.len())
}

fn run_lane(job: LaneJob, env: LaneEnv<'_>, gate: &Gate) -> Result<Option<LaneOut>> {
    let (shard, cpu, ops, ws) = job;
    let mut g = AbortGuard(gate, true);
    let pinned = cpu.is_some_and(pin);
    let (sh, sl) = sh_of(env.0, shard);
    let mut wmap = BTreeMap::new();
    for cw in ws {
        let id = sh.intern_worker_in(sl, &format!("w-{}-dp-{}", cw.0, cw.1))?;
        wmap.insert(cw, (id, ChainBlockMap::default()));
    }
    let n_ops = ops.len();
    let (mut ll, mut al, mut rej) = (Vec::with_capacity(n_ops / 2), Vec::with_capacity(n_ops), 0);
    let Some(start) = gate.wait() else {
        g.1 = false;
        return Ok(None);
    };
    g.1 = false;
    for &(target, wk, op) in &ops {
        while let Some(rem) = target
            .checked_sub(start.elapsed().as_nanos() as u64)
            .filter(|&r| r > 0)
        {
            if rem > 250_000 {
                thread::sleep(Duration::from_nanos(rem - 150_000));
            }
            spin_loop();
        }
        let t0 = Instant::now();
        if let Op::Q(s, l) = op {
            let (hs, mut n) = (&env.2 .4 .0[s..s + l], 0usize);
            if env.3 == QueryMode::AllShards && env.0.len() == 1 {
                env.0[0].score_into(hs, |c| c.0, false, |_, _| n += 1);
            } else {
                let (st, cnt) = [(0, env.1), (shard, env.1), (shard, 1)][env.3 as usize];
                for k in 0..cnt {
                    let (i, u) = sh_of(env.0, (st + k) % env.1);
                    i.score_shard_into(u, hs, |c| c.0, false, |_, _| n += 1);
                }
            }
            black_box(n);
            ll.push(t0.elapsed().as_nanos() as u64);
            continue;
        }
        let (id, m) = wmap.get_mut(&wk).context("worker")?;
        match op {
            Op::S(p, s, l) => {
                rej += usize::from(sh.apply_stored(*id, &env.2 .4 .1[s..s + l], p, m).is_err());
            }
            Op::R(s, l) => sh.apply_removed(*id, &env.2 .4 .2[s..s + l], m),
            Op::C => sh.apply_cleared(*id, m),
            Op::Q(..) => {}
        }
        al.push(t0.elapsed().as_nanos() as u64);
    }
    let fin = start.elapsed().as_nanos() as u64;
    let ids = wmap.into_iter().map(|(c, (i, _))| (shard, i, c)).collect();
    Ok(Some((ll, al, fin, rej, pinned, ids)))
}

fn run_bench() -> Result<()> {
    let args = Args::parse();
    let shards = args.shards;
    let env_tr = env::var("SMG_MOONCAKE_TRACE").ok().map(PathBuf::from);
    let trace = args.trace.or(env_tr).filter(|p| !p.as_os_str().is_empty());
    let corpus = match trace {
        Some(p) => load_smgmck01(&p)?,
        None if args.bench => synthetic(64, 4096),
        None => synthetic(16, 640),
    };
    let socks = discover_sockets();
    let phys: usize = socks.iter().map(Vec::len).sum();
    let def_l = if args.bench { phys } else { 4.min(phys) }.max(shards);
    let lanes = (args.lanes.unwrap_or(def_l).max(shards) / shards) * shards;
    let lps = lanes / shards;
    let win_ns = match args.offered_rate {
        Some(r) if !r.is_finite() => return Err(anyhow!("non-finite --offered-rate")),
        Some(r) if r <= 0.0 => 0,
        Some(r) => ((corpus.3 as f64 / r) * 1e9).round() as u64,
        None if !args.bench => 0,
        None => corpus.1,
    };
    let (mut l_ops, mut l_ws, mut ev_slots) = (
        vec![vec![]; lanes],
        vec![BTreeSet::new(); lanes],
        IdMap::new(),
    );
    for &(dl, wk, op) in &corpus.5 {
        let t = (win_ns > 0).then(|| ((dl as u128 * win_ns as u128) / corpus.1 as u128) as u64);
        let l = if matches!(op, Op::Q(..)) {
            (wk.0 as usize) % lanes
        } else {
            let next = u32::try_from(ev_slots.len()).context("worker overflow")?;
            let slot = *ev_slots.entry(wk).or_insert(next) as usize;
            let l = (slot % shards) * lps + (slot / shards) % lps;
            l_ws[l].insert(wk);
            l
        };
        l_ops[l].push((t.unwrap_or(0), wk, op));
    }
    let sw = |s| l_ws[s * lps..(s + 1) * lps].iter().map(BTreeSet::len).sum();
    let peak_ws: usize = (0..shards).map(sw).max().unwrap_or(0);
    ensure!(
        peak_ws <= MAX_W,
        "shard has {peak_ws} workers (max {MAX_W})"
    );
    let pin_req = args.placement != Placement::Unpinned && !socks.is_empty() && phys >= lanes;
    let (scpus, lcpus) = plan_cpus(&socks, shards, lanes, pin_req);
    let max_w = peak_ws.clamp(256, MAX_W);
    let (idxs, build_pinned) = build_index(shards, max_w, args.placement, &scpus)?;
    let gate = Gate(lanes, Mutex::new((0, None, false)), Condvar::new());
    let (mut ll, mut al, mut rev, mut max_fin, mut rej) =
        (vec![], vec![], BTreeMap::new(), 0u64, 0usize);
    let mut all_pinned = pin_req && build_pinned;
    let env = (idxs.as_slice(), shards, &corpus, args.query_mode);
    thread::scope(|scope| -> Result<()> {
        let mut hs = Vec::with_capacity(lanes);
        for (l, ((ops, ws), cpu)) in l_ops.into_iter().zip(l_ws).zip(lcpus).enumerate() {
            let g = &gate;
            let f = move || run_lane((l / lps, cpu, ops, ws), env, g);
            match thread::Builder::new().spawn_scoped(scope, f) {
                Ok(h) => hs.push(h),
                Err(e) => {
                    gate.abort();
                    for h in hs {
                        let _ = h.join();
                    }
                    return Err(e.into());
                }
            }
        }
        let rel = gate.release();
        let mut err = None;
        for h in hs {
            match h.join() {
                Ok(Ok(Some((l1, a1, fin, rj, p, ids)))) => {
                    ll.extend(l1);
                    al.extend(a1);
                    (max_fin, rej, all_pinned) = (max_fin.max(fin), rej + rj, all_pinned && p);
                    rev.extend(ids.into_iter().map(|(s, id, cw)| ((s, id), cw)));
                }
                Ok(Ok(None)) => {}
                Ok(Err(e)) => _ = err.get_or_insert(e),
                Err(_) => _ = err.get_or_insert_with(|| anyhow!("lane panicked")),
            }
        }
        err.map_or(Ok(()), Err)?;
        ensure!(rel.is_some(), "start gate aborted");
        Ok(())
    })?;
    ensure!(rej == 0, "rejected {rej} events");
    // Sample VmHWM before check_exact so ReferenceIndexer allocations do not inflate RSS.
    let hs = proc_val("VmHWM:");
    let k = hs.split_whitespace().next().unwrap_or("0");
    let hwm = k.parse::<f64>().unwrap_or(0.0) / 1024.0;
    let st = |i: &ShardedChainIndex| i.stats().arena_chunk_bytes + i.stats().slab_bytes;
    let idx_b: usize = idxs.iter().map(st).sum();
    let exact = if args.exactness || !args.bench || corpus.5.len() <= 100_000 {
        let live = check_exact(&idxs, &corpus, &rev, &ev_slots)?;
        format!("exactness ok (live={live})")
    } else {
        "exactness skipped".into()
    };
    ll.sort_unstable();
    al.sort_unstable();
    let pct = |s: &[u64], n: usize, d: usize| {
        let i = s.len().saturating_mul(n).div_ceil(d).saturating_sub(1);
        s.get(i).map_or(0.0, |&v| v as f64 / 1e3)
    };
    let achieved = corpus.3 as f64 / (max_fin.max(1) as f64 / 1e9);
    let offered = if win_ns > 0 {
        corpus.3 as f64 * 1e9 / win_ns as f64
    } else {
        0.0
    };
    let drain_ms = max_fin.saturating_sub(win_ns) as f64 / 1e6;
    let kept_up =
        win_ns > 0 && max_fin <= win_ns.saturating_mul(110) / 100 && achieved >= offered * 0.99;
    let (lp50, lp99, lp999) = (pct(&ll, 50, 100), pct(&ll, 99, 100), pct(&ll, 999, 1000));
    let (ap50, ap99, ap999) = (pct(&al, 50, 100), pct(&al, 99, 100), pct(&al, 999, 1000));
    let place = ["unpinned", "numa-local", "numa-local-alloc"][args.placement as usize];
    let qmode = ["all-shards", "local-first", "shard-local"][args.query_mode as usize];
    println!("source={} sockets={} lanes={} pin={} shards={} placement={place} query_mode={qmode} offered={:.2}M achieved={:.2}M block_ops/s kept_up={} drain_ms={:.2} lookup_us(p50={lp50:.2},p99={lp99:.2},p99.9={lp999:.2}) apply_us(p50={ap50:.2},p99={ap99:.2},p99.9={ap999:.2}) vm_hwm_mib={hwm:.1} index_mib={:.1} {exact}", corpus.0, socks.len(), lanes, all_pinned, shards, offered / 1e6, achieved / 1e6, kept_up, drain_ms, idx_b as f64 / 1_048_576.0);
    if args.bench {
        println!("RESULT metric=mooncake_replay_block_ops_per_sec value={achieved:.0} unit=block_ops_per_sec shards={shards} placement={place} kept_up={kept_up} lookup_p99_us={lp99:.2} apply_p99_us={ap99:.2} drain_ms={drain_ms:.2} vm_hwm_mib={hwm:.1}");
    }
    Ok(())
}

fn main() -> ExitCode {
    if let Err(e) = run_bench() {
        eprintln!("mooncake_numa_replay failed: {e}");
        return ExitCode::FAILURE;
    }
    ExitCode::SUCCESS
}

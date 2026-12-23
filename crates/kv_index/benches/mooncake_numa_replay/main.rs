//! NUMA-aware open-loop Mooncake replay benchmark on `ShardedChainIndex` (0 `unsafe`).
//!
//! Reads an `SMGMCK01` v1 corpus from `--trace` or `SMG_MOONCAKE_TRACE`, falling back to a
//! deterministic synthetic corpus when unset; reports exactness, latencies, drain, and `VmHWM`.
#![expect(clippy::print_stdout, reason = "bench prints metrics and RESULT")]
#![expect(clippy::print_stderr, reason = "bench prints failure diagnostics")]

mod corpus;
mod numa;
mod report;

use std::{
    collections::{BTreeMap, BTreeSet},
    env, fmt,
    hint::{black_box, spin_loop},
    path::PathBuf,
    process::ExitCode,
    sync::{
        atomic::{AtomicBool, AtomicUsize, Ordering},
        Condvar, Mutex, OnceLock, PoisonError,
    },
    thread,
    time::{Duration, Instant},
};

use anyhow::{anyhow, bail, ensure, Context, Result};
use clap::{builder::RangedU64ValueParser, Parser, ValueEnum};
use corpus::{
    blk, load_smgmck01, resolve_trace_path, roundtrip_temp, scale_deadline_ns, self_test_loader,
    synthetic, truncate_corpus, validate_timed_corpus, Corpus, CorpusOp, OpKind, WorkerKey,
};
use kv_index::{
    compute_content_hash, request_prefix_hashes, ApplyError, ChainBlockMap, ContentHash,
    ReferenceIndexer, SequenceHash, ShardedChainIndex,
};
use numa::{
    apply_pin, build_index, discover_numa_nodes, max_local_lps, plan_numa_cpus, read_vm_hwm_mib,
    self_test_numa_plan, CpuPlan, Placement,
};
use report::{
    compute_paced_metrics, format_exactness_verdict, format_result, format_summary,
    self_test_report, summarize_latencies, ReportView,
};

const MAX_W: usize = 1024;
const AUTO_EXACTNESS_MAX_OPS: usize = 100_000;
const MAX_EXACT_QUERIES: usize = 1024;
const TAIL_EXACT_QUERIES: usize = 256;

#[derive(Clone, Copy, PartialEq, Eq, ValueEnum)]
enum QueryMode {
    /// Score every shard on each lookup.
    AllShards,
    /// Score every shard on each lookup, starting with the lane's own shard.
    LocalFirst,
    /// Score only the lane's own shard (partial answers; misses workers on other shards).
    ShardLocal,
}

impl QueryMode {
    fn as_str(self) -> &'static str {
        match self {
            Self::AllShards => "all-shards",
            Self::LocalFirst => "local-first",
            Self::ShardLocal => "shard-local",
        }
    }
}

#[derive(Parser)]
#[command(about = "NUMA-aware open-loop Mooncake replay on ShardedChainIndex")]
struct Args {
    /// Path to an SMGMCK01 v1 corpus (overrides SMG_MOONCAKE_TRACE; synthetic if unset).
    #[arg(long)]
    trace: Option<PathBuf>,
    /// NUMA placement mode (refused under --bench if single-node pinning cannot be satisfied).
    #[arg(long, value_enum, default_value = "numa-local")]
    placement: Placement,
    /// Lookup traversal across shards.
    #[arg(long, value_enum, default_value = "all-shards")]
    query_mode: QueryMode,
    /// Number of index shards (1..=64).
    #[arg(long, default_value_t = 1, value_parser = RangedU64ValueParser::<usize>::new().range(1..=64))]
    shards: usize,
    /// Total worker lanes (rounded down to a multiple of --shards; min --shards).
    #[arg(long, value_parser = RangedU64ValueParser::<usize>::new().range(1..))]
    lanes: Option<usize>,
    /// Offered rate in block ops/s (<= 0 runs uncapped; default paces --bench to corpus window).
    #[arg(long, allow_hyphen_values = true)]
    offered_rate: Option<f64>,
    /// Limit replay to the first N corpus ops after validating the full corpus.
    #[arg(long, value_parser = RangedU64ValueParser::<usize>::new().range(1..))]
    max_ops: Option<usize>,
    /// Force full ReferenceIndexer block and lookup parity check (auto-enabled up to 100,000 ops).
    #[arg(long)]
    exactness: bool,
    /// Run built-in self-tests and the synthetic smoke replay, ignoring SMG_MOONCAKE_TRACE.
    #[arg(long, conflicts_with_all = ["bench", "trace"])]
    self_test: bool,
    /// Passed by cargo bench; without it runs self-tests and a short smoke pass with no RESULT.
    #[arg(long, hide = true)]
    bench: bool,
}

struct GateState {
    arrived: usize,
    start: Option<Instant>,
    aborted: bool,
}

struct Gate {
    target: usize,
    state: Mutex<GateState>,
    cv: Condvar,
}

impl Gate {
    fn new(target: usize) -> Self {
        Self {
            target,
            state: Mutex::new(GateState {
                arrived: 0,
                start: None,
                aborted: false,
            }),
            cv: Condvar::new(),
        }
    }

    fn abort(&self) {
        self.state
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .aborted = true;
        self.cv.notify_all();
    }

    fn wait(&self) -> Option<Instant> {
        let mut s = self.state.lock().unwrap_or_else(PoisonError::into_inner);
        if !s.aborted {
            s.arrived += 1;
            if s.arrived == self.target {
                self.cv.notify_all();
            }
            let r = self.cv.wait_while(s, |s| s.start.is_none() && !s.aborted);
            s = r.unwrap_or_else(PoisonError::into_inner);
        }
        (!s.aborted).then_some(s.start).flatten()
    }

    fn release(&self) -> Option<Instant> {
        let s = self.state.lock().unwrap_or_else(PoisonError::into_inner);
        let r = self
            .cv
            .wait_while(s, |s| s.arrived < self.target && !s.aborted);
        let mut s = r.unwrap_or_else(PoisonError::into_inner);
        (!s.aborted).then(|| {
            let now = Instant::now();
            s.start = Some(now);
            self.cv.notify_all();
            now
        })
    }
}

#[repr(align(64))]
struct LaneQueue {
    published: AtomicUsize,
    waiting: AtomicBool,
    thread: OnceLock<thread::Thread>,
}

impl LaneQueue {
    fn new() -> Self {
        Self {
            published: AtomicUsize::new(0),
            waiting: AtomicBool::new(false),
            thread: OnceLock::new(),
        }
    }

    fn register(&self) {
        let _ = self.thread.set(thread::current());
    }

    fn publish(&self, count: usize) {
        self.published.store(count, Ordering::SeqCst);
        if self.waiting.load(Ordering::SeqCst) {
            if let Some(t) = self.thread.get() {
                t.unpark();
            }
        }
    }

    fn wake(&self) {
        if let Some(t) = self.thread.get() {
            t.unpark();
        }
    }
}

struct AbortGuard<'a> {
    gate: &'a Gate,
    aborted: &'a AtomicBool,
    queues: &'a [LaneQueue],
    armed: bool,
}

impl Drop for AbortGuard<'_> {
    fn drop(&mut self) {
        if self.armed {
            self.aborted.store(true, Ordering::SeqCst);
            self.gate.abort();
            for q in self.queues {
                q.wake();
            }
        }
    }
}

struct LaneOp {
    op_id: u32,
    worker: WorkerKey,
    kind: OpKind,
}

struct LaneJob {
    lane: usize,
    shard: usize,
    cpu: Option<usize>,
    ops: Vec<LaneOp>,
    workers: BTreeSet<WorkerKey>,
}

struct LaneEnv<'a> {
    indexes: &'a [ShardedChainIndex],
    shards: usize,
    corpus: &'a Corpus,
    query_mode: QueryMode,
    strict_pin: bool,
    queues: &'a [LaneQueue],
    aborted: &'a AtomicBool,
}

struct PublishStep {
    target_ns: u64,
    q_start: u32,
    q_end: u32,
    e_start: u32,
    e_end: u32,
}

struct Schedule {
    lane_ops: Vec<Vec<LaneOp>>,
    lane_workers: Vec<BTreeSet<WorkerKey>>,
    ev_slots: BTreeMap<WorkerKey, u32>,
    steps: Vec<PublishStep>,
    updates: Vec<(u32, u32)>,
}

enum EventFailure {
    Store(ApplyError),
    RemovalCleared,
}

impl fmt::Display for EventFailure {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Store(err) => write!(f, "{err}"),
            Self::RemovalCleared => {
                f.write_str("removal hit index capacity cap and cleared worker cache")
            }
        }
    }
}

fn check_removal_with(
    map: &mut ChainBlockMap,
    apply: impl FnOnce(&mut ChainBlockMap),
) -> Option<EventFailure> {
    let cap_before = map.capacity();
    apply(map);
    (cap_before > 0 && map.capacity() == 0).then_some(EventFailure::RemovalCleared)
}

struct LaneOut {
    lookup_ns: Vec<u64>,
    apply_ns: Vec<u64>,
    last_done_ns: Option<u64>,
    max_query_score: u32,
    rejected: usize,
    first_err: Option<(u32, WorkerKey, EventFailure)>,
    pinned: bool,
    pin_err: Option<String>,
    worker_ids: Vec<(usize, u32, WorkerKey)>,
}

struct IssuerOut {
    span_ns: u64,
    pinned: bool,
    pin_err: Option<String>,
}

struct ReplayConfig<'a> {
    shards: usize,
    lanes: usize,
    win_ns: u64,
    query_mode: QueryMode,
    placement: Placement,
    plan: &'a CpuPlan,
    pin_req: bool,
    strict_pin: bool,
}

struct ReplayStats {
    lookup_ns: Vec<u64>,
    apply_ns: Vec<u64>,
    issue_span_ns: u64,
    max_fin_ns: u64,
    max_query_score: u32,
    rejected: usize,
    first_err: Option<(u32, WorkerKey, EventFailure)>,
    all_pinned: bool,
    pin_err: Option<String>,
    rev: BTreeMap<(usize, u32), WorkerKey>,
    ev_slots: BTreeMap<WorkerKey, u32>,
}

struct ExactnessSummary {
    live_blocks: usize,
    checked_queries: usize,
    total_queries: usize,
    matched_queries: usize,
}

fn elapsed_ns(start: Instant) -> u64 {
    start.elapsed().as_nanos().min(u64::MAX as u128) as u64
}

fn sh_of(xs: &[ShardedChainIndex], s: usize) -> (&ShardedChainIndex, usize) {
    xs.get(s).map_or((&xs[0], s), |i| (i, 0))
}

struct ExactCtx<'a> {
    indexes: &'a [ShardedChainIndex],
    shards: usize,
    lanes: usize,
    query_mode: QueryMode,
    corpus: &'a Corpus,
    rev: &'a BTreeMap<(usize, u32), WorkerKey>,
    ids: &'a BTreeMap<WorkerKey, u32>,
    check_all_queries: bool,
}

fn score_query(
    indexes: &[ShardedChainIndex],
    shards: usize,
    query_mode: QueryMode,
    lane_shard: usize,
    hs: &[ContentHash],
    mut on_score: impl FnMut(usize, u32, u32),
) {
    if query_mode == QueryMode::AllShards && indexes.len() == 1 {
        indexes[0].score_into(
            hs,
            |c| c.0,
            false,
            |w, score| {
                on_score(ShardedChainIndex::shard_of(w), w, score);
            },
        );
    } else {
        let (first, count) = match query_mode {
            QueryMode::AllShards => (0, shards),
            QueryMode::LocalFirst => (lane_shard, shards),
            QueryMode::ShardLocal => (lane_shard, 1),
        };
        for k in 0..count {
            let shard = (first + k) % shards;
            let (idx, local_shard) = sh_of(indexes, shard);
            idx.score_shard_into(
                local_shard,
                hs,
                |c| c.0,
                false,
                |w, score| {
                    on_score(shard, w, score);
                },
            );
        }
    }
}

fn select_query_indices(total: usize) -> Vec<usize> {
    if total <= MAX_EXACT_QUERIES {
        return (0..total).collect();
    }
    let head_end = total - TAIL_EXACT_QUERIES;
    let head_budget = MAX_EXACT_QUERIES - TAIL_EXACT_QUERIES;
    let mut out = Vec::with_capacity(MAX_EXACT_QUERIES);
    for k in 0..head_budget {
        out.push((k * head_end) / head_budget);
    }
    out.extend(head_end..total);
    out
}

fn check_lookup_parity(
    ctx: &ExactCtx<'_>,
    r: &ReferenceIndexer,
    worker_shard: &BTreeMap<u32, usize>,
) -> Result<(usize, usize, usize)> {
    let lps = ctx.lanes / ctx.shards;
    let query_ops: Vec<(usize, usize, usize)> = ctx
        .corpus
        .ops
        .iter()
        .filter_map(|op| match op.kind {
            OpKind::Query { start, len } => {
                let lane_shard = ((op.worker.worker as usize) % ctx.lanes) / lps;
                Some((lane_shard, start, len))
            }
            _ => None,
        })
        .collect();
    let check_one = |lane_shard: usize, hs: &[ContentHash]| -> Result<bool> {
        let expected = r.find_matches(hs);
        let run = |mode: QueryMode, target_shard: usize, want: &BTreeMap<u32, u32>| -> Result<()> {
            let mut got = BTreeMap::new();
            let mut err_msg = None;
            score_query(
                ctx.indexes,
                ctx.shards,
                mode,
                target_shard,
                hs,
                |shard, raw_w, score| {
                    if err_msg.is_some() {
                        return;
                    }
                    let Some(ref_id) = ctx
                        .rev
                        .get(&(shard, raw_w))
                        .and_then(|wk| ctx.ids.get(wk))
                        .copied()
                    else {
                        err_msg = Some(format!(
                            "lookup returned unmapped worker (shard={shard}, id={raw_w})"
                        ));
                        return;
                    };
                    if got.insert(ref_id, score).is_some() {
                        err_msg = Some(format!(
                            "lookup returned duplicate worker (shard={shard}, id={raw_w}, ref={ref_id})"
                        ));
                    }
                },
            );
            if let Some(msg) = err_msg {
                bail!("{msg}");
            }
            ensure!(
                &got == want,
                "lookup score mismatch (mode={}, shard={target_shard}): got={got:?}, expected={want:?}",
                mode.as_str()
            );
            Ok(())
        };
        match ctx.query_mode {
            QueryMode::AllShards | QueryMode::LocalFirst => {
                run(ctx.query_mode, lane_shard, &expected)?;
            }
            QueryMode::ShardLocal => {
                for s in 0..ctx.shards {
                    let want_shard: BTreeMap<u32, u32> = expected
                        .iter()
                        .filter(|&(&ref_id, _)| worker_shard.get(&ref_id).copied() == Some(s))
                        .map(|(&k, &v)| (k, v))
                        .collect();
                    run(QueryMode::ShardLocal, s, &want_shard)?;
                }
            }
        }
        Ok(!expected.is_empty())
    };
    let mut checked = 0usize;
    let mut matched = 0usize;
    let total;
    if query_ops.is_empty() {
        let roots: Vec<(usize, usize)> = ctx
            .corpus
            .ops
            .iter()
            .filter_map(|op| match op.kind {
                OpKind::Stored {
                    parent: None,
                    start,
                    len,
                } if len > 0 => Some((start, len)),
                _ => None,
            })
            .collect();
        total = roots.len();
        let skip = if ctx.check_all_queries {
            0
        } else {
            roots.len().saturating_sub(64)
        };
        let mut probe = Vec::new();
        for &(start, len) in &roots[skip..] {
            probe.clear();
            probe.extend(
                ctx.corpus.stored_blocks[start..start + len]
                    .iter()
                    .map(|b| b.content_hash),
            );
            if check_one(0, &probe)? {
                matched += 1;
            }
            checked += 1;
        }
    } else {
        total = query_ops.len();
        let mut verify = |idx: usize| -> Result<()> {
            let (lane_shard, start, len) = query_ops[idx];
            if check_one(lane_shard, &ctx.corpus.query_hashes[start..start + len])? {
                matched += 1;
            }
            checked += 1;
            Ok(())
        };
        if ctx.check_all_queries {
            for idx in 0..total {
                verify(idx)?;
            }
        } else {
            for idx in select_query_indices(total) {
                verify(idx)?;
            }
        }
    }
    Ok((checked, total, matched))
}

fn check_exact(ctx: &ExactCtx<'_>) -> Result<ExactnessSummary> {
    let mut r = ReferenceIndexer::new();
    for op in &ctx.corpus.ops {
        match op.kind {
            OpKind::Query { .. } => {}
            OpKind::Stored { parent, start, len } => {
                let id = *ctx
                    .ids
                    .get(&op.worker)
                    .context("unmapped reference worker")?;
                r.apply_stored(id, &ctx.corpus.stored_blocks[start..start + len], parent)?;
            }
            OpKind::Removed { start, len } => {
                let id = *ctx
                    .ids
                    .get(&op.worker)
                    .context("unmapped reference worker")?;
                r.apply_removed(id, &ctx.corpus.removed_hashes[start..start + len]);
            }
            OpKind::Cleared => {
                let id = *ctx
                    .ids
                    .get(&op.worker)
                    .context("unmapped reference worker")?;
                r.apply_cleared(id);
            }
        }
    }
    let mut worker_shard = BTreeMap::new();
    for (&(s, _), wk) in ctx.rev {
        let ref_id = *ctx.ids.get(wk).context("unmapped reference worker")?;
        worker_shard.insert(ref_id, s);
    }
    let mut got = BTreeSet::new();
    for (i, idx) in ctx.indexes.iter().enumerate() {
        for (w, pos, ch, sh) in idx.debug_blocks() {
            let s = if ctx.indexes.len() == 1 {
                ShardedChainIndex::shard_of(w)
            } else {
                i
            };
            let wk = ctx.rev.get(&(s, w)).context("unmapped worker in index")?;
            got.insert((
                *ctx.ids.get(wk).context("unmapped reference worker")?,
                pos,
                ch,
                sh,
            ));
        }
    }
    ensure!(got == r.blocks(), "live block mismatch");
    let (checked_queries, total_queries, matched_queries) =
        check_lookup_parity(ctx, &r, &worker_shard)?;
    Ok(ExactnessSummary {
        live_blocks: got.len(),
        checked_queries,
        total_queries,
        matched_queries,
    })
}

fn run_lane(job: LaneJob, env: &LaneEnv<'_>, gate: &Gate) -> Result<Option<LaneOut>> {
    let mut guard = AbortGuard {
        gate,
        aborted: env.aborted,
        queues: env.queues,
        armed: true,
    };
    let (pinned, pin_err) = apply_pin(&format!("lane {}", job.lane), job.cpu, env.strict_pin)?;
    let (sh, sl) = sh_of(env.indexes, job.shard);
    let mut wmap = BTreeMap::new();
    for cw in job.workers {
        let id = sh.intern_worker_in(sl, &format!("w-{}-dp-{}", cw.worker, cw.dp_rank))?;
        wmap.insert(cw, (id, ChainBlockMap::default()));
    }
    let queue = &env.queues[job.lane];
    queue.register();
    let n_ops = job.ops.len();
    let n_queries = job
        .ops
        .iter()
        .filter(|op| matches!(op.kind, OpKind::Query { .. }))
        .count();
    let n_applies = n_ops - n_queries;
    let mut lookup_ns = Vec::with_capacity(n_queries);
    let mut apply_ns = Vec::with_capacity(n_applies);
    let mut last_done_ns = None;
    let mut max_query_score = 0u32;
    let mut rejected = 0usize;
    let mut first_err = None;
    let Some(start) = gate.wait() else {
        guard.armed = false;
        return Ok(None);
    };
    let mut cursor = 0usize;
    while cursor < n_ops {
        let mut avail = queue.published.load(Ordering::Acquire);
        if avail == cursor {
            let mut spins = 0u32;
            while avail == cursor {
                if env.aborted.load(Ordering::Acquire) {
                    guard.armed = false;
                    return Ok(None);
                }
                if spins < 256 {
                    spins += 1;
                    spin_loop();
                } else {
                    queue.waiting.store(true, Ordering::SeqCst);
                    avail = queue.published.load(Ordering::SeqCst);
                    if avail == cursor && !env.aborted.load(Ordering::SeqCst) {
                        thread::park();
                    }
                    queue.waiting.store(false, Ordering::Relaxed);
                }
                avail = queue.published.load(Ordering::Acquire);
            }
        }
        let end = avail.min(n_ops);
        for op in &job.ops[cursor..end] {
            if let OpKind::Query { start: s, len: l } = op.kind {
                let t0 = Instant::now();
                let hs = &env.corpus.query_hashes[s..s + l];
                let mut best = 0u32;
                score_query(
                    env.indexes,
                    env.shards,
                    env.query_mode,
                    job.shard,
                    hs,
                    |_, _, score| best = best.max(score),
                );
                black_box(best);
                let t1 = Instant::now();
                max_query_score = max_query_score.max(best);
                lookup_ns.push(
                    t1.saturating_duration_since(t0)
                        .as_nanos()
                        .min(u64::MAX as u128) as u64,
                );
                last_done_ns = Some(
                    t1.saturating_duration_since(start)
                        .as_nanos()
                        .min(u64::MAX as u128) as u64,
                );
                continue;
            }
            let t0 = Instant::now();
            let (id, m) = wmap
                .get_mut(&op.worker)
                .context("worker missing from lane map")?;
            match op.kind {
                OpKind::Stored {
                    parent,
                    start: s,
                    len: l,
                } => {
                    if let Err(err) =
                        sh.apply_stored(*id, &env.corpus.stored_blocks[s..s + l], parent, m)
                    {
                        rejected += 1;
                        if first_err.is_none() {
                            first_err = Some((op.op_id, op.worker, EventFailure::Store(err)));
                        }
                    }
                }
                OpKind::Removed { start: s, len: l } => {
                    if let Some(err) = check_removal_with(m, |m| {
                        sh.apply_removed(*id, &env.corpus.removed_hashes[s..s + l], m);
                    }) {
                        rejected += 1;
                        if first_err.is_none() {
                            first_err = Some((op.op_id, op.worker, err));
                        }
                    }
                }
                OpKind::Cleared => sh.apply_cleared(*id, m),
                OpKind::Query { .. } => {}
            }
            let t1 = Instant::now();
            apply_ns.push(
                t1.saturating_duration_since(t0)
                    .as_nanos()
                    .min(u64::MAX as u128) as u64,
            );
            last_done_ns = Some(
                t1.saturating_duration_since(start)
                    .as_nanos()
                    .min(u64::MAX as u128) as u64,
            );
        }
        cursor = end;
    }
    guard.armed = false;
    let worker_ids = wmap
        .into_iter()
        .map(|(cw, (id, _))| (job.shard, id, cw))
        .collect();
    Ok(Some(LaneOut {
        lookup_ns,
        apply_ns,
        last_done_ns,
        max_query_score,
        rejected,
        first_err,
        pinned,
        pin_err,
        worker_ids,
    }))
}

fn build_schedule(corpus: &Corpus, cfg: &ReplayConfig<'_>) -> Result<Schedule> {
    ensure!(corpus.ref_ns > 0, "zero corpus reference window");
    let lps = cfg.lanes / cfg.shards;
    let mut lane_ops: Vec<Vec<LaneOp>> = (0..cfg.lanes).map(|_| Vec::new()).collect();
    let mut lane_workers = vec![BTreeSet::new(); cfg.lanes];
    let mut ev_slots = BTreeMap::new();
    let mut steps = Vec::new();
    let mut updates = Vec::new();
    let mut touched = Vec::with_capacity(cfg.lanes);
    let mut touched_flag = vec![false; cfg.lanes];
    let mut prev_dl = None;
    let mut idx = 0usize;
    while idx < corpus.ops.len() {
        let first = &corpus.ops[idx];
        if let Some(prev) = prev_dl {
            ensure!(
                first.deadline_ns >= prev,
                "operations not deadline-sorted at op {} ({} < {prev})",
                first.id,
                first.deadline_ns
            );
        }
        prev_dl = Some(first.deadline_ns);
        let chunk_target = scale_deadline_ns(first.deadline_ns, cfg.win_ns, corpus.ref_ns)?;
        let chunk_key = if cfg.win_ns > 0 {
            chunk_target
        } else {
            first.deadline_ns
        };
        let mut end = idx + 1;
        while end < corpus.ops.len() {
            let op = &corpus.ops[end];
            ensure!(
                op.deadline_ns >= prev_dl.unwrap_or(0),
                "operations not deadline-sorted at op {} ({} < {})",
                op.id,
                op.deadline_ns,
                prev_dl.unwrap_or(0)
            );
            let t = scale_deadline_ns(op.deadline_ns, cfg.win_ns, corpus.ref_ns)?;
            let k = if cfg.win_ns > 0 { t } else { op.deadline_ns };
            if k != chunk_key {
                break;
            }
            prev_dl = Some(op.deadline_ns);
            end += 1;
        }
        let chunk = &corpus.ops[idx..end];
        let q_start = u32::try_from(updates.len()).context("schedule update overflow")?;
        for op in chunk {
            if !matches!(op.kind, OpKind::Query { .. }) {
                continue;
            }
            let lane = (op.worker.worker as usize) % cfg.lanes;
            lane_ops[lane].push(LaneOp {
                op_id: op.id,
                worker: op.worker,
                kind: op.kind,
            });
            if !touched_flag[lane] {
                touched_flag[lane] = true;
                touched.push(lane);
            }
        }
        for lane in touched.drain(..) {
            touched_flag[lane] = false;
            let cursor = u32::try_from(lane_ops[lane].len()).context("lane op count overflow")?;
            let lane_u32 = u32::try_from(lane).context("lane index overflow")?;
            updates.push((lane_u32, cursor));
        }
        let q_end = u32::try_from(updates.len()).context("schedule update overflow")?;
        for op in chunk {
            if matches!(op.kind, OpKind::Query { .. }) {
                continue;
            }
            let next = u32::try_from(ev_slots.len()).context("worker id overflow")?;
            let slot = *ev_slots.entry(op.worker).or_insert(next) as usize;
            let lane = (slot % cfg.shards) * lps + (slot / cfg.shards) % lps;
            lane_workers[lane].insert(op.worker);
            lane_ops[lane].push(LaneOp {
                op_id: op.id,
                worker: op.worker,
                kind: op.kind,
            });
            if !touched_flag[lane] {
                touched_flag[lane] = true;
                touched.push(lane);
            }
        }
        for lane in touched.drain(..) {
            touched_flag[lane] = false;
            let cursor = u32::try_from(lane_ops[lane].len()).context("lane op count overflow")?;
            let lane_u32 = u32::try_from(lane).context("lane index overflow")?;
            updates.push((lane_u32, cursor));
        }
        let e_end = u32::try_from(updates.len()).context("schedule update overflow")?;
        steps.push(PublishStep {
            target_ns: chunk_target,
            q_start,
            q_end,
            e_start: q_end,
            e_end,
        });
        idx = end;
    }
    Ok(Schedule {
        lane_ops,
        lane_workers,
        ev_slots,
        steps,
        updates,
    })
}

fn issue_schedule(
    start: Instant,
    steps: &[PublishStep],
    updates: &[(u32, u32)],
    queues: &[LaneQueue],
    aborted: &AtomicBool,
) -> Option<u64> {
    if steps.is_empty() {
        return Some(0);
    }
    for step in steps {
        if step.target_ns > 0 {
            while let Some(rem) = step
                .target_ns
                .checked_sub(elapsed_ns(start))
                .filter(|&r| r > 0)
            {
                if aborted.load(Ordering::Acquire) {
                    return None;
                }
                if rem > 250_000 {
                    thread::sleep(Duration::from_nanos((rem - 150_000).min(50_000_000)));
                }
                spin_loop();
            }
        } else if aborted.load(Ordering::Acquire) {
            return None;
        }
        for &(lane, cursor) in &updates[step.q_start as usize..step.q_end as usize] {
            queues[lane as usize].publish(cursor as usize);
        }
        for &(lane, cursor) in &updates[step.e_start as usize..step.e_end as usize] {
            queues[lane as usize].publish(cursor as usize);
        }
    }
    Some(elapsed_ns(start))
}

fn run_issuer(
    cpu: Option<usize>,
    strict_pin: bool,
    steps: &[PublishStep],
    updates: &[(u32, u32)],
    queues: &[LaneQueue],
    aborted: &AtomicBool,
    gate: &Gate,
) -> Result<Option<IssuerOut>> {
    let mut guard = AbortGuard {
        gate,
        aborted,
        queues,
        armed: true,
    };
    let (pinned, pin_err) = apply_pin("issuer", cpu, strict_pin)?;
    let Some(start) = gate.wait() else {
        guard.armed = false;
        return Ok(None);
    };
    let out = issue_schedule(start, steps, updates, queues, aborted).map(|span_ns| IssuerOut {
        span_ns,
        pinned,
        pin_err,
    });
    guard.armed = false;
    Ok(out)
}

fn execute_replay(
    corpus: &Corpus,
    cfg: &ReplayConfig<'_>,
) -> Result<(Vec<ShardedChainIndex>, ReplayStats)> {
    let lps = cfg.lanes / cfg.shards;
    let schedule = build_schedule(corpus, cfg)?;
    let sw = |s| {
        schedule.lane_workers[s * lps..(s + 1) * lps]
            .iter()
            .map(BTreeSet::len)
            .sum()
    };
    let peak_ws: usize = (0..cfg.shards).map(sw).max().unwrap_or(0);
    ensure!(
        peak_ws <= MAX_W,
        "shard has {peak_ws} workers (max {MAX_W})"
    );
    let max_w = peak_ws.clamp(256, MAX_W);
    let (idxs, build_pinned, build_pin_err) = build_index(
        cfg.shards,
        max_w,
        cfg.placement,
        &cfg.plan.shard_cpus,
        cfg.strict_pin,
    )?;
    let queues: Box<[LaneQueue]> = (0..cfg.lanes).map(|_| LaneQueue::new()).collect();
    let aborted = AtomicBool::new(false);
    let gate = Gate::new(cfg.lanes + 1);
    let env = LaneEnv {
        indexes: &idxs,
        shards: cfg.shards,
        corpus,
        query_mode: cfg.query_mode,
        strict_pin: cfg.strict_pin,
        queues: &queues,
        aborted: &aborted,
    };
    let mut stats = ReplayStats {
        lookup_ns: Vec::new(),
        apply_ns: Vec::new(),
        issue_span_ns: 0,
        max_fin_ns: 0,
        max_query_score: 0,
        rejected: 0,
        first_err: None,
        all_pinned: cfg.pin_req && build_pinned,
        pin_err: build_pin_err,
        rev: BTreeMap::new(),
        ev_slots: schedule.ev_slots,
    };
    let steps = schedule.steps;
    let updates = schedule.updates;
    let lane_outs = thread::scope(|scope| -> Result<Vec<LaneOut>> {
        let mut hs = Vec::with_capacity(cfg.lanes);
        for (l, ((ops, workers), &cpu)) in schedule
            .lane_ops
            .into_iter()
            .zip(schedule.lane_workers)
            .zip(&cfg.plan.lane_cpus)
            .enumerate()
        {
            let job = LaneJob {
                lane: l,
                shard: l / lps,
                cpu,
                ops,
                workers,
            };
            let env_ref = &env;
            let gate_ref = &gate;
            match thread::Builder::new()
                .spawn_scoped(scope, move || run_lane(job, env_ref, gate_ref))
            {
                Ok(h) => hs.push(h),
                Err(e) => {
                    aborted.store(true, Ordering::SeqCst);
                    gate.abort();
                    for q in &queues {
                        q.wake();
                    }
                    for h in hs {
                        let _ = h.join();
                    }
                    return Err(e.into());
                }
            }
        }
        let issuer_cpu = cfg.plan.issuer_cpu;
        let strict_pin = cfg.strict_pin;
        let steps_ref = &steps;
        let updates_ref = &updates;
        let queues_ref: &[LaneQueue] = &queues;
        let aborted_ref = &aborted;
        let gate_ref = &gate;
        let issuer_h = match thread::Builder::new().spawn_scoped(scope, move || {
            run_issuer(
                issuer_cpu,
                strict_pin,
                steps_ref,
                updates_ref,
                queues_ref,
                aborted_ref,
                gate_ref,
            )
        }) {
            Ok(h) => h,
            Err(e) => {
                aborted.store(true, Ordering::SeqCst);
                gate.abort();
                for q in &queues {
                    q.wake();
                }
                for h in hs {
                    let _ = h.join();
                }
                return Err(e.into());
            }
        };
        let mut lane_outs = Vec::with_capacity(hs.len());
        let rel = gate.release();
        let mut issued = false;
        let mut err = None;
        match issuer_h.join() {
            Ok(Ok(Some(iss))) => {
                stats.issue_span_ns = iss.span_ns;
                stats.all_pinned &= iss.pinned;
                if stats.pin_err.is_none() {
                    stats.pin_err = iss.pin_err;
                }
                issued = true;
            }
            Ok(Ok(None)) => {}
            Ok(Err(e)) => _ = err.get_or_insert(e),
            Err(_) => _ = err.get_or_insert_with(|| anyhow!("issuer thread panicked")),
        }
        for h in hs {
            match h.join() {
                Ok(Ok(Some(out))) => lane_outs.push(out),
                Ok(Ok(None)) => {}
                Ok(Err(e)) => _ = err.get_or_insert(e),
                Err(_) => _ = err.get_or_insert_with(|| anyhow!("lane thread panicked")),
            }
        }
        err.map_or(Ok(()), Err)?;
        ensure!(rel.is_some(), "start gate aborted");
        ensure!(issued, "replay issuer aborted");
        Ok(lane_outs)
    })?;
    let total_lookups: usize = lane_outs.iter().map(|o| o.lookup_ns.len()).sum();
    let total_applies: usize = lane_outs.iter().map(|o| o.apply_ns.len()).sum();
    for out in lane_outs {
        if stats.lookup_ns.is_empty() && stats.lookup_ns.capacity() == 0 {
            stats.lookup_ns = out.lookup_ns;
            stats
                .lookup_ns
                .reserve_exact(total_lookups.saturating_sub(stats.lookup_ns.len()));
        } else {
            stats.lookup_ns.extend(out.lookup_ns);
        }
        if stats.apply_ns.is_empty() && stats.apply_ns.capacity() == 0 {
            stats.apply_ns = out.apply_ns;
            stats
                .apply_ns
                .reserve_exact(total_applies.saturating_sub(stats.apply_ns.len()));
        } else {
            stats.apply_ns.extend(out.apply_ns);
        }
        if let Some(fin) = out.last_done_ns {
            stats.max_fin_ns = stats.max_fin_ns.max(fin);
        }
        stats.max_query_score = stats.max_query_score.max(out.max_query_score);
        stats.rejected += out.rejected;
        if let Some(cand) = out.first_err {
            let take = stats.first_err.as_ref().is_none_or(|cur| cand.0 < cur.0);
            if take {
                stats.first_err = Some(cand);
            }
        }
        stats.all_pinned &= out.pinned;
        if stats.pin_err.is_none() {
            stats.pin_err = out.pin_err;
        }
        stats
            .rev
            .extend(out.worker_ids.into_iter().map(|(s, id, cw)| ((s, id), cw)));
    }
    Ok((idxs, stats))
}

fn check_rejected(stats: &ReplayStats) -> Result<()> {
    if let Some((op_id, wk, ref err)) = stats.first_err {
        bail!(
            "rejected {} event(s); first at op {op_id} worker=({},dp={}): {err}",
            stats.rejected,
            wk.worker,
            wk.dp_rank
        );
    }
    ensure!(stats.rejected == 0, "rejected {} event(s)", stats.rejected);
    Ok(())
}

fn self_test_replay_semantics() -> Result<()> {
    let syn = synthetic(16, 256, 100_000_000);
    let plan1 = CpuPlan::unpinned(1, 1);
    let cfg1 = ReplayConfig {
        shards: 1,
        lanes: 1,
        win_ns: 0,
        query_mode: QueryMode::AllShards,
        placement: Placement::Unpinned,
        plan: &plan1,
        pin_req: false,
        strict_pin: false,
    };
    let (idxs1, stats1) = execute_replay(&syn, &cfg1)?;
    check_rejected(&stats1)?;
    ensure!(
        stats1.max_query_score == 8,
        "1-lane synthetic expected exact 8-block shared prefix hit (got {})",
        stats1.max_query_score
    );
    let ex1 = check_exact(&ExactCtx {
        indexes: &idxs1,
        shards: 1,
        lanes: 1,
        query_mode: QueryMode::AllShards,
        corpus: &syn,
        rev: &stats1.rev,
        ids: &stats1.ev_slots,
        check_all_queries: true,
    })?;
    ensure!(
        ex1.checked_queries == 256 && ex1.total_queries == 256 && ex1.matched_queries > 0,
        "expected non-zero post-replay lookup matches"
    );

    let plan2 = CpuPlan::unpinned(2, 2);
    let cfg2 = ReplayConfig {
        shards: 2,
        lanes: 2,
        win_ns: 0,
        query_mode: QueryMode::AllShards,
        placement: Placement::Unpinned,
        plan: &plan2,
        pin_req: false,
        strict_pin: false,
    };
    let sched2 = build_schedule(&syn, &cfg2)?;
    let mut prev_cur = [0usize; 2];
    for step in &sched2.steps {
        for &(l, cur) in &sched2.updates[step.q_start as usize..step.q_end as usize] {
            let l = l as usize;
            let cur = cur as usize;
            ensure!(
                sched2.lane_ops[l][prev_cur[l]..cur]
                    .iter()
                    .all(|op| matches!(op.kind, OpKind::Query { .. })),
                "query publication batch contained non-query op"
            );
            prev_cur[l] = cur;
        }
        for &(l, cur) in &sched2.updates[step.e_start as usize..step.e_end as usize] {
            let l = l as usize;
            let cur = cur as usize;
            ensure!(
                sched2.lane_ops[l][prev_cur[l]..cur]
                    .iter()
                    .all(|op| !matches!(op.kind, OpKind::Query { .. })),
                "event publication batch contained query op"
            );
            prev_cur[l] = cur;
        }
    }
    let (idxs2, stats2) = execute_replay(&syn, &cfg2)?;
    check_rejected(&stats2)?;
    ensure!(
        stats2.max_query_score >= 8,
        "2-lane synthetic missed shared prefix (max_query_score={})",
        stats2.max_query_score
    );
    let ex2 = check_exact(&ExactCtx {
        indexes: &idxs2,
        shards: 2,
        lanes: 2,
        query_mode: QueryMode::AllShards,
        corpus: &syn,
        rev: &stats2.rev,
        ids: &stats2.ev_slots,
        check_all_queries: false,
    })?;
    ensure!(
        ex2.matched_queries > 0,
        "2-lane exactness matched 0 queries"
    );
    let empty_idx = [ShardedChainIndex::new(2, 256)];
    let mut r_check = ReferenceIndexer::new();
    for op in &syn.ops {
        match op.kind {
            OpKind::Query { .. } => {}
            OpKind::Stored { parent, start, len } => {
                r_check.apply_stored(
                    stats2.ev_slots[&op.worker],
                    &syn.stored_blocks[start..start + len],
                    parent,
                )?;
            }
            OpKind::Removed { start, len } => {
                r_check.apply_removed(
                    stats2.ev_slots[&op.worker],
                    &syn.removed_hashes[start..start + len],
                );
            }
            OpKind::Cleared => r_check.apply_cleared(stats2.ev_slots[&op.worker]),
        }
    }
    let ws2: BTreeMap<u32, usize> = stats2
        .rev
        .iter()
        .map(|(&(s, _), wk)| (stats2.ev_slots[wk], s))
        .collect();
    ensure!(
        check_lookup_parity(
            &ExactCtx {
                indexes: &empty_idx,
                shards: 2,
                lanes: 2,
                query_mode: QueryMode::AllShards,
                corpus: &syn,
                rev: &stats2.rev,
                ids: &stats2.ev_slots,
                check_all_queries: false,
            },
            &r_check,
            &ws2,
        )
        .is_err(),
        "lookup parity accepted an all-miss index"
    );

    // Rate-scaling tie: store at 10 ns and query at 11 ns in 1s corpus both scale to 5 ns.
    let tc0 = compute_content_hash(&[77, 0]);
    let tseq = request_prefix_hashes(&[tc0]);
    let tw0 = WorkerKey {
        worker: 0,
        dp_rank: 0,
    };
    let tie_corpus = Corpus::from_parts(
        "tie",
        1_000_000_000,
        vec![tc0],
        vec![blk(tseq[0].0, tc0.0)],
        Vec::new(),
        vec![
            CorpusOp {
                id: 0,
                deadline_ns: 10,
                worker: tw0,
                kind: OpKind::Stored {
                    parent: None,
                    start: 0,
                    len: 1,
                },
            },
            CorpusOp {
                id: 1,
                deadline_ns: 11,
                worker: tw0,
                kind: OpKind::Query { start: 0, len: 1 },
            },
        ],
    )?;
    let cfg_tie = ReplayConfig {
        shards: 1,
        lanes: 1,
        win_ns: 500_000_000,
        query_mode: QueryMode::AllShards,
        placement: Placement::Unpinned,
        plan: &plan1,
        pin_req: false,
        strict_pin: false,
    };
    let tie_sched = build_schedule(&tie_corpus, &cfg_tie)?;
    ensure!(
        tie_sched.steps.len() == 1
            && tie_sched.steps[0].target_ns == 5
            && matches!(tie_sched.lane_ops[0][0].kind, OpKind::Query { .. })
            && matches!(tie_sched.lane_ops[0][1].kind, OpKind::Stored { .. }),
        "rate-scaled tie did not group and place query before store"
    );
    let (tie_idxs, tie_stats) = execute_replay(&tie_corpus, &cfg_tie)?;
    ensure!(
        tie_stats.max_query_score == 0,
        "tied store ran before query on 1 lane (score={})",
        tie_stats.max_query_score
    );
    let tie_ex = check_exact(&ExactCtx {
        indexes: &tie_idxs,
        shards: 1,
        lanes: 1,
        query_mode: QueryMode::AllShards,
        corpus: &tie_corpus,
        rev: &tie_stats.rev,
        ids: &tie_stats.ev_slots,
        check_all_queries: true,
    })?;
    ensure!(
        tie_ex.live_blocks == 1 && tie_ex.matched_queries == 1,
        "post-replay lookup missed stored block in tie corpus"
    );

    // Explicit partial shard-local answer check across 2 disjoint shards.
    let ca = compute_content_hash(&[41, 0]);
    let cb = compute_content_hash(&[42, 0]);
    let sa = request_prefix_hashes(&[ca]);
    let sb = request_prefix_hashes(&[cb]);
    let w0 = WorkerKey {
        worker: 0,
        dp_rank: 0,
    };
    let w1 = WorkerKey {
        worker: 1,
        dp_rank: 0,
    };
    let sl_corpus = Corpus::from_parts(
        "shard-local",
        1_000,
        vec![ca, cb],
        vec![blk(sa[0].0, ca.0), blk(sb[0].0, cb.0)],
        Vec::new(),
        vec![
            CorpusOp {
                id: 0,
                deadline_ns: 0,
                worker: w0,
                kind: OpKind::Stored {
                    parent: None,
                    start: 0,
                    len: 1,
                },
            },
            CorpusOp {
                id: 1,
                deadline_ns: 0,
                worker: w1,
                kind: OpKind::Stored {
                    parent: None,
                    start: 1,
                    len: 1,
                },
            },
            CorpusOp {
                id: 2,
                deadline_ns: 10,
                worker: w0,
                kind: OpKind::Query { start: 1, len: 1 },
            },
            CorpusOp {
                id: 3,
                deadline_ns: 10,
                worker: w1,
                kind: OpKind::Query { start: 0, len: 1 },
            },
        ],
    )?;
    let cfg_sl = ReplayConfig {
        shards: 2,
        lanes: 2,
        win_ns: 0,
        query_mode: QueryMode::ShardLocal,
        placement: Placement::Unpinned,
        plan: &plan2,
        pin_req: false,
        strict_pin: false,
    };
    let (sl_idxs, sl_stats) = execute_replay(&sl_corpus, &cfg_sl)?;
    check_exact(&ExactCtx {
        indexes: &sl_idxs,
        shards: 2,
        lanes: 2,
        query_mode: QueryMode::ShardLocal,
        corpus: &sl_corpus,
        rev: &sl_stats.rev,
        ids: &sl_stats.ev_slots,
        check_all_queries: true,
    })?;
    let mut s0_hits_cb = 0usize;
    score_query(&sl_idxs, 2, QueryMode::ShardLocal, 0, &[cb], |_, _, _| {
        s0_hits_cb += 1;
    });
    let mut s1_hits_cb = 0usize;
    score_query(&sl_idxs, 2, QueryMode::ShardLocal, 1, &[cb], |_, _, _| {
        s1_hits_cb += 1;
    });
    ensure!(
        s0_hits_cb == 0 && s1_hits_cb == 1,
        "unexpected shard-local partial hits: s0={s0_hits_cb}, s1={s1_hits_cb}"
    );
    let cfg_alloc_lf = ReplayConfig {
        query_mode: QueryMode::LocalFirst,
        placement: Placement::NumaLocalAlloc,
        ..cfg_sl
    };
    let (lf_idxs, lf_stats) = execute_replay(&sl_corpus, &cfg_alloc_lf)?;
    ensure!(lf_idxs.len() == 2, "expected 2 per-shard indexes");
    check_exact(&ExactCtx {
        indexes: &lf_idxs,
        shards: 2,
        lanes: 2,
        query_mode: QueryMode::LocalFirst,
        corpus: &sl_corpus,
        rev: &lf_stats.rev,
        ids: &lf_stats.ev_slots,
        check_all_queries: true,
    })?;

    // Zero-work rejection.
    let empty = Corpus::from_parts("empty", 100, Vec::new(), Vec::new(), Vec::new(), Vec::new())?;
    ensure!(
        validate_timed_corpus(&empty).is_err(),
        "empty corpus must be rejected for timed trials"
    );
    let cleared_only = Corpus::from_parts(
        "clr",
        100,
        Vec::new(),
        Vec::new(),
        Vec::new(),
        vec![CorpusOp {
            id: 0,
            deadline_ns: 0,
            worker: w0,
            kind: OpKind::Cleared,
        }],
    )?;
    ensure!(
        validate_timed_corpus(&cleared_only).is_err(),
        "zero-block-op corpus must be rejected for timed trials"
    );

    let plan4 = CpuPlan::unpinned(1, 4);
    let cfg4 = ReplayConfig {
        shards: 1,
        lanes: 4,
        win_ns: 0,
        query_mode: QueryMode::AllShards,
        placement: Placement::Unpinned,
        plan: &plan4,
        pin_req: false,
        strict_pin: false,
    };
    let (_, empty_stats) = execute_replay(&empty, &cfg4)?;
    ensure!(
        empty_stats.max_fin_ns == 0 && empty_stats.issue_span_ns == 0,
        "idle lanes contributed non-zero max_fin_ns={}",
        empty_stats.max_fin_ns
    );

    let c0 = compute_content_hash(&[99, 0]);
    let c1 = compute_content_hash(&[99, 1]);
    let seqs = request_prefix_hashes(&[c0, c1]);
    let wk = WorkerKey {
        worker: 5,
        dp_rank: 1,
    };
    let bad_parent = Corpus::from_parts(
        "bad-parent",
        100,
        Vec::new(),
        vec![blk(seqs[0].0, c0.0), blk(seqs[1].0, c1.0)],
        Vec::new(),
        vec![
            CorpusOp {
                id: 0,
                deadline_ns: 0,
                worker: wk,
                kind: OpKind::Stored {
                    parent: None,
                    start: 0,
                    len: 1,
                },
            },
            CorpusOp {
                id: 1,
                deadline_ns: 10,
                worker: wk,
                kind: OpKind::Stored {
                    parent: Some(SequenceHash(0xDEAD_BEEF)),
                    start: 1,
                    len: 1,
                },
            },
        ],
    )?;
    let (_, bad_stats) = execute_replay(&bad_parent, &cfg4)?;
    let err = check_rejected(&bad_stats)
        .err()
        .context("expected rejected store error")?;
    let msg = format!("{err:#}");
    ensure!(
        msg.contains("op 1")
            && msg.contains("worker=(5,dp=1)")
            && msg.contains("parent block hash not found"),
        "unexpected rejected-event diagnostic: {msg}"
    );

    let idx_rem = ShardedChainIndex::new(1, 8);
    let w_rem = idx_rem.intern_worker_in(0, "w-rem")?;
    let mut m_rem = ChainBlockMap::default();
    ensure!(
        check_removal_with(&mut m_rem, |m| idx_rem.apply_removed(w_rem, &[seqs[0]], m)).is_none(),
        "empty-map removal must not report a capacity reset"
    );
    let rem_blks = [blk(seqs[0].0, c0.0), blk(seqs[1].0, c1.0)];
    idx_rem.apply_stored(w_rem, &rem_blks, None, &mut m_rem)?;
    ensure!(
        check_removal_with(&mut m_rem, |m| {
            idx_rem.apply_removed(w_rem, &[seqs[0], seqs[1]], m);
        })
        .is_none()
            && m_rem.is_empty()
            && m_rem.capacity() > 0,
        "normal full removal must keep lane-map capacity without flagging reset"
    );
    idx_rem.apply_stored(w_rem, &rem_blks, None, &mut m_rem)?;
    let rem_fail = check_removal_with(&mut m_rem, |m| idx_rem.apply_cleared(w_rem, m))
        .context("removal capacity-reset fallback was not detected")?;
    ensure!(
        m_rem.capacity() == 0,
        "fallback clear must reset lane-map capacity to 0"
    );
    let mut rem_stats = empty_stats;
    rem_stats.rejected = 1;
    rem_stats.first_err = Some((7, wk, rem_fail));
    let rem_err = check_rejected(&rem_stats)
        .err()
        .context("expected rejected removal-reset error")?;
    let rem_msg = format!("{rem_err:#}");
    ensure!(
        rem_msg.contains("op 7")
            && rem_msg.contains("worker=(5,dp=1)")
            && rem_msg.contains("cleared worker cache"),
        "unexpected removal-reset diagnostic: {rem_msg}"
    );

    let parsed_st = Args::try_parse_from([
        "mooncake_numa_replay",
        "--placement",
        "unpinned",
        "--self-test",
    ])
    .context("--self-test CLI parsing failed")?;
    ensure!(
        parsed_st.self_test && parsed_st.placement == Placement::Unpinned,
        "unexpected --self-test parsed args"
    );
    ensure!(
        Args::try_parse_from(["mooncake_numa_replay", "--self-test", "--bench"]).is_err()
            && Args::try_parse_from(["mooncake_numa_replay", "--self-test", "--trace", "x"])
                .is_err(),
        "--self-test must conflict with --bench and --trace"
    );

    let gate_err = Gate::new(1);
    let aborted_err = AtomicBool::new(false);
    let issuer_err = run_issuer(None, true, &[], &[], &[], &aborted_err, &gate_err)
        .err()
        .context("strict_pin accepted missing issuer CPU")?;
    ensure!(
        format!("{issuer_err:#}").contains("issuer")
            && aborted_err.load(Ordering::Acquire)
            && gate_err.wait().is_none(),
        "strict_pin issuer failure did not abort gate: {issuer_err:#}"
    );
    Ok(())
}

fn self_test_exactness_sampling() -> Result<()> {
    let (ch_ok, ch_768) = (
        compute_content_hash(&[101, 0]),
        compute_content_hash(&[102, 0]),
    );
    let (sq_ok, sq_768) = (
        request_prefix_hashes(&[ch_ok])[0],
        request_prefix_hashes(&[ch_768])[0],
    );
    let w0 = WorkerKey {
        worker: 0,
        dp_rank: 0,
    };
    let ops = (0..1025u32)
        .map(|i| CorpusOp {
            id: i,
            deadline_ns: u64::from(i),
            worker: w0,
            kind: OpKind::Query {
                start: usize::from(i == 768),
                len: 1,
            },
        })
        .collect();
    let corpus = Corpus::from_parts(
        "sampled-1025",
        10_000,
        vec![ch_ok, ch_768],
        Vec::new(),
        Vec::new(),
        ops,
    )?;
    let idx = [ShardedChainIndex::new(1, 8)];
    let raw_w = idx[0].intern_worker_in(0, "w-0-dp-0")?;
    let mut lane_map = ChainBlockMap::default();
    idx[0].apply_stored(raw_w, &[blk(sq_ok.0, ch_ok.0)], None, &mut lane_map)?;
    let mut ref_idx = ReferenceIndexer::new();
    ref_idx.apply_stored(0, &[blk(sq_ok.0, ch_ok.0)], None)?;
    ref_idx.apply_stored(0, &[blk(sq_768.0, ch_768.0)], None)?;
    let rev = BTreeMap::from([((0, raw_w), w0)]);
    let ids = BTreeMap::from([(w0, 0)]);
    let ws = BTreeMap::from([(0, 0)]);
    let mut ctx = ExactCtx {
        indexes: &idx,
        shards: 1,
        lanes: 1,
        query_mode: QueryMode::AllShards,
        corpus: &corpus,
        rev: &rev,
        ids: &ids,
        check_all_queries: false,
    };

    let (checked, total, matched) = check_lookup_parity(&ctx, &ref_idx, &ws)?;
    ensure!(
        checked == MAX_EXACT_QUERIES && total == 1025 && matched == MAX_EXACT_QUERIES,
        "sampled parity expected 1024/1025 (got {checked}/{total}, matched={matched})"
    );
    ctx.check_all_queries = true;
    ensure!(
        check_lookup_parity(&ctx, &ref_idx, &ws).is_err(),
        "explicit full exactness must catch mismatch confined to query index 768"
    );
    idx[0].apply_stored(raw_w, &[blk(sq_768.0, ch_768.0)], None, &mut lane_map)?;
    let (all_checked, all_total, all_matched) = check_lookup_parity(&ctx, &ref_idx, &ws)?;
    ensure!(
        all_checked == 1025 && all_total == 1025 && all_matched == 1025,
        "full parity expected 1025/1025 (got {all_checked}/{all_total}, matched={all_matched})"
    );
    Ok(())
}

fn self_test_lane_latency_reservation() -> Result<()> {
    let ch = compute_content_hash(&[103, 0]);
    let sq = request_prefix_hashes(&[ch])[0];
    let w0 = WorkerKey {
        worker: 0,
        dp_rank: 0,
    };
    let ops: Vec<CorpusOp> = std::iter::once(CorpusOp {
        id: 0,
        deadline_ns: 0,
        worker: w0,
        kind: OpKind::Stored {
            parent: None,
            start: 0,
            len: 1,
        },
    })
    .chain((1..=1001u32).map(|i| CorpusOp {
        id: i,
        deadline_ns: u64::from(i),
        worker: w0,
        kind: OpKind::Query { start: 0, len: 1 },
    }))
    .collect();
    let lane_ops = ops
        .iter()
        .map(|op| LaneOp {
            op_id: op.id,
            worker: op.worker,
            kind: op.kind,
        })
        .collect();
    let corpus = Corpus::from_parts(
        "query-heavy-lane",
        10_000,
        vec![ch],
        vec![blk(sq.0, ch.0)],
        Vec::new(),
        ops,
    )?;
    let idxs = [ShardedChainIndex::new(1, 8)];
    let queues = [LaneQueue::new()];
    let aborted = AtomicBool::new(false);
    let gate = Gate::new(1);
    let env = LaneEnv {
        indexes: &idxs,
        shards: 1,
        corpus: &corpus,
        query_mode: QueryMode::AllShards,
        strict_pin: false,
        queues: &queues,
        aborted: &aborted,
    };
    let job = LaneJob {
        lane: 0,
        shard: 0,
        cpu: None,
        ops: lane_ops,
        workers: BTreeSet::from([w0]),
    };
    let out = thread::scope(|scope| -> Result<Option<LaneOut>> {
        let (env_ref, gate_ref) = (&env, &gate);
        let h = scope.spawn(move || run_lane(job, env_ref, gate_ref));
        ensure!(gate.release().is_some(), "lane gate aborted unexpectedly");
        queues[0].publish(1002);
        h.join().map_err(|_| anyhow!("lane thread panicked"))?
    })?
    .context("query-heavy lane returned None")?;
    ensure!(
        out.lookup_ns.len() == 1001
            && out.lookup_ns.capacity() == 1001
            && out.apply_ns.len() == 1
            && out.apply_ns.capacity() == 1,
        "lane latency buffers must reserve exact counts (lookup={}/{}, apply={}/{})",
        out.lookup_ns.len(),
        out.lookup_ns.capacity(),
        out.apply_ns.len(),
        out.apply_ns.capacity()
    );
    Ok(())
}

fn run_self_tests() -> Result<()> {
    self_test_loader()?;
    self_test_numa_plan()?;
    self_test_report()?;
    self_test_replay_semantics()?;
    self_test_exactness_sampling()?;
    self_test_lane_latency_reservation()?;
    Ok(())
}

fn run_bench() -> Result<()> {
    let args = Args::parse();
    let shards = args.shards;
    let trace = if args.self_test {
        None
    } else {
        resolve_trace_path(args.trace, env::var_os("SMG_MOONCAKE_TRACE"))
    };
    let mut corpus = match trace {
        Some(p) => load_smgmck01(&p)?,
        None if args.bench => synthetic(64, 16_384, 250_000_000),
        None => {
            run_self_tests()?;
            let syn = synthetic(16, 640, 100_000_000);
            let mut rt = roundtrip_temp(&syn, "smoke")?;
            rt.source = syn.source;
            rt.result_source = syn.result_source;
            rt
        }
    };
    if let Some(limit) = args.max_ops {
        truncate_corpus(&mut corpus, limit)?;
    }
    validate_timed_corpus(&corpus)?;

    let topo = discover_numa_nodes();
    let node_caps: Vec<(usize, usize, bool)> = topo
        .nodes
        .iter()
        .map(|n| (n.id, n.cpus.len(), n.mem_allowed))
        .collect();
    let phys: usize = topo.nodes.iter().map(|n| n.cpus.len()).sum();
    let usable = phys.min(topo.quota.unwrap_or(usize::MAX));
    let is_local = args.placement != Placement::Unpinned;
    let require_local_mem = args.placement == Placement::NumaLocalAlloc;
    if args.bench {
        topo.check_timed(args.placement)?;
    }
    let def_l = if args.bench {
        if is_local {
            max_local_lps(&topo.nodes, shards, usable, require_local_mem).saturating_mul(shards)
        } else {
            let cap = if topo.ok {
                usable
            } else {
                topo.quota.unwrap_or(shards + 1)
            };
            (cap.saturating_sub(1) / shards) * shards
        }
    } else if is_local && topo.ok && (!require_local_mem || topo.mems_ok) {
        let cap = usable.min(4.max(shards).saturating_add(1));
        let lps = max_local_lps(&topo.nodes, shards, cap, require_local_mem);
        if lps > 0 {
            lps * shards
        } else {
            shards
        }
    } else {
        let cap = topo.quota.unwrap_or(4).min(4);
        (cap.max(shards) / shards) * shards
    };
    if args.bench && is_local && args.lanes.is_none() {
        ensure!(
            def_l >= shards,
            "cannot place {shards} shard(s) + 1 issuer NUMA-locally under --bench \
             (placement={}, nodes(id,cores,mem)={node_caps:?}, quota={:?})",
            args.placement.as_str(),
            topo.quota
        );
    }
    let lanes = (args.lanes.unwrap_or(def_l).max(shards) / shards) * shards;
    if args.bench {
        if let Some(q) = topo.quota {
            ensure!(
                lanes < q,
                "requested {lanes} lane(s) + 1 issuer exceeds available CPU parallelism {q}"
            );
        }
    }
    let (plan, pin_req, pin_fallback_reason) = if !is_local {
        (CpuPlan::unpinned(shards, lanes), false, None)
    } else if args.bench {
        (
            plan_numa_cpus(&topo.nodes, shards, lanes, require_local_mem)?,
            true,
            None,
        )
    } else {
        let smoke_plan = topo.check_placement(args.placement).and_then(|()| {
            if let Some(q) = topo.quota {
                ensure!(
                    lanes < q,
                    "requested {lanes} lane(s) + 1 issuer exceeds available CPU parallelism {q}"
                );
            }
            plan_numa_cpus(&topo.nodes, shards, lanes, require_local_mem)
        });
        match smoke_plan {
            Ok(p) => (p, true, None),
            Err(e) => (
                CpuPlan::unpinned(shards, lanes),
                false,
                Some(format!("{e:#}")),
            ),
        }
    };

    let win_ns = match args.offered_rate {
        Some(r) if !r.is_finite() => bail!("non-finite --offered-rate"),
        Some(r) if r <= 0.0 => 0,
        Some(r) => {
            let ns = (corpus.block_ops as f64 / r) * 1e9;
            ensure!(
                ns.is_finite() && ns < u64::MAX as f64,
                "--offered-rate {r} overflows replay window"
            );
            (ns.round() as u64).max(1)
        }
        None if !args.bench => 0,
        None => corpus.ref_ns,
    };

    let strict_pin = args.bench && is_local;
    let cfg = ReplayConfig {
        shards,
        lanes,
        win_ns,
        query_mode: args.query_mode,
        placement: args.placement,
        plan: &plan,
        pin_req,
        strict_pin,
    };
    let (idxs, mut stats) = execute_replay(&corpus, &cfg)?;
    if strict_pin {
        ensure!(
            stats.all_pinned,
            "local placement {} requested under --bench but not all threads were pinned{}",
            args.placement.as_str(),
            stats
                .pin_err
                .as_deref()
                .map_or_else(String::new, |e| format!(": {e}"))
        );
    } else if let Some(reason) = pin_fallback_reason.as_deref().or(stats.pin_err.as_deref()) {
        eprintln!("note: CPU pinning unavailable; continuing unpinned ({reason})");
    }
    check_rejected(&stats)?;

    // Sample VmHWM before check_exact so ReferenceIndexer allocations do not inflate RSS.
    let hwm_mib = read_vm_hwm_mib();
    let st = |i: &ShardedChainIndex| i.stats().arena_chunk_bytes + i.stats().slab_bytes;
    let idx_b: usize = idxs.iter().map(st).sum();
    let exact = if args.exactness || corpus.ops.len() <= AUTO_EXACTNESS_MAX_OPS {
        let ex = check_exact(&ExactCtx {
            indexes: &idxs,
            shards,
            lanes,
            query_mode: args.query_mode,
            corpus: &corpus,
            rev: &stats.rev,
            ids: &stats.ev_slots,
            check_all_queries: args.exactness,
        })?;
        format_exactness_verdict(
            args.query_mode == QueryMode::ShardLocal,
            ex.live_blocks,
            ex.checked_queries,
            ex.total_queries,
        )
    } else {
        "exactness skipped".into()
    };

    stats.lookup_ns.sort_unstable();
    stats.apply_ns.sort_unstable();
    let achieved = corpus.block_ops as f64 / (stats.max_fin_ns.max(1) as f64 / 1e9);
    let paced = (win_ns > 0).then(|| {
        compute_paced_metrics(
            corpus.block_ops,
            win_ns,
            stats.issue_span_ns,
            stats.max_fin_ns,
        )
    });
    let view = ReportView {
        source: &corpus.source,
        result_source: &corpus.result_source,
        numa_nodes: topo.nodes.len(),
        lanes,
        all_pinned: stats.all_pinned,
        shards,
        placement: args.placement.as_str(),
        query_mode: args.query_mode.as_str(),
        achieved,
        paced: paced.as_ref(),
        lookup: summarize_latencies(&stats.lookup_ns),
        apply: summarize_latencies(&stats.apply_ns),
        hwm_mib,
        index_mib: idx_b as f64 / 1_048_576.0,
        exact: &exact,
    };
    println!("{}", format_summary(&view));
    if args.bench {
        if let Some(res) = format_result(&view) {
            println!("{res}");
        } else if hwm_mib.is_none() {
            eprintln!("note: /proc/self/status VmHWM unreadable; omitting RESULT");
        } else {
            eprintln!("note: no latency samples; omitting RESULT");
        }
    }
    Ok(())
}

fn main() -> ExitCode {
    if let Err(e) = run_bench() {
        eprintln!("mooncake_numa_replay failed: {e:#}");
        return ExitCode::FAILURE;
    }
    ExitCode::SUCCESS
}

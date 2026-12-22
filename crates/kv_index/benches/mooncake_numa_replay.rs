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
    io::{self, BufReader, BufWriter, Cursor, Read, Write},
    path::{Path, PathBuf},
    process::{Command, ExitCode},
    sync::{
        atomic::{AtomicBool, AtomicU32, AtomicUsize, Ordering},
        Condvar, Mutex, PoisonError,
    },
    thread,
    time::{Duration, Instant},
};

use anyhow::{anyhow, bail, ensure, Context, Result};
use clap::{builder::RangedU64ValueParser, Parser, ValueEnum};
use kv_index::{
    compute_content_hash, request_prefix_hashes, ApplyError, ChainBlockMap, ContentHash,
    ReferenceIndexer, SequenceHash, ShardedChainIndex, StoredBlock,
};

const MAX_W: usize = 1024;
const AUTO_EXACTNESS_MAX_OPS: usize = 100_000;
const MAGIC: &[u8; 8] = b"SMGMCK01";
const FORMAT_VERSION: u32 = 1;
static TEMP_SEQ: AtomicUsize = AtomicUsize::new(0);

#[derive(Clone, Copy, PartialEq, Eq, ValueEnum)]
enum Placement {
    /// Do not pin builder or lane threads.
    Unpinned,
    /// Build one index on shard 0's node; pin each shard's lanes to one NUMA node.
    NumaLocal,
    /// Build each shard and pin its lanes on its own single NUMA node.
    NumaLocalAlloc,
}

impl Placement {
    fn as_str(self) -> &'static str {
        match self {
            Self::Unpinned => "unpinned",
            Self::NumaLocal => "numa-local",
            Self::NumaLocalAlloc => "numa-local-alloc",
        }
    }
}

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
    /// Force ReferenceIndexer parity check (auto-enabled up to 100,000 ops).
    #[arg(long)]
    exactness: bool,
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

struct AbortGuard<'a> {
    gate: &'a Gate,
    aborted: &'a AtomicBool,
    armed: bool,
}

impl Drop for AbortGuard<'_> {
    fn drop(&mut self) {
        if self.armed {
            self.aborted.store(true, Ordering::Release);
            self.gate.abort();
        }
    }
}

struct TempFile(PathBuf);

impl Drop for TempFile {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.0);
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct Totals {
    requests: u64,
    stored_events: u64,
    removed_events: u64,
    cleared_events: u64,
    request_blocks: u64,
    stored_blocks: u64,
    removed_blocks: u64,
}

impl Totals {
    fn add(&mut self, kind: OpKind) -> Result<()> {
        let inc = |dst: &mut u64, delta: u64, label: &str| -> Result<()> {
            *dst = dst
                .checked_add(delta)
                .with_context(|| format!("{label} overflow"))?;
            Ok(())
        };
        match kind {
            OpKind::Query { len, .. } => {
                inc(&mut self.requests, 1, "request count")?;
                inc(&mut self.request_blocks, len as u64, "request block total")
            }
            OpKind::Stored { len, .. } => {
                inc(&mut self.stored_events, 1, "stored event count")?;
                inc(&mut self.stored_blocks, len as u64, "stored block total")
            }
            OpKind::Removed { len, .. } => {
                inc(&mut self.removed_events, 1, "removed event count")?;
                inc(&mut self.removed_blocks, len as u64, "removed block total")
            }
            OpKind::Cleared => inc(&mut self.cleared_events, 1, "cleared event count"),
        }
    }

    fn block_ops(&self) -> Result<u64> {
        self.request_blocks
            .checked_add(self.stored_blocks)
            .and_then(|s| s.checked_add(self.removed_blocks))
            .context("corpus block-op total overflow")
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
struct WorkerKey {
    worker: u64,
    dp_rank: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum OpKind {
    Query {
        start: usize,
        len: usize,
    },
    Stored {
        parent: Option<SequenceHash>,
        start: usize,
        len: usize,
    },
    Removed {
        start: usize,
        len: usize,
    },
    Cleared,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct CorpusOp {
    id: u32,
    deadline_ns: u64,
    worker: WorkerKey,
    kind: OpKind,
}

struct Corpus {
    source: String,
    result_source: String,
    ref_ns: u64,
    totals: Totals,
    block_ops: u64,
    query_hashes: Vec<ContentHash>,
    stored_blocks: Vec<StoredBlock>,
    removed_hashes: Vec<SequenceHash>,
    ops: Vec<CorpusOp>,
}

impl Corpus {
    fn from_parts(
        name: &str,
        ref_ns: u64,
        query_hashes: Vec<ContentHash>,
        stored_blocks: Vec<StoredBlock>,
        removed_hashes: Vec<SequenceHash>,
        ops: Vec<CorpusOp>,
    ) -> Result<Self> {
        let mut totals = Totals::default();
        for op in &ops {
            totals.add(op.kind)?;
        }
        let block_ops = totals.block_ops()?;
        Ok(Self {
            source: name.to_owned(),
            result_source: name.to_owned(),
            ref_ns: ref_ns.max(1),
            totals,
            block_ops,
            query_hashes,
            stored_blocks,
            removed_hashes,
            ops,
        })
    }
}

struct LaneOp {
    target_ns: u64,
    group: u32,
    op_id: u32,
    worker: WorkerKey,
    kind: OpKind,
}

struct LaneJob {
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
    deadline_pending: &'a [AtomicU32],
    aborted: &'a AtomicBool,
}

struct LaneOut {
    lookup_ns: Vec<u64>,
    apply_ns: Vec<u64>,
    last_done_ns: Option<u64>,
    max_query_score: u32,
    rejected: usize,
    first_err: Option<(u32, WorkerKey, ApplyError)>,
    pinned: bool,
    worker_ids: Vec<(usize, u32, WorkerKey)>,
}

struct CpuPlan {
    shard_cpus: Vec<Option<usize>>,
    lane_cpus: Vec<Option<usize>>,
}

impl CpuPlan {
    fn unpinned(shards: usize, lanes: usize) -> Self {
        Self {
            shard_cpus: vec![None; shards],
            lane_cpus: vec![None; lanes],
        }
    }
}

struct NumaTopology {
    nodes: Vec<Vec<usize>>,
    ok: bool,
    quota: Option<usize>,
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
    max_fin_ns: u64,
    max_query_score: u32,
    rejected: usize,
    first_err: Option<(u32, WorkerKey, ApplyError)>,
    all_pinned: bool,
    rev: BTreeMap<(usize, u32), WorkerKey>,
    ev_slots: BTreeMap<WorkerKey, u32>,
}

struct PacedMetrics {
    offered: f64,
    drain_ms: f64,
    kept_up: bool,
}

fn sh_of(xs: &[ShardedChainIndex], s: usize) -> (&ShardedChainIndex, usize) {
    xs.get(s).map_or((&xs[0], s), |i| (i, 0))
}

fn blk(s: u64, c: u64) -> StoredBlock {
    StoredBlock {
        seq_hash: SequenceHash(s),
        content_hash: ContentHash(c),
    }
}

fn sanitize_source(path: &Path) -> String {
    let base = path
        .file_name()
        .and_then(|n| n.to_str())
        .filter(|s| !s.is_empty())
        .unwrap_or("trace");
    base.chars()
        .map(|c| if c.is_whitespace() { '_' } else { c })
        .collect()
}

fn read_u8<R: Read>(r: &mut R) -> Result<u8> {
    let mut b = [0u8; 1];
    r.read_exact(&mut b)?;
    Ok(b[0])
}

fn read_u32<R: Read>(r: &mut R) -> Result<u32> {
    let mut b = [0u8; 4];
    r.read_exact(&mut b)?;
    Ok(u32::from_le_bytes(b))
}

fn read_u64<R: Read>(r: &mut R) -> Result<u64> {
    let mut b = [0u8; 8];
    r.read_exact(&mut b)?;
    Ok(u64::from_le_bytes(b))
}

fn read_slab<R: Read, T>(
    r: &mut R,
    words: usize,
    mut build: impl FnMut(&[u64]) -> T,
) -> Result<Vec<T>> {
    let cnt = usize::try_from(read_u64(r)?).context("corpus slab count overflow")?;
    let elem_bytes = words
        .checked_mul(8)
        .context("slab element width overflow")?;
    let _total_bytes = cnt
        .checked_mul(elem_bytes)
        .context("corpus slab byte-size overflow")?;
    let mut out = Vec::with_capacity(cnt.min(1 << 20));
    let chunk_elems = (65_536 / elem_bytes).max(1);
    let mut buf = vec![0u8; chunk_elems * elem_bytes];
    let mut ws = [0u64; 2];
    let mut rem = cnt;
    while rem > 0 {
        let take = rem.min(chunk_elems);
        let slice = &mut buf[..take * elem_bytes];
        r.read_exact(slice)?;
        for raw in slice.chunks_exact(elem_bytes) {
            for (dst, c) in ws[..words].iter_mut().zip(raw.as_chunks::<8>().0) {
                *dst = u64::from_le_bytes(*c);
            }
            out.push(build(&ws[..words]));
        }
        rem -= take;
    }
    Ok(out)
}

fn check_slab_bounds(start: u64, len: u32, cap: usize, label: &str) -> Result<(usize, usize)> {
    let s = usize::try_from(start).with_context(|| format!("{label} slab offset overflow"))?;
    let l = len as usize;
    ensure!(
        s.checked_add(l).is_some_and(|e| e <= cap),
        "{label} slab slice {s}..+{l} out of bounds (len {cap})"
    );
    Ok((s, l))
}

fn load_smgmck01_reader<R: Read>(
    r: &mut R,
    source: String,
    result_source: String,
) -> Result<Corpus> {
    let mut magic = [0u8; 8];
    r.read_exact(&mut magic)
        .with_context(|| format!("truncated header in {source}"))?;
    ensure!(&magic == MAGIC, "not an SMGMCK01 corpus: {source}");
    let version = read_u32(r)?;
    ensure!(
        version == FORMAT_VERSION,
        "unsupported SMGMCK01 version {version} (expected {FORMAT_VERSION}) in {source}"
    );
    let _block_size = read_u32(r)?;
    let ref_ns = read_u64(r)?.max(1);
    for _ in 0..4 {
        let _header_meta = read_u64(r)?;
    }
    let want = Totals {
        requests: read_u64(r)?,
        stored_events: read_u64(r)?,
        removed_events: read_u64(r)?,
        cleared_events: read_u64(r)?,
        request_blocks: read_u64(r)?,
        stored_blocks: read_u64(r)?,
        removed_blocks: read_u64(r)?,
    };
    let _want_bops = want.block_ops()?;
    let plen = read_u64(r)?;
    let got_path = io::copy(&mut r.by_ref().take(plen), &mut io::sink())?;
    ensure!(got_path == plen, "truncated trace path in {source}");

    let query_hashes = read_slab(r, 1, |w| ContentHash(w[0]))?;
    let stored_blocks = read_slab(r, 2, |w| blk(w[0], w[1]))?;
    let removed_hashes = read_slab(r, 1, |w| SequenceHash(w[0]))?;

    let nops = usize::try_from(read_u64(r)?).context("corpus operation count overflow")?;
    let mut ops = Vec::with_capacity(nops.min(1 << 20));
    let mut got = Totals::default();
    let mut prev_dl = 0u64;
    let mut prev_was_event = false;
    for exp in 0..nops {
        let id = read_u32(r)?;
        let dl = read_u64(r)?;
        let wid = read_u64(r)?;
        let k = read_u8(r)?;
        ensure!(
            id as usize == exp,
            "non-dense operation id {id} (expected {exp}) in {source}"
        );
        if exp > 0 {
            ensure!(
                dl >= prev_dl,
                "operations not deadline-sorted at op {exp} ({dl} < {prev_dl}) in {source}"
            );
            ensure!(
                !(dl == prev_dl && prev_was_event && k == 0),
                "query follows event at equal deadline {dl} (op {exp}) in {source}"
            );
        }
        prev_was_event = if exp > 0 && dl == prev_dl {
            prev_was_event || k != 0
        } else {
            k != 0
        };
        prev_dl = dl;
        let (dp_rank, kind) = match k {
            0 => {
                let (s, l) =
                    check_slab_bounds(read_u64(r)?, read_u32(r)?, query_hashes.len(), "query")?;
                (0, OpKind::Query { start: s, len: l })
            }
            1 => {
                let dp = read_u32(r)?;
                let _event_id = read_u64(r)?;
                let has_parent = read_u8(r)? != 0;
                let parent_raw = read_u64(r)?;
                let _has_start = read_u8(r)?;
                let _start_pos = read_u32(r)?;
                let (s, l) =
                    check_slab_bounds(read_u64(r)?, read_u32(r)?, stored_blocks.len(), "stored")?;
                (
                    dp,
                    OpKind::Stored {
                        parent: has_parent.then_some(SequenceHash(parent_raw)),
                        start: s,
                        len: l,
                    },
                )
            }
            2 => {
                let dp = read_u32(r)?;
                let _event_id = read_u64(r)?;
                let (s, l) =
                    check_slab_bounds(read_u64(r)?, read_u32(r)?, removed_hashes.len(), "removed")?;
                (dp, OpKind::Removed { start: s, len: l })
            }
            3 => {
                let dp = read_u32(r)?;
                let _event_id = read_u64(r)?;
                (dp, OpKind::Cleared)
            }
            other => bail!("unknown operation kind {other} at op {exp} in {source}"),
        };
        got.add(kind)?;
        ops.push(CorpusOp {
            id,
            deadline_ns: dl,
            worker: WorkerKey {
                worker: wid,
                dp_rank,
            },
            kind,
        });
    }
    let trailing = io::copy(&mut r.by_ref().take(1), &mut io::sink())?;
    ensure!(trailing == 0, "trailing bytes in corpus: {source}");
    ensure!(
        got == want,
        "corpus header totals mismatch in {source}: header={want:?}, decoded={got:?}"
    );
    let block_ops = got.block_ops()?;
    Ok(Corpus {
        source,
        result_source,
        ref_ns,
        totals: got,
        block_ops,
        query_hashes,
        stored_blocks,
        removed_hashes,
        ops,
    })
}

fn load_smgmck01(path: &Path) -> Result<Corpus> {
    let file =
        File::open(path).with_context(|| format!("failed to open corpus {}", path.display()))?;
    let mut reader = BufReader::with_capacity(1 << 20, file);
    load_smgmck01_reader(
        &mut reader,
        path.display().to_string(),
        sanitize_source(path),
    )
}

fn encode_smgmck01<W: Write>(corpus: &Corpus, w: &mut W) -> Result<()> {
    let max_worker = corpus
        .ops
        .iter()
        .map(|op| op.worker.worker.saturating_add(1))
        .max()
        .unwrap_or(1);
    w.write_all(MAGIC)?;
    w.write_all(&FORMAT_VERSION.to_le_bytes())?;
    w.write_all(&16u32.to_le_bytes())?;
    w.write_all(&corpus.ref_ns.to_le_bytes())?;
    for v in [1u64, 1, 1, max_worker] {
        w.write_all(&v.to_le_bytes())?;
    }
    for v in [
        corpus.totals.requests,
        corpus.totals.stored_events,
        corpus.totals.removed_events,
        corpus.totals.cleared_events,
        corpus.totals.request_blocks,
        corpus.totals.stored_blocks,
        corpus.totals.removed_blocks,
    ] {
        w.write_all(&v.to_le_bytes())?;
    }
    let path_bytes = corpus.source.as_bytes();
    w.write_all(&(path_bytes.len() as u64).to_le_bytes())?;
    w.write_all(path_bytes)?;

    w.write_all(&(corpus.query_hashes.len() as u64).to_le_bytes())?;
    for h in &corpus.query_hashes {
        w.write_all(&h.0.to_le_bytes())?;
    }
    w.write_all(&(corpus.stored_blocks.len() as u64).to_le_bytes())?;
    for b in &corpus.stored_blocks {
        w.write_all(&b.seq_hash.0.to_le_bytes())?;
        w.write_all(&b.content_hash.0.to_le_bytes())?;
    }
    w.write_all(&(corpus.removed_hashes.len() as u64).to_le_bytes())?;
    for h in &corpus.removed_hashes {
        w.write_all(&h.0.to_le_bytes())?;
    }
    w.write_all(&(corpus.ops.len() as u64).to_le_bytes())?;
    for op in &corpus.ops {
        w.write_all(&op.id.to_le_bytes())?;
        w.write_all(&op.deadline_ns.to_le_bytes())?;
        w.write_all(&op.worker.worker.to_le_bytes())?;
        match op.kind {
            OpKind::Query { start, len } => {
                w.write_all(&[0u8])?;
                w.write_all(&(start as u64).to_le_bytes())?;
                w.write_all(&(len as u32).to_le_bytes())?;
            }
            OpKind::Stored { parent, start, len } => {
                w.write_all(&[1u8])?;
                w.write_all(&op.worker.dp_rank.to_le_bytes())?;
                w.write_all(&u64::from(op.id).to_le_bytes())?;
                w.write_all(&[u8::from(parent.is_some())])?;
                w.write_all(&parent.map_or(0, |p| p.0).to_le_bytes())?;
                w.write_all(&[0u8])?;
                w.write_all(&0u32.to_le_bytes())?;
                w.write_all(&(start as u64).to_le_bytes())?;
                w.write_all(&(len as u32).to_le_bytes())?;
            }
            OpKind::Removed { start, len } => {
                w.write_all(&[2u8])?;
                w.write_all(&op.worker.dp_rank.to_le_bytes())?;
                w.write_all(&u64::from(op.id).to_le_bytes())?;
                w.write_all(&(start as u64).to_le_bytes())?;
                w.write_all(&(len as u32).to_le_bytes())?;
            }
            OpKind::Cleared => {
                w.write_all(&[3u8])?;
                w.write_all(&op.worker.dp_rank.to_le_bytes())?;
                w.write_all(&u64::from(op.id).to_le_bytes())?;
            }
        }
    }
    w.flush()?;
    Ok(())
}

fn truncate_corpus(corpus: &mut Corpus, max_ops: usize) -> Result<()> {
    if max_ops >= corpus.ops.len() {
        return Ok(());
    }
    corpus.ops.truncate(max_ops);
    let mut totals = Totals::default();
    for op in &corpus.ops {
        totals.add(op.kind)?;
    }
    corpus.totals = totals;
    corpus.block_ops = totals.block_ops()?;
    corpus.ref_ns = corpus.ops.last().map_or(1, |op| op.deadline_ns.max(1));
    corpus.source = format!("{}[..{max_ops}]", corpus.source);
    corpus.result_source = format!("{}[..{max_ops}]", corpus.result_source);
    Ok(())
}

fn synthetic(workers: usize, reqs: usize, ref_ns: u64) -> Corpus {
    let (mut hs, mut bs, mut rs, mut ops) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
    let mut live = vec![Vec::new(); workers];
    let mut totals = Totals::default();
    let mut next_id = 0u32;
    let step = (ref_ns / reqs.max(1) as u64).max(1);
    for r in 0..reqs {
        let (w, g) = ((r * 7 + 3) % workers, (r / 8) as u32 % 16);
        let dl = r as u64 * step;
        let wk = WorkerKey {
            worker: w as u64,
            dp_rank: 0,
        };
        let mk = |p| compute_content_hash(&[if p < 8 { g } else { r as u32 + 16 }, p]);
        let req: Vec<_> = (0..24u32).map(mk).collect();
        let seqs = request_prefix_hashes(&req);
        ops.push(CorpusOp {
            id: next_id,
            deadline_ns: dl,
            worker: wk,
            kind: OpKind::Query {
                start: hs.len(),
                len: 24,
            },
        });
        next_id += 1;
        hs.extend_from_slice(&req);
        totals.requests += 1;
        totals.request_blocks += 24;
        if !live[w].is_empty() {
            let n = live[w].len();
            ops.push(CorpusOp {
                id: next_id,
                deadline_ns: dl,
                worker: wk,
                kind: OpKind::Removed {
                    start: rs.len(),
                    len: n,
                },
            });
            next_id += 1;
            rs.extend(live[w].drain(..).rev());
            totals.removed_events += 1;
            totals.removed_blocks += n as u64;
        }
        ops.push(CorpusOp {
            id: next_id,
            deadline_ns: dl,
            worker: wk,
            kind: OpKind::Stored {
                parent: None,
                start: bs.len(),
                len: 24,
            },
        });
        next_id += 1;
        bs.extend(req.iter().zip(&seqs).map(|(&c, &s)| blk(s.0, c.0)));
        live[w].extend_from_slice(&seqs);
        totals.stored_events += 1;
        totals.stored_blocks += 24;
    }
    let src = format!("synthetic({workers}w,{reqs}r)");
    let block_ops = totals.request_blocks + totals.stored_blocks + totals.removed_blocks;
    Corpus {
        source: src.clone(),
        result_source: src,
        ref_ns,
        totals,
        block_ops,
        query_hashes: hs,
        stored_blocks: bs,
        removed_hashes: rs,
        ops,
    }
}

fn proc_status_field(prefix: &str) -> Option<String> {
    let st = fs::read_to_string("/proc/self/status").ok()?;
    st.lines()
        .find_map(|l| l.strip_prefix(prefix))
        .map(|v| v.trim().to_owned())
}

fn read_vm_hwm_mib() -> Option<f64> {
    let raw = proc_status_field("VmHWM:")?;
    let kib: f64 = raw.split_whitespace().next()?.parse().ok()?;
    kib.is_finite().then_some(kib / 1024.0)
}

fn parse_cpulist(list: &str) -> Option<Vec<usize>> {
    let trimmed = list.trim();
    if trimmed.is_empty() {
        return None;
    }
    let mut out = Vec::new();
    for part in trimmed.split(',') {
        let p = part.trim();
        let (a, b) = p.split_once('-').unwrap_or((p, p));
        let (lo, hi) = (a.parse::<usize>().ok()?, b.parse::<usize>().ok()?);
        if lo > hi {
            return None;
        }
        out.extend(lo..=hi);
    }
    Some(out)
}

fn read_cpu_to_node() -> Option<BTreeMap<usize, usize>> {
    let mut map = BTreeMap::new();
    for entry in fs::read_dir("/sys/devices/system/node").ok()? {
        let entry = entry.ok()?;
        let name = entry.file_name();
        let Some(num) = name.to_str().and_then(|n| n.strip_prefix("node")) else {
            continue;
        };
        let Ok(node) = num.parse::<usize>() else {
            continue;
        };
        let text = fs::read_to_string(entry.path().join("cpulist")).ok()?;
        if text.trim().is_empty() {
            continue;
        }
        for cpu in parse_cpulist(&text)? {
            map.insert(cpu, node);
        }
    }
    (!map.is_empty()).then_some(map)
}

fn discover_numa_nodes() -> NumaTopology {
    let quota = thread::available_parallelism().ok().map(usize::from);
    let Some(allowed) = proc_status_field("Cpus_allowed_list:").and_then(|s| parse_cpulist(&s))
    else {
        return NumaTopology {
            nodes: Vec::new(),
            ok: false,
            quota,
        };
    };
    let Some(cpu_to_node) = read_cpu_to_node() else {
        return NumaTopology {
            nodes: Vec::new(),
            ok: false,
            quota,
        };
    };
    let mut nodes = BTreeMap::<usize, Vec<usize>>::new();
    let mut seen_cores = HashSet::new();
    let mut ok = true;
    for cpu in allowed {
        let rd = |f| {
            fs::read_to_string(format!("/sys/devices/system/cpu/cpu{cpu}/topology/{f}"))
                .ok()?
                .trim()
                .parse::<usize>()
                .ok()
        };
        match (
            rd("physical_package_id"),
            rd("core_id"),
            cpu_to_node.get(&cpu),
        ) {
            (Some(pkg), Some(core), Some(&node)) => {
                if seen_cores.insert((pkg, core)) {
                    nodes.entry(node).or_default().push(cpu);
                }
            }
            _ => ok = false,
        }
    }
    let nodes: Vec<Vec<usize>> = nodes.into_values().collect();
    let valid = ok && !nodes.is_empty();
    NumaTopology {
        nodes,
        ok: valid,
        quota,
    }
}

fn pin(cpu: usize) -> bool {
    let link = fs::read_link("/proc/thread-self").ok();
    let tid = link.and_then(|p| p.file_name()?.to_str().map(str::to_owned));
    let a = cpu.to_string();
    let run = |id: String| Command::new("taskset").args(["-cp", &a, &id]).output();
    tid.is_some_and(|id| run(id).is_ok_and(|o| o.status.success()))
}

fn max_local_lps(nodes: &[Vec<usize>], shards: usize, usable: usize) -> usize {
    let upper = usable / shards;
    (1..=upper)
        .rev()
        .find(|&lps| nodes.iter().map(|n| n.len() / lps).sum::<usize>() >= shards)
        .unwrap_or(0)
}

fn plan_numa_cpus(nodes: &[Vec<usize>], shards: usize, lanes: usize) -> Result<CpuPlan> {
    ensure!(
        !nodes.is_empty(),
        "no NUMA nodes with physical cores available"
    );
    let lps = lanes / shards;
    let ns = nodes.len();
    let mut cur = vec![0usize; ns];
    let mut shard_cpus = Vec::with_capacity(shards);
    let mut lane_cpus = Vec::with_capacity(lanes);
    for s in 0..shards {
        let node = (0..ns)
            .map(|d| (s + d) % ns)
            .find(|&k| nodes[k].len() - cur[k] >= lps)
            .ok_or_else(|| {
                let caps: Vec<usize> = nodes.iter().map(Vec::len).collect();
                anyhow!(
                    "cannot place {shards} shard(s) x {lps} lane(s) on single NUMA nodes \
                     (node physical-core capacities: {caps:?})"
                )
            })?;
        let slice = &nodes[node][cur[node]..cur[node] + lps];
        cur[node] += lps;
        shard_cpus.push(Some(slice[0]));
        lane_cpus.extend(slice.iter().copied().map(Some));
    }
    Ok(CpuPlan {
        shard_cpus,
        lane_cpus,
    })
}

fn build_index(
    shards: usize,
    max_w: usize,
    pm: Placement,
    shard_cpus: &[Option<usize>],
    strict_pin: bool,
) -> Result<(Vec<ShardedChainIndex>, bool)> {
    let mk = |n: usize, cpu: Option<usize>| -> Result<(ShardedChainIndex, bool)> {
        let pinned = match cpu {
            Some(c) => {
                let ok = pin(c);
                ensure!(ok || !strict_pin, "failed to pin index builder to cpu {c}");
                ok
            }
            None => {
                ensure!(!strict_pin, "missing CPU assignment for index builder");
                false
            }
        };
        let idx = ShardedChainIndex::new(n, max_w);
        let b = [blk(1, 1)];
        for s in 0..n {
            let w = idx.intern_worker_in(s, &format!("warm-{s}"))?;
            let mut m = ChainBlockMap::default();
            idx.apply_stored(w, &b, None, &mut m)?;
            idx.remove_worker(w, m);
        }
        Ok((idx, pinned))
    };
    let jobs: Vec<_> = match pm {
        Placement::Unpinned => vec![(shards, None)],
        Placement::NumaLocal => vec![(shards, shard_cpus.first().copied().flatten())],
        Placement::NumaLocalAlloc => (0..shards)
            .map(|s| (1, shard_cpus.get(s).copied().flatten()))
            .collect(),
    };
    // Scoped threads keep main's affinity. numa-local builds one ShardedChainIndex on shard 0's
    // first CPU, so other shards' initial slabs fault on that node; numa-local-alloc builds each
    // shard on its own NUMA node's CPU.
    thread::scope(|sc| {
        let hs: Vec<_> = jobs
            .into_iter()
            .map(|(n, x)| sc.spawn(move || mk(n, x)))
            .collect();
        hs.into_iter()
            .try_fold((Vec::with_capacity(shards), true), |(mut out, ok), h| {
                let (idx, p) = h
                    .join()
                    .map_err(|_| anyhow!("index builder thread panicked"))??;
                out.push(idx);
                Ok((out, ok && p))
            })
    })
}

fn check_exact(
    xs: &[ShardedChainIndex],
    c: &Corpus,
    rev: &BTreeMap<(usize, u32), WorkerKey>,
    ids: &BTreeMap<WorkerKey, u32>,
) -> Result<usize> {
    let mut r = ReferenceIndexer::new();
    for op in &c.ops {
        match op.kind {
            OpKind::Query { .. } => {}
            OpKind::Stored { parent, start, len } => {
                let id = *ids.get(&op.worker).context("unmapped reference worker")?;
                r.apply_stored(id, &c.stored_blocks[start..start + len], parent)?;
            }
            OpKind::Removed { start, len } => {
                let id = *ids.get(&op.worker).context("unmapped reference worker")?;
                r.apply_removed(id, &c.removed_hashes[start..start + len]);
            }
            OpKind::Cleared => {
                let id = *ids.get(&op.worker).context("unmapped reference worker")?;
                r.apply_cleared(id);
            }
        }
    }
    let mut got = BTreeSet::new();
    for (i, idx) in xs.iter().enumerate() {
        for (w, pos, ch, sh) in idx.debug_blocks() {
            let s = if xs.len() == 1 {
                ShardedChainIndex::shard_of(w)
            } else {
                i
            };
            let wk = rev.get(&(s, w)).context("unmapped worker in index")?;
            got.insert((
                *ids.get(wk).context("unmapped reference worker")?,
                pos,
                ch,
                sh,
            ));
        }
    }
    ensure!(got == r.blocks(), "live block mismatch");
    Ok(got.len())
}

fn run_lane(job: LaneJob, env: &LaneEnv<'_>, gate: &Gate) -> Result<Option<LaneOut>> {
    let mut guard = AbortGuard {
        gate,
        aborted: env.aborted,
        armed: true,
    };
    let pinned = match job.cpu {
        Some(c) => {
            let ok = pin(c);
            ensure!(ok || !env.strict_pin, "failed to pin lane to cpu {c}");
            ok
        }
        None => {
            ensure!(!env.strict_pin, "missing CPU assignment for lane");
            false
        }
    };
    let (sh, sl) = sh_of(env.indexes, job.shard);
    let mut wmap = BTreeMap::new();
    for cw in job.workers {
        let id = sh.intern_worker_in(sl, &format!("w-{}-dp-{}", cw.worker, cw.dp_rank))?;
        wmap.insert(cw, (id, ChainBlockMap::default()));
    }
    let n_ops = job.ops.len();
    let mut lookup_ns = Vec::with_capacity(n_ops / 2);
    let mut apply_ns = Vec::with_capacity(n_ops);
    let mut last_done_ns = None;
    let mut max_query_score = 0u32;
    let mut rejected = 0usize;
    let mut first_err = None;
    let Some(start) = gate.wait() else {
        guard.armed = false;
        return Ok(None);
    };
    for op in &job.ops {
        while let Some(rem) = op
            .target_ns
            .checked_sub(start.elapsed().as_nanos() as u64)
            .filter(|&r| r > 0)
        {
            if env.aborted.load(Ordering::Acquire) {
                guard.armed = false;
                return Ok(None);
            }
            if rem > 250_000 {
                thread::sleep(Duration::from_nanos(rem - 150_000));
            }
            spin_loop();
        }
        if let OpKind::Query { start: s, len: l } = op.kind {
            let t0 = Instant::now();
            let hs = &env.corpus.query_hashes[s..s + l];
            let mut best = 0u32;
            if env.query_mode == QueryMode::AllShards && env.indexes.len() == 1 {
                env.indexes[0].score_into(hs, |c| c.0, false, |_, score| best = best.max(score));
            } else {
                let (first, count) = match env.query_mode {
                    QueryMode::AllShards => (0, env.shards),
                    QueryMode::LocalFirst => (job.shard, env.shards),
                    QueryMode::ShardLocal => (job.shard, 1),
                };
                for k in 0..count {
                    let (i, u) = sh_of(env.indexes, (first + k) % env.shards);
                    i.score_shard_into(u, hs, |c| c.0, false, |_, score| best = best.max(score));
                }
            }
            black_box(best);
            let t1 = Instant::now();
            env.deadline_pending[op.group as usize].fetch_sub(1, Ordering::Release);
            max_query_score = max_query_score.max(best);
            lookup_ns.push(t1.saturating_duration_since(t0).as_nanos() as u64);
            last_done_ns = Some(t1.saturating_duration_since(start).as_nanos() as u64);
            continue;
        }
        let pending = &env.deadline_pending[op.group as usize];
        let mut spins = 0u32;
        while pending.load(Ordering::Acquire) != 0 {
            if env.aborted.load(Ordering::Acquire) {
                guard.armed = false;
                return Ok(None);
            }
            spins = spins.wrapping_add(1);
            if spins.is_multiple_of(1024) {
                thread::yield_now();
            } else {
                spin_loop();
            }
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
                        first_err = Some((op.op_id, op.worker, err));
                    }
                }
            }
            OpKind::Removed { start: s, len: l } => {
                sh.apply_removed(*id, &env.corpus.removed_hashes[s..s + l], m);
            }
            OpKind::Cleared => sh.apply_cleared(*id, m),
            OpKind::Query { .. } => {}
        }
        let t1 = Instant::now();
        apply_ns.push(t1.saturating_duration_since(t0).as_nanos() as u64);
        last_done_ns = Some(t1.saturating_duration_since(start).as_nanos() as u64);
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
        worker_ids,
    }))
}

fn execute_replay(
    corpus: &Corpus,
    cfg: &ReplayConfig<'_>,
) -> Result<(Vec<ShardedChainIndex>, ReplayStats)> {
    let lps = cfg.lanes / cfg.shards;
    let mut l_ops: Vec<Vec<LaneOp>> = (0..cfg.lanes).map(|_| Vec::new()).collect();
    let mut l_ws = vec![BTreeSet::new(); cfg.lanes];
    let mut ev_slots = BTreeMap::new();
    let mut prev_dl = None;
    let mut deadline_q = Vec::<u32>::new();
    for op in &corpus.ops {
        if prev_dl != Some(op.deadline_ns) {
            prev_dl = Some(op.deadline_ns);
            deadline_q.push(0);
        }
        let group = u32::try_from(deadline_q.len() - 1).context("deadline group overflow")?;
        let target_ns = if cfg.win_ns > 0 {
            ((u128::from(op.deadline_ns) * u128::from(cfg.win_ns)) / u128::from(corpus.ref_ns))
                as u64
        } else {
            0
        };
        let lane = if matches!(op.kind, OpKind::Query { .. }) {
            let slot = &mut deadline_q[group as usize];
            *slot = slot
                .checked_add(1)
                .context("deadline query count overflow")?;
            (op.worker.worker as usize) % cfg.lanes
        } else {
            let next = u32::try_from(ev_slots.len()).context("worker id overflow")?;
            let slot = *ev_slots.entry(op.worker).or_insert(next) as usize;
            let l = (slot % cfg.shards) * lps + (slot / cfg.shards) % lps;
            l_ws[l].insert(op.worker);
            l
        };
        l_ops[lane].push(LaneOp {
            target_ns,
            group,
            op_id: op.id,
            worker: op.worker,
            kind: op.kind,
        });
    }
    let sw = |s| l_ws[s * lps..(s + 1) * lps].iter().map(BTreeSet::len).sum();
    let peak_ws: usize = (0..cfg.shards).map(sw).max().unwrap_or(0);
    ensure!(
        peak_ws <= MAX_W,
        "shard has {peak_ws} workers (max {MAX_W})"
    );
    let max_w = peak_ws.clamp(256, MAX_W);
    let (idxs, build_pinned) = build_index(
        cfg.shards,
        max_w,
        cfg.placement,
        &cfg.plan.shard_cpus,
        cfg.strict_pin,
    )?;
    let deadline_pending: Box<[AtomicU32]> = deadline_q.into_iter().map(AtomicU32::new).collect();
    let aborted = AtomicBool::new(false);
    let gate = Gate::new(cfg.lanes);
    let env = LaneEnv {
        indexes: &idxs,
        shards: cfg.shards,
        corpus,
        query_mode: cfg.query_mode,
        strict_pin: cfg.strict_pin,
        deadline_pending: &deadline_pending,
        aborted: &aborted,
    };
    let mut stats = ReplayStats {
        lookup_ns: Vec::new(),
        apply_ns: Vec::new(),
        max_fin_ns: 0,
        max_query_score: 0,
        rejected: 0,
        first_err: None,
        all_pinned: cfg.pin_req && build_pinned,
        rev: BTreeMap::new(),
        ev_slots,
    };
    thread::scope(|scope| -> Result<()> {
        let mut hs = Vec::with_capacity(cfg.lanes);
        for (l, ((ops, workers), &cpu)) in l_ops
            .into_iter()
            .zip(l_ws)
            .zip(&cfg.plan.lane_cpus)
            .enumerate()
        {
            let job = LaneJob {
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
                    aborted.store(true, Ordering::Release);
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
                Ok(Ok(Some(out))) => {
                    stats.lookup_ns.extend(out.lookup_ns);
                    stats.apply_ns.extend(out.apply_ns);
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
                    stats
                        .rev
                        .extend(out.worker_ids.into_iter().map(|(s, id, cw)| ((s, id), cw)));
                }
                Ok(Ok(None)) => {}
                Ok(Err(e)) => _ = err.get_or_insert(e),
                Err(_) => _ = err.get_or_insert_with(|| anyhow!("lane thread panicked")),
            }
        }
        err.map_or(Ok(()), Err)?;
        ensure!(rel.is_some(), "start gate aborted");
        Ok(())
    })?;
    Ok((idxs, stats))
}

fn check_rejected(stats: &ReplayStats) -> Result<()> {
    if let Some((op_id, wk, ref err)) = stats.first_err {
        bail!(
            "rejected {} store event(s); first at op {op_id} worker=({},dp={}): {err}",
            stats.rejected,
            wk.worker,
            wk.dp_rank
        );
    }
    ensure!(
        stats.rejected == 0,
        "rejected {} store event(s)",
        stats.rejected
    );
    Ok(())
}

fn make_temp_path(tag: &str) -> TempFile {
    let seq = TEMP_SEQ.fetch_add(1, Ordering::Relaxed);
    TempFile(env::temp_dir().join(format!(
        "smg-mooncake-numa-{}-{}-{seq}.smgmck01",
        tag,
        std::process::id()
    )))
}

fn roundtrip_temp(corpus: &Corpus, tag: &str) -> Result<Corpus> {
    let tmp = make_temp_path(tag);
    {
        let mut w = BufWriter::new(File::create(&tmp.0)?);
        encode_smgmck01(corpus, &mut w)?;
    }
    load_smgmck01(&tmp.0)
}

fn self_test_loader() -> Result<()> {
    let c0 = compute_content_hash(&[1, 0]);
    let c1 = compute_content_hash(&[1, 1]);
    let seqs = request_prefix_hashes(&[c0, c1]);
    let wk = WorkerKey {
        worker: 7,
        dp_rank: 2,
    };
    let q_wk = WorkerKey {
        worker: wk.worker,
        dp_rank: 0,
    };
    let op = |id, deadline_ns, worker, kind| CorpusOp {
        id,
        deadline_ns,
        worker,
        kind,
    };
    let all_kinds = Corpus::from_parts(
        "fixture",
        1_000,
        vec![c0, c1],
        vec![blk(seqs[0].0, c0.0), blk(seqs[1].0, c1.0)],
        vec![seqs[1]],
        vec![
            op(0, 10, q_wk, OpKind::Query { start: 0, len: 2 }),
            op(
                1,
                10,
                wk,
                OpKind::Stored {
                    parent: None,
                    start: 0,
                    len: 1,
                },
            ),
            op(
                2,
                20,
                wk,
                OpKind::Stored {
                    parent: Some(seqs[0]),
                    start: 1,
                    len: 1,
                },
            ),
            op(3, 30, wk, OpKind::Removed { start: 0, len: 1 }),
            op(4, 40, wk, OpKind::Cleared),
        ],
    )?;
    let dec = roundtrip_temp(&all_kinds, "all-kinds")?;
    let blks_eq = dec.stored_blocks.len() == all_kinds.stored_blocks.len()
        && dec
            .stored_blocks
            .iter()
            .zip(&all_kinds.stored_blocks)
            .all(|(a, b)| a.seq_hash == b.seq_hash && a.content_hash == b.content_hash);
    ensure!(
        dec.totals == all_kinds.totals
            && dec.ops == all_kinds.ops
            && dec.query_hashes == all_kinds.query_hashes
            && dec.removed_hashes == all_kinds.removed_hashes
            && blks_eq,
        "SMGMCK01 all-kinds roundtrip mismatch"
    );

    let store_then_clear = Corpus::from_parts(
        "stc",
        100,
        Vec::new(),
        vec![blk(seqs[0].0, c0.0)],
        Vec::new(),
        vec![
            op(
                0,
                0,
                wk,
                OpKind::Stored {
                    parent: None,
                    start: 0,
                    len: 1,
                },
            ),
            op(1, 10, wk, OpKind::Cleared),
        ],
    )?;
    let mut raw = Vec::new();
    encode_smgmck01(&store_then_clear, &mut raw)?;
    // Offset of nops: 120 header + 3 path + 8 q(0) + (8 + 16) s(1) + 8 r(0) = 163.
    let nops_off = 120 + store_then_clear.source.len() + 8 + (8 + 16) + 8;
    ensure!(
        raw[nops_off..nops_off + 8] == 2u64.to_le_bytes(),
        "unexpected nops offset in fixture"
    );
    let mut dropped_trailing = raw.clone();
    dropped_trailing[nops_off..nops_off + 8].copy_from_slice(&1u64.to_le_bytes());
    ensure!(
        load_smgmck01_reader(
            &mut Cursor::new(&dropped_trailing),
            "t1".into(),
            "t1".into()
        )
        .is_err(),
        "loader accepted omitted clear with trailing bytes"
    );
    let clear_op_bytes = 21 + 12;
    let mut dropped_eof = dropped_trailing[..dropped_trailing.len() - clear_op_bytes].to_vec();
    ensure!(
        load_smgmck01_reader(&mut Cursor::new(&dropped_eof), "t2".into(), "t2".into()).is_err(),
        "loader accepted omitted clear at clean EOF"
    );
    dropped_eof[80..88].copy_from_slice(&0u64.to_le_bytes());
    dropped_eof.push(0xAA);
    let err = load_smgmck01_reader(&mut Cursor::new(&dropped_eof), "t3".into(), "t3".into())
        .err()
        .context("loader accepted trailing bytes")?;
    ensure!(
        format!("{err:#}").contains("trailing bytes"),
        "expected trailing bytes error, got: {err:#}"
    );

    let mut bad_magic = raw.clone();
    bad_magic[0] = b'X';
    let mag_err = load_smgmck01_reader(&mut Cursor::new(&bad_magic), "m".into(), "m".into())
        .err()
        .context("loader accepted bad magic")?;
    ensure!(
        format!("{mag_err:#}").contains("SMGMCK01"),
        "expected magic error, got: {mag_err:#}"
    );

    let mut bad_ver = raw;
    bad_ver[8..12].copy_from_slice(&2u32.to_le_bytes());
    let ver_err = load_smgmck01_reader(&mut Cursor::new(&bad_ver), "v2".into(), "v2".into())
        .err()
        .context("loader accepted version 2")?;
    ensure!(
        format!("{ver_err:#}").contains("version 2"),
        "expected version error, got: {ver_err:#}"
    );

    let mut bad_order = store_then_clear;
    bad_order.query_hashes.push(c0);
    bad_order.totals.requests = 1;
    bad_order.totals.request_blocks = 1;
    bad_order.totals.cleared_events = 0;
    bad_order.ops[1] = CorpusOp {
        id: 1,
        deadline_ns: 0,
        worker: wk,
        kind: OpKind::Query { start: 0, len: 1 },
    };
    let mut bad_order_raw = Vec::new();
    encode_smgmck01(&bad_order, &mut bad_order_raw)?;
    ensure!(
        load_smgmck01_reader(&mut Cursor::new(&bad_order_raw), "ord".into(), "ord".into()).is_err(),
        "loader accepted query after event at equal deadline"
    );

    let missing = Path::new("/nonexistent-smg-mooncake-corpus.smgmck01");
    let open_err = load_smgmck01(missing)
        .err()
        .context("loader accepted missing path")?;
    ensure!(
        format!("{open_err:#}").contains("nonexistent-smg-mooncake-corpus.smgmck01"),
        "expected missing path in open error, got: {open_err:#}"
    );
    Ok(())
}

fn self_test_numa_plan() -> Result<()> {
    let asym = vec![vec![0, 1, 2], vec![3]];
    ensure!(
        plan_numa_cpus(&asym, 2, 4).is_err(),
        "asymmetric [3,1] must reject 2 shards x 2 lanes"
    );
    let ok_asym = plan_numa_cpus(&asym, 2, 2)?;
    ensure!(
        ok_asym.shard_cpus == vec![Some(0), Some(3)] && ok_asym.lane_cpus == vec![Some(0), Some(3)],
        "unexpected asymmetric 2x1 plan"
    );

    let sym3 = vec![vec![0, 1, 2], vec![3, 4, 5]];
    ensure!(
        plan_numa_cpus(&sym3, 3, 6).is_err(),
        "symmetric [3,3] must reject 3 shards x 2 lanes"
    );
    let ok_sym3 = plan_numa_cpus(&sym3, 3, 3)?;
    ensure!(
        ok_sym3.shard_cpus == vec![Some(0), Some(3), Some(1)],
        "unexpected symmetric 3x1 plan"
    );

    let partial = vec![(0..32).collect::<Vec<_>>(), (32..48).collect::<Vec<_>>()];
    ensure!(
        plan_numa_cpus(&partial, 2, 48).is_err(),
        "[32,16] must reject 2 shards x 24 lanes"
    );
    ensure!(
        max_local_lps(&partial, 2, 48) == 16,
        "expected max_local_lps=16 on [32,16] with 2 shards"
    );
    let ok_part = plan_numa_cpus(&partial, 2, 32)?;
    ensure!(
        ok_part.lane_cpus[..16]
            .iter()
            .all(|c| c.is_some_and(|x| x < 32))
            && ok_part.lane_cpus[16..]
                .iter()
                .all(|c| c.is_some_and(|x| x >= 32)),
        "expected each shard pinned to one NUMA node"
    );

    let two_sock = vec![(0..32).collect::<Vec<_>>(), (32..64).collect::<Vec<_>>()];
    ensure!(
        max_local_lps(&two_sock, 1, 64) == 32,
        "1 shard fits 32 local lanes"
    );
    ensure!(
        plan_numa_cpus(&two_sock, 1, 64).is_err(),
        "1 shard x 64 lanes must not span 2 NUMA nodes"
    );
    Ok(())
}

fn self_test_replay_semantics() -> Result<()> {
    let syn = synthetic(16, 256, 100_000_000);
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
    let (idxs, stats) = execute_replay(&syn, &cfg2)?;
    check_rejected(&stats)?;
    ensure!(
        stats.max_query_score <= 8,
        "equal-deadline store ran before query (max_query_score={})",
        stats.max_query_score
    );
    check_exact(&idxs, &syn, &stats.rev, &stats.ev_slots)?;

    let empty = Corpus::from_parts("empty", 100, Vec::new(), Vec::new(), Vec::new(), Vec::new())?;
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
        empty_stats.max_fin_ns == 0,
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
    Ok(())
}

fn run_self_tests() -> Result<()> {
    self_test_loader()?;
    self_test_numa_plan()?;
    self_test_replay_semantics()?;
    Ok(())
}

fn run_bench() -> Result<()> {
    let args = Args::parse();
    let shards = args.shards;
    let env_tr = env::var("SMG_MOONCAKE_TRACE").ok().map(PathBuf::from);
    let trace = args.trace.or(env_tr).filter(|p| !p.as_os_str().is_empty());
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

    let topo = discover_numa_nodes();
    let node_caps: Vec<usize> = topo.nodes.iter().map(Vec::len).collect();
    let phys: usize = node_caps.iter().sum();
    let usable = phys.min(topo.quota.unwrap_or(usize::MAX));
    let is_local = args.placement != Placement::Unpinned;
    if args.bench && is_local {
        ensure!(
            topo.ok,
            "cannot satisfy --placement {} under --bench: Linux NUMA/CPU topology unavailable",
            args.placement.as_str()
        );
    }
    let def_l = if args.bench {
        if is_local {
            max_local_lps(&topo.nodes, shards, usable).saturating_mul(shards)
        } else {
            let cap = if topo.ok {
                usable
            } else {
                topo.quota.unwrap_or(shards)
            };
            (cap.max(shards) / shards) * shards
        }
    } else if is_local && topo.ok {
        let lps = max_local_lps(&topo.nodes, shards, usable.min(4.max(shards)));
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
            "cannot place {shards} shard(s) NUMA-locally under --bench (nodes={node_caps:?}, quota={:?})",
            topo.quota
        );
    }
    let lanes = (args.lanes.unwrap_or(def_l).max(shards) / shards) * shards;
    if args.bench {
        if let Some(q) = topo.quota {
            ensure!(
                lanes <= q,
                "requested {lanes} lane(s) exceeds available CPU parallelism {q}"
            );
        }
    }
    let (plan, pin_req) = if !is_local {
        (CpuPlan::unpinned(shards, lanes), false)
    } else if args.bench {
        (plan_numa_cpus(&topo.nodes, shards, lanes)?, true)
    } else if topo.ok && topo.quota.is_none_or(|q| lanes <= q) {
        match plan_numa_cpus(&topo.nodes, shards, lanes) {
            Ok(p) => (p, true),
            Err(_) => (CpuPlan::unpinned(shards, lanes), false),
        }
    } else {
        (CpuPlan::unpinned(shards, lanes), false)
    };

    let win_ns = match args.offered_rate {
        Some(r) if !r.is_finite() => bail!("non-finite --offered-rate"),
        Some(r) if r <= 0.0 => 0,
        Some(r) => {
            let ns = (corpus.block_ops as f64 / r) * 1e9;
            ensure!(
                ns.is_finite() && ns <= u64::MAX as f64,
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
            "local placement {} requested under --bench but not all threads were pinned",
            args.placement.as_str()
        );
    }
    check_rejected(&stats)?;

    // Sample VmHWM before check_exact so ReferenceIndexer allocations do not inflate RSS.
    let hwm_mib = read_vm_hwm_mib();
    let st = |i: &ShardedChainIndex| i.stats().arena_chunk_bytes + i.stats().slab_bytes;
    let idx_b: usize = idxs.iter().map(st).sum();
    let exact = if args.exactness || corpus.ops.len() <= AUTO_EXACTNESS_MAX_OPS {
        let live = check_exact(&idxs, &corpus, &stats.rev, &stats.ev_slots)?;
        format!("exactness ok (live={live})")
    } else {
        "exactness skipped".into()
    };

    stats.lookup_ns.sort_unstable();
    stats.apply_ns.sort_unstable();
    let pct = |s: &[u64], n: usize, d: usize| {
        let i = s.len().saturating_mul(n).div_ceil(d).saturating_sub(1);
        s.get(i).map_or(0.0, |&v| v as f64 / 1e3)
    };
    let achieved = corpus.block_ops as f64 / (stats.max_fin_ns.max(1) as f64 / 1e9);
    let paced = (win_ns > 0).then(|| {
        let offered = corpus.block_ops as f64 * 1e9 / win_ns as f64;
        let drain_ms = stats.max_fin_ns.saturating_sub(win_ns) as f64 / 1e6;
        let kept_up =
            stats.max_fin_ns <= win_ns.saturating_mul(110) / 100 && achieved >= offered * 0.99;
        PacedMetrics {
            offered,
            drain_ms,
            kept_up,
        }
    });
    let (lp50, lp99, lp999) = (
        pct(&stats.lookup_ns, 50, 100),
        pct(&stats.lookup_ns, 99, 100),
        pct(&stats.lookup_ns, 999, 1000),
    );
    let (ap50, ap99, ap999) = (
        pct(&stats.apply_ns, 50, 100),
        pct(&stats.apply_ns, 99, 100),
        pct(&stats.apply_ns, 999, 1000),
    );
    let place = args.placement.as_str();
    let qmode = args.query_mode.as_str();
    let hwm_col = hwm_mib.map_or_else(|| "-".to_owned(), |v| format!("{v:.1}"));
    let (off_col, ku_col, drain_col) = match paced {
        Some(ref p) => (
            format!("{:.2}M", p.offered / 1e6),
            p.kept_up.to_string(),
            format!("{:.2}", p.drain_ms),
        ),
        None => ("uncapped".into(), "na".into(), "na".into()),
    };
    println!(
        "source={} numa_nodes={} lanes={} pin={} shards={} placement={place} query_mode={qmode} offered={off_col} achieved={:.2}M block_ops/s kept_up={ku_col} drain_ms={drain_col} lookup_us(p50={lp50:.2},p99={lp99:.2},p99.9={lp999:.2}) apply_us(p50={ap50:.2},p99={ap99:.2},p99.9={ap999:.2}) vm_hwm_mib={hwm_col} index_mib={:.1} {exact}",
        corpus.source,
        topo.nodes.len(),
        lanes,
        stats.all_pinned,
        shards,
        achieved / 1e6,
        idx_b as f64 / 1_048_576.0,
    );
    if args.bench {
        if let Some(hwm) = hwm_mib {
            if let Some(ref p) = paced {
                println!(
                    "RESULT metric=mooncake_replay_lookup_p99_us value={lp99:.2} unit=us source={} shards={shards} lanes={lanes} pin={} placement={place} query_mode={qmode} offered={:.0} achieved_block_ops_per_sec={achieved:.0} kept_up={} apply_p99_us={ap99:.2} drain_ms={:.2} vm_hwm_mib={hwm:.1}",
                    corpus.result_source,
                    stats.all_pinned,
                    p.offered,
                    p.kept_up,
                    p.drain_ms,
                );
            } else {
                println!(
                    "RESULT metric=mooncake_replay_block_ops_per_sec value={achieved:.0} unit=block_ops_per_sec source={} shards={shards} lanes={lanes} pin={} placement={place} query_mode={qmode} offered=uncapped lookup_p99_us={lp99:.2} apply_p99_us={ap99:.2} vm_hwm_mib={hwm:.1}",
                    corpus.result_source,
                    stats.all_pinned,
                );
            }
        } else {
            eprintln!("note: /proc/self/status VmHWM unreadable; omitting RESULT");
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

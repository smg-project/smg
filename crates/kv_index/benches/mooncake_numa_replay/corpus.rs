//! `SMGMCK01` v1 corpus codec, synthetic generator, and deadline/window validation.

use std::{
    collections::hash_map::RandomState,
    env,
    ffi::OsString,
    fs::{self, File, OpenOptions},
    hash::{BuildHasher, Hasher},
    io::{self, BufReader, BufWriter, Cursor, Read, Write},
    path::{Path, PathBuf},
    sync::atomic::{AtomicUsize, Ordering},
};

use anyhow::{bail, ensure, Context, Result};
use kv_index::{
    compute_content_hash, request_prefix_hashes, ContentHash, SequenceHash, StoredBlock,
};

const MAGIC: &[u8; 8] = b"SMGMCK01";
const FORMAT_VERSION: u32 = 1;
static TEMP_SEQ: AtomicUsize = AtomicUsize::new(0);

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
pub(super) struct WorkerKey {
    pub(super) worker: u64,
    pub(super) dp_rank: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum OpKind {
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
pub(super) struct CorpusOp {
    pub(super) id: u32,
    pub(super) deadline_ns: u64,
    pub(super) worker: WorkerKey,
    pub(super) kind: OpKind,
}

pub(super) struct Corpus {
    pub(super) source: String,
    pub(super) result_source: String,
    pub(super) ref_ns: u64,
    totals: Totals,
    pub(super) block_ops: u64,
    pub(super) query_hashes: Vec<ContentHash>,
    pub(super) stored_blocks: Vec<StoredBlock>,
    pub(super) removed_hashes: Vec<SequenceHash>,
    pub(super) ops: Vec<CorpusOp>,
}

impl Corpus {
    pub(super) fn from_parts(
        name: &str,
        ref_ns: u64,
        query_hashes: Vec<ContentHash>,
        stored_blocks: Vec<StoredBlock>,
        removed_hashes: Vec<SequenceHash>,
        ops: Vec<CorpusOp>,
    ) -> Result<Self> {
        ensure!(ref_ns > 0, "zero reference window in {name}");
        let mut totals = Totals::default();
        for op in &ops {
            ensure!(
                op.deadline_ns <= ref_ns,
                "operation {} deadline {} exceeds reference window {ref_ns} in {name}",
                op.id,
                op.deadline_ns
            );
            totals.add(op.kind)?;
        }
        let block_ops = totals.block_ops()?;
        Ok(Self {
            source: name.to_owned(),
            result_source: name.to_owned(),
            ref_ns,
            totals,
            block_ops,
            query_hashes,
            stored_blocks,
            removed_hashes,
            ops,
        })
    }
}

pub(super) fn blk(s: u64, c: u64) -> StoredBlock {
    StoredBlock {
        seq_hash: SequenceHash(s),
        content_hash: ContentHash(c),
    }
}

pub(super) fn resolve_trace_path(
    cli: Option<PathBuf>,
    env_val: Option<OsString>,
) -> Option<PathBuf> {
    cli.or_else(|| env_val.map(PathBuf::from))
        .filter(|p| !p.as_os_str().is_empty())
}

pub(super) fn validate_timed_corpus(corpus: &Corpus) -> Result<()> {
    ensure!(
        corpus.ref_ns > 0,
        "zero reference window in {}",
        corpus.source
    );
    ensure!(
        !corpus.ops.is_empty() && corpus.block_ops > 0,
        "cannot run timed replay on zero-work corpus {} (ops={}, block_ops={})",
        corpus.source,
        corpus.ops.len(),
        corpus.block_ops
    );
    Ok(())
}

pub(super) fn scale_deadline_ns(deadline_ns: u64, win_ns: u64, ref_ns: u64) -> Result<u64> {
    ensure!(ref_ns > 0, "zero corpus reference window");
    ensure!(
        deadline_ns <= ref_ns,
        "operation deadline {deadline_ns} exceeds reference window {ref_ns}"
    );
    if win_ns == 0 {
        return Ok(0);
    }
    let scaled = (u128::from(deadline_ns) * u128::from(win_ns)) / u128::from(ref_ns);
    u64::try_from(scaled).context("scaled deadline overflow")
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

fn read_u8<R: Read>(r: &mut R, what: &str) -> Result<u8> {
    let mut b = [0u8; 1];
    r.read_exact(&mut b)
        .with_context(|| format!("failed to read {what}"))?;
    Ok(b[0])
}

fn read_u32<R: Read>(r: &mut R, what: &str) -> Result<u32> {
    let mut b = [0u8; 4];
    r.read_exact(&mut b)
        .with_context(|| format!("failed to read {what}"))?;
    Ok(u32::from_le_bytes(b))
}

fn read_u64<R: Read>(r: &mut R, what: &str) -> Result<u64> {
    let mut b = [0u8; 8];
    r.read_exact(&mut b)
        .with_context(|| format!("failed to read {what}"))?;
    Ok(u64::from_le_bytes(b))
}

fn read_slab<R: Read, T>(
    r: &mut R,
    label: &str,
    words: usize,
    mut build: impl FnMut(&[u64]) -> T,
) -> Result<Vec<T>> {
    let cnt =
        usize::try_from(read_u64(r, "slab length").with_context(|| format!("in {label} slab"))?)
            .with_context(|| format!("{label} slab count overflow"))?;
    let elem_bytes = words
        .checked_mul(8)
        .with_context(|| format!("{label} slab element width overflow"))?;
    let _total_bytes = cnt
        .checked_mul(elem_bytes)
        .with_context(|| format!("{label} slab byte-size overflow"))?;
    let mut out = Vec::with_capacity(cnt.min(1 << 20));
    let chunk_elems = (65_536 / elem_bytes).max(1);
    let mut buf = vec![0u8; chunk_elems * elem_bytes];
    let mut ws = [0u64; 2];
    let mut rem = cnt;
    while rem > 0 {
        let take = rem.min(chunk_elems);
        let slice = &mut buf[..take * elem_bytes];
        r.read_exact(slice).with_context(|| {
            format!(
                "truncated {label} slab (decoded {}/{} entries)",
                cnt - rem,
                cnt
            )
        })?;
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

fn decode_op<R: Read>(
    r: &mut R,
    exp: usize,
    ref_ns: u64,
    logical_workers: u64,
    slab_lens: (usize, usize, usize),
    prev_key: &mut Option<(u64, bool, u64)>,
) -> Result<CorpusOp> {
    let (query_len, stored_len, removed_len) = slab_lens;
    let id = read_u32(r, "op id")?;
    let dl = read_u64(r, "op deadline_ns")?;
    let wid = read_u64(r, "op worker_id")?;
    let k = read_u8(r, "op kind")?;
    ensure!(
        id as usize == exp,
        "non-dense operation id {id} (expected {exp})"
    );
    ensure!(
        dl <= ref_ns,
        "operation {exp} deadline {dl} exceeds reference window {ref_ns}"
    );
    ensure!(
        wid < logical_workers,
        "operation {exp} worker id {wid} out of bounds (logical_workers={logical_workers})"
    );
    let is_event = k != 0;
    let key = (dl, is_event, wid);
    if let Some((prev_dl, prev_is_event, prev_wid)) = *prev_key {
        ensure!(
            dl >= prev_dl,
            "operations not deadline-sorted at op {exp} ({dl} < {prev_dl})"
        );
        ensure!(
            !(dl == prev_dl && prev_is_event && !is_event),
            "query follows event at equal deadline {dl} (op {exp})"
        );
        ensure!(
            key >= (prev_dl, prev_is_event, prev_wid),
            "operations not worker-sorted at equal deadline {dl} (op {exp}: worker {wid} < {prev_wid})"
        );
    }
    *prev_key = Some(key);
    let (dp_rank, kind) = match k {
        0 => {
            let start = read_u64(r, "query slab start")?;
            let len = read_u32(r, "query slab len")?;
            let (s, l) = check_slab_bounds(start, len, query_len, "query")?;
            (0, OpKind::Query { start: s, len: l })
        }
        1 => {
            let dp = read_u32(r, "stored dp_rank")?;
            let _event_id = read_u64(r, "stored event_id")?;
            let has_parent_raw = read_u8(r, "stored has_parent")?;
            let parent_raw = read_u64(r, "stored parent")?;
            let has_start_raw = read_u8(r, "stored has_start_position")?;
            let start_pos_raw = read_u32(r, "stored start_position")?;
            ensure!(
                has_parent_raw <= 1,
                "invalid has_parent flag {has_parent_raw} at op {exp}"
            );
            ensure!(
                has_parent_raw != 0 || parent_raw == 0,
                "non-zero parent {parent_raw:#x} with has_parent=0 at op {exp}"
            );
            ensure!(
                has_start_raw <= 1,
                "invalid has_start_position flag {has_start_raw} at op {exp}"
            );
            ensure!(
                has_start_raw != 0 || start_pos_raw == 0,
                "non-zero start_position {start_pos_raw} with has_start_position=0 at op {exp}"
            );
            let start = read_u64(r, "stored slab start")?;
            let len = read_u32(r, "stored slab len")?;
            let (s, l) = check_slab_bounds(start, len, stored_len, "stored")?;
            (
                dp,
                OpKind::Stored {
                    parent: (has_parent_raw == 1).then_some(SequenceHash(parent_raw)),
                    start: s,
                    len: l,
                },
            )
        }
        2 => {
            let dp = read_u32(r, "removed dp_rank")?;
            let _event_id = read_u64(r, "removed event_id")?;
            let start = read_u64(r, "removed slab start")?;
            let len = read_u32(r, "removed slab len")?;
            let (s, l) = check_slab_bounds(start, len, removed_len, "removed")?;
            (dp, OpKind::Removed { start: s, len: l })
        }
        3 => {
            let dp = read_u32(r, "cleared dp_rank")?;
            let _event_id = read_u64(r, "cleared event_id")?;
            (dp, OpKind::Cleared)
        }
        other => bail!("unknown operation kind {other} at op {exp}"),
    };
    Ok(CorpusOp {
        id,
        deadline_ns: dl,
        worker: WorkerKey {
            worker: wid,
            dp_rank,
        },
        kind,
    })
}

fn decode_smgmck01_reader<R: Read>(
    r: &mut R,
    source: &str,
    result_source: String,
) -> Result<Corpus> {
    let mut magic = [0u8; 8];
    r.read_exact(&mut magic).context("truncated magic header")?;
    ensure!(&magic == MAGIC, "not an SMGMCK01 corpus");
    let version = read_u32(r, "header version")?;
    ensure!(
        version == FORMAT_VERSION,
        "unsupported SMGMCK01 version {version} (expected {FORMAT_VERSION})"
    );
    let _block_size = read_u32(r, "header block_size")?;
    let ref_ns = read_u64(r, "header reference window")?;
    ensure!(ref_ns > 0, "zero reference window");
    for _ in 0..3 {
        let _header_meta = read_u64(r, "header metadata")?;
    }
    let logical_workers = read_u64(r, "header logical_workers")?;
    let want = Totals {
        requests: read_u64(r, "header totals.requests")?,
        stored_events: read_u64(r, "header totals.stored_events")?,
        removed_events: read_u64(r, "header totals.removed_events")?,
        cleared_events: read_u64(r, "header totals.cleared_events")?,
        request_blocks: read_u64(r, "header totals.request_blocks")?,
        stored_blocks: read_u64(r, "header totals.stored_blocks")?,
        removed_blocks: read_u64(r, "header totals.removed_blocks")?,
    };
    let _want_bops = want.block_ops()?;
    let plen = read_u64(r, "header trace path length")?;
    let got_path = io::copy(&mut r.by_ref().take(plen), &mut io::sink())
        .context("failed to read header trace path")?;
    ensure!(
        got_path == plen,
        "truncated trace path (read {got_path} of {plen} bytes)"
    );

    let query_hashes = read_slab(r, "query_hashes", 1, |w| ContentHash(w[0]))?;
    let stored_blocks = read_slab(r, "stored_blocks", 2, |w| blk(w[0], w[1]))?;
    let removed_hashes = read_slab(r, "removed_hashes", 1, |w| SequenceHash(w[0]))?;

    let nops = usize::try_from(read_u64(r, "operation count")?)
        .context("corpus operation count overflow")?;
    let slab_lens = (
        query_hashes.len(),
        stored_blocks.len(),
        removed_hashes.len(),
    );
    let mut ops = Vec::with_capacity(nops.min(1 << 20));
    let mut got = Totals::default();
    let mut prev_key: Option<(u64, bool, u64)> = None;
    let mut max_wid: Option<u64> = None;
    for exp in 0..nops {
        let op = decode_op(r, exp, ref_ns, logical_workers, slab_lens, &mut prev_key)
            .with_context(|| format!("failed to decode op {exp} of {nops}"))?;
        max_wid = Some(max_wid.map_or(op.worker.worker, |m| m.max(op.worker.worker)));
        got.add(op.kind)
            .with_context(|| format!("totals overflow at op {exp} of {nops}"))?;
        ops.push(op);
    }
    let trailing = io::copy(&mut r.by_ref().take(1), &mut io::sink())
        .context("failed to check trailing bytes")?;
    ensure!(trailing == 0, "trailing bytes after operations");
    ensure!(
        got == want,
        "corpus header totals mismatch: header={want:?}, decoded={got:?}"
    );
    if let Some(max_w) = max_wid {
        let want_workers = max_w.checked_add(1).context("logical_workers overflow")?;
        ensure!(
            logical_workers == want_workers,
            "corpus header logical_workers mismatch: header={logical_workers}, expected={want_workers} (max_worker_id={max_w})"
        );
    }
    let block_ops = got.block_ops()?;
    Ok(Corpus {
        source: source.to_owned(),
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

fn load_smgmck01_reader<R: Read>(
    r: &mut R,
    source: String,
    result_source: String,
) -> Result<Corpus> {
    decode_smgmck01_reader(r, &source, result_source)
        .with_context(|| format!("failed to decode SMGMCK01 corpus {source}"))
}

pub(super) fn load_smgmck01(path: &Path) -> Result<Corpus> {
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

pub(super) fn truncate_corpus(corpus: &mut Corpus, max_ops: usize) -> Result<()> {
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
    corpus.ref_ns = corpus.ops.last().map_or(corpus.ref_ns, |op| {
        if op.deadline_ns > 0 {
            op.deadline_ns
        } else {
            corpus.ref_ns
        }
    });
    corpus.source = format!("{}[..{max_ops}]", corpus.source);
    corpus.result_source = format!("{}[..{max_ops}]", corpus.result_source);
    Ok(())
}

pub(super) fn synthetic(workers: usize, reqs: usize, ref_ns: u64) -> Corpus {
    let ref_ns = ref_ns.max(1);
    let (mut hs, mut bs, mut rs, mut ops) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
    let mut live = vec![Vec::new(); workers];
    let mut totals = Totals::default();
    let mut next_id = 0u32;
    let denom = reqs.max(1) as u128;
    for r in 0..reqs {
        let (w, g) = ((r * 7 + 3) % workers, (r / 8) as u32 % 16);
        let dl = ((r as u128 * u128::from(ref_ns)) / denom) as u64;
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

fn temp_corpus_path(dir: &Path, tag: &str) -> PathBuf {
    let seq = TEMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let pid = std::process::id();
    let mut hasher = RandomState::new().build_hasher();
    hasher.write_u32(pid);
    hasher.write_usize(seq);
    let nonce = hasher.finish();
    dir.join(format!(
        "smg-mooncake-numa-{tag}-{pid}-{nonce:016x}-{seq}.smgmck01"
    ))
}

fn create_unique_temp(mut next_path: impl FnMut(usize) -> PathBuf) -> Result<(TempFile, File)> {
    const MAX_ATTEMPTS: usize = 64;
    for attempt in 0..MAX_ATTEMPTS {
        let path = next_path(attempt);
        match OpenOptions::new().write(true).create_new(true).open(&path) {
            Ok(file) => return Ok((TempFile(path), file)),
            Err(e) if e.kind() == io::ErrorKind::AlreadyExists && attempt + 1 < MAX_ATTEMPTS => {}
            Err(e) => {
                return Err(e)
                    .with_context(|| format!("failed to create temp corpus {}", path.display()));
            }
        }
    }
    bail!("exhausted temp corpus filename attempts")
}

pub(super) fn roundtrip_temp(corpus: &Corpus, tag: &str) -> Result<Corpus> {
    let dir = env::temp_dir();
    let (tmp, file) = create_unique_temp(|_| temp_corpus_path(&dir, tag))?;
    {
        let mut w = BufWriter::new(file);
        encode_smgmck01(corpus, &mut w)?;
    }
    load_smgmck01(&tmp.0)
}

pub(super) fn self_test_loader() -> Result<()> {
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

    let trunc_slab_err = load_smgmck01_reader(
        &mut Cursor::new(&raw[..nops_off - 16]),
        "trunc-slab.smgmck01".into(),
        "trunc-slab.smgmck01".into(),
    )
    .err()
    .context("loader accepted truncated stored_blocks slab")?;
    let trunc_slab_msg = format!("{trunc_slab_err:#}");
    ensure!(
        trunc_slab_msg.contains("trunc-slab.smgmck01") && trunc_slab_msg.contains("stored_blocks"),
        "expected path and slab context on truncated slab, got: {trunc_slab_msg}"
    );
    let trunc_op_err = load_smgmck01_reader(
        &mut Cursor::new(&raw[..raw.len() - 4]),
        "trunc-op.smgmck01".into(),
        "trunc-op.smgmck01".into(),
    )
    .err()
    .context("loader accepted truncated op")?;
    let trunc_op_msg = format!("{trunc_op_err:#}");
    ensure!(
        trunc_op_msg.contains("trunc-op.smgmck01") && trunc_op_msg.contains("op 1"),
        "expected path and op context on truncated op, got: {trunc_op_msg}"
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

    let mut bad_ver = raw.clone();
    bad_ver[8..12].copy_from_slice(&2u32.to_le_bytes());
    let ver_err = load_smgmck01_reader(&mut Cursor::new(&bad_ver), "v2".into(), "v2".into())
        .err()
        .context("loader accepted version 2")?;
    ensure!(
        format!("{ver_err:#}").contains("version 2"),
        "expected version error, got: {ver_err:#}"
    );

    let mut zero_win = raw.clone();
    zero_win[16..24].copy_from_slice(&0u64.to_le_bytes());
    let zw_err = load_smgmck01_reader(&mut Cursor::new(&zero_win), "zw".into(), "zw".into())
        .err()
        .context("loader accepted zero reference window")?;
    ensure!(
        format!("{zw_err:#}").contains("zero reference window"),
        "expected zero reference window error, got: {zw_err:#}"
    );

    let mut oob_wid = raw.clone();
    // Op 0 (Stored) is 21 + 38 = 59 bytes; op 1 (Cleared) worker_id sits at +12 (id + deadline).
    let op1_wid_off = nops_off + 8 + 59 + 12;
    ensure!(
        oob_wid[op1_wid_off..op1_wid_off + 8] == 7u64.to_le_bytes(),
        "unexpected op 1 worker_id offset in fixture"
    );
    oob_wid[op1_wid_off..op1_wid_off + 8].copy_from_slice(&8u64.to_le_bytes());
    let wid_err = load_smgmck01_reader(&mut Cursor::new(&oob_wid), "wid".into(), "wid".into())
        .err()
        .context("loader accepted worker id >= logical_workers")?;
    ensure!(
        format!("{wid_err:#}").contains("logical_workers"),
        "expected logical_workers error, got: {wid_err:#}"
    );

    let wk6 = WorkerKey {
        worker: 6,
        dp_rank: 2,
    };
    let two_workers = Corpus::from_parts(
        "tw",
        100,
        Vec::new(),
        vec![blk(seqs[0].0, c0.0)],
        Vec::new(),
        vec![
            op(
                0,
                0,
                wk6,
                OpKind::Stored {
                    parent: None,
                    start: 0,
                    len: 1,
                },
            ),
            op(1, 10, wk, OpKind::Cleared),
        ],
    )?;
    let mut overstated_lw = Vec::new();
    encode_smgmck01(&two_workers, &mut overstated_lw)?;
    let tw_op1_wid_off = 120 + two_workers.source.len() + 8 + (8 + 16) + 8 + 8 + 59 + 12;
    ensure!(
        overstated_lw[48..56] == 8u64.to_le_bytes()
            && overstated_lw[tw_op1_wid_off..tw_op1_wid_off + 8] == 7u64.to_le_bytes(),
        "unexpected overstated logical_workers fixture offsets"
    );
    overstated_lw[tw_op1_wid_off..tw_op1_wid_off + 8].copy_from_slice(&6u64.to_le_bytes());
    let lw_err = load_smgmck01_reader(&mut Cursor::new(&overstated_lw), "lw".into(), "lw".into())
        .err()
        .context("loader accepted overstated logical_workers header")?;
    ensure!(
        format!("{lw_err:#}").contains("logical_workers mismatch"),
        "expected logical_workers mismatch error, got: {lw_err:#}"
    );
    let empty_corpus =
        Corpus::from_parts("emp", 100, Vec::new(), Vec::new(), Vec::new(), Vec::new())?;
    let mut empty_raw = Vec::new();
    encode_smgmck01(&empty_corpus, &mut empty_raw)?;
    let empty_dec = load_smgmck01_reader(&mut Cursor::new(&empty_raw), "emp".into(), "emp".into())?;
    ensure!(
        empty_dec.ops.is_empty(),
        "empty corpus must still load cleanly"
    );

    let op0_off = nops_off + 8;
    let mut bad_sp = raw.clone();
    ensure!(
        bad_sp[op0_off + 42] == 0 && bad_sp[op0_off + 43..op0_off + 47] == 0u32.to_le_bytes(),
        "unexpected op 0 start_position offset in fixture"
    );
    bad_sp[op0_off + 43..op0_off + 47].copy_from_slice(&7u32.to_le_bytes());
    let sp_err = load_smgmck01_reader(&mut Cursor::new(&bad_sp), "sp".into(), "sp".into())
        .err()
        .context("loader accepted non-zero start_position with has_start_position=0")?;
    ensure!(
        format!("{sp_err:#}").contains("has_start_position=0"),
        "expected has_start_position=0 error, got: {sp_err:#}"
    );
    bad_sp[op0_off + 42] = 1;
    load_smgmck01_reader(&mut Cursor::new(&bad_sp), "sp-ok".into(), "sp-ok".into())?;

    let mut bad_hp_flag = raw.clone();
    bad_hp_flag[op0_off + 33] = 2;
    ensure!(
        load_smgmck01_reader(&mut Cursor::new(&bad_hp_flag), "hpf".into(), "hpf".into()).is_err(),
        "loader accepted invalid has_parent flag"
    );
    let mut bad_hs_flag = raw.clone();
    bad_hs_flag[op0_off + 42] = 2;
    ensure!(
        load_smgmck01_reader(&mut Cursor::new(&bad_hs_flag), "hsf".into(), "hsf".into()).is_err(),
        "loader accepted invalid has_start_position flag"
    );

    let child_store = Corpus::from_parts(
        "cs",
        100,
        Vec::new(),
        vec![blk(seqs[1].0, c1.0)],
        Vec::new(),
        vec![op(
            0,
            0,
            wk,
            OpKind::Stored {
                parent: Some(SequenceHash(0xDEAD_BEEF)),
                start: 0,
                len: 1,
            },
        )],
    )?;
    let mut child_raw = Vec::new();
    encode_smgmck01(&child_store, &mut child_raw)?;
    let cs_op0 = 120 + child_store.source.len() + 8 + (8 + 16) + 8 + 8;
    ensure!(
        child_raw[cs_op0 + 33] == 1
            && child_raw[cs_op0 + 34..cs_op0 + 42] == 0xDEAD_BEEFu64.to_le_bytes(),
        "unexpected child_store parent offset in fixture"
    );
    child_raw[cs_op0 + 33] = 0;
    let par_err = load_smgmck01_reader(&mut Cursor::new(&child_raw), "par".into(), "par".into())
        .err()
        .context("loader accepted non-zero parent with has_parent=0")?;
    ensure!(
        format!("{par_err:#}").contains("has_parent=0"),
        "expected has_parent=0 error, got: {par_err:#}"
    );

    let mut oob_dl = raw;
    // First op deadline starts at nops_off + 8 (nops) + 4 (id).
    let op0_dl_off = nops_off + 12;
    oob_dl[op0_dl_off..op0_dl_off + 8].copy_from_slice(&101u64.to_le_bytes());
    let dl_err = load_smgmck01_reader(&mut Cursor::new(&oob_dl), "dl".into(), "dl".into())
        .err()
        .context("loader accepted out-of-window deadline")?;
    ensure!(
        format!("{dl_err:#}").contains("exceeds reference window"),
        "expected out-of-window deadline error, got: {dl_err:#}"
    );
    ensure!(
        Corpus::from_parts("z", 0, Vec::new(), Vec::new(), Vec::new(), Vec::new()).is_err(),
        "Corpus::from_parts accepted zero reference window"
    );
    ensure!(
        Corpus::from_parts(
            "oob",
            10,
            Vec::new(),
            Vec::new(),
            Vec::new(),
            vec![op(0, 11, wk, OpKind::Cleared)],
        )
        .is_err(),
        "Corpus::from_parts accepted out-of-window deadline"
    );
    ensure!(
        scale_deadline_ns(1_000_000_000, 1_000_000_000, 0).is_err()
            && scale_deadline_ns(101, 100, 100).is_err(),
        "scale_deadline_ns accepted malformed window/deadline"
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

    let w0 = WorkerKey {
        worker: 0,
        dp_rank: 0,
    };
    let w1 = WorkerKey {
        worker: 1,
        dp_rank: 0,
    };
    let w2 = WorkerKey {
        worker: 2,
        dp_rank: 0,
    };
    let rev_ev = Corpus::from_parts(
        "rev-ev",
        100,
        Vec::new(),
        vec![blk(seqs[0].0, c0.0)],
        Vec::new(),
        vec![
            op(
                0,
                0,
                w1,
                OpKind::Stored {
                    parent: None,
                    start: 0,
                    len: 1,
                },
            ),
            op(
                1,
                0,
                w0,
                OpKind::Stored {
                    parent: None,
                    start: 0,
                    len: 1,
                },
            ),
        ],
    )?;
    let mut rev_ev_raw = Vec::new();
    encode_smgmck01(&rev_ev, &mut rev_ev_raw)?;
    let rev_ev_err = load_smgmck01_reader(&mut Cursor::new(&rev_ev_raw), "re".into(), "re".into())
        .err()
        .context("loader accepted decreasing worker_id in equal-deadline events")?;
    ensure!(
        format!("{rev_ev_err:#}").contains("worker-sorted"),
        "expected worker-sorted error for events, got: {rev_ev_err:#}"
    );
    let rev_q = Corpus::from_parts(
        "rev-q",
        100,
        vec![c0],
        Vec::new(),
        Vec::new(),
        vec![
            op(0, 0, w1, OpKind::Query { start: 0, len: 1 }),
            op(1, 0, w0, OpKind::Query { start: 0, len: 1 }),
        ],
    )?;
    let mut rev_q_raw = Vec::new();
    encode_smgmck01(&rev_q, &mut rev_q_raw)?;
    ensure!(
        load_smgmck01_reader(&mut Cursor::new(&rev_q_raw), "rq".into(), "rq".into()).is_err(),
        "loader accepted decreasing worker_id in equal-deadline queries"
    );
    let q_then_ev = Corpus::from_parts(
        "q-ev",
        100,
        vec![c0],
        vec![blk(seqs[0].0, c0.0)],
        Vec::new(),
        vec![
            op(0, 0, w2, OpKind::Query { start: 0, len: 1 }),
            op(
                1,
                0,
                w0,
                OpKind::Stored {
                    parent: None,
                    start: 0,
                    len: 1,
                },
            ),
        ],
    )?;
    let mut q_then_ev_raw = Vec::new();
    encode_smgmck01(&q_then_ev, &mut q_then_ev_raw)?;
    load_smgmck01_reader(&mut Cursor::new(&q_then_ev_raw), "qe".into(), "qe".into())?;

    let dir = env::temp_dir();
    let (guard, mut f) = create_unique_temp(|_| temp_corpus_path(&dir, "collide"))?;
    f.write_all(b"keep")?;
    drop(f);
    let (retried, _) = create_unique_temp(|attempt| {
        if attempt == 0 {
            guard.0.clone()
        } else {
            temp_corpus_path(&dir, "retry")
        }
    })?;
    ensure!(
        retried.0 != guard.0 && fs::read(&guard.0)? == b"keep",
        "temp collision overwrote existing corpus"
    );
    drop(retried);
    ensure!(
        create_unique_temp(|_| guard.0.clone()).is_err() && fs::read(&guard.0)? == b"keep",
        "failed temp creation must not truncate or delete colliding file"
    );
    drop(guard);

    let (trunc_magic, mut tf) = create_unique_temp(|_| temp_corpus_path(&dir, "trunc-magic"))?;
    tf.write_all(MAGIC)?;
    drop(tf);
    let trunc_magic_err = load_smgmck01(&trunc_magic.0)
        .err()
        .context("loader accepted magic-only corpus")?;
    let trunc_magic_msg = format!("{trunc_magic_err:#}");
    let trunc_magic_path = trunc_magic.0.display().to_string();
    ensure!(
        trunc_magic_msg.contains(&trunc_magic_path) && trunc_magic_msg.contains("header version"),
        "expected corpus path and header version context, got: {trunc_magic_msg}"
    );
    drop(trunc_magic);

    let missing = Path::new("/nonexistent-smg-mooncake-corpus.smgmck01");
    let open_err = load_smgmck01(missing)
        .err()
        .context("loader accepted missing path")?;
    ensure!(
        format!("{open_err:#}").contains("nonexistent-smg-mooncake-corpus.smgmck01"),
        "expected missing path in open error, got: {open_err:#}"
    );
    #[cfg(unix)]
    {
        use std::os::unix::ffi::OsStringExt;
        let non_utf8 = OsString::from_vec(vec![b'/', b't', b'm', b'p', b'/', 0xFF]);
        ensure!(
            resolve_trace_path(None, Some(non_utf8)).is_some(),
            "non-UTF-8 SMG_MOONCAKE_TRACE was dropped"
        );
    }
    ensure!(
        resolve_trace_path(None, Some(OsString::new())).is_none(),
        "empty SMG_MOONCAKE_TRACE must be treated as unset"
    );
    Ok(())
}

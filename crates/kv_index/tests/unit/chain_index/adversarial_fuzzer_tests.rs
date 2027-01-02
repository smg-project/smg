//! Deterministic adversarial differential fuzzer comparing `ChainIndex` against `ReferenceIndexer`
//! across shared-content collisions, twin run-ID reuse, child-table compaction, and tight slab caps.

use std::{
    collections::{BTreeMap, BTreeSet},
    fmt,
    mem::discriminant,
};

use rand::{rngs::StdRng, RngExt, SeedableRng};

use super::{removal_and_hop_tests::blk, *};

struct Trace(&'static str, u64, u64, Vec<String>);

impl fmt::Display for Trace {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        writeln!(f, "suite={} seed={} xor={:#018x}", self.0, self.1, self.2)?;
        for (i, op) in self.3.iter().enumerate() {
            writeln!(f, "  [{i:02}] {op}")?;
        }
        Ok(())
    }
}

fn sim_bump_even(next: &mut usize, count: usize) -> bool {
    let mut start = (*next + 1) & !1;
    if start >> WORD_CHUNK_BITS != (start + count - 1) >> WORD_CHUNK_BITS {
        start = ((start >> WORD_CHUNK_BITS) + 1) << WORD_CHUNK_BITS;
    }
    let end = start + count;
    if end > WORD_DIR * WORD_CHUNK {
        return false;
    }
    *next = end;
    true
}

struct RunCarry {
    held: usize,
    kind: u8,
    pstate: u8,
    spare: usize,
    live: usize,
}

fn invert_child_key(idx: &ChainIndex, off: usize, target: u64) -> u64 {
    let s = (off as u64 + 1)
        .wrapping_mul(0x9E37_79B9_7F4A_7C15)
        .rotate_left(23);
    let raw = (crate::keyed::unfinalize(target) ^ idx.child_key_xor) ^ s;
    assert_eq!(idx.child_key(off, raw), target.max(1));
    raw
}

/// Small `ContentHash` pool colliding on root shards, child-table buckets, and `TOMB`.
struct HashPool(Vec<ContentHash>);

impl HashPool {
    fn new(idx: &ChainIndex, r: &mut StdRng, max_off: usize) -> Self {
        let shard = r.random_range(0..ROOT_SHARDS as u64);
        let (bkt, tag) = (r.random_range(0..4u64), (r.random::<u64>() & 0xFFFF) + 1);
        let shift = 64 - ROOT_SHARDS.trailing_zeros();
        let mut cands = Vec::with_capacity(10);
        cands.extend(
            (0..4u64).map(|k| invert_child_key(idx, 0, (shard << shift) | ((tag + k) << 16) | bkt)),
        );
        cands.extend([invert_child_key(idx, 1, TOMB), invert_child_key(idx, 1, 0)]);
        for o in 1..=3usize {
            cands.push(invert_child_key(idx, o, ((tag + 3 + o as u64) << 16) | bkt));
        }
        cands.push(r.random::<u64>() ^ 0xA5A5);
        // Adding exact cross-offset `child_key` XOR pairs once collision handling lands goes here.
        let (mut out, mut seen) = (Vec::with_capacity(10), FxHashSet::default());
        for raw in cands {
            let cand = ContentHash(raw);
            let ks: Vec<u64> = (0..=max_off).map(|o| idx.child_key(o, raw)).collect();
            if !out.contains(&cand) && ks.iter().all(|k| !seen.contains(k)) {
                seen.extend(ks);
                out.push(cand);
            }
        }
        Self(out)
    }
    fn pick(&self, r: &mut StdRng) -> ContentHash {
        self.0[r.random_range(0..self.0.len())]
    }
    fn chain(&self, r: &mut StdRng, len: usize) -> Vec<ContentHash> {
        (0..len).map(|_| self.pick(r)).collect()
    }
    fn queries(&self, held: &[Vec<ContentHash>], r: &mut StdRng) -> Vec<Vec<ContentHash>> {
        let mut qs = vec![Vec::new(), vec![self.pick(r), self.pick(r)]];
        if let Some(last) = held.last() {
            qs.push(last.clone());
            let mut m = last.clone();
            let at = r.random_range(0..m.len());
            m[at] = self.pick(r);
            qs.push(m);
        }
        if held.len() >= 2 {
            let p = &held[r.random_range(0..held.len() - 1)];
            qs.push(p[..r.random_range(1..=p.len())].to_vec());
        }
        qs
    }
}

fn within_mask(ws: &[u32]) -> Vec<u64> {
    let mut mask = vec![0u64; ws.iter().copied().max().map_or(1, |w| w as usize / 64 + 1)];
    for &w in ws {
        mask[w as usize / 64] |= 1u64 << (w % 64);
    }
    mask
}

fn check_deepest(exp: &BTreeMap<u32, u32>, m: &[u64], cap: usize, kept: &[(u32, u32)], tr: &Trace) {
    let elig: BTreeMap<_, _> = exp
        .iter()
        .filter(|&(&w, _)| {
            m.get(w as usize / 64)
                .is_some_and(|b| b & (1 << (w % 64)) != 0)
        })
        .map(|(&w, &s)| (w, s))
        .collect();
    let want = elig.len().min(cap);
    assert_eq!(kept.len(), want, "deepest len\n{tr}");
    let mut seen = FxHashSet::default();
    for &(w, s) in kept {
        let ok = seen.insert(w) && elig.get(&w) == Some(&s);
        assert!(ok, "deepest ({w},{s})\n{tr}");
    }
    if want > 0 {
        let mut ws: Vec<u32> = elig.values().copied().collect();
        let mut gs: Vec<u32> = kept.iter().map(|&(_, s)| s).collect();
        ws.sort_unstable_by(|a, b| b.cmp(a));
        gs.sort_unstable_by(|a, b| b.cmp(a));
        assert_eq!(gs, ws[..want], "deepest scores\n{tr}");
        let cut = ws[want - 1];
        let all_above = elig.iter().all(|(&w, &s)| s <= cut || seen.contains(&w));
        assert!(all_above, "cut {cut}\n{tr}");
    }
}

struct Env {
    idx: ChainIndex,
    ri: ReferenceIndexer,
    ws: Vec<u32>,
    maps: Vec<ChainBlockMap>,
    tr: Trace,
    next_lbl: u64,
    twins: bool,
    caps: usize,
    clears: usize,
}

impl Env {
    fn new(max_w: usize, targets: &[usize], twins: bool) -> Self {
        let idx = ChainIndex::with_max_workers(max_w);
        let max_s = targets.iter().copied().max().unwrap_or(0);
        let all: Vec<u32> = (0..=max_s)
            .map(|s| idx.intern_worker(&format!("init-{s}")).expect("intern"))
            .collect();
        let mut ws = Vec::with_capacity(targets.len());
        for (s, id) in all.into_iter().enumerate() {
            if targets.contains(&s) {
                ws.push(id);
            } else {
                idx.remove_worker(id, ChainBlockMap::default());
            }
        }
        let expected: Vec<u32> = targets.iter().map(|&t| t as u32).collect();
        assert_eq!(ws, expected, "worker ids must match targets");
        assert_eq!(idx.coverage_words(), max_s / 64 + 1, "coverage words");
        let maps = (0..ws.len()).map(|_| ChainBlockMap::default()).collect();
        let tr = Trace("", 0, 0, Vec::new());
        Self {
            idx,
            ri: ReferenceIndexer::new(),
            ws,
            maps,
            tr,
            next_lbl: max_s as u64 + 1,
            twins,
            caps: 0,
            clears: 0,
        }
    }

    fn canonicalize_free(&mut self) {
        let mut free: Vec<u32> = std::iter::from_fn(|| self.idx.slab.free.pop()).collect();
        free.sort_unstable();
        for id in free {
            self.idx.slab.free.push(id);
        }
    }

    fn reset(&mut self, tag: &'static str, seed: u64, r: &mut StdRng, off: usize) -> HashPool {
        self.idx.child_key_xor = r.random();
        self.canonicalize_free();
        self.ri = ReferenceIndexer::new();
        for m in &mut self.maps {
            *m = ChainBlockMap::default();
        }
        self.tr = Trace(tag, seed, self.idx.child_key_xor, Vec::with_capacity(26));
        HashPool::new(&self.idx, r, off)
    }

    fn check_query(&self, q: &[ContentHash], full: &[u64], sub: &[u64]) {
        let (tr, exp) = (&self.tr, self.ri.find_matches(q));
        let early_exp: BTreeMap<u32, u32> = exp.keys().map(|&w| (w, 1)).collect();
        for (early, want) in [(false, &exp), (true, &early_exp)] {
            let got: BTreeMap<_, _> = self.idx.find_matches(q, early).scores.into_iter().collect();
            assert_eq!(&got, want, "find_matches({early})\n{tr}");
            let mut via = BTreeMap::new();
            let mut cb = |w, s| assert!(via.insert(w, s).is_none(), "dup {w}\n{tr}");
            self.idx.score_into(q, |c| c.0, early, &mut cb);
            assert_eq!(&via, want, "score_into({early})\n{tr}");
        }
        let mut kept = vec![(u32::MAX, 99)];
        let z = self.idx.deepest_into(q, |c| c.0, full, 0, |_| 0, &mut kept);
        assert!(z == 0 && kept.is_empty(), "cap=0\n{tr}");
        let (seed, all) = (tr.1 as u32, self.ws.len() + 1);
        for (mask, cap, clamp) in [
            (full, 1, false),
            (full, 2, true),
            (sub, 1, true),
            (full, all, false),
        ] {
            let mut k = 0u32;
            let below = |u: u32| {
                k = k.wrapping_add(1);
                [(seed ^ k.wrapping_mul(0x9E37)) % u, u.saturating_add(7)][usize::from(clamp)]
            };
            self.idx
                .deepest_into(q, |c| c.0, mask, cap, below, &mut kept);
            check_deepest(&exp, mask, cap, &kept, tr);
        }
    }

    fn verify(&self, qs: &[Vec<ContentHash>]) {
        let (tr, prod, exp) = (&self.tr, self.idx.debug_blocks(), self.ri.blocks());
        assert_eq!(prod, exp, "debug_blocks\n{tr}");
        assert_eq!(self.idx.is_empty(), exp.is_empty(), "is_empty\n{tr}");
        let mut total = 0usize;
        for (&w, map) in self.ws.iter().zip(&self.maps) {
            let n = self.idx.worker_block_count(w);
            let want = exp.iter().filter(|b| b.0 == w).count();
            assert_eq!(n, want, "count({w})\n{tr}");
            let ok = if self.twins {
                map.first_name_count() == n
            } else {
                n == self.ri.worker_block_count(w) && map.len() == n
            };
            assert!(ok, "map({w})\n{tr}");
            total += n;
        }
        let distinct: BTreeSet<_> = exp.iter().map(|&(_, pos, c, p)| (pos, c, p)).collect();
        let got = (self.idx.current_size(), self.idx.entry_count());
        assert_eq!(got, (total, distinct.len()), "totals\n{tr}");
        let full = within_mask(&self.ws);
        let odd: Vec<u32> = self.ws.iter().copied().skip(1).step_by(2).collect();
        let sub = within_mask(&odd);
        for q in qs {
            self.check_query(q, &full, &sub);
        }
    }

    fn pick_stale(&self, s: usize, hs: Vec<SequenceHash>, r: &mut StdRng) -> Option<SequenceHash> {
        let ok = |&h: &SequenceHash| self.hits_reused_run(s, h);
        let reused: Vec<_> = hs.iter().copied().filter(ok).collect();
        pick_hash(r, if reused.is_empty() { hs } else { reused })
    }

    fn hits_reused_run(&self, s: usize, h: SequenceHash) -> bool {
        let Some((mut at, Some(mut g))) = self.maps[s].find(h) else {
            return false;
        };
        loop {
            let (r, w) = self.idx.slab.run_and_writer(at.run);
            if r.generation() != g {
                return r.len() != 0;
            }
            let fw = w.forwards.load(Ordering::Relaxed);
            let hop = self.idx.arena.forwards_find(fw, at.offset);
            let Some((next, ng)) = hop.filter(|&(n, _)| n.run != GONE) else {
                return false;
            };
            (at, g) = (next, ng);
        }
    }

    fn child_of(&self, run_id: u32, offset: usize, head: u64) -> Option<u32> {
        let (run, _, _) = self.idx.run_writer_and_coverage(run_id);
        let (children, key) = (
            run.children.load(Ordering::Relaxed),
            self.idx.child_key(offset, head),
        );
        let found = if children != NONE {
            self.idx.arena.table_find(children, key)
        } else if is_root(run_id) {
            self.idx.roots[root_index(run_id)].run.find_single(key)
        } else {
            None
        };
        found.map(|(child, _)| child)
    }

    fn can_append_in_place(
        &self,
        w: u32,
        run_id: u32,
        claimed_full: bool,
        prev_name: Option<SequenceHash>,
        extra_len: usize,
    ) -> bool {
        if is_root(run_id) || extra_len == 0 {
            return false;
        }
        let (run, writer, Some(cov)) = self.idx.run_writer_and_coverage(run_id) else {
            return false;
        };
        let len = run.len();
        if run.children.load(Ordering::Relaxed) != NONE
            || writer.forwards.load(Ordering::Relaxed) != NONE
        {
            return false;
        }
        let sole = if claimed_full {
            (0..self.idx.coverage_words()).all(|i| {
                let mask = if i == w as usize / 64 {
                    1u64 << (w % 64)
                } else {
                    0
                };
                cov.word(i) & !mask == 0
            })
        } else {
            covered_only_by(cov, w, self.idx.coverage_words())
        };
        if !sole {
            return false;
        }
        let base = run.base.load(Ordering::Relaxed) as usize;
        let last_eng = writer.engine.load(Ordering::Relaxed) + (base + len - 1) as u32;
        if !prev_name.is_some_and(|n| n.0 == self.idx.arena.word(last_eng).load(Ordering::Relaxed))
        {
            return false;
        }
        let block = run.block.load(Ordering::Relaxed);
        let (used, class) =
            unpack_array(self.idx.arena.array_header(block).load(Ordering::Acquire));
        let end = base + len;
        used as usize == end && end + extra_len <= class_capacity(class)
    }

    fn alloc_free_prefix(
        &self,
        w: u32,
        s: usize,
        p: Option<SequenceHash>,
        bs: &[StoredBlock],
    ) -> (usize, BTreeMap<u32, usize>) {
        let mut extended = BTreeMap::new();
        let (mut run_id, mut offset) = match p {
            None => (root_id(self.idx.root_for(bs[0].content_hash.0)), 0usize),
            Some(ph) => {
                let Some((at, _)) = self.maps[s]
                    .find(ph)
                    .and_then(|(a, g)| self.idx.resolve_from(a, g))
                else {
                    return (0, extended);
                };
                (at.run, at.offset as usize + 1)
            }
        };
        let mut placed = 0usize;
        while placed < bs.len() {
            let (run, _, cov) = self.idx.run_writer_and_coverage(run_id);
            let len = run.len();
            if is_root(run_id) || offset >= len {
                let Some(ch) = self.child_of(run_id, offset, bs[placed].content_hash.0) else {
                    if !is_root(run_id) && offset == len {
                        let prev = if placed == 0 {
                            p
                        } else {
                            Some(bs[placed - 1].seq_hash)
                        };
                        if self.can_append_in_place(w, run_id, false, prev, bs.len() - placed) {
                            extended.insert(run_id, len + bs.len() - placed);
                            return (bs.len(), extended);
                        }
                    }
                    break;
                };
                (run_id, offset) = (ch, 0);
                continue;
            }
            let Some(coverage) = cov else { break };
            let state = RunState::read(run, coverage);
            let current = self.idx.holding_of(state, w);
            let held = current.held(state.len);
            if held < offset {
                break;
            }
            let base = run.block.load(Ordering::Relaxed)
                + run.base.load(Ordering::Relaxed)
                + offset as u32;
            let matched = leading_same_contents(
                &bs[placed..],
                self.idx.arena.words(base, state.len - offset),
            );
            if matched == 0 {
                let Some(ch) = self.child_of(run_id, offset, bs[placed].content_hash.0) else {
                    break;
                };
                (run_id, offset) = (ch, 0);
                continue;
            }
            let reach = offset + matched;
            let partial_alloc = reach > held
                && reach < state.len
                && matches!(current, Holding::None)
                && (is_inline_partial(state.partials)
                    || (state.partials != NONE && {
                        let (slots, used) = self.idx.arena.partials_shape(state.partials);
                        used >= slots
                    }));
            if partial_alloc {
                break;
            }
            if reach > held {
                extended.insert(run_id, reach);
            }
            placed += matched;
            if placed < bs.len() {
                let Some(ch) = self.child_of(run_id, reach, bs[placed].content_hash.0) else {
                    if reach == state.len
                        && self.can_append_in_place(
                            w,
                            run_id,
                            true,
                            Some(bs[placed - 1].seq_hash),
                            bs.len() - placed,
                        )
                    {
                        extended.insert(run_id, state.len + bs.len() - placed);
                        return (bs.len(), extended);
                    }
                    break;
                };
                (run_id, offset) = (ch, 0);
            }
        }
        (placed, extended)
    }

    fn resolve_path(&self, path: &[ContentHash]) -> Option<BlockRef> {
        let (&first, _) = path.split_first()?;
        let mut run_id = self.child_of(root_id(self.idx.root_for(first.0)), 0, first.0)?;
        let mut at = 0usize;
        loop {
            let (run, _, _) = self.idx.run_writer_and_coverage(run_id);
            let len = run.len();
            let base = run.block.load(Ordering::Relaxed) + run.base.load(Ordering::Relaxed);
            let matched = path[at..]
                .iter()
                .zip(self.idx.arena.words(base, len))
                .take_while(|(c, slot)| c.0 == slot.load(Ordering::Relaxed))
                .count();
            if matched == 0 {
                return None;
            }
            if at + matched == path.len() {
                return Some(BlockRef {
                    run: run_id,
                    offset: (matched - 1) as u32,
                });
            }
            run_id = self.child_of(run_id, matched, path[at + matched].0)?;
            at += matched;
        }
    }

    fn verify_exact_ledger(&self, s: usize, ledger: &Ledger) {
        let (w, map) = (self.ws[s], &self.maps[s]);
        assert_eq!(map.len(), ledger.len(), "ledger len({w})\n{}", self.tr);
        for (h, path) in ledger {
            let got = map
                .find(*h)
                .filter(|&(_, g)| g.is_none())
                .and_then(|(at, _)| self.idx.resolve_from(at, None))
                .map(|(res, _)| res);
            let want = self.resolve_path(path);
            assert!(
                want.is_some() && got == want,
                "ledger mismatch {h:?}: got={got:?} want={want:?}\n{}",
                self.tr
            );
            if let Some(res) = got {
                let (run, _, cov) = self.idx.run_writer_and_coverage(res.run);
                let held = cov.map_or(0, |c| {
                    let st = RunState::read(run, c);
                    self.idx.holding_of(st, w).held(st.len)
                });
                assert!((res.offset as usize) < held, "unheld {h:?}\n{}", self.tr);
            }
        }
    }

    fn can_remove_clear(
        &self,
        w: u32,
        s: usize,
        uniq: &FxHashSet<SequenceHash>,
        extended: Option<&BTreeMap<u32, usize>>,
    ) -> bool {
        let assume_tight_slab = extended.is_some();
        let mut refs: Vec<u64> = uniq
            .iter()
            .filter_map(|&h| self.maps[s].find(h).map(|(at, _)| packed(at)))
            .collect();
        refs.sort_unstable();
        if refs.is_empty() {
            return false;
        }
        let mut arena_next = self.idx.arena.next.load(Ordering::Relaxed) as usize;
        let arena_room = (WORD_DIR * WORD_CHUNK).saturating_sub(arena_next);
        let free_runs = self.idx.slab.free.len()
            + (RUN_DIR * RUN_CHUNK)
                .saturating_sub(self.idx.slab.next.load(Ordering::Relaxed) as usize);
        if !assume_tight_slab
            && self.idx.arena.largest_table_slots() >= WORD_CHUNK / 4
            && free_runs >= refs.len()
            && arena_room >= refs.len() * 64 + WORD_CHUNK
        {
            return false;
        }
        let mut free_part: Vec<usize> = self
            .idx
            .arena
            .free_partials
            .iter()
            .map(|q| q.len())
            .collect();
        let mut todo: Vec<(u32, u32, usize, usize)> = Vec::new();
        let mut pos = 0;
        while pos < refs.len() {
            let run = unpacked(refs[pos]).run;
            let mut end = pos + 1;
            while end < refs.len() && unpacked(refs[end]).run == run {
                end += 1;
            }
            if run != GONE {
                todo.push((run, 0, pos, end));
            }
            pos = end;
        }
        let mut carried: BTreeMap<u32, RunCarry> = BTreeMap::new();
        while let Some((run_id, base, lo, mut hi)) = todo.pop() {
            let (run, writer, Some(coverage)) = self.idx.run_writer_and_coverage(run_id) else {
                continue;
            };
            let end = base + run.len() as u32;
            let forwards = writer.forwards.load(Ordering::Relaxed);
            let mut moved_on: Vec<(u32, u32, usize, usize)> = Vec::new();
            while hi > lo {
                let last = unpacked(refs[hi - 1]).offset;
                if last < end {
                    break;
                }
                let Some((next, _)) = self.idx.arena.forwards_find(forwards, last - base) else {
                    break;
                };
                let nb = last - next.offset;
                let sp = lo + refs[lo..hi - 1].partition_point(|&at| unpacked(at).offset < nb);
                if next.run != GONE {
                    moved_on.push((next.run, nb, sp, hi));
                }
                hi = sp;
            }
            moved_on.sort_unstable_by_key(|&(r, b, _, _)| (r, b));
            todo.extend(moved_on);
            if lo == hi {
                continue;
            }
            let c = carried.entry(run_id).or_insert_with(|| {
                let state = RunState::read(run, coverage);
                let current = self.idx.holding_of(state, w);
                let pre_held = current.held(state.len);
                let ext = extended.and_then(|m| m.get(&run_id).copied()).unwrap_or(0);
                let held = pre_held.max(ext);
                let kind = if held == 0 {
                    0
                } else if held >= state.len {
                    2
                } else {
                    1
                };
                let (pstate, spare, live) = if state.partials == NONE {
                    (0, 0, 0)
                } else if is_inline_partial(state.partials) {
                    (1, 0, 1)
                } else {
                    let (slots, used) = self.idx.arena.partials_shape(state.partials);
                    let live = self.idx.arena.partial_live(state.partials);
                    if used < slots {
                        (2, slots - used, live)
                    } else {
                        (3, 0, live)
                    }
                };
                RunCarry {
                    held,
                    kind,
                    pstate,
                    spare,
                    live,
                }
            });
            let mut offs: Vec<usize> = refs[lo..hi]
                .iter()
                .map(|&at| (unpacked(at).offset - base) as usize)
                .filter(|&o| o < c.held)
                .collect();
            offs.dedup();
            let mut i = offs.len();
            while i > 0 {
                let high = offs[i - 1];
                let mut low = high;
                i -= 1;
                while i > 0 && offs[i - 1] + 1 == low {
                    low -= 1;
                    i -= 1;
                }
                if high + 1 < c.held {
                    return true;
                }
                if low > 0 {
                    if c.kind == 2 {
                        if c.pstate == 1 || c.pstate == 3 {
                            let needed = c.live + 1;
                            let mut slots = MIN_TABLE_SLOTS;
                            while c.pstate == 3 && slots < 2 * needed {
                                slots *= 2;
                            }
                            let class = table_class(slots);
                            let tight_pre_store = assume_tight_slab && arena_room <= 256;
                            let ok = if !tight_pre_store && free_part[class] > 0 {
                                free_part[class] -= 1;
                                true
                            } else if tight_pre_store {
                                false
                            } else {
                                sim_bump_even(&mut arena_next, 2 + slots)
                            };
                            if !ok {
                                return true;
                            }
                            c.live = needed;
                            c.spare = slots - needed;
                            c.pstate = if c.spare > 0 { 2 } else { 3 };
                        } else if c.pstate == 0 {
                            c.pstate = 1;
                            c.live = 1;
                        } else {
                            c.live += 1;
                            c.spare -= 1;
                            if c.spare == 0 {
                                c.pstate = 3;
                            }
                        }
                        c.kind = 1;
                    }
                    c.held = low;
                } else {
                    if c.kind == 1 {
                        c.live = c.live.saturating_sub(1);
                        if c.live == 0 {
                            (c.pstate, c.spare) = (0, 0);
                        }
                    }
                    (c.held, c.kind) = (0, 0);
                    break;
                }
            }
        }
        false
    }

    fn drain(&mut self, probe: &[ContentHash], r: &mut StdRng) {
        for s in 0..self.ws.len() {
            let w = self.ws[s];
            if s % 2 == 0 {
                let mut ks: Vec<_> = self.maps[s].iter().map(|(h, _)| h).collect();
                ks.sort_unstable_by_key(|h| h.0);
                for i in (1..ks.len()).rev() {
                    ks.swap(i, r.random_range(0..=i));
                }
                let step = [ks.len().max(1), 1][usize::from(r.random_bool(0.5))];
                for part in ks.chunks(step) {
                    self.idx.apply_removed(w, part, &mut self.maps[s]);
                    self.ri.apply_removed(w, part);
                }
            } else if !self.maps[s].is_empty() {
                self.idx.apply_cleared(w, &mut self.maps[s]);
                self.ri.apply_cleared(w);
            }
            let drained = self.maps[s].is_empty() && self.idx.worker_block_count(w) == 0;
            assert!(drained, "drain\n{}", self.tr);
        }
        self.canonicalize_free();
        let empty = self.idx.is_empty() && self.idx.entry_count() == 0;
        let zero = self.idx.current_size() == 0
            && self.idx.debug_blocks().is_empty()
            && self.ri.blocks().is_empty();
        assert!(empty && zero, "not empty\n{}", self.tr);
        self.check_query(probe, &within_mask(&self.ws), &[]);
    }
}

fn push_chain(held: &mut Vec<Vec<ContentHash>>, path: Vec<ContentHash>) {
    if !path.is_empty() && !held.contains(&path) {
        if held.len() >= 10 {
            held.remove(0);
        }
        held.push(path);
    }
}

fn fresh_blocks(cs: &[ContentHash], ns: &mut u64) -> Vec<StoredBlock> {
    let mut out = Vec::with_capacity(cs.len());
    for &c in cs {
        *ns += 1;
        out.push(blk(*ns, c));
    }
    out
}

fn pick_hash(r: &mut StdRng, mut hs: Vec<SequenceHash>) -> Option<SequenceHash> {
    hs.sort_unstable_by_key(|h| h.0);
    (!hs.is_empty()).then(|| hs[r.random_range(0..hs.len())])
}

type Ledger = Vec<(SequenceHash, Vec<ContentHash>)>;

fn record_ledger(l: &mut Ledger, p: Option<SequenceHash>, bs: &[StoredBlock]) {
    let mut path = p
        .and_then(|h| l.iter().find(|x| x.0 == h).map(|x| x.1.clone()))
        .unwrap_or_default();
    for b in bs {
        path.push(b.content_hash);
        match l.iter_mut().find(|x| x.0 == b.seq_hash) {
            Some(s) => s.1 = path.clone(),
            None => l.push((b.seq_hash, path.clone())),
        }
    }
}

fn make_blocks(
    (l, pp, cs, peers): (&Ledger, &[ContentHash], &[ContentHash], &[SequenceHash]),
    (r, ns): (&mut StdRng, &mut u64),
) -> Vec<StoredBlock> {
    let (mut path, mut out, mut used) = (pp.to_vec(), Vec::new(), FxHashSet::default());
    for &c in cs {
        path.push(c);
        let chosen = if let Some(&(h, _)) = l.iter().find(|(_, p)| p == &path) {
            if !used.insert(h) {
                break;
            }
            Some(h)
        } else if !l.is_empty() && r.random_bool(0.2) {
            let p = l[r.random_range(0..l.len())].0;
            used.insert(p).then_some(p)
        } else if !peers.is_empty() && r.random_bool(0.4) {
            let p = peers[r.random_range(0..peers.len())];
            (l.iter().all(|(h, _)| *h != p) && used.insert(p)).then_some(p)
        } else {
            None
        };
        let seq = chosen.unwrap_or_else(|| {
            *ns += 1;
            let h = SequenceHash(*ns);
            used.insert(h);
            h
        });
        out.push(blk(seq.0, c));
    }
    out
}

fn run_exact_seed(env: &mut Env, pool: &HashPool, max: usize, cap: bool, r: &mut StdRng) {
    let mut ledgers: Vec<Ledger> = vec![Vec::new(); env.ws.len()];
    let (mut held, mut ns) = (Vec::new(), 1_000 + env.tr.1 * 10_000);
    for _ in 0..r.random_range(8..=24) {
        let s = r.random_range(0..env.ws.len());
        let roll = match r.random_range(0..100) {
            62..88 if ledgers[s].is_empty() => 0,
            other => other,
        };
        let w = env.ws[s];
        match roll {
            0..62 => {
                let peers: Vec<_> = ledgers
                    .iter()
                    .enumerate()
                    .filter(|&(i, _)| i != s)
                    .flat_map(|(_, l)| l.iter().map(|&(h, _)| h))
                    .collect();
                let (kind, p, pp, cs) = if !ledgers[s].is_empty() && r.random_bool(0.4) {
                    let (ph, pp) = ledgers[s][r.random_range(0..ledgers[s].len())].clone();
                    let len = r.random_range(1..=max.saturating_sub(pp.len()).clamp(1, 5));
                    ("child", Some(ph), pp, pool.chain(r, len))
                } else if !held.is_empty() && r.random_bool(0.5) {
                    let base: &Vec<ContentHash> = &held[r.random_range(0..held.len())];
                    let mut ch = base[..r.random_range(1..=base.len().min(max))].to_vec();
                    if r.random_bool(0.5) && ch.len() < max {
                        let extra = r.random_range(1..=(max - ch.len()).min(4));
                        ch.extend(pool.chain(r, extra));
                    }
                    ("shared", None, Vec::new(), ch)
                } else {
                    let hi = [max.min(6), max][usize::from(max > 8 && r.random_bool(0.25))];
                    let len = r.random_range([1, 9][usize::from(hi > 8)]..=hi);
                    ("root", None, Vec::new(), pool.chain(r, len))
                };
                let bs = make_blocks((&ledgers[s], &pp, &cs, &peers), (r, &mut ns));
                if bs.is_empty() {
                    continue;
                }
                let (alloc_free, extended) = if cap {
                    env.alloc_free_prefix(w, s, p, &bs)
                } else {
                    (0, BTreeMap::new())
                };
                let mut walk_path = pp.clone();
                let mut moved_hs = FxHashSet::default();
                let mut store_can_clear = false;
                for b in &bs {
                    walk_path.push(b.content_hash);
                    if ledgers[s]
                        .iter()
                        .any(|(h, old)| *h == b.seq_hash && old != &walk_path)
                        && moved_hs.insert(b.seq_hash)
                        && cap
                    {
                        store_can_clear |= env.can_remove_clear(w, s, &moved_hs, Some(&extended));
                    }
                }
                let moved_before = env.idx.moved_hashes.load(Ordering::Relaxed);
                let was_empty = env.maps[s].is_empty();
                let tag = match env.idx.apply_stored(w, &bs, p, &mut env.maps[s]) {
                    Ok(()) => {
                        env.ri.apply_stored(w, &bs, p).expect("ref ok");
                        record_ledger(&mut ledgers[s], p, &bs);
                        let mut full = pp;
                        full.extend(bs.iter().map(|b| b.content_hash));
                        push_chain(&mut held, full);
                        "ok"
                    }
                    Err(ApplyError::ArenaCapReached { placed }) if cap => {
                        env.caps += 1;
                        let moved_ran = env.idx.moved_hashes.load(Ordering::Relaxed) > moved_before;
                        if !was_empty && env.maps[s].is_empty() {
                            assert!(
                                store_can_clear && moved_ran && placed == 0,
                                "store clear can={store_can_clear} moved_ran={moved_ran} placed={placed}\n{}",
                                env.tr
                            );
                            env.clears += 1;
                            env.ri.apply_cleared(w);
                            ledgers[s].clear();
                        } else {
                            assert!(
                                placed >= alloc_free && placed < bs.len(),
                                "placed {placed} alloc_free {alloc_free} len {}\n{}",
                                bs.len(),
                                env.tr
                            );
                            if placed > 0 {
                                env.ri.apply_stored(w, &bs[..placed], p).expect("ref cap");
                                record_ledger(&mut ledgers[s], p, &bs[..placed]);
                            }
                        }
                        "cap"
                    }
                    Err(other) => {
                        let want = env.ri.apply_stored(w, &bs, p);
                        let eq = |e: &ApplyError| discriminant(e) == discriminant(&other);
                        let ok = want.as_ref().is_err_and(eq);
                        assert!(ok, "{other:?} vs {want:?}\n{}", env.tr);
                        "err"
                    }
                };
                let msg = format!("S({kind},w={w},p={p:?},bs={bs:?})->{tag}");
                env.tr.3.push(msg);
            }
            62..88 => {
                let l = &mut ledgers[s];
                let n = r.random_range(1..=l.len().min(4));
                let hs: Vec<_> = (0..n).map(|_| l[r.random_range(0..l.len())].0).collect();
                let mut uniq = FxHashSet::default();
                uniq.extend(hs.iter().copied().filter(|&h| env.maps[s].contains_key(h)));
                let want_left = env.maps[s].len() - uniq.len();
                let can_clear = cap && env.can_remove_clear(w, s, &uniq, None);
                env.idx.apply_removed(w, &hs, &mut env.maps[s]);
                let clr = env.maps[s].len() != want_left;
                if clr {
                    assert!(
                        can_clear && env.maps[s].is_empty(),
                        "bad clear can_clear={can_clear}\n{}",
                        env.tr
                    );
                    env.clears += 1;
                    env.ri.apply_cleared(w);
                    l.clear();
                } else {
                    env.ri.apply_removed(w, &hs);
                    l.retain(|(h, _)| !hs.contains(h));
                }
                env.tr.3.push(format!("R(w={w},hs={hs:?},clr={clr})"));
            }
            88..95 => {
                env.idx.apply_cleared(w, &mut env.maps[s]);
                env.ri.apply_cleared(w);
                ledgers[s].clear();
                env.tr.3.push(format!("C(w={w})"));
            }
            _ => {
                let old = std::mem::take(&mut env.maps[s]);
                env.idx.remove_worker(w, old);
                env.ri.remove_worker(w);
                ledgers[s].clear();
                env.next_lbl += 1;
                let name = format!("{}-{}", env.tr.0, env.next_lbl);
                env.ws[s] = env.idx.intern_worker(&name).expect("re-intern");
                env.tr.3.push(format!("Rec({w}->{})", env.ws[s]));
            }
        }
        env.canonicalize_free();
        env.verify(&pool.queries(&held, r));
        for (i, l) in ledgers.iter().enumerate() {
            env.verify_exact_ledger(i, l);
        }
    }
    env.drain(&[pool.pick(r)], r);
}

#[test]
fn adversarial_shared_content_collisions_and_multi_width_walks() {
    let mut envs = [
        Env::new(8, &[0, 1, 2, 3], false),
        Env::new(70, &[0, 1, 65, 68], false),
        Env::new(140, &[0, 65, 130, 135], false),
    ];
    for seed in 0..300u64 {
        let mut r = StdRng::seed_from_u64(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ 0x101);
        let env = &mut envs[(seed as usize) % envs.len()];
        let pool = env.reset("exact-shared", seed, &mut r, 18);
        run_exact_seed(env, &pool, 18, false, &mut r);
    }
}

/// First-name shadow model matching `ChainIndex`'s twin ownership alongside full `ReferenceIndexer`.
struct TwinModel {
    full_ref: ReferenceIndexer,
    first: Vec<FxHashMap<Vec<ContentHash>, SequenceHash>>,
    names: Vec<FxHashMap<SequenceHash, Vec<ContentHash>>>,
    stale: Vec<FxHashMap<SequenceHash, Vec<ContentHash>>>,
}

impl TwinModel {
    fn new(n: usize) -> Self {
        Self {
            full_ref: ReferenceIndexer::new(),
            first: vec![FxHashMap::default(); n],
            names: vec![FxHashMap::default(); n],
            stale: vec![FxHashMap::default(); n],
        }
    }
    fn has_root(&self, root: ContentHash) -> bool {
        self.first.iter().any(|m| m.keys().any(|p| p[0] == root))
    }
    fn put(&mut self, e: &mut Env, s: usize, b: &[StoredBlock], p: Option<SequenceHash>, k: &str) {
        let w = e.ws[s];
        let (got, res) = (
            e.idx.apply_stored(w, b, p, &mut e.maps[s]),
            e.ri.apply_stored(w, b, p),
        );
        let _ = self.full_ref.apply_stored(w, b, p);
        let msg = format!("{k}(w={w},p={p:?},b={b:?})->{}", got.is_ok());
        e.tr.3.push(msg);
        assert_eq!(got.is_ok(), res.is_ok(), "{}", e.tr);
        if res.is_err() {
            return;
        }
        let mut path = p
            .and_then(|h| self.names[s].get(&h).cloned())
            .unwrap_or_default();
        for blk in b {
            path.push(blk.content_hash);
            self.stale[s].remove(&blk.seq_hash);
            self.first[s].entry(path.clone()).or_insert(blk.seq_hash);
            self.names[s].insert(blk.seq_hash, path.clone());
        }
    }
    fn apply_remove(&mut self, env: &mut Env, s: usize, hs: &[SequenceHash]) {
        let w = env.ws[s];
        env.idx.apply_removed(w, hs, &mut env.maps[s]);
        self.full_ref.apply_removed(w, hs);
        let mut drop_exact = Vec::new();
        for &h in hs {
            self.stale[s].remove(&h);
            let Some(path) = self.names[s].remove(&h) else {
                continue;
            };
            drop_exact.push(h);
            if self.first[s].get(&path) == Some(&h) {
                self.first[s].remove(&path);
                let nm = &mut self.names[s];
                let twins: Vec<_> = nm
                    .iter()
                    .filter(|(_, p)| **p == path)
                    .map(|(&k, _)| k)
                    .collect();
                for t in twins {
                    nm.remove(&t);
                    self.stale[s].insert(t, path.clone());
                    drop_exact.push(t);
                }
            }
        }
        env.ri.apply_removed(w, &drop_exact);
        env.tr.3.push(format!("Rem(w={w},hs={hs:?})"));
    }
    fn apply_clear(&mut self, env: &mut Env, s: usize) {
        let w = env.ws[s];
        env.idx.apply_cleared(w, &mut env.maps[s]);
        env.ri.apply_cleared(w);
        self.full_ref.apply_cleared(w);
        self.first[s].clear();
        self.names[s].clear();
        self.stale[s].clear();
        env.tr.3.push(format!("Clr(w={w})"));
    }
    fn verify_maps(&self, env: &Env) {
        for (s, map) in env.maps.iter().enumerate() {
            for (&h, path) in &self.names[s] {
                let first_h = self.first[s][path];
                let want = map
                    .find(first_h)
                    .and_then(|(at, g)| env.idx.resolve_from(at, g));
                let raw = map.find(h);
                let role_ok = raw.is_some_and(|(_, g)| g.is_none() == (h == first_h));
                let got = raw.and_then(|(at, g)| env.idx.resolve_from(at, g));
                assert!(
                    role_ok && want.is_some() && got == want,
                    "twin mismatch {h:?} vs {first_h:?}: raw={raw:?} got={got:?} want={want:?}\n{}",
                    env.tr
                );
            }
            for (h, _) in map.iter() {
                let known = self.names[s].contains_key(&h) || self.stale[s].contains_key(&h);
                assert!(known, "unexpected map entry {h:?}\n{}", env.tr);
            }
        }
    }
}

#[test]
fn adversarial_twins_and_forced_run_id_reuse_match_first_name_oracle() {
    let mut env = Env::new(8, &[0, 1, 2], true);
    let (mut rp, mut rr, mut rm) = (0usize, 0usize, 0usize);
    for seed in 0..350u64 {
        let mut r = StdRng::seed_from_u64(seed.wrapping_mul(0x517C_C1B7_2722_0A95) ^ 0x202);
        while env.idx.slab.free.pop().is_some() {}
        let pool = env.reset("twins-reuse", seed, &mut r, 8);
        let pin = ContentHash(r.random::<u64>() | 3);
        let mut tm = TwinModel::new(env.ws.len());
        let (mut held, mut ns) = (Vec::new(), 50_000 + seed * 10_000);
        // One pinned block per worker keeps `map.first_name_count() > 0` across stale-twin reuse.
        for s in 0..env.ws.len() {
            tm.put(&mut env, s, &fresh_blocks(&[pin], &mut ns), None, "Pin");
        }
        for _ in 0..r.random_range(8..=24) {
            let (s, roll) = (r.random_range(0..env.ws.len()), r.random_range(0..100));
            match roll {
                0..32 => {
                    let base = if !env.idx.slab.free.is_empty() && r.random_bool(0.65) {
                        vec![ContentHash(r.random::<u64>() | 5)]
                    } else if !held.is_empty() && r.random_bool(0.55) {
                        let c: &Vec<ContentHash> = &held[r.random_range(0..held.len())];
                        c[..r.random_range(1..=c.len())].to_vec()
                    } else {
                        let len = r.random_range(1..=3);
                        pool.chain(&mut r, len)
                    };
                    tm.put(&mut env, s, &fresh_blocks(&base, &mut ns), None, "Root");
                    push_chain(&mut held, base);
                }
                32..52 => {
                    let f = &tm.first[s];
                    let mut ps: Vec<_> = f.keys().filter(|p| p[0] != pin).cloned().collect();
                    ps.sort();
                    if !ps.is_empty() {
                        let t = ps.swap_remove(r.random_range(0..ps.len()));
                        let (p, tail) = if t.len() > 1 && r.random_bool(0.5) {
                            let pref = &t[..t.len() - 1];
                            let nm = &tm.names[s];
                            let pc = nm
                                .iter()
                                .filter(|(_, x)| **x == *pref)
                                .map(|(&h, _)| h)
                                .collect();
                            match pick_hash(&mut r, pc) {
                                Some(ph) => (Some(ph), vec![t[t.len() - 1]]),
                                None => (None, t),
                            }
                        } else {
                            (None, t)
                        };
                        tm.put(&mut env, s, &fresh_blocks(&tail, &mut ns), p, "Twin");
                    }
                }
                52..72 => {
                    let mut hs = Vec::new();
                    let sc: Vec<_> = tm.stale[s].keys().copied().collect();
                    if sc.iter().any(|&h| env.hits_reused_run(s, h)) && r.random_bool(0.5) {
                        hs.extend(env.pick_stale(s, sc, &mut r));
                    } else {
                        let f = &tm.first[s];
                        let mut roots: Vec<_> =
                            f.keys().map(|p| p[0]).filter(|&x| x != pin).collect();
                        roots.sort_unstable_by_key(|c| c.0);
                        roots.dedup();
                        if !roots.is_empty() {
                            let root = roots[r.random_range(0..roots.len())];
                            hs.extend(f.iter().filter(|(p, _)| p[0] == root).map(|(_, &h)| h));
                            hs.sort_unstable_by_key(|h| h.0);
                            if !r.random_bool(0.6) {
                                hs = vec![hs[r.random_range(0..hs.len())]];
                            }
                        }
                    }
                    if !hs.is_empty() {
                        rr += usize::from(hs.len() == 1 && env.hits_reused_run(s, hs[0]));
                        tm.apply_remove(&mut env, s, &hs);
                    }
                }
                72..84 => {
                    let cs: Vec<_> = tm.stale[s].keys().copied().collect();
                    if let Some(h) = env.pick_stale(s, cs, &mut r) {
                        rm += usize::from(env.hits_reused_run(s, h));
                        let c = pool.pick(&mut r);
                        tm.put(&mut env, s, &[blk(h.0, c)], None, "MvStale");
                        push_chain(&mut held, vec![c]);
                    }
                }
                84..96 => {
                    let dead = |&(&h, p): &(&SequenceHash, &Vec<ContentHash>)| {
                        !tm.has_root(p[0]) || env.hits_reused_run(s, h)
                    };
                    let cs = tm.stale[s].iter().filter(dead).map(|(&h, _)| h).collect();
                    if let Some(h) = env.pick_stale(s, cs, &mut r) {
                        rp += usize::from(env.hits_reused_run(s, h));
                        let was_empty = env.maps[s].is_empty();
                        let (w, ch) = (env.ws[s], fresh_blocks(&[pool.pick(&mut r)], &mut ns));
                        let got = env.idx.apply_stored(w, &ch, Some(h), &mut env.maps[s]);
                        env.tr.3.push(format!("StaleP(w={w},p={h:?})->{got:?}"));
                        let ok = if was_empty {
                            matches!(got, Err(ApplyError::WorkerNotTracked))
                        } else {
                            matches!(got, Err(ApplyError::ParentBlockNotFound))
                        };
                        assert!(ok, "was_empty={was_empty} got={got:?}\n{}", env.tr);
                        tm.stale[s].remove(&h);
                    }
                }
                _ => tm.apply_clear(&mut env, s),
            }
            env.canonicalize_free();
            env.verify(&pool.queries(&held, &mut r));
            tm.verify_maps(&env);
            let sub = env.idx.debug_blocks().is_subset(&tm.full_ref.blocks());
            assert!(sub, "overstated\n{}", env.tr);
        }
        env.drain(&[pool.pick(&mut r)], &mut r);
    }
    let sp = env.idx.splits_hole.load(Ordering::Relaxed);
    assert!(
        rp > 0 && rr > 0 && rm > 0 && sp > 0,
        "p={rp} r={rr} m={rm} s={sp}"
    );
}

#[test]
fn adversarial_tight_slab_and_arena_cap_sequences() {
    const POOL: usize = 12;
    for (tight_words, seeds) in [(false, 0..250u64), (true, 250..350u64)] {
        let mut env = Env::new(8, &[0, 1, 2], false);
        let hw = env.idx.intern_worker("harvest").expect("hw");
        let mut hmap = ChainBlockMap::default();
        for i in 0..POOL {
            let b = [blk(i as u64 + 1, content(9000 + i as u64, 0))];
            env.idx.apply_stored(hw, &b, None, &mut hmap).expect("hw");
        }
        env.idx.remove_worker(hw, hmap);
        let end_runs = (RUN_DIR * RUN_CHUNK) as u32;
        env.idx.slab.next.store(end_runs, Ordering::Relaxed);
        let mut run_pool: Vec<_> = std::iter::from_fn(|| env.idx.slab.free.pop()).collect();
        run_pool.sort_unstable();
        for seed in seeds {
            let mut r = StdRng::seed_from_u64(seed.wrapping_mul(0xD1B5_4A32_D192_ED03) ^ 0x303);
            let small = !tight_words && r.random_bool(0.5);
            let (tcap, max_ch) = if small { (10, 5) } else { (WORD_CHUNK, 8) };
            env.idx.lower_arena_cap(tcap);
            let rbud = r.random_range(1..=6);
            run_pool
                .drain(..rbud)
                .for_each(|id| env.idx.slab.free.push(id));
            let wbud = tight_words.then(|| {
                let a = &env.idx.arena;
                let lists = [a.free_arrays.as_ref(), &a.free_tables, &a.free_partials];
                for q in lists.into_iter().flatten() {
                    while q.pop().is_some() {}
                }
                let words = r.random_range(16..=128);
                a.next
                    .store((WORD_DIR * WORD_CHUNK - words) as u64, Ordering::Relaxed);
                words
            });
            let pool = env.reset("slab-cap", seed, &mut r, max_ch);
            env.tr.3.push(format!("Cap(r={rbud},w={wbud:?},t={tcap})"));
            run_exact_seed(&mut env, &pool, max_ch, true, &mut r);
            run_pool.extend(std::iter::from_fn(|| env.idx.slab.free.pop()));
            run_pool.sort_unstable();
            let uniq: FxHashSet<u32> = run_pool.iter().copied().collect();
            assert_eq!(
                (run_pool.len(), uniq.len()),
                (POOL, POOL),
                "leak\n{}",
                env.tr
            );
        }
        assert!(
            env.caps > 0 && env.clears > 0,
            "tight_words={tight_words} caps={} clears={}",
            env.caps,
            env.clears
        );
    }
}

#[test]
fn adversarial_four_slot_compaction_with_bucket_collisions_never_refuses_below_cap() {
    let mut env = Env::new(8, &[0, 1], false);
    env.idx.lower_arena_cap(10);
    assert_eq!(env.idx.arena.largest_table_slots(), 4);
    let mut fifth_refusals = 0usize;
    let shift = 64 - ROOT_SHARDS.trailing_zeros();
    for seed in 0..100u64 {
        let mut r = StdRng::seed_from_u64(seed.wrapping_mul(0x94D0_49BB_1331_11EB) ^ 0x404);
        let _ = env.reset("compaction-4slot", seed, &mut r, 2);
        let (bkt, shard) = (seed & 3, seed % ROOT_SHARDS as u64);
        let parent = ContentHash(invert_child_key(
            &env.idx,
            0,
            (shard << shift) | ((seed + 1) << 16) | 7,
        ));
        let children: Vec<_> = (0..6u64)
            .map(|k| [TOMB, (((seed + 1) * 16 + k) << 16) | bkt][usize::from(k != 0)])
            .map(|t| ContentHash(invert_child_key(&env.idx, 1, t)))
            .collect();
        let mut live: [Vec<(ContentHash, SequenceHash)>; 2] = [Vec::new(), Vec::new()];
        let (p_seq, mut ns) = ([1u64, 2u64], 10_000 + seed * 1_000);
        for s in 0..2 {
            let (w, p) = (env.ws[s], [blk(p_seq[s], parent)]);
            assert!(env.idx.apply_stored(w, &p, None, &mut env.maps[s]).is_ok());
            assert!(env.ri.apply_stored(w, &p, None).is_ok());
        }
        let qs: Vec<_> = children.iter().map(|&c| vec![parent, c]).collect();
        for _ in 0..r.random_range(10..=24) {
            let s = r.random_range(0..2);
            let w = env.ws[s];
            let all_live: FxHashSet<_> = live.iter().flatten().map(|&(c, _)| c).collect();
            if all_live.len() < 4 && (live[s].is_empty() || r.random_bool(0.6)) {
                let c = children[r.random_range(0..children.len())];
                if live[s].iter().all(|&(x, _)| x != c) {
                    ns += 1;
                    let ch = [blk(p_seq[s], parent), blk(ns, c)];
                    let got = env.idx.apply_stored(w, &ch, None, &mut env.maps[s]);
                    env.tr.3.push(format!("CmpS(w={w},c={c:?})->{got:?}"));
                    assert!(got.is_ok(), "4-slot must compact: {got:?}\n{}", env.tr);
                    env.ri.apply_stored(w, &ch, None).expect("ref child");
                    live[s].push((c, SequenceHash(ns)));
                }
            } else if all_live.len() == 4 && r.random_bool(0.25) {
                if let Some(&fifth) = children.iter().find(|c| !all_live.contains(c)) {
                    ns += 1;
                    let ch = [blk(p_seq[s], parent), blk(ns, fifth)];
                    let got = env.idx.apply_stored(w, &ch, None, &mut env.maps[s]);
                    env.tr.3.push(format!("Cmp5(w={w},c={fifth:?})->{got:?}"));
                    let capped = matches!(got, Err(ApplyError::ArenaCapReached { placed: 1 }));
                    assert!(capped, "{got:?}\n{}", env.tr);
                    fifth_refusals += 1;
                }
            } else if !live[s].is_empty() {
                let (_, h) = live[s].swap_remove(r.random_range(0..live[s].len()));
                env.idx.apply_removed(w, &[h], &mut env.maps[s]);
                env.ri.apply_removed(w, &[h]);
                env.tr.3.push(format!("CmpR(w={w},h={h:?})"));
            }
            env.canonicalize_free();
            env.verify(&qs);
            for (i, lv) in live.iter().enumerate() {
                let mut l: Ledger = vec![(SequenceHash(p_seq[i]), vec![parent])];
                l.extend(lv.iter().map(|&(c, h)| (h, vec![parent, c])));
                env.verify_exact_ledger(i, &l);
            }
        }
        env.drain(&[parent, children[0]], &mut r);
    }
    assert!(fifth_refusals > 0, "must hit 5th-child cap refusal");
}

#[test]
fn can_remove_clear_pins_split_batches_partial_promotion_and_non_alloc_cases() {
    let put = |e: &mut Env, s: usize, pairs: &[(u64, u64)], p: Option<u64>| {
        let bs: Vec<_> = pairs.iter().map(|&(h, k)| blk(h, content(k, 0))).collect();
        e.idx
            .apply_stored(e.ws[s], &bs, p.map(SequenceHash), &mut e.maps[s])
            .expect("put");
    };
    let rem = |e: &mut Env, s: usize, hs: &[u64]| {
        let v: Vec<_> = hs.iter().map(|&h| SequenceHash(h)).collect();
        e.idx.apply_removed(e.ws[s], &v, &mut e.maps[s]);
    };
    let can = |e: &Env, s: usize, hs: &[u64], tight: bool| {
        let u: FxHashSet<_> = hs.iter().map(|&h| SequenceHash(h)).collect();
        let empty = BTreeMap::new();
        e.can_remove_clear(e.ws[s], s, &u, tight.then_some(&empty))
    };
    let end_runs = (RUN_DIR * RUN_CHUNK) as u32;

    // Negative: tail removal of full [A, B] (`partials == NONE`), 1 of 2 singleton roots, and
    // moving singleton 1:A -> B under slab cap (must keep B with placed == 1, never clear w0).
    let mut e0 = Env::new(8, &[0, 1], false);
    put(&mut e0, 0, &[(1, 1), (2, 2)], None);
    put(&mut e0, 1, &[(3, 3)], None);
    put(&mut e0, 1, &[(4, 4)], None);
    assert!(!can(&e0, 0, &[2], false) && !can(&e0, 1, &[3], false));
    drop(e0);

    let mut em = Env::new(8, &[0, 1], false);
    put(&mut em, 0, &[(1, 1)], None);
    put(&mut em, 1, &[(2, 2)], None);
    em.idx.slab.next.store(end_runs, Ordering::Relaxed);
    while em.idx.slab.free.pop().is_some() {}
    assert!(!can(&em, 0, &[1], true));
    let mv_bs = [blk(1, content(2, 0)), blk(3, content(3, 0))];
    let res = em.idx.apply_stored(em.ws[0], &mv_bs, None, &mut em.maps[0]);
    assert!(matches!(
        res,
        Err(ApplyError::ArenaCapReached { placed: 1 })
    ));
    assert!(em.maps[0].contains_key(SequenceHash(1)));
    drop(em);

    // Non-exhausted negatives: (a) slab exhausted but arena NOT exhausted on inline promotion;
    // (b) 1 free run ID + ample arena + full cap_words on hole split of [A, B, C] -> keeps A.
    let mut en1 = Env::new(8, &[0, 1], false);
    put(&mut en1, 0, &[(1, 1), (2, 2)], None);
    put(&mut en1, 1, &[(3, 1)], None);
    en1.idx.slab.next.store(end_runs, Ordering::Relaxed);
    while en1.idx.slab.free.pop().is_some() {}
    assert!(!can(&en1, 0, &[2], false));
    rem(&mut en1, 0, &[2]);
    assert!(en1.maps[0].contains_key(SequenceHash(1)));
    drop(en1);

    let mut en2 = Env::new(8, &[0], false);
    put(&mut en2, 0, &[(1, 1), (2, 2), (3, 3)], None);
    put(&mut en2, 0, &[(99, 99)], None);
    rem(&mut en2, 0, &[99]);
    en2.idx.slab.next.store(end_runs, Ordering::Relaxed);
    assert!(!can(&en2, 0, &[2], false));
    rem(&mut en2, 0, &[2]);
    assert!(en2.maps[0].contains_key(SequenceHash(1)));
    drop(en2);

    // Positive 1: split-batch hole clear at slab cap (2 runs: r0=[A], r1=[B, C]).
    let mut e1 = Env::new(8, &[0, 1], false);
    put(&mut e1, 1, &[(11, 10), (12, 11), (13, 12)], None);
    put(&mut e1, 0, &[(1, 10), (2, 11), (3, 12)], None);
    put(&mut e1, 0, &[(99, 99)], None);
    rem(&mut e1, 0, &[99]);
    e1.idx.slab.next.store(end_runs, Ordering::Relaxed);
    rem(&mut e1, 0, &[1]);
    put(&mut e1, 0, &[(4, 10), (2, 11)], None);
    assert!(can(&e1, 0, &[2, 3], false));
    rem(&mut e1, 0, &[2, 3]);
    assert!(e1.maps[0].is_empty());
    drop(e1);

    // Positive 2 & carried-state negative: same split without w2 uses allocation-free inline
    // partial (keeps block 21); with w2's inline partial, &[24, 25] and &[23, 24, 25] both clear.
    let exhaust = |e: &mut Env| {
        e.idx.slab.next.store(end_runs, Ordering::Relaxed);
        while e.idx.slab.free.pop().is_some() {}
        let a = &e.idx.arena;
        let qs = [a.free_arrays.as_ref(), &a.free_tables, &a.free_partials];
        qs.into_iter()
            .flatten()
            .for_each(|q| while q.pop().is_some() {});
        a.next
            .store((WORD_DIR * WORD_CHUNK) as u64, Ordering::Relaxed);
    };
    let mut e2a = Env::new(8, &[0, 1, 2], false);
    put(&mut e2a, 0, &[(21, 20), (22, 21), (23, 22), (24, 23)], None);
    rem(&mut e2a, 0, &[22]);
    put(&mut e2a, 0, &[(25, 24)], Some(24));
    exhaust(&mut e2a);
    assert!(!can(&e2a, 0, &[23, 24, 25], false));
    rem(&mut e2a, 0, &[23, 24, 25]);
    assert!(e2a.maps[0].contains_key(SequenceHash(21)));
    drop(e2a);

    let mut e2 = Env::new(8, &[0, 1, 2], false);
    put(&mut e2, 0, &[(21, 20), (22, 21), (23, 22), (24, 23)], None);
    rem(&mut e2, 0, &[22]);
    put(&mut e2, 2, &[(31, 20), (32, 21), (33, 22)], None);
    put(&mut e2, 0, &[(25, 24)], Some(24));
    exhaust(&mut e2);
    assert!(can(&e2, 0, &[24, 25], false) && can(&e2, 0, &[23, 24, 25], false));
    rem(&mut e2, 0, &[23, 24, 25]);
    assert!(e2.maps[0].is_empty());
}

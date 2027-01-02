//! Concurrent walk safety and quiesced-exactness harness for `StringTree` and `TokenTree`.
//! Each writer owns disjoint tenants; readers bracket hits in `[done_before, begun_after]` and
//! check sound necessary invariants: input counts, page alignment, holder/miss structure,
//! happens-before reachability, same-`Clear`-epoch non-fabrication, unconditional holder retention,
//! insert-only monotonic bounds, quiesced exactness, and `evict_idle` freshness.
//! Intentionally avoids global history solving and private split/purge/eviction traversal orders.
//! Boundaries: (1) same-tenant `insert` beside `remove_tenant_all` (`drop_count_at_zero`);
//! (2) 2-writer `StringTree` skips `evict_idle` and routes `Step::Evict` to `remove_tenant_all`.

use std::{
    sync::atomic::{AtomicBool, AtomicUsize, Ordering::SeqCst},
    thread,
};

use kv_index::{StringTree, TenantId, TokenTree};

#[path = "../common/mod.rs"]
mod common;
use common::Rng;

const ROUNDS: u64 = 48;
const STEPS: usize = 100;
const READERS: usize = 4;
const PAGE: usize = 16;

struct StopOnDrop<'a>(&'a AtomicBool);

impl Drop for StopOnDrop<'_> {
    fn drop(&mut self) {
        self.0.store(true, SeqCst);
    }
}

struct IncOnDrop<'a>(&'a AtomicUsize);

impl Drop for IncOnDrop<'_> {
    fn drop(&mut self) {
        self.0.fetch_add(1, SeqCst);
    }
}

struct Prompt {
    text: String,
    chars: usize,
    tokens: Vec<u32>,
    tokens_unaligned: Vec<u32>,
}

fn make_prompt(text: String) -> Prompt {
    let chars = text.chars().count();
    let page = |c| (0..PAGE as u32).map(move |i| u32::from(c) * PAGE as u32 + i);
    let tokens: Vec<u32> = text.chars().flat_map(page).collect();
    let mut tokens_unaligned = tokens.clone();
    tokens_unaligned.extend_from_slice(&[999_999, 999_998, 999_997]);
    Prompt {
        text,
        chars,
        tokens,
        tokens_unaligned,
    }
}

fn prompts() -> Vec<Prompt> {
    let texts = "abcdefgh abcdefxy abcq abcdefghijkl abz m mnop abcdq";
    // Multi-byte siblings grow child tables and verify char-vs-byte input counts.
    let siblings = ('α'..).take(24).map(|c| format!("abc{c}z"));
    texts
        .split(' ')
        .map(String::from)
        .chain(siblings)
        .map(make_prompt)
        .collect()
}

#[derive(Clone, Copy)]
enum Step {
    Insert(usize, usize),
    MatchAndInsert(usize, usize),
    Remove(usize),
    Evict(usize),
    EvictAll,
    Clear,
    EvictIdle(u64),
}

#[derive(Clone, Copy)]
enum Workload {
    Inserts,
    OwnRemovals,
    RemovalsOfAll,
}

/// For each prompt, longest prefix held by each of a writer's two tenants.
type Held = Vec<[usize; 2]>;

struct Writer {
    tenants: [TenantId; 2],
    script: Vec<Step>,
    held: Vec<Held>,
    inserted_prompt: Vec<Option<(usize, usize)>>,
    root_held: Vec<[bool; 2]>,
    clear_epoch: Vec<usize>,
    epoch_destructive: Vec<bool>,
    step_destructive: Vec<bool>,
    epoch_lcp_mask: Vec<Vec<u64>>,
    epoch_keys: Vec<u64>,
    inserts: Vec<bool>,
    /// Peer's progress (`done.max(min_step)`) observed before step `s - 1` started (0 for `s == 0` or 1 writer).
    seen_before: Vec<AtomicUsize>,
    begun: AtomicUsize,
    done: AtomicUsize,
}

impl Writer {
    fn from_script(
        name: usize,
        script: Vec<Step>,
        live_cutoff: u64,
        prompts: &[Prompt],
        multi_writer: bool,
        is_text: bool,
    ) -> Self {
        assert!(
            prompts.len() <= u64::BITS as usize,
            "prompt count exceeds u64 bitmask"
        );
        let mut now: Held = vec![[0; 2]; prompts.len()];
        let mut root_now = [false; 2];
        let mut clears = 0usize;
        let mut destructive = false;
        // Emptied nodes `StringTree::evict_by_tenant` leaves linked; `evict_idle` and `clear` detach
        // every empty node, and every other purge detaches what it empties.
        let mut residue = false;
        let mut epoch_lcp = vec![1u64; prompts.len()];
        let mut keys = 0u64;
        let mut held = vec![now.clone()];
        let mut inserted_prompt = vec![None];
        let mut root_held = vec![root_now];
        let mut clear_epoch = vec![clears];
        let mut epoch_destructive = vec![destructive];
        let mut step_destructive = vec![false];
        let mut epoch_lcp_mask = vec![epoch_lcp.clone()];
        let mut epoch_keys = vec![keys];
        let mut inserts = vec![false];
        for &step in &script {
            let mut is_insert = false;
            let mut step_dest = false;
            let mut ins_info = None;
            match step {
                Step::Insert(p, w) | Step::MatchAndInsert(p, w) => {
                    is_insert = true;
                    ins_info = Some((p, w));
                    root_now[w] = true;
                    keys |= 1u64 << p;
                    for ((probe, row), lcp_mask) in prompts.iter().zip(&mut now).zip(&mut epoch_lcp)
                    {
                        let pairs = probe.text.chars().zip(prompts[p].text.chars());
                        let shared = pairs.take_while(|(a, b)| a == b).count();
                        row[w] = row[w].max(shared);
                        *lcp_mask |= 1u64 << shared;
                    }
                }
                Step::EvictIdle(cutoff) if cutoff == live_cutoff => {
                    residue = false;
                }
                Step::Remove(w) => {
                    destructive = true;
                    step_dest = true;
                    root_now[w] = false;
                    for row in &mut now {
                        row[w] = 0;
                    }
                }
                Step::Evict(w) => {
                    destructive = true;
                    step_dest = true;
                    if multi_writer {
                        root_now[w] = false;
                    } else if is_text {
                        residue = true;
                    }
                    for row in &mut now {
                        row[w] = 0;
                    }
                }
                Step::EvictAll => {
                    destructive = true;
                    step_dest = true;
                    now.fill([0; 2]);
                }
                Step::EvictIdle(_) => {
                    destructive = true;
                    step_dest = true;
                    residue = false;
                    now.fill([0; 2]);
                }
                Step::Clear => {
                    clears += 1;
                    destructive = false;
                    residue = false;
                    epoch_lcp.fill(1u64);
                    keys = 0;
                    root_now = [false; 2];
                    now.fill([0; 2]);
                }
            }
            if !multi_writer && !residue && now.iter().all(|r| r[0] == 0 && r[1] == 0) {
                destructive = false;
                epoch_lcp.fill(1u64);
                keys = 0;
            }
            held.push(now.clone());
            inserted_prompt.push(ins_info);
            root_held.push(root_now);
            clear_epoch.push(clears);
            epoch_destructive.push(destructive);
            step_destructive.push(step_dest);
            epoch_lcp_mask.push(epoch_lcp.clone());
            epoch_keys.push(keys);
            inserts.push(is_insert);
        }
        let seen_before = (0..=script.len()).map(|_| AtomicUsize::new(0)).collect();
        Self {
            tenants: [0, 1].map(|own| TenantId::from(format!("w{name}:t{own}"))),
            script,
            held,
            inserted_prompt,
            root_held,
            clear_epoch,
            epoch_destructive,
            step_destructive,
            epoch_lcp_mask,
            epoch_keys,
            inserts,
            seen_before,
            begun: AtomicUsize::new(0),
            done: AtomicUsize::new(0),
        }
    }

    fn new(
        name: usize,
        workload: Workload,
        live_cutoff: u64,
        prompts: &[Prompt],
        rng: &mut Rng,
        multi_writer: bool,
        is_text: bool,
    ) -> Self {
        let mut script = Vec::with_capacity(STEPS);
        for _ in 0..STEPS {
            let (prompt, own) = (rng.below(prompts.len()), rng.below(2));
            let step = match (workload, rng.below(24)) {
                (Workload::OwnRemovals, 0 | 1) => Step::Remove(own),
                (Workload::OwnRemovals, 2 | 3) => Step::Evict(own),
                (Workload::RemovalsOfAll, 0) if own == 0 => Step::EvictAll,
                (Workload::RemovalsOfAll, 0) => Step::EvictIdle(u64::MAX),
                (Workload::RemovalsOfAll, 1) => Step::Clear,
                (Workload::RemovalsOfAll, 2) => Step::Remove(own),
                (Workload::RemovalsOfAll, 3) => Step::Evict(own),
                (_, 4) => Step::EvictIdle(live_cutoff),
                (_, 5..=13) => Step::MatchAndInsert(prompt, own),
                _ => Step::Insert(prompt, own),
            };
            script.push(step);
        }
        Self::from_script(name, script, live_cutoff, prompts, multi_writer, is_text)
    }
}

type Answer = (usize, TenantId, Vec<TenantId>);

enum TreeKind {
    Text(StringTree),
    Token(TokenTree),
}

impl TreeKind {
    fn next_live_cutoff(&self) -> u64 {
        let stamp = match self {
            Self::Text(_) => StringTree::next_stamp(),
            Self::Token(_) => TokenTree::next_stamp(),
        };
        stamp.saturating_add(1)
    }

    fn leaf_stamp(&self, prompt: &Prompt, tenant: &TenantId) -> Option<u64> {
        match self {
            Self::Text(tree) => tree.iter_entries().find_map(|(path, tenants)| {
                (path == prompt.text)
                    .then(|| {
                        tenants
                            .into_iter()
                            .find_map(|(id, ts)| (id == *tenant).then_some(ts))
                    })
                    .flatten()
            }),
            Self::Token(tree) => tree.iter_entries().find_map(|(path, tenants)| {
                (path == prompt.tokens)
                    .then(|| {
                        tenants
                            .into_iter()
                            .find_map(|(id, ts)| (id == *tenant).then_some(ts))
                    })
                    .flatten()
            }),
        }
    }

    fn hit(&self, prompt: &Prompt, insert_for: Option<Option<&str>>, unaligned: bool) -> Answer {
        match self {
            Self::Text(tree) => {
                let hit = match insert_for {
                    None => tree.match_prefix_with_counts(&prompt.text),
                    Some(tenant) => tree.match_and_insert_with(&prompt.text, |_| tenant),
                };
                assert_eq!(
                    hit.input_char_count, prompt.chars,
                    "input_char_count mismatch for {:?}",
                    prompt.text
                );
                (hit.matched_char_count, hit.tenant, hit.matched_tenants)
            }
            Self::Token(tree) => {
                let query = if unaligned && insert_for.is_none() {
                    &prompt.tokens_unaligned
                } else {
                    &prompt.tokens
                };
                let hit = match insert_for {
                    None => tree.match_prefix_with_counts(query),
                    Some(tenant) => tree.match_and_insert_with(query, |_| tenant),
                };
                assert_eq!(
                    hit.input_token_count,
                    query.len(),
                    "input_token_count mismatch for {:?}",
                    prompt.text
                );
                let len = hit.matched_token_count;
                assert_eq!(len % PAGE, 0, "partial page matched: {len}");
                (len / PAGE, hit.tenant, hit.matched_tenants)
            }
        }
    }

    fn match_and_insert<'t>(
        &self,
        prompt: &Prompt,
        mut on_match: impl FnMut(Answer) -> Option<&'t str>,
    ) -> Answer {
        match self {
            Self::Text(tree) => {
                let hit = tree.match_and_insert_with(&prompt.text, |r| {
                    assert_eq!(
                        r.input_char_count, prompt.chars,
                        "input_char_count mismatch for {:?}",
                        prompt.text
                    );
                    on_match((
                        r.matched_char_count,
                        r.tenant.clone(),
                        r.matched_tenants.clone(),
                    ))
                });
                assert_eq!(
                    hit.input_char_count, prompt.chars,
                    "input_char_count mismatch for {:?}",
                    prompt.text
                );
                (hit.matched_char_count, hit.tenant, hit.matched_tenants)
            }
            Self::Token(tree) => {
                let hit = tree.match_and_insert_with(&prompt.tokens, |r| {
                    assert_eq!(
                        r.input_token_count,
                        prompt.tokens.len(),
                        "input_token_count mismatch for {:?}",
                        prompt.text
                    );
                    let len = r.matched_token_count;
                    assert_eq!(len % PAGE, 0, "partial page matched: {len}");
                    on_match((len / PAGE, r.tenant.clone(), r.matched_tenants.clone()))
                });
                assert_eq!(
                    hit.input_token_count,
                    prompt.tokens.len(),
                    "input_token_count mismatch for {:?}",
                    prompt.text
                );
                let len = hit.matched_token_count;
                assert_eq!(len % PAGE, 0, "partial page matched: {len}");
                (len / PAGE, hit.tenant, hit.matched_tenants)
            }
        }
    }

    fn applies_step(&self, step: Step, multi_writer: bool) -> bool {
        !matches!(
            (self, step),
            (Self::Text(_), Step::EvictIdle(cutoff)) if cutoff != u64::MAX && multi_writer
        )
    }

    fn apply(&self, step: Step, prompts: &[Prompt], tenants: &[TenantId; 2], multi_writer: bool) {
        match (self, step) {
            (Self::Text(tree), Step::Insert(p, own) | Step::MatchAndInsert(p, own)) => {
                tree.insert_text(&prompts[p].text, &tenants[own]);
            }
            (Self::Token(tree), Step::Insert(p, own) | Step::MatchAndInsert(p, own)) => {
                tree.insert_tokens(&prompts[p].tokens, &tenants[own]);
            }
            (Self::Text(tree), Step::Remove(own)) => tree.remove_tenant_all(&tenants[own]),
            (Self::Text(tree), Step::Evict(own)) => {
                if multi_writer {
                    tree.remove_tenant_all(&tenants[own]);
                } else {
                    tree.evict_by_tenant(&tenants[own], 0);
                }
            }
            (Self::Text(tree), Step::EvictAll) => tree.evict_tenant_by_size(0),
            (Self::Text(tree), Step::EvictIdle(cutoff)) => {
                if cutoff == u64::MAX || !multi_writer {
                    tree.evict_idle(cutoff);
                }
            }
            (Self::Text(tree), Step::Clear) => tree.clear(),
            (Self::Token(tree), Step::Remove(own)) => tree.remove_tenant_all(&tenants[own]),
            (Self::Token(tree), Step::Evict(own)) => tree.evict_tenant(&tenants[own], 0),
            (Self::Token(tree), Step::EvictAll) => tree.evict_tenant_by_size(0),
            (Self::Token(tree), Step::EvictIdle(cutoff)) => tree.evict_idle(cutoff),
            (Self::Token(tree), Step::Clear) => tree.clear(),
        }
    }
}

#[derive(Clone, Copy)]
struct Floors {
    len: usize,
    by_tenant: [usize; 4],
    by_writer: [usize; 2],
    nonempty_root: bool,
}

impl Floors {
    const ZERO: Self = Self {
        len: 0,
        by_tenant: [0; 4],
        by_writer: [0; 2],
        nonempty_root: false,
    };
}

struct EpochSummary {
    id: usize,
    shortest: usize,
    longest: usize,
    destructive: bool,
    exact_lens: u64,
    attainable_lens: u64,
    has_covering_coord: bool,
    has_joint_coord: bool,
}

struct Run {
    tree: TreeKind,
    prompts: Vec<Prompt>,
    lcp: Vec<Vec<usize>>,
    writers: Vec<Writer>,
    monotonic: bool,
    min_seen: Vec<AtomicUsize>,
    min_seen_by_tenant: Vec<[AtomicUsize; 4]>,
    min_step: Vec<AtomicUsize>,
    nonempty_root: AtomicBool,
    beside: AtomicUsize,
    over: AtomicBool,
}

impl Run {
    fn new(tree: TreeKind, prompts: Vec<Prompt>, writers: Vec<Writer>, monotonic: bool) -> Self {
        assert!(
            (1..=2).contains(&writers.len()),
            "Run supports 1 or 2 writers"
        );
        assert!(
            prompts.iter().all(|p| p.chars < u64::BITS as usize),
            "prompt length exceeds u64 bitmask"
        );
        let lcp = prompts
            .iter()
            .map(|a| {
                prompts
                    .iter()
                    .map(|b| {
                        a.text
                            .chars()
                            .zip(b.text.chars())
                            .take_while(|(x, y)| x == y)
                            .count()
                    })
                    .collect()
            })
            .collect();
        let min_seen = (0..prompts.len()).map(|_| AtomicUsize::new(0)).collect();
        let min_seen_by_tenant = (0..prompts.len())
            .map(|_| std::array::from_fn(|_| AtomicUsize::new(0)))
            .collect();
        let min_step = (0..writers.len()).map(|_| AtomicUsize::new(0)).collect();
        Self {
            tree,
            prompts,
            lcp,
            writers,
            monotonic,
            min_seen,
            min_seen_by_tenant,
            min_step,
            nonempty_root: AtomicBool::new(false),
            beside: AtomicUsize::new(0),
            over: AtomicBool::new(false),
        }
    }

    fn floors(&self, p: usize) -> Floors {
        if !self.monotonic {
            return Floors::ZERO;
        }
        Floors {
            len: self.min_seen[p].load(SeqCst),
            by_tenant: std::array::from_fn(|slot| self.min_seen_by_tenant[p][slot].load(SeqCst)),
            by_writer: std::array::from_fn(|w| self.min_step.get(w).map_or(0, |a| a.load(SeqCst))),
            nonempty_root: self.nonempty_root.load(SeqCst),
        }
    }

    fn record_monotonic(&self, p: usize, answer: &Answer) {
        if !self.monotonic {
            return;
        }
        let (len, tenant, matched) = (answer.0, &answer.1, &answer.2);
        if matches!(self.tree, TreeKind::Text(_))
            && tenant.as_ref() != "empty"
            && self.holder_bit(tenant).is_some()
        {
            self.nonempty_root.store(true, SeqCst);
        }
        if len == 0 || len > self.prompts[p].chars {
            return;
        }
        let mut mask = 0u8;
        for holder in matched {
            if let Some(bit) = self.holder_bit(holder) {
                mask |= bit;
            }
        }
        for (q, &shared) in self.lcp[p].iter().enumerate() {
            let bound = len.min(shared);
            if bound > 0 {
                self.min_seen[q].fetch_max(bound, SeqCst);
                for (slot, floor) in self.min_seen_by_tenant[q].iter().enumerate() {
                    if (mask & (1u8 << slot)) != 0 {
                        floor.fetch_max(bound, SeqCst);
                    }
                }
            }
        }
        // Each writer executes steps sequentially; observing the full leaf of its first step `k`
        // reaching `len` proves step `k` is published, while any shorter hit proves step `k - 1`.
        for (w, writer) in self.writers.iter().enumerate() {
            for own in 0..2 {
                if (mask & (1u8 << (w * 2 + own))) == 0 {
                    continue;
                }
                if let Some(k) = (1..writer.held.len()).find(|&s| writer.held[s][p][own] >= len) {
                    let full_leaf = writer.inserted_prompt[k]
                        .is_some_and(|(q, _)| len == self.prompts[q].chars);
                    let proven = if full_leaf { k } else { k - 1 };
                    if proven > 0 {
                        self.min_step[w].fetch_max(proven, SeqCst);
                    }
                }
            }
        }
    }

    fn peer_progress(&self, peer: usize) -> usize {
        self.writers[peer]
            .done
            .load(SeqCst)
            .max(self.min_step[peer].load(SeqCst))
    }

    fn steps(&self, of: impl Fn(&Writer) -> &AtomicUsize) -> Vec<usize> {
        self.writers.iter().map(|w| of(w).load(SeqCst)).collect()
    }

    fn write(&self, me: usize) {
        let writer = &self.writers[me];
        let multi_writer = self.writers.len() > 1;
        for (k, &step) in writer.script.iter().enumerate() {
            match step {
                Step::MatchAndInsert(p, own) => {
                    let floors = self.floors(p);
                    let first = self.steps(|w| &w.done);
                    let mut callback_hit: Option<(Answer, Vec<usize>)> = None;
                    let returned = self.tree.match_and_insert(&self.prompts[p], |matched| {
                        assert!(callback_hit.is_none(), "select called more than once");
                        let last = self.steps(|w| &w.begun);
                        self.record_monotonic(p, &matched);
                        callback_hit = Some((matched, last));
                        if multi_writer {
                            writer.seen_before[k + 1].store(self.peer_progress(1 - me), SeqCst);
                        }
                        writer.begun.store(k + 1, SeqCst);
                        Some(&*writer.tenants[own])
                    });
                    writer.done.store(k + 1, SeqCst);
                    assert!(callback_hit.is_some(), "select callback did not run");
                    if let Some((cb_answer, last)) = callback_hit {
                        assert_eq!(
                            returned, cb_answer,
                            "match_and_insert return differed from select callback"
                        );
                        self.check(p, &first, &last, floors, &returned);
                    }
                }
                _ => {
                    if multi_writer {
                        writer.seen_before[k + 1].store(self.peer_progress(1 - me), SeqCst);
                    }
                    writer.begun.store(k + 1, SeqCst);
                    self.tree
                        .apply(step, &self.prompts, &writer.tenants, multi_writer);
                    writer.done.store(k + 1, SeqCst);
                }
            }
        }
    }

    fn read(&self, mut rng: Rng) {
        let mut over = false;
        while !over {
            over = self.over.load(SeqCst);
            let p = rng.below(self.prompts.len());
            let floors = self.floors(p);
            let first = self.steps(|w| &w.done);
            let insert_for = rng.chance(1, 2).then_some(None);
            let unaligned = rng.chance(1, 4);
            let answer = self.tree.hit(&self.prompts[p], insert_for, unaligned);
            let last = self.steps(|w| &w.begun);
            self.record_monotonic(p, &answer);
            self.check(p, &first, &last, floors, &answer);
            let multi = self.writers.len() > 1;
            let overlapped_applied = self.writers.iter().enumerate().any(|(w, writer)| {
                writer.script[first[w]..last[w]]
                    .iter()
                    .any(|&step| self.tree.applies_step(step, multi))
            });
            if overlapped_applied {
                self.beside.fetch_add(1, SeqCst);
            } else {
                thread::yield_now();
            }
        }
    }

    fn token_split_possible(&self, keys: u64, p: usize, len: usize) -> bool {
        let mut cover_count = 0usize;
        let mut has_ext = false;
        let mut bits = keys;
        while bits != 0 {
            let q = bits.trailing_zeros() as usize;
            bits &= bits - 1;
            if self.lcp[p][q] >= len {
                cover_count += 1;
                if self.prompts[q].chars > len {
                    has_ext = true;
                }
                if cover_count >= 2 && has_ext {
                    return true;
                }
            }
        }
        false
    }

    fn holder_bit(&self, id: &TenantId) -> Option<u8> {
        for (w, writer) in self.writers.iter().enumerate() {
            for (own, holder) in writer.tenants.iter().enumerate() {
                if holder == id {
                    return Some(1u8 << (w * 2 + own));
                }
            }
        }
        None
    }

    fn validate(
        &self,
        p: usize,
        first: &[usize],
        last: &[usize],
        floors: Floors,
        answer: &Answer,
    ) -> Result<(), String> {
        let (floor, tenant_floors, step_floors) = (floors.len, floors.by_tenant, floors.by_writer);
        let (len, tenant, matched) = (answer.0, &answer.1, &answer.2);
        let prompt = &self.prompts[p].text;
        if self.monotonic && len < floor {
            return Err(format!(
                "monotonic regression on {prompt:?}: returned {len} < prior completed {floor}"
            ));
        }
        let mut returned_mask = 0u8;
        if len == 0 {
            if !matched.is_empty() {
                return Err(format!(
                    "zero-length match for {prompt:?} listed {matched:?}"
                ));
            }
            if matches!(self.tree, TreeKind::Token(_)) && tenant.as_ref() != "empty" {
                return Err(format!(
                    "TokenTree zero-length miss for {prompt:?} named {tenant} instead of \"empty\""
                ));
            }
        } else {
            if matched.is_empty() || tenant.as_ref() == "empty" {
                return Err(format!(
                    "positive match ({len} units of {prompt:?}) returned empty holder: tenant={tenant}, matched={matched:?}"
                ));
            }
            if !matched.contains(tenant) {
                return Err(format!(
                    "named tenant {tenant} missing from matched_tenants {matched:?} ({len} units of {prompt:?})"
                ));
            }
            for holder in matched {
                let Some(bit) = self.holder_bit(holder) else {
                    return Err(format!("unknown holder {holder} for {prompt:?}"));
                };
                if (returned_mask & bit) != 0 {
                    return Err(format!(
                        "duplicate holder {holder} in matched_tenants {matched:?} for {prompt:?}"
                    ));
                }
                returned_mask |= bit;
            }
            if self.monotonic {
                for (slot, &bound) in tenant_floors.iter().enumerate() {
                    if bound >= len && (returned_mask & (1u8 << slot)) == 0 {
                        return Err(format!(
                            "monotonic holder regression on {prompt:?}: slot {slot} seen at >= {bound} units missing from {matched:?} at {len} units"
                        ));
                    }
                }
            }
        }

        let eff_first: Vec<usize> = first
            .iter()
            .enumerate()
            .map(|(w, &f)| {
                if self.monotonic {
                    f.max(step_floors[w])
                } else {
                    f
                }
            })
            .collect();

        let mut shortest = usize::MAX;
        let mut longest = 0usize;
        let mut always_mask = (1u8 << (self.writers.len() * 2)) - 1;
        let mut root_allowed = 0u8;
        let mut empty_root_reachable = false;
        let mut miss_coords: Vec<[usize; 2]> = Vec::new();
        let mut reachable = 0usize;
        let mut epochs: Vec<EpochSummary> = Vec::new();

        let is_text = matches!(self.tree, TreeKind::Text(_));
        let mut visit = |coords: &[usize]| {
            reachable += 1;
            let mut best = 0usize;
            let mut mask = 0u8;
            let mut state_root_mask = 0u8;
            let mut clear_epoch = 0usize;
            let mut coord_destructive = false;
            for (w, &s) in coords.iter().enumerate() {
                let row = self.writers[w].held[s][p];
                best = best.max(row[0]).max(row[1]);
                if row[0] >= len {
                    mask |= 1u8 << (w * 2);
                }
                if row[1] >= len {
                    mask |= 1u8 << (w * 2 + 1);
                }
                let root_row = self.writers[w].root_held[s];
                if root_row[0] {
                    state_root_mask |= 1u8 << (w * 2);
                }
                if root_row[1] {
                    state_root_mask |= 1u8 << (w * 2 + 1);
                }
                clear_epoch += self.writers[w].clear_epoch[s];
                coord_destructive |= self.writers[w].epoch_destructive[s];
            }
            if self.writers.len() > 1 && clear_epoch > 0 {
                coord_destructive = true;
            }
            // An inserting writer may attach to existing shared prefixes before publishing its leaf;
            // a zero-length StringTree miss reads root after observing no matching child, so its
            // named tenant comes from a state at or after a miss-capable state or removal.
            let mut allowed = mask;
            let mut removable = 0u8;
            let mut coord_lcp_mask = 1u64;
            let mut coord_keys = 0u64;
            let mut inflight_root = 0u8;
            let mut min_after_removes = 0usize;
            for (w, &s) in coords.iter().enumerate() {
                coord_lcp_mask |= self.writers[w].epoch_lcp_mask[s][p];
                coord_keys |= self.writers[w].epoch_keys[s];
                let row = self.writers[w].held[s][p];
                let mut after_w = row[0].max(row[1]);
                if s < last[w] {
                    let peer_ok = self.writers.len() == 1
                        || coords[1 - w] >= self.writers[w].seen_before[s + 1].load(SeqCst);
                    if peer_ok {
                        if self.writers[w].clear_epoch[s + 1] == self.writers[w].clear_epoch[s] {
                            coord_destructive |= self.writers[w].epoch_destructive[s + 1]
                                | self.writers[w].step_destructive[s + 1];
                        }
                        let next_row = self.writers[w].held[s + 1][p];
                        if self.writers[w].inserts[s + 1] {
                            coord_lcp_mask |= self.writers[w].epoch_lcp_mask[s + 1][p];
                            coord_keys |= self.writers[w].epoch_keys[s + 1];
                            if next_row[0] >= len {
                                allowed |= 1u8 << (w * 2);
                            }
                            if next_row[1] >= len {
                                allowed |= 1u8 << (w * 2 + 1);
                            }
                            let next_root = self.writers[w].root_held[s + 1];
                            if next_root[0] {
                                inflight_root |= 1u8 << (w * 2);
                            }
                            if next_root[1] {
                                inflight_root |= 1u8 << (w * 2 + 1);
                            }
                        } else {
                            // `Clear` detaches whole subtrees without stripping individual leaf holders.
                            if !matches!(self.writers[w].script[s], Step::Clear) {
                                if next_row[0] < len {
                                    removable |= 1u8 << (w * 2);
                                }
                                if next_row[1] < len {
                                    removable |= 1u8 << (w * 2 + 1);
                                }
                            }
                            after_w = next_row[0].max(next_row[1]);
                        }
                    }
                }
                min_after_removes = min_after_removes.max(after_w);
            }
            let c = [coords[0], coords.get(1).copied().unwrap_or(0)];
            let mut at_or_after_miss = miss_coords.iter().any(|m| m[0] <= c[0] && m[1] <= c[1]);
            if (best == 0 || min_after_removes == 0) && !at_or_after_miss {
                miss_coords.push(c);
                at_or_after_miss = true;
            }
            if at_or_after_miss {
                root_allowed |= state_root_mask | inflight_root;
                empty_root_reachable |= state_root_mask == 0;
            }
            shortest = shortest.min(best);
            longest = longest.max(best);
            always_mask &= mask;
            // On TokenTree, a partial match inside a longer edge can sample a split suffix omitting
            // the splitter only when two distinct epoch keys can split an edge extending past `len`.
            let must_list_all =
                len > 0 && (is_text || !self.token_split_possible(coord_keys, p, len));
            let covers = (returned_mask & !allowed) == 0
                && (!must_list_all || ((mask & !removable) & !returned_mask) == 0);
            let joint = len == best && covers;
            let best_bit = 1u64 << best;
            if let Some(entry) = epochs.iter_mut().find(|e| e.id == clear_epoch) {
                entry.shortest = entry.shortest.min(best);
                entry.longest = entry.longest.max(best);
                entry.destructive |= coord_destructive;
                entry.exact_lens |= best_bit;
                entry.attainable_lens |= coord_lcp_mask;
                entry.has_covering_coord |= covers;
                entry.has_joint_coord |= joint;
            } else {
                epochs.push(EpochSummary {
                    id: clear_epoch,
                    shortest: best,
                    longest: best,
                    destructive: coord_destructive,
                    exact_lens: best_bit,
                    attainable_lens: coord_lcp_mask,
                    has_covering_coord: covers,
                    has_joint_coord: joint,
                });
            }
        };

        if self.writers.len() == 1 {
            if eff_first[0] <= last[0] {
                for s0 in eff_first[0]..=last[0] {
                    visit(&[s0]);
                }
            }
        } else if eff_first[0] <= last[0] && eff_first[1] <= last[1] {
            let (w0, w1) = (&self.writers[0], &self.writers[1]);
            for (o0, seen0) in w0.seen_before[eff_first[0]..=last[0]].iter().enumerate() {
                let s0 = eff_first[0] + o0;
                let req1 = seen0.load(SeqCst);
                for (o1, seen1) in w1.seen_before[eff_first[1]..=last[1]].iter().enumerate() {
                    let s1 = eff_first[1] + o1;
                    if s1 >= req1 && s0 >= seen1.load(SeqCst) {
                        visit(&[s0, s1]);
                    }
                }
            }
        }

        if reachable == 0 {
            return Err(format!(
                "no reachable combined state for {prompt:?} in {eff_first:?}..={last:?}"
            ));
        }

        if len == 0 && is_text {
            if tenant.as_ref() == "empty" {
                if self.monotonic && floors.nonempty_root {
                    return Err(format!(
                        "monotonic root regression on {prompt:?}: returned \"empty\" after non-empty root"
                    ));
                }
                if !empty_root_reachable {
                    return Err(format!(
                        "StringTree miss for {prompt:?} returned \"empty\" while root stayed non-empty in {eff_first:?}..={last:?}"
                    ));
                }
            } else {
                let allowed_root = self
                    .holder_bit(tenant)
                    .is_some_and(|bit| (root_allowed & bit) != 0);
                if !allowed_root {
                    return Err(format!(
                        "StringTree miss for {prompt:?} named {tenant} absent from root in {eff_first:?}..={last:?}"
                    ));
                }
            }
        }

        if !(shortest <= len && len <= longest) {
            return Err(format!(
                "{len} units of {prompt:?}: reachable {shortest}..={longest}, steps {eff_first:?}..={last:?}"
            ));
        }
        let same_epoch_ok = epochs.iter().any(|e| {
            if e.destructive {
                e.shortest <= len
                    && len <= e.longest
                    && len < u64::BITS as usize
                    && (e.attainable_lens & (1u64 << len)) != 0
                    && e.has_covering_coord
            } else if is_text {
                e.has_joint_coord
            } else {
                len < u64::BITS as usize
                    && (e.exact_lens & (1u64 << len)) != 0
                    && e.has_covering_coord
            }
        });
        if !same_epoch_ok {
            return Err(format!(
                "no single Clear epoch covered {len} units and a single-state holder snapshot for {matched:?} of {prompt:?}, steps {eff_first:?}..={last:?}"
            ));
        }
        if len > 0 && (always_mask & !returned_mask) != 0 {
            return Err(format!(
                "always-present holder missing from {matched:?} (always_mask={always_mask:#b}, returned={returned_mask:#b}) at {len} units of {prompt:?}"
            ));
        }
        Ok(())
    }

    fn check(&self, p: usize, first: &[usize], last: &[usize], floors: Floors, answer: &Answer) {
        if let Err(err) = self.validate(p, first, last, floors, answer) {
            assert_eq!(err, "");
        }
    }
}

fn hits_beside(make_tree: fn() -> TreeKind, writer_count: usize, workload: Workload) {
    let mut beside = 0;
    for round in 0..ROUNDS {
        let mut rng = Rng::new(round + 1);
        let prompts = prompts();
        let tree = make_tree();
        let is_text = matches!(tree, TreeKind::Text(_));
        let live_cutoff = tree.next_live_cutoff();
        let writers = (0..writer_count)
            .map(|name| {
                Writer::new(
                    name,
                    workload,
                    live_cutoff,
                    &prompts,
                    &mut rng,
                    writer_count > 1,
                    is_text,
                )
            })
            .collect();
        let run = Run::new(
            tree,
            prompts,
            writers,
            matches!(workload, Workload::Inserts),
        );
        let go = AtomicBool::new(false);
        thread::scope(|scope| {
            let _stop = StopOnDrop(&run.over);
            let _release = StopOnDrop(&go);
            let (run, go) = (&run, &go);
            for reader in 0..READERS as u64 {
                scope.spawn(move || run.read(Rng::new((round + 1) << 8 | reader)));
            }
            let peers: Vec<_> = (0..writer_count.saturating_sub(1))
                .map(|me| {
                    scope.spawn(move || {
                        while !go.load(SeqCst) {
                            thread::yield_now();
                        }
                        if !run.over.load(SeqCst) {
                            run.write(me);
                        }
                    })
                })
                .collect();
            go.store(true, SeqCst);
            run.write(writer_count - 1);
            let failed = peers.into_iter().filter_map(|w| w.join().err()).count();
            drop(_stop);
            assert_eq!(failed, 0, "a writer's hit failed walk invariants");
        });
        let ends = vec![STEPS; writer_count];
        for p in 0..run.prompts.len() {
            for insert_for in [None, Some(None)] {
                let floors = run.floors(p);
                let answer = run.tree.hit(&run.prompts[p], insert_for, false);
                run.record_monotonic(p, &answer);
                run.check(p, &ends, &ends, floors, &answer);
            }
        }
        beside += run.beside.load(SeqCst);
    }
    let parallel = thread::available_parallelism().is_ok_and(|cpus| cpus.get() > 1);
    assert!(beside > 0 || !parallel, "no reader hit overlapped a step");
}

fn check_idle_cutoff(make_tree: fn() -> TreeKind) {
    let probes: Vec<Prompt> = ["abcdefgh", "abcdefxy", "abz", "mnop", "qwerty"]
        .into_iter()
        .map(String::from)
        .map(make_prompt)
        .collect();
    let old = TenantId::from("old");
    let fresh = TenantId::from("fresh");
    let newest = TenantId::from("newest");
    let pair = [old.clone(), fresh.clone()];

    for round in 0..16u64 {
        let tree = make_tree();
        for p in [0, 3] {
            tree.apply(Step::Insert(p, 0), &probes, &pair, false);
        }
        let cutoff = match &tree {
            TreeKind::Text(_) => StringTree::next_stamp(),
            TreeKind::Token(_) => TokenTree::next_stamp(),
        };
        for p in [1, 2] {
            tree.apply(Step::Insert(p, 1), &probes, &pair, false);
        }
        // Readers hit only `fresh` leaves so they never refresh idle `old` leaves during the pass.
        let over = AtomicBool::new(false);
        let started = AtomicUsize::new(0);
        let exited = AtomicUsize::new(0);
        thread::scope(|scope| {
            let _stop = StopOnDrop(&over);
            let (tree, probes, fresh) = (&tree, &probes, &fresh);
            let (over, started, exited) = (&over, &started, &exited);
            for r in 0..READERS as u64 {
                scope.spawn(move || {
                    let _done = IncOnDrop(exited);
                    let mut rng = Rng::new((round + 1) << 10 | r);
                    let mut first_hit = true;
                    loop {
                        let (p, want) = if rng.chance(1, 2) { (1, 8) } else { (2, 3) };
                        let insert_for = rng.chance(1, 2).then_some(None);
                        let (len, tenant, matched) =
                            tree.hit(&probes[p], insert_for, rng.chance(1, 4));
                        assert_eq!(len, want, "fresh len changed during evict_idle");
                        assert_eq!(tenant, *fresh);
                        assert_eq!(matched, vec![fresh.clone()]);
                        if first_hit {
                            first_hit = false;
                            started.fetch_add(1, SeqCst);
                        }
                        if over.load(SeqCst) {
                            break;
                        }
                    }
                });
            }
            while started.load(SeqCst) == 0 && exited.load(SeqCst) < READERS {
                thread::yield_now();
            }
            tree.apply(Step::EvictIdle(cutoff), probes, &pair, false);
        });
        for insert_for in [None, Some(None)] {
            let (len, tenant, matched) = tree.hit(&probes[0], insert_for, false);
            assert_eq!(len, 6, "idle tail of {:?} must be evicted", probes[0].text);
            if matches!(tree, TreeKind::Text(_)) {
                assert_eq!(tenant, fresh);
                assert_eq!(matched, vec![fresh.clone()]);
            } else {
                assert!(matched.contains(&fresh));
                assert!(
                    matched.contains(&tenant),
                    "named tenant {tenant} missing from matched_tenants {matched:?}"
                );
                assert!(
                    matched.iter().all(|h| *h == fresh || *h == old)
                        && matched.len() <= 2
                        && (matched.len() < 2 || matched[0] != matched[1]),
                    "unexpected or duplicate holders in raced matched_tenants {matched:?}"
                );
            }
            for (p, want) in [(1, 8), (2, 3)] {
                let (len, tenant, matched) = tree.hit(&probes[p], insert_for, false);
                assert_eq!(len, want, "raced fresh len for {:?}", probes[p].text);
                assert_eq!(tenant, fresh);
                assert_eq!(matched, vec![fresh.clone()]);
            }
            let (len, _, matched) = tree.hit(&probes[3], insert_for, false);
            assert_eq!(len, 0, "idle {:?} must be evicted", probes[3].text);
            assert!(matched.is_empty());
        }

        // Quiet pass: `old` is never refreshed, so only `fresh` remains on shared prefixes.
        let quiet = make_tree();
        for p in [0, 3] {
            quiet.apply(Step::Insert(p, 0), &probes, &pair, false);
        }
        let quiet_cutoff = match &quiet {
            TreeKind::Text(_) => StringTree::next_stamp(),
            TreeKind::Token(_) => TokenTree::next_stamp(),
        };
        for p in [1, 2] {
            quiet.apply(Step::Insert(p, 1), &probes, &pair, false);
        }
        quiet.apply(Step::EvictIdle(quiet_cutoff), &probes, &pair, false);
        for (p, want) in [(0, 6), (1, 8), (2, 3), (3, 0)] {
            for insert_for in [None, Some(None)] {
                let (len, tenant, matched) = quiet.hit(&probes[p], insert_for, false);
                assert_eq!(len, want, "post-evict_idle len for {:?}", probes[p].text);
                if want == 0 {
                    assert!(matched.is_empty());
                } else {
                    assert_eq!(tenant, fresh);
                    assert_eq!(matched, vec![fresh.clone()]);
                }
            }
        }
        // Inspect the exact stored leaf stamp so `<` vs `<=` is deterministic under parallel tests.
        let newest_pair = [newest.clone(), fresh.clone()];
        quiet.apply(Step::Insert(4, 0), &probes, &newest_pair, false);
        let stored_stamp = quiet.leaf_stamp(&probes[4], &newest);
        assert!(stored_stamp.is_some(), "missing leaf stamp for newest");
        if let Some(exact) = stored_stamp {
            quiet.apply(Step::EvictIdle(exact), &probes, &newest_pair, false);
            assert_eq!(
                quiet.leaf_stamp(&probes[4], &newest),
                Some(exact),
                "entry at exact cutoff stamp must survive evict_idle"
            );
            let (len, tenant, matched) = quiet.hit(&probes[4], None, false);
            assert_eq!(
                (len, tenant, matched),
                (6, newest.clone(), vec![newest.clone()]),
                "surviving entry must still match"
            );
            let post_hit_stamp = quiet.leaf_stamp(&probes[4], &newest);
            assert!(
                post_hit_stamp.is_some(),
                "missing post-hit leaf stamp for newest"
            );
            if let Some(after_hit) = post_hit_stamp {
                quiet.apply(
                    Step::EvictIdle(after_hit.saturating_add(1)),
                    &probes,
                    &newest_pair,
                    false,
                );
                let (len, _, matched) = quiet.hit(&probes[4], None, false);
                assert_eq!(len, 0, "entry below cutoff must be evicted");
                assert!(matched.is_empty());
            }
        }
    }
}

#[test]
fn string_tree_hits_beside_two_inserting_writers_satisfy_walk_invariants() {
    hits_beside(|| TreeKind::Text(StringTree::new()), 2, Workload::Inserts);
}

#[test]
fn token_tree_hits_beside_two_inserting_writers_satisfy_walk_invariants() {
    hits_beside(|| TreeKind::Token(TokenTree::new()), 2, Workload::Inserts);
}

#[test]
fn string_tree_hits_beside_two_removing_writers_stay_in_window() {
    hits_beside(
        || TreeKind::Text(StringTree::new()),
        2,
        Workload::OwnRemovals,
    );
}

#[test]
fn token_tree_hits_beside_two_removing_writers_stay_in_window() {
    hits_beside(
        || TreeKind::Token(TokenTree::new()),
        2,
        Workload::OwnRemovals,
    );
}

#[test]
fn string_tree_hits_beside_evictions_clears_and_idle_passes_stay_in_window() {
    hits_beside(
        || TreeKind::Text(StringTree::new()),
        1,
        Workload::RemovalsOfAll,
    );
}

#[test]
fn token_tree_hits_beside_evictions_clears_and_idle_passes_stay_in_window() {
    hits_beside(
        || TreeKind::Token(TokenTree::new()),
        1,
        Workload::RemovalsOfAll,
    );
}

#[test]
fn idle_pass_cutoff_evicts_older_and_preserves_live_entries_beside_readers() {
    check_idle_cutoff(|| TreeKind::Text(StringTree::new()));
    check_idle_cutoff(|| TreeKind::Token(TokenTree::new()));
}

#[test]
fn validator_rejects_window_epoch_holder_and_monotonic_violations() {
    let ps = prompts();
    let idx = |name: &str| {
        let i = ps.iter().position(|p| p.text == name).unwrap_or(0);
        assert_eq!(ps[i].text, name);
        i
    };
    let (abcq, abcdefgh, abcdefxy, abcdefghijkl, abz, mnop) = (
        idx("abcq"),
        idx("abcdefgh"),
        idx("abcdefxy"),
        idx("abcdefghijkl"),
        idx("abz"),
        idx("mnop"),
    );
    let (alpha, beta, mu, psi, phi, sigma, lam, m) = (
        idx("abcαz"),
        idx("abcβz"),
        idx("abcμz"),
        idx("abcψz"),
        idx("abcφz"),
        idx("abcσz"),
        idx("abcλz"),
        idx("m"),
    );
    let empty = TenantId::from("empty");
    let foreign = TenantId::from("foreign");
    let both_trees: [fn() -> TreeKind; 2] = [
        || TreeKind::Text(StringTree::new()),
        || TreeKind::Token(TokenTree::new()),
    ];
    let val =
        |run: &Run, p, first: &[usize], last: &[usize], len, t: &TenantId, hs: &[&TenantId]| {
            run.validate(
                p,
                first,
                last,
                Floors::ZERO,
                &(len, t.clone(), hs.iter().map(|h| (*h).clone()).collect()),
            )
        };
    const EPOCH_ERR: &str = "no single Clear epoch covered";
    let reject = |res: Result<(), String>, prefix: &str| {
        assert!(
            res.as_ref().is_err_and(|e| e.starts_with(prefix)),
            "expected Err starting with {prefix:?}, got {res:?}"
        );
    };
    let one_w = |make: fn() -> TreeKind, script, mono| {
        let tree = make();
        let is_text = matches!(tree, TreeKind::Text(_));
        let w = Writer::from_script(0, script, 1, &ps, false, is_text);
        Run::new(tree, prompts(), vec![w], mono)
    };
    let two_w = |make: fn() -> TreeKind, s0, s1, seen0: &[usize], seen1: &[usize], mono| {
        let tree = make();
        let is_text = matches!(tree, TreeKind::Text(_));
        let w0 = Writer::from_script(0, s0, 1, &ps, true, is_text);
        let w1 = Writer::from_script(1, s1, 1, &ps, true, is_text);
        for (i, &v) in seen0.iter().enumerate() {
            w0.seen_before[i + 1].store(v, SeqCst);
        }
        for (i, &v) in seen1.iter().enumerate() {
            w1.seen_before[i + 1].store(v, SeqCst);
        }
        Run::new(tree, prompts(), vec![w0, w1], mono)
    };

    for make in both_trees {
        // Structural holder, miss, and quiesced exactness checks.
        let basic = one_w(
            make,
            vec![Step::Insert(lam, 0), Step::Insert(lam, 1)],
            false,
        );
        let (t0, t1) = (&basic.writers[0].tenants[0], &basic.writers[0].tenants[1]);
        reject(
            val(&basic, m, &[0], &[1], 0, &empty, &[t0]),
            "zero-length match",
        );
        reject(
            val(&basic, lam, &[1], &[1], 5, &empty, &[t0]),
            "positive match",
        );
        reject(val(&basic, lam, &[1], &[1], 5, t0, &[]), "positive match");
        reject(val(&basic, lam, &[1], &[1], 5, t1, &[t0]), "named tenant");
        reject(
            val(&basic, lam, &[1], &[1], 5, &foreign, &[&foreign]),
            "unknown holder",
        );
        reject(
            val(&basic, lam, &[1], &[1], 5, t0, &[t0, t0]),
            "duplicate holder",
        );
        // Quiesced exactness at [2]..=[2] and mandatory predecessor at [0]..=[2].
        reject(val(&basic, lam, &[2], &[2], 4, t0, &[t0, t1]), "4 units of");
        reject(val(&basic, lam, &[2], &[2], 5, t0, &[t0]), EPOCH_ERR);
        reject(val(&basic, lam, &[0], &[2], 5, t1, &[t1]), EPOCH_ERR);
        assert_eq!(val(&basic, lam, &[0], &[2], 5, t0, &[t0]), Ok(()));
        assert_eq!(val(&basic, lam, &[0], &[2], 5, t1, &[t0, t1]), Ok(()));
        assert_eq!(val(&basic, lam, &[2], &[2], 5, t0, &[t0, t1]), Ok(()));

        // Clear detaches whole subtrees without stripping individual leaf holders.
        let clear_leaf = one_w(
            make,
            vec![Step::Insert(lam, 0), Step::Insert(lam, 1), Step::Clear],
            false,
        );
        let (cl0, cl1) = (
            &clear_leaf.writers[0].tenants[0],
            &clear_leaf.writers[0].tenants[1],
        );
        reject(val(&clear_leaf, lam, &[2], &[3], 5, cl0, &[cl0]), EPOCH_ERR);
        reject(val(&clear_leaf, lam, &[2], &[3], 5, cl1, &[cl1]), EPOCH_ERR);
        assert_eq!(
            val(&clear_leaf, lam, &[2], &[3], 5, cl0, &[cl0, cl1]),
            Ok(())
        );
        assert_eq!(val(&clear_leaf, lam, &[2], &[3], 0, &empty, &[]), Ok(()));

        // Miss-tenant checks on both trees.
        let miss = one_w(make, vec![Step::Insert(lam, 0), Step::Clear], false);
        let (mt0, mt1) = (&miss.writers[0].tenants[0], &miss.writers[0].tenants[1]);
        if matches!(miss.tree, TreeKind::Text(_)) {
            reject(val(&miss, m, &[1], &[1], 0, &empty, &[]), "StringTree miss");
            reject(val(&miss, m, &[1], &[1], 0, mt1, &[]), "StringTree miss");
            assert_eq!(val(&miss, m, &[1], &[1], 0, mt0, &[]), Ok(()));
            assert_eq!(val(&miss, m, &[1], &[2], 0, &empty, &[]), Ok(()));
            let miss_scope = one_w(
                make,
                vec![
                    Step::Insert(lam, 0),
                    Step::Insert(lam, 1),
                    Step::Remove(0),
                    Step::Remove(1),
                ],
                false,
            );
            let (ms0, ms1) = (
                &miss_scope.writers[0].tenants[0],
                &miss_scope.writers[0].tenants[1],
            );
            reject(
                val(&miss_scope, lam, &[1], &[4], 0, ms0, &[]),
                "StringTree miss",
            );
            assert_eq!(val(&miss_scope, lam, &[1], &[4], 0, ms1, &[]), Ok(()));
            assert_eq!(val(&miss_scope, lam, &[1], &[4], 0, &empty, &[]), Ok(()));
        } else {
            reject(
                val(&miss, m, &[1], &[1], 0, mt0, &[]),
                "TokenTree zero-length miss",
            );
            assert_eq!(val(&miss, m, &[1], &[1], 0, &empty, &[]), Ok(()));
        }

        // Happens-before window reachability (`seen_before`) and `always_mask`.
        let hb = two_w(
            make,
            vec![Step::Insert(abcdefgh, 0)],
            vec![Step::Insert(abcq, 0)],
            &[],
            &[1],
            true,
        );
        let (hb_w0, hb_w1) = (&hb.writers[0].tenants[0], &hb.writers[1].tenants[0]);
        reject(
            val(&hb, abcdefxy, &[0, 1], &[1, 1], 3, hb_w1, &[hb_w1]),
            "3 units of",
        );
        assert_eq!(
            val(&hb, abcdefxy, &[0, 1], &[1, 1], 6, hb_w0, &[hb_w0]),
            Ok(())
        );
        let always = two_w(
            make,
            vec![Step::Insert(abcq, 0), Step::Insert(alpha, 1)],
            vec![Step::Insert(alpha, 0)],
            &[],
            &[],
            false,
        );
        let (al_w0_t0, al_w1_t0) = (&always.writers[0].tenants[0], &always.writers[1].tenants[0]);
        let al_err = if matches!(always.tree, TreeKind::Text(_)) {
            EPOCH_ERR
        } else {
            "always-present holder missing"
        };
        reject(
            val(&always, phi, &[1, 1], &[2, 1], 3, al_w1_t0, &[al_w1_t0]),
            al_err,
        );
        assert_eq!(
            val(
                &always,
                phi,
                &[1, 1],
                &[2, 1],
                3,
                al_w1_t0,
                &[al_w0_t0, al_w1_t0]
            ),
            Ok(())
        );

        // TokenTree stale-suffix waiver requires two distinct keys capable of splitting the edge;
        // a single repeated key (`abcq` for T0 then T1) still rejects T1 alone on both trees.
        let single_key = one_w(
            make,
            vec![Step::Clear, Step::Insert(abcq, 0), Step::Insert(abcq, 1)],
            false,
        );
        let (sk0, sk1) = (
            &single_key.writers[0].tenants[0],
            &single_key.writers[0].tenants[1],
        );
        reject(val(&single_key, phi, &[1], &[3], 3, sk1, &[sk1]), EPOCH_ERR);
        assert_eq!(val(&single_key, phi, &[1], &[3], 3, sk0, &[sk0]), Ok(()));
        assert_eq!(
            val(&single_key, phi, &[1], &[3], 3, sk1, &[sk0, sk1]),
            Ok(())
        );

        // TokenTree stale-suffix partial matches may omit a splitter on strictly extended edges.
        let stale_a = two_w(
            make,
            vec![Step::Insert(abcq, 0), Step::Insert(alpha, 1)],
            vec![Step::Insert(alpha, 0)],
            &[],
            &[],
            false,
        );
        let (sa_a, sa_c) = (
            &stale_a.writers[1].tenants[0],
            &stale_a.writers[0].tenants[1],
        );
        let sa_res = val(&stale_a, phi, &[0, 1], &[2, 1], 3, sa_a, &[sa_a, sa_c]);
        if matches!(stale_a.tree, TreeKind::Token(_)) {
            assert_eq!(sa_res, Ok(()));
        } else {
            reject(sa_res, EPOCH_ERR);
        }
        let stale_b = two_w(
            make,
            vec![Step::Insert(abcdefghijkl, 0)],
            vec![Step::Insert(abcdefgh, 0), Step::Insert(abcdefghijkl, 1)],
            &[],
            &[],
            false,
        );
        let (sb_a, sb_c) = (
            &stale_b.writers[0].tenants[0],
            &stale_b.writers[1].tenants[1],
        );
        let sb_res = val(&stale_b, abcdefxy, &[1, 0], &[1, 2], 6, sb_a, &[sb_a, sb_c]);
        if matches!(stale_b.tree, TreeKind::Token(_)) {
            assert_eq!(sb_res, Ok(()));
        } else {
            reject(sb_res, EPOCH_ERR);
        }

        // Non-coexisting holders across separate coordinates.
        let disjoint = two_w(
            make,
            vec![Step::Insert(lam, 0), Step::Remove(0)],
            vec![Step::Insert(lam, 0)],
            &[],
            &[2],
            false,
        );
        let (dj_a, dj_b) = (
            &disjoint.writers[0].tenants[0],
            &disjoint.writers[1].tenants[0],
        );
        reject(
            val(&disjoint, lam, &[0, 0], &[2, 1], 5, dj_a, &[dj_a, dj_b]),
            EPOCH_ERR,
        );
        reject(
            val(&disjoint, lam, &[0, 0], &[2, 1], 5, dj_b, &[dj_a, dj_b]),
            EPOCH_ERR,
        );
        assert_eq!(
            val(&disjoint, lam, &[0, 0], &[2, 1], 5, dj_a, &[dj_a]),
            Ok(())
        );
        assert_eq!(
            val(&disjoint, lam, &[0, 0], &[2, 1], 5, dj_b, &[dj_b]),
            Ok(())
        );

        // Insert-only StringTree requires one coordinate covering both length and holders.
        let joint_pin = one_w(
            make,
            vec![
                Step::Insert(alpha, 0),
                Step::Insert(psi, 0),
                Step::Insert(lam, 1),
            ],
            false,
        );
        let (jt0, jt1) = (
            &joint_pin.writers[0].tenants[0],
            &joint_pin.writers[0].tenants[1],
        );
        if matches!(joint_pin.tree, TreeKind::Text(_)) {
            reject(
                val(&joint_pin, psi, &[1], &[3], 3, jt0, &[jt0, jt1]),
                EPOCH_ERR,
            );
        } else {
            assert_eq!(
                val(&joint_pin, psi, &[1], &[3], 3, jt0, &[jt0, jt1]),
                Ok(())
            );
        }
        assert_eq!(val(&joint_pin, psi, &[1], &[3], 3, jt0, &[jt0]), Ok(()));
        assert_eq!(val(&joint_pin, psi, &[1], &[3], 5, jt0, &[jt0]), Ok(()));

        // Destructive epochs reset attainable LCP lengths after a proven empty-tree boundary
        // while keeping allowances for reads spanning the purge.
        let dest_lcp = one_w(
            make,
            vec![
                Step::Insert(abz, 0),
                Step::Insert(alpha, 0),
                Step::Remove(0),
                Step::Insert(lam, 1),
                Step::Remove(1),
            ],
            false,
        );
        let (dl_t0, dl_t1) = (
            &dest_lcp.writers[0].tenants[0],
            &dest_lcp.writers[0].tenants[1],
        );
        reject(
            val(&dest_lcp, lam, &[4], &[5], 4, dl_t1, &[dl_t1]),
            EPOCH_ERR,
        );
        reject(
            val(&dest_lcp, lam, &[4], &[5], 3, dl_t1, &[dl_t1]),
            EPOCH_ERR,
        );
        assert_eq!(val(&dest_lcp, lam, &[2], &[5], 3, dl_t0, &[dl_t0]), Ok(()));
        assert_eq!(val(&dest_lcp, lam, &[4], &[5], 5, dl_t1, &[dl_t1]), Ok(()));
        assert_eq!(val(&dest_lcp, lam, &[4], &[5], 0, &empty, &[]), Ok(()));

        // Proven empty-tree boundary also resets `destructive` for subsequent insert-only windows
        // while reads spanning the purge still see a destructive transition.
        let post_empty = one_w(
            make,
            vec![
                Step::Clear,
                Step::Insert(beta, 0),
                Step::EvictIdle(u64::MAX),
                Step::MatchAndInsert(phi, 1),
                Step::MatchAndInsert(mu, 0),
            ],
            false,
        );
        let (pe_t0, pe_t1) = (
            &post_empty.writers[0].tenants[0],
            &post_empty.writers[0].tenants[1],
        );
        reject(
            val(&post_empty, phi, &[3], &[5], 3, pe_t1, &[pe_t1]),
            EPOCH_ERR,
        );
        let pe_miss = if matches!(post_empty.tree, TreeKind::Text(_)) {
            pe_t0
        } else {
            &empty
        };
        assert_eq!(val(&post_empty, phi, &[3], &[5], 0, pe_miss, &[]), Ok(()));
        assert_eq!(
            val(&post_empty, phi, &[3], &[5], 5, pe_t1, &[pe_t1]),
            Ok(())
        );
        assert_eq!(
            val(&post_empty, phi, &[2], &[5], 3, pe_t0, &[pe_t0]),
            Ok(())
        );

        // Same-Clear-epoch non-fabrication.
        let epoch = one_w(
            make,
            vec![Step::Insert(abcq, 0), Step::Clear, Step::Insert(lam, 1)],
            false,
        );
        let (et0, et1) = (&epoch.writers[0].tenants[0], &epoch.writers[0].tenants[1]);
        reject(val(&epoch, lam, &[1], &[3], 5, et0, &[et0]), EPOCH_ERR);
        reject(val(&epoch, lam, &[1], &[3], 3, et0, &[et0, et1]), EPOCH_ERR);
        reject(val(&epoch, lam, &[1], &[3], 3, et1, &[et1]), EPOCH_ERR);
        assert_eq!(val(&epoch, lam, &[1], &[3], 3, et0, &[et0]), Ok(()));
        assert_eq!(val(&epoch, lam, &[1], &[3], 0, &empty, &[]), Ok(()));
        assert_eq!(val(&epoch, lam, &[1], &[3], 5, et1, &[et1]), Ok(()));

        // Monotonic insert-only floors (length, per-tenant, zero-LCP step, root, and peer_progress).
        let imm = one_w(make, vec![Step::Insert(phi, 0)], true);
        let im_t0 = &imm.writers[0].tenants[0];
        let r1_floors = imm.floors(sigma);
        let r1_hit = (3, im_t0.clone(), vec![im_t0.clone()]);
        assert_eq!(
            imm.validate(phi, &[0], &[1], Floors::ZERO, &(0, empty.clone(), vec![])),
            Ok(())
        );
        imm.record_monotonic(sigma, &r1_hit);
        let r2_floors = imm.floors(phi);
        assert_eq!((r2_floors.len, r2_floors.by_writer), (3, [0, 0]));
        reject(
            imm.validate(phi, &[0], &[1], r2_floors, &(0, empty.clone(), vec![])),
            "monotonic regression",
        );
        assert_eq!(imm.validate(sigma, &[0], &[1], r1_floors, &r1_hit), Ok(()));

        let mono = one_w(make, vec![Step::Insert(phi, 0), Step::Insert(lam, 1)], true);
        let (mn0, mn1) = (&mono.writers[0].tenants[0], &mono.writers[0].tenants[1]);
        let pair_hit = (3, mn1.clone(), vec![mn1.clone(), mn0.clone()]);
        let drop_new = (3, mn0.clone(), vec![mn0.clone()]);
        assert_eq!(
            mono.validate(sigma, &[1], &[2], Floors::ZERO, &drop_new),
            Ok(())
        );
        mono.record_monotonic(sigma, &pair_hit);
        let m_floors = mono.floors(sigma);
        assert_eq!(m_floors.by_writer, [1, 0]);
        reject(
            mono.validate(sigma, &[1], &[2], m_floors, &drop_new),
            "monotonic holder regression",
        );
        assert_eq!(
            mono.validate(sigma, &[1], &[2], m_floors, &pair_hit),
            Ok(())
        );

        if matches!(make(), TreeKind::Text(_)) {
            let root_mono = two_w(
                make,
                vec![Step::Insert(abcq, 0)],
                vec![Step::Insert(mnop, 1)],
                &[],
                &[],
                true,
            );
            let rm_w1 = &root_mono.writers[1].tenants[1];
            let miss_empty = (0, empty.clone(), vec![]);
            assert_eq!(
                root_mono.validate(sigma, &[0, 0], &[1, 1], Floors::ZERO, &miss_empty),
                Ok(())
            );
            root_mono.record_monotonic(sigma, &(0, rm_w1.clone(), vec![]));
            let rm_floors = root_mono.floors(sigma);
            assert!(rm_floors.nonempty_root && rm_floors.len == 0 && rm_floors.by_writer == [0, 0]);
            reject(
                root_mono.validate(sigma, &[0, 0], &[1, 1], rm_floors, &miss_empty),
                "monotonic root regression",
            );
        }

        let zero_lcp = two_w(
            make,
            vec![Step::Insert(abz, 0)],
            vec![Step::Insert(abcq, 0), Step::Insert(m, 1)],
            &[],
            &[],
            true,
        );
        let (zl_w0, zl_w1_t0, zl_w1_t1) = (
            &zero_lcp.writers[0].tenants[0],
            &zero_lcp.writers[1].tenants[0],
            &zero_lcp.writers[1].tenants[1],
        );
        zero_lcp.record_monotonic(m, &(1, zl_w1_t1.clone(), vec![zl_w1_t1.clone()]));
        let zl_floors = zero_lcp.floors(abcq);
        assert_eq!(
            (zl_floors.len, zl_floors.by_tenant, zl_floors.by_writer),
            (0, [0; 4], [0, 2])
        );
        reject(
            zero_lcp.validate(
                abcq,
                &[0, 0],
                &[1, 2],
                zl_floors,
                &(2, zl_w0.clone(), vec![zl_w0.clone()]),
            ),
            "2 units of",
        );
        assert_eq!(
            zero_lcp.validate(
                abcq,
                &[0, 0],
                &[1, 2],
                zl_floors,
                &(4, zl_w1_t0.clone(), vec![zl_w1_t0.clone()])
            ),
            Ok(())
        );

        let peer = two_w(
            make,
            vec![Step::Insert(abcdefgh, 0)],
            vec![Step::Insert(abcq, 0)],
            &[],
            &[],
            true,
        );
        let (p_w0, p_w1) = (&peer.writers[0].tenants[0], &peer.writers[1].tenants[0]);
        peer.record_monotonic(abcdefgh, &(8, p_w0.clone(), vec![p_w0.clone()]));
        assert_eq!(peer.writers[0].done.load(SeqCst), 0);
        assert_eq!(peer.peer_progress(0), 1);
        peer.writers[1].seen_before[1].store(peer.peer_progress(0), SeqCst);
        reject(
            val(&peer, abcdefxy, &[0, 1], &[1, 1], 3, p_w1, &[p_w1]),
            "3 units of",
        );
        assert_eq!(
            val(&peer, abcdefxy, &[0, 1], &[1, 1], 6, p_w0, &[p_w0]),
            Ok(())
        );
    }
}

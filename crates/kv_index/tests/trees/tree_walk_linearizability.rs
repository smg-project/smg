//! Concurrent linearizability oracle for `StringTree` and `TokenTree` walks.
//! Each writer owns disjoint tenants so its script alone determines what they hold after each step.
//! Readers bracket hits between `[done_before, begun_after]` and check reachable combined states
//! under cross-writer happens-before order, input counts, holder sets, and `evict_idle` cutoffs.
//! Boundaries: (1) same-tenant `insert` beside `remove_tenant_all` is excluded (`StringTree`'s
//! `drop_count_at_zero` clears the count/bitset separately from `root.tenant_last_access_time`);
//! (2) 2-writer `StringTree` skips `evict_idle` (internal nodes attach at stamp 0 before the leaf)
//! and routes `Step::Evict` to `remove_tenant_all` (`evict_by_tenant` is single-pass).

use std::{
    collections::HashMap,
    sync::atomic::{AtomicBool, AtomicU16, AtomicUsize, Ordering::SeqCst},
    thread,
};

use kv_index::{StringTree, TenantId, TokenTree};

const ROUNDS: u64 = 48;
const STEPS: usize = 100;
const READERS: usize = 4;
const PAGE: usize = 16;

struct Rng(u64);

impl Rng {
    fn new(seed: u64) -> Self {
        Self(seed.max(1))
    }

    fn next(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0 = x;
        x.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }

    fn below(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }

    fn chance(&mut self, num: u64, den: u64) -> bool {
        self.next() % den < num
    }
}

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
    prompts_held: Vec<[u64; 2]>,
    epoch_prompts: Vec<u64>,
    inserted_prompt: Vec<Option<(usize, usize)>>,
    root_held: Vec<[bool; 2]>,
    clear_epoch: Vec<usize>,
    removed_mask: Vec<u8>,
    inserts: Vec<bool>,
    empty_residue: Vec<bool>,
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
    ) -> Self {
        assert!(prompts.len() <= u64::BITS as usize);
        let all_own_bits = (1u8 << (name * 2)) | (1u8 << (name * 2 + 1));
        let mut now: Held = vec![[0; 2]; prompts.len()];
        let mut prompts_now = [0u64; 2];
        let mut epoch_now = 0u64;
        let mut root_now = [false; 2];
        let mut clears = 0usize;
        let mut held = vec![now.clone()];
        let mut prompts_held = vec![prompts_now];
        let mut epoch_prompts = vec![epoch_now];
        let mut inserted_prompt = vec![None];
        let mut root_held = vec![root_now];
        let mut clear_epoch = vec![clears];
        let mut removed_mask = vec![0u8];
        let mut inserts = vec![false];
        let mut empty_residue = vec![false];
        for &step in &script {
            let mut removed = 0u8;
            let mut is_insert = false;
            let mut ins_info = None;
            let mut residue = *empty_residue.last().unwrap_or(&false);
            match step {
                Step::Insert(p, w) | Step::MatchAndInsert(p, w) => {
                    is_insert = true;
                    ins_info = Some((p, w));
                    root_now[w] = true;
                    prompts_now[w] |= 1u64 << p;
                    epoch_now |= 1u64 << p;
                    for (probe, row) in prompts.iter().zip(&mut now) {
                        let pairs = probe.text.chars().zip(prompts[p].text.chars());
                        row[w] = row[w].max(pairs.take_while(|(a, b)| a == b).count());
                    }
                }
                Step::EvictIdle(cutoff) if cutoff == live_cutoff => {}
                Step::Remove(w) => {
                    removed = 1u8 << (name * 2 + w);
                    residue = true;
                    root_now[w] = false;
                    prompts_now[w] = 0;
                    for row in &mut now {
                        row[w] = 0;
                    }
                }
                Step::Evict(w) => {
                    removed = 1u8 << (name * 2 + w);
                    residue = true;
                    if multi_writer {
                        root_now[w] = false;
                    }
                    prompts_now[w] = 0;
                    for row in &mut now {
                        row[w] = 0;
                    }
                }
                Step::EvictAll => {
                    removed = all_own_bits;
                    prompts_now = [0; 2];
                    now.fill([0; 2]);
                }
                Step::EvictIdle(_) => {
                    removed = all_own_bits;
                    residue = false;
                    epoch_now = 0;
                    prompts_now = [0; 2];
                    now.fill([0; 2]);
                }
                Step::Clear => {
                    residue = false;
                    clears += 1;
                    epoch_now = 0;
                    root_now = [false; 2];
                    prompts_now = [0; 2];
                    now.fill([0; 2]);
                }
            }
            held.push(now.clone());
            prompts_held.push(prompts_now);
            epoch_prompts.push(epoch_now);
            inserted_prompt.push(ins_info);
            root_held.push(root_now);
            clear_epoch.push(clears);
            removed_mask.push(removed);
            inserts.push(is_insert);
            empty_residue.push(residue);
        }
        let seen_before = (0..=script.len()).map(|_| AtomicUsize::new(0)).collect();
        Self {
            tenants: [0, 1].map(|own| TenantId::from(format!("w{name}:t{own}"))),
            script,
            held,
            prompts_held,
            epoch_prompts,
            inserted_prompt,
            root_held,
            clear_epoch,
            removed_mask,
            inserts,
            empty_residue,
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
        Self::from_script(name, script, live_cutoff, prompts, multi_writer)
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
}

impl Floors {
    const ZERO: Self = Self {
        len: 0,
        by_tenant: [0; 4],
        by_writer: [0; 2],
    };
}

struct StateSnap {
    coords: [usize; 2],
    clear_epoch: usize,
    best: usize,
    mask: u8,
    allowed: u8,
    overlap_mask: u8,
    covers: bool,
    len_ok: bool,
    can_drop_longer: bool,
    insert_over_residue: bool,
    inflight_removed: u8,
    branch_prompts: u64,
    overlap_prompts: u64,
    prompts_held: [u64; 4],
    prompts_allowed: [u64; 4],
}

struct Run {
    tree: TreeKind,
    prompts: Vec<Prompt>,
    lcp: Vec<Vec<usize>>,
    prefix_ids: Vec<Vec<usize>>,
    writers: Vec<Writer>,
    monotonic: bool,
    min_seen: Vec<AtomicUsize>,
    min_seen_by_tenant: Vec<[AtomicUsize; 4]>,
    min_step: Vec<AtomicUsize>,
    seen_masks: Vec<AtomicU16>,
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
            prompts.len() <= u64::BITS as usize,
            "prompts exceed u64 bitmask"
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
        let mut prefix_map: HashMap<String, usize> = HashMap::new();
        let prefix_ids: Vec<Vec<usize>> = prompts
            .iter()
            .map(|prompt| {
                let mut ids = vec![0usize];
                let mut prefix = String::new();
                for ch in prompt.text.chars() {
                    prefix.push(ch);
                    let next_id = prefix_map.len() + 1;
                    let id = *prefix_map.entry(prefix.clone()).or_insert(next_id);
                    ids.push(id);
                }
                ids
            })
            .collect();
        let seen_masks = (0..=prefix_map.len()).map(|_| AtomicU16::new(0)).collect();
        let min_seen = (0..prompts.len()).map(|_| AtomicUsize::new(0)).collect();
        let min_seen_by_tenant = (0..prompts.len())
            .map(|_| std::array::from_fn(|_| AtomicUsize::new(0)))
            .collect();
        let min_step = (0..writers.len()).map(|_| AtomicUsize::new(0)).collect();
        Self {
            tree,
            prompts,
            lcp,
            prefix_ids,
            writers,
            monotonic,
            min_seen,
            min_seen_by_tenant,
            min_step,
            seen_masks,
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
        }
    }

    fn record_monotonic(&self, p: usize, answer: &Answer) {
        let (len, matched) = (answer.0, &answer.2);
        if !self.monotonic || len == 0 || len > self.prompts[p].chars {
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
        if mask != 0 {
            if let Some(&pid) = self.prefix_ids[p].get(len) {
                self.seen_masks[pid].fetch_or(1u16 << mask, SeqCst);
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
            if last == first {
                thread::yield_now();
            } else {
                self.beside.fetch_add(1, SeqCst);
            }
        }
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
                if let Some(&pid) = self.prefix_ids[p].get(len) {
                    let mut seen = self.seen_masks[pid].load(SeqCst);
                    let mut common = returned_mask;
                    while seen != 0 {
                        let prev = seen.trailing_zeros() as u8;
                        seen &= seen - 1;
                        if matches!(self.tree, TreeKind::Text(_)) {
                            if (prev & !returned_mask) != 0 && (returned_mask & !prev) != 0 {
                                return Err(format!(
                                    "incomparable StringTree holder masks on {prompt:?} at {len} units: {prev:#b} vs {returned_mask:#b}"
                                ));
                            }
                        } else {
                            common &= prev;
                        }
                    }
                    if !matches!(self.tree, TreeKind::Text(_)) && common == 0 {
                        return Err(format!(
                            "empty TokenTree holder intersection on {prompt:?} at {len} units with {returned_mask:#b}"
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
        let mut p_eq_mask = 0u64;
        if len > 0 {
            for (q, &shared) in self.lcp[p].iter().enumerate() {
                if shared == len {
                    p_eq_mask |= 1u64 << q;
                }
            }
        }

        let mut shortest = usize::MAX;
        let mut longest = 0usize;
        let mut any_state_ok = false;
        let mut always_mask = (1u8 << (self.writers.len() * 2)) - 1;
        let mut root_allowed = 0u8;
        let mut empty_root_reachable = false;
        let mut reachable = 0usize;
        let is_token = matches!(self.tree, TreeKind::Token(_));
        let mut token_snaps: Vec<StateSnap> = Vec::new();

        let mut visit = |coords: &[usize]| {
            reachable += 1;
            let mut best = 0usize;
            let mut mask = 0u8;
            let mut above_mask = 0u8;
            let mut state_root_mask = 0u8;
            let mut clear_epoch = 0usize;
            let mut any_residue = false;
            let mut state_branch_prompts = 0u64;
            let mut prompts_held = [0u64; 4];
            for (w, &s) in coords.iter().enumerate() {
                let row = self.writers[w].held[s][p];
                best = best.max(row[0]).max(row[1]);
                if row[0] >= len {
                    mask |= 1u8 << (w * 2);
                }
                if row[1] >= len {
                    mask |= 1u8 << (w * 2 + 1);
                }
                if row[0] > len {
                    above_mask |= 1u8 << (w * 2);
                }
                if row[1] > len {
                    above_mask |= 1u8 << (w * 2 + 1);
                }
                let root_row = self.writers[w].root_held[s];
                if root_row[0] {
                    state_root_mask |= 1u8 << (w * 2);
                }
                if root_row[1] {
                    state_root_mask |= 1u8 << (w * 2 + 1);
                }
                clear_epoch += self.writers[w].clear_epoch[s];
                any_residue |= self.writers[w].empty_residue[s];
                state_branch_prompts |= self.writers[w].epoch_prompts[s];
                if is_token {
                    prompts_held[w * 2] = self.writers[w].prompts_held[s][0];
                    prompts_held[w * 2 + 1] = self.writers[w].prompts_held[s][1];
                }
            }
            root_allowed |= state_root_mask;
            empty_root_reachable |= state_root_mask == 0;
            // Both trees attach an inserting tenant to existing shared inner nodes before linking
            // the leaf (`StringTree::insert_from` occupied full-match, `TokenTree::insert_from_inner` full-match).
            let mut allowed = mask;
            let mut prompts_allowed = prompts_held;
            let mut overlap_mask = mask;
            let mut overlap_prompts = prompts_held.iter().fold(0u64, |acc, &m| acc | m);
            let mut has_inflight_insert = false;
            let mut state_inflight_removed = 0u8;
            for (w, &s) in coords.iter().enumerate() {
                if s < last[w] {
                    let seen_req = if self.writers.len() == 1 {
                        0
                    } else {
                        self.writers[w].seen_before[s + 1].load(SeqCst)
                    };
                    let peer_ok = self.writers.len() == 1 || coords[1 - w] >= seen_req;
                    if peer_ok {
                        state_inflight_removed |= self.writers[w].removed_mask[s + 1];
                        if self.writers[w].inserts[s + 1] {
                            has_inflight_insert = true;
                            let next_row = self.writers[w].held[s + 1][p];
                            let mut next_mask = 0u8;
                            if next_row[0] >= len {
                                next_mask |= 1u8 << (w * 2);
                            }
                            if next_row[1] >= len {
                                next_mask |= 1u8 << (w * 2 + 1);
                            }
                            allowed |= next_mask;
                            let next_root = self.writers[w].root_held[s + 1];
                            if next_root[0] {
                                root_allowed |= 1u8 << (w * 2);
                            }
                            if next_root[1] {
                                root_allowed |= 1u8 << (w * 2 + 1);
                            }
                            state_branch_prompts |= self.writers[w].epoch_prompts[s + 1];
                            if is_token {
                                let (p0, p1) = (
                                    self.writers[w].prompts_held[s + 1][0],
                                    self.writers[w].prompts_held[s + 1][1],
                                );
                                prompts_allowed[w * 2] |= p0;
                                prompts_allowed[w * 2 + 1] |= p1;
                                // Only a 2-writer insert started strictly before the peer's latest
                                // step completed (`seen_before < coords[1 - w]`) can overlap a
                                // peer removal and keep the node alive through state `coords`.
                                if self.writers.len() == 2 && coords[1 - w] > seen_req {
                                    overlap_mask |= next_mask;
                                    overlap_prompts |= p0 | p1;
                                }
                            }
                        }
                    }
                }
            }
            shortest = shortest.min(best);
            longest = longest.max(best);
            always_mask &= mask;
            let state_insert_over_residue = any_residue && has_inflight_insert;
            let can_drop_longer = (above_mask & !state_inflight_removed) == 0;
            let len_ok = best == len
                || (best > len && can_drop_longer)
                || (best < len && state_insert_over_residue);
            let covers = (returned_mask & !allowed) == 0;
            let complete = len == 0 || ((mask & !state_inflight_removed) & !returned_mask) == 0;
            let boundary_ok = len == 0 || (state_branch_prompts & p_eq_mask) != 0;
            any_state_ok |= covers && complete && boundary_ok && len_ok;
            if is_token && len > 0 {
                token_snaps.push(StateSnap {
                    coords: [coords[0], coords.get(1).copied().unwrap_or(0)],
                    clear_epoch,
                    best,
                    mask,
                    allowed,
                    overlap_mask,
                    covers,
                    len_ok,
                    can_drop_longer,
                    insert_over_residue: state_insert_over_residue,
                    inflight_removed: state_inflight_removed,
                    branch_prompts: state_branch_prompts,
                    overlap_prompts,
                    prompts_held,
                    prompts_allowed,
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

        if len == 0 && matches!(self.tree, TreeKind::Text(_)) {
            if tenant.as_ref() == "empty" {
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
        if !is_token {
            if !any_state_ok {
                return Err(format!(
                    "no single reachable StringTree state matched length {len} and holders {matched:?} for {prompt:?}, steps {eff_first:?}..={last:?}"
                ));
            }
        } else if !(any_state_ok
            || self.token_ordered_pair_ok(len, p_eq_mask, returned_mask, &token_snaps))
        {
            // `TokenTree::match_prefix_once` reads `matched_tenants` after a `children.get` miss
            // and drops `child_tokens` on partial match without a parent recheck across splits.
            return Err(format!(
                "no same-epoch ordered TokenTree pair covered {len} units / {matched:?} of {prompt:?}, steps {eff_first:?}..={last:?}"
            ));
        }
        if len > 0 && (always_mask & !returned_mask) != 0 {
            return Err(format!(
                "always-present holder missing from {matched:?} (always_mask={always_mask:#b}, returned={returned_mask:#b}) at {len} units of {prompt:?}"
            ));
        }
        Ok(())
    }

    fn has_exact_node(&self, mask: u64, len: usize) -> bool {
        let mut m1 = mask;
        while m1 != 0 {
            let q1 = m1.trailing_zeros() as usize;
            m1 &= m1 - 1;
            if self.prompts[q1].chars == len {
                return true;
            }
            let mut m2 = m1;
            while m2 != 0 {
                let q2 = m2.trailing_zeros() as usize;
                m2 &= m2 - 1;
                if self.lcp[q1][q2] == len {
                    return true;
                }
            }
        }
        false
    }

    fn survives_path(
        snaps: &[StateSnap],
        ai: usize,
        bi: usize,
        ok: impl Fn(&StateSnap) -> bool,
    ) -> bool {
        let (a, b) = (&snaps[ai].coords, &snaps[bi].coords);
        if a == b {
            return true;
        }
        let (w, h) = (b[0] - a[0] + 1, b[1] - a[1] + 1);
        let mut reach = vec![false; w * h];
        reach[0] = true;
        for c in &snaps[(ai + 1)..=bi] {
            let (cx, cy) = (c.coords[0], c.coords[1]);
            if cx < a[0] || cx > b[0] || cy < a[1] || cy > b[1] || !ok(c) {
                continue;
            }
            let (dx, dy) = (cx - a[0], cy - a[1]);
            if (dx > 0 && reach[(dx - 1) * h + dy]) || (dy > 0 && reach[dx * h + (dy - 1)]) {
                reach[dx * h + dy] = true;
            }
        }
        reach[w * h - 1]
    }

    fn token_ordered_pair_ok(
        &self,
        len: usize,
        p_eq_mask: u64,
        returned_mask: u8,
        snaps: &[StateSnap],
    ) -> bool {
        for (ai, a) in snaps.iter().enumerate() {
            if !a.len_ok {
                continue;
            }
            let committed_eq = a.prompts_held.iter().fold(0u64, |acc, &m| acc | m) & p_eq_mask;
            let exact_committed = self.has_exact_node(committed_eq, len);
            let relaxed_a = a.insert_over_residue || (a.best > len && a.can_drop_longer);
            let uncommitted_ret = returned_mask & !a.mask;
            for (bi, b) in snaps.iter().enumerate().skip(ai) {
                if !b.covers
                    || (b.branch_prompts & p_eq_mask) == 0
                    || a.clear_epoch != b.clear_epoch
                    || a.coords[0] > b.coords[0]
                    || a.coords[1] > b.coords[1]
                {
                    continue;
                }
                let mut rem_ab = b.inflight_removed;
                for (w, writer) in self.writers.iter().enumerate() {
                    for &rem in writer.removed_mask[..=b.coords[w]]
                        .iter()
                        .skip(a.coords[w] + 1)
                    {
                        rem_ab |= rem;
                    }
                }
                if ((a.mask & !rem_ab) & !returned_mask) != 0 {
                    continue;
                }
                let overlap = (returned_mask & a.allowed) | (a.allowed & rem_ab);
                if overlap == 0 {
                    continue;
                }
                let mut avail_eq = committed_eq;
                for (slot, &held) in a.prompts_allowed.iter().enumerate() {
                    if (overlap & (1u8 << slot)) != 0 {
                        avail_eq |= held & p_eq_mask;
                    }
                }
                let exact_avail = exact_committed || self.has_exact_node(avail_eq, len);
                let old_prompts = if committed_eq != 0 {
                    committed_eq
                } else {
                    avail_eq
                };
                let missed = (b.mask & !b.inflight_removed) & !returned_mask;
                // Shape 1: `FullMatch` on exact depth-`len` node then delayed `matched_tenants`.
                if (relaxed_a || exact_avail)
                    && missed == 0
                    && Self::survives_path(snaps, ai, bi, |c| c.overlap_mask != 0)
                {
                    return true;
                }
                // Shape 2: `PartialMatch` edge `[d_0, d_1]` truncated in place by `split_child`.
                if exact_committed {
                    continue;
                }
                let mut om = old_prompts;
                while om != 0 {
                    let q1 = om.trailing_zeros() as usize;
                    om &= om - 1;
                    let mut upper_a = self.prompts[q1].chars;
                    let mut cm = committed_eq;
                    while cm != 0 {
                        let qc = cm.trailing_zeros() as usize;
                        cm &= cm - 1;
                        let shared = self.lcp[q1][qc];
                        if shared > len {
                            upper_a = upper_a.min(shared);
                        }
                    }
                    let mut upper = upper_a;
                    for (slot, &held) in b.prompts_allowed.iter().enumerate() {
                        if (uncommitted_ret & (1u8 << slot)) == 0 {
                            continue;
                        }
                        let mut nm = held & p_eq_mask;
                        let mut best_q2 = 0usize;
                        while nm != 0 {
                            let q2 = nm.trailing_zeros() as usize;
                            nm &= nm - 1;
                            best_q2 = best_q2.max(self.lcp[q1][q2]);
                        }
                        upper = upper.min(best_q2);
                    }
                    if upper <= len {
                        continue;
                    }
                    let mut lower_miss = len;
                    for (slot, &held) in b.prompts_held.iter().enumerate() {
                        if (missed & (1u8 << slot)) == 0 {
                            continue;
                        }
                        let mut mm = held;
                        while mm != 0 {
                            let q3 = mm.trailing_zeros() as usize;
                            mm &= mm - 1;
                            lower_miss = lower_miss.max(self.lcp[q1][q3]);
                        }
                    }
                    if upper <= lower_miss {
                        continue;
                    }
                    let mut surv_mask = 0u64;
                    for (q, &shared) in self.lcp[q1].iter().enumerate() {
                        if shared > lower_miss {
                            surv_mask |= 1u64 << q;
                        }
                    }
                    if !Self::survives_path(snaps, ai, bi, |c| (c.overlap_prompts & surv_mask) != 0)
                    {
                        continue;
                    }
                    if relaxed_a || upper == upper_a {
                        return true;
                    }
                    let mut sm = avail_eq;
                    while sm != 0 {
                        let qs = sm.trailing_zeros() as usize;
                        sm &= sm - 1;
                        let shared = self.lcp[q1][qs];
                        if lower_miss < shared && shared <= upper {
                            return true;
                        }
                    }
                }
            }
        }
        false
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
            assert_eq!(failed, 0, "a writer's hit failed linearizability");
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
            let after_hit = quiet.leaf_stamp(&probes[4], &newest).unwrap_or(exact);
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

#[test]
fn string_tree_hits_beside_two_inserting_writers_are_linearizable() {
    hits_beside(|| TreeKind::Text(StringTree::new()), 2, Workload::Inserts);
}

#[test]
fn token_tree_hits_beside_two_inserting_writers_are_linearizable() {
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

#[path = "tree_walk_linearizability_pins.rs"]
mod pins;

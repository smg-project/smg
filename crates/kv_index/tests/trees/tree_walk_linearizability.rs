//! Concurrent linearizability oracle for `StringTree` and `TokenTree` walks.
//! Each writer owns disjoint tenants so its script alone determines what they hold after each step.
//! Readers bracket hits between `[done_before, begun_after]` and check reachable combined states
//! under cross-writer happens-before order, input counts, holder sets, and `evict_idle` cutoffs.
//! Boundaries: (1) same-tenant `insert` beside `remove_tenant_all` is excluded (`StringTree`'s
//! `drop_count_at_zero` clears the count/bitset separately from `root.tenant_last_access_time`);
//! (2) 2-writer `StringTree` skips `evict_idle` (internal nodes attach at stamp 0 before the leaf)
//! and routes `Step::Evict` to `remove_tenant_all` (`evict_by_tenant` is single-pass).

use std::{
    sync::atomic::{AtomicBool, AtomicUsize, Ordering::SeqCst},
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
    root_held: Vec<[bool; 2]>,
    clear_epoch: Vec<usize>,
    removes_nodes: Vec<bool>,
    inserts: Vec<bool>,
    empty_residue: Vec<bool>,
    /// Peer's `done` step observed before step `s - 1` started (0 for `s == 0` or 1 writer).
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
        let mut now: Held = vec![[0; 2]; prompts.len()];
        let mut prompts_now = [0u64; 2];
        let mut root_now = [false; 2];
        let mut clears = 0usize;
        let mut held = vec![now.clone()];
        let mut prompts_held = vec![prompts_now];
        let mut root_held = vec![root_now];
        let mut clear_epoch = vec![clears];
        let mut removes_nodes = vec![false];
        let mut inserts = vec![false];
        let mut empty_residue = vec![false];
        for &step in &script {
            let mut is_remove = false;
            let mut is_insert = false;
            let mut residue = *empty_residue.last().unwrap_or(&false);
            match step {
                Step::Insert(p, w) | Step::MatchAndInsert(p, w) => {
                    is_insert = true;
                    root_now[w] = true;
                    prompts_now[w] |= 1u64 << p;
                    for (probe, row) in prompts.iter().zip(&mut now) {
                        let pairs = probe.text.chars().zip(prompts[p].text.chars());
                        row[w] = row[w].max(pairs.take_while(|(a, b)| a == b).count());
                    }
                }
                Step::EvictIdle(cutoff) if cutoff == live_cutoff => {}
                Step::Remove(w) => {
                    is_remove = true;
                    residue = true;
                    root_now[w] = false;
                    prompts_now[w] = 0;
                    for row in &mut now {
                        row[w] = 0;
                    }
                }
                Step::Evict(w) => {
                    is_remove = true;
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
                    is_remove = true;
                    prompts_now = [0; 2];
                    now.fill([0; 2]);
                }
                Step::EvictIdle(_) => {
                    is_remove = true;
                    residue = false;
                    prompts_now = [0; 2];
                    now.fill([0; 2]);
                }
                Step::Clear => {
                    residue = false;
                    clears += 1;
                    root_now = [false; 2];
                    prompts_now = [0; 2];
                    now.fill([0; 2]);
                }
            }
            held.push(now.clone());
            prompts_held.push(prompts_now);
            root_held.push(root_now);
            clear_epoch.push(clears);
            removes_nodes.push(is_remove);
            inserts.push(is_insert);
            empty_residue.push(residue);
        }
        let seen_before = (0..=script.len()).map(|_| AtomicUsize::new(0)).collect();
        Self {
            tenants: [0, 1].map(|own| TenantId::from(format!("w{name}:t{own}"))),
            script,
            held,
            prompts_held,
            root_held,
            clear_epoch,
            removes_nodes,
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

struct StateSnap {
    coords: [usize; 2],
    clear_epoch: usize,
    best: usize,
    mask: u8,
    allowed: u8,
    covers: bool,
    complete: bool,
    prompts_held: [u64; 4],
    prompts_allowed: [u64; 4],
}

struct Run {
    tree: TreeKind,
    prompts: Vec<Prompt>,
    lcp: Vec<Vec<usize>>,
    writers: Vec<Writer>,
    monotonic: bool,
    min_seen: Vec<AtomicUsize>,
    min_seen_by_tenant: Vec<[AtomicUsize; 4]>,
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
        let min_seen = (0..prompts.len()).map(|_| AtomicUsize::new(0)).collect();
        let min_seen_by_tenant = (0..prompts.len())
            .map(|_| std::array::from_fn(|_| AtomicUsize::new(0)))
            .collect();
        Self {
            tree,
            prompts,
            lcp,
            writers,
            monotonic,
            min_seen,
            min_seen_by_tenant,
            beside: AtomicUsize::new(0),
            over: AtomicBool::new(false),
        }
    }

    fn floors(&self, p: usize) -> (usize, [usize; 4]) {
        if !self.monotonic {
            return (0, [0; 4]);
        }
        let floor = self.min_seen[p].load(SeqCst);
        let by_tenant = std::array::from_fn(|slot| self.min_seen_by_tenant[p][slot].load(SeqCst));
        (floor, by_tenant)
    }

    fn record_monotonic(&self, p: usize, answer: &Answer) {
        let (len, matched) = (answer.0, &answer.2);
        if !self.monotonic || len == 0 {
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
                    let (floor, tenant_floors) = self.floors(p);
                    let first = self.steps(|w| &w.done);
                    let mut callback_hit: Option<(Answer, Vec<usize>)> = None;
                    let returned = self.tree.match_and_insert(&self.prompts[p], |matched| {
                        assert!(callback_hit.is_none(), "select called more than once");
                        let last = self.steps(|w| &w.begun);
                        callback_hit = Some((matched, last));
                        if multi_writer {
                            let peer_done = self.writers[1 - me].done.load(SeqCst);
                            writer.seen_before[k + 1].store(peer_done, SeqCst);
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
                        self.check(p, &first, &last, floor, tenant_floors, &returned);
                        self.record_monotonic(p, &returned);
                    }
                }
                _ => {
                    if multi_writer {
                        let peer_done = self.writers[1 - me].done.load(SeqCst);
                        writer.seen_before[k + 1].store(peer_done, SeqCst);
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
            let (floor, tenant_floors) = self.floors(p);
            let first = self.steps(|w| &w.done);
            let insert_for = rng.chance(1, 2).then_some(None);
            let unaligned = rng.chance(1, 4);
            let answer = self.tree.hit(&self.prompts[p], insert_for, unaligned);
            let last = self.steps(|w| &w.begun);
            self.check(p, &first, &last, floor, tenant_floors, &answer);
            self.record_monotonic(p, &answer);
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
        floor: usize,
        tenant_floors: [usize; 4],
        answer: &Answer,
    ) -> Result<(), String> {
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

        let step_removes = self
            .writers
            .iter()
            .zip(first)
            .zip(last)
            .any(|((w, &f), &l)| (f + 1..=l).any(|s| w.removes_nodes[s]));

        let mut shortest = usize::MAX;
        let mut longest = 0usize;
        let mut coupled_exact = false;
        let mut any_covers = len == 0;
        let mut always_mask = (1u8 << (self.writers.len() * 2)) - 1;
        let mut root_allowed = 0u8;
        let mut empty_root_reachable = false;
        let mut insert_over_residue = false;
        let mut reachable = 0usize;
        let is_token = matches!(self.tree, TreeKind::Token(_));
        let mut token_snaps: Vec<StateSnap> = Vec::new();

        let mut visit = |coords: &[usize]| {
            reachable += 1;
            let mut best = 0usize;
            let mut mask = 0u8;
            let mut state_root_mask = 0u8;
            let mut clear_epoch = 0usize;
            let mut any_residue = false;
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
                let root_row = self.writers[w].root_held[s];
                if root_row[0] {
                    state_root_mask |= 1u8 << (w * 2);
                }
                if root_row[1] {
                    state_root_mask |= 1u8 << (w * 2 + 1);
                }
                clear_epoch += self.writers[w].clear_epoch[s];
                any_residue |= self.writers[w].empty_residue[s];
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
            for (w, &s) in coords.iter().enumerate() {
                if s < last[w] && self.writers[w].inserts[s + 1] {
                    let peer_ok = self.writers.len() == 1
                        || coords[1 - w] >= self.writers[w].seen_before[s + 1].load(SeqCst);
                    if peer_ok {
                        let next_row = self.writers[w].held[s + 1][p];
                        if next_row[0] >= len {
                            allowed |= 1u8 << (w * 2);
                        }
                        if next_row[1] >= len {
                            allowed |= 1u8 << (w * 2 + 1);
                        }
                        let next_root = self.writers[w].root_held[s + 1];
                        if next_root[0] {
                            root_allowed |= 1u8 << (w * 2);
                        }
                        if next_root[1] {
                            root_allowed |= 1u8 << (w * 2 + 1);
                        }
                        if is_token {
                            prompts_allowed[w * 2] |= self.writers[w].prompts_held[s + 1][0];
                            prompts_allowed[w * 2 + 1] |= self.writers[w].prompts_held[s + 1][1];
                        }
                    }
                }
            }
            shortest = shortest.min(best);
            longest = longest.max(best);
            always_mask &= mask;
            let covers = (returned_mask & !allowed) == 0;
            let complete = len == 0 || step_removes || (mask & !returned_mask) == 0;
            coupled_exact |= best == len && covers && complete;
            any_covers |= covers && complete && (step_removes || best <= len);
            if is_token && len > 0 {
                token_snaps.push(StateSnap {
                    coords: [coords[0], coords.get(1).copied().unwrap_or(0)],
                    clear_epoch,
                    best,
                    mask,
                    allowed,
                    covers,
                    complete,
                    prompts_held,
                    prompts_allowed,
                });
            }
            if any_residue {
                for (w, &s) in coords.iter().enumerate() {
                    if s < last[w] && self.writers[w].inserts[s + 1] {
                        insert_over_residue = true;
                    }
                }
            }
        };

        if self.writers.len() == 1 {
            for s0 in first[0]..=last[0] {
                visit(&[s0]);
            }
        } else {
            let (w0, w1) = (&self.writers[0], &self.writers[1]);
            for (o0, seen0) in w0.seen_before[first[0]..=last[0]].iter().enumerate() {
                let s0 = first[0] + o0;
                let req1 = seen0.load(SeqCst);
                for (o1, seen1) in w1.seen_before[first[1]..=last[1]].iter().enumerate() {
                    let s1 = first[1] + o1;
                    if s1 >= req1 && s0 >= seen1.load(SeqCst) {
                        visit(&[s0, s1]);
                    }
                }
            }
        }

        if reachable == 0 {
            return Err(format!(
                "no reachable combined state for {prompt:?} in {first:?}..={last:?}"
            ));
        }

        if len == 0 && matches!(self.tree, TreeKind::Text(_)) {
            if tenant.as_ref() == "empty" {
                if !empty_root_reachable {
                    return Err(format!(
                        "StringTree miss for {prompt:?} returned \"empty\" while root stayed non-empty in {first:?}..={last:?}"
                    ));
                }
            } else {
                let allowed_root = self
                    .holder_bit(tenant)
                    .is_some_and(|bit| (root_allowed & bit) != 0);
                if !allowed_root {
                    return Err(format!(
                        "StringTree miss for {prompt:?} named {tenant} absent from root in {first:?}..={last:?}"
                    ));
                }
            }
        }

        let between = step_removes || insert_over_residue;

        if !(shortest <= len && len <= longest) {
            return Err(format!(
                "{len} units of {prompt:?}: reachable {shortest}..={longest}, steps {first:?}..={last:?}"
            ));
        }
        if between {
            let ok = any_covers
                || (is_token
                    && self.token_ordered_pair_ok(
                        p,
                        len,
                        returned_mask,
                        step_removes,
                        true,
                        &token_snaps,
                    ));
            if !ok {
                return Err(format!(
                    "no reachable state covered {matched:?} at {len} units of {prompt:?}, steps {first:?}..={last:?}"
                ));
            }
        } else if !is_token {
            if !coupled_exact {
                return Err(format!(
                    "no single reachable StringTree state matched both length {len} and holders {matched:?} for {prompt:?}, steps {first:?}..={last:?}"
                ));
            }
        } else if !(coupled_exact
            || self.token_ordered_pair_ok(p, len, returned_mask, step_removes, false, &token_snaps))
        {
            // `TokenTree::match_prefix_once` reads `matched_tenants` after a `children.get` miss
            // and drops `child_tokens` on partial match without a parent recheck across splits.
            return Err(format!(
                "no same-epoch ordered TokenTree pair covered {len} units / {matched:?} of {prompt:?}, steps {first:?}..={last:?}"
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

    fn token_ordered_pair_ok(
        &self,
        p: usize,
        len: usize,
        returned_mask: u8,
        step_removes: bool,
        between: bool,
        snaps: &[StateSnap],
    ) -> bool {
        let mut p_eq_mask = 0u64;
        for (q, &shared) in self.lcp[p].iter().enumerate() {
            if shared == len {
                p_eq_mask |= 1u64 << q;
            }
        }
        for a in snaps {
            let a_len_ok = if between {
                step_removes || a.best <= len
            } else {
                a.best == len
            };
            if !a.complete || (returned_mask & a.allowed) == 0 || !a_len_ok {
                continue;
            }
            let committed_eq = a.prompts_held.iter().fold(0u64, |acc, &m| acc | m) & p_eq_mask;
            let overlap = returned_mask & a.allowed;
            let mut avail_eq = committed_eq;
            for (slot, &held) in a.prompts_allowed.iter().enumerate() {
                if (overlap & (1u8 << slot)) != 0 {
                    avail_eq |= held & p_eq_mask;
                }
            }
            let exact_committed = self.has_exact_node(committed_eq, len);
            let exact_avail = exact_committed || self.has_exact_node(avail_eq, len);
            let old_prompts = if committed_eq != 0 {
                committed_eq
            } else {
                avail_eq
            };
            let uncommitted_ret = returned_mask & !a.mask;
            for b in snaps {
                if !b.covers
                    || a.clear_epoch != b.clear_epoch
                    || a.coords[0] > b.coords[0]
                    || a.coords[1] > b.coords[1]
                {
                    continue;
                }
                if step_removes {
                    return true;
                }
                // Shape 1: `FullMatch` on exact depth-`len` node then delayed `matched_tenants`.
                if (between || exact_avail) && (b.mask & !returned_mask) == 0 {
                    return true;
                }
                // Shape 2: `PartialMatch` edge `[d_0, d_1]` truncated in place by `split_child`.
                if exact_committed {
                    continue;
                }
                let missed = b.mask & !returned_mask;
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
                    if between || upper == upper_a {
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

    fn check(
        &self,
        p: usize,
        first: &[usize],
        last: &[usize],
        floor: usize,
        tenant_floors: [usize; 4],
        answer: &Answer,
    ) {
        if let Err(err) = self.validate(p, first, last, floor, tenant_floors, answer) {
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
                let (floor, tenant_floors) = run.floors(p);
                let answer = run.tree.hit(&run.prompts[p], insert_for, false);
                run.check(p, &ends, &ends, floor, tenant_floors, &answer);
                run.record_monotonic(p, &answer);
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
            let (len, _, matched) = tree.hit(&probes[0], insert_for, false);
            assert_eq!(len, 6, "idle tail of {:?} must be evicted", probes[0].text);
            assert!(matched.contains(&fresh));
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

#[test]
fn oracle_rejects_unreachable_states_post_clear_middles_and_disjoint_holders() {
    let ps = prompts();
    let idx = |name: &str| {
        let i = ps.iter().position(|p| p.text == name).unwrap_or(0);
        assert_eq!(ps[i].text, name);
        i
    };
    let (phi, lam, alpha, eta) = (idx("abcφz"), idx("abcλz"), idx("abcαz"), idx("abcηz"));
    let (abcq, abcdefgh, xy, m) = (idx("abcq"), idx("abcdefgh"), idx("abcdefxy"), idx("m"));
    let empty_id = TenantId::from("empty");
    let v0 = |r: &Run, p, f: &[usize], l: &[usize], n, t: &TenantId, hs: &[&TenantId]| {
        r.validate(
            p,
            f,
            l,
            0,
            [0; 4],
            &(n, t.clone(), hs.iter().map(|h| (*h).clone()).collect()),
        )
    };

    let w0 = Writer::from_script(0, vec![Step::MatchAndInsert(phi, 0)], 1, &ps, true);
    let w1 = Writer::from_script(1, vec![Step::Insert(lam, 0)], 1, &ps, true);
    w1.seen_before[1].store(1, SeqCst);
    let hb_run = Run::new(
        TreeKind::Text(StringTree::new()),
        prompts(),
        vec![w0, w1],
        true,
    );
    let (w0_t0, w1_t0) = (&hb_run.writers[0].tenants[0], &hb_run.writers[1].tenants[0]);
    assert!(
        v0(&hb_run, phi, &[0, 0], &[1, 1], 3, w1_t0, &[w1_t0]).is_err(),
        "length 3 must be rejected once writer 0 finished length 5 before writer 1 started"
    );
    hb_run.writers[1].seen_before[1].store(0, SeqCst);
    assert!(
        v0(&hb_run, phi, &[0, 0], &[1, 1], 3, w1_t0, &[w1_t0]).is_ok(),
        "length 3 is reachable when writer 1 could precede writer 0"
    );
    assert!(v0(&hb_run, phi, &[0, 0], &[1, 0], 5, w0_t0, &[w0_t0]).is_ok());
    assert!(
        hb_run
            .validate(
                phi,
                &[0, 0],
                &[1, 0],
                5,
                [0; 4],
                &(0, empty_id.clone(), vec![])
            )
            .is_err(),
        "insert-only backward 5 -> 0 read sequence must be rejected"
    );
    hb_run.record_monotonic(phi, &(5, w0_t0.clone(), vec![w0_t0.clone()]));
    let (floor, tenant_floors) = hb_run.floors(abcdefgh);
    assert_eq!((floor, tenant_floors[0]), (3, 3));
    assert!(
        hb_run
            .validate(
                abcdefgh,
                &[0, 0],
                &[1, 0],
                floor,
                tenant_floors,
                &(0, empty_id.clone(), vec![])
            )
            .is_err(),
        "shared-prefix floor 3 from abcφz must reject length 0 on abcdefgh"
    );
    assert!(hb_run
        .validate(
            abcdefgh,
            &[0, 0],
            &[1, 0],
            floor,
            tenant_floors,
            &(3, w0_t0.clone(), vec![w0_t0.clone()])
        )
        .is_ok());

    hb_run.writers[1].seen_before[1].store(1, SeqCst);
    assert!(
        v0(&hb_run, lam, &[1, 0], &[1, 1], 3, w0_t0, &[w0_t0, w1_t0]).is_ok(),
        "mid-insert attach of w1:t0 on shared prefix abc is valid while w1 step 1 is in-flight"
    );
    for make_tree in [
        || TreeKind::Text(StringTree::new()),
        || TreeKind::Token(TokenTree::new()),
    ] {
        let w0_two = Writer::from_script(
            0,
            vec![Step::Insert(abcq, 0), Step::Insert(lam, 1)],
            1,
            &ps,
            true,
        );
        let w1_late = Writer::from_script(1, vec![Step::Insert(lam, 0)], 1, &ps, true);
        w1_late.seen_before[1].store(2, SeqCst);
        let late_run = Run::new(make_tree(), prompts(), vec![w0_two, w1_late], true);
        let (lw0_t0, lw1_t0) = (
            &late_run.writers[0].tenants[0],
            &late_run.writers[1].tenants[0],
        );
        assert!(
            v0(&late_run, lam, &[1, 0], &[2, 1], 3, lw0_t0, &[lw0_t0, lw1_t0]).is_err(),
            "decoupled length 3 + w1:t0 must be rejected when w1 began only after w0 reached length 5"
        );
    }

    let f0 = Writer::from_script(0, vec![Step::MatchAndInsert(alpha, 0)], 1, &ps, true);
    let f1 = Writer::from_script(1, vec![Step::MatchAndInsert(abcdefgh, 1)], 1, &ps, true);
    let fused_run = Run::new(
        TreeKind::Text(StringTree::new()),
        prompts(),
        vec![f0, f1],
        true,
    );
    let (f0_t0, f1_t1) = (
        &fused_run.writers[0].tenants[0],
        &fused_run.writers[1].tenants[1],
    );
    let last0 = fused_run.steps(|w| &w.begun);
    fused_run.writers[0].begun.store(1, SeqCst);
    let last1 = fused_run.steps(|w| &w.begun);
    fused_run.writers[1].begun.store(1, SeqCst);
    assert!(
        v0(&fused_run, alpha, &[0, 0], &last0, 3, f1_t1, &[f1_t1]).is_err(),
        "first fused writer to enter select sees peer begun=0 and cannot observe peer insert"
    );
    assert!(
        v0(&fused_run, abcdefgh, &[0, 0], &last1, 3, f0_t0, &[f0_t0]).is_ok(),
        "second fused writer may observe first writer after first published begun=1"
    );

    for make_tree in [
        || TreeKind::Text(StringTree::new()),
        || TreeKind::Token(TokenTree::new()),
    ] {
        let seq_writer = Writer::from_script(
            0,
            vec![Step::MatchAndInsert(phi, 1), Step::Insert(phi, 0)],
            1,
            &ps,
            false,
        );
        let seq_run = Run::new(make_tree(), prompts(), vec![seq_writer], true);
        let (st0, st1) = (
            &seq_run.writers[0].tenants[0],
            &seq_run.writers[0].tenants[1],
        );
        assert!(
            v0(&seq_run, phi, &[0], &[2], 5, st0, &[st0]).is_err(),
            "insert-only hit naming later holder t0 without already-committed t1 must be rejected"
        );
        assert!(v0(&seq_run, phi, &[0], &[2], 5, st0, &[st1, st0]).is_ok());
    }

    let clear_writer = Writer::from_script(
        0,
        vec![
            Step::Insert(xy, 0),
            Step::Remove(0),
            Step::Clear,
            Step::MatchAndInsert(xy, 1),
        ],
        1,
        &ps,
        false,
    );
    let clear_run = Run::new(
        TreeKind::Text(StringTree::new()),
        prompts(),
        vec![clear_writer],
        false,
    );
    let t1 = &clear_run.writers[0].tenants[1];
    assert!(
        v0(&clear_run, xy, &[3], &[4], 4, t1, &[t1]).is_err(),
        "post-Clear single-leaf insert must reject intermediate length 4"
    );
    assert!(v0(&clear_run, xy, &[3], &[4], 8, t1, &[t1]).is_ok());

    for make_tree in [
        || TreeKind::Text(StringTree::new()),
        || TreeKind::Token(TokenTree::new()),
    ] {
        let dw = Writer::from_script(
            0,
            vec![Step::Insert(abcq, 0), Step::Clear, Step::Insert(lam, 1)],
            1,
            &ps,
            false,
        );
        let dr = Run::new(make_tree(), prompts(), vec![dw], false);
        let dec_t1 = &dr.writers[0].tenants[1];
        assert!(
            v0(&dr, lam, &[1], &[3], 3, dec_t1, &[dec_t1]).is_err(),
            "pre-Clear length 3 must never pair with post-Clear length-5 holder"
        );
        let jw = Writer::from_script(
            0,
            vec![Step::Insert(eta, 0), Step::Clear, Step::Insert(eta, 1)],
            1,
            &ps,
            false,
        );
        let jr = Run::new(make_tree(), prompts(), vec![jw], false);
        let (dt0, dt1) = (&jr.writers[0].tenants[0], &jr.writers[0].tenants[1]);
        assert!(
            v0(&jr, eta, &[1], &[3], 5, dt0, &[dt0, dt1]).is_err(),
            "holders from opposite sides of Clear must never validate together"
        );
        assert!(
            v0(&jr, eta, &[1], &[1], 5, dt1, &[dt0]).is_err(),
            "named tenant missing from matched_tenants must be rejected"
        );
        assert!(
            v0(&jr, eta, &[1], &[1], 5, dt0, &[dt0, dt0]).is_err(),
            "duplicate holders in matched_tenants must be rejected"
        );
    }

    let empty_run = Run::new(
        TreeKind::Text(StringTree::new()),
        prompts(),
        vec![Writer::from_script(
            0,
            vec![Step::Insert(eta, 0)],
            1,
            &ps,
            false,
        )],
        false,
    );
    let (dt0, dt1) = (
        &empty_run.writers[0].tenants[0],
        &empty_run.writers[0].tenants[1],
    );
    assert!(
        v0(&empty_run, eta, &[0], &[0], 0, dt0, &[]).is_err(),
        "StringTree miss on empty root must reject uninserted tenant"
    );
    assert!(v0(&empty_run, eta, &[0], &[0], 0, &empty_id, &[]).is_ok());

    let root_run = Run::new(
        TreeKind::Text(StringTree::new()),
        prompts(),
        vec![Writer::from_script(
            0,
            vec![Step::Insert(m, 0)],
            1,
            &ps,
            false,
        )],
        false,
    );
    assert!(
        v0(&root_run, eta, &[1], &[1], 0, dt0, &[]).is_ok(),
        "StringTree miss may name a tenant present on root from an unrelated prompt"
    );
    assert!(
        v0(&root_run, eta, &[1], &[1], 0, dt1, &[]).is_err(),
        "StringTree miss must reject a tenant absent from root"
    );
    assert!(
        v0(&root_run, eta, &[1], &[1], 0, &empty_id, &[]).is_err(),
        "StringTree miss must reject \"empty\" when root cannot be empty"
    );
    assert!(v0(&root_run, eta, &[0], &[1], 0, &empty_id, &[]).is_ok());

    let token_writer = Writer::from_script(0, vec![Step::Insert(eta, 0)], 1, &ps, false);
    let token_run = Run::new(
        TreeKind::Token(TokenTree::new()),
        ps,
        vec![token_writer],
        true,
    );
    assert!(
        v0(&token_run, eta, &[0], &[0], 0, dt0, &[]).is_err(),
        "TokenTree miss with non-empty tenant must be rejected"
    );
    assert!(v0(&token_run, eta, &[0], &[0], 0, &empty_id, &[]).is_ok());
}

#[test]
fn oracle_pins_token_split_monotonic_holders_and_clear_completeness() {
    let ps = prompts();
    let idx = |name: &str| {
        let i = ps.iter().position(|p| p.text == name).unwrap_or(0);
        assert_eq!(ps[i].text, name);
        i
    };
    let (abcq, abcdefgh, abcdefghijkl) = (idx("abcq"), idx("abcdefgh"), idx("abcdefghijkl"));
    let (abcdq, abcdefxy) = (idx("abcdq"), idx("abcdefxy"));
    let (alpha, sigma, lam, m) = (idx("abcαz"), idx("abcσz"), idx("abcλz"), idx("m"));
    let empty = TenantId::from("empty");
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
                0,
                [0; 4],
                &(len, t.clone(), hs.iter().map(|h| (*h).clone()).collect()),
            )
        };
    let one_w = |make: fn() -> TreeKind, script, mono| {
        let w = Writer::from_script(0, script, 1, &ps, false);
        Run::new(make(), prompts(), vec![w], mono)
    };
    let two_w = |make: fn() -> TreeKind, s0, s1, seen0: &[usize], seen1: &[usize], mono| {
        let w0 = Writer::from_script(0, s0, 1, &ps, true);
        let w1 = Writer::from_script(1, s1, 1, &ps, true);
        for (i, &v) in seen0.iter().enumerate() {
            w0.seen_before[i + 1].store(v, SeqCst);
        }
        for (i, &v) in seen1.iter().enumerate() {
            w1.seen_before[i + 1].store(v, SeqCst);
        }
        Run::new(make(), prompts(), vec![w0, w1], mono)
    };

    // TokenTree concurrent split partial-match (`LKMBs`): `[0, 1]..=[2, 1]` accepts
    // `(3, w1:t0, [w1:t0, w0:t1])`, while `[1, 1]..=[1, 1]` rejects omitting `w0:t0`.
    let split = two_w(
        both_trees[1],
        vec![Step::Insert(abcdefgh, 0), Step::Insert(abcdefghijkl, 1)],
        vec![Step::Insert(abcdefghijkl, 0)],
        &[1, 1],
        &[],
        true,
    );
    let (sw0_t1, sw1_t0) = (&split.writers[0].tenants[1], &split.writers[1].tenants[0]);
    assert!(
        val(&split, abcq, &[0, 1], &[2, 1], 3, sw1_t0, &[sw1_t0, sw0_t1]).is_ok(),
        "TokenTree concurrent split partial-match must allow [w1:t0, w0:t1] over [0, 1]..=[2, 1]"
    );
    assert!(
        val(&split, abcq, &[1, 1], &[1, 1], 3, sw1_t0, &[sw1_t0]).is_err(),
        "TokenTree must reject omitting committed holder w0:t0 at [1, 1]..=[1, 1]"
    );

    // Per-tenant monotonic lower bounds (`LKJjn`): `(3, [t1, t0]) -> (3, [t1])` fails on both trees.
    for make in both_trees {
        let mono = two_w(
            make,
            vec![Step::Insert(abcq, 1), Step::Insert(abcdefgh, 0)],
            vec![Step::Insert(m, 0)],
            &[],
            &[],
            true,
        );
        let (mt0, mt1) = (&mono.writers[0].tenants[0], &mono.writers[0].tenants[1]);
        let first_hit = (3, mt1.clone(), vec![mt1.clone(), mt0.clone()]);
        assert!(mono
            .validate(sigma, &[1, 0], &[2, 0], 0, [0; 4], &first_hit)
            .is_ok());
        mono.record_monotonic(sigma, &first_hit);
        let (m_floor, m_tfloors) = mono.floors(sigma);
        assert_eq!((m_floor, m_tfloors), (3, [3, 3, 0, 0]));
        assert!(
            mono.validate(
                sigma,
                &[1, 0],
                &[2, 0],
                m_floor,
                m_tfloors,
                &(3, mt1.clone(), vec![mt1.clone()])
            )
            .is_err(),
            "monotonic insert-only read dropping previously observed holder t0 must fail"
        );
        assert!(mono
            .validate(sigma, &[1, 0], &[2, 0], m_floor, m_tfloors, &first_hit)
            .is_ok());
    }

    // Cross-Clear decoupling, insert-over-residue completeness & `best <= len`, Clear-only window,
    // and `TokenTree` Shape 1 (`FullMatch`) vs Shape 2 (`PartialMatch`) distinction pins.
    for make in both_trees {
        let cc = one_w(
            make,
            vec![
                Step::Insert(abcq, 0),
                Step::Clear,
                Step::Insert(lam, 0),
                Step::Insert(lam, 1),
            ],
            false,
        );
        let (t0, t1) = (&cc.writers[0].tenants[0], &cc.writers[0].tenants[1]);
        assert!(
            val(&cc, lam, &[1], &[4], 3, t1, &[t0, t1]).is_err(),
            "pre-Clear length 3 must not pair with post-Clear holder set [t0, t1]"
        );

        let res = one_w(
            make,
            vec![
                Step::Insert(abcq, 0),
                Step::Remove(0),
                Step::Insert(lam, 0),
                Step::Insert(lam, 1),
            ],
            false,
        );
        let (rt0, rt1) = (&res.writers[0].tenants[0], &res.writers[0].tenants[1]);
        assert!(
            val(&res, lam, &[2], &[4], 5, rt1, &[rt1]).is_err(),
            "insert-over-residue window without removal must reject omitting committed holder t0"
        );
        assert!(val(&res, lam, &[2], &[4], 5, rt1, &[rt0, rt1]).is_ok());
        if matches!(res.tree, TreeKind::Text(_)) {
            assert!(
                val(&res, lam, &[2], &[4], 3, rt0, &[rt0, rt1]).is_err(),
                "StringTree insert-over-residue must not accept length 3 via a best=5 state"
            );
        }

        // CE1A: 1-writer 3-step split has no depth-3 `FullMatch` node before `lam` is linked.
        let ce1a = one_w(
            make,
            vec![
                Step::Insert(abcq, 0),
                Step::Insert(lam, 0),
                Step::Insert(lam, 1),
            ],
            true,
        );
        let (t0, t1) = (&ce1a.writers[0].tenants[0], &ce1a.writers[0].tenants[1]);
        assert!(
            val(&ce1a, lam, &[1], &[3], 3, t0, &[t0, t1]).is_err(),
            "CE1A: no depth-3 FullMatch node existed at step 1 before lam was linked"
        );

        // CE1B: 2-writer same-tenant `late_run`.
        let ce1b = two_w(
            make,
            vec![Step::Insert(abcq, 0), Step::Insert(lam, 0)],
            vec![Step::Insert(lam, 0)],
            &[],
            &[2],
            true,
        );
        let (w0_t0, w1_t0) = (&ce1b.writers[0].tenants[0], &ce1b.writers[1].tenants[0]);
        assert!(
            val(&ce1b, lam, &[1, 0], &[2, 1], 3, w0_t0, &[w0_t0, w1_t0]).is_err(),
            "CE1B: w1 started after w0 linked lam; depth-3 [w0:t0, w1:t0] is unreachable"
        );

        // CE2: in-flight `lam` at step 2 must not leak into `old_prompts` for `PartialMatch`.
        let ce2 = two_w(
            make,
            vec![
                Step::Insert(abcq, 0),
                Step::Insert(lam, 0),
                Step::Insert(alpha, 1),
            ],
            vec![Step::Insert(lam, 0)],
            &[],
            &[3],
            true,
        );
        let (w0_t0, w1_t0) = (&ce2.writers[0].tenants[0], &ce2.writers[1].tenants[0]);
        assert!(
            val(&ce2, lam, &[1, 0], &[3, 1], 3, w0_t0, &[w0_t0, w1_t0]).is_err(),
            "CE2: in-flight lam must not qualify as PartialMatch old_prompts at len 3"
        );

        // CE3: pre-existing depth-3 `FullMatch` node (`abcdefgh` + `abcq`) must not use `PartialMatch`.
        let ce3 = two_w(
            make,
            vec![
                Step::Insert(abcdefgh, 0),
                Step::Insert(abcq, 0),
                Step::Insert(lam, 1),
            ],
            vec![Step::Insert(abcdefgh, 0)],
            &[],
            &[3],
            true,
        );
        let (w0_t0, w1_t0) = (&ce3.writers[0].tenants[0], &ce3.writers[1].tenants[0]);
        assert!(
            val(&ce3, lam, &[2, 0], &[3, 1], 3, w0_t0, &[w0_t0, w1_t0]).is_err(),
            "CE3: existing depth-3 FullMatch node cannot omit w0:t1 via PartialMatch branch"
        );

        // CE4 & CE4E: unreturned slots' in-flight prompts must not create `exact_avail` in Shape 1.
        let ce4 = two_w(
            make,
            vec![Step::Insert(abcq, 0), Step::Insert(alpha, 1)],
            vec![Step::Insert(lam, 0), Step::Insert(lam, 1)],
            &[],
            &[1, 1],
            true,
        );
        let (w0_t0, w1_t0, w1_t1) = (
            &ce4.writers[0].tenants[0],
            &ce4.writers[1].tenants[0],
            &ce4.writers[1].tenants[1],
        );
        assert!(
            val(
                &ce4,
                lam,
                &[1, 0],
                &[2, 2],
                3,
                w0_t0,
                &[w0_t0, w1_t0, w1_t1]
            )
            .is_err(),
            "CE4"
        );
        let ce4e = two_w(
            make,
            vec![
                Step::Insert(abcq, 0),
                Step::Insert(lam, 0),
                Step::Insert(lam, 1),
            ],
            vec![Step::Insert(alpha, 1)],
            &[],
            &[],
            true,
        );
        let (w0_t0, w0_t1) = (&ce4e.writers[0].tenants[0], &ce4e.writers[0].tenants[1]);
        assert!(
            val(&ce4e, lam, &[1, 0], &[3, 1], 3, w0_t0, &[w0_t0, w0_t1]).is_err(),
            "CE4E"
        );

        // CE5: unsplit leaf cannot omit committed `w0:t1` via Shape 2 (`lower_miss == upper`).
        let ce5 = two_w(
            make,
            vec![Step::Insert(abcdefgh, 0), Step::Insert(abcdefgh, 1)],
            vec![Step::Insert(abcdefgh, 0)],
            &[],
            &[2],
            true,
        );
        let (w0_t0, w1_t0) = (&ce5.writers[0].tenants[0], &ce5.writers[1].tenants[0]);
        assert!(
            val(&ce5, abcq, &[1, 0], &[2, 1], 3, w0_t0, &[w0_t0, w1_t0]).is_err(),
            "CE5"
        );

        // CE6: splitter `abcdq` (`lcp=4 < d_1=8`) never attaches `t1` to `N("abcdefgh")`.
        let ce6 = one_w(
            make,
            vec![
                Step::Insert(abcdefgh, 0),
                Step::Insert(lam, 0),
                Step::Insert(abcdq, 1),
            ],
            true,
        );
        let (t0, t1) = (&ce6.writers[0].tenants[0], &ce6.writers[0].tenants[1]);
        assert!(val(&ce6, lam, &[1], &[3], 3, t0, &[t0, t1]).is_err(), "CE6");

        // CE7: in-flight `w0:t0` (`a.allowed & !a.mask`) must satisfy `d_1` check too.
        let ce7 = two_w(
            make,
            vec![Step::Insert(lam, 1), Step::Insert(abcq, 0)],
            vec![Step::Insert(abcdefgh, 1), Step::Insert(lam, 0)],
            &[],
            &[0, 2],
            true,
        );
        let (w0_t0, w0_t1, w1_t0) = (
            &ce7.writers[0].tenants[0],
            &ce7.writers[0].tenants[1],
            &ce7.writers[1].tenants[0],
        );
        assert!(
            val(
                &ce7,
                abcdefxy,
                &[0, 0],
                &[2, 2],
                3,
                w0_t1,
                &[w0_t0, w0_t1, w1_t0]
            )
            .is_err(),
            "CE7"
        );

        // Internal-node `PartialMatch` split (`d_1 = 6`, `lower_miss = 4 < upper = 6 == upper_a`).
        let pm = two_w(
            make,
            vec![Step::Insert(abcdq, 0), Step::Insert(abcdefxy, 1)],
            vec![Step::Insert(abcdefgh, 0), Step::Insert(abcdefxy, 0)],
            &[2, 2],
            &[],
            true,
        );
        let (w0_t1, w1_t0) = (&pm.writers[0].tenants[1], &pm.writers[1].tenants[0]);
        let pm_res = val(&pm, abcq, &[0, 2], &[2, 2], 3, w1_t0, &[w1_t0, w0_t1]);
        if matches!(pm.tree, TreeKind::Token(_)) {
            assert!(
                pm_res.is_ok(),
                "TokenTree internal-node PartialMatch split must pass: {pm_res:?}"
            );
        } else {
            assert!(
                pm_res.is_err(),
                "StringTree must reject decoupled internal-node split"
            );
        }

        // Genuine 4-step `FullMatch` delayed read: exact depth-3 node exists at step 2 (`abcq` + `alpha`).
        let fm = one_w(
            make,
            vec![
                Step::Insert(abcq, 0),
                Step::Insert(alpha, 0),
                Step::Insert(lam, 0),
                Step::Insert(lam, 1),
            ],
            true,
        );
        let (t0, t1) = (&fm.writers[0].tenants[0], &fm.writers[0].tenants[1]);
        let fm_res = val(&fm, lam, &[2], &[4], 3, t0, &[t0, t1]);
        if matches!(fm.tree, TreeKind::Token(_)) {
            assert!(
                fm_res.is_ok(),
                "TokenTree genuine 4-step FullMatch delayed read must pass: {fm_res:?}"
            );
        } else {
            assert!(
                fm_res.is_err(),
                "StringTree must reject decoupled depth-3 FullMatch delayed read"
            );
        }

        // Clear-only window (`[3]..=[4]`, `!step_removes`): enforces holder completeness.
        let crun = one_w(
            make,
            vec![
                Step::Insert(abcq, 0),
                Step::Insert(abcq, 1),
                Step::Insert(m, 0),
                Step::Clear,
            ],
            false,
        );
        let (ct0, ct1) = (&crun.writers[0].tenants[0], &crun.writers[0].tenants[1]);
        assert!(
            val(&crun, lam, &[3], &[4], 3, ct0, &[ct0]).is_err(),
            "Clear-only window must reject omitting committed holder t1 on positive hit"
        );
        assert!(val(&crun, lam, &[3], &[4], 3, ct0, &[ct0, ct1]).is_ok());
        assert!(val(&crun, lam, &[3], &[4], 0, &empty, &[]).is_ok());
    }
}

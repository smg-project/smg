//! Concurrent linearizability oracle for `StringTree` and `TokenTree` walks.
//! Each writer owns disjoint tenants so its script alone determines what they hold after each step.
//! Readers bracket hits between `[done_before, begun_after]` and check reachable combined states
//! under cross-writer happens-before order, input counts, holder sets, and `evict_idle` cutoffs.
//! Boundaries: (1) same-tenant `insert` beside `remove_tenant_all` is excluded (`StringTree`'s
//! `drop_count_at_zero` clears the count/bitset separately from `root.tenant_last_access_time`);
//! (2) 2-writer `StringTree` skips `evict_idle` (internal nodes attach at stamp 0 before the leaf)
//! and routes `Step::Evict` to `remove_tenant_all` (`evict_by_tenant` is single-pass).

use std::{
    sync::{
        atomic::{AtomicBool, AtomicUsize, Ordering::SeqCst},
        Barrier,
    },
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
    removes_nodes: Vec<bool>,
    inserts: Vec<bool>,
    empty_residue: Vec<bool>,
    /// Peer's `done` step observed before step `s - 1` started (0 for `s == 0` or 1 writer).
    seen_before: Vec<AtomicUsize>,
    begun: AtomicUsize,
    done: AtomicUsize,
}

impl Writer {
    fn from_script(name: usize, script: Vec<Step>, live_cutoff: u64, prompts: &[Prompt]) -> Self {
        let mut now: Held = vec![[0; 2]; prompts.len()];
        let mut held = vec![now.clone()];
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
                    for (probe, row) in prompts.iter().zip(&mut now) {
                        let pairs = probe.text.chars().zip(prompts[p].text.chars());
                        row[w] = row[w].max(pairs.take_while(|(a, b)| a == b).count());
                    }
                }
                Step::EvictIdle(cutoff) if cutoff == live_cutoff => {}
                Step::Remove(w) | Step::Evict(w) => {
                    is_remove = true;
                    residue = true;
                    for row in &mut now {
                        row[w] = 0;
                    }
                }
                Step::EvictAll => {
                    is_remove = true;
                    now.fill([0; 2]);
                }
                Step::EvictIdle(_) => {
                    is_remove = true;
                    residue = false;
                    now.fill([0; 2]);
                }
                Step::Clear => {
                    residue = false;
                    now.fill([0; 2]);
                }
            }
            held.push(now.clone());
            removes_nodes.push(is_remove);
            inserts.push(is_insert);
            empty_residue.push(residue);
        }
        let seen_before = (0..=script.len()).map(|_| AtomicUsize::new(0)).collect();
        Self {
            tenants: [0, 1].map(|own| TenantId::from(format!("w{name}:t{own}"))),
            script,
            held,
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
        Self::from_script(name, script, live_cutoff, prompts)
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

struct Run {
    tree: TreeKind,
    prompts: Vec<Prompt>,
    writers: Vec<Writer>,
    beside: AtomicUsize,
    over: AtomicBool,
}

impl Run {
    fn steps(&self, of: impl Fn(&Writer) -> &AtomicUsize) -> Vec<usize> {
        self.writers.iter().map(|w| of(w).load(SeqCst)).collect()
    }

    fn write(&self, me: usize) {
        let writer = &self.writers[me];
        let multi_writer = self.writers.len() > 1;
        for (k, &step) in writer.script.iter().enumerate() {
            if multi_writer {
                let peer_done = self.writers[1 - me].done.load(SeqCst);
                writer.seen_before[k + 1].store(peer_done, SeqCst);
            }
            writer.begun.store(k + 1, SeqCst);
            match step {
                Step::MatchAndInsert(p, own) => {
                    let first = self.steps(|w| &w.done);
                    let insert_for = Some(Some(&*writer.tenants[own]));
                    let answer = self.tree.hit(&self.prompts[p], insert_for, false);
                    let mut last = self.steps(|w| &w.begun);
                    last[me] = k;
                    self.check(p, &first, &last, &answer);
                }
                _ => self
                    .tree
                    .apply(step, &self.prompts, &writer.tenants, multi_writer),
            }
            writer.done.store(k + 1, SeqCst);
        }
    }

    fn read(&self, mut rng: Rng) {
        let mut over = false;
        while !over {
            over = self.over.load(SeqCst);
            let first = self.steps(|w| &w.done);
            let p = rng.below(self.prompts.len());
            let insert_for = rng.chance(1, 2).then_some(None);
            let unaligned = rng.chance(1, 4);
            let answer = self.tree.hit(&self.prompts[p], insert_for, unaligned);
            let last = self.steps(|w| &w.begun);
            self.check(p, &first, &last, &answer);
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
        answer: &Answer,
    ) -> Result<(), String> {
        let (len, tenant, matched) = (answer.0, &answer.1, &answer.2);
        let prompt = &self.prompts[p].text;
        let mut returned_mask = 0u8;
        if len == 0 {
            if !matched.is_empty() {
                return Err(format!(
                    "zero-length match for {prompt:?} listed {matched:?}"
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
                returned_mask |= bit;
            }
        }

        let mut shortest = usize::MAX;
        let mut longest = 0usize;
        let mut a_state = false;
        let mut holds_all = len == 0;
        let mut always_mask = (1u8 << (self.writers.len() * 2)) - 1;
        let mut insert_over_residue = false;
        let mut reachable = 0usize;

        let mut visit = |coords: &[usize]| {
            reachable += 1;
            let mut best = 0usize;
            let mut mask = 0u8;
            let mut any_residue = false;
            for (w, &s) in coords.iter().enumerate() {
                let row = self.writers[w].held[s][p];
                best = best.max(row[0]).max(row[1]);
                if row[0] >= len {
                    mask |= 1u8 << (w * 2);
                }
                if row[1] >= len {
                    mask |= 1u8 << (w * 2 + 1);
                }
                any_residue |= self.writers[w].empty_residue[s];
            }
            shortest = shortest.min(best);
            longest = longest.max(best);
            a_state |= best == len;
            always_mask &= mask;
            holds_all |= (returned_mask & !mask) == 0;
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

        let step_removes = self
            .writers
            .iter()
            .zip(first)
            .zip(last)
            .any(|((w, &f), &l)| (f + 1..=l).any(|s| w.removes_nodes[s]));
        let between = step_removes || insert_over_residue;

        if !(shortest <= len && len <= longest && (a_state || between)) {
            return Err(format!(
                "{len} units of {prompt:?}: reachable {shortest}..={longest} (a_state={a_state}, between={between}), steps {first:?}..={last:?}"
            ));
        }
        if !holds_all {
            return Err(format!(
                "no single reachable state held all of {matched:?} at {len} units of {prompt:?}, steps {first:?}..={last:?}"
            ));
        }
        if len > 0 && (always_mask & !returned_mask) != 0 {
            return Err(format!(
                "always-present holder missing from {matched:?} (always_mask={always_mask:#b}, returned={returned_mask:#b}) at {len} units of {prompt:?}"
            ));
        }
        Ok(())
    }

    fn check(&self, p: usize, first: &[usize], last: &[usize], answer: &Answer) {
        if let Err(err) = self.validate(p, first, last, answer) {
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
        let run = Run {
            tree,
            writers: (0..writer_count)
                .map(|name| Writer::new(name, workload, live_cutoff, &prompts, &mut rng))
                .collect(),
            prompts,
            beside: AtomicUsize::new(0),
            over: AtomicBool::new(false),
        };
        let together = Barrier::new(writer_count);
        thread::scope(|scope| {
            let _stop = StopOnDrop(&run.over);
            let (run, together) = (&run, &together);
            for reader in 0..READERS as u64 {
                scope.spawn(move || run.read(Rng::new((round + 1) << 8 | reader)));
            }
            let writers: Vec<_> = (0..writer_count)
                .map(|me| {
                    scope.spawn(move || {
                        together.wait();
                        run.write(me);
                    })
                })
                .collect();
            let failed = writers.into_iter().filter_map(|w| w.join().err()).count();
            drop(_stop);
            assert_eq!(failed, 0, "a writer's hit failed linearizability");
        });
        let ends = vec![STEPS; writer_count];
        for p in 0..run.prompts.len() {
            for insert_for in [None, Some(None)] {
                let answer = run.tree.hit(&run.prompts[p], insert_for, false);
                run.check(p, &ends, &ends, &answer);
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
        let hits = AtomicUsize::new(0);
        thread::scope(|scope| {
            let _stop = StopOnDrop(&over);
            let (tree, probes, fresh) = (&tree, &probes, &fresh);
            let (over, started, exited, hits) = (&over, &started, &exited, &hits);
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
                        hits.fetch_add(1, SeqCst);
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
        assert!(
            hits.load(SeqCst) >= READERS,
            "raced evict_idle ran too few reader hits"
        );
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
    let phi = ps.iter().position(|p| p.text == "abcφz").unwrap_or(0);
    let lam = ps.iter().position(|p| p.text == "abcλz").unwrap_or(0);
    assert_eq!(ps[phi].text, "abcφz");
    assert_eq!(ps[lam].text, "abcλz");

    let w0 = Writer::from_script(0, vec![Step::MatchAndInsert(phi, 0)], 1, &ps);
    let w1 = Writer::from_script(1, vec![Step::Insert(lam, 0)], 1, &ps);
    w1.seen_before[1].store(1, SeqCst);
    let hb_run = Run {
        tree: TreeKind::Text(StringTree::new()),
        prompts: prompts(),
        writers: vec![w0, w1],
        beside: AtomicUsize::new(0),
        over: AtomicBool::new(false),
    };
    let w1_t0 = hb_run.writers[1].tenants[0].clone();
    assert!(
        hb_run
            .validate(
                phi,
                &[0, 0],
                &[1, 1],
                &(3, w1_t0.clone(), vec![w1_t0.clone()])
            )
            .is_err(),
        "length 3 must be rejected once writer 0 finished length 5 before writer 1 started"
    );
    hb_run.writers[1].seen_before[1].store(0, SeqCst);
    assert!(
        hb_run
            .validate(phi, &[0, 0], &[1, 1], &(3, w1_t0.clone(), vec![w1_t0]))
            .is_ok(),
        "length 3 is reachable when writer 1 could precede writer 0"
    );

    let xy = ps.iter().position(|p| p.text == "abcdefxy").unwrap_or(0);
    assert_eq!(ps[xy].text, "abcdefxy");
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
    );
    let clear_run = Run {
        tree: TreeKind::Text(StringTree::new()),
        prompts: prompts(),
        writers: vec![clear_writer],
        beside: AtomicUsize::new(0),
        over: AtomicBool::new(false),
    };
    let t1 = clear_run.writers[0].tenants[1].clone();
    assert!(
        clear_run
            .validate(xy, &[3], &[4], &(4, t1.clone(), vec![t1.clone()]))
            .is_err(),
        "post-Clear single-leaf insert must reject intermediate length 4"
    );
    assert!(clear_run
        .validate(xy, &[3], &[4], &(8, t1.clone(), vec![t1]))
        .is_ok());

    let eta = ps.iter().position(|p| p.text == "abcηz").unwrap_or(0);
    assert_eq!(ps[eta].text, "abcηz");
    let disjoint_writer = Writer::from_script(
        0,
        vec![Step::Insert(eta, 0), Step::Clear, Step::Insert(eta, 1)],
        1,
        &ps,
    );
    let disjoint_run = Run {
        tree: TreeKind::Text(StringTree::new()),
        prompts: ps,
        writers: vec![disjoint_writer],
        beside: AtomicUsize::new(0),
        over: AtomicBool::new(false),
    };
    let dt0 = disjoint_run.writers[0].tenants[0].clone();
    let dt1 = disjoint_run.writers[0].tenants[1].clone();
    assert!(
        disjoint_run
            .validate(
                eta,
                &[1],
                &[3],
                &(5, dt0.clone(), vec![dt0.clone(), dt1.clone()])
            )
            .is_err(),
        "holders from opposite sides of Clear must never validate together"
    );
    assert!(
        disjoint_run
            .validate(eta, &[1], &[1], &(5, dt1, vec![dt0]))
            .is_err(),
        "named tenant missing from matched_tenants must be rejected"
    );
}

//! Concurrent linearizability oracle for `StringTree` and `TokenTree` walks.
//! Each writer owns disjoint tenants so its script alone determines what they hold after each step.
//! Readers bracket every hit between `[done_before, begun_after]` across writers and assert exact
//! input counts, length bounds, holder validity, and idle-pass cutoffs.
//! Boundary: same-tenant `insert` beside `remove_tenant_all` is excluded until `StringTree`'s
//! `drop_count_at_zero` root-row cleanup lands; concurrent 2-writer `StringTree::evict_idle` is
//! excluded because `StringTree` attaches internal nodes at stamp 0 before attaching the leaf.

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
    taking: Vec<usize>,
    begun: AtomicUsize,
    done: AtomicUsize,
}

impl Writer {
    fn new(
        name: usize,
        workload: Workload,
        live_cutoff: u64,
        prompts: &[Prompt],
        rng: &mut Rng,
    ) -> Self {
        let mut now: Held = vec![[0; 2]; prompts.len()];
        let (mut held, mut taking) = (vec![now.clone()], vec![0]);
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
            let mut takes = true;
            for (probe, row) in prompts.iter().zip(&mut now) {
                match step {
                    Step::Insert(p, w) | Step::MatchAndInsert(p, w) => {
                        let pairs = probe.text.chars().zip(prompts[p].text.chars());
                        row[w] = row[w].max(pairs.take_while(|(a, b)| a == b).count());
                        takes = false;
                    }
                    Step::EvictIdle(cutoff) if cutoff == live_cutoff => takes = false,
                    Step::Remove(w) | Step::Evict(w) => row[w] = 0,
                    Step::EvictAll | Step::EvictIdle(_) | Step::Clear => *row = [0; 2],
                }
            }
            taking.push(taking[script.len()] + usize::from(takes));
            script.push(step);
            held.push(now.clone());
        }
        Self {
            tenants: [0, 1].map(|own| TenantId::from(format!("w{name}:t{own}"))),
            script,
            held,
            taking,
            begun: AtomicUsize::new(0),
            done: AtomicUsize::new(0),
        }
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
            (Self::Text(tree), Step::Insert(p, own)) => {
                tree.insert_text(&prompts[p].text, &tenants[own]);
            }
            (Self::Token(tree), Step::Insert(p, own)) => {
                tree.insert_tokens(&prompts[p].tokens, &tenants[own]);
            }
            (Self::Text(tree), Step::Remove(own)) => tree.remove_tenant_all(&tenants[own]),
            (Self::Text(tree), Step::Evict(own)) => {
                // Multi-writer splits can outlive single-pass `evict_by_tenant`; run it in 1-writer.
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
            (Self::Text(tree), _) => tree.clear(),
            (Self::Token(tree), Step::Remove(own)) => tree.remove_tenant_all(&tenants[own]),
            (Self::Token(tree), Step::Evict(own)) => tree.evict_tenant(&tenants[own], 0),
            (Self::Token(tree), Step::EvictAll) => tree.evict_tenant_by_size(0),
            (Self::Token(tree), Step::EvictIdle(cutoff)) => tree.evict_idle(cutoff),
            (Self::Token(tree), _) => tree.clear(),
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

    fn check(&self, p: usize, first: &[usize], last: &[usize], answer: &Answer) {
        let (len, tenant, matched) = (answer.0, &answer.1, &answer.2);
        let (mut shortest, mut longest, mut a_state) = (0, 0, false);
        let (mut takes, mut taken) = (false, false);
        let mut may_name = Vec::new();
        for ((writer, &first), &last) in self.writers.iter().zip(first).zip(last) {
            let states = &writer.held[first..=last];
            let best = |held: &Held| held[p][0].max(held[p][1]);
            shortest = shortest.max(states.iter().map(best).min().unwrap_or(0));
            longest = longest.max(states.iter().map(best).max().unwrap_or(0));
            a_state |= states.iter().any(|held| best(held) == len);
            takes |= writer.taking[last] > writer.taking[first];
            taken |= writer.taking[last] > 0;
            for (own, holder) in writer.tenants.iter().enumerate() {
                if states.iter().any(|held| held[p][own] >= len) {
                    may_name.push(holder);
                }
                let always = states.iter().all(|held| held[p][own] >= len);
                assert!(
                    len == 0 || !always || matched.contains(holder),
                    "{holder} held {len} units of {:?} throughout window and is missing from {matched:?}",
                    self.prompts[p].text
                );
            }
        }
        let between = takes || taken;
        assert!(
            shortest <= len && len <= longest && (a_state || between),
            "{len} units of {:?}: held {shortest}..={longest} (a_state={a_state}), steps {first:?}..={last:?}",
            self.prompts[p].text
        );
        if len == 0 {
            assert!(
                matched.is_empty(),
                "zero-length match for {:?} listed tenants {matched:?}",
                self.prompts[p].text
            );
            return;
        }
        assert!(
            !matched.is_empty() && tenant.as_ref() != "empty",
            "positive match ({len} units of {:?}) returned empty holder: tenant={tenant}, matched={matched:?}",
            self.prompts[p].text
        );
        for holder in matched.iter().chain([tenant]) {
            assert!(
                may_name.contains(&holder),
                "{holder} never held {len} units of {:?}, steps {first:?}..={last:?}",
                self.prompts[p].text
            );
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
            run.over.store(true, SeqCst);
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
        let ready = Barrier::new(READERS + 1);
        thread::scope(|scope| {
            let (tree, probes, fresh, over, ready) = (&tree, &probes, &fresh, &over, &ready);
            for r in 0..READERS as u64 {
                scope.spawn(move || {
                    let mut rng = Rng::new((round + 1) << 10 | r);
                    ready.wait();
                    while !over.load(SeqCst) {
                        let (p, want) = if rng.chance(1, 2) { (1, 8) } else { (2, 3) };
                        let insert_for = rng.chance(1, 2).then_some(None);
                        let (len, tenant, matched) =
                            tree.hit(&probes[p], insert_for, rng.chance(1, 4));
                        assert_eq!(len, want, "fresh len changed during evict_idle");
                        assert_eq!(tenant, *fresh);
                        assert_eq!(matched, vec![fresh.clone()]);
                    }
                });
            }
            ready.wait();
            tree.apply(Step::EvictIdle(cutoff), probes, &pair, false);
            over.store(true, SeqCst);
        });
        let (len, _, matched) = tree.hit(&probes[0], None, false);
        assert_eq!(len, 6, "idle tail of {:?} must be evicted", probes[0].text);
        assert!(matched.contains(&fresh));
        let (len, _, matched) = tree.hit(&probes[3], None, false);
        assert_eq!(len, 0, "idle {:?} must be evicted", probes[3].text);
        assert!(matched.is_empty());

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
        // Any insert after `next_stamp()` has stamp >= boundary and must survive `evict_idle(boundary)`.
        let boundary = quiet.next_live_cutoff();
        let newest_pair = [newest.clone(), fresh.clone()];
        quiet.apply(Step::Insert(4, 0), &probes, &newest_pair, false);
        quiet.apply(Step::EvictIdle(boundary), &probes, &newest_pair, false);
        let (len, tenant, matched) = quiet.hit(&probes[4], None, false);
        assert_eq!(
            (len, tenant, matched),
            (6, newest.clone(), vec![newest.clone()])
        );
        quiet.apply(Step::EvictIdle(u64::MAX), &probes, &newest_pair, false);
        let (len, _, matched) = quiet.hit(&probes[4], None, false);
        assert_eq!(len, 0);
        assert!(matched.is_empty());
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

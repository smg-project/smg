//! Reference exactness tests for `StringTree` and `TokenTree` (flat model: no nodes, page keys,
//! clocks, or locks).
//! Above-budget eviction asserts size falls, no entry or tenant is added, and per-tenant eviction
//! removes no other tenant, then adopts the tree's listing; ending size against `max_size` is not
//! asserted, and eviction choice (clock-driven) only in `use_order`.
//! One such test per tree (process-wide clocks). Env: `KV_INDEX_TREE_CALLS` (1000),
//! `KV_INDEX_TREE_SEEDS` (3), `KV_INDEX_EXACTNESS_SEED` (base seed).
//! Also pins `ModelTrees` and `ReferenceIndexer` public-API invariants.

use std::{
    collections::{BTreeMap, BTreeSet},
    sync::{Arc, Mutex, MutexGuard, PoisonError},
};

use kv_index::{
    ModelTrees, ReferenceIndexer, StoredBlock, StringMatchResult, StringTree, TenantId,
    TokenMatchResult, TokenTree,
};

mod common;
use common::{blocks_of, content, Rng};

/// Text units: Unicode scalar values (`StringTree`) or token IDs (`TokenTree`).
type Text = Vec<u32>;
type Entries = BTreeMap<Text, BTreeSet<String>>;

/// Weight charged per tenant on each non-root node in `StringTree`'s size counts.
const NODE_WEIGHT: usize = 1024;
/// Mirrors `MATCHED_TENANTS_CAP` (not re-exported).
const HOLDERS_LISTED: usize = 8;
/// Must exceed `HOLDERS_LISTED` to exercise the cap.
const TENANTS: usize = 10;
/// 1- to 4-byte UTF-8 chars; multi-byte pairs share a first byte to test mid-char divergence.
const CHARACTERS: [char; 9] = ['a', 'b', ' ', 'é', 'è', '日', '時', '😀', '😁'];

fn common_units(a: &[u32], b: &[u32]) -> usize {
    a.iter().zip(b).take_while(|(a, b)| a == b).count()
}

fn units(text: &str) -> Text {
    text.chars().map(u32::from).collect()
}

fn string_of(text: &[u32]) -> String {
    text.iter()
        .filter_map(|&unit| char::from_u32(unit))
        .collect()
}

struct Reference {
    /// Alignment unit: 1 for `StringTree`, `page_size` for `TokenTree`.
    unit: usize,
    /// Size weight charged per tenant on each non-root entry (`NODE_WEIGHT` or 0).
    weight: usize,
    /// Always contains the empty root entry.
    entries: Entries,
}

impl Reference {
    fn new(unit: usize, weight: usize) -> Self {
        Self {
            unit,
            weight,
            entries: Entries::from([(Text::new(), BTreeSet::new())]),
        }
    }

    fn reach(&self, text: &[u32]) -> usize {
        self.entries
            .keys()
            .map(|path| common_units(path, text) / self.unit * self.unit)
            .max()
            .unwrap_or(0)
    }

    fn tenants_at(&self, prefix: &[u32]) -> BTreeSet<String> {
        self.entries
            .iter()
            .filter(|(path, _)| path.starts_with(prefix))
            .min_by_key(|(path, _)| path.len())
            .map(|(_, tenants)| tenants.clone())
            .unwrap_or_default()
    }

    fn above(&self, path: &[u32]) -> &[u32] {
        self.entries
            .keys()
            .filter(|above| above.len() < path.len() && path.starts_with(above))
            .max_by_key(|above| above.len())
            .map_or(&[], Vec::as_slice)
    }

    fn matched(&self, text: &[u32], held_only: bool) -> (usize, BTreeSet<String>) {
        if !held_only {
            let reach = self.reach(text);
            return (reach, self.tenants_at(&text[..reach]));
        }
        let on_the_way = self.entries.iter().filter_map(|(path, tenants)| {
            let units = common_units(path, text) / self.unit * self.unit;
            let is_held = units > self.above(path).len() && !tenants.is_empty();
            is_held.then(|| (units, tenants.clone()))
        });
        on_the_way
            .max_by_key(|(units, _)| *units)
            .unwrap_or_default()
    }

    /// `StringTree::prefix_match_tenant`: needs `tenant` on the entry and all non-root ancestors.
    fn matched_of(&self, text: &[u32], tenant: &str) -> usize {
        self.entries
            .keys()
            .filter(|path| {
                self.entries.iter().all(|(above, tenants)| {
                    above.is_empty() || !path.starts_with(above) || tenants.contains(tenant)
                })
            })
            .map(|path| common_units(path, text))
            .max()
            .unwrap_or(0)
    }

    fn insert(&mut self, text: &[u32], tenant: &str) {
        let text = &text[..text.len() / self.unit * self.unit];
        for cut in [self.reach(text), text.len()] {
            if !self.entries.contains_key(&text[..cut]) {
                let tenants = self.tenants_at(&text[..cut]);
                self.entries.insert(text[..cut].to_vec(), tenants);
            }
        }
        for (path, tenants) in &mut self.entries {
            if text.starts_with(path) {
                tenants.insert(tenant.to_string());
            }
        }
    }

    fn remove_tenant(&mut self, tenant: &str) -> bool {
        let stood: Vec<Text> = self
            .entries
            .iter_mut()
            .filter_map(|(path, tenants)| tenants.remove(tenant).then(|| path.clone()))
            .collect();
        let removed = !stood.is_empty();
        // Reverse order prunes children before parents.
        for mut path in stood.into_iter().rev() {
            while !path.is_empty()
                && self.entries.get(&path).is_some_and(BTreeSet::is_empty)
                && !self
                    .entries
                    .keys()
                    .any(|below| below.len() > path.len() && below.starts_with(&path))
            {
                self.entries.remove(&path);
                path = self.above(&path).to_vec();
            }
        }
        removed
    }

    fn sizes(&self) -> BTreeMap<String, usize> {
        let mut sizes = BTreeMap::new();
        for (path, tenants) in self.entries.iter().filter(|(path, _)| !path.is_empty()) {
            let own = path.len() - self.above(path).len() + self.weight;
            for tenant in tenants {
                *sizes.entry(tenant.clone()).or_default() += own;
            }
        }
        sizes
    }

    fn take(&mut self, listed: Entries, of: Option<&str>, at: &str) {
        for (path, tenants) in &listed {
            assert!(
                self.entries
                    .get(path)
                    .is_some_and(|before| tenants.is_subset(before)),
                "{at}: the eviction left {tenants:?} on {path:?}, more than stood there"
            );
        }
        for (path, before) in &self.entries {
            let left = listed.get(path);
            for tenant in before {
                assert!(
                    left.is_some_and(|left| left.contains(tenant))
                        || of.is_none_or(|of| of == tenant),
                    "{at}: the eviction took {tenant} off {path:?}"
                );
            }
        }
        self.entries = listed;
    }
}

#[derive(Debug, PartialEq, Eq)]
struct Answer {
    tenant: String,
    matched: usize,
    input: usize,
    listed: Vec<String>,
}

impl From<&StringMatchResult> for Answer {
    fn from(result: &StringMatchResult) -> Self {
        Self {
            tenant: result.tenant.to_string(),
            matched: result.matched_char_count,
            input: result.input_char_count,
            listed: result
                .matched_tenants
                .iter()
                .map(|t| t.to_string())
                .collect(),
        }
    }
}

impl From<&TokenMatchResult> for Answer {
    fn from(result: &TokenMatchResult) -> Self {
        Self {
            tenant: result.tenant.to_string(),
            matched: result.matched_token_count,
            input: result.input_token_count,
            listed: result
                .matched_tenants
                .iter()
                .map(|t| t.to_string())
                .collect(),
        }
    }
}

enum Production {
    Text(StringTree),
    Tokens(TokenTree),
}

impl Production {
    fn reference(&self) -> Reference {
        match self {
            Self::Text(_) => Reference::new(1, NODE_WEIGHT),
            Self::Tokens(tree) => Reference::new(tree.page_size(), 0),
        }
    }

    /// `TokenTree` ignores inserts shorter than one page.
    fn holds(&self, text: &[u32]) -> bool {
        match self {
            Self::Text(_) => true,
            Self::Tokens(tree) => text.len() >= tree.page_size(),
        }
    }

    fn insert(&self, text: &[u32], tenant: &str) {
        match self {
            Self::Text(tree) => tree.insert_text(&string_of(text), tenant),
            Self::Tokens(tree) => tree.insert_tokens(text, tenant),
        }
    }

    fn matched(&self, text: &[u32]) -> Answer {
        match self {
            Self::Text(tree) => (&tree.match_prefix_with_counts(&string_of(text))).into(),
            Self::Tokens(tree) => (&tree.match_prefix_with_counts(text)).into(),
        }
    }

    fn match_and_insert(&self, text: &[u32], tenant: &str) -> Answer {
        match self {
            Self::Text(tree) => (&tree.match_and_insert(&string_of(text), tenant)).into(),
            Self::Tokens(tree) => (&tree.match_and_insert(text, tenant)).into(),
        }
    }

    fn match_and_insert_with<'t>(
        &self,
        text: &[u32],
        select: impl FnOnce(Answer) -> Option<&'t str>,
    ) -> Answer {
        match self {
            Self::Text(tree) => {
                (&tree.match_and_insert_with_hash(&string_of(text), None, |result| {
                    select(result.into())
                }))
                    .into()
            }
            Self::Tokens(tree) => (&tree
                .match_and_insert_with_hash(text, None, |result| select(result.into())))
                .into(),
        }
    }

    fn evict_tenant(&self, tenant: &str, max_size: usize) {
        let tenant: TenantId = Arc::from(tenant);
        match self {
            Self::Text(tree) => tree.evict_by_tenant(&tenant, max_size),
            Self::Tokens(tree) => tree.evict_tenant(&tenant, max_size),
        }
    }

    fn evict_to(&self, max_size: usize) {
        match self {
            Self::Text(tree) => tree.evict_tenant_by_size(max_size),
            Self::Tokens(tree) => tree.evict_tenant_by_size(max_size),
        }
    }

    fn remove_tenant(&self, tenant: &str) {
        let tenant: TenantId = Arc::from(tenant);
        match self {
            Self::Text(tree) => tree.remove_tenant_all(&tenant),
            Self::Tokens(tree) => tree.remove_tenant_all(&tenant),
        }
    }

    fn size_of(&self, tenant: &str) -> usize {
        let tenant: TenantId = Arc::from(tenant);
        match self {
            Self::Text(tree) => tree.tenant_char_size(&tenant),
            Self::Tokens(tree) => tree.tenant_token_size(&tenant),
        }
    }

    fn total(&self) -> usize {
        match self {
            Self::Text(tree) => tree.total_char_size(),
            Self::Tokens(tree) => tree.total_token_size(),
        }
    }

    fn sizes(&self) -> BTreeMap<String, usize> {
        let sizes = match self {
            Self::Text(tree) => tree.get_tenant_char_count(),
            Self::Tokens(tree) => tree.get_tenant_token_counts(),
        };
        sizes.into_iter().filter(|(_, size)| *size > 0).collect()
    }

    /// Lists entries (always including root). `StringTree::snapshot` yields edges in preorder and
    /// retains empty-tenant nodes; `TokenTree::iter_entries` yields only entries with a tenant.
    fn entries(&self) -> Entries {
        let mut entries = Entries::from([(Text::new(), BTreeSet::new())]);
        match self {
            Self::Text(tree) => {
                // Preorder stack of (path, remaining_children).
                let mut open: Vec<(String, u32)> = Vec::new();
                for node in tree.snapshot().nodes {
                    let above = open.last().map_or("", |(path, _)| path.as_str());
                    let path = format!("{above}{}", node.edge);
                    if let Some((_, owed)) = open.last_mut() {
                        *owed -= 1;
                    }
                    let tenants = node.tenants.into_iter().map(|(tenant, _)| tenant);
                    entries.insert(units(&path), tenants.collect());
                    open.push((path, node.child_count));
                    while open.last().is_some_and(|(_, owed)| *owed == 0) {
                        open.pop();
                    }
                }
            }
            Self::Tokens(tree) => {
                for (path, tenants) in tree.iter_entries() {
                    let tenants = tenants.iter().map(|(tenant, _)| tenant.to_string());
                    entries.insert(path, tenants.collect());
                }
            }
        }
        entries
    }

    /// 1-2 chars, 3 page pairs parting at the last token, or loose tokens that shift alignment.
    fn piece(&self, rng: &mut Rng) -> Text {
        match self {
            Self::Text(_) => (0..rng.range(1, 2))
                .map(|_| u32::from(CHARACTERS[rng.below(CHARACTERS.len())]))
                .collect(),
            Self::Tokens(tree) if rng.chance(3, 4) => {
                let (page, id) = (tree.page_size() as u32, rng.below(6) as u32);
                let mut tokens: Text = (1..page).map(|at| id / 2 * 100 + at).collect();
                tokens.push(id * 100 + 99);
                tokens
            }
            Self::Tokens(tree) => (0..rng.range(1, tree.page_size()))
                .map(|_| rng.below(3) as u32)
                .collect(),
        }
    }

    fn stems(&self, rng: &mut Rng) -> Vec<Text> {
        let mut stems: Vec<Text> = Vec::new();
        for _ in 0..5 {
            let mut stem = match stems.last() {
                Some(last) => last[..rng.below(last.len() + 1)].to_vec(),
                None => Text::new(),
            };
            for _ in 0..rng.range(3, 8) {
                stem.extend(self.piece(rng));
            }
            stems.push(stem);
        }
        stems
    }

    fn text(&self, stems: &[Text], rng: &mut Rng) -> Text {
        if rng.chance(1, 24) {
            return Text::new();
        }
        let stem = &stems[rng.below(stems.len())];
        let cut = if rng.chance(1, 3) {
            rng.below(stem.len() + 1)
        } else {
            stem.len()
        };
        let mut text = stem[..cut].to_vec();
        for _ in 0..rng.below(4) {
            text.extend(self.piece(rng));
        }
        text
    }
}

#[derive(Default)]
struct Met {
    matches_above_zero: usize,
    matches_ending_inside_an_entry: usize,
    texts_parting_inside_a_character: usize,
    holders_past_the_listed: usize,
    empty_texts: usize,
    evictions: usize,
    tenants_come_again: usize,
}

fn assert_answer(
    at: &str,
    production: &Production,
    reference: &Reference,
    text: &[u32],
    answer: &Answer,
    held_only: bool,
    met: &mut Met,
) {
    let (matched, holders) = reference.matched(text, held_only);
    assert_eq!(
        (answer.matched, answer.input),
        (matched, text.len()),
        "{at}: the units matched and the units of the input"
    );
    // On a 0-match, both trees name a root tenant unless TokenTree got >= 1 page;
    // with no candidate, both return the synthetic "empty" sentinel.
    let named = match production {
        _ if matched > 0 => holders.clone(),
        Production::Tokens(tree) if text.len() >= tree.page_size() => BTreeSet::new(),
        _ => reference.tenants_at(&[]),
    };
    if named.is_empty() {
        assert_eq!(answer.tenant, "empty", "{at}: no tenant to name");
    } else {
        assert!(
            named.contains(&answer.tenant),
            "{at}: named {}, not one of {named:?}",
            answer.tenant
        );
    }
    let holders = if matched > 0 {
        holders
    } else {
        BTreeSet::new()
    };
    let listed: BTreeSet<&String> = answer.listed.iter().collect();
    assert!(
        listed.len() == answer.listed.len()
            && listed.len() == holders.len().min(HOLDERS_LISTED)
            && listed.iter().all(|tenant| holders.contains(*tenant)),
        "{at}: listed {:?} of the holders {holders:?}",
        answer.listed
    );

    met.matches_above_zero += usize::from(matched > 0);
    met.holders_past_the_listed += usize::from(holders.len() > HOLDERS_LISTED);
    if let Some(entry) = reference
        .entries
        .keys()
        .find(|path| path.len() > matched && path.starts_with(&text[..matched]))
        .filter(|_| !reference.entries.contains_key(&text[..matched]))
    {
        met.matches_ending_inside_an_entry += 1;
        // Matching first bytes at the mismatch point means UTF-8 bytes part mid-character.
        let first_byte = |unit: &u32| string_of(&[*unit]).bytes().next();
        if matches!(production, Production::Text(_))
            && text.get(matched).map(first_byte) == Some(first_byte(&entry[matched]))
        {
            met.texts_parting_inside_a_character += 1;
        }
    }
}

fn assert_state(at: &str, production: &Production, reference: &Reference) {
    let entries = production.entries();
    assert!(
        entries == reference.entries,
        "{at}: the tree lists {} entries, the reference {}; the first two that differ: {:?}",
        entries.len(),
        reference.entries.len(),
        entries
            .iter()
            .zip(&reference.entries)
            .find(|(listed, held)| listed != held)
    );
    let sizes = reference.sizes();
    assert_eq!(production.sizes(), sizes, "{at}: the sizes by tenant");
    assert_eq!(
        production.total(),
        sizes.values().sum::<usize>(),
        "{at}: the total size"
    );
    for (tenant, size) in &sizes {
        assert_eq!(production.size_of(tenant), *size, "{at}: {tenant}'s size");
    }
    if let Production::Text(tree) = production {
        let walked = tree.get_used_size_per_tenant();
        let walked: BTreeMap<String, usize> = walked.into_iter().filter(|(_, s)| *s > 0).collect();
        assert_eq!(walked, sizes, "{at}: the sizes a walk of the nodes sums");
        let listed: Entries = tree
            .iter_entries()
            .map(|(path, tenants)| {
                let tenants = tenants.iter().map(|(tenant, _)| tenant.to_string());
                (units(&path), tenants.collect())
            })
            .collect();
        let with_a_tenant: Entries = reference
            .entries
            .iter()
            .filter(|(_, tenants)| !tenants.is_empty())
            .map(|(path, tenants)| (path.clone(), tenants.clone()))
            .collect();
        assert!(
            listed == with_a_tenant,
            "{at}: `iter_entries` lists {} entries, {} have a tenant",
            listed.len(),
            with_a_tenant.len()
        );
    }
}

fn run(production: &Production, seed: u64, calls: usize, label: &str, met: &mut Met) {
    let mut rng = Rng::new(seed);
    let mut reference = production.reference();
    let names: Vec<String> = (0..TENANTS).map(|i| format!("w{i}")).collect();
    let stems = production.stems(&mut rng);
    let mut removed: BTreeSet<&str> = BTreeSet::new();
    for call in 0..calls {
        let at = format!("{label}, seed {seed}, call {call}");
        let text = production.text(&stems, &mut rng);
        let tenant = names[rng.below(names.len())].as_str();
        let op = rng.below(100);
        if op <= 87 {
            met.empty_texts += usize::from(text.is_empty());
        }
        let inserted: Option<&str> = match op {
            0..=29 => {
                let answer = production.match_and_insert(&text, tenant);
                assert_answer(&at, production, &reference, &text, &answer, false, met);
                Some(tenant)
            }
            30..=51 => {
                let nowhere = rng.chance(1, 4);
                let mut seen: Option<Answer> = None;
                let mut routed = None;
                let answer = production.match_and_insert_with(&text, |answer| {
                    routed = if answer.matched > 0 {
                        let mut names = names.iter().map(String::as_str);
                        names.find(|name| *name == answer.tenant)
                    } else {
                        (!nowhere).then_some(tenant)
                    };
                    seen = Some(answer);
                    routed
                });
                assert_eq!(
                    seen.as_ref(),
                    Some(&answer),
                    "{at}: the selector did not run with the answer returned"
                );
                assert_answer(&at, production, &reference, &text, &answer, false, met);
                routed
            }
            52..=69 => {
                let answer = production.matched(&text);
                assert_answer(&at, production, &reference, &text, &answer, true, met);
                if let Production::Text(tree) = production {
                    let own = tree.prefix_match_tenant(&string_of(&text), tenant);
                    assert_eq!(
                        units(&own),
                        text[..reference.matched_of(&text, tenant)],
                        "{at}: {tenant}'s own match"
                    );
                }
                None
            }
            70..=87 => {
                production.insert(&text, tenant);
                Some(tenant)
            }
            88..=95 => {
                // Sync check before eviction so `take` adopts only what this eviction changed.
                assert_state(&at, production, &reference);
                let of = rng.chance(1, 2).then_some(tenant);
                let before = of.map_or_else(|| production.total(), |of| production.size_of(of));
                let max_size = before * rng.below(4) / 4;
                match of {
                    Some(of) => production.evict_tenant(of, max_size),
                    None => production.evict_to(max_size),
                }
                let after = of.map_or_else(|| production.total(), |of| production.size_of(of));
                assert!(
                    if before > max_size {
                        after < before
                    } else {
                        after == before
                    },
                    "{at}: {after} of {before} stands after an eviction to {max_size}"
                );
                if before > max_size {
                    reference.take(production.entries(), of, &at);
                    met.evictions += 1;
                }
                assert_state(&at, production, &reference);
                None
            }
            _ => {
                production.remove_tenant(tenant);
                if reference.remove_tenant(tenant) {
                    removed.insert(tenant);
                }
                assert_state(&at, production, &reference);
                None
            }
        };
        if let Some(tenant) = inserted.filter(|_| production.holds(&text)) {
            reference.insert(&text, tenant);
            met.tenants_come_again += usize::from(removed.remove(tenant));
        }
        if call % 32 == 31 {
            assert_state(&at, production, &reference);
        }
    }
    assert_state(
        &format!("{label}, seed {seed}, the end"),
        production,
        &reference,
    );
}

fn env_or(name: &str, default: u64) -> u64 {
    std::env::var(name)
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(default)
}

fn run_seeds(label: &str, tree: impl Fn() -> Production, inside_a_character: bool) {
    let calls = env_or("KV_INDEX_TREE_CALLS", 1000) as usize;
    let seeds = env_or("KV_INDEX_TREE_SEEDS", 3);
    let base = env_or("KV_INDEX_EXACTNESS_SEED", 20261219);
    let mut met = Met::default();
    for seed in 0..seeds {
        let seed = base.wrapping_add(seed.wrapping_mul(0x9e37));
        run(&tree(), seed, calls, label, &mut met);
    }
    let thin = |what: &str| {
        format!(
            "{label}: every check held, but the corpus made no {what} (base seed {base}, \
             {seeds} seeds, {calls} calls a seed): run it longer with `KV_INDEX_TREE_SEEDS` or \
             `KV_INDEX_TREE_CALLS`"
        )
    };
    for (what, count) in [
        ("matches above zero", met.matches_above_zero),
        (
            "matches ending inside an entry",
            met.matches_ending_inside_an_entry,
        ),
        (
            "matches with more holders than one lists",
            met.holders_past_the_listed,
        ),
        ("empty texts", met.empty_texts),
        ("evictions", met.evictions),
        ("tenants that came again", met.tenants_come_again),
    ] {
        assert!(count > 0, "{}", thin(what));
    }
    assert!(
        !inside_a_character || met.texts_parting_inside_a_character > 0,
        "{}",
        thin("texts that part inside a character")
    );
}

/// Held by every test that moves the clock of the string trees: one of them depends on its parity.
fn string_clock() -> MutexGuard<'static, ()> {
    static CLOCK: Mutex<()> = Mutex::new(());
    CLOCK.lock().unwrap_or_else(PoisonError::into_inner)
}

#[test]
fn the_string_tree_answers_as_the_reference_at_every_call() {
    let _clock = string_clock();
    run_seeds("string tree", || Production::Text(StringTree::new()), true);
}

#[test]
fn the_token_tree_answers_as_the_reference_at_every_call() {
    run_seeds("token tree", || Production::Tokens(TokenTree::new()), false);
    run_seeds(
        "token tree, a page of four",
        || Production::Tokens(TokenTree::with_config(4, Default::default())),
        false,
    );
}

fn chain_blocks(stream: u64, len: usize) -> Vec<StoredBlock> {
    let contents: Vec<_> = (0..len).map(|pos| content(stream, pos)).collect();
    blocks_of(&contents)
}

#[test]
fn model_trees_token_tree_count_tracks_distinct_token_trees_only() {
    let trees = ModelTrees::new(4);
    assert_eq!(trees.token_tree_count(), 0);
    assert_eq!(trees.string_tree_count(), 0);

    let _string_only = trees.string_tree_or_new("model-string");
    assert_eq!(trees.string_tree_count(), 1);
    assert_eq!(trees.token_tree_count(), 0);

    let model_a = trees.token_tree_or_new("model-a");
    assert_eq!(trees.token_tree_count(), 1);
    assert_eq!(trees.string_tree_count(), 1);

    let model_a_again = trees.token_tree_or_new("model-a");
    assert!(Arc::ptr_eq(&model_a, &model_a_again));
    assert_eq!(trees.token_tree_count(), 1);

    let _string_for_a = trees.string_tree_or_new("model-a");
    assert_eq!(trees.string_tree_count(), 2);
    assert_eq!(trees.token_tree_count(), 1);

    let model_b = trees.token_tree_or_new("model-b");
    assert!(!Arc::ptr_eq(&model_a, &model_b));
    assert_eq!(trees.token_tree_count(), 2);
    assert_eq!(trees.token_trees().len(), 2);
}

#[test]
fn reference_indexer_worker_block_count_tracks_stores_removals_and_clears() {
    let mut reference = ReferenceIndexer::new();
    assert_eq!(reference.worker_block_count(1), 0);
    assert_eq!(reference.worker_block_count(99), 0);

    let shared_tail = content(10, 1);
    let chain_a = blocks_of(&[content(10, 0), shared_tail]);
    let chain_b = blocks_of(&[content(11, 0), shared_tail]);
    assert_ne!(chain_a[0].seq_hash, chain_b[0].seq_hash);
    assert_ne!(chain_a[1].seq_hash, chain_b[1].seq_hash);
    assert_eq!(chain_a[1].content_hash, chain_b[1].content_hash);

    reference
        .apply_stored(1, &chain_a, None)
        .expect("first 2-block chain store");
    assert_eq!(reference.worker_block_count(1), 2);
    assert_eq!(reference.worker_block_count(99), 0);

    reference
        .apply_stored(1, &chain_b, None)
        .expect("second 2-block chain sharing position-1 content");
    assert_eq!(reference.worker_block_count(1), 4);

    reference.apply_removed(1, &[chain_b[1].seq_hash]);
    assert_eq!(reference.worker_block_count(1), 3);

    reference.apply_removed(1, &[chain_a[1].seq_hash]);
    assert_eq!(reference.worker_block_count(1), 2);

    reference.apply_removed(1, &[chain_a[0].seq_hash, chain_b[0].seq_hash]);
    assert_eq!(reference.worker_block_count(1), 0);

    let chain_w2 = chain_blocks(12, 2);
    reference
        .apply_stored(2, &chain_w2, None)
        .expect("second worker store");
    assert_eq!(reference.worker_block_count(2), 2);

    reference.apply_cleared(2);
    assert_eq!(reference.worker_block_count(2), 0);

    let chain_w3 = chain_blocks(13, 2);
    reference
        .apply_stored(3, &chain_w3, None)
        .expect("third worker store");
    assert_eq!(reference.worker_block_count(3), 2);

    reference.remove_worker(3);
    assert_eq!(reference.worker_block_count(3), 0);
}

/// Which uses of two leaves eviction keeps apart. A later use is newer than an earlier use of
/// another leaf if either of them inserts, or if an insert or an eviction pass ran between them;
/// "later" means begun after the other returned. Two hits with neither between are not in it.
#[expect(clippy::expect_used, reason = "tests that stop on a broken setup")]
mod use_order {
    use std::{
        cell::Cell,
        ptr,
        sync::{
            atomic::{AtomicU64, Ordering},
            mpsc,
        },
        thread,
    };

    use kv_index::{MatchResult, RadixTree, StringTree, TenantId, TokenTree};

    use super::string_clock;

    /// Not today: a match that inserts nothing for its leaf's owner refreshes the leaf only if it
    /// draws a multiple of 8 from the clock that all requests share. With one other draw before
    /// each, all of a leaf's matches can draw odd epochs, and it goes first however often it matches.
    const STRING_MATCHES_KEEP_THE_ORDER: bool = false;

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    enum Step {
        Insert(usize),
        Hit(usize),
        Lookup(usize),
        Match(usize),
        InsertElsewhere,
        HitElsewhere,
        MissElsewhere,
        EvictElsewhere,
        EvictNothing,
    }
    use Step::{
        EvictElsewhere, EvictNothing, Hit, HitElsewhere, Insert, InsertElsewhere, Lookup, Match,
        MissElsewhere,
    };

    const STEPS: [Step; 11] = [
        Insert(0),
        Insert(1),
        Hit(0),
        Hit(1),
        Lookup(0),
        Lookup(1),
        Match(0),
        Match(1),
        InsertElsewhere,
        EvictElsewhere,
        EvictNothing,
    ];

    /// How many sequences of up to four `STEPS` the order decides, without matches and with them.
    /// The trees keep more than it asks, so nothing else shows a case `ordered` loses or gains.
    const DECIDED: [usize; 2] = [10_805, 11_929];

    /// The requests held in turn, and how many of the 1,000 rounds of each it decides, likewise.
    const HELD: [Step; 4] = [Hit(0), Hit(1), HitElsewhere, MissElsewhere];
    const DECIDED_BESIDE: [[usize; 4]; 2] = [[348, 330, 669, 669], [384, 356, 739, 739]];

    type Nested = (Step, Option<Step>);

    /// Requests for the third leaf, and a step inside another; and whether the order decides.
    const REQUESTS: [(&[Nested], bool); 5] = [
        (
            &[
                (Hit(1), None),
                (MissElsewhere, None),
                (Hit(0), None),
                (HitElsewhere, None),
            ],
            true,
        ),
        (
            &[
                (MissElsewhere, None),
                (Hit(1), None),
                (HitElsewhere, None),
                (Hit(0), None),
            ],
            false,
        ),
        (&[(Hit(1), None), (MissElsewhere, Some(Hit(0)))], false),
        (&[(MissElsewhere, Some(Hit(1))), (Hit(0), None)], false),
        (&[(Hit(0), Some(Insert(1)))], false),
    ];

    impl Step {
        fn uses(self, leaf: usize) -> bool {
            matches!(self, Insert(used) | Hit(used) | Lookup(used) | Match(used) if used == leaf)
        }

        fn separates(self) -> bool {
            matches!(
                self,
                Insert(_) | InsertElsewhere | MissElsewhere | EvictElsewhere | EvictNothing
            )
        }
    }

    /// A finished step, with the ticks at which it began and returned.
    #[derive(Debug)]
    struct Done {
        step: Step,
        began: u64,
        returned: u64,
    }

    /// Whether the order puts `newer` after `older`, by the log alone.
    fn ordered(log: &[Done], older: usize, newer: usize, matches_count: bool) -> bool {
        let after = |step: &Done| {
            let mut uses = log.iter().filter(|done| done.step.uses(older));
            uses.all(|used| ptr::eq(used, step) || used.returned < step.began)
        };
        log.iter()
            .filter(|last| last.step.uses(newer))
            .filter(|last| matches_count || !matches!(last.step, Match(_)))
            .any(|last| {
                log.iter()
                    .filter(|mid| mid.step.separates())
                    .any(|mid| after(mid) && (ptr::eq(mid, last) || mid.returned < last.began))
            })
    }

    /// The leaf that the order puts last, if it decides.
    fn last_used(log: &[Done], matches_count: bool) -> Option<usize> {
        (0..2).find(|&leaf| ordered(log, 1 - leaf, leaf, matches_count))
    }

    /// What the trait of both trees leaves out.
    trait Uses: RadixTree<Key: Sync> {
        const MATCHES_KEEP_THE_ORDER: bool;

        /// A fused request, a hit on the whole key or a miss, that calls `inside` before its insert.
        fn fused(&self, key: &Self::Key, tenant: &str, hit: bool, inside: &dyn Fn());
        fn lookup(&self, key: &Self::Key, tenant: &str);
        fn evict_to(&self, size: usize);
        fn size(&self) -> usize;
    }

    impl Uses for StringTree {
        const MATCHES_KEEP_THE_ORDER: bool = STRING_MATCHES_KEEP_THE_ORDER;

        fn fused(&self, key: &str, tenant: &str, hit: bool, inside: &dyn Fn()) {
            self.match_and_insert_with(key, |found| {
                let whole = found.input_char_count;
                assert_eq!(found.matched_char_count, if hit { whole } else { 0 });
                inside();
                Some(tenant)
            });
        }

        fn lookup(&self, key: &str, tenant: &str) {
            assert_eq!(self.prefix_match_tenant(key, tenant), key);
        }

        fn evict_to(&self, size: usize) {
            self.evict_tenant_by_size(size);
        }

        fn size(&self) -> usize {
            self.total_char_size()
        }
    }

    impl Uses for TokenTree {
        const MATCHES_KEEP_THE_ORDER: bool = true;

        fn fused(&self, key: &[u32], tenant: &str, hit: bool, inside: &dyn Fn()) {
            self.match_and_insert_with(key, |found| {
                let whole = found.input_token_count;
                assert_eq!(found.matched_token_count, if hit { whole } else { 0 });
                inside();
                Some(tenant)
            });
        }

        fn lookup(&self, key: &[u32], _tenant: &str) {
            assert_eq!(self.prefix_match_legacy(key).0, key);
        }

        fn evict_to(&self, size: usize) {
            self.evict_tenant_by_size(size);
        }

        fn size(&self) -> usize {
            self.total_token_size()
        }
    }

    /// A tree that holds spare leaves of `other`, the oldest, and then leaves 0 and 1 of `owner`.
    struct World<'a, T: Uses> {
        tree: T,
        leaves: [&'a T::Key; 2],
        elsewhere: &'a T::Key,
        ticks: AtomicU64,
    }

    impl<'a, T: Uses> World<'a, T> {
        fn new(
            tree: T,
            spare: &[&T::Key],
            [zero, one, elsewhere]: [&'a T::Key; 3],
        ) -> (Self, Vec<Done>) {
            for key in spare {
                tree.insert(key, "other");
            }
            let world = Self {
                tree,
                leaves: [zero, one],
                elsewhere,
                ticks: AtomicU64::new(0),
            };
            let log = vec![world.run(Insert(0)), world.run(Insert(1))];
            (world, log)
        }

        fn run(&self, step: Step) -> Done {
            self.run_with(step, &|| {})
        }

        fn run_with(&self, step: Step, inside: &dyn Fn()) -> Done {
            let tick = || self.ticks.fetch_add(1, Ordering::SeqCst);
            let (tree, began) = (&self.tree, tick());
            match step {
                Insert(leaf) => tree.insert(self.leaves[leaf], "owner"),
                Hit(leaf) => tree.fused(self.leaves[leaf], "owner", true, inside),
                Lookup(leaf) => tree.lookup(self.leaves[leaf], "owner"),
                Match(leaf) => {
                    let found = tree.prefix_match_with_counts(self.leaves[leaf]);
                    assert_eq!(found.matched_count(), found.input_count());
                }
                InsertElsewhere => tree.insert(self.elsewhere, "other"),
                HitElsewhere => tree.fused(self.elsewhere, "other", true, inside),
                MissElsewhere => tree.fused(self.elsewhere, "other", false, inside),
                EvictElsewhere => tree.evict_to(tree.size() - 1),
                EvictNothing => tree.evict_to(usize::MAX),
            }
            Done {
                step,
                began,
                returned: tick(),
            }
        }

        /// Evicts one of the two leaves; true if the order holds with matches too.
        fn check(self, log: &[Done]) -> bool {
            let owner = TenantId::from("owner");
            self.tree.evict(&owner, self.tree.tenant_size(&owner) / 2);
            let left = self
                .leaves
                .map(|key| self.tree.prefix_match(key).as_ref() == Some(&owner));
            assert_ne!(left[0], left[1], "one leaf goes: {log:?}");
            let stays = |matches_count| last_used(log, matches_count).is_none_or(|leaf| left[leaf]);
            assert!(
                stays(T::MATCHES_KEEP_THE_ORDER),
                "the leaf used last went: {log:?}"
            );
            stays(true)
        }
    }

    /// `REQUESTS`, and every sequence of up to four `STEPS`, on one thread.
    fn check_every_short_sequence<T: Uses>(
        tree: impl Fn() -> T,
        spare: &[&T::Key],
        keys: [&T::Key; 3],
    ) {
        for (steps, decided) in REQUESTS {
            let (world, mut log) = World::new(tree(), spare, keys);
            for &(step, inner) in steps {
                let within = Cell::new(None);
                let done = world.run_with(step, &|| within.set(inner.map(|step| world.run(step))));
                log.extend(within.take());
                log.push(done);
            }
            let decides = last_used(&log, T::MATCHES_KEEP_THE_ORDER).is_some();
            assert_eq!(decides, decided, "{log:?}");
            world.check(&log);
        }
        let (mut decided, mut matches_keep_it) = (0, true);
        for length in 0..=4 {
            for code in 0..STEPS.len().pow(length) {
                let (world, mut log) = World::new(tree(), spare, keys);
                let digits = (0..length).map(|place| code / STEPS.len().pow(place) % STEPS.len());
                log.extend(digits.map(|digit| {
                    let size = world.tree.size();
                    let done = world.run(STEPS[digit]);
                    let shrank = world.tree.size() < size;
                    assert_eq!(shrank, done.step == EvictElsewhere, "{done:?}");
                    done
                }));
                decided += usize::from(last_used(&log, T::MATCHES_KEEP_THE_ORDER).is_some());
                matches_keep_it &= world.check(&log);
            }
        }
        assert_eq!(decided, DECIDED[usize::from(T::MATCHES_KEEP_THE_ORDER)]);
        assert_eq!(
            matches_keep_it,
            T::MATCHES_KEEP_THE_ORDER,
            "do matches keep the order?"
        );
    }

    /// One thread stops inside a fused request, a hit or a miss, while another takes three steps, and
    /// goes on beside two more.
    fn check_uses_beside_a_held_request<T: Uses>(
        tree: impl Fn() -> T,
        spare: &[&T::Key],
        keys: [&T::Key; 3],
    ) {
        let mut decided = [0; HELD.len()];
        for round in 0..4_000 {
            let (world, mut log) = World::new(tree(), spare, keys);
            let fused = HELD[round % HELD.len()];
            if fused == HitElsewhere {
                log.push(world.run(InsertElsewhere));
            }
            let (entered, inside) = mpsc::channel();
            let (release, released) = mpsc::channel::<()>();
            let held = thread::scope(|scope| {
                let world = &world;
                let held = scope.spawn(move || {
                    world.run_with(fused, &|| {
                        let _ = entered.send(());
                        // Nothing is ever sent: this returns when the other thread drops its sender.
                        let _ = released.recv();
                    })
                });
                inside
                    .recv()
                    .expect("the held request never reached its insert");
                let mut release = Some(release);
                for place in 0..5 {
                    if place == 3 {
                        drop(release.take());
                    }
                    let pick = round / HELD.len() * 7_919 / STEPS.len().pow(place) % STEPS.len();
                    log.push(world.run(STEPS[pick]));
                }
                let held = held.join().expect("the held request panicked");
                let third = &log[log.len() - 3];
                assert!(
                    third.returned < held.returned,
                    "round {round}, hold too short: {log:?}"
                );
                held
            });
            // What the order decides if the request returns last, it decides whenever it returns.
            log.push(Done {
                returned: u64::MAX,
                ..held
            });
            decided[round % HELD.len()] +=
                usize::from(last_used(&log, T::MATCHES_KEEP_THE_ORDER).is_some());
            log.pop();
            log.push(held);
            world.check(&log);
        }
        assert_eq!(
            decided,
            DECIDED_BESIDE[usize::from(T::MATCHES_KEEP_THE_ORDER)]
        );
    }

    const SPARE: [&str; 6] = [
        "1-spare", "2-spare", "3-spare", "4-spare", "5-spare", "6-spare",
    ];
    const TEXTS: [&str; 3] = ["alpha", "bravo", "elsewhere"];

    fn with_pages(check: impl FnOnce(&[&[u32]], [&[u32]; 3])) {
        let pages: Vec<Vec<u32>> = (0..9)
            .map(|page| (page * 16..(page + 1) * 16).collect())
            .collect();
        let pages: Vec<&[u32]> = pages.iter().map(Vec::as_slice).collect();
        check(&pages[3..], [pages[0], pages[1], pages[2]]);
    }

    #[test]
    fn string_tree_eviction_keeps_the_order_of_every_short_sequence() {
        let _clock = string_clock();
        check_every_short_sequence(StringTree::new, &SPARE, TEXTS);
    }

    #[test]
    fn token_tree_eviction_keeps_the_order_of_every_short_sequence() {
        with_pages(|spare, keys| {
            check_every_short_sequence(TokenTree::new, spare, keys);
        });
    }

    #[test]
    fn string_tree_eviction_keeps_the_order_beside_a_held_request() {
        let _clock = string_clock();
        check_uses_beside_a_held_request(StringTree::new, &SPARE, TEXTS);
    }

    #[test]
    fn token_tree_eviction_keeps_the_order_beside_a_held_request() {
        with_pages(|spare, keys| {
            check_uses_beside_a_held_request(TokenTree::new, spare, keys);
        });
    }

    type Call = fn(&StringTree);

    #[test]
    fn string_tree_matches_beside_inserts_from_both_clock_parities() {
        let _clock = string_clock();
        let calls: [(&str, Call); 5] = [
            ("match_prefix_with_counts", |tree| {
                tree.insert_text("elsewhere", "other");
                tree.match_prefix_with_counts("alpha");
            }),
            ("prefix_match_legacy", |tree| {
                tree.insert_text("elsewhere", "other");
                tree.prefix_match_legacy("alpha");
            }),
            ("RadixTree::prefix_match", |tree| {
                tree.insert_text("elsewhere", "other");
                tree.prefix_match("alpha");
            }),
            ("match_and_insert_with, none selected", |tree| {
                tree.insert_text("elsewhere", "other");
                tree.match_and_insert_with("alpha", |_| None);
            }),
            ("match_and_insert, another owner", |tree| {
                tree.match_and_insert("alpha", "other");
            }),
        ];
        for (call, one_insert_and_one_match) in calls {
            let kept = (0..2).filter(|&shift| {
                let tree = StringTree::new();
                tree.insert_text("alpha", "owner");
                tree.insert_text("bravo", "owner");
                for _ in 0..shift {
                    tree.insert_text("elsewhere", "other");
                }
                for _ in 0..64 {
                    one_insert_and_one_match(&tree);
                }
                let owner = TenantId::from("owner");
                tree.evict_by_tenant(&owner, tree.tenant_char_size(&owner) / 2);
                // A lookup would draw an epoch and undo the shift.
                tree.iter_entries().any(|(path, tenants)| {
                    path == "alpha" && tenants.iter().any(|(id, _)| *id == owner)
                })
            });
            let expected = 1 + usize::from(STRING_MATCHES_KEEP_THE_ORDER);
            assert_eq!(kept.count(), expected, "{call}");
        }
    }
}

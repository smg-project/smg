//! Reference exactness tests for `StringTree` and `TokenTree` (flat model: no nodes, page keys,
//! clocks, or locks).
//! Above-budget eviction asserts size falls, no entry or tenant is added, and per-tenant eviction
//! removes no other tenant, then adopts the tree's listing; eviction choice (clock-driven) and
//! ending size against `max_size` are not asserted.
//! One test per tree (process-wide clocks). Env: `KV_INDEX_TREE_CALLS` (1000),
//! `KV_INDEX_TREE_SEEDS` (3), `KV_INDEX_EXACTNESS_SEED` (base seed).
//! Also pins `ModelTrees`, `ReferenceIndexer`, and `TreeSnapshot` public-API invariants.

use std::{
    collections::{BTreeMap, BTreeSet},
    sync::Arc,
};

use kv_index::{
    snapshot::TreeSnapshot, ModelTrees, ReferenceIndexer, StoredBlock, StringMatchResult,
    StringTree, TenantId, TokenMatchResult, TokenTree,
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

    fn matched(&self, text: &[u32]) -> (usize, BTreeSet<String>) {
        let reach = self.reach(text);
        (reach, self.tenants_at(&text[..reach]))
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
    met: &mut Met,
) {
    let (matched, holders) = reference.matched(text);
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
                assert_answer(&at, production, &reference, &text, &answer, met);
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
                assert_answer(&at, production, &reference, &text, &answer, met);
                routed
            }
            52..=69 => {
                let answer = production.matched(&text);
                assert_answer(&at, production, &reference, &text, &answer, met);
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

#[test]
fn the_string_tree_answers_as_the_reference_at_every_call() {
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

    let chain_w1 = chain_blocks(10, 2);
    assert_ne!(chain_w1[0].seq_hash, chain_w1[1].seq_hash);
    assert_ne!(chain_w1[0].content_hash, chain_w1[1].content_hash);

    reference
        .apply_stored(1, &chain_w1, None)
        .expect("2-block chain store");
    assert_eq!(reference.worker_block_count(1), 2);
    assert_eq!(reference.worker_block_count(99), 0);

    reference.apply_removed(1, &[chain_w1[1].seq_hash]);
    assert_eq!(reference.worker_block_count(1), 1);

    reference.apply_removed(1, &[chain_w1[0].seq_hash]);
    assert_eq!(reference.worker_block_count(1), 0);

    let chain_w2 = chain_blocks(11, 2);
    reference
        .apply_stored(2, &chain_w2, None)
        .expect("second worker store");
    assert_eq!(reference.worker_block_count(2), 2);

    reference.apply_cleared(2);
    assert_eq!(reference.worker_block_count(2), 0);

    let chain_w3 = chain_blocks(12, 2);
    reference
        .apply_stored(3, &chain_w3, None)
        .expect("third worker store");
    assert_eq!(reference.worker_block_count(3), 2);

    reference.remove_worker(3);
    assert_eq!(reference.worker_block_count(3), 0);
}

#[test]
fn tree_snapshot_total_edge_bytes_sums_utf8_edge_lengths_across_round_trip() {
    let empty = TreeSnapshot::empty();
    assert_eq!(empty.node_count(), 0);
    assert_eq!(empty.total_edge_bytes(), 0);

    let empty_tree_snapshot = StringTree::new().snapshot();
    assert_eq!(empty_tree_snapshot.node_count(), 1);
    assert_eq!(empty_tree_snapshot.total_edge_bytes(), 0);

    let tree = StringTree::new();
    tree.insert_text("hello world", "w1");
    tree.insert_text("hello café", "w2");
    tree.insert_text("日本語", "w1");
    tree.insert_text("🚀✨", "w2");

    // Shared prefix "hello " splits once, leaving six nodes with 20 chars and 32 UTF-8 bytes.
    let expected_bytes =
        "hello ".len() + "world".len() + "café".len() + "日本語".len() + "🚀✨".len();
    assert_eq!(expected_bytes, 32);

    let snapshot = tree.snapshot();
    assert_eq!(snapshot.node_count(), 6);
    assert_eq!(snapshot.total_edge_bytes(), expected_bytes);

    let encoded = snapshot.to_bytes().expect("serialize snapshot");
    let decoded = TreeSnapshot::from_bytes(&encoded).expect("deserialize snapshot");
    assert_eq!(decoded, snapshot);
    assert_eq!(decoded.total_edge_bytes(), expected_bytes);

    let rebuilt = StringTree::from_snapshot(&decoded);
    let round_tripped = rebuilt.snapshot();
    assert_eq!(round_tripped.node_count(), 6);
    assert_eq!(round_tripped.total_edge_bytes(), expected_bytes);
    assert_eq!(
        rebuilt
            .match_prefix_with_counts("hello café")
            .matched_char_count,
        10
    );
    assert_eq!(
        rebuilt
            .match_prefix_with_counts("日本語")
            .matched_char_count,
        3
    );
    assert_eq!(
        rebuilt.match_prefix_with_counts("🚀✨").matched_char_count,
        2
    );
}

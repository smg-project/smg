//! Exactness harness: the string tree and the token tree against a reference of what they hold.
//!
//! The reference keeps a tree the plainest way, as entries: a text, and the tenants that stand
//! on it. An insert makes an entry of its text and of the point where its text leaves the
//! entries, and puts its tenant on its text and on every entry above it. The token tree holds
//! whole pages, so there both are at a page's edge: the text is cut to its whole pages, the
//! point is rounded down to one, and the reference takes nothing of a text under one page. A
//! match is the longest prefix the input shares with any entry, in whole pages in the token
//! tree, and its holders are the tenants on the shortest entry that reaches so far; a match of
//! nothing lists none. A tenant's size is summed over the entries it stands on past the empty
//! text. Nothing in it is a node, a page key, a clock or a lock.
//!
//! Seeded sequences of the trees' public calls run against each tree, each sequence on a new
//! tree: inserts, matches, the fused match and insert for a tenant given, for the tenant matched
//! and for none, evictions by tenant and by size, tenants removed whole and inserted again, and
//! the string tree's match of one tenant. The string tree's texts are built of characters of one
//! to four bytes, the two of each width past one beginning with the same byte, and are cut at
//! any character, the empty text among them. The token tree's are built of whole pages and of
//! loose tokens and cut at any token, so that they can end off a page's edge and under one
//! page; that tree runs at its default page and at a page of four. Every match's answer is
//! compared with the reference's, and a selector passed to the fused walk must run with that
//! answer; the entries and the sizes are compared before and after every eviction, after every
//! removal, every 32 calls and at a sequence's end.
//!
//! Which entry an eviction takes follows the trees' clocks, which the reference does not keep.
//! Of an eviction with something to take three things are held: the size falls, the tenant's or
//! the tree's; the tree's own listing adds no entry and no tenant to one; and an eviction by
//! tenant takes no other tenant off an entry. The reference then goes on from that listing. The
//! size an eviction ends at against its budget, and which entries leave, are not held.
//!
//! One test a tree: a tree's clock is one counter for the whole process, which a second test of
//! the same tree, run beside the first, would advance between the first's calls.
//! `KV_INDEX_TREE_CALLS` (default 1000 a seed) and `KV_INDEX_TREE_SEEDS` (default 3) scale a
//! test, and `KV_INDEX_EXACTNESS_SEED` is the base its seeds are derived from. A check that
//! fails inside a sequence names that sequence's seed, which is the base for the first sequence
//! alone: to see it again, run the test again with the same variables.

use std::{
    collections::{BTreeMap, BTreeSet},
    sync::Arc,
};

use kv_index::{StringMatchResult, StringTree, TenantId, TokenMatchResult, TokenTree};

mod common;
use common::Rng;

/// A text as the reference counts it, one unit a character of the string tree or a token of the
/// token tree.
type Text = Vec<u32>;
/// Every entry of a tree: its text, and the tenants that stand on it.
type Entries = BTreeMap<Text, BTreeSet<String>>;

/// What the string tree counts for a tenant on a node past the root beside the node's
/// characters (`StringTree::total_char_size`).
const NODE_WEIGHT: usize = 1024;
/// The most holders a match lists.
const HOLDERS_LISTED: usize = 8;
/// More tenants than a match lists.
const TENANTS: usize = 10;
/// Characters of one to four bytes; the two of each width past one begin with the same byte, so
/// the bytes of two texts can part inside a character.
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

/// The reference of one tree.
struct Reference {
    /// A tree holds a text in whole units of this many: one for the string tree, a page for the
    /// token tree.
    unit: usize,
    /// What an entry past the empty text counts for a tenant on it beside the units it adds to
    /// the entry above.
    weight: usize,
    /// The empty text is an entry from the start, and every insert puts its tenant on it.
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

    /// How far `text` runs along any entry, in whole units.
    fn reach(&self, text: &[u32]) -> usize {
        self.entries
            .keys()
            .map(|path| common_units(path, text) / self.unit * self.unit)
            .max()
            .unwrap_or(0)
    }

    /// The tenants on the shortest entry that starts with `prefix`; none where no entry does.
    fn tenants_at(&self, prefix: &[u32]) -> BTreeSet<String> {
        self.entries
            .iter()
            .filter(|(path, _)| path.starts_with(prefix))
            .min_by_key(|(path, _)| path.len())
            .map(|(_, tenants)| tenants.clone())
            .unwrap_or_default()
    }

    /// The longest entry above `path`, one that `path` starts with and is longer than; the
    /// empty text where there is none.
    fn above(&self, path: &[u32]) -> &[u32] {
        self.entries
            .keys()
            .filter(|above| above.len() < path.len() && path.starts_with(above))
            .max_by_key(|above| above.len())
            .map_or(&[], Vec::as_slice)
    }

    /// A match: how far `text` runs along the entries, and the tenants on the shortest entry
    /// that reaches so far, which is the empty text for a match of nothing.
    fn matched(&self, text: &[u32]) -> (usize, BTreeSet<String>) {
        let reach = self.reach(text);
        (reach, self.tenants_at(&text[..reach]))
    }

    /// A tenant's own match: how far `text` runs along the entries that hold `tenant` on
    /// themselves and on every entry above them, the empty text apart. It is not rounded to
    /// whole units: the string tree alone is asked.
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

    /// An insert: `tenant` stands on `text`, cut to whole units, and on every entry above it.
    /// Where the end of the cut text, or the point where it leaves the entries, is no entry
    /// yet, it becomes one, with the tenants of the shortest entry that passes through it, or
    /// with none.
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

    /// A tenant removed whole: it leaves every entry, the empty text too. An entry it leaves
    /// with no tenant and no entry below goes, and so does each entry above that is then in
    /// that state; the empty text stays. Reports whether the tenant stood on any entry.
    fn remove_tenant(&mut self, tenant: &str) -> bool {
        let stood: Vec<Text> = self
            .entries
            .iter_mut()
            .filter_map(|(path, tenants)| tenants.remove(tenant).then(|| path.clone()))
            .collect();
        let removed = !stood.is_empty();
        // The map's order reversed: an entry below is asked ahead of the one above it.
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

    /// The size of every tenant that holds something: for each entry it stands on past the
    /// empty text, the units past the entry above and the weight.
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

    /// After an eviction the reference takes what the tree lists, held to what an eviction may
    /// do: it adds no entry and no tenant to one, and where it names its tenant (`of`), no
    /// other leaves an entry.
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

/// A match as either tree answers it.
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

/// One tree, under the calls both trees have.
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

    /// Whether the reference takes an insert of `text`. It takes none of a text under one page
    /// of the token tree: the tree must hold nothing of it, and must not list its tenant for it.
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

    /// The fused walk that asks `select` for the tenant to insert for, with no path hash.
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

    /// The size the tree keeps for every tenant that holds something.
    fn sizes(&self) -> BTreeMap<String, usize> {
        let sizes = match self {
            Self::Text(tree) => tree.get_tenant_char_count(),
            Self::Tokens(tree) => tree.get_tenant_token_counts(),
        };
        sizes.into_iter().filter(|(_, size)| *size > 0).collect()
    }

    /// Every entry the tree lists, and the empty text, with no tenant unless the tree lists it.
    /// The string tree's snapshot names each node by its edge, a node ahead of its children,
    /// and keeps a node with no tenant; the token tree lists its entries that have a tenant.
    fn entries(&self) -> Entries {
        let mut entries = Entries::from([(Text::new(), BTreeSet::new())]);
        match self {
            Self::Text(tree) => {
                // The paths that are still owed children.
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

    /// A few units to build a text of: a character or two; a page of six, which are three pairs
    /// that part at their last token, or loose tokens, from one to a whole page of them: fewer
    /// than a page shift what follows against the pages.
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

    /// The five texts a run's texts start from: three to eight pieces, behind a part of the
    /// stem before, from nothing of it to the whole; the first has no stem before it.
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

    /// A text: empty, or a stem, whole or cut anywhere, with up to three pieces behind it.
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

/// What the runs of a test met: a corpus that stops covering one of these fails its test,
/// `texts_parting_inside_a_character` the string tree's alone.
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

/// Holds one answer of a tree to the reference's match of `text`, as the reference stands
/// ahead of the call.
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
    // The tenant named is one of the holders. A match of nothing names one of the tenants on
    // the empty text, but in the token tree none where the input has a page. Where there is
    // none to name, the name is `empty`.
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
    // The holders listed are holders, each once, all of them up to the most a match lists. A
    // match of nothing lists none.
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
        // Counted for the string tree: the input's next character and the entry's begin with
        // the same byte, so the two texts' bytes part inside a character.
        let first_byte = |unit: &u32| string_of(&[*unit]).bytes().next();
        if matches!(production, Production::Text(_))
            && text.get(matched).map(first_byte) == Some(first_byte(&entry[matched]))
        {
            met.texts_parting_inside_a_character += 1;
        }
    }
}

/// Holds what a tree lists and counts to the reference: every entry with its tenants, every
/// tenant's size and the total.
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

/// One seeded sequence of calls on one tree, every answer held to the reference.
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
        // The tenant this call inserts the text for, if it inserts.
        let inserted: Option<&str> = match op {
            0..=29 => {
                let answer = production.match_and_insert(&text, tenant);
                assert_answer(&at, production, &reference, &text, &answer, met);
                Some(tenant)
            }
            30..=51 => {
                // A request goes to the tenant its match names, or nowhere where that is none of
                // the run's tenants; one that matched nothing goes to `tenant`, or one time in
                // four nowhere.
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
                // The tree must equal the reference here, so that `take` below adopts only what
                // this eviction changed.
                assert_state(&at, production, &reference);
                // An eviction, of one tenant or of the tree, to nothing, a quarter, a half or
                // three quarters of its size, rounded down.
                let of = rng.chance(1, 2).then_some(tenant);
                let before = of.map_or_else(|| production.total(), |of| production.size_of(of));
                let max_size = before * rng.below(4) / 4;
                match of {
                    Some(of) => production.evict_tenant(of, max_size),
                    None => production.evict_to(max_size),
                }
                let after = of.map_or_else(|| production.total(), |of| production.size_of(of));
                // An eviction with a size above its budget must lower that size; any other must
                // leave it, and the state check below holds the tree to the reference as it
                // stood.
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

/// Every seed of a test: `run` it on a new tree, then hold the corpus to what it must cover.
fn run_seeds(label: &str, tree: impl Fn() -> Production, inside_a_character: bool) {
    let calls = env_or("KV_INDEX_TREE_CALLS", 1000) as usize;
    let seeds = env_or("KV_INDEX_TREE_SEEDS", 3);
    let base = env_or("KV_INDEX_EXACTNESS_SEED", 20261219);
    let mut met = Met::default();
    for seed in 0..seeds {
        let seed = base.wrapping_add(seed.wrapping_mul(0x9e37));
        run(&tree(), seed, calls, label, &mut met);
    }
    // Reached only once every check of every sequence held.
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

/// At the default page and at a page of four.
#[test]
fn the_token_tree_answers_as_the_reference_at_every_call() {
    run_seeds("token tree", || Production::Tokens(TokenTree::new()), false);
    run_seeds(
        "token tree, a page of four",
        || Production::Tokens(TokenTree::with_config(4, Default::default())),
        false,
    );
}

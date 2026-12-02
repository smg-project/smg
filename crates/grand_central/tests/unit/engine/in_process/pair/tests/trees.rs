//! A pair's sides inside the token trees their host lends, a tree a side:
//! what a side reads there and stores, a side in its tree beside one in
//! the record, the requests that walk no tree, and the entry asked for
//! once a decision.
//!
//! The gateway's own selection asks each side's policy object in turn
//! (`pair_pass`, `model_gateway/src/routers/common/placement.rs`), and a
//! `cache_aware` object keeps trees of its own: a side is decided in one
//! walk of its tree, which stores the request for the worker picked
//! (`select_worker_with_tokens`, `model_gateway/src/policies/cache_aware.rs`).
//!
//! That selection was read for these cases on main `3b2e8fa29`, in
//! `model_gateway/src`: `pair_pass` at `routers/common/placement.rs:2861`
//! (no prefill with an open partner, and neither policy asked, `:2942`;
//! the prefills' policy asked `:3068`; a prefill at its admission limit
//! refused behind that store `:3092`; the decodes' policy asked `:3130`)
//! and `decode_again` at `:2795`; `select_worker_with_tokens` at
//! `policies/cache_aware.rs:3394`, its one walk at `:3425`; and
//! `select_sticky` at `policies/registry.rs:809`.

use std::{
    borrow::Cow,
    sync::{
        atomic::{AtomicBool, Ordering},
        OnceLock,
    },
};

use kv_index::TokenTree;

use super::{affinity::kept_document, *};
use crate::engine::{
    in_process::{
        lent_trees::{tests::Host as TreesHost, EngineCaches, LentTrees},
        membership::tests::Registry,
    },
    TokenKey,
};

/// What the trees of a prompt no side stored hold of it, a side.
const NOBODY: [Vec<String>; 2] = [Vec::new(), Vec::new()];

/// A host that keeps a token tree for a side of the model's pair, of the
/// prompts it sent to that side's workers, and lends it for that side's
/// phase alone, and none while `lends` is off. The crate's own owner of
/// lent trees lends a tree a side the same way, and a gateway lends
/// through it (`EngineCaches::token_tree`,
/// `crates/grand_central/src/engine/in_process/lent_trees.rs`).
struct SideTrees {
    trees: [Option<Arc<TokenTree>>; 2],
    index: Option<Arc<ChainIndex>>,
    lends: AtomicBool,
}

impl overlap::CacheIndexes for SideTrees {
    fn index(&self, _: &str) -> Option<Arc<dyn overlap::CacheIndex>> {
        let index = self.index.as_ref()?;
        Some(Arc::clone(index) as Arc<dyn overlap::CacheIndex>)
    }

    fn block_size(&self, _: &str) -> Option<u32> {
        Some(16)
    }

    fn token_tree(&self, _: &str, phase: Phase) -> Option<Arc<TokenTree>> {
        if !self.lends.load(Ordering::Relaxed) {
            return None;
        }
        match phase {
            Phase::Prefill => self.trees[0].clone(),
            Phase::Decode => self.trees[1].clone(),
            Phase::Single | Phase::Encode => None,
        }
    }
}

/// A pair's request whose host names its entry in a token tree, its
/// prompt's token ids behind a marker of `marker` ids, where `named`,
/// and sends it to the pick's first target, where `sends`. It keeps the
/// pages it was asked its entry by.
struct Entered<'a> {
    asks: Asks<'a>,
    tokens: &'a [u32],
    marker: usize,
    named: bool,
    sends: bool,
    asked: Mutex<Vec<usize>>,
}

impl RequestMaker for Entered<'_> {
    fn model(&self) -> &str {
        self.asks.model()
    }

    fn make<'w>(&'w self, spec: &'w AppliedSpec) -> Request<'w> {
        self.asks.make(spec)
    }

    fn token_key(&self, page: usize) -> Option<TokenKey<'_>> {
        self.asked.lock().push(page);
        self.named.then_some(TokenKey {
            tokens: Cow::Borrowed(self.tokens),
            marker: self.marker,
        })
    }

    fn sends_to(&self, _: &Target) -> bool {
        self.sends
    }
}

impl LendsLists for Entered<'_> {
    fn workers(&self) -> WorkerLists<'_> {
        self.asks.workers()
    }
}

/// The token ids of a prompt of `blocks` whole blocks of sixteen tokens,
/// counted from `first`.
fn tokens(first: u32, blocks: u32) -> Vec<u32> {
    (first..first + 16 * blocks).collect()
}

/// The stock pair document with `cache_aware` on both sides.
fn aware() -> PolicySpec {
    PolicySpec::pair_presets("cache_aware", "cache_aware").expect("the pair presets")
}

/// A host of four workers a side whose host lends the token trees of
/// `trees`, the prefills' first: none for a side it lends no tree.
struct Lent {
    host: Host,
    trees: [Option<Arc<TokenTree>>; 2],
    /// What the host lends: a case turns its lending off and on.
    lender: Arc<SideTrees>,
}

impl Lent {
    /// Under `cache_aware` on both sides, with a tree of that many tokens
    /// a page for each side `pages` names, and no index of cache events.
    fn of(pages: [Option<usize>; 2]) -> Self {
        Self::under(aware(), pages, None)
    }

    /// [`Self::of`] under `document`, beside the host's `index`.
    fn under(
        document: PolicySpec,
        pages: [Option<usize>; 2],
        index: Option<Arc<ChainIndex>>,
    ) -> Self {
        let host = host_of(document, 4, 4);
        let tree = |page| Arc::new(TokenTree::with_config(page, Default::default()));
        let trees = pages.map(|page| page.map(tree));
        let lender = Arc::new(SideTrees {
            trees: trees.clone(),
            index,
            lends: AtomicBool::new(true),
        });
        let lends = Arc::clone(&lender) as Arc<dyn overlap::CacheIndexes>;
        host.engine.affinity().set_indexes(lends);
        Self {
            host,
            trees,
            lender,
        }
    }

    /// Runs `ask` over a request of the prompt `tokens` that draws by
    /// `seed`, as `turn` leaves its maker: what `ask` answers, and the
    /// pages the maker was asked its entry by.
    fn asked<R>(
        &self,
        tokens: &[u32],
        seed: u64,
        turn: impl FnOnce(&mut Entered<'_>),
        ask: impl FnOnce(&Host, &Entered<'_>) -> R,
    ) -> (R, Vec<usize>) {
        let spec = self.host.engine.spec();
        let seeds = HashSeeds::PLAIN;
        let hashes = PromptHashes::under_document(&spec, Some(16), Some(tokens), None, seeds);
        self.asked_of(&hashes, tokens, seed, turn, ask)
    }

    /// [`Self::asked`] for a request its host hashed as `hashes`: by its
    /// token ids, or by its text.
    fn asked_of<R>(
        &self,
        hashes: &PromptHashes,
        tokens: &[u32],
        seed: u64,
        turn: impl FnOnce(&mut Entered<'_>),
        ask: impl FnOnce(&Host, &Entered<'_>) -> R,
    ) -> (R, Vec<usize>) {
        let classes = every(self.host.prefills.len(), self.host.decodes.len() as u32);
        let mut asks = self.host.asks(&classes, false);
        // The prompt's own size, as its hashing counts it.
        asks.0.facts = RequestFacts {
            seed,
            prompt_tokens: 0,
            ..facts()
        };
        hashes.write_to(&mut asks.0.facts);
        let mut maker = Entered {
            asks,
            tokens,
            marker: 0,
            named: true,
            sends: true,
            asked: Mutex::default(),
        };
        turn(&mut maker);
        let answer = ask(&self.host, &maker);
        (answer, maker.asked.into_inner())
    }

    /// The pair a decision alone of the prompt `tokens` picks under the
    /// draw `seed`, and the pages its maker was asked by.
    fn decide(&self, tokens: &[u32], seed: u64) -> ((usize, usize), Vec<usize>) {
        self.asked(tokens, seed, |_| {}, alone)
    }

    /// The addresses each side's tree holds the prompt `tokens` whole
    /// for, the prefills' first: none for a side that is lent no tree.
    fn holders(&self, tokens: &[u32]) -> [Vec<String>; 2] {
        self.trees.each_ref().map(|tree| {
            let found = tree
                .as_ref()
                .map(|tree| tree.match_prefix_with_counts(tokens));
            let whole = found.filter(|found| found.matched_token_count == tokens.len());
            let holders = whole.map(|found| found.matched_tenants);
            let holders = holders.unwrap_or_default();
            holders.iter().map(|holder| holder.to_string()).collect()
        })
    }

    /// The workers the engine's own record of sent prefixes holds a place
    /// for, in the order of their ids.
    fn recorded(&self) -> Vec<WorkerId> {
        let held = self.host.engine.affinity().held();
        let mut held: Vec<WorkerId> = held.into_iter().flat_map(|(_, workers)| workers).collect();
        held.sort_unstable();
        held
    }

    /// The address and the id of the worker at each place of `pair`.
    fn workers(&self, pair: (usize, usize)) -> [(String, WorkerId); 2] {
        let of = |worker: &Arc<dyn Worker>| (worker.url().to_owned(), worker_id(worker.as_ref()));
        [
            of(&self.host.prefills[pair.0]),
            of(&self.host.decodes[pair.1]),
        ]
    }
}

/// The pair a decision alone picks for `maker`'s request: the engine's
/// entry that takes no lease.
fn alone(host: &Host, maker: &Entered<'_>) -> (usize, usize) {
    let decided = host.engine.decide_without_lease(maker, Instant::now());
    host.picked(&decided.expect("a decision").0)
}

/// A prompt sent to a pair whose host lends a tree a side is stored in
/// each side's own tree for that side's worker, and in neither for the
/// other's: the prompt's next decisions read it there and go to that pair
/// under any draw. The entry is asked for once a decision, by the trees'
/// page, and the engine's own record of sent prefixes takes nothing.
/// Prompts nobody was sent are placed by their draws, on more than one
/// pair. The gateway's own selection keeps a tree a side the same way:
/// each side's policy walks its own tree and stores the request there for
/// the worker it selects (`select_worker_with_tokens`,
/// `model_gateway/src/policies/cache_aware.rs`).
#[test]
fn a_prompt_sent_to_a_pair_is_kept_in_each_sides_own_tree() {
    let lent = Lent::of([Some(16); 2]);
    let sent = tokens(1_000, 4);
    let (first, pages) = lent.decide(&sent, 1);
    assert_eq!(pages, [16], "asked once, by the trees' page");
    let [(prefill, _), (decode, _)] = lent.workers(first);
    assert_eq!(lent.holders(&sent), [vec![prefill], vec![decode]]);
    for seed in 2..34 {
        let (again, pages) = lent.decide(&sent, seed);
        assert_eq!((again, pages.as_slice()), (first, &[16][..]), "seed {seed}");
    }
    assert_eq!(lent.recorded(), [], "a side in its tree writes no record");
    // The pick states what its prefill holds, in the request's blocks, as
    // under a host that lends no tree.
    let (stated, _) = lent.asked(
        &sent,
        34,
        |_| {},
        |host, maker| {
            let decided = host.engine.decide_without_lease(maker, Instant::now());
            let pick = *decided.expect("a decision").0.pick().expect("a pick");
            pick.overlap()
        },
    );
    assert_eq!((stated.blocks, stated.of), (4, 4));
    let fresh: BTreeSet<(usize, usize)> = (0..32_u32)
        .map(|at| {
            lent.decide(&tokens(100_000 + 1_000 * at, 4), u64::from(at))
                .0
        })
        .collect();
    assert!(fresh.len() > 1, "{fresh:?}");
}

/// A side's match is counted behind its key's marker: the ids a host
/// puts ahead of a prompt in its trees' keys are no part of the prompt.
/// A prompt sent as four blocks behind a marker of one block is held as
/// four blocks of its next turn's eight, and the pick states so.
#[test]
fn a_sides_match_is_counted_behind_its_keys_marker() {
    let lent = Lent::of([Some(16); 2]);
    let spec = lent.host.engine.spec();
    let keyed = |blocks| [tokens(7, 1), tokens(1_000, blocks)].concat();
    let stated = |key: &[u32], seed| {
        // The request is hashed and sized by its prompt alone.
        let (prompt, seeds) = (Some(&key[16..]), HashSeeds::PLAIN);
        let hashes = PromptHashes::under_document(&spec, Some(16), prompt, None, seeds);
        let marked = |maker: &mut Entered<'_>| maker.marker = 16;
        let overlap = |host: &Host, maker: &Entered<'_>| {
            let decided = host.engine.decide_without_lease(maker, Instant::now());
            let pick = *decided.expect("a decision").0.pick().expect("a pick");
            pick.overlap()
        };
        lent.asked_of(&hashes, key, seed, marked, overlap).0
    };
    let first = stated(&keyed(4), 1);
    assert_eq!((first.blocks, first.of), (0, 4), "nobody was sent it");
    let next = stated(&keyed(8), 2);
    assert_eq!((next.blocks, next.of), (4, 8));
}

/// A side walks its tree whatever the profile a request of its phase asked
/// alone is named: under profiles that are named no row, each handed its
/// column whole, the list's table asks for the side's tree all the same,
/// and a prompt sent to a pair is stored in each side's tree.
#[test]
fn a_side_whose_profile_is_named_no_row_walks_its_tree_too() {
    use crate::document::spec::{ScoreStage, WarmupSliceParams};

    let mut document = aware();
    // A second warm-up stage that rules by another window: no one ruling
    // names a profile's warming rows, so it is named no row.
    for profile in document.profiles.values_mut() {
        let stage = WarmupSliceParams {
            weight: 1.0,
            secs: Some(7),
            ..WarmupSliceParams::default()
        };
        profile.score.push(ScoreStage::WarmupSlice(stage).into());
    }
    let lent = Lent::under(document, [Some(16); 2], None);
    let spec = lent.host.engine.spec();
    for side in [Phase::Prefill, Phase::Decode] {
        assert_eq!(spec.engine().affinity_rows_cap(MODEL, side), 0, "{side:?}");
    }
    let sent = tokens(1_000, 4);
    let (first, asked) = lent.decide(&sent, 1);
    assert_eq!(asked, [16]);
    let [(prefill, _), (decode, _)] = lent.workers(first);
    assert_eq!(lent.holders(&sent), [vec![prefill], vec![decode]]);
    assert_eq!(lent.recorded(), []);
}

/// A side whose own profile reads no sent prefix walks no tree, though its
/// list's table holds one: a binding of the decode phase alone under
/// `cache_aware` is listed ahead of a pair whose sides take turns, so the
/// decodes' table asks for the tree of a decode request asked alone. The
/// pair's decode side is not decided inside it: the maker is asked for no
/// entry, and the tree stores nothing.
#[test]
fn a_side_whose_own_profile_reads_no_sent_prefix_walks_no_tree() {
    let pair = PolicySpec::pair_presets("round_robin", "round_robin");
    let mut document = pair.expect("the pair presets");
    let stock = PolicySpec::preset("cache_aware").expect("a preset");
    let mut ahead = stock.bindings[0].clone();
    ahead.matcher.phase = vec![Phase::Decode];
    ahead.profile = Some("ahead".into());
    document.bindings.insert(0, ahead);
    let aware = stock.profiles.into_values().next();
    document
        .profiles
        .insert("ahead".into(), aware.expect("the preset's profile"));
    let lent = Lent::under(document, [Some(16); 2], None);
    let spec = lent.host.engine.spec();
    assert!(!spec.engine().side_reads_sent(MODEL, Phase::Decode));
    assert!(spec.engine().reads_sent_for(MODEL, Phase::Decode));
    let sent = tokens(1_000, 4);
    let (_, asked) = lent.decide(&sent, 1);
    assert!(asked.is_empty(), "no entry is asked for: {asked:?}");
    assert_eq!(lent.holders(&sent), NOBODY);
}

/// A pair's request of text reads the record of sent prefixes on both
/// sides, whatever its host lends: a side walks its token tree for a
/// request hashed by token blocks alone, and the maker is asked for no
/// entry. The gateway's own selection reads a side's string tree for such
/// a request (`select_worker_with_text`,
/// `model_gateway/src/policies/cache_aware.rs`): a side's string tree is
/// not read here yet.
#[test]
fn a_pairs_request_of_text_reads_the_record_on_both_sides() {
    let lent = Lent::of([Some(16); 2]);
    let spec = lent.host.engine.spec();
    let said: String = (0..4).map(|at| format!("{:<64}", 1_000 + at)).collect();
    let seeds = HashSeeds::PLAIN;
    let hashes = PromptHashes::under_document(&spec, Some(16), None, Some(&said), seeds);
    let ids = tokens(1_000, 4);
    let of_text = |seed| lent.asked_of(&hashes, &ids, seed, |_| {}, alone);
    let (first, asked) = of_text(1);
    assert!(asked.is_empty(), "no entry is asked for: {asked:?}");
    assert_eq!(lent.holders(&ids), NOBODY);
    let [(_, prefill), (_, decode)] = lent.workers(first);
    assert_eq!(lent.recorded(), [prefill, decode]);
    for seed in 2..18 {
        assert_eq!(of_text(seed).0, first, "seed {seed}");
    }
}

/// A conversation longer than the record keeps returns to its pair inside
/// its sides' trees. A request carries its first 256 block hashes, so the
/// record of sent prefixes holds that much of a prompt of 1,024 blocks: a
/// quarter, under the share a match needs. A tree holds the prompt whole,
/// as the gateway's own selection matches it whole
/// (`select_worker_with_tokens`,
/// `model_gateway/src/policies/cache_aware.rs`).
#[test]
fn a_long_conversation_returns_to_its_pair_inside_its_sides_trees() {
    let long = tokens(1_000, 1_024);
    let lent = Lent::of([Some(16); 2]);
    let first = lent.decide(&long, 1).0;
    for seed in 2..18 {
        assert_eq!(lent.decide(&long, seed).0, first, "seed {seed}");
    }
    let recorded = Lent::of([None; 2]);
    let pairs: BTreeSet<(usize, usize)> =
        (1..18).map(|seed| recorded.decide(&long, seed).0).collect();
    assert!(pairs.len() > 1, "by the record: {pairs:?}");
}

/// The two sides answer apart: where the host lends one side a tree, that
/// side is decided inside it and the other reads and writes the record,
/// as on a host that lends none. The prompt goes to its pair again under
/// any draw.
#[test]
fn a_side_in_its_tree_stands_beside_a_side_in_the_record() {
    for walks in [0, 1] {
        let mut pages = [None; 2];
        pages[walks] = Some(16);
        let lent = Lent::of(pages);
        let sent = tokens(1_000, 4);
        let (first, asked) = lent.decide(&sent, 1);
        assert_eq!(asked, [16], "side {walks}");
        let workers = lent.workers(first);
        let mut holders = [vec![], vec![]];
        holders[walks] = vec![workers[walks].0.clone()];
        assert_eq!(lent.holders(&sent), holders, "side {walks}");
        assert_eq!(lent.recorded(), [workers[1 - walks].1], "side {walks}");
        for seed in 2..18 {
            assert_eq!(
                lent.decide(&sent, seed).0,
                first,
                "side {walks}, seed {seed}"
            );
        }
    }
}

/// A request whose host names no entry walks no tree: both sides read and
/// write the record, as on main, and the maker is asked once.
#[test]
fn a_request_that_names_no_entry_reads_the_record_on_both_sides() {
    let lent = Lent::of([Some(16); 2]);
    let sent = tokens(1_000, 4);
    let unnamed = |seed| lent.asked(&sent, seed, |maker| maker.named = false, alone);
    let (first, asked) = unnamed(1);
    assert_eq!(asked, [16], "asked once, and it names none");
    assert_eq!(lent.holders(&sent), NOBODY);
    let [(_, prefill), (_, decode)] = lent.workers(first);
    assert_eq!(lent.recorded(), [prefill, decode]);
    for seed in 2..18 {
        assert_eq!(unnamed(seed).0, first, "seed {seed}");
    }
    // The decision that asks for a tree and walks none reads the same
    // pairs, seed by seed, as the decision over two columns under a host
    // that lends none: a prompt nobody was sent, then the same again.
    let (lends, unlent) = (Lent::of([Some(16); 2]), Lent::of([None; 2]));
    for at in 0..32_u32 {
        let fresh = tokens(100_000 + 1_000 * at, 4);
        let pair = |host: &Lent, seed| {
            let (pair, _) = host.asked(&fresh, seed, |maker| maker.named = false, alone);
            pair
        };
        for seed in [u64::from(at), u64::from(at) + 1_000] {
            assert_eq!(pair(&lends, seed), pair(&unlent, seed), "seed {seed}");
        }
    }
}

/// A tree a host lends late is walked behind the table that finds it: a
/// list's word of its side's trees is as old as its last table. Lent no
/// tree, a pair reads the record. The decision that reads the first
/// table lent a tree still reads the record, and the next is decided
/// inside the trees. A host that lends from its start meets no such
/// step, and the gateway's own selection keeps its trees from its start.
#[test]
fn a_tree_lent_late_is_walked_behind_the_table_that_finds_it() {
    let lent = Lent::of([Some(16); 2]);
    lent.lender.lends.store(false, Ordering::Relaxed);
    let sent = tokens(1_000, 4);
    let start = Instant::now();
    let at = |secs: u64| {
        move |host: &Host, maker: &Entered<'_>| {
            let now = start + Duration::from_secs(secs);
            let decided = host.engine.decide_without_lease(maker, now);
            host.picked(&decided.expect("a decision").0)
        }
    };
    let (first, asked) = lent.asked(&sent, 1, |_| {}, at(0));
    assert!(asked.is_empty(), "no tree is lent: {asked:?}");
    let [(_, prefill), (_, decode)] = lent.workers(first);
    assert_eq!(lent.recorded(), [prefill, decode]);
    // The host lends its trees, and each list's table is read anew two
    // seconds on: the words the tables before left sent that decision
    // over its two columns.
    lent.lender.lends.store(true, Ordering::Relaxed);
    let (again, asked) = lent.asked(&sent, 2, |_| {}, at(2));
    assert_eq!(again, first, "by the record still");
    assert!(asked.is_empty(), "{asked:?}");
    assert_eq!(lent.holders(&sent), NOBODY);
    // The next is decided inside the trees, which hold nothing yet: it
    // is asked its entry, and each tree stores it for the pair's worker.
    let (inside, asked) = lent.asked(&sent, 3, |_| {}, at(2));
    assert_eq!(asked, [16]);
    let [(prefill, _), (decode, _)] = lent.workers(inside);
    assert_eq!(lent.holders(&sent), [vec![prefill], vec![decode]]);
}

/// Under a model whose index of cache events holds a block no side walks
/// a tree: the side reads the index and the record, as on main, and the
/// maker is not asked for its entry. The index here holds a block for a
/// worker of neither list, so the record speaks for every worker. So
/// under sides that read sent prefixes alone too, whose tables ask for a
/// tree beside the index: a request of their phase asked alone is decided
/// inside it, and a pair's side is not.
#[test]
fn a_side_under_an_index_that_holds_a_block_walks_no_tree() {
    use crate::document::spec::{AffinitySource, ScoreSpec, ScoreStage};

    let mut alone = aware();
    for stage in alone.profiles.values_mut().flat_map(|side| &mut side.score) {
        if let ScoreSpec::Params(ScoreStage::PrefixAffinity(prefix)) = stage {
            prefix.source = Some(AffinitySource::Predictor);
        }
    }
    for (document, tree_alone) in [(aware(), false), (alone, true)] {
        let lent = Lent::under(document, [Some(16); 2], Some(another_workers_block()));
        let spec = lent.host.engine.spec();
        let reads = spec.engine().reads_tree_alone_for(MODEL, Phase::Prefill);
        assert_eq!(reads, tree_alone);
        let sent = tokens(1_000, 4);
        let (first, asked) = lent.decide(&sent, 1);
        assert!(asked.is_empty(), "no entry is asked for: {asked:?}");
        assert_eq!(lent.holders(&sent), NOBODY);
        let [(_, prefill), (_, decode)] = lent.workers(first);
        assert_eq!(lent.recorded(), [prefill, decode]);
    }
}

/// An index of cache events that holds a block for a worker of no list.
fn another_workers_block() -> Arc<ChainIndex> {
    let index = Arc::new(ChainIndex::new());
    let number = index.intern_worker("grpc://elsewhere:9000");
    let content_hash = ContentHash(7);
    let blocks: Vec<StoredBlock> = request_prefix_hashes(&[content_hash])
        .into_iter()
        .map(|seq_hash| StoredBlock {
            seq_hash,
            content_hash,
        })
        .collect();
    let stored = index.apply_stored(
        number.expect("a number"),
        &blocks,
        None,
        &mut ChainBlockMap::new(),
    );
    stored.expect("the block is stored");
    index
}

/// A request its caller sends to none of the pick's targets is stored in
/// no tree, as a single request's is stored in none. The gateway's own
/// selection stores at its selection, whether or not the request is then
/// sent: a prefill at its admission limit is refused behind its policy's
/// store (`pair_pass`, `model_gateway/src/routers/common/placement.rs`).
#[test]
fn a_request_sent_to_no_target_is_stored_in_no_tree() {
    let lent = Lent::of([Some(16); 2]);
    let sent = tokens(1_000, 4);
    let (_, asked) = lent.asked(&sent, 1, |maker| maker.sends = false, alone);
    assert_eq!(asked, [16]);
    assert_eq!(lent.holders(&sent), NOBODY);
    assert_eq!(lent.recorded(), []);
}

/// A request its decision sheds is stored in no tree: with no decode
/// ready the pair names no target, and neither side's tree holds the
/// prompt. The gateway's own selection stores nothing there either: it
/// finds no prefill with an open partner and asks neither side's policy
/// (`pair_pass`, `model_gateway/src/routers/common/placement.rs`).
#[test]
fn a_request_that_is_shed_is_stored_in_no_tree() {
    let lent = Lent::of([Some(16); 2]);
    for decode in lent.host.decodes.iter() {
        decode.set_status(WorkerStatus::NotReady);
    }
    let sent = tokens(1_000, 4);
    let shed = |host: &Host, maker: &Entered<'_>| {
        let decided = host.engine.decide_without_lease(maker, Instant::now());
        decided.expect("a decision").0.pick().is_none()
    };
    let (shed, asked) = lent.asked(&sent, 1, |_| {}, shed);
    assert!(shed, "no decode is ready");
    assert_eq!(asked, [16], "the walk the decision is made inside asks it");
    assert_eq!(lent.holders(&sent), NOBODY);
    assert_eq!(lent.recorded(), []);
}

/// A side its binding's sessions rule placed alone and keeps from the
/// profile stores nothing in its tree: a key's pin is followed, and the
/// prompt that followed it is in neither tree. Under the rule's default
/// word the request is the profile's own, and each tree stores it for
/// the pinned worker. A gateway's sticky map hands a request it places to
/// no policy, so no tree of the policy's stores it (`select_sticky`,
/// `model_gateway/src/policies/registry.rs`).
#[test]
fn a_side_the_sessions_rule_keeps_from_the_profile_is_stored_in_no_tree() {
    for kept in [RulePlaced::Untold, RulePlaced::Told] {
        let document = kept_document("cache_aware", Assignment::Delegate, kept);
        let lent = Lent::under(document, [Some(16); 2], None);
        let keyed = |maker: &mut Entered<'_>| {
            maker.asks.0.facts.session_key = Identity::hashed(500);
        };
        // The key is pinned by its first request, and its next follows
        // the pin.
        let (pinned, _) = lent.asked(&tokens(1_000, 4), 1, keyed, alone);
        let sent = tokens(2_000, 4);
        let (followed, _) = lent.asked(&sent, 2, keyed, alone);
        assert_eq!(followed, pinned, "{kept:?}");
        let [(prefill, _), (decode, _)] = lent.workers(pinned);
        let stored = match kept {
            RulePlaced::Told => [vec![prefill], vec![decode]],
            _ => [vec![], vec![]],
        };
        assert_eq!(lent.holders(&sent), stored, "{kept:?}");
    }
}

/// The decode asked again walks the decodes' tree alone: behind a held
/// prefill that is not the prompt's, it goes to the decode the prompt was
/// sent to and writes nothing in the prefills' tree. A prompt nobody was
/// sent is stored there for the decode it takes, and in the decodes' tree
/// alone. The gateway's own selection asks no decode again
/// (`decode_again`, `model_gateway/src/routers/common/placement.rs`): the
/// rule is the record's of main.
///
/// No case holds what that call's decision is handed as the prefills'
/// rows, since no decision of a decode asked again reads them: the engine
/// asks the pair's pools for the decode side alone there
/// (`Engine::decide_decode`, and the decode's shadow beside it), and the
/// pair states what its prefill holds at a first decision alone.
#[test]
fn the_decode_asked_again_walks_the_decodes_tree_alone() {
    let lent = Lent::of([Some(16); 2]);
    let sent = tokens(1_000, 4);
    let first = lent.decide(&sent, 1).0;
    let other = (first.0 + 1) % 4;
    let held = prefill_alone(worker_id(lent.host.prefills[other].as_ref()));
    let again = |tokens: &[u32], seed| {
        lent.asked(
            tokens,
            seed,
            |_| {},
            |host, maker| {
                let decided = host
                    .engine
                    .decide_decode_without_lease(maker, &held, Instant::now());
                host.picked(&decided.expect("a decision"))
            },
        )
    };
    let [(prefill, _), (decode, _)] = lent.workers(first);
    for seed in 2..10 {
        let (pair, asked) = again(&sent, seed);
        assert_eq!((pair, asked.as_slice()), ((other, first.1), &[16][..]));
    }
    assert_eq!(lent.holders(&sent), [vec![prefill], vec![decode]]);
    let unsent = tokens(9_000, 4);
    let ((_, took), _) = again(&unsent, 1);
    let took = lent.host.decodes[took].url().to_owned();
    assert_eq!(lent.holders(&unsent), [vec![], vec![took]]);
    assert_eq!(lent.recorded(), []);
}

/// The entry is asked for once a decision, so of two trees of two pages
/// one is walked: the prefills', the side asked first, and the decode
/// side reads and writes the record. Where the prefills are lent no tree
/// the decodes' is asked by its own page and walked.
#[test]
fn of_two_trees_of_two_pages_the_side_asked_first_walks() {
    let sent = tokens(1_000, 4);
    let lent = Lent::of([Some(16), Some(32)]);
    let (first, asked) = lent.decide(&sent, 1);
    assert_eq!(asked, [16], "asked once");
    let [(prefill, _), (_, decode)] = lent.workers(first);
    assert_eq!(lent.holders(&sent), [vec![prefill], vec![]]);
    assert_eq!(lent.recorded(), [decode]);
    for seed in 2..18 {
        assert_eq!(lent.decide(&sent, seed).0, first, "seed {seed}");
    }
    let lent = Lent::of([None, Some(32)]);
    let (first, asked) = lent.decide(&sent, 1);
    assert_eq!(asked, [32], "the decodes' page");
    let [(_, prefill), (decode, _)] = lent.workers(first);
    assert_eq!(lent.holders(&sent), [vec![], vec![decode]]);
    assert_eq!(lent.recorded(), [prefill]);
}

/// The leasing entries hand the maker's entry as the decisions alone do:
/// a guard's first decision stores the prompt in each side's tree, and
/// its decode call, asked again behind the held prefill, goes to the
/// prompt's decode. Each decision asks the maker once.
#[test]
fn the_leasing_entries_walk_the_sides_trees_too() {
    let lent = Lent::of([Some(16); 2]);
    let sent = tokens(1_000, 4);
    let now = Instant::now();
    let ((first, again), asked) = lent.asked(
        &sent,
        1,
        |maker| maker.asks.0.constraints.decode_later = true,
        |host, maker| {
            let guard = DecisionGuard::decide_under(&host.engine, GatewayId::LOCAL, maker, now);
            let mut guard = guard.expect("a decision");
            let first = host.picked(guard.decision());
            guard.dispatched(now);
            let again = *guard.decide_decode_under(maker, now).expect("a decision");
            (first, host.picked(&again))
        },
    );
    assert_eq!(asked, [16, 16], "once a decision");
    assert_eq!(again, first, "the prompt's decode");
    let [(prefill, _), (decode, _)] = lent.workers(first);
    assert_eq!(lent.holders(&sent), [vec![prefill], vec![decode]]);
    assert_eq!(lent.recorded(), []);
}

/// The crate's own owner of the lent trees over a case's host.
type Owner = LentTrees<TreesHost>;

/// A host of four workers a side under `document`, whose engine reads the
/// crate's own owner of the lent trees through the one object a host
/// hands it ([`EngineCaches`]), with no index of cache events behind it:
/// what a gateway's engine reads. The owner is made as a gateway makes
/// it, by the document's own word that it reads sent prefixes
/// ([`LentTrees::under`]). The host stands in a [`Lent`] for its asks:
/// that one's own lender lends nothing here, and it holds no tree until a
/// case reads the owner's.
fn owned(document: PolicySpec) -> (Lent, Arc<Owner>, Arc<dyn overlap::CacheIndexes>) {
    let host = host_of(document.clone(), 4, 4);
    let spec = host.engine.spec();
    let reads = spec.needs().sent_prefixes;
    assert!(
        reads,
        "the document reads sent prefixes: its host makes the owner"
    );
    let cell = Arc::new(OnceLock::new());
    let followed = Owner::under(&cell, document, reads, spec.block_size(), &Registry::new());
    assert!(followed.is_none(), "no owner stood before");
    let owner = Arc::clone(cell.get().expect("the owner"));
    let caches = EngineCaches::<SideTrees, TreesHost>::of(None, cell, false);
    let caches = Arc::new(caches.expect("the trees")) as Arc<dyn overlap::CacheIndexes>;
    host.engine.affinity().set_indexes(Arc::clone(&caches));
    let lender = Arc::new(SideTrees {
        trees: [None, None],
        index: None,
        lends: AtomicBool::new(false),
    });
    let lent = Lent {
        host,
        trees: [None, None],
        lender,
    };
    (lent, owner, caches)
}

/// The crate's own owner of the lent trees lends each side of a pair a
/// token tree of the side's own. Under the stock pair document, whose
/// sides alone read sent prefixes, a prompt sent to a pair is stored in
/// the prefills' tree for the pair's prefill and in the decodes' tree for
/// its decode, and in neither for the other's worker. The owner made a
/// map a side for them, at the sides' asks. The entry is asked for once,
/// by the owner's page. The tree of the model's single requests holds
/// nothing, and the engine's own record of sent prefixes takes nothing.
/// The prompt's next decisions read it in the sides' trees and go to that
/// pair under any draw.
#[test]
fn the_crates_own_owner_lends_each_side_of_a_pair_its_tree() {
    let (mut lent, owner, caches) = owned(aware());
    assert_eq!(owner.side_maps(), 0, "no side asked yet");
    let sent = tokens(1_000, 4);
    let (first, pages) = lent.decide(&sent, 1);
    assert_eq!(pages, [16], "asked once, by the owner's page");
    assert_eq!(owner.side_maps(), 2, "a map a side");
    // What the owner lends a side now is the tree the decision walked.
    // The engine asks for a list's trees by the id its workers registered
    // under, which no card of these workers states.
    let registered = lent.host.prefills[0].model_id().to_owned();
    let lends = |side| caches.token_tree(&registered, side);
    lent.trees = [Phase::Prefill, Phase::Decode].map(lends);
    let [(prefill, _), (decode, _)] = lent.workers(first);
    assert_eq!(lent.holders(&sent), [vec![prefill], vec![decode]]);
    let single = owner.token_tree(&registered);
    assert_eq!(single.total_token_size(), 0, "no single request was sent");
    assert_eq!(lent.recorded(), [], "a side in its tree writes no record");
    for seed in 2..34 {
        let (again, pages) = lent.decide(&sent, seed);
        assert_eq!((again, pages.as_slice()), (first, &[16][..]), "seed {seed}");
    }
    assert_eq!(owner.side_maps(), 2, "the two maps stand");
}

/// Where no side of a pair reads sent prefixes the owner makes no side's
/// map, so no pass goes over one. The document is the routing settings'
/// plan of two families: a pair whose sides take turns, bound over the
/// sides' phases, ahead of a single request's `cache_aware`. The single
/// profile reads sent prefixes, so the owner stands. A pair's decision
/// asks the maker for no entry and the owner for no side's tree.
#[test]
fn a_pair_whose_sides_read_no_sent_prefix_is_made_no_sides_map() {
    let pair = PolicySpec::pair_presets("round_robin", "round_robin");
    let mut document = pair.expect("the pair presets");
    for binding in &mut document.bindings {
        binding.matcher.phase = vec![Phase::Prefill, Phase::Decode];
    }
    let single = PolicySpec::preset("cache_aware").expect("a preset");
    document.profiles.extend(single.profiles);
    document.bindings.extend(single.bindings);
    let (lent, owner, _) = owned(document);
    let spec = lent.host.engine.spec();
    for side in [Phase::Prefill, Phase::Decode] {
        assert!(!spec.engine().side_reads_sent(MODEL, side), "{side:?}");
    }
    for seed in 1..9 {
        let (_, pages) = lent.decide(&tokens(1_000, 4), seed);
        assert!(pages.is_empty(), "no entry is asked for: {pages:?}");
    }
    assert_eq!(owner.side_maps(), 0, "no side asked for a tree");
}

/// Turns a maker's request to one that states `tokens` token ids.
fn stating(tokens: u32) -> impl Fn(&mut Entered<'_>) {
    move |maker| maker.asks.0.facts.prompt_tokens = tokens
}

/// A pair's prefill side walks its lent tree beside a match on the request
/// where the prefill profile of the request's own binding reads who holds
/// the prompt. A prompt of 64 token ids or more takes the first binding,
/// whose prefill profile is `cache_aware`'s: it is stored in the prefills'
/// tree for its prefill, and goes back there under any draw. A shorter
/// request of the same model takes the second, whose prefills take turns:
/// it walks no tree of the prefills and is stored for no prefill. Both
/// walk the decodes' tree, by the one decode profile the bindings name.
#[test]
fn a_prefill_side_walks_its_tree_where_its_requests_binding_reads_holders() {
    use crate::document::spec::Bounds;

    let mut document = aware();
    let turns = PolicySpec::pair_presets("round_robin", "round_robin").expect("the pair presets");
    let turns = turns.profiles["prefill"].clone();
    document.profiles.insert("turns".to_owned(), turns);
    let mut long = document.bindings[0].clone();
    long.matcher.prompt_tokens = Some(Bounds {
        min: Some(64),
        max: None,
    });
    let rest = &mut document.bindings[0].profiles;
    rest.insert("prefill".to_owned(), "turns".to_owned());
    document.bindings.insert(0, long);
    let lent = Lent::under(document, [Some(16); 2], None);

    let sent = tokens(1_000, 4);
    let (first, pages) = lent.asked(&sent, 1, stating(64), alone);
    assert_eq!(pages, [16], "asked once, by the trees' page");
    let [(prefill, _), (decode, _)] = lent.workers(first);
    assert_eq!(lent.holders(&sent), [vec![prefill], vec![decode]]);
    for seed in 2..18 {
        let (again, _) = lent.asked(&sent, seed, stating(64), alone);
        assert_eq!(again, first, "seed {seed}");
    }

    let short = tokens(50_000, 4);
    let (mut prefills, mut decodes) = (BTreeSet::new(), BTreeSet::new());
    for seed in 0..8 {
        let ((prefill, decode), _) = lent.asked(&short, seed, stating(63), alone);
        prefills.insert(prefill);
        decodes.insert(decode);
    }
    assert_eq!(prefills.len(), 4, "{prefills:?}");
    assert_eq!(decodes.len(), 1, "{decodes:?}");
    let [of_prefills, of_decodes] = lent.holders(&short);
    assert_eq!(of_prefills, Vec::<String>::new(), "stored for no prefill");
    assert_eq!(of_decodes.len(), 1, "{of_decodes:?}");
    assert_eq!(lent.recorded(), [], "a side in its tree writes no record");
}

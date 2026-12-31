use std::{
    borrow::Cow,
    sync::{
        atomic::{AtomicBool, Ordering},
        OnceLock,
    },
};

use kv_index::TokenTree;

use super::{affinity::kept_document, by_request::pairs_by_size, *};
use crate::engine::{
    in_process::{
        lent_trees::{tests::Host as TreesHost, EngineCaches, LentTrees},
        membership::tests::Registry,
    },
    TokenKey,
};

const NOBODY: [Vec<String>; 2] = [Vec::new(), Vec::new()];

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

/// `marker` counts IDs before the prompt. With a positive `unit`, IDs are not tokens and each
/// page represents `unit` tokens. `asked` records page sizes even when `named` is false.
struct Entered<'a> {
    asks: Asks<'a>,
    tokens: &'a [u32],
    prefill_tokens: Option<Vec<u32>>,
    event_seed: u64,
    marker: usize,
    unit: u32,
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
        let mut key = TokenKey::of(Cow::Borrowed(self.tokens), self.marker);
        key.page_tokens = self.unit;
        self.named.then_some(key)
    }

    fn prefill_token_key(&self, _: usize) -> Option<TokenKey<'_>> {
        let tokens = self.prefill_tokens.as_deref()?;
        let mut key = TokenKey::of(Cow::Borrowed(tokens), self.marker);
        key.page_tokens = self.unit;
        self.named.then_some(key)
    }

    fn event_seed(&self) -> u64 {
        self.event_seed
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

fn tokens(first: u32, blocks: u32) -> Vec<u32> {
    (first..first + 16 * blocks).collect()
}

fn aware() -> PolicySpec {
    PolicySpec::pair_presets("cache_aware", "cache_aware").expect("the pair presets")
}

struct Lent {
    host: Host,
    trees: [Option<Arc<TokenTree>>; 2],
    lender: Arc<SideTrees>,
}

impl Lent {
    fn of(pages: [Option<usize>; 2]) -> Self {
        Self::under(aware(), pages, None)
    }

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
        asks.0.facts = RequestFacts {
            seed,
            prompt_tokens: 0,
            ..facts()
        };
        hashes.write_to(&mut asks.0.facts);
        let mut maker = Entered {
            asks,
            tokens,
            prefill_tokens: None,
            event_seed: HashSeeds::PLAIN.event,
            marker: 0,
            unit: 0,
            named: true,
            sends: true,
            asked: Mutex::default(),
        };
        turn(&mut maker);
        let answer = ask(&self.host, &maker);
        (answer, maker.asked.into_inner())
    }

    fn decide(&self, tokens: &[u32], seed: u64) -> ((usize, usize), Vec<usize>) {
        self.asked(tokens, seed, |_| {}, alone)
    }

    fn decide_text(&self, said: &str, seed: u64) -> (usize, usize) {
        let (spec, seeds) = (self.host.engine.spec(), HashSeeds::PLAIN);
        let hashes = PromptHashes::under_document(&spec, Some(16), None, Some(said), seeds);
        self.asked_of(&hashes, &[], seed, |_| {}, alone).0
    }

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

    fn recorded(&self) -> Vec<WorkerId> {
        let held = self.host.engine.affinity().held();
        let mut held: Vec<WorkerId> = held.into_iter().flat_map(|(_, workers)| workers).collect();
        held.sort_unstable();
        held
    }

    fn workers(&self, pair: (usize, usize)) -> [(String, WorkerId); 2] {
        let of = |worker: &Arc<dyn Worker>| (worker.url().to_owned(), worker_id(worker.as_ref()));
        [
            of(&self.host.prefills[pair.0]),
            of(&self.host.decodes[pair.1]),
        ]
    }
}

fn alone(host: &Host, maker: &Entered<'_>) -> (usize, usize) {
    let decided = host.engine.decide_without_lease(maker, Instant::now());
    host.picked(&decided.expect("a decision").0)
}

#[test]
fn a_prefill_side_walks_its_tree_where_its_requests_binding_reads_holders() {
    let spec = pairs_by_size("cache_aware", "round_robin", "cache_aware", 64);
    let lent = Lent::under(spec, [Some(16); 2], None);
    let long = tokens(1_000, 4);
    let (first, pages) = lent.decide(&long, 1);
    assert_eq!(pages, [16]);
    let [(prefill, _), (decode, _)] = lent.workers(first);
    assert_eq!(lent.holders(&long), [vec![prefill], vec![decode]]);
    for seed in 2..18 {
        assert_eq!(lent.decide(&long, seed).0, first, "seed {seed}");
    }

    let short = tokens(50_000, 3);
    let mut prefills = BTreeSet::new();
    let mut decodes = BTreeSet::new();
    for seed in 0..8 {
        let ((prefill, decode), _) = lent.decide(&short, seed);
        prefills.insert(prefill);
        decodes.insert(decode);
    }
    assert_eq!(prefills.len(), 4);
    assert_eq!(decodes.len(), 1);
    let [prefills, decodes] = lent.holders(&short);
    assert!(prefills.is_empty(), "the prefill tree kept {prefills:?}");
    assert_eq!(decodes.len(), 1);
    assert_eq!(lent.recorded(), [], "no send outside the trees");

    let spec = pairs_by_size("cache_aware", "round_robin", "round_robin", 64);
    let lent = Lent::under(spec, [Some(16), None], None);
    let (_, pages) = lent.decide(&short, 1);
    assert!(pages.is_empty(), "asked for a prefill key by {pages:?}");
    assert_eq!(lent.decide(&long, 1).1, [16]);
}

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

#[test]
fn a_sides_match_is_counted_behind_its_keys_marker() {
    let lent = Lent::of([Some(16); 2]);
    let spec = lent.host.engine.spec();
    let keyed = |blocks| [tokens(7, 1), tokens(1_000, blocks)].concat();
    let stated = |key: &[u32], seed| {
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

#[test]
fn a_sides_match_is_counted_by_the_unit_its_key_states() {
    let lent = Lent::of([Some(2); 2]);
    let spec = lent.host.engine.spec();
    let paged = |blocks: u32| -> Vec<u32> { (9_000..9_002 + 2 * blocks).collect() };
    let stated = |blocks: u32, seed| {
        let (prompt, seeds) = (tokens(1_000, blocks), HashSeeds::PLAIN);
        let hashes = PromptHashes::under_document(&spec, Some(16), Some(&prompt), None, seeds);
        let marked = |maker: &mut Entered<'_>| (maker.marker, maker.unit) = (2, 16);
        let overlap = |host: &Host, maker: &Entered<'_>| {
            let decided = host.engine.decide_without_lease(maker, Instant::now());
            let pick = *decided.expect("a decision").0.pick().expect("a pick");
            pick.overlap()
        };
        lent.asked_of(&hashes, &paged(blocks), seed, marked, overlap)
            .0
    };
    let first = stated(4, 1);
    assert_eq!((first.blocks, first.of), (0, 4), "nobody was sent it");
    let next = stated(8, 2);
    assert_eq!((next.blocks, next.of), (4, 8));
}

#[test]
fn a_side_whose_profile_is_named_no_row_walks_its_tree_too() {
    use crate::document::spec::{ScoreStage, WarmupSliceParams};

    let mut document = aware();
    for profile in document.profiles.values_mut() {
        profile.score.insert(0, "warmup-slice".into());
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

fn following(threshold: f32) -> Lent {
    use crate::document::spec::{ScoreSpec, ScoreStage};

    let mut document = aware();
    for stage in document
        .profiles
        .values_mut()
        .flat_map(|side| &mut side.score)
    {
        if let ScoreSpec::Params(ScoreStage::PrefixAffinity(prefix)) = stage {
            prefix.threshold = Some(threshold);
        }
    }
    Lent::under(document, [None; 2], None)
}

/// The texts of two tails differ behind their first `shared` bytes.
fn text_of(shared: u32, tail: u64, bytes: u32) -> String {
    let word = |at: u32| {
        if at * 8 < shared {
            format!("{at:08}")
        } else {
            format!("{tail:02}{at:06}")
        }
    };
    (0..bytes / 8).map(word).collect()
}

/// The hashes end at 262,144 bytes: 0.3 of 873,813 bytes and 0.5 of 524,288.
#[test]
fn a_pairs_text_longer_than_its_hashes_returns_to_its_pair() {
    let lengths = [
        (0.3, 870_000),
        (0.3, 880_000),
        (0.5, 520_000),
        (0.5, 530_000),
    ];
    let returned = lengths.map(|(threshold, bytes)| {
        let lent = following(threshold);
        let first = lent.decide_text(&text_of(bytes, 1, bytes), 1);
        let turns = (2..18).filter(|&seed| {
            let grown = text_of(bytes, 1, bytes + 80 * (seed as u32 - 2));
            lent.decide_text(&grown, seed) == first
        });
        turns.count()
    });
    assert_eq!(
        returned, [16; 4],
        "of 16 turns, those that went to the first pair at {lengths:?}"
    );
}

#[test]
fn a_pairs_long_text_follows_another_by_the_share_known_or_through_every_hash() {
    let went = |shared| {
        let lent = following(0.3);
        let pairs = (1..18).map(|tail| lent.decide_text(&text_of(shared, tail, 880_000), tail));
        pairs.collect::<BTreeSet<(usize, usize)>>()
    };
    let known = went(200_000);
    assert!(known.len() > 1, "0.23 of the text is a miss: {known:?}");
    let through = went(262_144);
    assert_eq!(through.len(), 1, "what lies behind is unknown: {through:?}");
}

/// The record stops at 4,096 hashes by default. Both trees match all 14,000 blocks, as in the gateway.
#[test]
fn a_long_conversation_returns_to_its_pair_inside_its_sides_trees_and_by_the_record() {
    let long = tokens(1_000, 14_000);
    for pages in [[Some(16); 2], [None; 2]] {
        let lent = Lent::of(pages);
        let first = lent.decide(&long, 1).0;
        for seed in 2..18 {
            assert_eq!(lent.decide(&long, seed).0, first, "{pages:?}, seed {seed}");
        }
        let by_the_record = !lent.recorded().is_empty();
        assert_eq!(by_the_record, pages == [None; 2], "{pages:?}");
    }
}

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

/// Prompts of twenty blocks share five, and four are hashed: a tree measures 0.25, and the record
/// cannot say where its match ends.
#[test]
fn a_side_in_its_tree_keeps_the_share_it_measured_beside_a_record_cut_short() {
    for walks in [0, 1] {
        let mut document = aware();
        document.view.max_block_hashes = 4;
        let mut pages = [None; 2];
        pages[walks] = Some(16);
        let lent = Lent::under(document, pages, None);
        let mut went = [BTreeSet::new(), BTreeSet::new()];
        for tail in 1..18_u32 {
            let sent = [tokens(1_000, 5), tokens(10_000 * tail, 15)].concat();
            let ((prefill, decode), _) = lent.decide(&sent, u64::from(tail));
            went[0].insert(prefill);
            went[1].insert(decode);
        }
        assert!(went[walks].len() > 1, "side {walks} walks: {went:?}");
        assert_eq!(went[1 - walks].len(), 1, "side {walks} walks: {went:?}");
    }
}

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
    // At two seconds the tables refresh, but this decision still uses the previous status.
    lent.lender.lends.store(true, Ordering::Relaxed);
    let (again, asked) = lent.asked(&sent, 2, |_| {}, at(2));
    assert_eq!(again, first, "by the record still");
    assert!(asked.is_empty(), "{asked:?}");
    assert_eq!(lent.holders(&sent), NOBODY);
    let (inside, asked) = lent.asked(&sent, 3, |_| {}, at(2));
    assert_eq!(asked, [16]);
    let [(prefill, _), (decode, _)] = lent.workers(inside);
    assert_eq!(lent.holders(&sent), [vec![prefill], vec![decode]]);
}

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

fn store_another_workers_block(index: &ChainIndex) {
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
}

fn another_workers_block() -> Arc<ChainIndex> {
    let index = Arc::new(ChainIndex::new());
    store_another_workers_block(&index);
    index
}

#[test]
fn a_request_sent_to_no_target_is_stored_in_no_tree() {
    let lent = Lent::of([Some(16); 2]);
    let sent = tokens(1_000, 4);
    let (_, asked) = lent.asked(&sent, 1, |maker| maker.sends = false, alone);
    assert_eq!(asked, [16]);
    assert_eq!(lent.holders(&sent), NOBODY);
    assert_eq!(lent.recorded(), []);
}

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

#[test]
fn a_side_the_sessions_rule_keeps_from_the_profile_is_stored_in_no_tree() {
    for kept in [RulePlaced::Untold, RulePlaced::Told] {
        let document = kept_document("cache_aware", Assignment::Delegate, kept);
        let lent = Lent::under(document, [Some(16); 2], None);
        let keyed = |maker: &mut Entered<'_>| {
            maker.asks.0.facts.session_key = Identity::hashed(500);
        };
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

type Owner = LentTrees<TreesHost>;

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

#[test]
fn the_crates_own_owner_lends_each_side_of_a_pair_its_tree() {
    let (mut lent, owner, caches) = owned(aware());
    assert_eq!(owner.side_maps(), 0, "no side asked yet");
    let sent = tokens(1_000, 4);
    let (first, pages) = lent.decide(&sent, 1);
    assert_eq!(pages, [16], "asked once, by the owner's page");
    assert_eq!(owner.side_maps(), 2, "a map a side");
    // Use the workers' registered model ID for the lookup. Their cards do not state it.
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

#[test]
fn a_pair_whose_sides_read_no_sent_prefix_is_made_no_sides_map() {
    let pair = PolicySpec::pair_presets("round_robin", "round_robin");
    let mut document = pair.expect("the pair presets");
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

#[test]
fn a_prefill_token_key_overrides_the_prefill_tree_alone() {
    let lent = Lent::of([Some(16); 2]);
    let raw = tokens(1_000, 4);
    let red = tokens(2_000, 4);
    let blue = tokens(3_000, 4);

    let (first, pages) = lent.asked(&raw, 1, |m| m.prefill_tokens = Some(red.clone()), alone);
    assert_eq!(pages, [16], "decode still asks token_key once");
    let [(prefill_red, _), (decode_url, _)] = lent.workers(first);
    assert_eq!(lent.holders(&red), [vec![prefill_red.clone()], vec![]]);
    assert_eq!(lent.holders(&raw), [vec![], vec![decode_url.clone()]]);

    for _ in 0..3 {
        lent.host.prefills[first.0].increment_load();
    }
    for seed in 2..18 {
        let (again, _) = lent.asked(&raw, seed, |m| m.prefill_tokens = Some(red.clone()), alone);
        assert_eq!(again, first, "same prefill key hits the warmed pair");
    }

    let ((blue_p, blue_d), _) =
        lent.asked(&raw, 1, |m| m.prefill_tokens = Some(blue.clone()), alone);
    assert_ne!(
        blue_p, first.0,
        "distinct prefill key must miss loaded holder of red"
    );
    assert_eq!(blue_d, first.1, "decode stays pinned to raw token key");
    let [(prefill_blue, _), _] = lent.workers((blue_p, blue_d));
    assert_eq!(lent.holders(&blue), [vec![prefill_blue], vec![]]);
    assert_eq!(lent.holders(&red), [vec![prefill_red], vec![]]);
    assert_eq!(lent.holders(&raw), [vec![], vec![decode_url]]);
}

fn assert_prefill_predictor_distinguishes_images(lent: &Lent) {
    let raw = tokens(1_000, 4);
    let red = tokens(2_000, 4);
    let blue = tokens(3_000, 4);

    let (first, pages) = lent.asked(&raw, 1, |m| m.prefill_tokens = Some(red.clone()), alone);
    assert!(pages.is_empty(), "column path asks no shared tree entry");
    assert_eq!(lent.holders(&red), NOBODY);
    assert_eq!(lent.holders(&raw), NOBODY);
    let [(_, prefill_red_id), (_, decode_id)] = lent.workers(first);
    let mut expected = vec![prefill_red_id, decode_id];
    expected.sort_unstable();
    assert_eq!(lent.recorded(), expected);

    for _ in 0..3 {
        lent.host.prefills[first.0].increment_load();
        lent.host.decodes[first.1].increment_load();
    }
    for seed in 2..18 {
        let (again, _) = lent.asked(&raw, seed, |m| m.prefill_tokens = Some(red.clone()), alone);
        assert_eq!(again, first, "same prefill key hits warmed predictor pair");
    }

    let ((blue_p, blue_d), _) =
        lent.asked(&raw, 1, |m| m.prefill_tokens = Some(blue.clone()), alone);
    assert_ne!(
        blue_p, first.0,
        "distinct prefill key must miss loaded predictor holder of red"
    );
    assert_eq!(
        blue_d, first.1,
        "decode predictor stays pinned to raw hashes"
    );

    for _ in 0..3 {
        lent.host.prefills[blue_p].increment_load();
    }
    for seed in 2..18 {
        let ((again_p, again_d), _) =
            lent.asked(&raw, seed, |m| m.prefill_tokens = Some(blue.clone()), alone);
        assert_eq!(
            again_p, blue_p,
            "blue repeat must hit predictor written for blue"
        );
        assert_eq!(again_d, first.1, "decode stays pinned to raw hashes");
    }
}

#[test]
fn a_prefill_token_key_distinguishes_images_in_the_prefill_predictor_under_an_indexed_block() {
    let index = Arc::new(ChainIndex::new());
    let lent = Lent::under(aware(), [Some(16); 2], Some(Arc::clone(&index)));
    let (_, pages) = lent.decide(&tokens(90_000, 4), 1);
    assert_eq!(pages, [16], "initial decision latches lent trees");
    store_another_workers_block(&index);
    assert_prefill_predictor_distinguishes_images(&lent);
}

#[test]
fn a_prefill_token_key_distinguishes_images_in_decide_by_columns() {
    let lent = Lent::under(aware(), [None, None], None);
    assert_prefill_predictor_distinguishes_images(&lent);
}

#[test]
fn a_page_encoded_prefill_token_key_skips_the_predictor_without_falling_back_to_raw_hashes() {
    let raw = tokens(1_000, 4);
    let paged_red: Vec<u32> = (9_000..9_010).collect();
    let paged_blue: Vec<u32> = (9_100..9_110).collect();

    for indexed in [false, true] {
        let index = indexed.then(|| Arc::new(ChainIndex::new()));
        let pages = if indexed { [Some(2); 2] } else { [None, None] };
        let lent = Lent::under(aware(), pages, index.clone());
        if let Some(index) = &index {
            let _ = lent.asked(
                &tokens(90_000, 4),
                1,
                |m| (m.marker, m.unit) = (2, 16),
                alone,
            );
            store_another_workers_block(index);
        }

        let (first, _) = lent.asked(
            &raw,
            1,
            |m| {
                m.prefill_tokens = Some(paged_red.clone());
                (m.marker, m.unit) = (2, 16);
            },
            alone,
        );
        let [(_, _), (_, decode_id)] = lent.workers(first);
        assert_eq!(
            lent.recorded(),
            [decode_id],
            "page-encoded prefill override must not write unmarked raw hashes into prefill predictor (indexed={indexed})"
        );

        let (unmarked, _) = lent.decide(&raw, 1);
        for _ in 0..3 {
            lent.host.prefills[unmarked.0].increment_load();
            lent.host.decodes[unmarked.1].increment_load();
        }
        for seed in 1..17 {
            let ((blue_p, blue_d), _) = lent.asked(
                &raw,
                seed,
                |m| {
                    m.prefill_tokens = Some(paged_blue.clone());
                    (m.marker, m.unit) = (2, 16);
                },
                alone,
            );
            assert_ne!(
                blue_p, unmarked.0,
                "page-encoded prefill override must not fall back to unmarked predictor hashes (indexed={indexed}, seed={seed})"
            );
            assert_eq!(
                blue_d, unmarked.1,
                "decode predictor stays pinned to unmarked raw hashes (indexed={indexed}, seed={seed})"
            );
        }
    }
}

#[test]
fn a_salted_direct_request_shares_unchanged_prefix_blocks_with_prefill_token_key() {
    let lent = Lent::under(aware(), [None, None], None);
    let spec = lent.host.engine.spec();
    let mut seeds = HashSeeds::PLAIN;
    seeds.event = 0x9e37_79b9_7f4a_7c15;
    seeds.partition = 0x517c_c1b7_2722_0a95;

    let unmarked = tokens(1_000, 4);
    let mut marked = tokens(1_000, 2);
    marked.extend(tokens(2_000, 2));
    let other = tokens(3_000, 4);
    let hashes = PromptHashes::under_document(&spec, Some(16), Some(&unmarked), None, seeds);

    let decide = |host: &Host, maker: &Entered<'_>| {
        let decision = host
            .engine
            .decide_at(maker, Instant::now)
            .expect("a decision")
            .whole()
            .expect("pair")
            .0
            .decision;
        let overlap = decision.pick().expect("a pick").overlap();
        (host.picked(&decision), overlap)
    };

    let ((first, _), _) = lent.asked_of(&hashes, &unmarked, 1, |_| {}, decide);
    for _ in 0..3 {
        lent.host.prefills[first.0].increment_load();
        lent.host.decodes[first.1].increment_load();
    }

    for seed in 2..18 {
        let ((picked, overlap), _) = lent.asked_of(
            &hashes,
            &unmarked,
            seed,
            |m| {
                m.prefill_tokens = Some(marked.clone());
                m.event_seed = seeds.event;
                m.sends = false;
            },
            decide,
        );
        assert_eq!(
            (picked, overlap.blocks),
            (first, 2),
            "marked request must match unchanged salted prefix blocks via decide_at (seed={seed})"
        );
    }

    let (unleased, _) = lent.asked_of(
        &hashes,
        &unmarked,
        2,
        |m| {
            m.prefill_tokens = Some(marked.clone());
            m.event_seed = seeds.event;
            m.sends = false;
        },
        alone,
    );
    assert_eq!(
        unleased, first,
        "marked request must match unchanged salted prefix blocks via decide_without_lease"
    );

    let ((other_picked, other_overlap), _) = lent.asked_of(
        &hashes,
        &unmarked,
        1,
        |m| {
            m.prefill_tokens = Some(other.clone());
            m.event_seed = seeds.event;
        },
        decide,
    );
    assert_ne!(
        other_picked.0, first.0,
        "distinct salted prefill key must miss loaded holder"
    );
    assert_eq!(other_overlap.blocks, 0);
}

#[test]
fn a_prefill_token_key_preserves_unmarked_event_index_overlap_on_prefill() {
    let raw = tokens(1_000, 4);
    let blue = tokens(3_000, 4);
    let index = Arc::new(ChainIndex::new());
    let lent = Lent::under(aware(), [Some(16); 2], Some(Arc::clone(&index)));
    let indexed_prefill = 2;
    let url = lent.host.prefills[indexed_prefill].url();
    let number = index.intern_worker(url).expect("worker number");
    let content_hashes =
        kv_index::salt::request_content_hashes_with_seed(&raw, 16, kv_index::XXH3_SEED);
    let blocks: Vec<StoredBlock> = request_prefix_hashes(&content_hashes)
        .into_iter()
        .zip(content_hashes)
        .map(|(seq_hash, content_hash)| StoredBlock {
            seq_hash,
            content_hash,
        })
        .collect();
    index
        .apply_stored(number, &blocks, None, &mut ChainBlockMap::new())
        .expect("store raw blocks");

    for _ in 0..3 {
        lent.host.prefills[indexed_prefill].increment_load();
    }
    for seed in 1..17 {
        let ((picked_p, _), _) =
            lent.asked(&raw, seed, |m| m.prefill_tokens = Some(blue.clone()), alone);
        assert_eq!(
            picked_p, indexed_prefill,
            "event index lookup must keep unmarked hashes despite prefill_token_key"
        );
        let ((paged_p, _), _) = lent.asked(
            &raw,
            seed,
            |m| {
                m.prefill_tokens = Some((9_000..9_010).collect());
                (m.marker, m.unit) = (2, 16);
            },
            alone,
        );
        assert_eq!(
            paged_p, indexed_prefill,
            "event index lookup must keep unmarked hashes despite page-encoded prefill_token_key"
        );
    }
}

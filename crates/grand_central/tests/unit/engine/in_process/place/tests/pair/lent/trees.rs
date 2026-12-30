use std::borrow::Cow;

use kv_index::TokenTree;

use super::{
    super::prompt_entry::{holders, Entry},
    *,
};
use crate::engine::decision_engine::TokenKey;

struct SideTrees([Arc<TokenTree>; 2]);

impl CacheIndexes for SideTrees {
    fn index(&self, _: &str) -> Option<Arc<dyn CacheIndex>> {
        None
    }

    fn block_size(&self, _: &str) -> Option<u32> {
        Some(16)
    }

    fn token_tree(&self, _: &str, phase: Phase) -> Option<Arc<TokenTree>> {
        let [prefills, decodes] = &self.0;
        match phase {
            Phase::Prefill => Some(Arc::clone(prefills)),
            Phase::Decode => Some(Arc::clone(decodes)),
            Phase::Single | Phase::Encode => None,
        }
    }
}

#[test]
fn a_pairs_conversation_placed_by_the_one_call_goes_back_to_its_pair() {
    let pair = PolicySpec::pair_presets("cache_aware", "cache_aware");
    let mut document = pair.expect("the pair presets");
    document.generation = 1;
    let engine = hosted(engine_of(&document));
    let trees = [(); 2].map(|()| Arc::new(TokenTree::with_config(16, Default::default())));
    let lends = SideTrees(trees.clone());
    engine.affinity().set_indexes(Arc::new(lends));
    let lists = Lists::of(4, 4);
    let classes = lists.every();
    let sent = |tokens: &[u32]| {
        let entry = Entry::of(tokens);
        let request = PlaceRequest {
            prompt: Prompt {
                tokens: Some(tokens),
                entry: Some(&entry),
                ..Prompt::NONE
            },
            ..PlaceRequest::of(MODEL, WorkerLists::Pair(lists.under(&classes, &Open)))
        };
        let placement = engine.place(&request).expect("a placement");
        assert_eq!(entry.asked.get(), 1, "the entry is asked for once");
        lists.places(&placement)
    };
    // The initial 1,000 blocks exceed the sent-prefix match limit. Each call draws a fresh seed.
    let mut said: Vec<u32> = (0..16_000).collect();
    let first = sent(&said);
    for turn in 1..32 {
        said.extend(turn * 1_000_000..turn * 1_000_000 + 16);
        assert_eq!(sent(&said), first, "turn {turn}");
    }
    let held = trees.each_ref().map(|tree| holders(tree, &said));
    let (prefill, decode) = first;
    let pair = [lists.prefill_id(prefill), lists.decode_id(decode)];
    assert_eq!(held, pair.map(|id| vec![id]));
}

/// Page sizes are in tokens, prefill first.
fn lent(pages: [usize; 2]) -> (&'static InProcess, [Arc<TokenTree>; 2]) {
    lent_hashing(4_096, pages)
}

fn lent_hashing(most: u32, pages: [usize; 2]) -> (&'static InProcess, [Arc<TokenTree>; 2]) {
    let pair = PolicySpec::pair_presets("cache_aware", "cache_aware");
    let mut document = pair.expect("the pair presets");
    document.generation = 1;
    document.view.max_block_hashes = most;
    let engine = hosted(engine_of(&document));
    let trees = pages.map(|page| Arc::new(TokenTree::with_config(page, Default::default())));
    engine
        .affinity()
        .set_indexes(Arc::new(SideTrees(trees.clone())));
    (engine, trees)
}

fn hashed_by(call: &Call) -> (usize, bool) {
    let mut stated = RequestFacts::default();
    let made = call.hashes.get().expect("the call made its request");
    made.write_to(&mut stated);
    let late = matches!(call.whole.get(), Some(Some(_)));
    (stated.block_hashes.len(), late)
}

fn asked(
    engine: &'static InProcess,
    lists: &Lists,
    prompt: Prompt<'_>,
) -> ((usize, usize), (usize, bool), (u16, u16)) {
    let classes = lists.every();
    let pair = lists.under(&classes, &Open);
    let request = PlaceRequest {
        prompt,
        ..PlaceRequest::of(MODEL, WorkerLists::Pair(pair))
    };
    let mut call = Call::default();
    let placed = ask::<false, false>(engine.loaded(), &request, &pair, &request.lists, &mut call);
    let placed = placed.expect("no refusal").expect("a placement");
    let stated = (placed.overlap.blocks, placed.overlap.of);
    (lists.places(&placed), hashed_by(&call), stated)
}

#[test]
fn a_pair_inside_its_sides_trees_is_made_with_no_block_hashed() {
    let (engine, trees) = lent([16; 2]);
    let lists = Lists::of(4, 4);
    let tokens: Vec<u32> = (0..1_600).collect();
    let sent = || {
        let entry = Entry::of(&tokens);
        let prompt = Prompt {
            tokens: Some(&tokens),
            entry: Some(&entry),
            ..Prompt::NONE
        };
        asked(engine, &lists, prompt)
    };
    let (first, hashed, stated) = sent();
    assert_eq!(hashed, (100, false), "no list has said yes: hashed");
    assert_eq!(stated, (0, 100), "nobody holds the prompt yet");
    for turn in 0..8 {
        let (again, hashed, stated) = sent();
        assert_eq!(again, first, "turn {turn}");
        assert_eq!(hashed, (0, false), "turn {turn}: no block is hashed");
        assert_eq!(stated, (100, 100), "turn {turn}: its prefill holds it");
    }
    let held = trees.each_ref().map(|tree| holders(tree, &tokens));
    let pair = [lists.prefill_id(first.0), lists.decode_id(first.1)];
    assert_eq!(held, pair.map(|id| vec![id]));
}

#[test]
fn a_side_that_walks_no_tree_is_read_the_list_its_decision_hashes() {
    let (engine, trees) = lent([16, 32]);
    let lists = Lists::of(4, 4);
    let tokens: Vec<u32> = (0..1_600).collect();
    let sent = || {
        let entry = Entry::of(&tokens);
        let prompt = Prompt {
            tokens: Some(&tokens),
            entry: Some(&entry),
            ..Prompt::NONE
        };
        asked(engine, &lists, prompt)
    };
    let (first, hashed, _) = sent();
    assert_eq!(hashed, (100, false), "no list has said yes: hashed");
    for turn in 0..8 {
        let (again, hashed, _) = sent();
        assert_eq!(again, first, "turn {turn}");
        assert_eq!(hashed, (0, true), "turn {turn}: hashed for the record");
    }
    let held = trees.each_ref().map(|tree| holders(tree, &tokens));
    assert_eq!(held, [vec![lists.prefill_id(first.0)], vec![]]);
}

/// Four hashes of twenty blocks. The decode's record is read by them; its stages see none.
#[test]
fn a_side_read_by_late_hashes_returns_by_a_match_of_them_all() {
    let (engine, _) = lent_hashing(4, [16, 32]);
    let lists = Lists::of(4, 4);
    let tokens: Vec<u32> = (0..320).collect();
    let sent = || {
        let entry = Entry::of(&tokens);
        let prompt = Prompt {
            tokens: Some(&tokens),
            entry: Some(&entry),
            ..Prompt::NONE
        };
        let (pair, hashed, _) = asked(engine, &lists, prompt);
        (pair, hashed)
    };
    let (first, hashed) = sent();
    assert_eq!(hashed, (4, false), "no list has said yes: hashed");
    let again: Vec<_> = (0..16).map(|_| sent()).collect();
    assert_eq!(again, [(first, (0, true)); 16]);
}

#[test]
fn a_pair_that_walks_no_tree_is_hashed_at_its_making() {
    let (engine, _) = lent([16; 2]);
    let lists = Lists::of(4, 4);
    let tokens: Vec<u32> = (0..1_600).collect();
    let entry = Entry::of(&tokens);
    let named = Prompt {
        tokens: Some(&tokens),
        entry: Some(&entry),
        ..Prompt::NONE
    };
    asked(engine, &lists, named);
    let (_, hashed, _) = asked(engine, &lists, named);
    assert_eq!(hashed, (0, false), "both lists say yes");
    let unnamed = Prompt {
        tokens: Some(&tokens),
        ..Prompt::NONE
    };
    let (_, hashed, _) = asked(engine, &lists, unnamed);
    assert_eq!(hashed, (100, false), "no entry: hashed at its making");
    let text = "a prompt its caller holds as text ".repeat(64);
    let words = Entry::of(&[]);
    let of_text = Prompt {
        text: Some(&text),
        entry: Some(&words),
        ..Prompt::NONE
    };
    let (_, hashed, _) = asked(engine, &lists, of_text);
    assert!(hashed.0 > 0 && !hashed.1, "a text: hashed at its making");
}

struct Unnamed;

impl PromptEntry for Unnamed {
    fn token_key(&self, _: usize) -> Option<TokenKey<'_>> {
        None
    }
}

#[test]
fn a_pair_whose_entry_names_nothing_reads_the_record_by_the_list_its_decision_hashes() {
    let (engine, trees) = lent([16; 2]);
    let lists = Lists::of(4, 4);
    let tokens: Vec<u32> = (0..1_600).collect();
    // Warm both list tables without caching the tested prompt.
    let warm: Vec<u32> = (5_000..5_016).collect();
    let named = Entry::of(&warm);
    let first_table = Prompt {
        tokens: Some(&warm),
        entry: Some(&named),
        ..Prompt::NONE
    };
    asked(engine, &lists, first_table);
    let sent = || {
        let prompt = Prompt {
            tokens: Some(&tokens),
            entry: Some(&Unnamed),
            ..Prompt::NONE
        };
        asked(engine, &lists, prompt)
    };
    let (first, hashed, stated) = sent();
    assert_eq!(hashed, (0, true), "hashed where the record is read");
    assert_eq!(stated, (0, 100), "nobody holds the prompt yet");
    for turn in 0..8 {
        let (again, hashed, stated) = sent();
        assert_eq!(again, first, "turn {turn}");
        assert_eq!(hashed, (0, true), "turn {turn}");
        assert_eq!(stated, (100, 100), "turn {turn}: its prefill holds it");
    }
    let held = trees.each_ref().map(|tree| holders(tree, &tokens));
    assert_eq!(held, [vec![], vec![]], "no tree was walked for it");
}

#[test]
fn a_lists_word_is_read_under_the_decisions_own_document() {
    let (engine, trees) = lent([16; 2]);
    let lists = Lists::of(4, 4);
    let tokens: Vec<u32> = (0..1_600).collect();
    let sent = || {
        let entry = Entry::of(&tokens);
        let prompt = Prompt {
            tokens: Some(&tokens),
            entry: Some(&entry),
            ..Prompt::NONE
        };
        asked(engine, &lists, prompt)
    };
    let (first, ..) = sent();
    let (_, hashed, _) = sent();
    assert_eq!(hashed, (0, false), "both lists say yes");
    let pair = PolicySpec::pair_presets("cache_aware", "cache_aware");
    let mut next = pair.expect("the pair presets");
    next.generation = 2;
    let next = AppliedSpec::validate(&next).expect("the document validates");
    engine.apply(next).expect("a number above the standing one");
    for turn in 0..4 {
        let (again, hashed, _) = sent();
        assert_eq!(hashed, (100, false), "turn {turn}: hashed at its making");
        assert_eq!(again, first, "turn {turn}");
    }
    let held = trees.each_ref().map(|tree| holders(tree, &tokens));
    let pair = [lists.prefill_id(first.0), lists.decode_id(first.1)];
    assert_eq!(held, pair.map(|id| vec![id]));
}

struct OneTree(Phase, Arc<TokenTree>);

impl CacheIndexes for OneTree {
    fn index(&self, _: &str) -> Option<Arc<dyn CacheIndex>> {
        None
    }

    fn block_size(&self, _: &str) -> Option<u32> {
        Some(16)
    }

    fn token_tree(&self, _: &str, phase: Phase) -> Option<Arc<TokenTree>> {
        (phase == self.0).then(|| Arc::clone(&self.1))
    }
}

#[test]
fn a_pair_one_side_of_which_holds_a_tree_is_hashed_at_its_making() {
    for side in [Phase::Prefill, Phase::Decode] {
        let pair = PolicySpec::pair_presets("cache_aware", "cache_aware");
        let mut document = pair.expect("the pair presets");
        document.generation = 1;
        let engine = hosted(engine_of(&document));
        let tree = Arc::new(TokenTree::with_config(16, Default::default()));
        let lends = OneTree(side, Arc::clone(&tree));
        engine.affinity().set_indexes(Arc::new(lends));
        let lists = Lists::of(4, 4);
        let tokens: Vec<u32> = (0..1_600).collect();
        let sent = || {
            let entry = Entry::of(&tokens);
            let prompt = Prompt {
                tokens: Some(&tokens),
                entry: Some(&entry),
                ..Prompt::NONE
            };
            (asked(engine, &lists, prompt), entry.asked.get())
        };
        let ((first, hashed, _), _) = sent();
        assert_eq!(hashed, (100, false), "{side:?}: the first call");
        for turn in 0..8 {
            let ((again, hashed, _), walked) = sent();
            assert_eq!(hashed, (100, false), "{side:?}, turn {turn}: at its making");
            assert_eq!(again, first, "{side:?}, turn {turn}");
            assert_eq!(
                walked, 1,
                "{side:?}, turn {turn}: the side's tree is walked"
            );
        }
        let held = holders(&tree, &tokens);
        let walker = match side {
            Phase::Prefill => lists.prefill_id(first.0),
            _ => lists.decode_id(first.1),
        };
        assert_eq!(held, [walker], "{side:?}");
    }
}

struct NoTree(Arc<kv_index::ChainIndex>, Option<u32>);

impl CacheIndexes for NoTree {
    fn index(&self, _: &str) -> Option<Arc<dyn CacheIndex>> {
        Some(Arc::clone(&self.0) as Arc<dyn CacheIndex>)
    }

    fn block_size(&self, _: &str) -> Option<u32> {
        self.1
    }
}

fn pairs_lent_no_tree(size: Option<u32>, page: u32, prompts: [&[u32]; 3]) -> [(usize, usize); 3] {
    let pair = PolicySpec::pair_presets("cache_aware", "cache_aware");
    let mut document = pair.expect("the pair presets");
    document.generation = 1;
    document.view.block_size = Some(page);
    let engine = hosted(engine_of(&document));
    let lists = Lists::of(2, 2);
    let index = Arc::new(kv_index::ChainIndex::new());
    for worker in lists.prefills.iter().chain(lists.decodes.iter()) {
        index.intern_worker(worker.url()).expect("a number");
    }
    engine.affinity().set_indexes(Arc::new(NoTree(index, size)));
    let classes = lists.every();
    let mut in_flight = Vec::new();
    prompts.map(|tokens| {
        let request = PlaceRequest {
            prompt: Prompt {
                tokens: Some(tokens),
                ..Prompt::NONE
            },
            ..PlaceRequest::of(MODEL, WorkerLists::Pair(lists.under(&classes, &Open)))
        };
        let mut placement = engine.place(&request).expect("a placement");
        let (prefill, decode) = lists.places(&placement);
        placement.sent(Side::Prefill);
        placement.sent(Side::Decode);
        lists.prefills[prefill].increment_load();
        lists.decodes[decode].increment_load();
        in_flight.push(placement);
        (prefill, decode)
    })
}

#[test]
fn a_pairs_side_lent_no_tree_sticks_by_the_whole_blocks_its_prompt_was_hashed_by() {
    let run = |first: u32, count: u32| -> Vec<u32> { (first..first + count).collect() };
    let headed = |tail: u32| [run(1, 48), run(tail, 32)].concat();
    let one = run(1, 48);
    let heads = [run(1, 80), headed(2_001), headed(3_001)];
    let apart = [run(1, 48), run(1_001, 48), run(2_001, 48)];
    // A 48-token prefix spans three 16-token blocks but no 64-token page. Only Grand Central
    // keeps the pair in that case. Swapping the sizes makes only the classic gateway keep it.
    let rows = [
        (Some(16), 16, true),
        (Some(16), 64, true),
        (Some(64), 16, false),
        (Some(64), 64, false),
        (None, 16, true),
        (None, 64, false),
    ];
    let others = |(prefill, decode): (usize, usize)| (1 - prefill, 1 - decode);
    for (size, page, sticks) in rows {
        let again = pairs_lent_no_tree(size, page, [&one[..]; 3]);
        let shared = pairs_lent_no_tree(size, page, heads.each_ref().map(Vec::as_slice));
        for (frame, pairs) in [("one prompt", again), ("a shared head", shared)] {
            if sticks {
                assert_eq!(pairs, [pairs[0]; 3], "{size:?}, {page}: {frame}");
            } else {
                assert_eq!(pairs[1], others(pairs[0]), "{size:?}, {page}: {frame}");
            }
        }
        let spread = pairs_lent_no_tree(size, page, apart.each_ref().map(Vec::as_slice));
        assert_eq!(spread[1], others(spread[0]), "{size:?}, {page}: by load");
    }
}

struct MarkedEntry<'a> {
    tokens: &'a [u32],
    prefill: &'a [u32],
}

impl PromptEntry for MarkedEntry<'_> {
    fn token_key(&self, _: usize) -> Option<TokenKey<'_>> {
        Some(TokenKey::of(Cow::Borrowed(self.tokens), 0))
    }

    fn prefill_token_key(&self, _: usize) -> Option<TokenKey<'_>> {
        Some(TokenKey::of(Cow::Borrowed(self.prefill), 0))
    }
}

#[test]
fn a_salted_placed_pair_without_a_tree_matches_unchanged_prefill_blocks() {
    let pair = PolicySpec::pair_presets("cache_aware", "cache_aware");
    let mut document = pair.expect("the pair presets");
    document.generation = 1;
    document.view.block_size = Some(16);
    let engine = hosted(engine_of(&document));
    let lists = Lists::of(4, 4);
    let classes = lists.every();
    let mut seeds = HashSeeds::PLAIN;
    seeds.event = 0x9e37_79b9_7f4a_7c15;
    seeds.partition = 0x517c_c1b7_2722_0a95;

    let unmarked: Vec<u32> = (1_000..1_064).collect();
    let mut marked: Vec<u32> = (1_000..1_032).collect();
    marked.extend(2_000..2_032);
    let other: Vec<u32> = (3_000..3_064).collect();

    let warm = PlaceRequest {
        prompt: Prompt {
            tokens: Some(&unmarked),
            seeds,
            ..Prompt::NONE
        },
        ..PlaceRequest::of(MODEL, WorkerLists::Pair(lists.under(&classes, &Open)))
    };
    let first = lists.places(&engine.place(&warm).expect("a placement"));
    for _ in 0..3 {
        lists.prefills[first.0].increment_load();
        lists.decodes[first.1].increment_load();
    }

    let marked_entry = MarkedEntry {
        tokens: &unmarked,
        prefill: &marked,
    };
    let marked_request = PlaceRequest {
        prompt: Prompt {
            tokens: Some(&unmarked),
            entry: Some(&marked_entry),
            seeds,
            ..Prompt::NONE
        },
        ..PlaceRequest::of(MODEL, WorkerLists::Pair(lists.under(&classes, &Open)))
    };
    let placed = engine.place(&marked_request).expect("a placement");
    assert_eq!(
        lists.places(&placed),
        first,
        "salted marked prefill must hit the pair holding its unchanged leading blocks"
    );
    assert_eq!(placed.overlap.blocks, 2);
    assert_eq!(placed.overlap.of, 4);

    let other_entry = MarkedEntry {
        tokens: &unmarked,
        prefill: &other,
    };
    let other_request = PlaceRequest {
        prompt: Prompt {
            tokens: Some(&unmarked),
            entry: Some(&other_entry),
            seeds,
            ..Prompt::NONE
        },
        ..PlaceRequest::of(MODEL, WorkerLists::Pair(lists.under(&classes, &Open)))
    };
    let missed = engine.place(&other_request).expect("a placement");
    let missed_pair = lists.places(&missed);
    assert_ne!(
        missed_pair.0, first.0,
        "distinct salted prefill key must miss loaded prefill holder"
    );
    assert_eq!(missed_pair.1, first.1, "decode stays on unmarked raw key");
    assert_eq!(missed.overlap.blocks, 0);
}

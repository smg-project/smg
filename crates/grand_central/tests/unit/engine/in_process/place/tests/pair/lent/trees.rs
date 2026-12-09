//! A pair placed by the one call inside the token trees its host lends, a
//! tree a side.

use kv_index::TokenTree;

use super::{
    super::prompt_entry::{holders, Entry},
    *,
};

/// A host that lends a token tree for each side of the model's pair, the
/// prefills' first, and none for a request asked alone.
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

/// A pair's conversation placed by the one call goes back to its pair
/// however long it grows: its caller lends a token tree a side and states
/// the prompt's entry, and each turn's sides are decided inside their
/// trees. The entry is asked once a turn, and each side's tree holds the
/// conversation for that side's worker alone. The conversation is a
/// thousand blocks at its first turn, past what the record of sent
/// prefixes can match of a prompt, and each call draws a seed of its own:
/// no turn is held to its pair by the record or by a seed.
///
/// The gateway's own selection answers the same on each side: a side's
/// policy matches the whole prompt in its own tree, and the share is over
/// the threshold (`select_worker_with_tokens`,
/// `model_gateway/src/policies/cache_aware.rs`).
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

/// The engine of the pair presets under a host that lends a token tree a
/// side, of `pages` tokens a page, the prefills' first.
fn lent(pages: [usize; 2]) -> (&'static InProcess, [Arc<TokenTree>; 2]) {
    let pair = PolicySpec::pair_presets("cache_aware", "cache_aware");
    let mut document = pair.expect("the pair presets");
    document.generation = 1;
    let engine = hosted(engine_of(&document));
    let trees = pages.map(|page| Arc::new(TokenTree::with_config(page, Default::default())));
    engine
        .affinity()
        .set_indexes(Arc::new(SideTrees(trees.clone())));
    (engine, trees)
}

/// What one call left of its prompt's blocks: how many hashes its making
/// wrote into the request's facts, and whether a decision of the call
/// hashed the whole list behind it ([`Made::hashed_whole`]).
fn hashed_by(call: &Call) -> (usize, bool) {
    let mut stated = RequestFacts::default();
    let made = call.hashes.get().expect("the call made its request");
    made.write_to(&mut stated);
    let late = matches!(call.whole.get(), Some(Some(_)));
    (stated.block_hashes.len(), late)
}

/// One call's ask for a pair's request of `prompt` over `lists`: the two
/// places it took, what it left of the prompt's blocks ([`hashed_by`]),
/// and what its pick states of its prefill.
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

/// A pair each side of which walks its tree is made with no block of its
/// prompt hashed. Its caller lends a token tree a side and states the
/// prompt's entry. The first call stands ahead of each list's first table:
/// no list says yet that its side holds a tree, and the request is hashed
/// at its making. From the next call on both lists say so: the request is
/// made with no block hashed, no decision hashes one behind it, and the
/// prompt goes back to its pair. The pick states what its prefill holds of
/// the request's hundred blocks, as a hashed request's does.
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

/// A side that walks no tree after all is read the request's list where
/// the making left it out. The host's two trees have two pages, so each
/// list says that its side holds a tree and the request is made with no
/// block hashed. The entry is asked by the prefills' page alone: the decode
/// side walks no tree, and reads and writes the record of sent prefixes by
/// the list its decision hashes there. The prompt goes back to its pair,
/// and the decodes' tree holds nothing of it.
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

/// A pair's request that names no entry, and one of text, are hashed at
/// their making under a host that lends each side a tree: neither walks a
/// token tree, so each side reads the list in its column.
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
    // Two calls: the second finds both lists' words at yes.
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

/// A caller's entry that names the prompt in no tree: its request states an
/// entry, and a decision that asks is answered none.
struct Unnamed;

impl PromptEntry for Unnamed {
    fn token_key(&self, _: usize) -> Option<TokenKey<'_>> {
        None
    }
}

/// A pair whose entry names the prompt in no tree reads the record of sent
/// prefixes on both sides, by the list its decision hashes. Both lists say
/// that their sides hold a tree and the request states an entry, so it is
/// made with no block hashed. Its maker then names nothing at the trees'
/// page: no side walks, each side's column is filled from the record and
/// each side's record is written, and the prompt goes back to its pair. No
/// tree holds the prompt.
#[test]
fn a_pair_whose_entry_names_nothing_reads_the_record_by_the_list_its_decision_hashes() {
    let (engine, trees) = lent([16; 2]);
    let lists = Lists::of(4, 4);
    let tokens: Vec<u32> = (0..1_600).collect();
    // One call of another prompt, named by its own entry, reads each
    // list's first table.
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

/// A list's word is read under the decision's own document. Behind a
/// second document put in force over standing lists, each list's cell
/// holds the first document's value ahead of the second's: the call reads
/// no word there and hashes the request at its making, whatever the first
/// document's lists said. The prompt goes back to its pair all the same,
/// inside the trees.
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

/// A host that lends a token tree for one side of the model's pair alone.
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

/// A pair one side of which holds a tree is hashed at its making: the other
/// side reads the list in its column, and a list hashed behind the making
/// costs its decision a copy of the request's facts more. The side that
/// holds the tree walks it, and the prompt goes back to its pair.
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

/// A host that lends no tree: an index of cache events that holds no
/// block, and its size of the model's blocks where it states one. A
/// served controller lends a pair's sides so ahead of any stored block.
struct NoTree(Arc<kv_index::ChainIndex>, Option<u32>);

impl CacheIndexes for NoTree {
    fn index(&self, _: &str) -> Option<Arc<dyn CacheIndex>> {
        Some(Arc::clone(&self.0) as Arc<dyn CacheIndex>)
    }

    fn block_size(&self, _: &str) -> Option<u32> {
        self.1
    }
}

/// The pairs three requests of `prompts` are placed on, in order, under
/// the pair presets with a view of `page` tokens a block and a host that
/// lends no tree and states `size` ([`NoTree`]). Each pair stays in flight,
/// and each of its workers holds one request more by its host's count.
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

/// Under a host that lends no tree a pair's side is held to its worker by
/// the record of sent prefixes, at the whole blocks its prompt was hashed
/// by: the host's size of the model, and the view's where the host states
/// none. Hashed by blocks of 16 tokens, a prompt of 48 sent three times
/// stays on its first pair, and so do three prompts of 80 that share their
/// first 48. Hashed by blocks of 64, the prompt of 48 holds no whole block
/// and has no key, and the prompts of 80 share no block. The second pair
/// is then the two other workers, by load, as it is under every size for
/// three prompts that share nothing.
///
/// The classic policy reads its tree by the configured page alone, the
/// view's size here, and stores a prompt's whole pages
/// (`model_gateway/src/policies/cache_aware.rs`). The two answer alike
/// where the host's size is the page, and where the host states none.
/// Where the two sizes differ they part, which is a stated limit: under a
/// size of 16 and a page of 64 this side sticks where classic goes by
/// load, and under 64 and 16 the reverse.
#[test]
fn a_pairs_side_lent_no_tree_sticks_by_the_whole_blocks_its_prompt_was_hashed_by() {
    let run = |first: u32, count: u32| -> Vec<u32> { (first..first + count).collect() };
    let headed = |tail: u32| [run(1, 48), run(tail, 32)].concat();
    let one = run(1, 48);
    let heads = [run(1, 80), headed(2_001), headed(3_001)];
    let apart = [run(1, 48), run(1_001, 48), run(2_001, 48)];
    // The host's size of the model, the view's, and whether the record
    // holds a prompt to its pair.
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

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

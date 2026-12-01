//! An encode request's pair inside the token trees its host lends, a tree
//! a side, as a pair's own decision is.

use std::borrow::Cow;

use kv_index::TokenTree;

use super::*;
use crate::engine::{CacheIndex, CacheIndexes, TokenKey};

/// A host that keeps a token tree for each side of the model's pair and
/// lends it for that side's phase alone: the prefills' first.
struct SideTrees([Arc<TokenTree>; 2]);

impl CacheIndexes for SideTrees {
    fn index(&self, _: &str) -> Option<Arc<dyn CacheIndex>> {
        None
    }

    fn block_size(&self, _: &str) -> Option<u32> {
        Some(16)
    }

    fn token_tree(&self, _: &str, phase: Phase) -> Option<Arc<TokenTree>> {
        match phase {
            Phase::Prefill => Some(Arc::clone(&self.0[0])),
            Phase::Decode => Some(Arc::clone(&self.0[1])),
            Phase::Single | Phase::Encode => None,
        }
    }
}

/// An encode request of the prompt `tokens`, hashed as `prompt`, that
/// draws by `seed`: its host names its entry in a token tree, the ids.
struct Entered<'a> {
    asks: Asks<'a>,
    prompt: &'a PromptHashes,
    tokens: &'a [u32],
    seed: u64,
}

impl RequestMaker for Entered<'_> {
    fn model(&self) -> &str {
        self.asks.model()
    }

    fn make<'w>(&'w self, spec: &'w AppliedSpec) -> Request<'w> {
        let mut request = self.asks.make(spec);
        request.facts.seed = self.seed;
        self.prompt.write_to(&mut request.facts);
        request
    }

    fn token_key(&self, _: usize) -> Option<TokenKey<'_>> {
        Some(TokenKey {
            tokens: Cow::Borrowed(self.tokens),
            marker: 0,
        })
    }
}

impl LendsLists for Entered<'_> {
    fn workers(&self) -> WorkerLists<'_> {
        self.asks.workers()
    }
}

/// An encode request's pair walks its sides' trees as a pair's does, at
/// the entry that takes no lease and at the one that issues: a prompt sent
/// to the pair is stored in each side's own tree for that side's worker,
/// its next decisions go to that pair under any draw, and the record of
/// sent prefixes takes nothing.
#[test]
fn an_encode_requests_pair_is_decided_inside_its_sides_trees() {
    let aware = "cache_aware";
    let document = PolicySpec::epd_presets("power_of_two", aware, aware).expect("the presets");
    let spec = AppliedSpec::validate(&document).expect("a valid document");
    let host = Host::under(spec, 4, 3, 2);
    let trees = [(); 2].map(|()| Arc::new(TokenTree::with_config(16, Default::default())));
    let lends = SideTrees(trees.clone());
    host.engine.affinity().set_indexes(Arc::new(lends));
    let said = (&[of(1), of(1)][..], &[1, 1, 1, 1][..]);
    let keys = [Identity::plain("item")];
    let tokens: Vec<u32> = (1_000..1_064).collect();
    let prompt = prompt(&host.engine, 1_000);
    let mut placed = EncodePlaced::new();
    let mut pair_of = |seed: u64, leased: bool| {
        let maker = Entered {
            asks: host.asks(said),
            prompt: &prompt,
            tokens: &tokens,
            seed,
        };
        let items = EncodeItems {
            keys: &keys,
            ..EncodeItems::default()
        };
        let (engine, now) = (&host.engine, Instant::now());
        let decision = if leased {
            let decided = engine.decide_encode_at(&maker, items, &mut placed, || now);
            decided.expect("a decision").0.decision
        } else {
            let decided = engine.decide_encode_without_lease(&maker, items, &mut placed, now);
            decided.expect("a decision")
        };
        let first = decision.pick().and_then(|pick| pick.targets.first());
        let prefill = first.expect("a pick").position as usize;
        (prefill, decode_of(&decision).expect("a pair"))
    };
    let sent = pair_of(1, false);
    for seed in 2..18 {
        assert_eq!(pair_of(seed, seed == 2), sent, "seed {seed}");
    }
    let holders = trees.each_ref().map(|tree| {
        let found = tree.match_prefix_with_counts(&tokens);
        assert_eq!(found.matched_token_count, tokens.len());
        let holders = found.matched_tenants.iter();
        holders.map(|holder| holder.to_string()).collect::<Vec<_>>()
    });
    assert_eq!(holders, [vec![url(0, sent.0)], vec![url(1, sent.1)]]);
    let recorded = host.engine.affinity().held();
    assert!(
        recorded.iter().all(|(_, held)| held.is_empty()),
        "{recorded:?}"
    );
}

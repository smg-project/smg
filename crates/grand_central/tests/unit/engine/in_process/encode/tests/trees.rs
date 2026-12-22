use std::borrow::Cow;

use kv_index::TokenTree;

use super::*;
use crate::engine::{CacheIndex, CacheIndexes, TokenKey};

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

struct Entered<'a> {
    asks: Asks<'a>,
    prompt: &'a PromptHashes,
    tokens: &'a [u32],
    prefill_tokens: Option<&'a [u32]>,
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
        Some(TokenKey::of(Cow::Borrowed(self.tokens), 0))
    }

    fn prefill_token_key(&self, _: usize) -> Option<TokenKey<'_>> {
        Some(TokenKey::of(Cow::Borrowed(self.prefill_tokens?), 0))
    }
}

impl LendsLists for Entered<'_> {
    fn workers(&self) -> WorkerLists<'_> {
        self.asks.workers()
    }
}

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
            prefill_tokens: None,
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

#[test]
fn an_encode_requests_prefill_token_key_overrides_prefill_predictor_without_a_lent_tree() {
    let aware = "cache_aware";
    let document = PolicySpec::epd_presets("power_of_two", aware, aware).expect("the presets");
    let said = (&[of(1), of(1)][..], &[1, 1, 1, 1][..]);
    let keys = [Identity::plain("item")];
    let raw: Vec<u32> = (1_000..1_064).collect();
    let red: Vec<u32> = (2_000..2_064).collect();
    let blue: Vec<u32> = (3_000..3_064).collect();

    for leased in [false, true] {
        let spec = AppliedSpec::validate(&document).expect("a valid document");
        let host = Host::under(spec, 4, 3, 2);
        let prompt = prompt(&host.engine, 1_000);
        let mut placed = EncodePlaced::new();
        let mut pair_of = |prefill_tokens: &[u32], seed: u64| {
            let maker = Entered {
                asks: host.asks(said),
                prompt: &prompt,
                tokens: &raw,
                prefill_tokens: Some(prefill_tokens),
                seed,
            };
            let items = EncodeItems {
                keys: &keys,
                ..EncodeItems::default()
            };
            let (engine, now) = (&host.engine, Instant::now());
            let decision = if leased {
                engine
                    .decide_encode_at(&maker, items, &mut placed, || now)
                    .expect("a decision")
                    .0
                    .decision
            } else {
                engine
                    .decide_encode_without_lease(&maker, items, &mut placed, now)
                    .expect("a decision")
            };
            let first = decision.pick().and_then(|pick| pick.targets.first());
            let prefill = first.expect("a pick").position as usize;
            (prefill, decode_of(&decision).expect("a pair"))
        };

        let first = pair_of(&red, 1);
        for _ in 0..3 {
            host.lists[0].workers()[first.0].increment_load();
            host.lists[1].workers()[first.1].increment_load();
        }
        for seed in 2..18 {
            assert_eq!(
                pair_of(&red, seed),
                first,
                "same prefill key hits warmed encode predictor pair (leased={leased}, seed={seed})"
            );
        }

        let (blue_p, blue_d) = pair_of(&blue, 1);
        assert_ne!(
            blue_p, first.0,
            "distinct encode prefill key must miss loaded predictor holder of red (leased={leased})"
        );
        assert_eq!(
            blue_d, first.1,
            "encode decode predictor stays pinned to raw hashes (leased={leased})"
        );

        for _ in 0..3 {
            host.lists[0].workers()[blue_p].increment_load();
        }
        for seed in 2..18 {
            let (again_p, again_d) = pair_of(&blue, seed);
            assert_eq!(
                again_p, blue_p,
                "blue repeat must hit encode predictor written for blue (leased={leased}, seed={seed})"
            );
            assert_eq!(again_d, first.1);
        }
    }
}

#[test]
fn an_encode_requests_prefill_token_key_overrides_the_prefill_tree_alone() {
    let aware = "cache_aware";
    let document = PolicySpec::epd_presets("power_of_two", aware, aware).expect("the presets");
    let spec = AppliedSpec::validate(&document).expect("a valid document");
    let host = Host::under(spec, 4, 3, 2);
    let trees = [(); 2].map(|()| Arc::new(TokenTree::with_config(16, Default::default())));
    host.engine
        .affinity()
        .set_indexes(Arc::new(SideTrees(trees.clone())));
    let said = (&[of(1), of(1)][..], &[1, 1, 1, 1][..]);
    let keys = [Identity::plain("item")];
    let raw: Vec<u32> = (1_000..1_064).collect();
    let red: Vec<u32> = (2_000..2_064).collect();
    let blue: Vec<u32> = (3_000..3_064).collect();
    let prompt = prompt(&host.engine, 1_000);
    let mut placed = EncodePlaced::new();
    let mut pair_of = |prefill_tokens: &[u32], seed: u64, leased: bool| {
        let maker = Entered {
            asks: host.asks(said),
            prompt: &prompt,
            tokens: &raw,
            prefill_tokens: Some(prefill_tokens),
            seed,
        };
        let items = EncodeItems {
            keys: &keys,
            ..EncodeItems::default()
        };
        let (engine, now) = (&host.engine, Instant::now());
        let decision = if leased {
            engine
                .decide_encode_at(&maker, items, &mut placed, || now)
                .expect("a decision")
                .0
                .decision
        } else {
            engine
                .decide_encode_without_lease(&maker, items, &mut placed, now)
                .expect("a decision")
        };
        let first = decision.pick().and_then(|pick| pick.targets.first());
        let prefill = first.expect("a pick").position as usize;
        (prefill, decode_of(&decision).expect("a pair"))
    };

    let first = pair_of(&red, 1, true);
    let red_hit = trees[0].match_prefix_with_counts(&red);
    assert_eq!(red_hit.matched_token_count, red.len());
    assert_eq!(
        red_hit
            .matched_tenants
            .iter()
            .map(ToString::to_string)
            .collect::<Vec<_>>(),
        vec![url(0, first.0)]
    );
    assert_eq!(
        trees[0].match_prefix_with_counts(&raw).matched_token_count,
        0
    );
    let raw_decode = trees[1].match_prefix_with_counts(&raw);
    assert_eq!(raw_decode.matched_token_count, raw.len());
    assert_eq!(
        raw_decode
            .matched_tenants
            .iter()
            .map(ToString::to_string)
            .collect::<Vec<_>>(),
        vec![url(1, first.1)]
    );
    for _ in 0..3 {
        host.lists[0].workers()[first.0].increment_load();
        host.lists[1].workers()[first.1].increment_load();
    }
    for seed in 2..18 {
        assert_eq!(
            pair_of(&red, seed, false),
            first,
            "same encode prefill key must hit loaded prefill tree holder (seed={seed})"
        );
    }
    let (blue_p, blue_d) = pair_of(&blue, 1, false);
    assert_ne!(
        blue_p, first.0,
        "distinct encode prefill key must miss loaded prefill tree holder"
    );
    assert_eq!(blue_d, first.1, "encode decode tree keeps raw token key");
    let blue_hit = trees[0].match_prefix_with_counts(&blue);
    assert_eq!(blue_hit.matched_token_count, blue.len());
    assert_eq!(
        blue_hit
            .matched_tenants
            .iter()
            .map(ToString::to_string)
            .collect::<Vec<_>>(),
        vec![url(0, blue_p)]
    );
}

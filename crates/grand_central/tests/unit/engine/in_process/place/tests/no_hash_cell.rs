//! The cases of a request the one call makes under a document that reads no
//! block of a request (`AppliedSpec::reads_no_block`): no value is made of
//! its prompt's hashes, no cell is filled and no model's block size is
//! looked up. Its facts hold the prompt's sizes as that value writes them,
//! and no size of a block.

use super::*;

/// Six presets no stage of which declares a request's hashes.
const UNREAD: [&str; 6] = [
    "power_of_two",
    "least_load",
    "manual",
    "consistent_hashing",
    "round_robin",
    "random",
];

/// The seeds every request here states.
const SEEDS: HashSeeds = HashSeeds {
    event: 3,
    partition: 7,
};

/// A stage that declares a request's token hashes, as a host's own stage
/// that reads them does and as a plugin's row does: each answers its needs
/// where the document is validated. It orders nothing.
#[derive(Debug)]
struct Declares;

impl Lifecycle for Declares {}

impl Scorer for Declares {
    fn name(&self) -> &'static str {
        "declares-hashes"
    }

    fn score(&self, _: &RequestFacts<'_>, _: &[Candidate], _: &[u32], out: &mut [f32]) -> TieBand {
        out.fill(0.0);
        TieBand::NORMALIZED
    }

    fn needs(&self) -> Needs {
        Needs::NONE.with_token_hashes()
    }
}

/// What a request holds of its prompt beside the size of one block: how
/// many blocks, what they hash, the partition's seed and the three sizes.
fn beside_the_block_size(facts: &RequestFacts<'_>) -> (usize, HashKind, u64, [u32; 3]) {
    let sizes = [facts.prompt_tokens, facts.prompt_chars, facts.prompt_bytes];
    (
        facts.block_hashes.len(),
        facts.hash_kind,
        facts.namespace_seed,
        sizes,
    )
}

/// The four prompts a request is made of: token ids, a text, both, neither.
fn prompts<'a>(ids: &'a [u32], text: &'a str) -> [(Option<&'a [u32]>, Option<&'a str>); 4] {
    [
        (Some(ids), None),
        (None, Some(text)),
        (Some(ids), Some(text)),
        (None, None),
    ]
}

/// The facts the hashes' value writes of a prompt under `spec`, for a model
/// with no block size of record, into a request that holds the partition's
/// seed and no size: what a request was made with before the call wrote
/// the sizes itself. A request with no prompt makes no value.
fn by_value<'a>(
    value: &'a PromptHashes,
    tokens: Option<&[u32]>,
    text: Option<&str>,
) -> RequestFacts<'a> {
    let mut facts = RequestFacts {
        namespace_seed: SEEDS.partition,
        ..RequestFacts::default()
    };
    if tokens.is_some() || text.is_some() {
        value.write_to(&mut facts);
    }
    facts
}

/// Under a preset that reads no block, a request is made with no cell
/// filled and no list. Its facts hold what the hashes' value writes of its
/// prompt but the size of one block, which stays `0`: the partition's seed,
/// what its blocks would hash and its three sizes, for token ids, a text,
/// both and neither.
#[test]
fn a_request_under_a_document_that_reads_no_block_fills_no_hash_cell() {
    let list = pool(8);
    let members = PublishedList::new(Arc::clone(&list));
    let ids: Vec<u32> = (500..800).collect();
    let text: String = (0..300).map(|at| format!("{at:04}")).collect();
    for name in UNREAD {
        let engine = hosted(preset(name));
        let spec = engine.standing_spec();
        assert!(spec.reads_no_block(), "{name}");
        for (tokens, text) in prompts(&ids, &text) {
            let said = format!("{name}, ids {}, text {}", tokens.is_some(), text.is_some());
            let request = PlaceRequest {
                prompt: Prompt {
                    tokens,
                    text,
                    seeds: SEEDS,
                    ..Prompt::NONE
                },
                ..PlaceRequest::of(MODEL, WorkerLists::Single(members.lent()))
            };
            let call = Call::default();
            let made = Made::asked(engine.loaded(), &request, &call);
            let facts = made.make(spec).facts;
            let value = PromptHashes::under_document(spec, None, tokens, text, SEEDS);
            let before = by_value(&value, tokens, text);
            assert_eq!(
                beside_the_block_size(&facts),
                beside_the_block_size(&before),
                "{said}"
            );
            assert_eq!(facts.block_size, 0, "{said}: no size of a block");
            assert!(call.hashes.get().is_none(), "{said}: no cell is filled");
            assert!(made.hashed_whole(spec).is_none(), "{said}: no list");
        }
    }
}

/// Under a document a stage of which declares a request's hashes, a request
/// is made as before, field for field: the cell is filled, and its facts
/// hold the blocks, the size of one and the sizes the hashes' value writes.
/// The stage is a stock one under two presets, and one its host registers
/// beside a preset that reads no block by itself.
#[test]
fn a_request_under_a_document_that_reads_blocks_is_made_as_before() {
    let mut stages = StageRegistry::builtin();
    let added = stages.scorer("declares-hashes", || Box::new(Declares));
    added.expect("a free name");
    let mut declared = PolicySpec::preset("power_of_two").expect("a built-in preset");
    declared.generation = 1;
    for profile in declared.profiles.values_mut() {
        profile.score.push("declares-hashes".into());
    }
    let declared = AppliedSpec::validate_in(&declared, &stages, &[]);
    let declared = InProcess::new(declared.expect("the document validates"));
    let engines = [
        ("cache_aware", hosted(preset("cache_aware"))),
        ("prefix_hash", hosted(preset("prefix_hash"))),
        ("a stage that declares hashes", hosted(declared)),
    ];
    let list = pool(8);
    let members = PublishedList::new(Arc::clone(&list));
    let ids: Vec<u32> = (500..800).collect();
    let text: String = (0..300).map(|at| format!("{at:04}")).collect();
    for (name, engine) in engines {
        let spec = engine.standing_spec();
        assert!(!spec.reads_no_block(), "{name}");
        for (tokens, text) in prompts(&ids, &text) {
            let said = format!("{name}, ids {}, text {}", tokens.is_some(), text.is_some());
            let request = PlaceRequest {
                prompt: Prompt {
                    tokens,
                    text,
                    seeds: SEEDS,
                    ..Prompt::NONE
                },
                ..PlaceRequest::of(MODEL, WorkerLists::Single(members.lent()))
            };
            let call = Call::default();
            let made = Made::asked(engine.loaded(), &request, &call);
            let facts = made.make(spec).facts;
            let value = PromptHashes::under_document(spec, None, tokens, text, SEEDS);
            let before = by_value(&value, tokens, text);
            assert_eq!(
                beside_the_block_size(&facts),
                beside_the_block_size(&before),
                "{said}"
            );
            assert_eq!(facts.block_hashes, before.block_hashes, "{said}");
            assert_eq!(facts.block_size, before.block_size, "{said}");
            let prompted = tokens.is_some() || text.is_some();
            assert_eq!(call.hashes.get().is_some(), prompted, "{said}: the cell");
            assert_eq!(facts.block_size > 0, prompted, "{said}: a block's size");
            // Token ids are hashed under each: the host's stage declares
            // that kind of hash alone.
            if tokens.is_some() {
                assert!(!facts.block_hashes.is_empty(), "{said}: blocks");
            }
        }
    }
}

/// A stage that reads what the workers hold of a request and declares none
/// of its hashes, as a host's own stage and a plugin's row can. It orders
/// nothing.
#[derive(Debug)]
struct Holds;

impl Lifecycle for Holds {}

impl Scorer for Holds {
    fn name(&self) -> &'static str {
        "reads-holders"
    }

    fn score(&self, _: &RequestFacts<'_>, _: &[Candidate], _: &[u32], out: &mut [f32]) -> TieBand {
        out.fill(0.0);
        TieBand::NORMALIZED
    }

    fn needs(&self) -> Needs {
        Needs {
            affinity: true,
            ..Needs::default()
        }
    }
}

/// A host that knows one block size for every model: four tokens, which
/// is not the view's.
struct Learned;

impl CacheIndexes for Learned {
    fn index(&self, _: &str) -> Option<Arc<dyn CacheIndex>> {
        None
    }

    fn block_size(&self, _: &str) -> Option<u32> {
        Some(4)
    }
}

/// A stage can read what the workers hold of a request and declare none of
/// its hashes: the stock `warmup-slice` does, and a host's own stage can.
/// The lookup that names a request's holders counts the request's blocks
/// by the size of one for such a stage. Under a document whose stages
/// declare no hashes and one of which reads the holders, a request is made
/// as before, field for field: the cell is filled, and the size of a block
/// is its model's size of record, which is not the view's. The stage is
/// the stock slice as a profile's one scorer, the slice in a shadow profile
/// alone under a live profile that reads no block, and a host's own stage
/// beside a preset that reads none.
#[test]
fn a_request_under_a_document_that_reads_what_workers_hold_is_made_as_before() {
    let mut sliced = PolicySpec::preset("consistent_hashing").expect("a built-in preset");
    sliced.generation = 1;
    for profile in sliced.profiles.values_mut() {
        profile.score = vec!["warmup-slice".into()];
    }
    let slice = sliced.profiles.values().next().cloned();
    let mut shadowed = PolicySpec::preset("power_of_two").expect("a built-in preset");
    shadowed.generation = 1;
    shadowed
        .profiles
        .insert("slice".into(), slice.expect("the sliced profile"));
    shadowed.bindings[0].shadow = Some(ShadowSpec::Profile("slice".into()));
    let mut stages = StageRegistry::builtin();
    let added = stages.scorer("reads-holders", || Box::new(Holds));
    added.expect("a free name");
    let mut held = PolicySpec::preset("power_of_two").expect("a built-in preset");
    held.generation = 1;
    for profile in held.profiles.values_mut() {
        profile.score.push("reads-holders".into());
    }
    let held = AppliedSpec::validate_in(&held, &stages, &[]);
    let held = InProcess::new(held.expect("the document validates"));
    let engines = [
        ("warmup-slice alone", engine_of(&sliced)),
        ("warmup-slice in a shadow alone", engine_of(&shadowed)),
        ("a stage that reads holders", held),
    ];
    let list = pool(8);
    let members = PublishedList::new(Arc::clone(&list));
    let ids: Vec<u32> = (500..800).collect();
    let text: String = (0..300).map(|at| format!("{at:04}")).collect();
    for (name, engine) in engines {
        engine.affinity.set_indexes(Arc::new(Learned));
        let engine = hosted(engine);
        let spec = engine.standing_spec();
        let needs = spec.needs();
        let hashes = needs.token_hashes || needs.text_hashes;
        assert!(needs.affinity && !hashes, "{name}: holders, no hashes");
        assert!(!spec.reads_no_block(), "{name}");
        assert_ne!(spec.block_size(), 4, "{name}: the view's size");
        for (tokens, text) in prompts(&ids, &text) {
            let said = format!("{name}, ids {}, text {}", tokens.is_some(), text.is_some());
            let request = PlaceRequest {
                prompt: Prompt {
                    tokens,
                    text,
                    seeds: SEEDS,
                    ..Prompt::NONE
                },
                ..PlaceRequest::of(MODEL, WorkerLists::Single(members.lent()))
            };
            let call = Call::default();
            let made = Made::asked(engine.loaded(), &request, &call);
            let facts = made.make(spec).facts;
            let value = PromptHashes::under_document(spec, Some(4), tokens, text, SEEDS);
            let before = by_value(&value, tokens, text);
            assert_eq!(
                beside_the_block_size(&facts),
                beside_the_block_size(&before),
                "{said}"
            );
            assert_eq!(facts.block_hashes, before.block_hashes, "{said}");
            assert_eq!(facts.block_size, before.block_size, "{said}");
            let prompted = tokens.is_some() || text.is_some();
            assert_eq!(call.hashes.get().is_some(), prompted, "{said}: the cell");
            assert_eq!(facts.block_size > 0, prompted, "{said}: a block's size");
            // Token ids are counted by the model's size of record, which
            // a size of `0` would read as the view's.
            if tokens.is_some() {
                assert_eq!(facts.block_size, 4, "{said}: the size of record");
            }
        }
    }
}

/// A document put in force turns the word for the next request made: under
/// one that reads no block a request states no size of a block and fills no
/// cell, under one that reads blocks it is hashed, and under the next that
/// reads none it states no size again.
#[test]
fn a_document_put_in_force_turns_the_word_for_the_next_request() {
    let engine = hosted(preset("power_of_two"));
    let list = pool(8);
    let members = PublishedList::new(Arc::clone(&list));
    let ids: Vec<u32> = (500..800).collect();
    let request = PlaceRequest {
        prompt: Prompt {
            tokens: Some(&ids),
            seeds: SEEDS,
            ..Prompt::NONE
        },
        ..PlaceRequest::of(MODEL, WorkerLists::Single(members.lent()))
    };
    // The size of a block the request states, its blocks, and whether its
    // making filled the cell.
    let made_now = || {
        let call = Call::default();
        let made = Made::asked(engine.loaded(), &request, &call);
        let facts = made.make(engine.standing_spec()).facts;
        let filled = call.hashes.get().is_some();
        (facts.block_size, facts.block_hashes.len(), filled)
    };
    let put = |name: &str, generation: u64| {
        let mut next = PolicySpec::preset(name).expect("a built-in preset");
        next.generation = generation;
        let next = AppliedSpec::validate(&next).expect("the document validates");
        engine.apply(next).expect("a number above the standing one");
    };
    assert_eq!(made_now(), (0, 0, false), "it reads no block");
    put("cache_aware", 2);
    let (size, blocks, filled) = made_now();
    assert!(size > 0 && blocks > 0 && filled, "it reads blocks");
    put("least_load", 3);
    assert_eq!(made_now(), (0, 0, false), "it reads no block again");
}

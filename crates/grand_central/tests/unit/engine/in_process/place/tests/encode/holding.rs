//! What an encode request's placement states of its prefill: the share of
//! the request's blocks that worker holds, as a pair's placement states it,
//! where the request's own profile reads who holds the prompt at the
//! prefill phase. A count that credits a remainder takes the prefill's send
//! less that share.

use super::{super::unleased::counted, *};
use crate::{
    document::spec::{IndexKind, IndexSpec, ScoreSpec, ScoreStage},
    engine::decision::{Overlap, OverlapSource},
};

/// A prompt's tokens.
const PROMPT: u32 = 4_096;
/// The deepest boundary the prompt reaches.
const HEAD: u32 = 256;

/// The encode presets with `prefill` on the prefills and `round_robin` on
/// the decodes and on the encoders, under a hash index with two
/// boundaries. A `cache_aware` prefill side stands as a gateway's flags
/// mean it under a hash index: no warm-up stage, and a match threshold of
/// 0. `credit` writes the uncached credit on it.
fn document(prefill: &str, credit: bool) -> PolicySpec {
    let side = "round_robin";
    let mut document = PolicySpec::epd_presets(side, prefill, side).expect("presets");
    document.generation = 1;
    document.view.boundaries = vec![64, HEAD];
    let hash = IndexSpec {
        kind: IndexKind::Hash,
        ..IndexSpec::default()
    };
    document.index.insert("*".into(), hash);
    let profile = document.profiles.get_mut("prefill");
    let profile = profile.expect("the prefill side's profile");
    profile.score.retain(|stage| stage.name() != "warmup-slice");
    for stage in &mut profile.score {
        if let ScoreSpec::Params(ScoreStage::PrefixAffinity(prefix)) = stage {
            prefix.threshold = Some(0.0);
            if credit {
                let spill = prefix.spill.get_or_insert_with(Default::default);
                spill.uncached_credit = Some(true);
            }
        }
    }
    document
}

/// Two prefills, two decodes and one encoder.
fn lists() -> Three {
    Three::of([2, 2, 1], |_, _| false)
}

/// One encode request of the prompt `tokens` and one item over `three`,
/// placed and sent on both sides: its prefill, and what its placement
/// states that worker holds.
fn send(engine: &'static InProcess, three: &Three, tokens: &[u32]) -> (WorkerId, Overlap) {
    send_at(engine, three, tokens, 0)
}

/// [`send`] at the request's `attempt`: 0 is its first ask, and 1 a retry
/// that names no worker as tried.
fn send_at(
    engine: &'static InProcess,
    three: &Three,
    tokens: &[u32],
    attempt: u8,
) -> (WorkerId, Overlap) {
    let keys = [Identity::hashed(1)];
    let items = EncodeItems {
        keys: &keys,
        ..EncodeItems::default()
    };
    let request = PlaceRequest {
        attempt,
        prompt: Prompt {
            tokens: Some(tokens),
            ..Prompt::NONE
        },
        ..asking(three.lists((&[PLAIN], &[1, 1])), items)
    };
    let mut placement = engine.place(&request).expect("an encode request's pair");
    assert_eq!(placement.encoders.workers().len(), 1, "the item's encoder");
    placement.sent(Side::Prefill);
    placement.sent(Side::Decode);
    (worker_id(placement.worker.as_ref()), placement.overlap)
}

/// An encode request's placement states what its prefill holds, as a
/// pair's does. A prompt's first request states a miss of its blocks. Its
/// next goes back to that prefill, which the engine's record of sent
/// prefixes names at the head of 256 tokens, the deepest boundary the
/// prompt reaches: the placement states that head of the prompt's blocks.
/// A retry states it as a first ask does, as a pair's retry does. No
/// admission stands here: the statement is the pick's, in every band.
#[test]
fn an_encode_requests_placement_states_what_its_prefill_holds() {
    let engine = hosted(engine_of(&document("cache_aware", false)));
    let three = lists();
    let tokens: Vec<u32> = (0..PROMPT).collect();
    let (prefill, said) = send(engine, &three, &tokens);
    let missed = (u32::from(said.blocks), u32::from(said.of), said.source);
    let stated = (0, PROMPT / 16, OverlapSource::None);
    assert_eq!(missed, stated, "a miss is stated");
    let held = (HEAD / 16, PROMPT / 16, OverlapSource::Predictor);
    for attempt in [0, 1] {
        let (again, said) = send_at(engine, &three, &tokens, attempt);
        assert_eq!(again, prefill, "the prompt goes back to its prefill");
        assert_eq!(
            (u32::from(said.blocks), u32::from(said.of), said.source),
            held,
            "attempt {attempt}"
        );
    }
}

/// Under a prefill profile that reads no holder the placement states
/// none, for a prompt's first request and for its next: nothing names a
/// worker that holds it.
#[test]
fn an_encode_request_whose_prefill_profile_reads_no_holder_states_none() {
    let engine = hosted(engine_of(&document("round_robin", false)));
    let three = lists();
    let tokens: Vec<u32> = (0..PROMPT).collect();
    for _ in 0..2 {
        let (_, said) = send(engine, &three, &tokens);
        assert_eq!(
            (said.blocks, said.of, said.source),
            (0, 0, OverlapSource::None)
        );
    }
}

/// An encode host's own documents say the word a pass states by, as a
/// pair's do: under the `epd` presets whose prefill profile reads who
/// holds a prompt the build says it, and under those that read none it
/// says none. The word is the lookup's under both, by the call the encode
/// pass asks it through. The documents written by hand, one of them
/// stating a request field, stand in the pair's case of the same name.
#[test]
fn the_documents_word_of_its_prefills_holders_is_the_lookups() {
    let words = |document: &PolicySpec, model: &str| {
        let made = engine_of(document);
        let spec = made.standing_spec();
        let rules = spec.engine();
        let looked = rules.profile_reads_affinity(model, Phase::Prefill);
        assert_eq!(rules.encode_states_prefill(model), looked, "{model}");
        (rules.prefills_read_holders(), looked)
    };
    let reads = document("cache_aware", false);
    assert_eq!(words(&reads, MODEL), (true, true), "every binding reads");
    let drawn = document("round_robin", false);
    assert_eq!(words(&drawn, MODEL), (false, false), "none reads");
}

/// Under the uncached credit an encode request's prefill send counts what
/// is left by the engine's record of sent prefixes, as a pair's does: the
/// prefill profile's count takes the send less the share of its tokens
/// that the placement states its prefill holds. A prompt's first request
/// is a miss and counts whole. Its next goes back to that prefill, and
/// counts the prompt less the head.
#[test]
fn an_encode_requests_prefill_send_counts_what_is_left_under_the_uncached_credit() {
    let engine = hosted(engine_of(&document("cache_aware", true)));
    let three = lists();
    let tokens: Vec<u32> = (0..PROMPT).collect();
    let (prefill, _) = send(engine, &three, &tokens);
    let whole = counted(engine, prefill).0[1];
    assert_eq!(whole, u64::from(PROMPT), "a miss counts whole");
    let (again, said) = send(engine, &three, &tokens);
    assert_eq!(again, prefill, "the prompt goes back to its prefill");
    assert_eq!(u32::from(said.blocks), HEAD / 16, "{said:?}");
    let sent = counted(engine, prefill).0[1] - whole;
    assert_eq!(sent, u64::from(PROMPT - HEAD), "the send less the head");
}

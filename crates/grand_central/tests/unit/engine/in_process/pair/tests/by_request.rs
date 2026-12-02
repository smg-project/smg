//! The cases of a host's pair under a document whose pair bindings ask a
//! fact of the request. The pair's first decision runs under the binding
//! its request takes: by the engine's entry for a whole decision, by the
//! guard's, and by the pair's draws. The decode a guard asks again runs the
//! one decode profile the model's pair bindings name. A pair's rows rest
//! by the word of the binding its request takes. A request is named who
//! holds its prompt at the prefill by its own binding's profile, and at
//! the decode by the model's one decode profile.

use super::{
    affinity::{
        blocks_for_decodes, column_lengths, decode_binding_ahead,
        the_decode_stays_and_the_prefills_turn,
    },
    *,
};
use crate::{document::spec::Bounds, engine::decision::Overlap};

/// The fewest token ids of a prompt the document's first binding takes.
const LONG: u32 = 4_096;

/// The place of the decode profile among the document's three, which
/// stand in the order of their names: `decode`, `long`, `prefill`.
const DECODE: u16 = 0;

/// The place of the prefill profile of the first binding, `long`.
const LONG_PREFILL: u16 = 1;

/// The place of the prefill profile of the second binding, `prefill`.
const PREFILL: u16 = 2;

/// No standing veto of the host on either list.
const UNMASKED: [[&[u32]; 2]; 2] = [[&[], &[]], [&[], &[]]];

/// A host of `prefills` and `decodes` workers under the pair presets
/// `prefill` and `decode`, stated by two bindings. A prompt of [`LONG`]
/// token ids or more pairs under the prefill profile `long`, a copy of the
/// preset's, and every other request under `prefill`. Both bindings name
/// the one decode profile.
fn by_size(prefill: &str, decode: &str, prefills: usize, decodes: usize) -> Host {
    let mut document = PolicySpec::pair_presets(prefill, decode).expect("the pair presets");
    stated_twice(&mut document, 0, LONG);
    host_of(document, prefills, decodes)
}

/// States the pair's binding at `at` of `document` twice: ahead for the
/// prompts of `least` token ids or more, under the prefill profile `long`,
/// a copy of the document's `prefill`, and then as it stood.
fn stated_twice(document: &mut PolicySpec, at: usize, least: u32) {
    let long = document.profiles["prefill"].clone();
    document.profiles.insert("long".to_owned(), long);
    let mut first = document.bindings[at].clone();
    first.matcher.prompt_tokens = Some(Bounds {
        min: Some(least),
        max: None,
    });
    first
        .profiles
        .insert("prefill".to_owned(), "long".to_owned());
    document.bindings.insert(at, first);
}

/// The host's request of `tokens` token ids for a pair over its lists,
/// every pair open, its decode sent `later` or with its prefill.
fn sized<'a>(host: &'a Host, classes: &'a PartnerClasses, tokens: u32, later: bool) -> Asks<'a> {
    let mut stated = host.asks(classes, later);
    stated.0.facts = RequestFacts {
        prompt_tokens: tokens,
        ..facts()
    };
    stated
}

/// The place of the profile that ran a decision's pick, as its trace
/// names it.
fn ran(decision: &Decision) -> u16 {
    decision.pick().expect("a pick").trace.profile
}

/// A host's pair is decided under the binding its request takes, by the
/// engine's entry for a whole decision: the pick's trace names that
/// binding's prefill profile, and the pair names a worker of each list.
#[test]
fn a_hosts_pair_is_decided_under_the_binding_its_request_takes() {
    let host = by_size("round_robin", "round_robin", 2, 2);
    let classes = every(2, 2);
    for (tokens, prefill) in [
        (LONG, LONG_PREFILL),
        (u32::MAX, LONG_PREFILL),
        (LONG - 1, PREFILL),
        (0, PREFILL),
    ] {
        let asks = sized(&host, &classes, tokens, false);
        let outcome = leased(&host, &asks, Instant::now());
        assert_eq!(ran(&outcome.decision), prefill, "{tokens} token ids");
        let (prefill, decode) = host.picked(&outcome.decision);
        assert!(prefill < 2 && decode < 2, "{tokens} token ids");
    }
}

/// The decode a guard asks again behind its prefill asks no fact of the
/// request its call makes. Whichever binding the first decision ran under,
/// and whichever the call's request would take, the call runs the model's
/// one decode profile: its trace names that profile, and its pick keeps
/// the prefill the guard holds and the decode that prefill was paired with.
#[test]
fn the_guards_decode_call_runs_the_one_decode_profile_whatever_its_request_states() {
    let host = by_size("round_robin", "round_robin", 1, 2);
    let classes = every(1, 2);
    for (first, again, prefill) in [(LONG, 9, LONG_PREFILL), (9, LONG, PREFILL)] {
        let (asks, now) = (sized(&host, &classes, first, true), Instant::now());
        let guard = DecisionGuard::decide_under(&host.engine, GatewayId::LOCAL, &asks, now);
        let mut guard = guard.expect("a decision");
        assert_eq!(ran(guard.decision()), prefill, "{first} token ids");
        let held = host.picked(guard.decision());
        guard.dispatched(now);

        let asks = sized(&host, &classes, again, true);
        let called = *guard.decide_decode_under(&asks, now).expect("a decision");
        assert!(!guard.decode_chosen(), "the call picked");
        assert_eq!(ran(&called), DECODE, "{first} then {again} token ids");
        assert_eq!(host.picked(&called), held, "{first} then {again} token ids");
    }
}

/// A pair whose two sides pick of two is decided by its draws under a
/// match too, by the two profiles of the binding its request takes. Each
/// seed's pair writes two records a side, its trace names that binding's
/// prefill profile, and its answer is the one the whole pass gives the same
/// request.
#[test]
fn a_hosts_pair_under_a_match_is_decided_by_its_draws() {
    use crate::engine::records::RECORDS_WRITTEN;

    let host = by_size("power_of_two", "power_of_two", 8, 8);
    let every_prefill: Vec<u32> = (0..8).collect();
    for (tokens, prefill) in [(LONG, LONG_PREFILL), (LONG - 1, PREFILL)] {
        for seed in 0..32 {
            let stated = RequestFacts {
                seed,
                prompt_tokens: tokens,
                ..facts()
            };
            let decide = |places: [Option<&[u32]>; 2]| {
                let free = Constraints::default();
                host.decide_stated(&OPEN, (stated, None), free, places, UNMASKED)
            };
            RECORDS_WRITTEN.with(|written| written.set(0));
            let drawn = decide([None, None]);
            assert_eq!(
                RECORDS_WRITTEN.with(Cell::get),
                4,
                "{tokens} token ids, seed {seed}: the pair is decided by its draws"
            );
            assert_eq!(ran(&drawn), prefill, "{tokens} token ids, seed {seed}");
            // A host that holds the request to every place of its prefill
            // list narrows nothing, and its pair is decided whole.
            let whole = decide([Some(&every_prefill[..]), None]);
            assert_eq!(
                format!("{drawn:?}"),
                format!("{whole:?}"),
                "{tokens} token ids, seed {seed}"
            );
        }
    }
}

/// A pair's rows rest by the word of the binding its request takes. The
/// document's first binding scores its prefills by their load, and its
/// second runs the round-robin profile on both sides. A short prompt's
/// pair is the second's: it is written with no read of a worker object,
/// and each seed's pick names, target for target, the workers the same
/// pair names under that binding alone. A long prompt's pair is the
/// first's, whose stages score: it reads every worker object.
#[test]
fn a_pair_under_a_match_rests_by_the_binding_its_request_takes() {
    let pair = |prefill| PolicySpec::pair_presets(prefill, "round_robin").expect("the presets");
    let mut sized = pair("round_robin");
    stated_twice(&mut sized, 0, LONG);
    let scored = pair("least_load").profiles["prefill"].clone();
    sized.profiles.insert("long".to_owned(), scored);
    let documents = [pair("round_robin"), sized.clone(), sized];
    let hosts = documents.map(|document| host_of(document, 4, 4));
    // What a worker object alone knows: a request in flight a side.
    for host in &hosts {
        host.prefills[1].increment_load();
        host.decodes[2].increment_load();
    }
    let [alone, rests, scores] = &hosts;
    for seed in 0..32 {
        let said = |host: &Host, tokens: u32| {
            let stated = RequestFacts {
                seed,
                prompt_tokens: tokens,
                ..facts()
            };
            let free = Constraints::default();
            let decision = host.decide_stated(&OPEN, (stated, None), free, [None, None], UNMASKED);
            let pick = decision.pick().expect("a pair is picked");
            (format!("{:?}", pick.targets), binding_rest::counts_read())
        };
        let short = said(rests, LONG - 1);
        assert_eq!(short, said(alone, LONG - 1), "seed {seed}");
        assert_eq!(short.1, [0, 0], "seed {seed}: no object is read");
        let long = said(scores, LONG);
        assert_eq!(long.1, [1, 1], "seed {seed}: its stages score");
    }
}

/// The token ids of the prompts [`prompt`] hashes: four whole blocks. A
/// document of the cases below takes such a prompt by its first binding
/// where the request states that many ids, and by its second under them.
const HASHED: u32 = 64;

/// One decision of a pair for the prompt `hashes`, stated as `tokens`
/// token ids and drawing by `seed`: the pair's first, or the decode's
/// again behind `held`.
fn decide_hashed(
    host: &Host,
    hashes: &PromptHashes,
    (tokens, seed): (u32, u64),
    held: Option<&Target>,
) -> Decision {
    let mut stated = RequestFacts { seed, ..facts() };
    hashes.write_to(&mut stated);
    stated.prompt_tokens = tokens;
    let free = Constraints::default();
    host.decide_stated(&OPEN, (stated, held), free, [None, None], UNMASKED)
}

/// What a decision's pick states its prefill holds of the request, as
/// its blocks held and the request's.
fn stated(decision: &Decision) -> (u16, u16) {
    let overlap = decision.pick().expect("a pick").overlap();
    (overlap.blocks, overlap.of)
}

/// A host of four workers a side whose prompts of [`HASHED`] token ids or
/// more pair under the prefill profile `long`, and its other requests
/// under `prefill`. `long` is the prefill profile of the preset `long`,
/// and `prefill` that of the preset `short`. Every decode takes its turn.
fn held_by_size(long: &str, short: &str) -> Host {
    let pair = |prefill| PolicySpec::pair_presets(prefill, "round_robin").expect("the presets");
    let mut document = pair(short);
    stated_twice(&mut document, 0, HASHED);
    let long = pair(long).profiles["prefill"].clone();
    document.profiles.insert("long".to_owned(), long);
    host_of(document, 4, 4)
}

/// A pair's request is named who holds its prompt at the prefill where the
/// prefill profile of its own binding reads holders. A long prompt goes
/// back to the prefill it was sent to under any draw, and its pick states
/// what that prefill holds. A short prompt of the same model is decided by
/// a profile that reads none. It reads no column of the prefills, its pick
/// states nothing, and nothing is kept of where it went: asked long behind
/// eight short sends, the same prompt finds no holder.
#[test]
fn a_pairs_request_is_named_its_prefills_holders_by_its_own_binding() {
    let host = held_by_size("cache_aware", "round_robin");
    let sent = prompt(&host, 1_000);
    let first = decide_hashed(&host, &sent, (HASHED, 1), None);
    assert_eq!(ran(&first), LONG_PREFILL);
    assert_eq!(stated(&first), (0, 4), "nobody was sent it");
    assert_eq!(column_lengths(), [4, 0]);
    let (prefill, _) = host.picked(&first);
    for seed in 2..34 {
        let again = decide_hashed(&host, &sent, (HASHED, seed), None);
        assert_eq!(host.picked(&again).0, prefill, "seed {seed}");
        assert_eq!(stated(&again), (4, 4), "seed {seed}");
    }

    let unsent = prompt(&host, 50_000);
    let mut prefills = BTreeSet::new();
    for seed in 0..8 {
        let short = decide_hashed(&host, &unsent, (HASHED - 1, seed), None);
        assert_eq!(ran(&short), PREFILL, "seed {seed}");
        let none = Overlap::NONE;
        assert_eq!(stated(&short), (none.blocks, none.of), "seed {seed}");
        assert_eq!(column_lengths(), [0, 0], "seed {seed}");
        prefills.insert(host.picked(&short).0);
    }
    assert_eq!(prefills.len(), 4, "{prefills:?}");
    let long = decide_hashed(&host, &unsent, (HASHED, 8), None);
    assert_eq!(stated(&long), (0, 4), "no short send was kept");
}

/// Two prefill profiles that are named the same rows read one record. A
/// prompt sent under the long prompts' profile is found by a request of
/// the other binding, and goes back to its prefill under either.
#[test]
fn two_prefill_profiles_named_alike_read_one_record_of_a_pairs_prompts() {
    let host = held_by_size("cache_aware", "cache_aware");
    let sent = prompt(&host, 1_000);
    let first = decide_hashed(&host, &sent, (HASHED, 1), None);
    let (prefill, _) = host.picked(&first);
    let sizes = [(HASHED, LONG_PREFILL), (HASHED - 1, PREFILL)];
    for (seed, (tokens, profile)) in (2..34).zip(sizes.into_iter().cycle()) {
        let again = decide_hashed(&host, &sent, (tokens, seed), None);
        assert_eq!(ran(&again), profile, "seed {seed}");
        assert_eq!(host.picked(&again).0, prefill, "seed {seed}");
        assert_eq!(stated(&again), (4, 4), "seed {seed}");
    }
}

/// A pair's decode side reads who holds a prompt by the one decode profile
/// the model's pair bindings name, whichever binding the request takes.
/// That profile reads sent prefixes alone here, behind a binding of the
/// decode phase alone, and the index of cache events holds a block for
/// every decode. A prompt's decode stays, at the pair's first decision of
/// either binding and at the decode asked again: the side is handed what
/// it sent to a worker with a block.
#[test]
fn a_pairs_decode_side_reads_its_holders_whatever_binding_its_request_takes() {
    let mut document = decode_binding_ahead(true);
    stated_twice(&mut document, 1, HASHED);
    let host = blocks_for_decodes(document, true);
    the_decode_stays_and_the_prefills_turn(&host);

    let sent = prompt(&host, 9_000);
    let first = decide_hashed(&host, &sent, (HASHED, 1), None);
    // The profiles stand behind the binding ahead's, `ahead`.
    assert_eq!(ran(&first), LONG_PREFILL + 1);
    let (_, decode) = host.picked(&first);
    for (seed, tokens) in (2..18).zip([HASHED, HASHED - 1].into_iter().cycle()) {
        let again = decide_hashed(&host, &sent, (tokens, seed), None);
        assert_eq!(host.picked(&again).1, decode, "seed {seed}");
    }
}

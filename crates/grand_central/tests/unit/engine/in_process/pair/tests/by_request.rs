//! The cases of a host's pair under a document whose pair bindings ask a
//! fact of the request. The pair's first decision runs under the binding
//! its request takes: by the engine's entry for a whole decision, by the
//! guard's, and by the pair's draws. The decode a guard asks again runs the
//! one decode profile the model's pair bindings name. A pair's rows rest
//! by the word of the binding its request takes, and its sides ask the
//! shadows that binding names.

use std::collections::BTreeMap;

use super::{
    side_shadows::{decode_again, shadowing, Seen},
    *,
};
use crate::{
    document::spec::Bounds,
    engine::{explain::shadow::ShadowSide, in_process::with_shadow::tests::Rule},
};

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
    let long = document.profiles["prefill"].clone();
    document.profiles.insert("long".to_owned(), long);
    let mut first = document.bindings[0].clone();
    first.matcher.prompt_tokens = Some(Bounds {
        min: Some(LONG),
        max: None,
    });
    first
        .profiles
        .insert("prefill".to_owned(), "long".to_owned());
    document.bindings.insert(0, first);
    host_of(document, prefills, decodes)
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

/// The decode a guard asks again behind its prefill runs under the binding
/// the request its call makes takes. Whichever binding the first decision
/// ran under, and whichever the call's request takes, the call runs the
/// model's one decode profile: its trace names that profile, and its pick
/// keeps the prefill the guard holds and the decode that prefill was paired
/// with.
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

/// The round-robin pair presets, and the document of two bindings made of
/// them: its first binding takes the long prompts and scores its prefills
/// by their load, and its second runs the round-robin profile on both
/// sides.
fn rests_by_size() -> [PolicySpec; 2] {
    let pair = |prefill| PolicySpec::pair_presets(prefill, "round_robin").expect("the presets");
    let mut sized = pair("round_robin");
    let scored = pair("least_load").profiles["prefill"].clone();
    sized.profiles.insert("long".to_owned(), scored);
    let mut first = sized.bindings[0].clone();
    first.matcher.prompt_tokens = Some(Bounds {
        min: Some(LONG),
        max: None,
    });
    first
        .profiles
        .insert("prefill".to_owned(), "long".to_owned());
    sized.bindings.insert(0, first);
    [pair("round_robin"), sized]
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
    let [stock, sized] = rests_by_size();
    let documents = [stock, sized.clone(), sized];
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

/// A decode asked again rests by the word of the binding its request
/// takes, as the pair's first decision does. A short prompt's pair is the
/// second binding's, whose profiles read nothing of a worker object: its
/// decode asked again reads none. A long prompt's pair is the first's,
/// whose prefill profile scores: its decode asked again reads its decodes'
/// objects. Each pair's two calls are read where no worker of the process
/// published a state between them ([`kept_rows::at_rest`]).
#[test]
fn a_decode_asked_again_under_a_match_rests_by_the_binding_its_request_takes() {
    let [_, sized] = rests_by_size();
    let host = host_of(sized, 4, 4);
    host.prefills[1].increment_load();
    host.decodes[2].increment_load();
    let read = [LONG - 1, LONG].map(|tokens| {
        let stated = RequestFacts {
            seed: 3,
            prompt_tokens: tokens,
            ..facts()
        };
        let free = Constraints::default;
        kept_rows::at_rest(|| {
            let first = host.decide_stated(&OPEN, (stated, None), free(), [None, None], UNMASKED);
            let pick = first.pick().expect("a pair is picked");
            let held = *pick.targets.first().expect("a target");
            let again = (stated, Some(&held));
            let again = host.decide_stated(&OPEN, again, free(), [None, None], UNMASKED);
            assert!(again.pick().is_some(), "{tokens} token ids");
            binding_rest::counts_read()
        })
    });
    assert_eq!(read, [[0, 0], [0, 1]]);
}

/// A host of two prefills and two decodes under a pair document stated by
/// two bindings ([`shadowing`]). A prompt of [`LONG`] token ids or more
/// pairs under the first, and a prompt within `rest` under the second:
/// with no bounds, every other request. `named` says which of the two
/// names its sides' shadows, the first then the second. Each side's live
/// picker takes its list's first row and each shadow's the second, so a
/// shadow that is asked takes another target.
fn shadowed_by_size(named: [bool; 2], rest: Option<Bounds<u32>>) -> (Host, Seen) {
    let next = [Some(Rule::Place(1)); 2];
    shadowing((2, 2), [Rule::Place(0); 2], next, |document| {
        let mut long = document.bindings[0].clone();
        long.matcher.prompt_tokens = Some(Bounds {
            min: Some(LONG),
            max: None,
        });
        document.bindings[0].matcher.prompt_tokens = rest;
        document.bindings.insert(0, long);
        for (binding, named) in document.bindings.iter_mut().zip(named) {
            if !named {
                binding.shadow = None;
            }
        }
    })
}

/// The counts a host is told of its pairs' shadows, a row a binding that
/// names one ([`InProcess::shadow_counts`]): the prefill's and the
/// decode's beside a pair's first decision, then the decode's beside a
/// decode decided again. Each is agreed, another target, another outcome,
/// skipped. A host is told no count of a binding that names no shadow.
fn shadow_kinds(host: &Host) -> BTreeMap<u32, [[u64; 4]; 3]> {
    let mut kinds = BTreeMap::<u32, [[u64; 4]; 3]>::new();
    let _ = host.engine.shadow_counts(|count| {
        let side = match count.side {
            ShadowSide::Prefill => 0,
            ShadowSide::Decode => 1,
            ShadowSide::DecodeAgain => 2,
            other => return assert_eq!(count.count, 0, "{other:?} counts none"),
        };
        kinds.entry(count.binding).or_default()[side][count.kind.index()] = count.count;
    });
    kinds
}

/// A pair's sides ask the shadows of the binding its request takes. A
/// pair of the binding that names them asks each side's once and counts
/// each under that binding's place. A pair of the other binding asks none
/// and counts none. So it is whichever of the two bindings names them,
/// and the pair is the live profiles' own under both.
#[test]
fn a_pair_under_a_match_asks_the_shadows_of_the_binding_its_request_takes() {
    let classes = every(2, 2);
    for (named, at, [own, other]) in [
        ([true, false], 0, [LONG, LONG - 1]),
        ([false, true], 1, [LONG - 1, LONG]),
    ] {
        let (host, seen) = shadowed_by_size(named, None);
        let now = Instant::now();
        let plain = leased(&host, &sized(&host, &classes, other, false), now);
        assert_eq!(host.picked(&plain.decision), (0, 0), "{named:?}");
        assert_eq!(seen.asks(), [0, 0], "{named:?}: the other binding's");
        let none = BTreeMap::from([(at, [[0; 4]; 3])]);
        assert_eq!(shadow_kinds(&host), none, "{named:?}");

        let shadowed = leased(&host, &sized(&host, &classes, own, false), now);
        assert_eq!(host.picked(&shadowed.decision), (0, 0), "{named:?}");
        assert_eq!(seen.asks(), [1, 1], "{named:?}");
        let counted = BTreeMap::from([(at, [[0, 1, 0, 0], [0, 1, 0, 0], [0; 4]])]);
        assert_eq!(shadow_kinds(&host), counted, "{named:?}");
    }
}

/// Where both bindings name the shadows, a pair counts under the place of
/// the binding its own request takes: a host tells the two bindings'
/// counts apart.
#[test]
fn a_pair_under_a_match_counts_its_shadows_under_its_own_binding() {
    let (host, seen) = shadowed_by_size([true, true], None);
    let classes = every(2, 2);
    let now = Instant::now();
    let pairs = |n: u64| [[0, n, 0, 0], [0, n, 0, 0], [0; 4]];
    let _ = leased(&host, &sized(&host, &classes, LONG, false), now);
    let counted = BTreeMap::from([(0, pairs(1)), (1, pairs(0))]);
    assert_eq!(shadow_kinds(&host), counted);
    for _ in 0..2 {
        let _ = leased(&host, &sized(&host, &classes, 9, false), now);
    }
    let counted = BTreeMap::from([(0, pairs(1)), (1, pairs(2))]);
    assert_eq!(shadow_kinds(&host), counted);
    assert_eq!(seen.asks(), [3, 3]);
}

/// A decode decided again behind its prefill asks the decode's shadow of
/// the binding its own call's request takes, as the call finds its decode
/// profile there, whichever binding the pair's first decision ran under.
/// Where no pair binding takes the call's request, the call runs under
/// the first of them, and asks that one's shadow. The call's decode is
/// the live profile's own in every row, and no call asks a prefill's
/// shadow.
#[test]
fn a_decode_call_under_a_match_asks_the_shadow_of_the_binding_its_own_request_takes() {
    // The second binding takes the short prompts alone: a prompt of a
    // size between the two is no binding's.
    let short = Bounds {
        min: None,
        max: Some(99),
    };
    let classes = every(2, 2);
    for (named, first, call, asked) in [
        ([true, false], LONG, LONG, 1),
        ([true, false], LONG, 9, 0),
        ([true, false], 9, LONG, 1),
        // No binding's: the first one names the shadows.
        ([true, false], LONG, 1_000, 1),
        ([false, true], 9, 9, 1),
        ([false, true], 9, LONG, 0),
        // No binding's: the first one names none.
        ([false, true], 9, 1_000, 0),
    ] {
        let row = format!("{named:?}: {first} then {call} token ids");
        let (host, seen) = shadowed_by_size(named, Some(short.clone()));
        let now = Instant::now();
        let decided = leased(&host, &sized(&host, &classes, first, true), now);
        let (before, held) = (seen.asks(), target_at(&decided.decision, 0));
        let asks = sized(&host, &classes, call, true);
        let called = decode_again(&host, &asks, (&decided, &held), now);
        assert!(called.lease.is_some(), "{row}: the call issues the decode");
        let live = host.picked(&decided.decision);
        assert_eq!(host.picked(&called.decision), live, "{row}");
        let [prefill, decode] = seen.asks();
        assert_eq!((prefill, decode), (before[0], before[1] + asked), "{row}");
        let at = u32::from(named[1]);
        let [_, _, again] = shadow_kinds(&host)[&at];
        assert_eq!(again, [0, asked, 0, 0], "{row}");
    }
}

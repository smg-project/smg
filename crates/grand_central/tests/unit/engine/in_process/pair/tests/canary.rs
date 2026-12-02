//! The cases of a pair's canary: a second pair of profiles that decides the
//! pairs of a `pd-pair` binding its share, its tenants or its header names,
//! both sides at a pair's first decision and its decode decided again. Each
//! pair is decided through the engine's own entry over the host's two lists
//! of worker objects.
//!
//! The classic router holds no canary, so every answer here is the
//! engine's own.

use std::{collections::BTreeMap, sync::atomic::AtomicU64};

use super::{
    side_shadows::{again_kinds, decode_again, side_kinds, sticky},
    *,
};
use crate::{
    document::spec::ShadowSpec,
    engine::{
        in_process::with_shadow::tests::{Rule, Takes},
        view::Header,
    },
    Draw,
};

/// The place on its side's list that a binding's own profile takes.
const LIVE: usize = 0;
/// The place a canary's profile takes.
const NEXT: usize = 1;

/// A canary by a header that names no value: the header's presence.
const BY_HEADER: &str = r#""header": { "name": "x-canary" }"#;

/// The canary's header, carried: the cases' view lists it first.
const CARRIED: [Header<'static>; 1] = [Header {
    name: 0,
    value: "on",
}];

/// A host of two prefills and two decodes that pair each with each, under
/// the stock pair document with a case's picker on each side and no filter.
/// The binding's own profile of a side takes the worker at [`LIVE`] of its
/// list. Its canary names a profile for each side of `named`, which takes
/// the worker at [`NEXT`], and decides the pairs `by` names. The host's
/// catalog says that it states each request's tenant and that it hands a
/// later decode its pair's first decision, and the view lists the canary's
/// header first. `edit` has the document before it is applied.
///
/// Beside the host: the decisions that asked each side's canary picker,
/// the prefill's then the decode's.
fn canaried(
    named: [bool; 2],
    by: &str,
    edit: impl FnOnce(&mut PolicySpec),
) -> (Host, [Arc<AtomicU64>; 2]) {
    const PICKERS: [(&str, &str); 2] = [
        ("takes-prefill", "canary-prefill"),
        ("takes-decode", "canary-decode"),
    ];
    let asked: [Arc<AtomicU64>; 2] = Default::default();
    let picker = |name: &'static str, place: usize, asked: &Arc<AtomicU64>| {
        let asked = Arc::clone(asked);
        move || -> Box<dyn Picker> {
            Box::new(Takes {
                name,
                rule: Rule::Place(place),
                asked: Arc::clone(&asked),
                named: Arc::default(),
                heard: Arc::default(),
            })
        }
    };
    let catalog = StageRegistry::builtin().stating_tenants();
    let mut catalog = catalog.following_first_decisions();
    let document = PolicySpec::pair_presets("least_load", "least_load");
    let mut document = document.expect("the pair presets");
    document.generation = 3;
    document.view.headers.insert(0, "x-canary".to_owned());
    let mut sides = BTreeMap::new();
    for (at, side) in ["prefill", "decode"].into_iter().enumerate() {
        let (own, second) = PICKERS[at];
        let added = catalog.picker(own, picker(own, LIVE, &Arc::default()));
        added.expect("a free name");
        let profile = document.profiles.get_mut(side);
        let profile = profile.expect("the side's profile");
        profile.filter.clear();
        profile.pick = own.into();
        if !named[at] {
            continue;
        }
        let added = catalog.picker(second, picker(second, NEXT, &asked[at]));
        added.expect("a free name");
        let mut twin = profile.clone();
        twin.pick = second.into();
        document.profiles.insert(second.to_owned(), twin);
        sides.insert(side, second);
    }
    let sides = serde_json::to_string(&sides).expect("the sides");
    let canary = format!(r#"{{ "profiles": {sides}, {by} }}"#);
    document.bindings[0].canary = serde_json::from_str(&canary).ok();
    assert!(document.bindings[0].canary.is_some(), "{canary}");
    edit(&mut document);
    let digest = document.digest().expect("a digest");
    let spec = AppliedSpec::validate_digested(&document, digest, &catalog, &[]);
    let spec = spec.expect("a valid document");
    (Host::under((spec, Arc::default()), 2, 2), asked)
}

/// The rule of the draw, written out: the first value of the canary's
/// stream of `opened`, in a hundred, stands under the share.
fn drawn(opened: u64, percent: u8) -> bool {
    Draw::for_stage(opened, "canary").next_u64() % 100 < u64::from(percent)
}

/// Whether the first pair of `decision` says that its binding's canary
/// decided it ([`DecodePlacing::under_canary`](crate::engine::DecodePlacing::under_canary)).
fn under_canary(decision: &Decision) -> bool {
    let pair = decision.pick().and_then(|pick| pick.targets.first()?.pair);
    pair.expect("a pair").decode_placing.under_canary()
}

/// The host's request for a pair whose decode is sent later, with no
/// session key, under `seed`.
fn unkeyed<'a>(host: &'a Host, classes: &'a PartnerClasses, seed: u64) -> Asks<'a> {
    let mut asks = host.asks(classes, true);
    asks.0.facts.session_key = Identity::NONE;
    asks.0.facts.seed = seed;
    asks
}

/// The places a pair's first decision takes on its two sides, for the
/// request `first`, and the place of the decode its guard's call takes a
/// millisecond later, for the request `again`.
fn both_calls(host: &Host, first: &Asks<'_>, again: &Asks<'_>) -> ((usize, usize), usize) {
    let now = Instant::now();
    let decided = leased(host, first, now);
    let held = target_at(&decided.decision, 0);
    let later = decode_again(host, again, (&decided, &held), now);
    let decode = host.picked(&later.decision).1;
    (host.picked(&decided.decision), decode)
}

/// A pair with no key falls to the canary by its first decision's seed,
/// both sides at once. Its decode decided again follows that decision: the
/// guard's call opens the canary's stream by the seed of the decision it
/// holds, whatever seed the call's own request states. About half of the
/// seeds fall to a share of fifty.
#[test]
fn a_pair_with_no_key_is_one_sides_at_its_first_decision_and_at_its_decode_call() {
    let (host, asked) = canaried([true; 2], r#""percent": 50"#, |_| {});
    let classes = every(2, 2);
    let mut taken = 0;
    for seed in 0..200 {
        let side = if drawn(seed, 50) { NEXT } else { LIVE };
        // The decode call's own request states a seed of the other side.
        let other = (seed + 1..).find(|&other| drawn(other, 50) != drawn(seed, 50));
        let other = other.expect("a seed of the other side");
        let first = unkeyed(&host, &classes, seed);
        let again = unkeyed(&host, &classes, other);
        let calls = both_calls(&host, &first, &again);
        assert_eq!(calls, ((side, side), side), "seed {seed}");
        taken += u64::from(side == NEXT);
    }
    assert!(
        (60..=140).contains(&taken),
        "{taken} of 200 seeds at a share of 50"
    );
    // A pair the canary takes asks its prefill profile once, and its decode
    // profile at both calls.
    let asks = asked.each_ref().map(|asked| asked.load(Ordering::Relaxed));
    assert_eq!(asks, [taken, 2 * taken]);
}

/// A pair with a session key falls to its side by the key's fingerprint, at
/// every seed and at both calls.
#[test]
fn a_keyed_pair_is_its_keys_side_at_both_calls() {
    let (host, _) = canaried([true; 2], r#""percent": 50"#, |_| {});
    let classes = every(2, 2);
    let mut taken = 0;
    for key in 0..100 {
        let key = format!("session-{key}");
        let keyed = |seed: u64| {
            let mut asks = host.asks(&classes, true);
            asks.0.facts.session_key = Identity::plain(&key);
            asks.0.facts.seed = seed;
            asks
        };
        let side = if drawn(Identity::plain(&key).hash, 50) {
            NEXT
        } else {
            LIVE
        };
        for seed in [1, 2] {
            let calls = both_calls(&host, &keyed(seed), &keyed(seed + 7));
            assert_eq!(calls, ((side, side), side), "{key} at seed {seed}");
        }
        taken += u64::from(side == NEXT);
    }
    assert!(
        (30..=70).contains(&taken),
        "{taken} of 100 keys at a share of 50"
    );
}

/// A canary by tenants and one by a header draw nothing: a pair is the
/// canary's by what its request states, at every seed and at both calls.
#[test]
fn a_canary_by_tenants_or_by_a_header_takes_its_pairs_at_both_calls() {
    let classes = every(2, 2);
    let (by_tenants, _) = canaried([true; 2], r#""tenants": ["gold"]"#, |_| {});
    let (by_header, _) = canaried([true; 2], BY_HEADER, |_| {});
    for seed in 0..20 {
        let tenants = [
            (Identity::plain("gold"), NEXT),
            (Identity::plain("silver"), LIVE),
            (Identity::NONE, LIVE),
        ];
        for (tenant, side) in tenants {
            let stated = |seed: u64| {
                let mut asks = unkeyed(&by_tenants, &classes, seed);
                asks.0.facts.tenant = tenant;
                asks
            };
            let calls = both_calls(&by_tenants, &stated(seed), &stated(seed + 1));
            assert_eq!(calls, ((side, side), side), "{tenant:?} at seed {seed}");
        }
        for (headers, side) in [(&CARRIED[..], NEXT), (&[][..], LIVE)] {
            let stated = |seed: u64| {
                let mut asks = unkeyed(&by_header, &classes, seed);
                asks.0.facts.headers = headers;
                asks
            };
            let calls = both_calls(&by_header, &stated(seed), &stated(seed + 1));
            assert_eq!(calls, ((side, side), side), "{headers:?} at seed {seed}");
        }
    }
}

/// A decode asked again by a caller that holds no first decision is handed
/// no seed: the lists' own entry here, and a controller's call. A pair with
/// no key under a share is then decided by the binding's own decode
/// profile, whichever side its first decision took: a second draw would put
/// a pair on both sides. A key is the call's own request's, and its pair
/// follows it there too.
///
/// Each decision's pair says the answer of the canary at its own call
/// ([`under_canary`]), and never the held pair's: the call that draws
/// nothing says no canary behind a pair the canary took. So it does under
/// a canary of the prefill side alone, where the decode it takes is the
/// one a pair of the canary takes.
#[test]
fn a_decode_call_that_holds_no_first_decision_draws_nothing_for_a_pair_with_no_key() {
    let classes = every(2, 2);
    // The decode's place and its pair's word of the canary, by the lists'
    // own entry behind a first decision the canary took on `first`.
    let later = |host: &Host, asks: &Asks<'_>, first: (usize, usize)| {
        let decided = leased(host, asks, Instant::now());
        assert_eq!(host.picked(&decided.decision), first);
        assert!(under_canary(&decided.decision), "the first decision");
        let held = target_at(&decided.decision, 0);
        let (mut request, now) = (asks.0, Instant::now());
        let lists = &asks.1;
        let again = lists.decide(&host.engine, None, now, &mut request, Some(&held));
        (host.picked(&again).1, under_canary(&again))
    };
    let seed = (0..).find(|&seed| drawn(seed, 50));
    let seed = seed.expect("a seed the canary takes");
    let (host, _) = canaried([true; 2], r#""percent": 50"#, |_| {});
    let bare = unkeyed(&host, &classes, seed);
    let own = later(&host, &bare, (NEXT, NEXT));
    assert_eq!(own, (LIVE, false), "the binding's own decode profile");
    let key = (0..).map(|key| format!("session-{key}"));
    let key = key
        .take(64)
        .find(|key| drawn(Identity::plain(key).hash, 50));
    let key = key.expect("a key the canary takes");
    let mut keyed = host.asks(&classes, true);
    keyed.0.facts.session_key = Identity::plain(&key);
    let follows = later(&host, &keyed, (NEXT, NEXT));
    assert_eq!(follows, (NEXT, true), "the key's side");
    let (prefill_alone, _) = canaried([true, false], r#""percent": 50"#, |_| {});
    let bare = unkeyed(&prefill_alone, &classes, seed);
    let same_decode = later(&prefill_alone, &bare, (NEXT, LIVE));
    assert_eq!(same_decode, (LIVE, false), "the same decode, no canary");
}

/// A pair says whether its binding's canary decided it at each of its two
/// decisions, by that call's own test: the first decision by its seed, and
/// the decode its guard asks again by the seed of the decision it holds.
/// A pair the canary leaves says no canary at both.
#[test]
fn a_pair_says_at_both_calls_whether_its_canary_decided_it() {
    let (host, _) = canaried([true; 2], r#""percent": 50"#, |_| {});
    let classes = every(2, 2);
    for seed in 0..64 {
        let asks = unkeyed(&host, &classes, seed);
        let now = Instant::now();
        let decided = leased(&host, &asks, now);
        let held = target_at(&decided.decision, 0);
        let later = decode_again(&host, &asks, (&decided, &held), now);
        let said = [&decided.decision, &later.decision].map(under_canary);
        assert_eq!(said, [drawn(seed, 50); 2], "seed {seed}");
    }
}

/// A pair the pair's default makes is its canary's where the canary took
/// it: the default pairs the sides the canary's test chose, and its pair
/// says so. With the prefill side masked whole every decision here is the
/// default's, by the lifted veto its trace names.
#[test]
fn a_pair_the_default_makes_says_its_canary_too() {
    use crate::engine::decision::LiftedVeto;

    let healthy = |document: &mut PolicySpec| {
        for profile in document.profiles.values_mut() {
            profile.filter.push("healthy".into());
        }
    };
    let (host, _) = canaried([true; 2], BY_HEADER, healthy);
    let classes = every(2, 2);
    for (headers, taken) in [(&CARRIED[..], true), (&[][..], false)] {
        let mut asks = unkeyed(&host, &classes, 1);
        asks.0.facts.headers = headers;
        asks.1.prefill_stalled = &[0, 1];
        let decided = leased(&host, &asks, Instant::now());
        let lifted = decided.decision.trace().lifted;
        assert_eq!(lifted, LiftedVeto::Liveness, "the default's pair");
        assert_eq!(under_canary(&decided.decision), taken);
    }
}

/// Under a binding that names no canary, a decode call reads the seed of
/// the decision it holds nowhere: behind first decisions of two seeds, one
/// call's request is decided alike, to the trace.
#[test]
fn a_decode_call_under_no_canary_is_decided_alike_behind_any_first_seed() {
    let plain = |document: &mut PolicySpec| document.bindings[0].canary = None;
    let (host, asked) = canaried([true; 2], r#""percent": 50"#, plain);
    let classes = every(2, 2);
    let again = unkeyed(&host, &classes, 9);
    let now = Instant::now();
    let behind = |seed: u64| {
        let first = unkeyed(&host, &classes, seed);
        let decided = leased(&host, &first, now);
        let held = target_at(&decided.decision, 0);
        decode_again(&host, &again, (&decided, &held), now).decision
    };
    let one = behind(1);
    assert_eq!(host.picked(&one), (LIVE, LIVE));
    for seed in 2..40 {
        assert_eq!(behind(seed), one, "seed {seed}");
    }
    let asks = asked.each_ref().map(|asked| asked.load(Ordering::Relaxed));
    assert_eq!(asks, [0, 0]);
}

/// A canary may name one side. The other is decided by the binding's own
/// profile, in a pair the canary takes too. A pair's trace is its prefill
/// side's: under a canary that names the decode side alone it names the
/// binding's own prefill profile, as the trace of a pair the canary left
/// does.
#[test]
fn a_canary_that_names_one_side_leaves_the_other_to_the_bindings_own_profile() {
    let classes = every(2, 2);
    let cases = [
        ([true, false], (NEXT, LIVE), "canary-prefill"),
        ([false, true], (LIVE, NEXT), "prefill"),
    ];
    for (named, places, traced) in cases {
        let mut profiles = Vec::new();
        let names = |document: &mut PolicySpec| profiles.extend(document.profiles.keys().cloned());
        let (host, _) = canaried(named, r#""percent": 100"#, names);
        let asks = unkeyed(&host, &classes, 1);
        let calls = both_calls(&host, &asks, &asks);
        assert_eq!(calls, (places, places.1), "{named:?}");
        let decided = leased(&host, &asks, Instant::now());
        let under = decided.decision.trace().made_under().map(usize::from);
        let under = under.and_then(|at| profiles.get(at));
        assert_eq!(under.map(String::as_str), Some(traced), "{named:?}");
    }
}

/// A side its binding's sessions rule places is placed under the profile
/// that decides its pair. The rule here leaves a new session to the side's
/// profile: a keyed pair the canary takes goes where the canary's side
/// profiles send it, with the rule's verdict on each side, and a keyed pair
/// the canary leaves goes where the binding's own profiles send it. The
/// rule's run of the prefill side is traced under the profile it ran.
#[test]
fn a_keyed_pair_under_a_sessions_rule_is_placed_by_the_profiles_that_decide_it() {
    let mut profiles = Vec::new();
    let under_a_rule = |document: &mut PolicySpec| {
        sticky(document);
        profiles.extend(document.profiles.keys().cloned());
    };
    let (host, asked) = canaried([true; 2], r#""tenants": ["gold"]"#, under_a_rule);
    let classes = every(2, 2);
    let pairs = [
        ("gold", NEXT, "session-a", "canary-prefill"),
        ("silver", LIVE, "session-b", "prefill"),
    ];
    for (tenant, side, key, traced) in pairs {
        let mut asks = host.asks(&classes, false);
        asks.0.facts.session_key = Identity::plain(key);
        asks.0.facts.tenant = Identity::plain(tenant);
        let decided = leased(&host, &asks, Instant::now());
        assert_eq!(host.picked(&decided.decision), (side, side), "{tenant}");
        let pick = decided.decision.pick().expect("a pair");
        let pair = pick.targets.first().and_then(|first| first.pair);
        let decode = pair.expect("a pair").decode_verdict;
        let ruled = pick.session_verdict != SessionVerdict::None && decode != DecodeVerdict::NONE;
        assert!(ruled, "{tenant}: the rule's verdict on each side");
        let under = pick.trace.made_under().map(usize::from);
        let under = under.and_then(|at| profiles.get(at));
        assert_eq!(under.map(String::as_str), Some(traced), "{tenant}");
    }
    let asks = asked.each_ref().map(|asked| asked.load(Ordering::Relaxed));
    assert_eq!(asks, [1, 1], "the canary's pickers place its one pair");
}

/// A canary's side profile whose picker leaves the placement to an
/// assignment places its side as the binding's own such profile would:
/// under no rule, by the fewest requests in flight. The worker at the
/// binding's own place of that side holds two requests here, so a pair the
/// canary takes goes to the side's other worker: at its first decision,
/// and for the decode side at its decode decided again too. A pair the
/// canary leaves keeps the binding's own places. The side's run is the
/// canary profile's: the pair's trace names it where the side is the
/// prefill's.
#[test]
fn a_canarys_side_whose_picker_leaves_the_placement_is_placed_by_the_assignment() {
    // The side, then the times each of the canary's two pickers is asked
    // for the one pair the canary takes: the assignment places the side
    // and asks no picker of it; the other side's is asked at each call
    // that decides it.
    for (side, asked_for) in [("prefill", [0, 2]), ("decode", [1, 0])] {
        let mut profiles = Vec::new();
        let by_assignment = |document: &mut PolicySpec| {
            // The picker that leaves the placement takes no scorer.
            let placed = document.profiles.get_mut(&format!("canary-{side}"));
            let placed = placed.expect("the canary's profile of the side");
            placed.score.clear();
            placed.pick = "manual".into();
            profiles.extend(document.profiles.keys().cloned());
        };
        let (host, asked) = canaried([true; 2], r#""tenants": ["gold"]"#, by_assignment);
        let workers = if side == "prefill" {
            &host.prefills
        } else {
            &host.decodes
        };
        (0..2).for_each(|_| workers[LIVE].increment_load());
        let classes = every(2, 2);
        for (tenant, places) in [("gold", (NEXT, NEXT)), ("silver", (LIVE, LIVE))] {
            let mut asks = unkeyed(&host, &classes, 1);
            asks.0.facts.tenant = Identity::plain(tenant);
            let calls = both_calls(&host, &asks, &asks);
            assert_eq!(calls, (places, places.1), "{side}: {tenant}");
        }
        let asks = asked.each_ref().map(|asked| asked.load(Ordering::Relaxed));
        assert_eq!(asks, asked_for, "{side}");
        let mut gold = unkeyed(&host, &classes, 1);
        gold.0.facts.tenant = Identity::plain("gold");
        let decided = leased(&host, &gold, Instant::now());
        let under = decided.decision.trace().made_under().map(usize::from);
        let under = under.and_then(|at| profiles.get(at));
        assert_eq!(under.map(String::as_str), Some("canary-prefill"), "{side}");
    }
}

/// A pair's place reads what its canary's profiles read: the needs of each
/// side's phase hold the needs of the canary's profile of that side, and a
/// canary's header. So a host that states a request by its place's needs
/// states what a pair the canary takes reads. The binding's own profiles
/// score nothing here: the load reports are the canary's profiles' need.
#[test]
fn a_pairs_place_reads_what_its_canarys_profiles_read() {
    let unscored = |document: &mut PolicySpec| {
        for side in ["prefill", "decode"] {
            let own = document.profiles.get_mut(side);
            own.expect("the side's own profile").score.clear();
        }
    };
    let plain = |document: &mut PolicySpec| {
        unscored(document);
        document.bindings[0].canary = None;
    };
    let (plain, _) = canaried([true; 2], r#""percent": 50"#, plain);
    let (by_share, _) = canaried([true; 2], r#""percent": 50"#, unscored);
    let (by_header, _) = canaried([true; 2], BY_HEADER, unscored);
    for phase in [Phase::Prefill, Phase::Decode] {
        // The reports and the headers, by the model's place and by the
        // phase's whole.
        let reads = |host: &Host| {
            let spec = host.engine.spec();
            let (place, whole) = (
                spec.engine().needs_for(MODEL, phase),
                spec.engine().needs_for_phase(phase),
            );
            [place.loads, whole.loads, place.headers, whole.headers]
        };
        assert_eq!(reads(&plain), [false; 4], "{phase:?}");
        assert_eq!(reads(&by_share), [true, true, false, false], "{phase:?}");
        assert_eq!(reads(&by_header), [true; 4], "{phase:?}");
    }
    // A canary that names the decode side alone: the decode's place holds
    // that profile's needs. The canary's prefill profile is the binding's
    // own, which reads no report here.
    let (decode_alone, _) = canaried([false, true], r#""percent": 50"#, unscored);
    let spec = decode_alone.engine.spec();
    assert!(spec.engine().needs_for(MODEL, Phase::Decode).loads);
}

/// A pair its binding's canary decides asks no side's shadow, at its first
/// decision and at its decode decided again: a shadow's kinds answer
/// against the binding's own profiles. A pair the canary leaves asks both
/// sides' shadows, and its decode's again at the decode call.
#[test]
fn a_pair_its_canary_decides_asks_no_sides_shadow() {
    let shaded = |document: &mut PolicySpec| {
        let mut sides = BTreeMap::new();
        for side in ["prefill", "decode"] {
            let mut twin = document.profiles[side].clone();
            twin.pick = "random".into();
            let name = format!("{side}-shade");
            document.profiles.insert(name.clone(), twin);
            sides.insert(side.to_owned(), name);
        }
        document.bindings[0].shadow = Some(ShadowSpec::Sides(sides));
    };
    let (host, _) = canaried([true; 2], BY_HEADER, shaded);
    let classes = every(2, 2);
    let mut carrying = unkeyed(&host, &classes, 1);
    carrying.0.facts.headers = &CARRIED;
    assert_eq!(
        both_calls(&host, &carrying, &carrying),
        ((NEXT, NEXT), NEXT)
    );
    assert_eq!(side_kinds(&host), [[0; 4]; 2]);
    assert_eq!(again_kinds(&host), [0; 4]);
    let bare = unkeyed(&host, &classes, 1);
    assert_eq!(both_calls(&host, &bare, &bare), ((LIVE, LIVE), LIVE));
    let sum = |kinds: [u64; 4]| kinds.iter().sum::<u64>();
    assert_eq!(side_kinds(&host).map(sum), [1, 1]);
    assert_eq!(sum(again_kinds(&host)), 1);
}

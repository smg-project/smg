//! The classic router has no canary. A `pd-pair` binding tests its canary only at the first pick.
//! A later decode uses the held pair's bit even if the seed, key, tenant or header changes.
//! A set bit selects the current canary's decode profile if present. Otherwise the binding's
//! own decode profile runs. Each decision records whether its pair was under the canary,
//! even if the canary named only the prefill.

use std::{collections::BTreeMap, sync::atomic::AtomicU64};

use super::{
    side_shadows::{again_kinds, decode_again, side_kinds, sticky},
    *,
};
use crate::{
    document::spec::{Bounds, CanarySpec, ProfileNames, ShadowSpec},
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

/// Each prefill can partner either decode. The host supplies tenants and the first decision
/// for later decode calls. The counters track canary picker calls, prefill first.
fn canaried(
    named: [bool; 2],
    by: &str,
    edit: impl FnOnce(&mut PolicySpec),
) -> (Host, [Arc<AtomicU64>; 2]) {
    let (spec, asked) = canaried_spec(named, by, edit);
    (Host::under((spec, Arc::default()), 2, 2), asked)
}

/// `edit` can raise the default generation of 3 for a subsequent apply.
fn canaried_spec(
    named: [bool; 2],
    by: &str,
    edit: impl FnOnce(&mut PolicySpec),
) -> (AppliedSpec, [Arc<AtomicU64>; 2]) {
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
    let canary = format!(r#"{{ "profile": {sides}, {by} }}"#);
    let canary: CanarySpec = serde_json::from_str(&canary).expect("a canary");
    for tenant in &canary.tenants {
        document.tenants.entry(tenant.clone()).or_default();
    }
    document.bindings[0].canary = Some(canary);
    edit(&mut document);
    let digest = document.digest().expect("a digest");
    let spec = AppliedSpec::validate_digested(&document, digest, &catalog, &[]);
    (spec.expect("a valid document"), asked)
}

fn drawn(opened: u64, percent: u8) -> bool {
    Draw::for_stage(opened, "canary").next_u64() % 100 < u64::from(percent)
}

fn under_canary(decision: &Decision) -> bool {
    let pair = decision.pick().and_then(|pick| pick.targets.first()?.pair);
    pair.expect("a pair").decode_placing.under_canary()
}

fn unkeyed<'a>(host: &'a Host, classes: &'a PartnerClasses, seed: u64) -> Asks<'a> {
    let mut asks = host.asks(classes, true);
    asks.0.facts.session_key = Identity::NONE;
    asks.0.facts.seed = seed;
    asks
}

fn keyed_by<'a>(host: &'a Host, classes: &'a PartnerClasses, key: &'a str) -> Asks<'a> {
    let mut asks = host.asks(classes, true);
    asks.0.facts.session_key = Identity::plain(key);
    asks
}

fn stating<'a>(
    host: &'a Host,
    classes: &'a PartnerClasses,
    tenant: Identity<'a>,
    headers: &'a [Header<'a>],
) -> Asks<'a> {
    let mut asks = unkeyed(host, classes, 1);
    asks.0.facts.tenant = tenant;
    asks.0.facts.headers = headers;
    asks
}

/// The second call uses the held target one millisecond after the first decision.
fn both_calls(host: &Host, first: &Asks<'_>, again: &Asks<'_>) -> ((usize, usize), usize) {
    let now = Instant::now();
    let decided = leased(host, first, now);
    let held = target_at(&decided.decision, 0);
    let later = decode_again(host, again, (&decided, &held), now);
    let decode = host.picked(&later.decision).1;
    (host.picked(&decided.decision), decode)
}

/// Without a session key, the first seed determines the share draw for both sides.
#[test]
fn a_pair_with_no_key_is_one_sides_at_its_first_decision_and_at_its_decode_call() {
    let (host, asked) = canaried([true; 2], r#""percent": 50"#, |_| {});
    let classes = every(2, 2);
    let mut taken = 0;
    for seed in 0..200 {
        let side = if drawn(seed, 50) { NEXT } else { LIVE };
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
    let asks = asked.each_ref().map(|asked| asked.load(Ordering::Relaxed));
    assert_eq!(asks, [taken, 2 * taken]);
}

/// A session key's fingerprint replaces the seed in the share draw.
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

/// Tenant and header matches require no draw.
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

/// The lists use the same bit as the guard, even for a prefill-only canary with a live decode.
#[test]
fn a_decode_call_by_the_lists_own_entry_follows_the_pair_its_target_holds() {
    let classes = every(2, 2);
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
    let unkeyed_pair = later(&host, &bare, (NEXT, NEXT));
    assert_eq!(unkeyed_pair, (NEXT, true), "the pair's side, with no key");
    let key = (0..).map(|key| format!("session-{key}"));
    let key = key
        .take(64)
        .find(|key| drawn(Identity::plain(key).hash, 50));
    let key = key.expect("a key the canary takes");
    let keyed = keyed_by(&host, &classes, &key);
    let keyed_pair = later(&host, &keyed, (NEXT, NEXT));
    assert_eq!(keyed_pair, (NEXT, true), "the pair's side, with a key");
    let (prefill_alone, _) = canaried([true, false], r#""percent": 50"#, |_| {});
    let bare = unkeyed(&prefill_alone, &classes, seed);
    let own_decode = later(&prefill_alone, &bare, (NEXT, LIVE));
    assert_eq!(own_decode, (LIVE, true), "the binding's own decode");
}

#[test]
fn a_later_call_that_states_another_key_tenant_or_header_moves_no_pair() {
    let classes = every(2, 2);
    let (by_share, _) = canaried([true; 2], r#""percent": 50"#, |_| {});
    let keys: Vec<String> = (0..64).map(|key| format!("session-{key}")).collect();
    let takes = |key: &&String| drawn(Identity::plain(key).hash, 50);
    let taken = keys.iter().find(takes).expect("a key the canary takes");
    let left = keys.iter().find(|key| !takes(key));
    let left = left.expect("a key the canary leaves");
    for (first, again, side) in [(taken, left, NEXT), (left, taken, LIVE)] {
        let first = keyed_by(&by_share, &classes, first);
        let again = keyed_by(&by_share, &classes, again);
        let calls = both_calls(&by_share, &first, &again);
        assert_eq!(calls, ((side, side), side), "a key, the canary's {side}");
    }

    let (by_tenants, _) = canaried([true; 2], r#""tenants": ["gold"]"#, |_| {});
    let (gold, silver) = (Identity::plain("gold"), Identity::plain("silver"));
    for (first, again, side) in [
        (gold, silver, NEXT),
        (gold, Identity::NONE, NEXT),
        (silver, gold, LIVE),
        (Identity::NONE, gold, LIVE),
    ] {
        let first = stating(&by_tenants, &classes, first, &[]);
        let again = stating(&by_tenants, &classes, again, &[]);
        let calls = both_calls(&by_tenants, &first, &again);
        assert_eq!(calls, ((side, side), side), "a tenant, the canary's {side}");
    }

    let (by_header, _) = canaried([true; 2], BY_HEADER, |_| {});
    let (carried, bare): (&[Header<'_>], &[Header<'_>]) = (&CARRIED, &[]);
    for (first, again, side) in [(carried, bare, NEXT), (bare, carried, LIVE)] {
        let first = stating(&by_header, &classes, Identity::NONE, first);
        let again = stating(&by_header, &classes, Identity::NONE, again);
        let calls = both_calls(&by_header, &first, &again);
        assert_eq!(calls, ((side, side), side), "a header, the canary's {side}");
    }
}

/// `next` must have a higher generation. Returns the new decode position and its pair's bit.
fn behind_a_new_spec(
    first: AppliedSpec,
    next: AppliedSpec,
    carried: bool,
    sides: (usize, usize),
) -> (usize, bool) {
    let host = Host::under((first, Arc::default()), 2, 2);
    let classes = every(2, 2);
    let headers: &[Header<'_>] = if carried { &CARRIED } else { &[] };
    let asks = stating(&host, &classes, Identity::NONE, headers);
    let now = Instant::now();
    let decided = leased(&host, &asks, now);
    assert_eq!(host.picked(&decided.decision), sides, "the first decision");
    assert_eq!(under_canary(&decided.decision), carried);
    let held = target_at(&decided.decision, 0);
    let applied = host.engine.apply(next);
    applied.expect("a number above the standing one");
    let later = decode_again(&host, &asks, (&decided, &held), now);
    (
        host.picked(&later.decision).1,
        under_canary(&later.decision),
    )
}

#[test]
fn a_spec_applied_between_a_pairs_two_calls_decides_by_the_pairs_bit() {
    let first = || canaried_spec([true; 2], BY_HEADER, |_| {}).0;
    let next = |by: &str, edit: fn(&mut PolicySpec)| {
        let numbered = |document: &mut PolicySpec| {
            document.generation = 4;
            edit(document);
        };
        canaried_spec([true; 2], by, numbered).0
    };
    let by_a_tenant = r#""tenants": ["gold"]"#;
    let swapped = |document: &mut PolicySpec| {
        let binding = &mut document.bindings[0];
        let Some(ProfileNames::Sides(sides)) = &mut binding.profile else {
            panic!("expected profiles by side");
        };
        let own = sides.insert("decode".into(), "canary-decode".into());
        let canary = binding.canary.as_mut().expect("the canary");
        let ProfileNames::Sides(sides) = &mut canary.profile else {
            panic!("expected profiles by side");
        };
        sides.insert("decode".into(), own.expect("a side"));
    };
    let plain = |document: &mut PolicySpec| document.bindings[0].canary = None;
    let every_pair = r#""percent": 100"#;

    // The request lacks the new tenant, and the new canary picker takes the old live position.
    let taken = behind_a_new_spec(first(), next(by_a_tenant, swapped), true, (NEXT, NEXT));
    assert_eq!(taken, (LIVE, true), "the canary's profile of the new spec");
    for (carried, sides) in [(true, (NEXT, NEXT)), (false, (LIVE, LIVE))] {
        let own = behind_a_new_spec(first(), next(BY_HEADER, plain), carried, sides);
        assert_eq!(own, (LIVE, false), "no canary, carried: {carried}");
    }
    let left = behind_a_new_spec(first(), next(every_pair, |_| {}), false, (LIVE, LIVE));
    assert_eq!(left, (LIVE, false), "a pair the canary left");
}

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

/// Here masking all prefills forces the default, which the trace identifies by the lifted veto.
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

/// Without a canary even the later decode's trace is independent of the first seed.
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

/// The pair trace names the prefill profile even for a decode-only canary.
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

/// This sessions rule leaves new sessions to the selected profiles but gives each side a verdict.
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

/// Without a rule, manual assignment uses the fewest requests in flight, as for live profiles.
#[test]
fn a_canarys_side_whose_picker_leaves_the_placement_is_placed_by_the_assignment() {
    // For the canary's pair, only the other side calls its picker, once per decision placing it.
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

/// Each phase must expose its canary profile's needs and any canary header to the host.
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
    // Only the canary's decode profile needs load reports here.
    let (decode_alone, _) = canaried([false, true], r#""percent": 50"#, unscored);
    let spec = decode_alone.engine.spec();
    assert!(spec.engine().needs_for(MODEL, Phase::Decode).loads);
}

fn shaded(document: &mut PolicySpec) {
    let mut sides = BTreeMap::new();
    for side in ["prefill", "decode"] {
        let mut twin = document.profiles[side].clone();
        twin.pick = "random".into();
        let name = format!("{side}-shade");
        document.profiles.insert(name.clone(), twin);
        sides.insert(side.to_owned(), name);
    }
    document.bindings[0].shadow = Some(ShadowSpec::Sides(sides));
}

/// Shadows compare against the binding's own profiles, so a canary pair skips them on both calls.
#[test]
fn a_pair_its_canary_decides_asks_no_sides_shadow() {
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
    assert_eq!(both_calls(&host, &carrying, &bare), ((NEXT, NEXT), NEXT));
    assert_eq!(sum(again_kinds(&host)), 1, "none behind the canary's pair");
    assert_eq!(both_calls(&host, &bare, &carrying), ((LIVE, LIVE), LIVE));
    assert_eq!(sum(again_kinds(&host)), 2, "the decode's own, once more");
    assert_eq!(side_kinds(&host).map(sum), [2, 2]);
}

/// Only the long-prompt binding has shadows, so the request must match it to exercise the rule.
#[test]
fn a_pair_its_canary_decides_beside_a_match_asks_no_sides_shadow() {
    const LONG: u32 = 4_096;
    let (host, _) = canaried([true; 2], BY_HEADER, |document| {
        shaded(document);
        let mut rest = document.bindings[0].clone();
        rest.shadow = None;
        document.bindings[0].matcher.prompt_tokens = Some(Bounds {
            min: Some(LONG),
            max: None,
        });
        document.bindings.push(rest);
    });
    let classes = every(2, 2);
    let mut carrying = unkeyed(&host, &classes, 1);
    carrying.0.facts.headers = &CARRIED;
    carrying.0.facts.prompt_tokens = LONG;
    assert_eq!(
        both_calls(&host, &carrying, &carrying),
        ((NEXT, NEXT), NEXT)
    );
    assert_eq!(side_kinds(&host), [[0; 4]; 2]);
    assert_eq!(again_kinds(&host), [0; 4]);
    let mut bare = unkeyed(&host, &classes, 1);
    bare.0.facts.prompt_tokens = LONG;
    assert_eq!(both_calls(&host, &bare, &bare), ((LIVE, LIVE), LIVE));
    let sum = |kinds: [u64; 4]| kinds.iter().sum::<u64>();
    assert_eq!(side_kinds(&host).map(sum), [1, 1]);
    assert_eq!(sum(again_kinds(&host)), 1);
}

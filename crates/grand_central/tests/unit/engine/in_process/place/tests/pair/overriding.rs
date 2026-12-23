//! With `override: allowed`, a nonempty name must be valid for both sides; the engine declines
//! under `PROFILE_OVERRIDE` if the binding rejects it or a separate spec needs a number the name
//! lacks.

use super::*;
use crate::engine::decision::PROFILE_OVERRIDE;

const DECLINED: Unplaced = Unplaced::Shed {
    reason: ShedReason::PolicyDeclined,
    emptied_by: PROFILE_OVERRIDE,
    retry_after_secs: 1,
    side: None,
};

fn spec(binding: &str) -> PolicySpec {
    let text = format!(
        r#"{{
            "apiVersion": "smg.policy/v1",
            "generation": 1,
            "view": {{ "headers": ["x-session-id"] }},
            "profiles": {{
                "first": {{ "filter": ["healthy"], "pick": "passthrough" }},
                "shade": {{ "filter": ["healthy"], "pick": "passthrough" }},
                "sticky": {{ "pick": "manual" }},
                "turns": {{ "filter": ["healthy"], "pick": "round-robin" }}
            }},
            "bindings": [{{ "plan": "pd-pair", {binding} }}]
        }}"#
    );
    serde_json::from_str(&text).expect("the spec parses")
}

fn validated(document: &PolicySpec) -> AppliedSpec {
    let catalog = StageRegistry::builtin().naming_profiles();
    let spec = AppliedSpec::validate_in(document, &catalog, &[]);
    spec.expect("the document validates")
}

fn engine(binding: &str) -> &'static InProcess {
    hosted(InProcess::new(validated(&spec(binding))))
}

fn labels(placement: &Placement<'_>) -> (&'static str, Option<&'static str>) {
    (placement.profile, placement.decode_profile)
}

const FIRST_ALLOWED: &str =
    r#""profile": { "prefill": "first", "decode": "first" }, "override": "allowed""#;

#[test]
fn a_pair_that_names_a_profile_is_decided_by_it_on_both_sides() {
    let allowed = engine(FIRST_ALLOWED);
    let written = engine(r#""profile": { "prefill": "turns", "decode": "turns" }"#);
    let (lists, others) = (Lists::of(4, 4), Lists::of(4, 4));
    let (classes, other_classes) = (lists.every(), others.every());
    let request = PlaceRequest::of(MODEL, WorkerLists::Pair(lists.under(&classes, &Open)));
    let pair = others.under(&other_classes, &Open);
    let other = PlaceRequest::of(MODEL, WorkerLists::Pair(pair));
    let mut named = Vec::new();
    for turn in 0..8 {
        let own = allowed.place(&request).expect("a placement");
        assert_eq!(lists.places(&own), (0, 0), "turn {turn}: the first pair");
        assert_eq!(labels(&own), ("first", Some("first")), "turn {turn}");
        let placed = allowed.place_overriding(&request, b"turns");
        let placed = placed.expect("a placement under the name");
        assert_eq!(labels(&placed), ("turns", Some("turns")), "turn {turn}");
        let as_written = written.place(&other).expect("a placement");
        let places = lists.places(&placed);
        assert_eq!(places, others.places(&as_written), "turn {turn}");
        named.push(places);
    }
    let (prefills, decodes): (Vec<_>, Vec<_>) = named.iter().copied().unzip();
    let moved = |places: &[usize]| places.iter().any(|&place| place != places[0]);
    assert!(
        moved(&prefills) && moved(&decodes),
        "{named:?}: both sides take turns"
    );
}

#[test]
fn a_pair_that_names_one_sides_profile_is_decided_by_it_on_both_sides() {
    let allowed =
        engine(r#""profile": { "prefill": "first", "decode": "turns" }, "override": "allowed""#);
    let lists = Lists::of(4, 4);
    let classes = lists.every();
    let request = PlaceRequest::of(MODEL, WorkerLists::Pair(lists.under(&classes, &Open)));
    let (mut own_decodes, mut turned_prefills) = (Vec::new(), Vec::new());
    for turn in 0..8 {
        let own = allowed.place(&request).expect("a placement");
        assert_eq!(labels(&own), ("first", Some("turns")), "turn {turn}");
        let (prefill, decode) = lists.places(&own);
        assert_eq!(prefill, 0, "turn {turn}: the binding's own prefill side");
        own_decodes.push(decode);

        let first = allowed.place_overriding(&request, b"first");
        let first = first.expect("a placement under the prefill side's profile");
        assert_eq!(labels(&first), ("first", Some("first")), "turn {turn}");
        assert_eq!(lists.places(&first), (0, 0), "turn {turn}: the first pair");

        let turns = allowed.place_overriding(&request, b"turns");
        let turns = turns.expect("a placement under the decode side's profile");
        assert_eq!(labels(&turns), ("turns", Some("turns")), "turn {turn}");
        turned_prefills.push(lists.places(&turns).0);
    }
    let moved = |places: &[usize]| places.iter().any(|&place| place != places[0]);
    assert!(moved(&own_decodes), "{own_decodes:?}: the binding's own");
    assert!(moved(&turned_prefills), "{turned_prefills:?}: by the name");
}

#[test]
fn a_name_both_sides_already_hold_names_nothing() {
    let sides = r#""profile": { "prefill": "turns", "decode": "turns" }"#;
    for (word, locked) in [("allowed", false), ("locked", true)] {
        let engine = engine(&format!(r#"{sides}, "override": "{word}""#));
        let in_force = engine.in_force();
        let binding = in_force
            .spec
            .engine()
            .binding_position(MODEL, Phase::Prefill);
        let binding = binding.expect("the pair's binding");
        let held = |name: &[u8]| {
            let named = in_force.named(binding, name);
            named.map(|named| named.is_some_and(|(document, _)| document.is_some()))
        };
        assert_eq!(
            held(b"turns").ok(),
            Some(false),
            "{word}: the binding's own"
        );
        assert_eq!(
            held(b"first").ok(),
            Some(!locked),
            "{word}: another profile"
        );
        assert_eq!(held(b"nobody").is_err(), !locked, "{word}: no profile");

        let lists = Lists::of(4, 4);
        let classes = lists.every();
        let request = PlaceRequest::of(MODEL, WorkerLists::Pair(lists.under(&classes, &Open)));
        for name in [&b""[..], b"turns"] {
            let placed = engine
                .place_overriding(&request, name)
                .expect("a placement");
            assert_eq!(labels(&placed), ("turns", Some("turns")), "{word}");
            let keeps = !locked && !name.is_empty();
            assert_eq!(placed.named.is_some(), keeps, "{word}: {name:?}");
        }
        let other = engine
            .place_overriding(&request, b"first")
            .expect("a placement");
        let label = if locked { "turns" } else { "first" };
        assert_eq!(labels(&other), (label, Some(label)), "{word}");
    }
}

#[test]
fn a_name_the_pairs_binding_cannot_take_declines_the_request() {
    let ruled = |sides: &str| {
        let mut document = spec(&format!(
            r#"{FIRST_ALLOWED}, "shadow": {{ "prefill": "shade" }}, "sessions": "sticky""#
        ));
        document.view.routing_key = Some(
            serde_json::from_str(r#"{"sources":[{"header":"x-session-id"}]}"#)
                .expect("a routing key"),
        );
        let rule = format!(r#"{{ "inflight_cap": 65535{sides} }}"#);
        document.set_rule(
            0,
            Some(serde_json::from_str(&rule).expect("a sessions rule")),
        );
        hosted(InProcess::new(validated(&document)))
    };
    let lists = Lists::of(4, 4);
    let classes = lists.every();
    let request = PlaceRequest::of(MODEL, WorkerLists::Pair(lists.under(&classes, &Open)));

    let prefill_alone = ruled(r#", "sides": ["prefill"]"#);
    for name in ["nobody", "shade", "sticky", "Turns", "turns "] {
        let declined = prefill_alone.place_overriding(&request, name.as_bytes());
        assert_eq!(declined.err(), Some(DECLINED), "{name}");
    }
    let declined = prefill_alone.place_overriding(&request, &[0xff, 0xfe]);
    assert_eq!(declined.err(), Some(DECLINED), "a name that is no text");
    let plain = prefill_alone.place(&request).expect("a placement");
    assert_eq!(labels(&plain), ("first", Some("first")));
    let turns = prefill_alone.place_overriding(&request, b"turns");
    let turns = turns.expect("a profile the binding could name");
    assert_eq!(labels(&turns), ("turns", Some("turns")));

    let both = ruled("");
    let sticky = both.place_overriding(&request, b"sticky");
    let sticky = sticky.expect("a rule that covers both sides places both");
    assert_eq!(labels(&sticky), ("sticky", Some("sticky")));
}

#[test]
fn a_pair_whose_name_has_no_number_is_declined() {
    let engine = InProcess::new(validated(&spec(FIRST_ALLOWED)));
    let engine = hosted(engine.with_no_number());
    let lists = Lists::of(4, 4);
    let classes = lists.every();
    let request = PlaceRequest::of(MODEL, WorkerLists::Pair(lists.under(&classes, &Open)));
    let named = engine.place_overriding(&request, b"turns");
    assert_eq!(named.err(), Some(DECLINED), "a name with no number");
    for name in [&b""[..], b"first"] {
        let own = engine.place_overriding(&request, name);
        let own = own.expect("the binding's own profile decides");
        assert_eq!(labels(&own), ("first", Some("first")));
        assert!(own.named.is_none(), "{name:?}: no number, no name kept");
    }
}

#[test]
fn a_named_pair_reads_each_list_under_the_spec_in_force_first() {
    let engine = engine(FIRST_ALLOWED);
    let lists = Lists::of(4, 4);
    let classes = lists.every();
    let request = PlaceRequest::of(MODEL, WorkerLists::Pair(lists.under(&classes, &Open)));
    let named = engine.place_overriding(&request, b"turns");
    assert_eq!(
        named.as_ref().map(labels).ok(),
        Some(("turns", Some("turns")))
    );
    let in_force = engine.in_force().applied;
    for (list, side) in lists.published.iter().zip(["prefill", "decode"]) {
        let first = list.lent().cell.first_under(in_force);
        assert!(first.is_some(), "{side}: the spec in force's value first");
    }
}

fn later(pair: PairLists<'_>) -> PlaceRequest<'_> {
    PlaceRequest {
        decode_again: true,
        ..PlaceRequest::of(MODEL, WorkerLists::Pair(pair))
    }
}

fn spec_later(binding: &str, generation: u64) -> PolicySpec {
    let mut document = spec(binding);
    document.generation = generation;
    document.plans.pd_pair.decode = DecodePick::AfterPrefill;
    document
}

#[test]
fn a_decode_decided_again_for_a_named_pair_is_decided_by_the_name() {
    let allowed = hosted(InProcess::new(validated(&spec_later(FIRST_ALLOWED, 1))));
    let sides = r#""profile": { "prefill": "turns", "decode": "turns" }"#;
    let written = hosted(InProcess::new(validated(&spec_later(sides, 1))));
    let (lists, others) = (Lists::of(4, 4), Lists::of(4, 4));
    let (classes, other_classes) = (lists.every(), others.every());
    let request = later(lists.under(&classes, &Open));
    let other = later(others.under(&other_classes, &Open));
    let mut decided_again = Vec::new();
    for turn in 0..6 {
        let placed = allowed.place_overriding(&request, b"turns");
        let mut placed = placed.expect("a placement under the name");
        let mut as_written = written.place(&other).expect("a placement");
        assert_eq!(
            lists.places(&placed),
            others.places(&as_written),
            "turn {turn}"
        );
        placed.sent(Side::Prefill);
        as_written.sent(Side::Prefill);
        assert_eq!(placed.decode_again(&request), Ok(()), "turn {turn}");
        assert_eq!(as_written.decode_again(&other), Ok(()), "turn {turn}");
        let places = lists.places(&placed);
        assert_eq!(places, others.places(&as_written), "turn {turn}: again");
        decided_again.push(places.1);

        let mut own = allowed.place(&request).expect("a placement");
        own.sent(Side::Prefill);
        assert_eq!(own.decode_again(&request), Ok(()), "turn {turn}");
        assert_eq!(lists.places(&own), (0, 0), "turn {turn}: the binding's own");
    }
    assert!(
        decided_again.iter().any(|&decode| decode != 0),
        "{decided_again:?}: the named profile's turns"
    );
}

#[test]
fn a_named_pairs_decode_decided_again_reads_each_list_under_the_spec_in_force_first() {
    let engine = hosted(InProcess::new(validated(&spec_later(FIRST_ALLOWED, 1))));
    let lists = Lists::of(4, 4);
    let classes = lists.every();
    let request = later(lists.under(&classes, &Open));
    let placed = engine.place_overriding(&request, b"turns");
    let mut placed = placed.expect("a placement under the name");
    placed.sent(Side::Prefill);

    let sides = [&lists.prefills, &lists.decodes];
    let anew = Lists {
        prefills: Arc::clone(&lists.prefills),
        decodes: Arc::clone(&lists.decodes),
        published: sides.map(|list| PublishedList::new(Arc::clone(list))),
    };
    let in_force = engine.in_force().applied;
    for (list, side) in anew.published.iter().zip(["prefill", "decode"]) {
        let read = list.lent().cell.first_under(in_force);
        assert!(read.is_none(), "{side}: a list no call has read");
    }
    let again = later(anew.under(&classes, &Open));
    assert_eq!(placed.decode_again(&again), Ok(()));
    for (list, side) in anew.published.iter().zip(["prefill", "decode"]) {
        let first = list.lent().cell.first_under(in_force);
        assert!(first.is_some(), "{side}: the spec in force's value first");
    }
}

#[test]
fn a_decode_decided_again_behind_a_newer_spec_goes_by_the_name_it_kept() {
    let engine = hosted(InProcess::new(validated(&spec_later(FIRST_ALLOWED, 1))));
    let lists = Lists::of(4, 4);
    let classes = lists.every();
    let request = later(lists.under(&classes, &Open));
    let named = || {
        let placed = engine.place_overriding(&request, b"turns");
        let mut placed = placed.expect("a placement under the name");
        placed.sent(Side::Prefill);
        placed
    };
    let apply = |document: PolicySpec| {
        let applied = engine.apply(validated(&document));
        applied.expect("a number above the standing one");
    };

    let (mut declined, mut taken, mut ignored) = (named(), named(), named());
    let mut nameless = spec_later(FIRST_ALLOWED, 2);
    nameless.profiles.remove("turns");
    apply(nameless);
    let before = (lists.places(&declined), declined.decode_chosen());
    assert_eq!(declined.decode_again(&request).err(), Some(DECLINED));
    assert_eq!((lists.places(&declined), declined.decode_chosen()), before);
    assert!(before.1, "the decode the first pick named stands chosen");

    apply(spec_later(FIRST_ALLOWED, 3));
    assert_eq!(taken.decode_again(&request), Ok(()));
    assert_eq!(declined.decode_again(&request), Ok(()), "asked again");

    let locked = r#""profile": { "prefill": "first", "decode": "first" }"#;
    apply(spec_later(locked, 4));
    assert_eq!(ignored.decode_again(&request), Ok(()));
    assert_eq!(lists.places(&ignored).1, 0, "the binding's own decode side");
}

#[test]
fn a_pair_that_names_its_bindings_own_profile_goes_by_the_name_behind_a_newer_spec() {
    let turns = r#""profile": { "prefill": "turns", "decode": "turns" }, "override": "allowed""#;
    let engine = hosted(InProcess::new(validated(&spec_later(turns, 1))));
    let lists = Lists::of(4, 4);
    let classes = lists.every();
    let request = later(lists.under(&classes, &Open));
    let placed = |name: &[u8]| {
        let placed = engine.place_overriding(&request, name);
        let mut placed = placed.expect("a placement under the binding's own profile");
        assert_eq!(labels(&placed), ("turns", Some("turns")));
        assert_eq!(placed.named.is_some(), !name.is_empty(), "{name:?}");
        placed.sent(Side::Prefill);
        placed
    };
    let apply = |document: PolicySpec| {
        let applied = engine.apply(validated(&document));
        applied.expect("a number above the standing one");
    };
    let mut named: Vec<_> = (0..6).map(|_| placed(b"turns")).collect();
    let mut plain: Vec<_> = (0..6).map(|_| placed(b"")).collect();
    let (mut declined, mut ignored) = (placed(b"turns"), placed(b"turns"));
    let decode_of = |pair: &Placement<'_>| lists.places(pair).1;
    let turned: Vec<_> = named.iter().map(decode_of).collect();
    let plainly: Vec<_> = plain.iter().map(decode_of).collect();
    assert!(turned.iter().any(|&decode| decode != 0), "{turned:?}");
    assert!(plainly.iter().any(|&decode| decode != 0), "{plainly:?}");

    apply(spec_later(FIRST_ALLOWED, 2));
    for (turn, pair) in named.iter_mut().enumerate() {
        assert_eq!(pair.decode_again(&request), Ok(()), "turn {turn}");
    }
    let stayed: Vec<_> = named.iter().map(decode_of).collect();
    assert_eq!(stayed, turned, "the profile each pair named");
    for (turn, pair) in plain.iter_mut().enumerate() {
        assert_eq!(pair.decode_again(&request), Ok(()), "turn {turn}");
        assert_eq!(decode_of(pair), 0, "turn {turn}: the newer spec's own");
    }

    let mut nameless = spec_later(FIRST_ALLOWED, 3);
    nameless.profiles.remove("turns");
    apply(nameless);
    assert_eq!(declined.decode_again(&request).err(), Some(DECLINED));

    let locked = r#""profile": { "prefill": "first", "decode": "first" }"#;
    apply(spec_later(locked, 4));
    assert_eq!(ignored.decode_again(&request), Ok(()));
    assert_eq!(decode_of(&ignored), 0, "the binding's own decode side");
}

#[test]
fn the_spec_in_force_says_what_a_named_pair_reads() {
    let said = |word: &str| {
        let mut document = PolicySpec::pair_presets("round_robin", "round_robin").expect("presets");
        document.generation = 1;
        let reads = PolicySpec::preset("cache_aware").expect("a built-in preset");
        document.profiles.extend(reads.profiles);
        document.bindings[0].profile_override =
            serde_json::from_str(&format!(r#""{word}""#)).expect("the word");
        let host = InProcess::new(validated(&document));
        let in_force = host.in_force();
        let engine = in_force.spec.engine();
        let profiles = engine.profiles().iter();
        let every = profiles.fold(Needs::default(), |all, profile| all.or(profile.needs()));
        let sides = [Phase::Prefill, Phase::Decode].map(|phase| engine.needs_for(MODEL, phase));
        (sides, every)
    };
    let (sides, every) = said("allowed");
    assert!(
        every.affinity,
        "{every:?}: a profile that reads who holds a prompt"
    );
    assert_eq!(sides, [every; 2], "every profile a pair could name");
    let (sides, _) = said("locked");
    assert!(sides.iter().all(|needs| !needs.affinity), "{sides:?}");
}

#[test]
fn a_pair_whose_binding_holds_no_name_declines_every_name() {
    use std::sync::atomic::{AtomicU8, Ordering::Relaxed};

    use crate::stages::filters::Healthy;

    #[derive(Debug)]
    struct Guest(bool);
    impl Filter for Guest {
        fn name(&self) -> &'static str {
            "guest"
        }

        fn keep(&self, facts: &RequestFacts<'_>, row: &Candidate, cx: &Constraints<'_>) -> bool {
            Healthy.keep(facts, row, cx)
        }

        fn refuses_by_reports(&self) -> bool {
            self.0
        }

        fn row_wise(&self) -> bool {
            Healthy.row_wise()
        }
    }

    let builds = AtomicU8::new(0);
    let mut catalog = StageRegistry::builtin().naming_profiles();
    let added = catalog.filter("guest", move || {
        Box::new(Guest(builds.fetch_add(1, Relaxed) > 1))
    });
    added.expect("a free name");
    let text = r#"{
        "apiVersion": "smg.policy/v1",
        "generation": 1,
        "profiles": {
            "p": { "filter": ["guest"], "pick": "passthrough" },
            "q": { "filter": ["healthy"], "pick": "round-robin" }
        },
        "bindings": [{
            "plan": "pd-pair",
            "profile": { "prefill": "p", "decode": "q" },
            "override": "allowed"
        }]
    }"#;
    let document: PolicySpec = serde_json::from_str(text).expect("the spec parses");
    let spec = AppliedSpec::validate_in(&document, &catalog, &[]);
    let engine = hosted(InProcess::new(spec.expect("the document validates")));
    let lists = Lists::of(4, 4);
    let classes = lists.every();
    let request = PlaceRequest::of(MODEL, WorkerLists::Pair(lists.under(&classes, &Open)));
    for name in ["p", "q", "nobody"] {
        let named = engine.place_overriding(&request, name.as_bytes());
        assert_eq!(named.err(), Some(DECLINED), "{name}");
    }
    let plain = engine.place(&request).expect("a placement");
    assert_eq!(labels(&plain), ("p", Some("q")));
}

#[test]
fn a_named_pair_profile_is_kept_when_prefill_sets_sent_report_delay_ms_under_a_load_limit() {
    let text = r#"{
        "apiVersion": "smg.policy/v1",
        "generation": 1,
        "profiles": {
            "pre": {
                "filter": ["healthy"],
                "score": ["least-load"],
                "pick": "best",
                "sent_report_delay_ms": 100
            },
            "dec": { "filter": ["healthy"], "pick": "random" },
            "alt": { "filter": ["healthy"], "pick": "random" }
        },
        "admissions": {
            "adm": {
                "share": 1.0,
                "load_limits": {
                    "prefill": [{
                        "metrics": [{ "name": "sent.requests", "multiplier": 1.0 }],
                        "limit": 2.0
                    }]
                },
                "scheduler": {
                    "mode": "enforce",
                    "retry_after_s": { "min": 1, "max": 5 },
                    "queues": [{ "size": 4, "timeout_ms": 100 }]
                }
            }
        },
        "bindings": [{
            "match": { "model": "*" },
            "plan": "pd-pair",
            "profile": { "prefill": "pre", "decode": "dec" },
            "admission": "adm",
            "override": "allowed"
        }]
    }"#;
    let document: PolicySpec = serde_json::from_str(text).expect("the spec parses");
    let catalog = StageRegistry::builtin()
        .naming_profiles()
        .holding_requests()
        .counting_worker_load()
        .stating_hosts();
    let applied = AppliedSpec::validate_in(&document, &catalog, &[]).expect("the spec validates");
    let engine = hosted(InProcess::new(applied));
    let lists = Lists::of(2, 2);
    let classes = lists.every();
    let request = PlaceRequest::of(MODEL, WorkerLists::Pair(lists.under(&classes, &Open)));

    let placed = engine
        .place_overriding(&request, b"alt")
        .expect("pair override alt places");
    assert_eq!(labels(&placed), ("alt", Some("alt")));
    assert_eq!(
        engine.place_overriding(&request, b"nobody").err(),
        Some(DECLINED)
    );
}

#[test]
fn a_named_pair_profile_keeps_decode_load_limit_held_across_a_sweep_before_decode_ends() {
    use crate::tracking::{lease::TransportClass, ReleaseReason};

    let text = r#"{
        "apiVersion": "smg.policy/v1",
        "generation": 1,
        "profiles": {
            "pre": {
                "filter": ["healthy"],
                "pick": "random",
                "sent_report_delay_ms": 100
            },
            "dec": { "filter": ["healthy"], "pick": "random" }
        },
        "admissions": {
            "adm": {
                "share": 1.0,
                "load_limits": {
                    "prefill": [{
                        "metrics": [{ "name": "sent.uncached_tokens", "multiplier": 1.0 }],
                        "limit": 1000.0
                    }],
                    "decode": [{
                        "metrics": [{ "name": "sent.requests", "multiplier": 1.0 }],
                        "limit": 1.0
                    }]
                },
                "scheduler": {
                    "mode": "enforce",
                    "retry_after_s": { "min": 1, "max": 5 },
                    "queues": [{ "size": 4, "timeout_ms": 100 }]
                }
            }
        },
        "bindings": [{
            "match": { "model": "*" },
            "plan": "pd-pair",
            "profile": { "prefill": "pre", "decode": "dec" },
            "admission": "adm",
            "override": "allowed"
        }]
    }"#;
    let document: PolicySpec = serde_json::from_str(text).expect("the spec parses");
    let catalog = StageRegistry::builtin()
        .naming_profiles()
        .holding_requests()
        .counting_worker_load()
        .stating_hosts();

    let applied = AppliedSpec::validate_in(&document, &catalog, &[]).expect("the spec validates");
    let engine = hosted(InProcess::new(applied));
    let lists = Lists::of(1, 1);
    let classes = lists.every();
    let request = PlaceRequest::of(MODEL, WorkerLists::Pair(lists.under(&classes, &Open)));

    let decode_used = || {
        let mut used = Vec::new();
        engine.admission_load_limits(|row| {
            if row.role == "decode" {
                used.push(row.used);
            }
        });
        used
    };

    let mut first = engine
        .place_overriding(&request, b"pre")
        .expect("pair override pre places");
    assert_eq!(labels(&first), ("pre", Some("pre")));
    assert_eq!(decode_used(), [1.0]);

    engine.admitted_swept(Instant::now());
    assert_eq!(
        decode_used(),
        [1.0],
        "sweep before decode ends must keep the decode load limit full"
    );
    let second = engine.place_overriding(&request, b"pre");
    let Err(Unplaced::Held(ticket)) = second else {
        panic!("decode load limit must stay closed across a sweep: {second:?}");
    };
    engine.give_up(ticket, ReleaseReason::ClientGone);

    first.sent(Side::Prefill);
    first.ended(Side::Prefill, Outcome::reported(200, TransportClass::Ok));
    first.ended(Side::Decode, Outcome::reported(200, TransportClass::Ok));
    drop(first);
    engine.admitted_swept(Instant::now());
    assert_eq!(decode_used(), [0.0]);

    let reopened = engine
        .place_overriding(&request, b"pre")
        .expect("decode load limit reopens after first decode ends");
    assert_eq!(labels(&reopened), ("pre", Some("pre")));

    let mut inspected =
        AppliedSpec::validate_in(&document, &catalog, &[]).expect("the spec validates");
    let named = inspected.take_named();
    let pre_spec = named
        .iter()
        .find(|entry| entry.name.as_ref() == "pre")
        .and_then(|entry| entry.spec.as_ref())
        .expect("override pre has its own variant spec");
    let base_credits = &inspected.engine().sent_credits;
    let variant_credits = &pre_spec.engine().sent_credits;
    assert_eq!(variant_credits.len(), base_credits.len());
    assert!(
        variant_credits
            .iter()
            .zip(base_credits)
            .all(|(variant, base)| Arc::ptr_eq(variant, base)),
        "retained override shares the base generation's dispatch counters"
    );
}

#[test]
fn a_named_pair_profile_is_kept_when_only_a_load_limit_justifies_prefill_sent_timing() {
    let text = r#"{
        "apiVersion": "smg.policy/v1",
        "generation": 1,
        "profiles": {
            "pre": {
                "filter": ["healthy"],
                "pick": "random",
                "sent_report_delay_ms": 100
            },
            "dec": { "filter": ["healthy"], "pick": "random" },
            "alt": { "filter": ["healthy"], "pick": "random" }
        },
        "admissions": {
            "adm": {
                "share": 1.0,
                "load_limits": {
                    "prefill": [{
                        "metrics": [{ "name": "sent.requests", "multiplier": 1.0 }],
                        "limit": 2.0
                    }]
                },
                "scheduler": {
                    "mode": "enforce",
                    "retry_after_s": { "min": 1, "max": 5 },
                    "queues": [{ "size": 4, "timeout_ms": 100 }]
                }
            }
        },
        "bindings": [{
            "match": { "model": "*" },
            "plan": "pd-pair",
            "profile": { "prefill": "pre", "decode": "dec" },
            "admission": "adm",
            "override": "allowed"
        }]
    }"#;
    let document: PolicySpec = serde_json::from_str(text).expect("the spec parses");
    let catalog = StageRegistry::builtin()
        .naming_profiles()
        .holding_requests()
        .counting_worker_load()
        .stating_hosts();
    let applied = AppliedSpec::validate_in(&document, &catalog, &[]).expect("the spec validates");
    let engine = hosted(InProcess::new(applied));
    let lists = Lists::of(2, 2);
    let classes = lists.every();
    let request = PlaceRequest::of(MODEL, WorkerLists::Pair(lists.under(&classes, &Open)));

    let alt = engine
        .place_overriding(&request, b"alt")
        .expect("pair override alt places");
    assert_eq!(labels(&alt), ("alt", Some("alt")));
    let dec = engine
        .place_overriding(&request, b"dec")
        .expect("pair override dec places");
    assert_eq!(labels(&dec), ("dec", Some("dec")));
    assert_eq!(
        engine.place_overriding(&request, b"nobody").err(),
        Some(DECLINED)
    );
}

//! The cases of a pair that names its profile
//! ([`InProcess::place_overriding`]): one name speaks for both sides.

use super::*;
use crate::engine::decision::PROFILE_OVERRIDE;

/// The decline of a request that names a profile its binding cannot take.
const DECLINED: Unplaced = Unplaced::Shed {
    reason: ShedReason::PolicyDeclined,
    emptied_by: PROFILE_OVERRIDE,
    retry_after_secs: 1,
    side: None,
};

/// A spec of four profiles and one binding of a pair, written as `binding`
/// says. `first` takes the first worker a side's filters keep, `turns` the
/// next worker in rotation, `shade` is `first` under another name, and
/// `sticky` leaves its placement to the binding's sessions rule.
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

/// `document` as the engine of a host that hands the profile a request
/// names validates it, by its catalog's word.
fn validated(document: &PolicySpec) -> AppliedSpec {
    let catalog = StageRegistry::builtin().naming_profiles();
    let spec = AppliedSpec::validate_in(document, &catalog, &[]);
    spec.expect("the document validates")
}

/// [`spec`] in an engine such a host holds.
fn engine(binding: &str) -> &'static InProcess {
    hosted(InProcess::new(validated(&spec(binding))))
}

/// The labels of the profiles that decided a placement's two sides.
fn labels(placement: &Placement<'_>) -> (&'static str, Option<&'static str>) {
    (placement.profile, placement.decode_profile)
}

/// A binding whose two sides are `first`, which lets a request name its
/// profile.
const FIRST_ALLOWED: &str =
    r#""profiles": { "prefill": "first", "decode": "first" }, "override": "allowed""#;

/// Under a pair's binding that says `override: allowed`, the profile a
/// request names decides both of its sides, and a request that names none
/// is decided by the binding's own. The named profile decides as the same
/// spec decides with both sides of the binding written as that name: here
/// the pairs a rotation's turns reach, where the binding's own profile
/// takes the first pair each time. The plain requests between them take no
/// turn of that rotation.
#[test]
fn a_pair_that_names_a_profile_is_decided_by_it_on_both_sides() {
    let allowed = engine(FIRST_ALLOWED);
    let written = engine(r#""profiles": { "prefill": "turns", "decode": "turns" }"#);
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

/// A request that names the profile of one side of its pair is decided by
/// that profile on both sides: the other side's own profile decides
/// nothing of it. Here the binding's prefill side is `first` and its
/// decode side `turns`. A request that names `first` takes the first pair
/// each time, and one that names `turns` takes turns on its prefill side
/// too. A request that names none is decided by each side's own.
#[test]
fn a_pair_that_names_one_sides_profile_is_decided_by_it_on_both_sides() {
    let allowed =
        engine(r#""profiles": { "prefill": "first", "decode": "turns" }, "override": "allowed""#);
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

/// A name is the binding's own, and names nothing, only where both sides
/// already hold that profile. The spec then holds no other document for
/// it, and the request is placed as `place` places it. So is a request
/// with an empty name, and any name under a binding that does not say
/// `override: allowed`. A pair that names the binding's own profile keeps
/// the name by its number all the same. One with an empty name keeps none,
/// and neither does any pair under a locked binding.
#[test]
fn a_name_both_sides_already_hold_names_nothing() {
    let sides = r#""profiles": { "prefill": "turns", "decode": "turns" }"#;
    for (word, locked) in [("allowed", false), ("locked", true)] {
        let engine = engine(&format!(r#"{sides}, "override": "{word}""#));
        let in_force = engine.in_force();
        let binding = in_force
            .spec
            .engine()
            .binding_position(MODEL, Phase::Prefill);
        let binding = binding.expect("the pair's binding");
        // Whether the spec holds another document for the name.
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

/// A name the binding cannot take declines the pair under the engine's own
/// name: the request takes the profile it names or none. Such a name is
/// one no profile of the spec bears, the name of a profile the binding
/// names as a shadow, and the name of a profile that cannot decide both
/// sides. Here that is `sticky`, whose picker leaves its placement to the
/// sessions rule, under a rule whose `sides` leaves the decode side out:
/// the validator refuses the spec with both sides written so. Under a rule
/// that covers both sides the binding takes that name. The same request
/// with no name is placed.
#[test]
fn a_name_the_pairs_binding_cannot_take_declines_the_request() {
    let rule = |sides: &str| {
        format!(
            r#"{FIRST_ALLOWED}, "shadow": {{ "prefill": "shade" }},
               "sessions": {{ "sticky_header": "x-session-id", "inflight_cap": 65535{sides} }}"#
        )
    };
    let lists = Lists::of(4, 4);
    let classes = lists.every();
    let request = PlaceRequest::of(MODEL, WorkerLists::Pair(lists.under(&classes, &Open)));

    let prefill_alone = engine(&rule(r#", "sides": ["prefill"]"#));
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

    let both = engine(&rule(""));
    let sticky = both.place_overriding(&request, b"sticky");
    let sticky = sticky.expect("a rule that covers both sides places both");
    assert_eq!(labels(&sticky), ("sticky", Some("sticky")));
}

/// A pair names no profile whose name the process has no number left for:
/// its placement could not keep the name. Such a pair is declined under
/// the engine's own name. A pair that names the binding's own profile is
/// still placed, and keeps no name: its later decision goes by the spec in
/// force then. A request with no name is placed too.
#[test]
fn a_pair_whose_name_has_no_number_is_declined() {
    use crate::names::tests::SPENT;

    SPENT.with(|spent| spent.set(true));
    let engine = engine(FIRST_ALLOWED);
    SPENT.with(|spent| spent.set(false));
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

/// A named pair's call reads each of its two lists under the spec in force
/// ahead of the spec held for the name. So the value a list's cell took
/// first is the spec in force's, where `place` finds it at one compare,
/// though a named request was the first to ask the lists.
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

/// A pair's request whose caller asks its decode again, under a spec that
/// picks a pair's decode after its prefill.
fn later(pair: PairLists<'_>) -> PlaceRequest<'_> {
    PlaceRequest {
        decode_again: true,
        ..PlaceRequest::of(MODEL, WorkerLists::Pair(pair))
    }
}

/// [`spec`] picking a pair's decode after its prefill, under `generation`.
fn spec_later(binding: &str, generation: u64) -> PolicySpec {
    let mut document = spec(binding);
    document.generation = generation;
    document.plans.pd_pair.decode = DecodePick::AfterPrefill;
    document
}

/// A decode decided again for a pair that named its profile is decided by
/// that profile: the placement keeps the name, and no host hands it twice.
/// Here the binding's own decode side takes the first decode each time,
/// and the named profile takes turns. Each decode decided again is the one
/// the same spec picks with both sides of the binding written as that
/// name, and the turns move it off the first decode.
#[test]
fn a_decode_decided_again_for_a_named_pair_is_decided_by_the_name() {
    let allowed = hosted(InProcess::new(validated(&spec_later(FIRST_ALLOWED, 1))));
    let sides = r#""profiles": { "prefill": "turns", "decode": "turns" }"#;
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

        // A pair that names none has its decode decided again by the
        // binding's own decode side: the first decode.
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

/// A named pair's decode decided again reads each of its two lists under
/// the spec in force ahead of the spec held for the name, as its first
/// call does. Here its caller hands that call the pair's workers in lists
/// no call has read: the value each list's cell took first is the spec in
/// force's.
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

/// A decode decided again is decided under the spec in force at its own
/// call, by the profile its pair named. Behind a newer spec whose binding
/// cannot take the name, the call is declined under the engine's own name:
/// the request takes the profile it names or none. The placement stands as
/// it stood, its prefill sent and its decode still chosen. Behind a spec
/// that takes the name again, the call is decided by that profile, and
/// behind one whose binding is locked the name is ignored, as at a first
/// call.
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

    // The newer spec writes no profile of that name.
    let (mut declined, mut taken, mut ignored) = (named(), named(), named());
    let mut nameless = spec_later(FIRST_ALLOWED, 2);
    nameless.profiles.remove("turns");
    apply(nameless);
    let before = (lists.places(&declined), declined.decode_chosen());
    assert_eq!(declined.decode_again(&request).err(), Some(DECLINED));
    assert_eq!((lists.places(&declined), declined.decode_chosen()), before);
    assert!(before.1, "the decode the first pick named stands chosen");

    // A spec that takes the name again decides by it.
    apply(spec_later(FIRST_ALLOWED, 3));
    assert_eq!(taken.decode_again(&request), Ok(()));
    assert_eq!(declined.decode_again(&request), Ok(()), "asked again");

    // A locked binding ignores the name: its own decode side decides.
    let locked = r#""profiles": { "prefill": "first", "decode": "first" }"#;
    apply(spec_later(locked, 4));
    assert_eq!(ignored.decode_again(&request), Ok(()));
    assert_eq!(lists.places(&ignored).1, 0, "the binding's own decode side");
}

/// A pair that names its binding's own profile is placed as one that names
/// none, and its placement keeps the name. Behind a newer spec that writes
/// another profile on the binding, its decode decided again is decided by
/// the profile it named, as a controller decides a pair whose decode call
/// states the name again. Here the binding's own profile is `turns`, and
/// the newer spec writes `first` on both sides, which takes the first
/// decode each time. A rotation's decode decided again keeps the decode
/// its pair's first decision named, so a pair that named `turns` stays
/// where its turn put it. A pair that named none is decided by the newer
/// spec's own profile, and goes to the first decode. Behind a spec whose
/// binding cannot take the name the call is declined, and a locked binding
/// ignores the name.
#[test]
fn a_pair_that_names_its_bindings_own_profile_goes_by_the_name_behind_a_newer_spec() {
    let turns = r#""profiles": { "prefill": "turns", "decode": "turns" }, "override": "allowed""#;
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
    // The decode each pair's turn named: some of each six stand off the
    // first decode.
    let decode_of = |pair: &Placement<'_>| lists.places(pair).1;
    let turned: Vec<_> = named.iter().map(decode_of).collect();
    let plainly: Vec<_> = plain.iter().map(decode_of).collect();
    assert!(turned.iter().any(|&decode| decode != 0), "{turned:?}");
    assert!(plainly.iter().any(|&decode| decode != 0), "{plainly:?}");

    // The newer spec writes another profile on both sides of the binding.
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

    // A newer spec that writes no profile of that name declines the call.
    let mut nameless = spec_later(FIRST_ALLOWED, 3);
    nameless.profiles.remove("turns");
    apply(nameless);
    assert_eq!(declined.decode_again(&request).err(), Some(DECLINED));

    // A locked binding ignores the name: its own decode side decides.
    let locked = r#""profiles": { "prefill": "first", "decode": "first" }"#;
    apply(spec_later(locked, 4));
    assert_eq!(ignored.decode_again(&request), Ok(()));
    assert_eq!(decode_of(&ignored), 0, "the binding's own decode side");
}

/// The spec in force says what a named pair reads. A pair's binding that
/// says `override: allowed` lets a request name any profile of the spec
/// for both sides, so the engine answers for each side of the binding with
/// every profile's needs. The same spec with the binding locked says each
/// side's own profile's needs alone. Both hold behind a binding that
/// covers the decode phase first: a pair's two sides are decided under its
/// own binding, whatever binding a decode alone resolves to.
#[test]
fn the_spec_in_force_says_what_a_named_pair_reads() {
    let said = |word: &str, ahead: bool| {
        let mut document = PolicySpec::pair_presets("round_robin", "round_robin").expect("presets");
        document.generation = 1;
        let reads = PolicySpec::preset("cache_aware").expect("a built-in preset");
        document.profiles.extend(reads.profiles);
        document.bindings[0].profile_override =
            serde_json::from_str(&format!(r#""{word}""#)).expect("the word");
        if ahead {
            let own = &document.bindings[0].profiles["decode"];
            let alone = format!(
                r#"{{ "match": {{ "model": "*", "phase": ["decode"] }}, "profile": "{own}" }}"#
            );
            let alone = serde_json::from_str(&alone).expect("a binding of the decode phase");
            document.bindings.insert(0, alone);
        }
        let host = InProcess::new(validated(&document));
        let in_force = host.in_force();
        let engine = in_force.spec.engine();
        let profiles = engine.profiles().iter();
        let every = profiles.fold(Needs::default(), |all, profile| all.or(profile.needs()));
        let sides = [Phase::Prefill, Phase::Decode].map(|phase| engine.needs_for(MODEL, phase));
        (sides, every)
    };
    for ahead in [false, true] {
        let (sides, every) = said("allowed", ahead);
        assert!(
            every.affinity,
            "{every:?}: a profile that reads who holds a prompt"
        );
        assert_eq!(sides, [every; 2], "every profile a pair could name");
        let (sides, _) = said("locked", ahead);
        assert!(sides.iter().all(|needs| !needs.affinity), "{sides:?}");
    }
}

/// A pair's binding that says the word and holds no profile a request
/// could name declines every name. Its two sides differ here, so it has no
/// own profile to stand among the names. And every document held for a
/// name is let go: the host's factory builds a filter that says otherwise
/// at each build behind the spec's own, and a held document keeps no
/// second stage beside the spec in force. A name is then one the binding
/// cannot take, an unknown one among them: no named request is decided by
/// the binding's own two profiles. A request that names none is.
#[test]
fn a_pair_whose_binding_holds_no_name_declines_every_name() {
    use std::sync::atomic::{AtomicU8, Ordering::Relaxed};

    use crate::stages::filters::Healthy;

    /// `healthy` under a guest's name, which says of its reports what its
    /// factory read at its build.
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

    // The registration asks the filter's name once, and the spec's own
    // build is the call behind it: every later build says otherwise.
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
            "profiles": { "prefill": "p", "decode": "q" },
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

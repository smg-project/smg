//! The cases of what a placement states of the routing key that each
//! side's sessions rule read as an override of the side's own picker
//! ([`Placement::key_read`]). An encode request's stand with its sessions
//! cases (`encode/sessions.rs`).

use super::*;
use crate::{
    document::{
        spec::{Bounds, ProfileNames},
        PolicySettings, RoutingSettings,
    },
    tracking::{
        placement::{KeyReads, Told},
        KeyRead,
    },
};

pub(super) const NO_KEY: [KeyRead; 2] = [KeyRead::NONE; 2];

/// The document the routing settings say for `policy` under the sticky
/// override, in an engine no host holds yet. The override's rule stands
/// over the policy's own picker, with an in-flight cap of two, and reads
/// its key from the routing-key header, then from the request's own id. It
/// places a key's first request, and one at its pin's cap, by `assignment`.
pub(super) fn overriding(policy: PolicySettings, assignment: Assignment) -> InProcess {
    let mut settings = RoutingSettings {
        policy,
        worker_overload_protection: false, // no load reports here
        ..RoutingSettings::default()
    };
    settings.routing_key_override.enabled = true;
    settings.routing_key_override.assignment_mode = assignment;
    let document = settings.policy_document();
    let mut document = document.expect("the settings' document under the override");
    document.generation = 1;
    engine_of(&document)
}

/// [`overriding`], in an engine its host holds.
fn overridden(policy: PolicySettings, assignment: Assignment) -> &'static InProcess {
    hosted(overriding(policy, assignment))
}

/// A sessions rule over the routing-key header that covers `sides`, or
/// both sides of a pair where it names none.
fn rule_over(sides: Option<&str>) -> SessionsSpec {
    let sides = sides.map_or(String::new(), |side| format!(r#","sides":["{side}"]"#));
    let rule =
        format!(r#"{{"sticky_header":"{MANUAL_SESSION_HEADER}","inflight_cap":65535{sides}}}"#);
    serde_json::from_str(&rule).expect("a rule")
}

/// A single request states the source of the key its rule read: a header's,
/// and the request's own id's where no header carries one. Each verdict of
/// the key states it: the first request, which claims a worker, one that
/// follows the pin, and one that leaves a pin at its cap for a lighter
/// worker under the cap. A request with no key states none. Neither does a
/// key at its cap on every worker that goes to another worker than its
/// pin's: the rule read it, and its decision carries no verdict.
///
/// The word stands with the placement's lease, both sides in one byte of
/// its guard: that byte gives back each side's word, for every pair of
/// words.
#[test]
fn a_single_request_states_the_source_of_the_key_its_rule_read() {
    let words = [KeyRead::NONE, KeyRead::HEADER, KeyRead::REQUEST_ID];
    for first in words {
        for decode in words {
            let byte = KeyReads::of([first, decode]);
            assert_eq!(byte.sides(), [first, decode], "a byte both sides");
        }
    }
    let engine = overridden(PolicySettings::RoundRobin, Assignment::MinLoad);
    let list = pool(3);
    let members = PublishedList::new(Arc::clone(&list));
    let read = |headers: &dyn HeaderRead, id: Option<&str>| {
        let request = PlaceRequest {
            headers,
            request_id: id,
            ..PlaceRequest::of(MODEL, WorkerLists::Single(members.lent()))
        };
        let placement = engine.place(&request).expect("a placement");
        let taken = |worker: &Arc<dyn Worker>| Arc::ptr_eq(worker, &placement.worker);
        let at = list.iter().position(taken);
        (at.expect("a worker of the list"), placement.key_read())
    };
    let keyed = [(MANUAL_SESSION_HEADER, "talk-1")];
    let header = [KeyRead::HEADER, KeyRead::NONE];
    let (home, claimed) = read(&keyed, Some("request-1"));
    assert_eq!(claimed, header, "the key's first request");
    assert_eq!(read(&keyed, None), (home, header), "one that follows");
    let from_id = [KeyRead::REQUEST_ID, KeyRead::NONE];
    assert_eq!(read(&(), Some("request-2")).1, from_id, "its own id's");
    assert_eq!(read(&(), None).1, NO_KEY, "no key");

    // A worker that holds `held` requests, two of them the key's: the
    // rule's cap.
    let at_cap = |at: usize, held: usize| {
        for of_the_key in 0..held {
            list[at].increment_load();
            if of_the_key < 2 {
                list[at].increment_routing_key_load("talk-1");
            }
        }
    };
    at_cap(home, 3);
    let (moved, respilled) = read(&keyed, None);
    assert_ne!(moved, home, "the key leaves a pin at its cap");
    assert_eq!(respilled, header, "one that leaves its pin");
    // Every worker at the cap, and the third the lightest: the request
    // goes there, to no pin of the key's.
    let third = 3 - home - moved;
    at_cap(moved, 3);
    at_cap(third, 2);
    assert_eq!(read(&keyed, None), (third, NO_KEY), "at its cap everywhere");
}

/// A pair states the key's source for each side its rule covers: both
/// sides where the rule names none, and the one side a rule names
/// (the rule's `sides`). The key's first request, which claims its workers,
/// states it, and so does one that follows the pins.
#[test]
fn a_pair_states_the_key_for_each_side_its_rule_covers() {
    let header = KeyRead::HEADER;
    let cells = [
        (None, [header, header]),
        (Some("prefill"), [header, KeyRead::NONE]),
        (Some("decode"), [KeyRead::NONE, header]),
    ];
    for (named, stated) in cells {
        let presets = PolicySpec::pair_presets("round_robin", "round_robin");
        let mut document = presets.expect("presets");
        document.generation = 1;
        document.view.headers = vec![MANUAL_SESSION_HEADER.to_owned()];
        document.set_rule(0, Some(rule_over(named)));
        let engine = hosted(engine_of(&document));
        let members = PublishedList::new(pool(4));
        let classes = PartnerClasses::number(4, [&[0_u32, 1, 2, 3][..]; 4]);
        let headers = [(MANUAL_SESSION_HEADER, "talk-1")];
        let request = PlaceRequest {
            headers: &headers,
            ..PlaceRequest::of(MODEL, WorkerLists::Pair(pair_of(&members, &classes)))
        };
        for turn in 0..2 {
            let placement = engine.place(&request).expect("a placement");
            assert_eq!(placement.key_read(), stated, "{named:?}, turn {turn}");
        }
        let plain = PlaceRequest::of(MODEL, WorkerLists::Pair(pair_of(&members, &classes)));
        let placement = engine.place(&plain).expect("a placement");
        assert_eq!(placement.key_read(), NO_KEY, "{named:?}, no key");
    }
}

/// A pair its binding's canary decided states the key by the profiles that
/// ran it: for a side the canary names, by the canary's profile of that
/// side and not the binding's own. Where the canary's picker of a side
/// leaves the placement to its rule and the binding's own picks by itself,
/// the canary's pair states no key for that side and the binding's own
/// pair states it. The other way round the canary's pair states it, and
/// the binding's own states none. Each side is held so, the other side
/// under a rotation.
#[test]
fn a_pair_its_bindings_canary_decided_states_the_key_by_the_canarys_profile_of_a_side() {
    let (header, none) = (KeyRead::HEADER, KeyRead::NONE);
    let both = [header, header];
    // The side the canary names, the binding's own picker of it, the
    // canary's, and what the canary's pair and the binding's own state.
    let cells = [
        (1, "round_robin", "manual", [header, none], both),
        (1, "manual", "round_robin", both, [header, none]),
        (0, "round_robin", "manual", [none, header], both),
        (0, "manual", "round_robin", both, [none, header]),
    ];
    for (side, own, next, under_canary, under_own) in cells {
        let name = ["prefill", "decode"][side];
        let of = |picker: &'static str| {
            let mut pickers = ["round_robin"; 2];
            pickers[side] = picker;
            PolicySpec::pair_presets(pickers[0], pickers[1]).expect("presets")
        };
        let mut document = of(own);
        let twin = of(next).profiles.get(name).cloned();
        let profiles = &mut document.profiles;
        profiles.insert("next".to_owned(), twin.expect("the side's profile"));
        document.generation = 1;
        document.view.headers = vec!["x-canary".to_owned(), MANUAL_SESSION_HEADER.to_owned()];
        document.set_rule(0, Some(rule_over(None)));
        let by = r#""header":{"name":"x-canary"}"#;
        let canary = format!(r#"{{"profile":{{"{name}":"next"}},{by}}}"#);
        document.bindings[0].canary = serde_json::from_str(&canary).ok();
        assert!(document.bindings[0].canary.is_some(), "{canary}");
        // A pair's canary is in the build of a host that hands a later
        // decode its pair's first decision.
        let catalog = StageRegistry::builtin().following_first_decisions();
        let spec = AppliedSpec::validate_in(&document, &catalog, &[]);
        let engine = hosted(InProcess::new(spec.expect("a valid document")));
        let members = PublishedList::new(pool(4));
        let classes = PartnerClasses::number(4, [&[0_u32, 1, 2, 3][..]; 4]);
        let carried = [("x-canary", "on"), (MANUAL_SESSION_HEADER, "talk-1")];
        let bare = [(MANUAL_SESSION_HEADER, "talk-2")];
        let cases: [(&dyn HeaderRead, _, _); 2] = [
            (&carried, under_canary, "the canary's pair"),
            (&bare, under_own, "the binding's own pair"),
        ];
        for (headers, stated, which) in cases {
            let request = PlaceRequest {
                headers,
                ..PlaceRequest::of(MODEL, WorkerLists::Pair(pair_of(&members, &classes)))
            };
            let placement = engine.place(&request).expect("a placement");
            let word = placement.key_read();
            assert_eq!(word, stated, "{which}: {name} under {own}, then {next}");
        }
    }
}

/// A prompt the first binding of [`by_size`] takes, and one it leaves to
/// the second.
const LONG: &[u32] = &[7; 8];
const SHORT: &[u32] = &[7; 7];

/// The pair presets stated by two bindings under one sessions rule over
/// both sides: a prompt of eight token ids or more pairs under the first.
/// The prefills take turns, and the document's own decode profile picks by
/// `decode`. `more` names decode profiles more, each a copy of that one
/// under a picker of its own.
fn by_size(decode: &str, more: &[(&str, &str)]) -> PolicySpec {
    let of = |decode| PolicySpec::pair_presets("round_robin", decode).expect("presets");
    let mut document = of(decode);
    for (name, picker) in more {
        let next = of(picker).profiles.get("decode").cloned();
        let profiles = &mut document.profiles;
        profiles.insert((*name).to_owned(), next.expect("the decode profile"));
    }
    document.generation = 1;
    document.view.headers = vec![MANUAL_SESSION_HEADER.to_owned()];
    document.set_rule(0, Some(rule_over(None)));
    let mut first = document.bindings[0].clone();
    first.matcher.prompt_tokens = Some(Bounds {
        min: Some(8),
        max: None,
    });
    document.bindings.insert(0, first);
    document
}

/// What a pair of a prompt of `tokens` under the routing key `key` states
/// under `engine`: the label of its decode side's profile, and the
/// placement's word on the key.
fn sized(
    engine: &'static InProcess,
    tokens: &'static [u32],
    key: &str,
) -> (Option<&'static str>, [KeyRead; 2]) {
    let members = PublishedList::new(pool(4));
    let classes = PartnerClasses::number(4, [&[0_u32, 1, 2, 3][..]; 4]);
    let headers = [(MANUAL_SESSION_HEADER, key)];
    let mut request = PlaceRequest {
        headers: &headers,
        ..PlaceRequest::of(MODEL, WorkerLists::Pair(pair_of(&members, &classes)))
    };
    request.prompt.tokens = Some(tokens);
    let placement = engine.place(&request).expect("a placement");
    (placement.decode_profile, placement.key_read())
}

/// Where a request's prompt chooses among a model's pair bindings and
/// each names a decode profile of its own, no one binding answers for the
/// model's decode side. A pair states the key for that side by the decode
/// profile of the binding its request takes, the one its placement names
/// ([`Placement::decode_profile`]). Under a picker of that profile's own
/// it states the key's source, and under one that leaves the placement to
/// the rule it states none.
#[test]
fn a_pair_states_the_key_by_the_decode_profile_of_the_binding_its_request_takes() {
    let (header, none) = (KeyRead::HEADER, KeyRead::NONE);
    let (both, first) = ([header, header], [header, none]);
    // The long prompts' decode picker, every other request's, and what a
    // long prompt's pair and a short one's state.
    let cells = [
        ("round_robin", "round_robin", both, both),
        ("manual", "round_robin", first, both),
        ("round_robin", "manual", both, first),
    ];
    for (long, rest, of_long, of_short) in cells {
        let mut document = by_size(rest, &[("long", long)]);
        let Some(ProfileNames::Sides(profiles)) = &mut document.bindings[0].profile else {
            panic!("expected profiles by side");
        };
        profiles.insert("decode".to_owned(), "long".to_owned());
        let engine = hosted(engine_of(&document));
        let stated = (
            sized(engine, LONG, "talk-1"),
            sized(engine, SHORT, "talk-2"),
        );
        let named = ((Some("long"), of_long), (Some("decode"), of_short));
        assert_eq!(stated, named, "long: {long}, the rest: {rest}");
    }
}

/// So it is for a pair its binding's canary decided, where each binding's
/// canary names a decode profile of its own. The pair states the key by
/// the canary's decode profile of the binding its request takes, and not
/// by the bindings' own, which is a rotation's here.
#[test]
fn a_canarys_pair_states_the_key_by_the_canary_of_the_binding_its_request_takes() {
    let (header, none) = (KeyRead::HEADER, KeyRead::NONE);
    let (both, first) = ([header, header], [header, none]);
    // The decode picker of the long prompts' canary, of the other
    // binding's, and what a long prompt's pair and a short one's state.
    let cells = [
        ("manual", "round_robin", first, both),
        ("round_robin", "manual", both, first),
    ];
    for (long, rest, of_long, of_short) in cells {
        let names = ["long-next", "short-next"];
        let mut document = by_size("round_robin", &[(names[0], long), (names[1], rest)]);
        for (at, name) in names.into_iter().enumerate() {
            let canary = format!(r#"{{"profile":{{"decode":"{name}"}},"percent":100}}"#);
            document.bindings[at].canary = serde_json::from_str(&canary).ok();
            assert!(document.bindings[at].canary.is_some(), "{canary}");
        }
        // A pair's canary is in the build of a host that hands a later
        // decode its pair's first decision.
        let catalog = StageRegistry::builtin().following_first_decisions();
        let spec = AppliedSpec::validate_in(&document, &catalog, &[]);
        let engine = hosted(InProcess::new(spec.expect("a valid document")));
        let stated = (
            sized(engine, LONG, "talk-1"),
            sized(engine, SHORT, "talk-2"),
        );
        let named = ((Some(names[0]), of_long), (Some(names[1]), of_short));
        assert_eq!(stated, named, "long: {long}, the rest: {rest}");
    }
}

/// Under a picker that leaves the placement to its rule there is no
/// override, and a placement states no key: `manual`'s rule pins the key's
/// requests, a single request's and a pair's two sides, and neither states
/// one.
#[test]
fn a_picker_that_leaves_the_placement_to_its_rule_states_no_key() {
    let headers = [(MANUAL_SESSION_HEADER, "talk-1")];
    let members = PublishedList::new(pool(4));
    let classes = PartnerClasses::number(4, [&[0_u32, 1, 2, 3][..]; 4]);
    let manual = PolicySpec::preset("manual").expect("a built-in preset");
    let rule = manual.rule(0).cloned();
    let mut pair = PolicySpec::pair_presets("manual", "manual").expect("presets");
    pair.generation = 1;
    pair.set_rule(0, rule);
    let cells = [
        (
            hosted(preset("manual")),
            WorkerLists::Single(members.lent()),
        ),
        (
            hosted(engine_of(&pair)),
            WorkerLists::Pair(pair_of(&members, &classes)),
        ),
    ];
    for (engine, lists) in cells {
        let request = PlaceRequest {
            headers: &headers,
            ..PlaceRequest::of(MODEL, lists)
        };
        let placed = || {
            let placement = engine.place(&request).expect("a placement");
            let decode = placement.decode.as_ref().map(|decode| worker_id(&**decode));
            assert_eq!(placement.routing_key, Some("talk-1"));
            assert_eq!(placement.key_read(), NO_KEY);
            (placement.id(), decode)
        };
        let home = placed();
        for _ in 0..3 {
            assert_eq!(placed(), home, "the key's pin stands");
        }
    }
}

/// A document with no sessions rule states no key, though a picker of its
/// own places by one: a ring's request, which a whole decision answers,
/// and a rotation's, which is the answer of a place.
///
/// The word stands with the placement's lease, so a placement that holds
/// none states none: a place's answer owes nothing and holds no lease. A
/// side whose rule read the key is leased, for a document that states a
/// sessions rule takes a dispatch and a release. Under a document where a
/// count of sends is all that takes a word of a lease, no rule reads a
/// key: its request states none, whether a lease is held for that count
/// or none is.
#[test]
fn a_document_with_no_sessions_rule_states_no_key() {
    let members = PublishedList::new(pool(4));
    let headers = [("x-conversation", "talk-7")];
    let request = PlaceRequest {
        headers: &headers,
        request_id: Some("request-1"),
        ..PlaceRequest::of(MODEL, WorkerLists::Single(members.lent()))
    };
    let alone = |engine: &InProcess| {
        let spec = engine.spec();
        matches!(spec.place_for(MODEL, Phase::Single), Place::Alone(_))
    };
    let ring = hosted(keyed());
    assert!(!alone(ring), "a whole decision places a ring's request");
    let placement = ring.place(&request).expect("a placement");
    assert_eq!(placement.key_read(), NO_KEY, "a ring's request");
    let turns = hosted(preset("round_robin"));
    assert!(alone(turns), "one pick decides the place");
    let placement = turns.place(&request).expect("a placement");
    assert!(!placement.owes_events(), "a place's answer holds no lease");
    assert_eq!(placement.key_read(), NO_KEY, "a place's answer");
    assert_eq!(placement.kept().key_read(), NO_KEY, "a kept one's");
    let counted = hosted(preset("power_of_two"));
    assert!(!alone(counted), "a whole decision places a counted send");
    let placement = counted.place(&request).expect("a placement");
    assert_eq!(placement.key_read(), NO_KEY, "under a count of sends");
    assert_eq!(placement.kept().key_read(), NO_KEY, "a kept one's");
}

/// A making keeps the kind of its key's source only under a document some
/// sessions rule of which can override a picker
/// ([`Engine::a_rule_overrides`](crate::engine::Engine::a_rule_overrides)):
/// the override's own, whose rule stands over a rotation. Under `manual`
/// alone, whose picker leaves the placement to its rule, and under a ring
/// with no rule, the making derives the key and keeps no source: the walk
/// that makes such a request's placement asks nothing for the word.
#[test]
fn a_making_keeps_the_keys_source_only_where_a_rule_can_override_a_picker() {
    let talk = [(MANUAL_SESSION_HEADER, "talk-1")];
    let on_a_ring = [("x-conversation", "talk-7")];
    // The document by name, its engine, its request's headers, and whether
    // a rule of the document can override a picker.
    let cells: [(&str, &InProcess, &dyn HeaderRead, bool); 3] = [
        (
            "the override",
            overridden(PolicySettings::RoundRobin, Assignment::MinLoad),
            &talk,
            true,
        ),
        ("manual", hosted(preset("manual")), &talk, false),
        ("a ring", hosted(keyed()), &on_a_ring, false),
    ];
    for (name, engine, headers, overrides) in cells {
        let spec = engine.standing_spec();
        assert_eq!(spec.engine().a_rule_overrides(), overrides, "{name}");
        let request = PlaceRequest {
            headers,
            ..PlaceRequest::of(MODEL, WorkerLists::None)
        };
        let made = Made::new(engine, &request, &[]);
        let facts = made.make(spec).facts;
        assert_ne!(facts.session_key.hash, 0, "{name}: the key is derived");
        let kept = if overrides {
            KeyRead::HEADER
        } else {
            KeyRead::NONE
        };
        assert_eq!(made.key_from.get(), kept, "{name}");
    }
}

/// A single request's walk reads no verdict for the word. Its guard is told
/// the kind of its key's source beside its profile's word, in one byte
/// ([`Told`]), and keeps no word a call stated. The placement reads the
/// word off that byte and the decision its guard holds: the source under
/// each verdict of the key. It states nothing under a decision that carries
/// none, under a picker that leaves the placement to its rule, and of a
/// request that joined no kind. A word a call stated stands whatever the
/// byte says. A key at its cap on every worker holds no lease, and states
/// nothing.
#[test]
fn a_single_requests_word_is_read_off_the_byte_and_the_decision_its_guard_holds() {
    let engine = overridden(PolicySettings::RoundRobin, Assignment::MinLoad);
    let list = pool(3);
    let members = PublishedList::new(Arc::clone(&list));
    let headers = [(MANUAL_SESSION_HEADER, "talk-1")];
    let request = PlaceRequest {
        headers: &headers,
        ..PlaceRequest::of(MODEL, WorkerLists::Single(members.lent()))
    };
    // The worker a placement names; of its guard, whether it was told the
    // header's kind beside a picker that picks by itself, the word a call
    // stated into it, and whether its decision carries a verdict; and the
    // word the placement states.
    let stated = || {
        let mut placement = engine.place(&request).expect("a placement");
        let taken = |worker: &Arc<dyn Worker>| Arc::ptr_eq(worker, &placement.worker);
        let at = list.iter().position(taken).expect("a worker of the list");
        let held = placement.lease_mut().map(|held| {
            let told = Told::of(held.takes_end(), true).keyed(KeyRead::HEADER);
            let pick = held.decision().pick();
            let verdict = pick.is_some_and(|pick| pick.session_verdict != SessionVerdict::None);
            (held.was_told() == told, held.stated_key_read(), verdict)
        });
        (at, held, placement.key_read())
    };
    let header = [KeyRead::HEADER, KeyRead::NONE];
    let told = Some((true, KeyReads::NONE, true));
    let claimed = stated();
    let home = claimed.0;
    assert_eq!(claimed, (home, told, header), "a claim");
    assert_eq!(stated(), (home, told, header), "its pin");
    // The byte under a copy of the pin's decision, and other bytes under
    // that decision.
    let mut pinned = engine.place(&request).expect("a placement");
    let held = pinned.lease_mut().expect("a lease");
    let (byte, ends, mut bare) = (held.was_told(), held.takes_end(), *held.decision());
    assert_eq!(byte.key_read(&bare), header, "under its decision");
    let by_rule = Told::of(ends, false).keyed(KeyRead::HEADER);
    assert_eq!(by_rule.key_read(&bare), NO_KEY, "a picker left to its rule");
    assert_eq!(Told::of(ends, true).key_read(&bare), NO_KEY, "no kind");
    if let Decision::Pick(pick) = &mut bare {
        pick.session_verdict = SessionVerdict::None;
    }
    assert_eq!(byte.key_read(&bare), NO_KEY, "under no verdict");
    let both = KeyReads::of([KeyRead::HEADER, KeyRead::REQUEST_ID]);
    held.set_key_read(both);
    assert_eq!(pinned.key_read(), both.sides(), "two words a call stated");
    drop(pinned);
    // A worker that holds `held` requests, two of them the key's: the
    // rule's cap.
    let at_cap = |at: usize, held: usize| {
        for of_the_key in 0..held {
            list[at].increment_load();
            if of_the_key < 2 {
                list[at].increment_routing_key_load("talk-1");
            }
        }
    };
    at_cap(home, 3);
    let respilled = stated();
    let moved = respilled.0;
    assert_ne!(moved, home, "the key leaves a pin at its cap");
    assert_eq!(respilled, (moved, told, header), "a respill");
    // Every worker at the cap, and the third the lightest: the request
    // goes there, to no pin of the key's. Its placement holds no lease,
    // and states nothing.
    let third = 3 - home - moved;
    at_cap(moved, 3);
    at_cap(third, 2);
    assert_eq!(stated(), (third, None, NO_KEY), "at its cap");
}

/// `manual`'s document with a second binding ahead of its own: a prompt of
/// eight token ids or more is placed by a rotation under `manual`'s rule,
/// which so stands over a picker, and every other prompt by `manual`.
fn manual_beside_a_rotation() -> PolicySpec {
    let mut document = PolicySpec::preset("manual").expect("a built-in preset");
    let turns = PolicySpec::preset("round_robin").expect("a built-in preset");
    let turns = turns.profiles.get("round_robin").cloned();
    let profiles = &mut document.profiles;
    profiles.insert("round_robin".to_owned(), turns.expect("the profile"));
    let mut first = document.bindings[0].clone();
    first.profile = Some("round_robin".into());
    first.matcher.prompt_tokens = Some(Bounds {
        min: Some(8),
        max: None,
    });
    document.bindings.insert(0, first);
    document
}

/// Under a document one profile of which is placed by its rule, a request
/// of one side states by the profile that placed it. A request a rotation
/// places under the rule states its key's source, and one that `manual`
/// places states none. Both guards are told the header's kind, each beside
/// its own profile's word: the walk of neither asks the engine of a
/// profile.
#[test]
fn a_single_request_beside_a_profile_placed_by_its_rule_states_by_its_own_profile() {
    let engine = hosted(engine_of(&manual_beside_a_rotation()));
    let members = PublishedList::new(pool(4));
    let headers = [(MANUAL_SESSION_HEADER, "talk-1")];
    // The label of the profile that placed the request, whether its guard
    // was told the header's kind beside a picker that picks by itself, and
    // beside one left to its rule, and the word the placement states.
    let stated = |tokens: &'static [u32]| {
        let mut request = PlaceRequest {
            headers: &headers,
            ..PlaceRequest::of(MODEL, WorkerLists::Single(members.lent()))
        };
        request.prompt.tokens = Some(tokens);
        let mut placement = engine.place(&request).expect("a placement");
        let told = placement.lease_mut().map(|held| {
            let ends = held.takes_end();
            let told = |picks| Told::of(ends, picks).keyed(KeyRead::HEADER);
            (
                held.was_told() == told(true),
                held.was_told() == told(false),
            )
        });
        (placement.profile, told, placement.key_read())
    };
    let header = [KeyRead::HEADER, KeyRead::NONE];
    let turns = ("round_robin", Some((true, false)), header);
    assert_eq!(stated(LONG), turns, "under a rotation");
    let pinned = ("manual", Some((false, true)), NO_KEY);
    assert_eq!(stated(SHORT), pinned, "under manual");
}

/// A kept placement states what its placement stated.
#[test]
fn a_kept_placement_states_the_key_its_placement_stated() {
    let engine = overridden(PolicySettings::RoundRobin, Assignment::MinLoad);
    let members = PublishedList::new(pool(2));
    let headers = [(MANUAL_SESSION_HEADER, "talk-1")];
    let request = PlaceRequest {
        headers: &headers,
        ..PlaceRequest::of(MODEL, WorkerLists::Single(members.lent()))
    };
    let kept = engine.place(&request).expect("a placement").kept();
    assert_eq!(kept.key_read(), [KeyRead::HEADER, KeyRead::NONE]);
}

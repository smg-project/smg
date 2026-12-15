//! When the model's first binding matches on request facts and the spec has one ring profile,
//! that profile determines the lent ring positions even for pairs whose binding skips the ring.
//! Only sides using that profile read the positions. An allowed override can select it for both.
//!
//! Two sides using the same ring rule share positions even under different profiles.
//! When bindings use different rules, the request's binding determines the positions.
//! Each side walking the lent ring here takes the first worker it reaches on its own list.

use super::{
    super::{lent_ring_shadows::Walked, overriding::naming},
    *,
};

/// The ring counts walks. Each starts at the requested position and follows `owners` in order.
pub(in super::super) fn owned_by(owners: &[&Arc<dyn Worker>]) -> Walked {
    let urls = owners.iter().map(|owner| owner.url().to_owned());
    Walked(Lent(urls.collect()), AtomicU32::new(0))
}

pub(in super::super) fn walks(ring: &Walked) -> u32 {
    ring.1.load(atomic::Ordering::Relaxed)
}

/// `long` matches prompts of at least 512 tokens. `short` catches the rest.
/// Both bindings include `rule`. `idle` picks the worker with the fewest requests.
pub(in super::super) fn by_ring(
    plan: &str,
    ring: &str,
    [long, short]: [&str; 2],
    rule: &str,
) -> PolicySpec {
    let text = format!(
        r#"{{"apiVersion":"smg.policy/v1","generation":1,
            "view":{{"headers":["x-talk"]}},
            "profiles":{{
              "idle":{{"filter":["healthy"],"score":["least-requests"],"pick":"best"}},
              "ring":{{"filter":["healthy"],"score":[{ring}],"pick":"best"}},
              "turns":{{"filter":["healthy"],"pick":"round-robin"}}}},
            "sessions":{{"sticky":{{"sticky_header":"x-talk"}}}},
            "bindings":[
              {{"match":{{"model":"*","prompt_tokens":{{"min":512}}}},"plan":"{plan}",
                "profile":{{{long}}}{rule}}},
              {{"match":{{"model":"*"}},"plan":"{plan}",
                "profile":{{{short}}}{rule}}}]}}"#
    );
    serde_json::from_str(&text).expect("a well-formed document")
}

pub(in super::super) const BY_HEADS: &str = r#"{"consistent-hash":{"prefix_tokens":256}}"#;
/// The ring by the routing key's own text.
pub(in super::super) const BY_KEY: &str = r#""consistent-hash""#;
/// A sessions rule that reads the header `x-talk`.
pub(in super::super) const BY_TALK: &str = r#","sessions":"sticky""#;
pub(in super::super) const ALLOWED: &str = r#","override":"allowed""#;

const UNREAD: &str = r#""prefill":"turns","decode":"idle""#;

fn pairs_by_ring(ring: &str, long: &str, rule: &str) -> &'static InProcess {
    hosted(engine_of(&by_ring("pd-pair", ring, [long, UNREAD], rule)))
}

type Labels = (&'static str, Option<&'static str>);

/// Returns list positions and profile labels, each in prefill then decode order.
fn asked(
    engine: &'static InProcess,
    lists: &Lists,
    ring: Option<&Walked>,
    tokens: u32,
    headers: &dyn HeaderRead,
    name: Option<&str>,
) -> ((usize, usize), Labels) {
    let classes = lists.every();
    let ids: Vec<u32> = (0..tokens).collect();
    let lent: Option<&dyn LentRing> = match ring {
        Some(ring) => Some(ring),
        None => None,
    };
    let request = PlaceRequest {
        prompt: Prompt {
            tokens: Some(&ids),
            ..Prompt::NONE
        },
        headers,
        ring: lent,
        ..PlaceRequest::of(MODEL, WorkerLists::Pair(lists.under(&classes, &Open)))
    };
    let placement = match name {
        Some(name) => engine.place_overriding(&request, name.as_bytes()),
        None => engine.place(&request),
    };
    let placement = placement.expect("a placement");
    let labels = (placement.profile, placement.decode_profile);
    (lists.places(&placement), labels)
}

fn placed(
    engine: &'static InProcess,
    lists: &Lists,
    ring: &Walked,
    tokens: u32,
    headers: &dyn HeaderRead,
) -> (usize, usize) {
    asked(engine, lists, Some(ring), tokens, headers, None).0
}

#[test]
fn a_pairs_decode_side_walks_the_lent_ring_beside_a_request_match() {
    let engine = pairs_by_ring(BY_HEADS, r#""prefill":"turns","decode":"ring""#, "");
    let lists = Lists::of(2, 2);
    let ring = owned_by(&[&lists.decodes[1]]);
    lists.decodes[1].increment_load();
    lists.decodes[1].increment_load();
    assert_eq!(placed(engine, &lists, &ring, 1024, &()).1, 1);
    let walked = walks(&ring);
    assert!(walked > 0, "the long prompt's decode side walks the ring");
    assert_eq!(placed(engine, &lists, &ring, 64, &()).1, 0);
    assert_eq!(walks(&ring), walked, "a short prompt's pair walks none");
}

#[test]
fn a_pairs_prefill_side_walks_the_lent_ring_beside_a_request_match() {
    let engine = pairs_by_ring(BY_HEADS, r#""prefill":"ring","decode":"idle""#, "");
    let lists = Lists::of(2, 2);
    let ring = owned_by(&[&lists.prefills[1]]);
    lists.decodes[0].increment_load();
    for _ in 0..3 {
        assert_eq!(placed(engine, &lists, &ring, 1024, &()), (1, 1));
    }
    let walked = walks(&ring);
    assert!(walked > 0, "the long prompt's prefill side walks the ring");
    let turns: Vec<usize> = (0..4)
        .map(|_| placed(engine, &lists, &ring, 64, &()).0)
        .collect();
    assert!(turns.contains(&0) && turns.contains(&1), "{turns:?}");
    assert_eq!(walks(&ring), walked, "a short prompt's pair walks none");
}

#[test]
fn both_sides_of_a_pair_walk_the_lent_ring_beside_a_request_match() {
    let engine = pairs_by_ring(BY_HEADS, r#""prefill":"ring","decode":"ring""#, "");
    let lists = Lists::of(2, 2);
    let ring = owned_by(&[&lists.prefills[1], &lists.decodes[1]]);
    lists.prefills[1].increment_load();
    lists.decodes[1].increment_load();
    assert_eq!(placed(engine, &lists, &ring, 1024, &()), (1, 1));
    assert!(walks(&ring) > 0, "the two sides walk the ring");
}

/// The view leaves the routing key to the sessions rules, which both read `x-talk`.
#[test]
fn a_pairs_decode_side_takes_its_keys_place_on_the_lent_ring_beside_a_request_match() {
    let sides = r#""prefill":"turns","decode":"ring""#;
    let engine = pairs_by_ring(BY_KEY, sides, BY_TALK);
    let lists = Lists::of(2, 3);
    let order = [2, 0, 1];
    let owners = order.map(|at| &lists.decodes[at]);
    let ring = owned_by(&owners);
    let mut homes = BTreeSet::new();
    for key in ["t-1", "t-2", "t-3", "t-4", "t-5", "t-6", "t-7", "t-8"] {
        let talk = [("x-talk", key)];
        let start = (ring.0.position(key) % 3) as usize;
        let decode = placed(engine, &lists, &ring, 1024, &talk).1;
        assert_eq!(decode, order[start], "{key}");
        homes.insert(decode);
    }
    assert!(homes.len() > 1, "eight keys on one decode: {homes:?}");
}

/// Only prefill is pinned. This host uses each call's binding for the key, even on `decode_again`.
#[test]
fn a_pairs_decode_side_walks_the_lent_ring_from_its_sessions_key() {
    let sides = r#""prefill":"turns","decode":"ring""#;
    let mut document = by_ring("pd-pair", BY_KEY, [sides, sides], "");
    document.plans.pd_pair.decode = DecodePick::AfterPrefill;
    document.view.headers.push("x-chat".to_owned());
    for (at, header) in ["x-talk", "x-chat"].into_iter().enumerate() {
        let rule = format!(r#"{{"sticky_header":"{header}","sides":["prefill"]}}"#);
        let rule = serde_json::from_str(&rule).expect("a sessions rule");
        document.set_rule(at, Some(rule));
    }
    let catalog = StageRegistry::builtin().asking_by_placing_calls();
    let spec = AppliedSpec::validate_in(&document, &catalog, &[]);
    let engine = hosted(InProcess::new(spec.expect("a valid document")));
    let lists = Lists::of(2, 3);
    let classes = lists.every();
    let order = [2, 0, 1];
    let ring = owned_by(&order.map(|at| &lists.decodes[at]));
    let home = |key: &str| order[(ring.0.position(key) % 3) as usize];
    let lent: &dyn LentRing = &ring;
    let mut homes = BTreeSet::new();
    for turn in 1..=8 {
        let (talk, chat) = (format!("t-{turn}"), format!("c-{turn}"));
        let (talk, chat) = (talk.as_str(), chat.as_str());
        let headers = [("x-talk", talk), ("x-chat", chat)];
        let sized = |tokens: &'static [u32]| PlaceRequest {
            prompt: Prompt {
                tokens: Some(tokens),
                ..Prompt::NONE
            },
            headers: &headers,
            ring: Some(lent),
            decode_again: true,
            ..PlaceRequest::of(MODEL, WorkerLists::Pair(lists.under(&classes, &Open)))
        };
        for (first, again, keys) in [
            (LONG, LONG, [talk, talk]),
            (SHORT, SHORT, [chat, chat]),
            (LONG, SHORT, [talk, chat]),
            (SHORT, LONG, [chat, talk]),
        ] {
            let sizes = (first.len(), again.len());
            let mut placement = engine.place(&sized(first)).expect("a placement");
            let decode = lists.places(&placement).1;
            assert_eq!(decode, home(keys[0]), "turn {turn}, {sizes:?}: the first");
            placement.sent(Side::Prefill);
            assert_eq!(placement.decode_again(&sized(again)), Ok(()), "{sizes:?}");
            let decode = lists.places(&placement).1;
            assert_eq!(decode, home(keys[1]), "turn {turn}, {sizes:?}: the later");
            homes.insert(decode);
        }
    }
    assert!(homes.len() > 1, "sixteen keys on one decode: {homes:?}");
    assert_eq!((engine.faults(), engine.unheard()), (0, 0));
}

/// When `ring` overrides both sides without a lent ring, each side uses its stage's own ring.
#[test]
fn a_pair_that_names_the_ring_profile_is_placed_by_it_on_both_sides_beside_a_request_match() {
    for (form, rule) in [
        (BY_HEADS, ALLOWED.to_owned()),
        (BY_KEY, format!("{ALLOWED}{BY_TALK}")),
    ] {
        let document = by_ring("pd-pair", form, [UNREAD, UNREAD], &rule);
        let engine = hosted(naming(&document));
        let lists = Lists::of(2, 2);
        let ring = owned_by(&[&lists.prefills[1], &lists.decodes[1]]);
        lists.prefills[1].increment_load();
        lists.decodes[1].increment_load();
        let talk = [("x-talk", "t-1")];
        let ringed: Labels = ("ring", Some("ring"));
        let named = asked(engine, &lists, Some(&ring), 1024, &talk, Some("ring"));
        assert_eq!(named, ((1, 1), ringed), "{form}: over the lent ring");
        let walked = walks(&ring);
        assert!(walked > 0, "{form}: the named pair's sides walk the ring");
        // With `BY_TALK`, the same key would keep its pin with or without the override.
        let (places, labels) = asked(engine, &lists, Some(&ring), 1024, &(), None);
        assert_eq!(labels, ("turns", Some("idle")), "{form}: no name");
        assert_eq!(places.1, 0, "{form}: the idle decode");
        assert_eq!(walks(&ring), walked, "{form}: no name walks no ring");
        let other = [("x-talk", "t-2")];
        let own = asked(engine, &lists, None, 1024, &other, Some("ring"));
        assert_eq!(own.1, ringed, "{form}: the stage's own ring");
        let again = asked(engine, &lists, None, 1024, &other, Some("ring"));
        assert_eq!(again, own, "{form}: one request, one pair");
        assert_eq!(walks(&ring), walked, "{form}: the lent ring stays unwalked");
    }
}

const LONG: &[u32] = &[7; 1024];
const SHORT: &[u32] = &[7; 64];

/// On a long prompt, `decode_again` uses the long binding's ring and keeps the first decode label.
#[test]
fn a_canarys_pair_decided_again_under_a_ring_binding_walks_the_lent_ring() {
    let sides = r#""prefill":"turns","decode":"ring""#;
    let mut document = by_ring("pd-pair", BY_HEADS, [sides, UNREAD], "");
    document.plans.pd_pair.decode = DecodePick::AfterPrefill;
    let canary = r#"{"profile":{"decode":"turns"},"percent":100}"#;
    document.bindings[1].canary = serde_json::from_str(canary).ok();
    assert!(document.bindings[1].canary.is_some(), "{canary}");
    let catalog = StageRegistry::builtin().following_first_decisions();
    let spec = AppliedSpec::validate_in(&document, &catalog, &[]);
    let engine = hosted(InProcess::new(spec.expect("a valid document")));
    let lists = Lists::of(2, 2);
    let classes = lists.every();
    let ring = owned_by(&[&lists.decodes[1]]);
    lists.decodes[1].increment_load();
    lists.decodes[1].increment_load();
    let lent: &dyn LentRing = &ring;
    let sized = |tokens: &'static [u32]| PlaceRequest {
        prompt: Prompt {
            tokens: Some(tokens),
            ..Prompt::NONE
        },
        ring: Some(lent),
        decode_again: true,
        ..PlaceRequest::of(MODEL, WorkerLists::Pair(lists.under(&classes, &Open)))
    };
    for (first, label) in [(SHORT, "turns"), (LONG, "ring")] {
        let mut placement = engine.place(&sized(first)).expect("a placement");
        assert_eq!(placement.decode_profile, Some(label));
        placement.sent(Side::Prefill);
        let walked = walks(&ring);
        assert_eq!(placement.decode_again(&sized(LONG)), Ok(()), "{label}");
        assert_eq!(lists.places(&placement).1, 1, "{label}: the ring's owner");
        assert!(walks(&ring) > walked, "{label}: the later walks the ring");
        assert_eq!(placement.decode_profile, Some(label), "{label}, again");
    }
    assert_eq!((engine.faults(), engine.unheard()), (0, 0));
}

#[test]
fn a_pairs_two_sides_of_two_profiles_of_one_rule_walk_the_lent_ring() {
    let sides = r#""prefill":"ring","decode":"zone""#;
    let mut document = by_ring("pd-pair", BY_HEADS, [sides, UNREAD], "");
    let twin = document.profiles.get("ring").cloned();
    let twin = twin.expect("the ring's profile");
    document.profiles.insert("zone".to_owned(), twin);
    let engine = hosted(engine_of(&document));
    let lists = Lists::of(2, 2);
    let ring = owned_by(&[&lists.prefills[1], &lists.decodes[1]]);
    lists.prefills[1].increment_load();
    lists.decodes[1].increment_load();
    let long = asked(engine, &lists, Some(&ring), 1024, &(), None);
    assert_eq!(long, ((1, 1), ("ring", Some("zone"))));
    let walked = walks(&ring);
    assert!(walked > 0, "the two sides walk the ring");
    let (_, labels) = asked(engine, &lists, Some(&ring), 64, &(), None);
    assert_eq!(labels, ("turns", Some("idle")));
    assert_eq!(walks(&ring), walked, "a short prompt's pair walks none");
}

/// `ByDepth` maps only 16-token prefixes to decode 0. The stage's ring would spread these picks.
#[test]
fn two_pair_bindings_each_read_the_lent_ring_by_their_own_decode_rule() {
    let long = r#""prefill":"turns","decode":"ring""#;
    let short = r#""prefill":"turns","decode":"zone""#;
    let mut document = by_ring("pd-pair", BY_HEADS, [long, short], "");
    let zone = r#"{"score":[{"consistent-hash":{"prefix_tokens":16}}],"pick":"best"}"#;
    let zone = serde_json::from_str(zone).expect("a well-formed profile");
    document.profiles.insert("zone".to_owned(), zone);
    let engine = hosted(engine_of(&document));
    let lists = Lists::of(2, 2);
    let classes = lists.every();
    let ring = ByDepth {
        shallowest: lists.decodes[0].url().to_owned(),
        deeper: lists.decodes[1].url().to_owned(),
    };
    let placed = |from: u32, tokens: u32| {
        let ids: Vec<u32> = (from..from + tokens).collect();
        let request = PlaceRequest {
            prompt: Prompt {
                tokens: Some(&ids),
                ..Prompt::NONE
            },
            ring: Some(&ring),
            ..PlaceRequest::of(MODEL, WorkerLists::Pair(lists.under(&classes, &Open)))
        };
        let placement = engine.place(&request).expect("a placement");
        (lists.places(&placement).1, placement.decode_profile)
    };
    for turn in 0..8 {
        let from = turn * 2_000;
        let short = placed(from, 300);
        assert_eq!(short, (0, Some("zone")), "turn {turn}: a head of sixteen");
        let long = placed(from, 1024);
        assert_eq!(long, (1, Some("ring")), "turn {turn}: a head of 256");
    }
    assert_eq!(engine.faults(), 0, "no fault");
}

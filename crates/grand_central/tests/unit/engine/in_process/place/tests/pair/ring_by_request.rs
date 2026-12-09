//! The cases of a hash ring on a side of a pair whose bindings ask a fact
//! of the request. The document holds one profile that reads a ring, and
//! a pair's binding names it on its prefill side, on its decode side or
//! on both. What makes a request states the ring's places by that one
//! profile for every pair of the model: the side that names the profile
//! walks the ring its caller lends, and a side under another profile
//! reads none of the places. A request may name the profile too, under a
//! binding that lets it: the ring then places both of its sides. A pair
//! another binding's canary took walks the ring where its decode is
//! decided again under the binding that names the profile. Under a host
//! that keys a request by the request's own binding, a side that reads the
//! ring by the routing key walks it from the key of that binding.
//!
//! The last cases hold a second such profile. A pair's two sides may name
//! two of one rule: one list of places is both sides'. Two pair bindings
//! may read the ring by two rules: what makes a pair's request asks the
//! request's own binding, and states the places of that binding's sides.

use super::{
    super::{lent_ring_shadows::Walked, overriding::naming},
    *,
};

/// A lent ring that names `owners`, in their order, with a count of its
/// walks.
pub(in super::super) fn owned_by(owners: &[&Arc<dyn Worker>]) -> Walked {
    let urls = owners.iter().map(|owner| owner.url().to_owned());
    Walked(Lent(urls.collect()), AtomicU32::new(0))
}

/// How often `ring` was walked.
pub(in super::super) fn walks(ring: &Walked) -> u32 {
    ring.1.load(atomic::Ordering::Relaxed)
}

/// A document of the plan `plan` and three profiles: `ring`, written as
/// `ring` says, `turns`, which takes the next worker in rotation, and
/// `idle`, which takes the worker with the fewest requests. Prompts of 512
/// token ids or more are placed under the first binding, whose sides are
/// `long`, and every other request under the second, whose sides are
/// `short`. Each binding states `rule` beside its sides.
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

/// The ring by a prompt's heads.
pub(in super::super) const BY_HEADS: &str = r#"{"consistent-hash":{"prefix_tokens":256}}"#;
/// The ring by the routing key's own text.
pub(in super::super) const BY_KEY: &str = r#""consistent-hash""#;
/// A sessions rule that reads the header `x-talk`.
pub(in super::super) const BY_TALK: &str = r#","sessions":"sticky""#;
/// The word of a binding that lets a request name its profile.
pub(in super::super) const ALLOWED: &str = r#","override":"allowed""#;

/// The sides of a pair that read no ring: its prefill by `turns`, its
/// decode by `idle`.
const UNREAD: &str = r#""prefill":"turns","decode":"idle""#;

/// [`by_ring`] for pairs, in an engine: a long prompt's pair takes the
/// sides `long`, and every other pair the sides that read no ring.
fn pairs_by_ring(ring: &str, long: &str, rule: &str) -> &'static InProcess {
    hosted(engine_of(&by_ring("pd-pair", ring, [long, UNREAD], rule)))
}

/// The labels of the profiles that decided a pair's two sides.
type Labels = (&'static str, Option<&'static str>);

/// The pair a prompt of `tokens` token ids is placed on, by its places in
/// `lists`, with the labels of the profiles that decided its two sides.
/// `ring` is lent, `headers` are stated, and the request names the profile
/// `name`, or none.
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

/// The places in `lists` of the pair a prompt of `tokens` token ids is
/// placed on, with `ring` lent and `headers` stated.
fn placed(
    engine: &'static InProcess,
    lists: &Lists,
    ring: &Walked,
    tokens: u32,
    headers: &dyn HeaderRead,
) -> (usize, usize) {
    asked(engine, lists, Some(ring), tokens, headers, None).0
}

/// A pair's decode side that names the profile that reads the ring walks
/// the ring its request's caller lends, beside a match on the request. A
/// long prompt's decode is the lent ring's owner, though that worker holds
/// two requests and the other holds none. A short prompt pairs under the
/// other binding: it is stated the same places, neither of its sides reads
/// them, and the ring is walked no more: its decode is the idle worker.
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

/// A pair's prefill side that names that profile walks the lent ring too:
/// a long prompt's prefill is the ring's owner, whatever turn the list is
/// at, and its decode is the idle worker. A short prompt's prefill takes
/// the list's turns.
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

/// A pair's binding may name that profile on both of its sides. One list
/// of places is both sides', and each side takes the first worker of its
/// own list that the ring's walk reaches.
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

/// The profile may place by the routing key's own text. Over the stock
/// catalog a pair's binding states no routing key beside a match on the
/// request, so the key is a sessions rule's, stated alike on the model's
/// bindings. A long prompt's decode is the first decode the ring's walk
/// reaches from where its key stands, and the keys spread over the decodes.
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

/// A routing key that a pair's binding states beside a match on the
/// request places the binding's ring side, under a host that keys a
/// request by the request's own binding. Here the decode side of both
/// bindings reads the ring by the key's own text. A long prompt's key is
/// the value of `x-talk`, and every other request's the value of `x-chat`.
/// A pair's decode is the first decode the ring's walk reaches from where
/// its own binding's key stands, at its first decision and where its
/// decode is decided again. A decode call that states a prompt of the
/// other binding walks from that binding's key. The keys spread over the
/// decodes.
#[test]
fn a_pairs_decode_side_walks_the_lent_ring_from_its_own_bindings_routing_key() {
    let sides = r#""prefill":"turns","decode":"ring""#;
    let mut document = by_ring("pd-pair", BY_KEY, [sides, sides], "");
    document.plans.pd_pair.decode = DecodePick::AfterPrefill;
    document.view.headers.push("x-chat".to_owned());
    for (binding, header) in document.bindings.iter_mut().zip(["x-talk", "x-chat"]) {
        let block = format!(r#"{{"sources":[{{"header":"{header}"}}]}}"#);
        let block = serde_json::from_str(&block).expect("a routing key");
        binding.routing_key = Some(block);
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
        // The prompt each call states, and the key each call reads.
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

/// A request may name the profile that reads the ring, under a binding
/// that says `override: allowed`: the document held for the name writes
/// the profile on that binding's two sides, and it stands beside the
/// match. A long prompt that names `ring` is placed by the ring on both
/// sides, by its heads or from where its key stands. Over a lent ring each
/// side takes the first worker of its own list that the walk reaches,
/// though those two hold a request each. With no ring lent each side's
/// stage places by its own ring, and one request keeps one pair. A long
/// prompt that names no profile is placed by the binding's own sides, and
/// walks no ring.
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
        // A key keeps its pin under either profile: this request states none.
        let (places, labels) = asked(engine, &lists, Some(&ring), 1024, &(), None);
        assert_eq!(labels, ("turns", Some("idle")), "{form}: no name");
        assert_eq!(places.1, 0, "{form}: the idle decode");
        assert_eq!(walks(&ring), walked, "{form}: no name walks no ring");
        // With no ring lent each side's stage places by its own ring: a key
        // that holds no pin yet.
        let other = [("x-talk", "t-2")];
        let own = asked(engine, &lists, None, 1024, &other, Some("ring"));
        assert_eq!(own.1, ringed, "{form}: the stage's own ring");
        let again = asked(engine, &lists, None, 1024, &other, Some("ring"));
        assert_eq!(again, own, "{form}: one request, one pair");
        assert_eq!(walks(&ring), walked, "{form}: the lent ring stays unwalked");
    }
}

/// A prompt the first binding of [`by_ring`] takes, and one it leaves to
/// the second.
const LONG: &[u32] = &[7; 1024];
const SHORT: &[u32] = &[7; 64];

/// Beside another binding's canary a binding that names none reads the
/// ring on its decode side: the rule is the binding's own. The short
/// prompts' canary takes every pair of its binding and decides its decode
/// by `turns`. Such a pair, decided again by a call that states a long
/// prompt, runs the long prompts' own decode profile: it walks the lent
/// ring and takes the ring's owner, though that worker holds two requests,
/// as the later decode of a pair no canary took does. The placement keeps
/// the label of its first decision.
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
    // The first call's prompt and the decode label it writes: the canary's
    // for a short prompt, the ring's for a long one.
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

/// A pair's two sides may name two profiles that read the ring by one
/// rule, beside a match on the request. Here the prefill side is `ring`'s
/// and the decode side is `zone`'s, the same profile under another name.
/// One list of places is both sides', whichever profile states it, and
/// each side takes the first worker of its own list that the ring's walk
/// reaches, though those two hold a request each. A short prompt's pair
/// reads none of the places.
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

/// Two pair bindings of one model read the lent ring by two rules, each
/// pair by its own binding's decode profile. A long prompt's decode side
/// is `ring`'s, which cuts a prompt at 256 tokens, and every other pair's
/// is `zone`'s, which cuts at 16. The lent ring places a head at its
/// length in tokens, and its walk reaches the first decode from the place
/// of a head of sixteen tokens and the second from every other place. So
/// a prompt of 300 tokens pairs with the first decode, stated its head of
/// sixteen, and one of 1,024 tokens with the second, stated its head of
/// 256. Each answer holds whichever of the two was asked last, for eight
/// prompts of each length that hold other tokens each: lent no ring, a
/// decode stage would spread them by its own.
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
    // Eight prompts of each length, of other tokens each: on the lent ring
    // a head stands at its length, whatever it holds. A decode stage's own
    // ring would spread them.
    for turn in 0..8 {
        let from = turn * 2_000;
        let short = placed(from, 300);
        assert_eq!(short, (0, Some("zone")), "turn {turn}: a head of sixteen");
        let long = placed(from, 1024);
        assert_eq!(long, (1, Some("ring")), "turn {turn}: a head of 256");
    }
    assert_eq!(engine.faults(), 0, "no fault");
}

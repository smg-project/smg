//! The cases of two profiles that read a hash ring in a document one of
//! whose bindings matches by a fact of the request. What makes a request
//! states its places on the ring its caller lends by what is asked of its
//! model alone. Two models may read the ring by two rules: each is stated
//! its own. One model's requests are stated one list of places, and every
//! profile that decides or asks one of them reads it by the same rule: a
//! second binding's profile, a canary's, a shadow's, and one a request
//! names.

use super::{
    super::{
        lent_ring_shadows::Walked,
        overriding::{naming, went},
    },
    rings::{owned_by, walks},
    *,
};

/// The header a canary of these documents reads.
const BY_HEADER: &str = "x-canary";

/// A document of three profiles under `bindings`. `ring` places by a
/// prompt's heads cut at 256 tokens, among the healthy workers. `zone`
/// places by heads cut at `depth` tokens, among every worker: at 256 it is
/// a second profile of `ring`'s rule. `idle` takes the worker with the
/// fewest requests.
fn two_rings(depth: u32, bindings: &str) -> PolicySpec {
    let text = format!(
        r#"{{"apiVersion":"smg.policy/v1","generation":1,
            "view":{{"headers":["{BY_HEADER}"]}},
            "profiles":{{
              "idle":{{"filter":["healthy"],"score":["least-requests"],"pick":"best"}},
              "ring":{{"filter":["healthy"],
                      "score":[{{"consistent-hash":{{"prefix_tokens":256}}}}],
                      "pick":"best"}},
              "zone":{{"score":[{{"consistent-hash":{{"prefix_tokens":{depth}}}}}],
                      "pick":"best"}}}},
            "bindings":[{bindings}]}}"#
    );
    serde_json::from_str(&text).expect("a well-formed document")
}

/// The bindings of one model's requests: prompts of 512 tokens or more are
/// the first binding's, stated by `long`, and every other request is the
/// second's, decided by `rest`.
fn by_size(long: &str, rest: &str) -> String {
    format!(
        r#"{{"match":{{"model":"*","prompt_tokens":{{"min":512}}}},{long}}},
           {{"match":{{"model":"*"}},"profile":"{rest}"}}"#
    )
}

/// What a request of `model` with a prompt of `tokens` token ids and
/// `headers` asks, with `ring` lent, over `members`.
fn asking<'a>(
    model: &'a str,
    ids: &'a [u32],
    headers: &'a dyn HeaderRead,
    ring: &'a Walked,
    members: &'a PublishedList,
) -> PlaceRequest<'a> {
    PlaceRequest {
        prompt: Prompt {
            tokens: Some(ids),
            ..Prompt::NONE
        },
        headers,
        ring: Some(ring),
        ..PlaceRequest::of(model, WorkerLists::Single(members.lent()))
    }
}

/// Two models read the lent ring by two rules, each by its own. The model
/// `short` is bound to the profile that cuts a prompt at 16 tokens, and
/// every other model's prompts of 64 tokens or more to the one that cuts
/// at 256. The lent ring places a head at its length in tokens, and its
/// walk reaches the first worker from the place of a head of sixteen
/// tokens and the second from every other place. So a prompt of 300
/// tokens goes to the first worker for the model `short`, whose request
/// is stated its head of sixteen, and to the second for another model,
/// whose head is cut at 256. Each answer holds whichever model asked
/// last.
#[test]
fn two_models_each_read_the_lent_ring_by_the_rule_of_their_own_profile() {
    let bindings = r#"{"match":{"model":"short"},"profile":"zone"},
           {"match":{"model":"*","prompt_tokens":{"min":64}},"profile":"ring"},
           {"match":{"model":"*"},"profile":"idle"}"#;
    let engine = hosted(engine_of(&two_rings(16, bindings)));
    let list = pool(2);
    let members = PublishedList::new(Arc::clone(&list));
    let ring = ByDepth {
        shallowest: list[0].url().to_owned(),
        deeper: list[1].url().to_owned(),
    };
    let ids: Vec<u32> = (0..300).collect();
    let placed = |model: &'static str| {
        let request = PlaceRequest {
            prompt: Prompt {
                tokens: Some(&ids),
                ..Prompt::NONE
            },
            ring: Some(&ring),
            ..PlaceRequest::of(model, WorkerLists::Single(members.lent()))
        };
        went(&list, engine.place(&request))
    };
    for turn in 0..3 {
        let short = placed("short");
        assert_eq!(short, (0, "zone"), "turn {turn}: a head of sixteen");
        let other = placed(MODEL);
        assert_eq!(other, (1, "ring"), "turn {turn}: a head of 256");
    }
    assert_eq!(engine.faults(), 0, "no fault");
}

/// Two profiles of one rule decide one model's requests by the same
/// places. Long prompts are `ring`'s and every other request is `zone`'s,
/// which cuts a prompt at the same 256 tokens. Each walks the lent ring to
/// its one owner, though that worker holds two requests and the other
/// holds none: the place a request states is right whichever of the two
/// decides it.
#[test]
fn two_profiles_of_one_rule_place_one_models_requests_on_the_lent_rings_owner() {
    let bindings = by_size(r#""profile":"ring""#, "zone");
    let engine = hosted(engine_of(&two_rings(256, &bindings)));
    let list = pool(2);
    let members = PublishedList::new(Arc::clone(&list));
    let ring = owned_by(&list[0]);
    list[0].increment_load();
    list[0].increment_load();
    let none: [(&str, &str); 0] = [];
    let mut walked = 0;
    for (tokens, by) in [(1024, "ring"), (300, "zone"), (1024, "ring")] {
        let ids: Vec<u32> = (0..tokens).collect();
        let request = asking(MODEL, &ids, &none, &ring, &members);
        assert_eq!(went(&list, engine.place(&request)), (0, by), "{tokens}");
        assert!(walks(&ring) > walked, "{by} walks the lent ring");
        walked = walks(&ring);
    }
    assert_eq!(engine.faults(), 0, "no fault");
}

/// A canary, a shadow and a profile a request names each read the places
/// their model's requests are stated, where they cut a prompt by the
/// model's rule. The long prompts' binding decides by `ring`, and `zone`
/// cuts at the same 256 tokens. As that binding's canary for the requests
/// that carry a header, `zone` decides such a request at the lent ring's
/// owner. As its shadow, `zone` agrees with every live decision. Named by
/// a request of a binding that lets it, `zone` decides that request at the
/// owner too.
#[test]
fn a_canary_a_shadow_and_a_named_profile_of_the_models_rule_read_its_places() {
    let list = pool(2);
    let members = PublishedList::new(Arc::clone(&list));
    let ring = owned_by(&list[0]);
    list[0].increment_load();
    list[0].increment_load();
    let ids: Vec<u32> = (0..1024).collect();
    let none: [(&str, &str); 0] = [];
    let carried = [(BY_HEADER, "1")];
    // The canary's requests, and the binding's own.
    let canary = format!(
        r#""profile":"ring","canary":{{"profile":"zone",
            "header":{{"name":"{BY_HEADER}","values":["1"]}}}}"#
    );
    let engine = hosted(engine_of(&two_rings(256, &by_size(&canary, "idle"))));
    let taken = asking(MODEL, &ids, &carried, &ring, &members);
    assert_eq!(went(&list, engine.place(&taken)), (0, "zone"));
    let left = asking(MODEL, &ids, &none, &ring, &members);
    assert_eq!(went(&list, engine.place(&left)), (0, "ring"));
    assert_eq!(engine.faults(), 0, "no fault under a canary");
    // The shadow agrees with the live profile: one place, one owner.
    let shadow = r#""profile":"ring","shadow":"zone""#;
    let engine = hosted(engine_of(&two_rings(256, &by_size(shadow, "idle"))));
    let asked = asking(MODEL, &ids, &none, &ring, &members);
    assert_eq!(went(&list, engine.place(&asked)), (0, "ring"));
    // Agreed, another target, another outcome, skipped.
    assert_eq!(engine.shadow_kinds(0), [1, 0, 0, 0]);
    assert_eq!(engine.faults(), 0, "no fault under a shadow");
    // The profile a request names.
    let named = r#""profile":"ring","override":"allowed""#;
    let engine = hosted(naming(&two_rings(256, &by_size(named, "idle"))));
    let asked = asking(MODEL, &ids, &none, &ring, &members);
    let walked = walks(&ring);
    assert_eq!(
        went(&list, engine.place_overriding(&asked, b"zone")),
        (0, "zone")
    );
    assert!(
        walks(&ring) > walked,
        "the named profile walks the lent ring"
    );
    assert_eq!(engine.faults(), 0, "no fault under a name");
}

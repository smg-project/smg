//! The cases of two profiles that read a hash ring in a document one of
//! whose bindings matches by a fact of the request. Two models may read
//! the ring by two rules: each is stated its own. One model's requests may
//! reach two such profiles too: a second binding's, a canary's, a shadow's,
//! and one a request names. Where they read the ring by one rule, every
//! request of the model is stated one list of places. Where two bindings
//! read it by two rules, what makes a request asks the request's own
//! binding, and states the places of the profile that decides it. A
//! profile a request names is stated its own places, under the document
//! held for its name. A shadow of another rule than its live profile's is
//! lent no ring, and places on its own. A canary reads by its binding's
//! rule: the validator holds it to that.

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

/// One model's two bindings read the lent ring by two rules, each request
/// by its own binding's. Long prompts are `ring`'s, which cuts a prompt at
/// 256 tokens, and every other request is `zone`'s, which cuts at 16. The
/// lent ring places a head at its length in tokens, and its walk reaches
/// the first worker from the place of a head of sixteen tokens and the
/// second from every other place. So a prompt of 300 tokens goes to the
/// first worker, stated its head of sixteen, and one of 1,024 tokens to
/// the second, stated its head of 256. Each answer holds whichever of the
/// two was asked last.
#[test]
fn one_models_two_bindings_each_read_the_lent_ring_by_their_own_rule() {
    let bindings = by_size(r#""profile":"ring""#, "zone");
    let engine = hosted(engine_of(&two_rings(16, &bindings)));
    let list = pool(2);
    let members = PublishedList::new(Arc::clone(&list));
    let ring = ByDepth {
        shallowest: list[0].url().to_owned(),
        deeper: list[1].url().to_owned(),
    };
    let placed = |tokens: u32| {
        let ids: Vec<u32> = (0..tokens).collect();
        let request = PlaceRequest {
            prompt: Prompt {
                tokens: Some(&ids),
                ..Prompt::NONE
            },
            ring: Some(&ring),
            ..PlaceRequest::of(MODEL, WorkerLists::Single(members.lent()))
        };
        went(&list, engine.place(&request))
    };
    for turn in 0..3 {
        assert_eq!(placed(300), (0, "zone"), "turn {turn}: a head of sixteen");
        assert_eq!(placed(1024), (1, "ring"), "turn {turn}: a head of 256");
    }
    assert_eq!(engine.faults(), 0, "no fault");
}

/// One model's two bindings read the lent ring by two rules where a
/// request's estimated uncached tokens choose between them. Requests of
/// 512 uncached tokens or more are `ring`'s, which cuts a prompt at 256
/// tokens, and every other request is `zone`'s, which cuts at 16. The
/// estimate is the call's one, taken where the request's own binding is
/// found ahead of its making: the request is stated the head of the
/// profile that decides it. A prompt of 1,024 tokens that no worker holds
/// goes to the second worker, stated its head of 256. Once a worker's
/// events store it, the same prompt is `zone`'s: it is stated its head of
/// sixteen and goes to the first.
#[test]
fn two_bindings_the_estimate_chooses_between_each_read_the_lent_ring_by_their_own_rule() {
    let bindings = r#"{"match":{"model":"*","uncached_tokens":{"min":512}},"profile":"ring"},
           {"match":{"model":"*"},"profile":"zone"}"#;
    let catalog = StageRegistry::builtin()
        .lending_rings()
        .asking_by_placing_calls();
    let applied = AppliedSpec::validate_in(&two_rings(16, bindings), &catalog, &[]);
    let engine = InProcess::new(applied.expect("the document validates"));
    let index = Arc::new(ChainIndex::new());
    let host = Hands(Arc::clone(&index));
    engine.affinity.set_indexes(Arc::new(host));
    let engine = hosted(engine);
    let list = pool(2);
    let members = PublishedList::new(Arc::clone(&list));
    let ring = ByDepth {
        shallowest: list[0].url().to_owned(),
        deeper: list[1].url().to_owned(),
    };
    let ids: Vec<u32> = (0..1_024).collect();
    let placed = || {
        let request = PlaceRequest {
            prompt: Prompt {
                tokens: Some(&ids),
                ..Prompt::NONE
            },
            ring: Some(&ring),
            ..PlaceRequest::of(MODEL, WorkerLists::Single(members.lent()))
        };
        went(&list, engine.place(&request))
    };
    // No worker holds a block: the prompt is uncached whole.
    assert_eq!(placed(), (1, "ring"), "a head of 256");
    // A worker's events store the prompt: it reads as held.
    prompt_entry::stores(engine, &index, list[1].as_ref(), &ids);
    assert_eq!(placed(), (0, "zone"), "a head of sixteen");
    assert_eq!(engine.faults(), 0, "no fault");
}

/// A profile a request names reads the lent ring by its own rule, beside a
/// binding's own profile of another. The long prompts' binding decides by
/// `ring`, which cuts a prompt at 256 tokens, and lets a request name its
/// profile. A long prompt that names `zone`, which cuts at 16, is decided
/// under the document held for that name: it is stated its head of sixteen
/// and goes to the first worker. One that names none is stated its head of
/// 256 and goes to the second.
#[test]
fn a_named_profile_of_another_rule_reads_the_lent_ring_by_its_own() {
    let named = r#""profile":"ring","override":"allowed""#;
    let engine = hosted(naming(&two_rings(16, &by_size(named, "idle"))));
    let list = pool(2);
    let members = PublishedList::new(Arc::clone(&list));
    let ring = ByDepth {
        shallowest: list[0].url().to_owned(),
        deeper: list[1].url().to_owned(),
    };
    let ids: Vec<u32> = (0..1024).collect();
    let request = PlaceRequest {
        prompt: Prompt {
            tokens: Some(&ids),
            ..Prompt::NONE
        },
        ring: Some(&ring),
        ..PlaceRequest::of(MODEL, WorkerLists::Single(members.lent()))
    };
    for turn in 0..3 {
        let by_name = went(&list, engine.place_overriding(&request, b"zone"));
        assert_eq!(by_name, (0, "zone"), "turn {turn}: a head of sixteen");
        let own = went(&list, engine.place(&request));
        assert_eq!(own, (1, "ring"), "turn {turn}: a head of 256");
    }
    assert_eq!(engine.faults(), 0, "no fault");
}

/// A ring that places a head of token ids at its length in tokens and
/// stands in its list's order: a walk from a place reaches the workers in
/// that order, around. It counts its walks.
#[derive(Debug)]
struct ByLength(Lent, AtomicU32);

impl LentRing for ByLength {
    fn position(&self, key: &str) -> u64 {
        panic!("the ring was asked where {key} stands");
    }

    fn head_position(&self, head: Head<'_>) -> Option<u64> {
        match head {
            Head::Tokens(ids) => Some(ids.len() as u64),
            Head::Text(_) => None,
        }
    }

    fn walk(&self, position: u64, take: &mut dyn FnMut(&str) -> bool) {
        self.1.fetch_add(1, atomic::Ordering::Relaxed);
        self.0.walk(position, take);
    }
}

/// A decision made again in one call states its request's own binding's
/// places again. Short prompts are `zone`'s, which cuts a prompt at 16
/// tokens. Here it keeps no health filter, and passes over the workers its
/// call has tried. The lent ring stands in the list's order over nine
/// workers and places a head at its length: a head of sixteen stands at
/// the eighth worker, and one of 256 at the fifth. The four workers the
/// ring reaches first from the eighth are not ready. The first decision
/// names those four. The call can send to none of them, gives the decision
/// up and asks again. The request is made anew and is stated its head of
/// sixteen again: the second decision's walk ends on the fifth worker from
/// there, the third of the list. A request stated the places of the
/// model's first profile would walk from the fifth worker, which is ready,
/// and stop there.
#[test]
fn a_decision_made_again_in_one_call_states_its_own_bindings_place_again() {
    let bindings = by_size(r#""profile":"ring""#, "zone");
    let mut document = two_rings(16, &bindings);
    let zone = document.profiles.get_mut("zone");
    let zone = zone.expect("the short prompts' profile");
    zone.filter.push(FilterSpec::Name("not-tried".to_owned()));
    let engine = hosted(engine_of(&document));
    let list = pool(9);
    let members = PublishedList::new(Arc::clone(&list));
    let addresses = list.iter().map(|worker| worker.url().to_owned());
    let ring = ByLength(Lent(addresses.collect()), AtomicU32::new(0));
    // The ring stands in the list's order: a head of sixteen stands at the
    // eighth worker, and a head of 256 at the fifth.
    let (from, other) = (16 % 9, 256 % 9);
    assert_eq!((from, other), (7, 4));
    for behind in 0..4 {
        list[(from + behind) % 9].set_status(WorkerStatus::NotReady);
    }
    let ids: Vec<u32> = (0..300).collect();
    let request = PlaceRequest {
        prompt: Prompt {
            tokens: Some(&ids),
            ..Prompt::NONE
        },
        ring: Some(&ring),
        ..PlaceRequest::of(MODEL, WorkerLists::Single(members.lent()))
    };
    let placed = went(&list, engine.place(&request));
    assert_eq!(placed, (2, "zone"), "the fifth from a head of sixteen");
    let walks = ring.1.load(atomic::Ordering::Relaxed);
    assert_eq!(
        walks, 2,
        "each ask walked the ring from the head of sixteen"
    );
    assert_eq!(engine.faults(), 0, "no fault");
}

/// A shadow of another rule than its live profile's reads none of the
/// places its request states. The long prompts' binding decides by `ring`
/// and names `zone` as its shadow. Where `zone` cuts a prompt at the live
/// profile's 256 tokens, it walks the lent ring too, from the same place,
/// and agrees. Where it cuts at 16, the place its request states is not
/// its own: it is lent no ring, places on its own ring, and is counted
/// once under its binding. The lent ring is then walked for the live
/// decision alone.
#[test]
fn a_shadow_of_another_rule_is_lent_no_ring_beside_a_request_match() {
    let list = pool(2);
    let members = PublishedList::new(Arc::clone(&list));
    let ids: Vec<u32> = (0..1024).collect();
    let none: [(&str, &str); 0] = [];
    let shadowed = r#""profile":"ring","shadow":"zone""#;
    // How often one long prompt has the lent ring walked under a shadow
    // that cuts at `depth`, and what the shadow said of it.
    let asked = |depth: u32| {
        let engine = hosted(engine_of(&two_rings(depth, &by_size(shadowed, "idle"))));
        let ring = owned_by(&list[0]);
        let request = asking(MODEL, &ids, &none, &ring, &members);
        assert_eq!(went(&list, engine.place(&request)), (0, "ring"), "{depth}");
        assert_eq!(engine.faults(), 0, "{depth}: no fault");
        (walks(&ring), engine.shadow_kinds(0))
    };
    // Agreed, another target, another outcome, skipped.
    let (walked, said) = asked(256);
    assert_eq!((walked, said), (2, [1, 0, 0, 0]), "the live rule's shadow");
    let (walked, said) = asked(16);
    assert_eq!(walked, 1, "a shadow of another rule walks no lent ring");
    assert_eq!(said[0] + said[1], 1, "it decides on its own ring: {said:?}");
    assert_eq!((said[2], said[3]), (0, 0), "{said:?}");
}

/// A request no binding takes is declined under the binding's name beside
/// two bindings of two rules, as under any document. Long prompts are
/// `ring`'s and prompts of 99 tokens or fewer are `zone`'s: one of 300
/// tokens is no binding's. Its making finds no binding to ask, and the
/// lent ring is walked for none of it. The two bindings' own requests are
/// placed on the lent ring's owner, each by its profile.
#[test]
fn a_request_no_binding_takes_is_declined_beside_two_bindings_of_two_rules() {
    let bindings = r#"{"match":{"model":"*","prompt_tokens":{"min":512}},"profile":"ring"},
           {"match":{"model":"*","prompt_tokens":{"max":99}},"profile":"zone"}"#;
    let engine = hosted(engine_of(&two_rings(16, bindings)));
    let list = pool(2);
    let members = PublishedList::new(Arc::clone(&list));
    let ring = owned_by(&list[0]);
    let none: [(&str, &str); 0] = [];
    let ids: Vec<u32> = (0..300).collect();
    let untaken = asking(MODEL, &ids, &none, &ring, &members);
    let refused = engine.place(&untaken).err();
    let Some(Unplaced::Shed {
        reason, emptied_by, ..
    }) = refused
    else {
        panic!("a shed: {refused:?}");
    };
    assert_eq!((reason, emptied_by), (ShedReason::PolicyDeclined, BINDING));
    assert_eq!(walks(&ring), 0, "no profile walks the lent ring");
    for (tokens, by) in [(1024, "ring"), (64, "zone")] {
        let ids: Vec<u32> = (0..tokens).collect();
        let request = asking(MODEL, &ids, &none, &ring, &members);
        assert_eq!(went(&list, engine.place(&request)), (0, by), "{tokens}");
    }
    assert_eq!(engine.faults(), 0, "no fault");
}

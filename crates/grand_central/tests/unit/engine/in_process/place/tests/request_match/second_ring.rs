//! Models can use different ring rules. With one rule per model, its profiles share one
//! set of positions per request. With two rules, the matched binding selects the positions.
//! An allowed override gets its own positions from the spec held for the named profile.
//! When a spec matches on request facts, validation rejects a canary with a different ring
//! rule. A shadow whose rule differs from the live ring's gets no lent ring and uses its own.
//! See `InProcess::shadow_kinds` for counter order.

use super::{
    super::{
        lent_ring_shadows::Walked,
        overriding::{naming, went},
    },
    rings::{owned_by, walks},
    *,
};

const BY_HEADER: &str = "x-canary";

/// At a depth of 256 tokens, `zone` and `ring` share a ring rule despite different filters.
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

fn by_size(long: &str, rest: &str) -> String {
    format!(
        r#"{{"match":{{"model":"*","prompt_tokens":{{"min":512}}}},{long}}},
           {{"match":{{"model":"*"}},"profile":"{rest}"}}"#
    )
}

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

/// Alternating models checks that the previous model's head length cannot affect the next walk.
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
    let shadow = r#""profile":"ring","shadow":"zone""#;
    let engine = hosted(engine_of(&two_rings(256, &by_size(shadow, "idle"))));
    let asked = asking(MODEL, &ids, &none, &ring, &members);
    assert_eq!(went(&list, engine.place(&asked)), (0, "ring"));
    assert_eq!(engine.shadow_kinds(0), [1, 0, 0, 0]);
    assert_eq!(engine.faults(), 0, "no fault under a shadow");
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

/// The call estimates uncached tokens before building the request with the chosen profile's head.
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
    assert_eq!(placed(), (1, "ring"), "a head of 256");
    prompt_entry::stores(engine, &index, list[1].as_ref(), &ids);
    assert_eq!(placed(), (0, "zone"), "a head of sixteen");
    assert_eq!(engine.faults(), 0, "no fault");
}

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

/// The head length in tokens sets the starting position. Walks wrap in list order.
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

/// Without `healthy`, four unready targets force a retry. `not-tried` then skips them.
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
    // The wrong 256-token head would start on a ready worker at index 4.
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

#[test]
fn a_shadow_of_another_rule_is_lent_no_ring_beside_a_request_match() {
    let list = pool(2);
    let members = PublishedList::new(Arc::clone(&list));
    let ids: Vec<u32> = (0..1024).collect();
    let none: [(&str, &str); 0] = [];
    let shadowed = r#""profile":"ring","shadow":"zone""#;
    let asked = |depth: u32| {
        let engine = hosted(engine_of(&two_rings(depth, &by_size(shadowed, "idle"))));
        let ring = owned_by(&list[0]);
        let request = asking(MODEL, &ids, &none, &ring, &members);
        assert_eq!(went(&list, engine.place(&request)), (0, "ring"), "{depth}");
        assert_eq!(engine.faults(), 0, "{depth}: no fault");
        (walks(&ring), engine.shadow_kinds(0))
    };
    let (walked, said) = asked(256);
    assert_eq!((walked, said), (2, [1, 0, 0, 0]), "the live rule's shadow");
    let (walked, said) = asked(16);
    assert_eq!(walked, 1, "a shadow of another rule walks no lent ring");
    assert_eq!(said[0] + said[1], 1, "it decides on its own ring: {said:?}");
    assert_eq!((said[2], said[3]), (0, 0), "{said:?}");
}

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

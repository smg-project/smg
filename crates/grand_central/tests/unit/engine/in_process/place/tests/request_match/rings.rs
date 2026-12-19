//! When the model's first binding matches on request facts and one live ring rule applies,
//! the first ring profile sets that rule for the model. Non-ring profiles ignore the positions.
//! For a ring keyed by text, a host that keys by binding uses the matched binding's key.
//! A ring shadow of `idle` gets its own head or key positions during its run.
//! Beside a head ring, a key ring is a second rule: each request gets its own binding's positions.
//! See `second_ring` for other multi-rule cases and `InProcess::shadow_kinds` for counter order.

use super::{
    super::lent_ring_shadows::Walked,
    sessions::{keyed_by_binding, Host},
    *,
};
use crate::engine::{
    framework::DRAW_BOUND, in_process::request::shown, records::RECORDS_WRITTEN, LiftedVeto,
};

/// A lent ring whose one owner is `owner`, with a count of its walks.
pub(super) fn owned_by(owner: &Arc<dyn Worker>) -> Walked {
    Walked(Lent(vec![owner.url().to_owned()]), AtomicU32::new(0))
}

pub(super) fn walks(ring: &Walked) -> u32 {
    ring.1.load(atomic::Ordering::Relaxed)
}

fn by_ring(long: &str) -> &'static InProcess {
    let text = format!(
        r#"{{"apiVersion":"smg.policy/v1","generation":1,
            "profiles":{{
              "idle":{{"filter":["healthy"],"score":["least-requests"],"pick":"best"}},
              "ring":{{"filter":["healthy"],
                      "score":[{{"consistent-hash":{{"prefix_tokens":256}}}}],
                      "pick":"best"}}}},
            "bindings":[
              {{"match":{{"model":"*","prompt_tokens":{{"min":512}}}},{long}}},
              {{"match":{{"model":"*"}},"profile":"idle"}}]}}"#
    );
    let document: PolicySpec = serde_json::from_str(&text).expect("a well-formed document");
    hosted(engine_of(&document))
}

fn placed_on(
    engine: &'static InProcess,
    list: &Arc<[Arc<dyn Worker>]>,
    ring: &Walked,
    tokens: u32,
) -> Option<usize> {
    let members = PublishedList::new(Arc::clone(list));
    let ids: Vec<u32> = (0..tokens).collect();
    let request = PlaceRequest {
        prompt: Prompt {
            tokens: Some(&ids),
            ..Prompt::NONE
        },
        ring: Some(ring),
        ..PlaceRequest::of(MODEL, WorkerLists::Single(members.lent()))
    };
    let placement = engine.place(&request).expect("a placement");
    list.iter()
        .position(|worker| Arc::ptr_eq(worker, &placement.worker))
}

#[test]
fn a_matched_models_ring_profile_walks_the_ring_its_caller_lends() {
    let engine = by_ring(r#""profile":"ring""#);
    let list = pool(2);
    let ring = owned_by(&list[0]);
    list[0].increment_load();
    list[0].increment_load();
    assert_eq!(placed_on(engine, &list, &ring, 1024), Some(0));
    let walked = walks(&ring);
    assert!(walked > 0, "the long prompt's profile walks the lent ring");
    assert_eq!(placed_on(engine, &list, &ring, 64), Some(1));
    assert_eq!(walks(&ring), walked, "a short prompt walks none");
}

#[test]
fn a_shadow_that_reads_the_ring_is_lent_it_beside_a_request_match() {
    let engine = by_ring(r#""profile":"idle","shadow":"ring""#);
    let list = pool(2);
    let ring = owned_by(&list[0]);
    list[0].increment_load();
    list[0].increment_load();
    assert_eq!(placed_on(engine, &list, &ring, 1024), Some(1));
    let walked = walks(&ring);
    assert!(walked > 0, "the shadow walks the lent ring");
    assert_eq!(engine.shadow_kinds(0), [0, 1, 0, 0]);
    assert_eq!(placed_on(engine, &list, &ring, 64), Some(1));
    assert_eq!(walks(&ring), walked, "a short prompt asks no shadow's ring");
    assert_eq!(engine.shadow_kinds(0), [0, 1, 0, 0]);
    assert_eq!(engine.shadow_kinds(1), [0; 4]);
}

#[test]
fn a_ring_profile_and_a_holders_profile_decide_one_models_requests() {
    use crate::engine::in_process::single::tests::keyed_by_block;

    let mut document = PolicySpec::preset("cache_aware").expect("a built-in preset");
    document.generation = 1;
    let mut document = keyed_by_block(document);
    let ring = PolicySpec::preset("prefix_hash").expect("a built-in preset");
    let ring = ring.profiles.into_values().next();
    document
        .profiles
        .insert("ring".to_owned(), ring.expect("the preset's profile"));
    let rest = document.bindings[0].clone();
    let Some(ProfileNames::One(held)) = rest.profile.clone() else {
        panic!("expected one profile");
    };
    document.bindings[0].matcher.prompt_tokens = serde_json::from_str(r#"{"min":128}"#).ok();
    assert!(document.bindings[0].matcher.prompt_tokens.is_some());
    document.bindings.push(rest);
    document.bindings[1].profile = Some("ring".into());
    let engine = hosted(engine_of(&document));

    let list = pool(4);
    let members = PublishedList::new(Arc::clone(&list));
    let lent = owned_by(&list[3]);
    let place = |tokens: &[u32]| {
        let request = PlaceRequest {
            prompt: Prompt {
                tokens: Some(tokens),
                ..Prompt::NONE
            },
            ring: Some(&lent),
            ..PlaceRequest::of(MODEL, WorkerLists::Single(members.lent()))
        };
        let placed = engine.place(&request).expect("a placement");
        (placed.profile, placed.id(), placed.overlap.blocks)
    };
    let long: Vec<u32> = (0..256).collect();
    let (profile, holder, first) = place(&long);
    assert_eq!((profile, first), (held.as_str(), 0));
    let (_, again, blocks) = place(&long);
    assert_eq!(again, holder);
    assert_ne!(blocks, 0);
    assert_eq!(walks(&lent), 0, "a request the holders' profile decides");
    let (profile, id, _) = place(&long[..64]);
    assert_eq!((profile, id), ("ring", worker_id(list[3].as_ref())));
    assert_ne!(walks(&lent), 0, "the ring's profile walks the lent ring");
}

fn by_key_ring(rest: &str) -> PolicySpec {
    let text = format!(
        r#"{{"apiVersion":"smg.policy/v1","generation":1,"explain":{{"sample":1}},
            "view":{{"headers":["x-talk","x-chat"]}},
            "profiles":{{
              "idle":{{"filter":["healthy"],"score":["least-requests"],"pick":"best"}},
              "ring":{{"filter":["healthy"],"score":["consistent-hash"],"pick":"best"}},
              "turns":{{"filter":["healthy"],"pick":"round-robin"}}}},
            "sessions":{{
              "talk":{{"sticky_header":"x-talk"}},
              "chat":{{"sticky_header":"x-chat"}}}},
            "bindings":[
              {{"match":{{"model":"*","prompt_tokens":{{"min":8}}}},"profile":"ring",
                "sessions":"talk"}},
              {{"match":{{"model":"*"}},"profile":"{rest}","sessions":"chat"}}]}}"#
    );
    serde_json::from_str(&text).expect("a well-formed document")
}

/// The long prompt's key must have the same owner as it would under the ring binding alone.
#[test]
fn a_ring_by_the_routing_key_places_by_the_key_of_the_binding_that_takes_the_request() {
    let stock = StageRegistry::builtin;
    let host = Host::of(keyed_by_binding(&by_key_ring("turns"), stock()));
    let mut alone = by_key_ring("turns");
    alone.bindings.truncate(1);
    alone.bindings[0].matcher.prompt_tokens = None;
    let alone = Host::of(keyed_by_binding(&alone, stock()));
    let mut homes = BTreeSet::new();
    for key in ["t-1", "t-2", "t-3", "t-4", "t-5", "t-6", "t-7", "t-8"] {
        let talk = [("x-talk", key), ("x-chat", "c-9")];
        let first = host.sent(8, &talk);
        assert_eq!((first.1.as_deref(), first.2), (Some(key), Some(0)));
        for again in host.four(8, &talk) {
            assert_eq!(again, first, "{key}");
        }
        assert_eq!(
            alone.sent(8, &talk).0,
            first.0,
            "{key}: as under one binding"
        );
        homes.insert(first.0);
    }
    assert!(homes.len() > 1, "eight keys on one worker: {homes:?}");
    for (_, key, at) in host.four(8, &[("x-chat", "c-1")]) {
        assert_eq!((key, at), (None, Some(0)));
    }
    let short = host.four(7, &[("x-talk", "t-1"), ("x-chat", "c-1")]);
    for (_, key, at) in short {
        assert_eq!((key.as_deref(), at), (Some("c-1"), Some(1)));
    }
}

/// Records position lookups separately from walks.
#[derive(Debug)]
struct Told(Lent, Mutex<Vec<String>>, AtomicU32);

impl LentRing for Told {
    fn position(&self, key: &str) -> u64 {
        self.1.lock().push(key.to_owned());
        self.0.position(key)
    }

    fn head_position(&self, head: Head<'_>) -> Option<u64> {
        self.1.lock().push("a head".to_owned());
        self.0.head_position(head)
    }

    fn walk(&self, position: u64, take: &mut dyn FnMut(&str) -> bool) {
        self.2.fetch_add(1, atomic::Ordering::Relaxed);
        self.0.walk(position, take);
    }
}

#[test]
fn a_ring_by_the_routing_key_walks_the_lent_ring_from_its_own_keys_place() {
    let engine = keyed_by_binding(&by_key_ring("idle"), StageRegistry::builtin());
    let list = pool(2);
    let members = PublishedList::new(Arc::clone(&list));
    let owner = vec![list[0].url().to_owned()];
    let ring = Told(Lent(owner), Mutex::default(), AtomicU32::new(0));
    list[0].increment_load();
    list[0].increment_load();
    let placed = |tokens: usize| {
        let ids = [7; 8];
        let headers = [("x-talk", "t-1"), ("x-chat", "c-9")];
        let request = PlaceRequest {
            prompt: Prompt {
                tokens: Some(&ids[..tokens]),
                ..Prompt::NONE
            },
            headers: &headers,
            ring: Some(&ring),
            ..PlaceRequest::of(MODEL, WorkerLists::Single(members.lent()))
        };
        let placement = engine.place(&request).expect("a placement");
        list.iter()
            .position(|worker| Arc::ptr_eq(worker, &placement.worker))
    };
    let walks = || ring.2.load(atomic::Ordering::Relaxed);
    assert_eq!(placed(8), Some(0), "the lent ring's owner");
    assert_eq!(*ring.1.lock(), ["t-1"], "the long binding's key alone");
    let walked = walks();
    assert!(walked > 0, "the ring's profile walks the lent ring");
    assert_eq!(placed(7), Some(1), "the idle worker");
    assert_eq!(*ring.1.lock(), ["t-1", "c-9"], "its own binding's key");
    assert_eq!(walks(), walked, "a short prompt walks none");
}

/// The short prompt lacks `x-chat`, so only its prompt head counts despite the `x-talk` header.
#[test]
fn a_ring_by_the_routing_key_and_one_by_heads_are_each_stated_their_own_place() {
    let mut document = by_key_ring("near");
    let near = r#"{"score":[{"consistent-hash":{"prefix_tokens":16}}],"pick":"best"}"#;
    let near = serde_json::from_str(near).expect("a well-formed profile");
    document.profiles.insert("near".to_owned(), near);
    let engine = keyed_by_binding(&document, StageRegistry::builtin());
    let list = pool(2);
    let members = PublishedList::new(Arc::clone(&list));
    let owner = vec![list[0].url().to_owned()];
    let ring = Told(Lent(owner), Mutex::default(), AtomicU32::new(0));
    list[0].increment_load();
    list[0].increment_load();
    let placed = |tokens: usize| {
        let ids = [7; 8];
        let headers = [("x-talk", "t-1")];
        let request = PlaceRequest {
            prompt: Prompt {
                tokens: Some(&ids[..tokens]),
                ..Prompt::NONE
            },
            headers: &headers,
            ring: Some(&ring),
            ..PlaceRequest::of(MODEL, WorkerLists::Single(members.lent()))
        };
        let placement = engine.place(&request).expect("a placement");
        list.iter()
            .position(|worker| Arc::ptr_eq(worker, &placement.worker))
    };
    let walks = || ring.2.load(atomic::Ordering::Relaxed);
    assert_eq!(placed(8), Some(0), "the lent ring's owner, by the key");
    assert_eq!(*ring.1.lock(), ["t-1"], "the long binding's key alone");
    let walked = walks();
    assert!(walked > 0, "the ring's profile walks the lent ring");
    assert_eq!(placed(7), Some(0), "the lent ring's owner, by the head");
    assert_eq!(*ring.1.lock(), ["t-1", "a head"], "its head, and no key");
    assert!(walks() > walked, "the heads' profile walks the lent ring");
}

#[test]
fn a_shadow_whose_ring_places_by_the_routing_key_is_lent_it_beside_a_request_match() {
    let mut document = by_key_ring("idle");
    document.bindings[0].profile = Some("idle".into());
    document.bindings[0].shadow = serde_json::from_str(r#""ring""#).ok();
    assert!(document.bindings[0].shadow.is_some());
    let engine = keyed_by_binding(&document, StageRegistry::builtin());
    let list = pool(2);
    let members = PublishedList::new(Arc::clone(&list));
    let owner = vec![list[0].url().to_owned()];
    let ring = Told(Lent(owner), Mutex::default(), AtomicU32::new(0));
    list[0].increment_load();
    list[0].increment_load();
    let placed = |tokens: usize| {
        let ids = [7; 8];
        let headers = [("x-talk", "t-1"), ("x-chat", "c-9")];
        let request = PlaceRequest {
            prompt: Prompt {
                tokens: Some(&ids[..tokens]),
                ..Prompt::NONE
            },
            headers: &headers,
            ring: Some(&ring),
            ..PlaceRequest::of(MODEL, WorkerLists::Single(members.lent()))
        };
        let placement = engine.place(&request).expect("a placement");
        list.iter()
            .position(|worker| Arc::ptr_eq(worker, &placement.worker))
    };
    let walks = || ring.2.load(atomic::Ordering::Relaxed);
    assert_eq!(placed(8), Some(1), "the live profile takes the idle worker");
    assert_eq!(*ring.1.lock(), ["t-1"], "the shadow's place is its key's");
    let walked = walks();
    assert!(walked > 0, "the shadow walks the lent ring");
    assert_eq!(engine.shadow_kinds(0), [0, 1, 0, 0]);
    assert_eq!(placed(7), Some(1));
    assert_eq!(*ring.1.lock(), ["t-1"], "a short prompt asks no place");
    assert_eq!(walks(), walked, "a short prompt asks no shadow's ring");
    assert_eq!(engine.shadow_kinds(0), [0, 1, 0, 0]);
    assert_eq!(engine.shadow_kinds(1), [0; 4]);
}

/// Both bindings use `x-talk` to meet the stock registry's key requirement in `sessions`.
#[test]
fn a_ring_by_the_routing_key_places_the_one_key_a_models_bindings_name_alike() {
    const BY_TALK: &str = r#"{"sticky_header":"x-talk"}"#;
    let ruled = |bindings: usize| {
        let mut document = by_key_ring("turns");
        document.bindings.truncate(bindings);
        let rule = serde_json::from_str(BY_TALK).expect("a sessions rule");
        document.sessions.insert("sticky".to_owned(), rule);
        for binding in &mut document.bindings {
            binding.sessions = Some("sticky".to_owned());
        }
        if bindings == 1 {
            document.bindings[0].matcher.prompt_tokens = None;
        }
        Host::of(hosted(engine_of(&document)))
    };
    let (host, alone) = (ruled(2), ruled(1));
    let mut homes = BTreeSet::new();
    for key in ["t-1", "t-2", "t-3", "t-4", "t-5", "t-6", "t-7", "t-8"] {
        let talk = [("x-talk", key)];
        let first = host.sent(8, &talk);
        assert_eq!((first.1.as_deref(), first.2), (Some(key), Some(0)));
        assert_eq!(
            alone.sent(8, &talk).0,
            first.0,
            "{key}: as under one binding"
        );
        for again in host.four(8, &talk) {
            assert_eq!(again, first, "{key}");
        }
        homes.insert(first.0);
    }
    assert!(homes.len() > 1, "eight keys on one worker: {homes:?}");
}

/// Header-matched pick and draw specs keep `SingleFirst::Place` and `SingleFirst::Drawn`,
/// matching headers accurately on both fast draws and overloaded fallbacks.
#[test]
fn header_matched_pick_and_draw_specs_stay_on_short_paths() {
    let pick_spec = r#"{"apiVersion":"smg.policy/v1","generation":1,
        "view":{"headers":["x-tier"]},
        "profiles":{
          "gold":{"filter":["healthy","not-overloaded","not-tried"],"pick":"passthrough"},
          "base":{"filter":["healthy","not-overloaded","not-tried"],"pick":"round-robin"}},
        "bindings":[
          {"match":{"model":"*","header":{"name":"x-tier","values":["gold"]}},"profile":"gold",
           "overload":{"shed_when_all_vetoed":true}},
          {"match":{"model":"*"},"profile":"base"}]}"#;
    let pick_doc: PolicySpec = serde_json::from_str(pick_spec).expect("valid spec");
    let pick_engine = hosted(engine_of(&pick_doc));
    assert_eq!(pick_engine.in_force().single_first, SingleFirst::Place);
    assert!(pick_engine.in_force().first_ask.picked_by_request);
    let list = pool(4);
    let members = PublishedList::new(Arc::clone(&list));
    let gold = [("x-tier", "gold")];
    let silver = [("x-tier", "silver")];
    for _ in 0..4 {
        let p = pick_engine
            .place(&PlaceRequest {
                headers: &gold,
                ..PlaceRequest::of(MODEL, WorkerLists::Single(members.lent()))
            })
            .expect("gold");
        assert_eq!(p.profile, "gold");
        assert!(Arc::ptr_eq(&p.worker, &list[0]));
    }
    let mut seen = BTreeSet::new();
    for headers in [&() as &dyn HeaderRead, &silver, &(), &silver] {
        let p = pick_engine
            .place(&PlaceRequest {
                headers,
                ..PlaceRequest::of(MODEL, WorkerLists::Single(members.lent()))
            })
            .expect("base");
        assert_eq!(p.profile, "base");
        seen.insert(p.id());
    }
    assert_eq!(seen.len(), 4);

    // A model not matched by a model-scoped header binding stays on Place and reads no headers.
    let scoped_spec = r#"{"apiVersion":"smg.policy/v1","generation":1,
        "view":{"headers":["x-tier"]},
        "profiles":{
          "gold":{"filter":["healthy","not-overloaded","not-tried"],"pick":"passthrough"},
          "base":{"filter":["healthy","not-overloaded","not-tried"],"pick":"round-robin"}},
        "bindings":[
          {"match":{"model":"other","header":{"name":"x-tier","values":["gold"]}},"profile":"gold"},
          {"match":{"model":"*"},"profile":"base"}]}"#;
    let scoped_doc: PolicySpec = serde_json::from_str(scoped_spec).expect("valid spec");
    let scoped_engine = hosted(engine_of(&scoped_doc));
    assert_eq!(scoped_engine.in_force().single_first, SingleFirst::Place);
    assert!(scoped_engine.in_force().first_ask.picked_by_request);
    let header_reads = Cell::new(0_u32);
    struct CountReads<'a>(&'a Cell<u32>);
    impl HeaderRead for CountReads<'_> {
        fn header(&self, _name: &str) -> Option<&[u8]> {
            self.0.set(self.0.get() + 1);
            None
        }
    }
    let reader = CountReads(&header_reads);
    let p = scoped_engine
        .place(&PlaceRequest {
            headers: &reader,
            ..PlaceRequest::of(MODEL, WorkerLists::Single(members.lent()))
        })
        .expect("unconcerned model");
    assert_eq!(p.profile, "base");
    assert_eq!(header_reads.get(), 0);

    // Draw spec with a header match, including all-overloaded fallback to `first_decided`.
    let draw_spec = r#"{"apiVersion":"smg.policy/v1","generation":1,
        "view":{"headers":["x-tier"]},
        "profiles":{
          "gold":{"filter":["healthy","not-overloaded","not-tried"],"score":["least-load"],"pick":"power-of-two"},
          "base":{"filter":["healthy","not-overloaded","not-tried"],"score":["least-load"],"pick":"power-of-two"}},
        "bindings":[
          {"match":{"model":"*","header":{"name":"x-tier","values":["gold"]}},"profile":"gold",
           "overload":{"shed_when_all_vetoed":true}},
          {"match":{"model":"*"},"profile":"base"}]}"#;
    let draw_doc: PolicySpec = serde_json::from_str(draw_spec).expect("valid spec");
    let draw_engine = hosted(engine_of(&draw_doc));
    assert_eq!(draw_engine.in_force().single_first, SingleFirst::Drawn);
    assert!(draw_engine.in_force().first_ask.drawn_by_request);
    let p_gold = draw_engine
        .place(&PlaceRequest {
            headers: &gold,
            ..PlaceRequest::of(MODEL, WorkerLists::Single(members.lent()))
        })
        .expect("gold draw");
    assert_eq!(p_gold.profile, "gold");
    let p_base = draw_engine
        .place(&PlaceRequest::of(
            MODEL,
            WorkerLists::Single(members.lent()),
        ))
        .expect("base draw");
    assert_eq!(p_base.profile, "base");
    let overloaded = pool(4);
    for w in overloaded.iter() {
        w.set_overloaded(true);
    }
    let ov_members = PublishedList::new(overloaded);
    let pick_shed = pick_engine
        .place(&PlaceRequest {
            headers: &gold,
            ..PlaceRequest::of(MODEL, WorkerLists::Single(ov_members.lent()))
        })
        .expect_err("gold pick sheds when all overloaded");
    assert!(
        matches!(
            pick_shed,
            Unplaced::Shed {
                reason: ShedReason::Saturated,
                emptied_by: "not-overloaded",
                ..
            }
        ),
        "unexpected pick refusal: {pick_shed:?}"
    );
    let pick_lifted = Cell::new(LiftedVeto::None);
    let pick_base_req = PlaceRequest {
        lifted_veto_kept: Some(&pick_lifted),
        ..PlaceRequest::of(MODEL, WorkerLists::Single(ov_members.lent()))
    };
    let pick_base = pick_engine.place(&pick_base_req).expect("base pick lifts");
    assert_eq!(pick_base.profile, "base");
    assert_eq!(pick_base_req.lifted_veto(), LiftedVeto::Overload);

    let draw_shed = draw_engine
        .place(&PlaceRequest {
            headers: &gold,
            ..PlaceRequest::of(MODEL, WorkerLists::Single(ov_members.lent()))
        })
        .expect_err("gold sheds when all overloaded");
    assert!(
        matches!(
            draw_shed,
            Unplaced::Shed {
                reason: ShedReason::Saturated,
                emptied_by: "not-overloaded",
                ..
            }
        ),
        "unexpected draw refusal: {draw_shed:?}"
    );
    let draw_lifted = Cell::new(LiftedVeto::None);
    let draw_base_req = PlaceRequest {
        lifted_veto_kept: Some(&draw_lifted),
        ..PlaceRequest::of(MODEL, WorkerLists::Single(ov_members.lent()))
    };
    let lifted = draw_engine.place(&draw_base_req).expect("base lifts veto");
    assert_eq!(lifted.profile, "base");
    assert_eq!(draw_base_req.lifted_veto(), LiftedVeto::Overload);

    // Draw fallback keeps the single header snapshot read for profile lookup.
    let gold_then_none = FlipHeader {
        first: Some(b"gold"),
        second: None,
        reads: Cell::new(0),
    };
    let flip_shed = draw_engine
        .place(&PlaceRequest {
            headers: &gold_then_none,
            ..PlaceRequest::of(MODEL, WorkerLists::Single(ov_members.lent()))
        })
        .expect_err("gold snapshot sheds even if reader flips on a second read");
    assert!(
        matches!(
            flip_shed,
            Unplaced::Shed {
                reason: ShedReason::Saturated,
                emptied_by: "not-overloaded",
                ..
            }
        ),
        "unexpected flip refusal: {flip_shed:?}"
    );
    assert_eq!(gold_then_none.reads.get(), 1);

    let none_then_gold = FlipHeader {
        first: None,
        second: Some(b"gold"),
        reads: Cell::new(0),
    };
    let flip_lifted = Cell::new(LiftedVeto::None);
    let flip_base_req = PlaceRequest {
        headers: &none_then_gold,
        lifted_veto_kept: Some(&flip_lifted),
        ..PlaceRequest::of(MODEL, WorkerLists::Single(ov_members.lent()))
    };
    let flip_base = draw_engine
        .place(&flip_base_req)
        .expect("empty snapshot stays on base even if reader flips");
    assert_eq!(flip_base.profile, "base");
    assert_eq!(flip_base_req.lifted_veto(), LiftedVeto::Overload);
    assert_eq!(none_then_gold.reads.get(), 1);

    // `every_single_target` is set on consistent_hashing and unset when a single binding's profile
    // ignores the target (`turns` reads no ring, so `NumberHolds::No`).
    let mut ring_doc = PolicySpec::preset("consistent_hashing").expect("preset");
    ring_doc.generation = 1;
    let ring_engine = hosted(engine_of(&ring_doc));
    assert_eq!(
        ring_engine.in_force().first_ask.every_single_target,
        Some(0)
    );
    let mixed_target = r#"{"apiVersion":"smg.policy/v1","generation":1,
        "view":{"headers":["x-tier"],
          "routing_key":{"sources":[{"header":"x-smg-routing-key"},
            {"header":"x-smg-target-worker","target":true}]}},
        "profiles":{
          "turns":{"filter":["healthy","not-overloaded","not-tried"],"pick":"round-robin"},
          "ring":{"filter":["healthy","not-overloaded","not-tried"],"score":["consistent-hash"],"pick":"best"}},
        "bindings":[
          {"match":{"model":"*","header":{"name":"x-tier","values":["gold"]}},"profile":"turns"},
          {"match":{"model":"*"},"profile":"ring"}]}"#;
    let mixed_doc: PolicySpec = serde_json::from_str(mixed_target).expect("valid spec");
    let mixed_engine = hosted(engine_of(&mixed_doc));
    assert!(mixed_engine
        .in_force()
        .first_ask
        .every_single_target
        .is_none());
}

struct FlipHeader {
    first: Option<&'static [u8]>,
    second: Option<&'static [u8]>,
    reads: Cell<u32>,
}

impl HeaderRead for FlipHeader {
    fn header(&self, _name: &str) -> Option<&[u8]> {
        let n = self.reads.get();
        self.reads.set(n + 1);
        if n == 0 {
            self.first
        } else {
            self.second
        }
    }
}

fn count_records<T>(ask: impl FnOnce() -> T) -> (T, u32) {
    RECORDS_WRITTEN.with(|written| written.set(0));
    let out = ask();
    (out, RECORDS_WRITTEN.with(Cell::get))
}

/// Request-matched passthrough probes up to `DRAW_BOUND` workers before falling back to a decision.
#[test]
fn request_matched_passthrough_probes_up_to_draw_bound_before_fallback() {
    let pick_spec = r#"{"apiVersion":"smg.policy/v1","generation":1,
        "view":{"headers":["x-tier"]},
        "profiles":{
          "gold":{"filter":["healthy","not-overloaded","not-tried"],"pick":"passthrough"},
          "base":{"filter":["healthy","not-overloaded","not-tried"],"pick":"round-robin"}},
        "bindings":[
          {"match":{"model":"*","header":{"name":"x-tier","values":["gold"]}},"profile":"gold",
           "overload":{"shed_when_all_vetoed":true}},
          {"match":{"model":"*"},"profile":"base"}]}"#;
    let pick_doc: PolicySpec = serde_json::from_str(pick_spec).expect("valid spec");
    let pick_engine = hosted(engine_of(&pick_doc));
    assert_eq!(pick_engine.in_force().single_first, SingleFirst::Place);
    assert!(pick_engine.in_force().first_ask.picked_by_request);

    struct CountGold<'a>(&'a Cell<u32>);
    impl HeaderRead for CountGold<'_> {
        fn header(&self, name: &str) -> Option<&[u8]> {
            self.0.set(self.0.get() + 1);
            (name == "x-tier").then_some(b"gold".as_slice())
        }
    }

    let bound = DRAW_BOUND as usize;
    let list = pool(16);
    let members = PublishedList::new(Arc::clone(&list));
    let reads = Cell::new(0_u32);
    let gold = CountGold(&reads);

    let (first, written) = count_records(|| {
        pick_engine
            .place(&PlaceRequest {
                headers: &gold,
                ..PlaceRequest::of(MODEL, WorkerLists::Single(members.lent()))
            })
            .expect("worker 0 eligible")
    });
    assert_eq!(first.profile, "gold");
    assert!(Arc::ptr_eq(&first.worker, &list[0]));
    assert_eq!(reads.get(), 1);
    assert_eq!(written, 0);

    list[0].set_overloaded(true);
    reads.set(0);
    let (second, written) = count_records(|| {
        pick_engine
            .place(&PlaceRequest {
                headers: &gold,
                ..PlaceRequest::of(MODEL, WorkerLists::Single(members.lent()))
            })
            .expect("worker 1 picked without fallback")
    });
    assert_eq!(second.profile, "gold");
    assert!(Arc::ptr_eq(&second.worker, &list[1]));
    assert_eq!(reads.get(), 1);
    assert_eq!(written, 0);

    // Headerless size-matched passthrough also picks worker 1 via `pick_ahead_bounded`.
    let size_spec = r#"{"apiVersion":"smg.policy/v1","generation":1,
        "profiles":{
          "long":{"filter":["healthy","not-overloaded","not-tried"],"pick":"round-robin"},
          "short":{"filter":["healthy","not-overloaded","not-tried"],"pick":"passthrough"}},
        "bindings":[
          {"match":{"model":"*","prompt_tokens":{"min":8}},"profile":"long"},
          {"match":{"model":"*"},"profile":"short"}]}"#;
    let size_doc: PolicySpec = serde_json::from_str(size_spec).expect("valid spec");
    let size_engine = hosted(engine_of(&size_doc));
    assert_eq!(size_engine.in_force().single_first, SingleFirst::Place);
    assert!(size_engine.in_force().first_ask.picked_by_request);
    let size_list = pool(16);
    size_list[0].set_overloaded(true);
    let size_members = PublishedList::new(Arc::clone(&size_list));
    let (sized, written) = count_records(|| {
        size_engine
            .place(&PlaceRequest::of(
                MODEL,
                WorkerLists::Single(size_members.lent()),
            ))
            .expect("worker 1 picked on headerless size-matched spec")
    });
    assert_eq!(sized.profile, "short");
    assert!(Arc::ptr_eq(&sized.worker, &size_list[1]));
    assert_eq!(written, 0);
    let size_loaded = size_engine.loaded();
    let short_facts = RequestFacts {
        model: MODEL,
        phase: Phase::Single,
        ..RequestFacts::default()
    };
    let (Some(short_profile), _) = size_loaded
        .document
        .spec
        .engine()
        .drawn_profile_of(&short_facts)
    else {
        panic!("short binding must resolve to a draw/pick profile");
    };
    let size_probes = Cell::new(0_usize);
    let size_picked = size_loaded.pick_ahead_bounded(
        short_profile,
        size_loaded.members_of(size_members.lent()),
        |state| {
            size_probes.set(size_probes.get() + 1);
            state.eligible()
        },
    );
    assert_eq!((size_picked, size_probes.get()), (Some(1), 2));

    for w in &list[..bound - 1] {
        w.set_overloaded(true);
    }
    reads.set(0);
    let (at_edge, written) = count_records(|| {
        pick_engine
            .place(&PlaceRequest {
                headers: &gold,
                ..PlaceRequest::of(MODEL, WorkerLists::Single(members.lent()))
            })
            .expect("last worker within DRAW_BOUND picked without fallback")
    });
    assert_eq!(at_edge.profile, "gold");
    assert!(Arc::ptr_eq(&at_edge.worker, &list[bound - 1]));
    assert_eq!(reads.get(), 1);
    assert_eq!(written, 0);

    list[bound - 1].set_overloaded(true);
    reads.set(0);
    let (past_bound, written) = count_records(|| {
        pick_engine
            .place(&PlaceRequest {
                headers: &gold,
                ..PlaceRequest::of(MODEL, WorkerLists::Single(members.lent()))
            })
            .expect("worker past DRAW_BOUND eligible via fallback")
    });
    assert_eq!(past_bound.profile, "gold");
    assert!(Arc::ptr_eq(&past_bound.worker, &list[bound]));
    assert_eq!(reads.get(), 1);
    assert!(
        written > 0,
        "past-bound placement must fall back to a decision"
    );

    // Direct probe-count check on `pick_ahead_bounded`: O(1) bounded by `DRAW_BOUND`.
    let loaded = pick_engine.loaded();
    let gold_headers = shown(&loaded.document.spec, &[("x-tier", "gold")], |_| None);
    let gold_facts = RequestFacts {
        model: MODEL,
        phase: Phase::Single,
        headers: gold_headers.as_slice(),
        ..RequestFacts::default()
    };
    let (Some(gold_profile), _) = loaded.document.spec.engine().drawn_profile_of(&gold_facts)
    else {
        panic!("gold binding must resolve to a draw/pick profile");
    };
    let probe_count = |workers: &Arc<[Arc<dyn Worker>]>| {
        let published = PublishedList::new(Arc::clone(workers));
        let pool_members = loaded.members_of(published.lent());
        let probes = Cell::new(0_usize);
        let picked = loaded.pick_ahead_bounded(gold_profile, pool_members, |state| {
            probes.set(probes.get() + 1);
            state.eligible()
        });
        (picked, probes.get())
    };
    let empty: Arc<[Arc<dyn Worker>]> = Arc::from([]);
    assert_eq!(probe_count(&empty), (None, 0));
    let all_ready = pool(64);
    assert_eq!(probe_count(&all_ready), (Some(0), 1));
    all_ready[0].set_overloaded(true);
    assert_eq!(probe_count(&all_ready), (Some(1), 2));
    for w in &all_ready[..bound - 1] {
        w.set_overloaded(true);
    }
    assert_eq!(probe_count(&all_ready), (Some(bound - 1), bound));
    all_ready[bound - 1].set_overloaded(true);
    assert_eq!(probe_count(&all_ready), (None, bound));
    for w in all_ready.iter() {
        w.set_overloaded(true);
    }
    assert_eq!(probe_count(&all_ready), (None, bound));
}

/// Header-matched pick fallback reuses its initial header snapshot so `Made` reads headers once.
#[test]
fn header_matched_pick_fallback_keeps_single_header_snapshot() {
    let pick_spec = r#"{"apiVersion":"smg.policy/v1","generation":1,
        "view":{"headers":["x-tier"]},
        "profiles":{
          "gold":{"filter":["healthy","not-overloaded","not-tried"],"pick":"passthrough"},
          "base":{"filter":["healthy","not-overloaded","not-tried"],"pick":"round-robin"}},
        "bindings":[
          {"match":{"model":"*","header":{"name":"x-tier","values":["gold"]}},"profile":"gold",
           "overload":{"shed_when_all_vetoed":true}},
          {"match":{"model":"*"},"profile":"base"}]}"#;
    let pick_doc: PolicySpec = serde_json::from_str(pick_spec).expect("valid spec");
    let pick_engine = hosted(engine_of(&pick_doc));

    let bound = DRAW_BOUND as usize;
    let list = pool(16);
    list[0].set_overloaded(true);
    let members = PublishedList::new(Arc::clone(&list));
    let worker_one_flip = FlipHeader {
        first: Some(b"gold"),
        second: None,
        reads: Cell::new(0),
    };
    let (placed_one, written) = count_records(|| {
        pick_engine
            .place(&PlaceRequest {
                headers: &worker_one_flip,
                ..PlaceRequest::of(MODEL, WorkerLists::Single(members.lent()))
            })
            .expect("worker 1 selected without tripping lent binding check")
    });
    assert_eq!(placed_one.profile, "gold");
    assert!(Arc::ptr_eq(&placed_one.worker, &list[1]));
    assert_eq!(worker_one_flip.reads.get(), 1);
    assert_eq!(written, 0);

    for w in &list[..bound] {
        w.set_overloaded(true);
    }
    let fallback_flip = FlipHeader {
        first: Some(b"gold"),
        second: None,
        reads: Cell::new(0),
    };
    let (placed_fallback, written) = count_records(|| {
        pick_engine
            .place(&PlaceRequest {
                headers: &fallback_flip,
                ..PlaceRequest::of(MODEL, WorkerLists::Single(members.lent()))
            })
            .expect("fallback selects worker past DRAW_BOUND under original snapshot")
    });
    assert_eq!(placed_fallback.profile, "gold");
    assert!(Arc::ptr_eq(&placed_fallback.worker, &list[bound]));
    assert_eq!(fallback_flip.reads.get(), 1);
    assert!(written > 0, "fallback flip must run a decision");

    for w in list.iter() {
        w.set_overloaded(true);
    }
    let shed_flip = FlipHeader {
        first: Some(b"gold"),
        second: None,
        reads: Cell::new(0),
    };
    let shed = pick_engine
        .place(&PlaceRequest {
            headers: &shed_flip,
            ..PlaceRequest::of(MODEL, WorkerLists::Single(members.lent()))
        })
        .expect_err("gold snapshot sheds when all overloaded");
    assert!(
        matches!(
            shed,
            Unplaced::Shed {
                reason: ShedReason::Saturated,
                emptied_by: "not-overloaded",
                ..
            }
        ),
        "unexpected pick flip refusal: {shed:?}"
    );
    assert_eq!(shed_flip.reads.get(), 1);

    let empty_flip = FlipHeader {
        first: None,
        second: Some(b"gold"),
        reads: Cell::new(0),
    };
    let lifted = Cell::new(LiftedVeto::None);
    let base_req = PlaceRequest {
        headers: &empty_flip,
        lifted_veto_kept: Some(&lifted),
        ..PlaceRequest::of(MODEL, WorkerLists::Single(members.lent()))
    };
    let placed_base = pick_engine
        .place(&base_req)
        .expect("empty snapshot stays on base and lifts overload veto");
    assert_eq!(placed_base.profile, "base");
    assert_eq!(base_req.lifted_veto(), LiftedVeto::Overload);
    assert_eq!(empty_flip.reads.get(), 1);
}

/// Unkeyed ring requests behind a header-match binding stay on the short path (`AlonePick`).
#[test]
fn an_unkeyed_ring_request_behind_a_header_match_takes_the_short_path() {
    use crate::document::MANUAL_SESSION_HEADER;

    struct Counted<'a> {
        carried: &'a [(&'a str, &'a [u8])],
        session_reads: Cell<u32>,
        target_reads: Cell<u32>,
    }

    impl HeaderRead for Counted<'_> {
        fn header(&self, name: &str) -> Option<&[u8]> {
            if name == MANUAL_SESSION_HEADER {
                self.session_reads.set(self.session_reads.get() + 1);
            } else if name == "x-smg-target-worker" {
                self.target_reads.set(self.target_reads.get() + 1);
            }
            let (_, value) = self.carried.iter().find(|(held, _)| *held == name)?;
            Some(value)
        }
    }

    let mut document = PolicySpec::preset("consistent_hashing").expect("a built-in preset");
    document.generation = 1;
    document.view.headers.push(MANUAL_SESSION_HEADER.to_owned());
    let ring = document.profiles["consistent_hashing"].clone();
    document.profiles.insert("session".to_owned(), ring);
    let mut keyed = document.bindings[0].clone();
    keyed.profile = Some("session".into());
    keyed.matcher.header =
        serde_json::from_str(&format!(r#"{{"name":"{MANUAL_SESSION_HEADER}"}}"#))
            .expect("a header match");
    document.bindings.insert(0, keyed);
    let engine = hosted(engine_of(&document));

    let list = pool(8);
    let members = PublishedList::new(Arc::clone(&list));
    let alone_pick = |headers: &dyn HeaderRead| {
        let request = PlaceRequest {
            headers,
            ..PlaceRequest::of(MODEL, WorkerLists::Single(members.lent()))
        };
        let call = Call::default();
        let made = Made::asked(engine.loaded(), &request, &call);
        let mut whole = None;
        let (pick, dated) =
            decide(engine.loaded(), &made, made.plain(), &mut whole).expect("decided");
        (
            pick.map(|p| engine.loaded().label_at(p.profile)),
            dated,
            whole.is_some(),
        )
    };

    assert_eq!(alone_pick(&()), (Some("consistent_hashing"), None, false));

    let counted = Counted {
        carried: &[],
        session_reads: Cell::new(0),
        target_reads: Cell::new(0),
    };
    let mut picked = [0_u32; 8];
    for _ in 0..8 * 256 {
        let request = PlaceRequest {
            headers: &counted,
            ..PlaceRequest::of(MODEL, WorkerLists::Single(members.lent()))
        };
        let placement = engine.place(&request).expect("a placement");
        assert_eq!(placement.profile, "consistent_hashing");
        assert!(placement.routing_key.is_none());
        let at = list
            .iter()
            .position(|worker| Arc::ptr_eq(worker, &placement.worker))
            .expect("a worker of the list");
        picked[at] += 1;
    }
    assert_eq!(counted.session_reads.get(), 8 * 256);
    assert_eq!(counted.target_reads.get(), 8 * 256);
    let band = (64 * 256 * 7 / 8_u32).isqrt();
    for (place, count) in picked.into_iter().enumerate() {
        assert!(
            count.abs_diff(256) <= band,
            "place {place} got {count} of 2048"
        );
    }

    let bad = Counted {
        carried: &[(MANUAL_SESSION_HEADER, b"\xff")],
        session_reads: Cell::new(0),
        target_reads: Cell::new(0),
    };
    assert_eq!(alone_pick(&bad), (Some("consistent_hashing"), None, false));
    assert_eq!(bad.session_reads.get(), 1);

    let empty = [(MANUAL_SESSION_HEADER, "")];
    assert_eq!(alone_pick(&empty), (Some("session"), None, false));

    let session = [(MANUAL_SESSION_HEADER, "conv-1")];
    let first = engine
        .place(&PlaceRequest {
            headers: &session,
            ..PlaceRequest::of(MODEL, WorkerLists::Single(members.lent()))
        })
        .expect("a placement");
    assert_eq!(
        (first.profile, first.routing_key),
        ("session", Some("conv-1"))
    );
    for _ in 0..8 {
        let again = engine
            .place(&PlaceRequest {
                headers: &session,
                ..PlaceRequest::of(MODEL, WorkerLists::Single(members.lent()))
            })
            .expect("a placement");
        assert_eq!((again.profile, again.id()), ("session", first.id()));
    }

    let client = [("x-forwarded-for", "10.0.0.1")];
    let client_first = engine
        .place(&PlaceRequest {
            headers: &client,
            ..PlaceRequest::of(MODEL, WorkerLists::Single(members.lent()))
        })
        .expect("a placement");
    assert_eq!(client_first.profile, "consistent_hashing");
    assert!(client_first.routing_key.is_none());
    for _ in 0..8 {
        let again = engine
            .place(&PlaceRequest {
                headers: &client,
                ..PlaceRequest::of(MODEL, WorkerLists::Single(members.lent()))
            })
            .expect("a placement");
        assert_eq!(
            (again.profile, again.id()),
            ("consistent_hashing", client_first.id())
        );
    }

    for number in ["2", "0", "7"] {
        let target = [("x-smg-target-worker", number)];
        let placed = engine
            .place(&PlaceRequest {
                headers: &target,
                ..PlaceRequest::of(MODEL, WorkerLists::Single(members.lent()))
            })
            .expect("a placement");
        let at = list
            .iter()
            .position(|worker| Arc::ptr_eq(worker, &placed.worker))
            .expect("a worker of the list");
        assert_eq!(at.to_string(), number);
        assert_eq!(placed.profile, "consistent_hashing");
    }
}

/// Even when the header-matched binding omits `not-overloaded` (no short path), unkeyed
/// requests falling through to the second binding still take its short path.
#[test]
fn an_unkeyed_request_takes_the_short_path_behind_an_unfiltered_header_binding() {
    use crate::document::MANUAL_SESSION_HEADER;

    let mut document = PolicySpec::preset("consistent_hashing").expect("a built-in preset");
    document.generation = 1;
    document.view.headers.push(MANUAL_SESSION_HEADER.to_owned());
    let mut unfiltered = document.profiles["consistent_hashing"].clone();
    unfiltered
        .filter
        .retain(|name| name.name() != "not-overloaded");
    document.profiles.insert("session".to_owned(), unfiltered);
    let mut keyed = document.bindings[0].clone();
    keyed.profile = Some("session".into());
    keyed.matcher.header =
        serde_json::from_str(&format!(r#"{{"name":"{MANUAL_SESSION_HEADER}"}}"#))
            .expect("a header match");
    document.bindings.insert(0, keyed);
    let engine = hosted(engine_of(&document));

    let list = pool(4);
    let members = PublishedList::new(Arc::clone(&list));
    let decide_headers = |headers: &dyn HeaderRead| {
        let request = PlaceRequest {
            headers,
            ..PlaceRequest::of(MODEL, WorkerLists::Single(members.lent()))
        };
        let call = Call::default();
        let made = Made::asked(engine.loaded(), &request, &call);
        let mut whole = None;
        let (pick, _) = decide(engine.loaded(), &made, made.plain(), &mut whole).expect("decided");
        (
            pick.map(|p| engine.loaded().label_at(p.profile)),
            whole.is_some(),
        )
    };
    assert_eq!(decide_headers(&()), (Some("consistent_hashing"), false));
    let empty = [(MANUAL_SESSION_HEADER, "")];
    assert_eq!(decide_headers(&empty), (None, true));
}

/// Sampled short-path picks record the matched binding index, header-matched sessions
/// keep `SingleFirst::Key`, and mixed target bindings only read target headers when needed.
#[test]
fn header_matched_sampled_sessions_and_mixed_target_specs_use_direct_takers() {
    let list = pool(4);
    let members = PublishedList::new(Arc::clone(&list));
    let gold = [("x-tier", "gold")];

    let sampled_spec = r#"{"apiVersion":"smg.policy/v1","generation":1,
        "explain":{"sample":1},
        "view":{"headers":["x-tier"]},
        "profiles":{
          "gold":{"filter":["healthy","not-overloaded","not-tried"],"pick":"passthrough"},
          "base":{"filter":["healthy","not-overloaded","not-tried"],"pick":"round-robin"}},
        "bindings":[
          {"match":{"model":"*","header":{"name":"x-tier","values":["gold"]}},"profile":"gold"},
          {"match":{"model":"*"},"profile":"base"}]}"#;
    let sampled_doc: PolicySpec = serde_json::from_str(sampled_spec).expect("valid spec");
    let sampled_engine = hosted(engine_of(&sampled_doc));
    let req0 = PlaceRequest {
        headers: &gold,
        request_id: Some("hdr-gold"),
        ..PlaceRequest::of(MODEL, WorkerLists::Single(members.lent()))
    };
    assert_eq!(sampled_engine.place(&req0).expect("gold").profile, "gold");
    assert_eq!(
        sampled_engine
            .explained(b"hdr-gold")
            .expect("sampled")
            .binding,
        Some(0)
    );
    let req1 = PlaceRequest {
        request_id: Some("hdr-base"),
        ..PlaceRequest::of(MODEL, WorkerLists::Single(members.lent()))
    };
    assert_eq!(sampled_engine.place(&req1).expect("base").profile, "base");
    assert_eq!(
        sampled_engine
            .explained(b"hdr-base")
            .expect("sampled")
            .binding,
        Some(1)
    );

    let sessions_spec = r#"{"apiVersion":"smg.policy/v1","generation":1,
        "view":{"headers":["x-tier","x-talk"]},
        "profiles":{
          "gold":{"filter":["healthy","not-overloaded","not-tried"],"pick":"round-robin"},
          "base":{"filter":["healthy","not-overloaded","not-tried"],"pick":"round-robin"}},
        "sessions":{"sticky":{"sticky_header":"x-talk"}},
        "bindings":[
          {"match":{"model":"*","header":{"name":"x-tier","values":["gold"]}},"profile":"gold","sessions":"sticky"},
          {"match":{"model":"*"},"profile":"base","sessions":"sticky"}]}"#;
    let sessions_doc: PolicySpec = serde_json::from_str(sessions_spec).expect("valid spec");
    let sessions_engine = hosted(engine_of(&sessions_doc));
    assert_eq!(sessions_engine.in_force().single_first, SingleFirst::Key);
    let unkeyed_base = sessions_engine
        .place(&PlaceRequest::of(
            MODEL,
            WorkerLists::Single(members.lent()),
        ))
        .expect("unkeyed base");
    assert_eq!(unkeyed_base.profile, "base");
    let unkeyed_first = sessions_engine
        .place(&PlaceRequest {
            headers: &gold,
            ..PlaceRequest::of(MODEL, WorkerLists::Single(members.lent()))
        })
        .expect("unkeyed gold 1");
    assert_eq!(unkeyed_first.profile, "gold");
    let unkeyed_rotated = (0..3).any(|_| {
        let next = sessions_engine
            .place(&PlaceRequest {
                headers: &gold,
                ..PlaceRequest::of(MODEL, WorkerLists::Single(members.lent()))
            })
            .expect("unkeyed gold rotates");
        assert_eq!(next.profile, "gold");
        next.id() != unkeyed_first.id()
    });
    assert!(unkeyed_rotated, "unkeyed round-robin gold requests rotate");
    let keyed_gold = [("x-tier", "gold"), ("x-talk", "sess-1")];
    let mut pinned = sessions_engine
        .place(&PlaceRequest {
            headers: &keyed_gold,
            ..PlaceRequest::of(MODEL, WorkerLists::Single(members.lent()))
        })
        .expect("pinned");
    assert_eq!(
        (pinned.profile, pinned.routing_key),
        ("gold", Some("sess-1"))
    );
    pinned.sent(Side::Single);
    for _ in 0..4 {
        let mut again = sessions_engine
            .place(&PlaceRequest {
                headers: &keyed_gold,
                ..PlaceRequest::of(MODEL, WorkerLists::Single(members.lent()))
            })
            .expect("pinned again");
        assert_eq!(again.id(), pinned.id());
        again.sent(Side::Single);
    }

    let mixed_target = r#"{"apiVersion":"smg.policy/v1","generation":1,
        "view":{"headers":["x-tier"],
          "routing_key":{"sources":[{"header":"x-smg-routing-key"},
            {"header":"x-smg-target-worker","target":true}]}},
        "profiles":{
          "turns":{"filter":["healthy","not-overloaded","not-tried"],"pick":"round-robin"},
          "ring":{"filter":["healthy","not-overloaded","not-tried"],"score":["consistent-hash"],"pick":"best"}},
        "bindings":[
          {"match":{"model":"*","header":{"name":"x-tier","values":["gold"]}},"profile":"turns"},
          {"match":{"model":"*"},"profile":"ring"}]}"#;
    let mixed_doc: PolicySpec = serde_json::from_str(mixed_target).expect("valid spec");
    let mixed_engine = hosted(engine_of(&mixed_doc));
    let target_reads = Cell::new(0_u32);
    struct TargetCounted<'a>(&'a [(&'a str, &'a str)], &'a Cell<u32>);
    impl HeaderRead for TargetCounted<'_> {
        fn header(&self, name: &str) -> Option<&[u8]> {
            if name == "x-smg-target-worker" {
                self.1.set(self.1.get() + 1);
            }
            self.0
                .iter()
                .find(|(k, _)| *k == name)
                .map(|(_, v)| v.as_bytes())
        }
    }
    let gold_with_target = [("x-tier", "gold"), ("x-smg-target-worker", "3")];
    let gold_headers = TargetCounted(&gold_with_target, &target_reads);
    let p = mixed_engine
        .place(&PlaceRequest {
            headers: &gold_headers,
            ..PlaceRequest::of(MODEL, WorkerLists::Single(members.lent()))
        })
        .expect("turns");
    assert_eq!(p.profile, "turns");
    assert_eq!(target_reads.get(), 0);
    let ring_with_target = [("x-smg-target-worker", "3")];
    let ring_headers = TargetCounted(&ring_with_target, &target_reads);
    let p = mixed_engine
        .place(&PlaceRequest {
            headers: &ring_headers,
            ..PlaceRequest::of(MODEL, WorkerLists::Single(members.lent()))
        })
        .expect("ring target");
    assert_eq!(p.profile, "ring");
    assert!(Arc::ptr_eq(&p.worker, &list[3]));
    assert_eq!(target_reads.get(), 1);

    // `alone_by_request` bounds `InOrder` probes to `DRAW_BOUND`, falling back cleanly past it.
    let bound = DRAW_BOUND as usize;
    let wide = pool(16);
    for w in &wide[..bound - 1] {
        w.set_overloaded(true);
    }
    let wide_members = PublishedList::new(Arc::clone(&wide));
    let (at_edge, written) = count_records(|| {
        sampled_engine
            .place(&PlaceRequest {
                headers: &gold,
                ..PlaceRequest::of(MODEL, WorkerLists::Single(wide_members.lent()))
            })
            .expect("within DRAW_BOUND")
    });
    assert!(Arc::ptr_eq(&at_edge.worker, &wide[bound - 1]));
    assert_eq!(written, 0);
    wide[bound - 1].set_overloaded(true);
    let (past_bound, written) = count_records(|| {
        sampled_engine
            .place(&PlaceRequest {
                headers: &gold,
                ..PlaceRequest::of(MODEL, WorkerLists::Single(wide_members.lent()))
            })
            .expect("past DRAW_BOUND via fallback")
    });
    assert!(Arc::ptr_eq(&past_bound.worker, &wide[bound]));
    assert!(written > 0);
}

/// Sampled and unfiltered header-matched fallbacks preserve the initial header snapshot across
/// matching, key derivation, and whole-decision binding lending.
#[test]
fn sampled_header_matched_fallback_keeps_single_header_snapshot() {
    let sampled_spec = r#"{"apiVersion":"smg.policy/v1","generation":1,
        "explain":{"sample":1},
        "view":{"headers":["x-tier"]},
        "profiles":{
          "gold":{"filter":["healthy","not-overloaded","not-tried"],"pick":"passthrough"},
          "base":{"filter":["healthy","not-overloaded","not-tried"],"pick":"round-robin"}},
        "bindings":[
          {"match":{"model":"*","header":{"name":"x-tier","values":["gold"]}},"profile":"gold"},
          {"match":{"model":"*"},"profile":"base"}]}"#;
    let sampled_doc: PolicySpec = serde_json::from_str(sampled_spec).expect("valid spec");
    let sampled_engine = hosted(engine_of(&sampled_doc));

    let bound = DRAW_BOUND as usize;
    let list = pool(16);
    for w in &list[..bound] {
        w.set_overloaded(true);
    }
    let members = PublishedList::new(Arc::clone(&list));
    let flip_gold = FlipHeader {
        first: Some(b"gold"),
        second: None,
        reads: Cell::new(0),
    };
    let placed = sampled_engine
        .place(&PlaceRequest {
            headers: &flip_gold,
            request_id: Some("flip-gold"),
            ..PlaceRequest::of(MODEL, WorkerLists::Single(members.lent()))
        })
        .expect("fallback stays on gold under original header snapshot");
    assert_eq!(placed.profile, "gold");
    assert!(Arc::ptr_eq(&placed.worker, &list[bound]));
    assert_eq!(flip_gold.reads.get(), 1);
    assert_eq!(
        sampled_engine
            .explained(b"flip-gold")
            .expect("sampled")
            .binding,
        Some(0)
    );

    for w in list.iter() {
        w.set_overloaded(true);
    }
    let flip_base = FlipHeader {
        first: None,
        second: Some(b"gold"),
        reads: Cell::new(0),
    };
    let placed_base = sampled_engine
        .place(&PlaceRequest {
            headers: &flip_base,
            request_id: Some("flip-base"),
            ..PlaceRequest::of(MODEL, WorkerLists::Single(members.lent()))
        })
        .expect("fallback stays on base under empty snapshot");
    assert_eq!(placed_base.profile, "base");
    assert_eq!(flip_base.reads.get(), 1);
    assert_eq!(
        sampled_engine
            .explained(b"flip-base")
            .expect("sampled")
            .binding,
        Some(1)
    );

    // An unfiltered header-matched ring binding (`word == None`) also reuses the snapshot for keys.
    let mut ring_doc = PolicySpec::preset("consistent_hashing").expect("preset");
    ring_doc.generation = 1;
    ring_doc.view.headers.push(MANUAL_SESSION_HEADER.to_owned());
    let mut unfiltered = ring_doc.profiles["consistent_hashing"].clone();
    unfiltered
        .filter
        .retain(|name| name.name() != "not-overloaded");
    ring_doc.profiles.insert("session".to_owned(), unfiltered);
    let mut keyed = ring_doc.bindings[0].clone();
    keyed.profile = Some("session".into());
    keyed.matcher.header =
        serde_json::from_str(&format!(r#"{{"name":"{MANUAL_SESSION_HEADER}"}}"#))
            .expect("header match");
    ring_doc.bindings.insert(0, keyed);
    let ring_engine = hosted(engine_of(&ring_doc));
    let healthy = pool(4);
    let healthy_members = PublishedList::new(Arc::clone(&healthy));
    struct NamedFlip {
        name: &'static str,
        first: Option<&'static [u8]>,
        second: Option<&'static [u8]>,
        reads: Cell<u32>,
    }
    impl HeaderRead for NamedFlip {
        fn header(&self, name: &str) -> Option<&[u8]> {
            if name != self.name {
                return None;
            }
            let n = self.reads.get();
            self.reads.set(n + 1);
            if n == 0 {
                self.first
            } else {
                self.second
            }
        }
    }
    let flip_key = NamedFlip {
        name: MANUAL_SESSION_HEADER,
        first: Some(b"conv-1"),
        second: None,
        reads: Cell::new(0),
    };
    let ring_placed = ring_engine
        .place(&PlaceRequest {
            headers: &flip_key,
            ..PlaceRequest::of(MODEL, WorkerLists::Single(healthy_members.lent()))
        })
        .expect("unfiltered header binding keeps key from initial snapshot");
    assert_eq!(
        (ring_placed.profile, ring_placed.routing_key),
        ("session", Some("conv-1"))
    );
    assert_eq!(flip_key.reads.get(), 1);
}

/// Under `SingleFirst::Key`, an unmatched header-matched model gets the full first-decision budget
/// while retries retain `key_ahead`'s start time, and a `Nothing`-word miss does not repick.
#[test]
fn header_matched_session_first_decision_keeps_full_budget() {
    use crate::engine::in_process::lists::ListCell;

    #[derive(Debug)]
    struct CountingPicker {
        alone_calls: Arc<AtomicU32>,
        decisions: Arc<AtomicU32>,
        fail_after_pick: Option<Arc<[Arc<dyn Worker>]>>,
    }

    impl Lifecycle for CountingPicker {}

    impl Picker for CountingPicker {
        fn name(&self) -> &'static str {
            "counting"
        }

        fn refuses_by_reports(&self) -> bool {
            false
        }

        fn picks_alone(&self) -> bool {
            true
        }

        fn pick_alone(
            &self,
            pool: &PoolWord<'_>,
            keep: &mut dyn FnMut(usize) -> bool,
        ) -> Option<usize> {
            self.alone_calls.fetch_add(1, atomic::Ordering::Relaxed);
            (0..pool.rows).find(|&place| keep(place))
        }

        fn pick(
            &self,
            _: &RequestFacts<'_>,
            candidates: &[Candidate],
            kept: &[u32],
            _: &[f32],
            _: TieBand,
            out: &mut Targets,
        ) {
            self.decisions.fetch_add(1, atomic::Ordering::Relaxed);
            push_drawn(candidates, kept, out);
            if let Some(workers) = &self.fail_after_pick {
                for worker in workers.iter() {
                    worker.set_status(WorkerStatus::NotReady);
                }
            }
        }
    }

    let make_engine = |list: Option<Arc<[Arc<dyn Worker>]>>| {
        let alone_calls = Arc::new(AtomicU32::new(0));
        let decisions = Arc::new(AtomicU32::new(0));
        let alone_ref = Arc::clone(&alone_calls);
        let dec_ref = Arc::clone(&decisions);
        let mut catalog = StageRegistry::builtin();
        catalog
            .picker("counting", move || {
                Box::new(CountingPicker {
                    alone_calls: Arc::clone(&alone_ref),
                    decisions: Arc::clone(&dec_ref),
                    fail_after_pick: list.clone(),
                })
            })
            .expect("free picker name");
        let spec_json = r#"{"apiVersion":"smg.policy/v1","generation":1,
            "view":{"headers":["x-tier","x-talk"]},
            "profiles":{
              "gold":{"filter":["healthy","not-overloaded","not-tried"],"pick":"counting"},
              "base":{"filter":["healthy","not-overloaded","not-tried"],"pick":"counting"}},
            "sessions":{"sticky":{"sticky_header":"x-talk"}},
            "bindings":[
              {"match":{"model":"plain-model"},"profile":"base"},
              {"match":{"model":"*","header":{"name":"x-tier","values":["gold"]}},"profile":"gold","sessions":"sticky"},
              {"match":{"model":"*"},"profile":"base","sessions":"sticky"}]}"#;
        let doc: PolicySpec = serde_json::from_str(spec_json).expect("valid spec");
        let applied = AppliedSpec::validate_in(&doc, &catalog, &[]).expect("validates");
        (hosted(InProcess::new(applied)), alone_calls, decisions)
    };

    // Fresh 256-worker list fill exceeds a 1 us budget; first decision must still run with full
    // budget instead of shedding Deadline before the decision.
    let big = pool(256);
    let (engine, _, _) = make_engine(None);
    assert_eq!(engine.in_force().single_first, SingleFirst::Key);
    let cell = ListCell::default();
    let lent = LentList {
        workers: &big,
        cell: &cell,
        facts: None,
    };
    let placed = engine
        .place(&PlaceRequest {
            headers: &[("x-tier", "gold"), ("x-talk", "sess-budget")],
            budget_micros: 1,
            ..PlaceRequest::of(MODEL, WorkerLists::Single(lent))
        })
        .expect("first decision gets full budget despite list fill time");
    assert_eq!(
        (placed.profile, placed.routing_key),
        ("gold", Some("sess-budget"))
    );

    // Retry after an unsendable first decision still deducts elapsed time from `key_ahead`'s start.
    let retry_list = pool(256);
    let (retry_engine, _, retry_decisions) = make_engine(Some(Arc::clone(&retry_list)));
    let retry_cell = ListCell::default();
    let retry_lent = LentList {
        workers: &retry_list,
        cell: &retry_cell,
        facts: None,
    };
    let err = retry_engine
        .place(&PlaceRequest {
            headers: &[("x-tier", "gold"), ("x-talk", "sess-retry")],
            budget_micros: 1,
            ..PlaceRequest::of(MODEL, WorkerLists::Single(retry_lent))
        })
        .expect_err("retry sheds Deadline after first decision misses");
    assert_eq!(retry_decisions.load(atomic::Ordering::Relaxed), 1);
    assert_eq!(
        err,
        Unplaced::Shed {
            reason: ShedReason::Deadline,
            emptied_by: "budget",
            retry_after_secs: 1,
            side: None,
        }
    );

    // A model whose own binding is `Nothing` (no match) in a `matches_requests` spec does not
    // run `pick_alone` a second time after a miss in `key_ahead`.
    let empty_list = pool(4);
    for w in empty_list.iter() {
        w.set_overloaded(true);
    }
    let (miss_engine, miss_alone, _) = make_engine(None);
    let miss_members = PublishedList::new(Arc::clone(&empty_list));
    let _ = miss_engine
        .place(&PlaceRequest::of(
            "plain-model",
            WorkerLists::Single(miss_members.lent()),
        ))
        .expect("lifts overload veto");
    assert_eq!(miss_alone.load(atomic::Ordering::Relaxed), 1);
}

/// A view-listed client header carrying non-UTF-8 bytes must still end the client key search
/// on both `states_key_at` (`RingKey` short path) and `Made::keys` (whole decision).
#[test]
fn view_listed_invalid_utf8_client_header_stops_client_key_search() {
    let spec_json = r#"{"apiVersion":"smg.policy/v1","generation":1,
        "view":{"headers":["x-tier","x-client"],
          "routing_key":{"sources":[
            {"header":"x-smg-routing-key"},
            {"header":"x-client","client":true},
            {"header":"x-proxy","client":true}]}},
        "profiles":{
          "gold":{"filter":["healthy","not-overloaded","not-tried"],"score":["consistent-hash"],"pick":"best"},
          "base":{"filter":["healthy","not-overloaded","not-tried"],"score":["consistent-hash"],"pick":"best"}},
        "bindings":[
          {"match":{"model":"*","header":{"name":"x-tier","values":["gold"]}},"profile":"gold"},
          {"match":{"model":"*"},"profile":"base"}]}"#;
    let doc: PolicySpec = serde_json::from_str(spec_json).expect("valid spec");
    let engine = hosted(engine_of(&doc));
    let members = PublishedList::new(pool(4));

    let mut invalid_first = HeaderMap::new();
    invalid_first.insert(
        HeaderName::from_static("x-client"),
        HeaderValue::from_bytes(&[0xFF, 0xFE]).expect("header bytes"),
    );
    invalid_first.insert(
        HeaderName::from_static("x-proxy"),
        HeaderValue::from_static("10.0.0.9"),
    );

    let req = PlaceRequest {
        headers: &invalid_first,
        ..PlaceRequest::of(MODEL, WorkerLists::Single(members.lent()))
    };
    let call = Call::default();
    let made = Made::asked(engine.loaded(), &req, &call);
    let mut whole = None;
    let (pick, _) = decide(engine.loaded(), &made, made.plain(), &mut whole).expect("decided");
    assert!(
        pick.is_some() && whole.is_none(),
        "invalid UTF-8 first client source must yield no client key and stay on short path"
    );

    // Whole-decision path with `made.headers` already snapshotted (`Made::keys`).
    let made_whole = Made::asked(engine.loaded(), &req, &call);
    let _ = made_whole.shown_unkeyed(engine.standing_spec());
    assert_eq!(
        made_whole.make(engine.standing_spec()).facts.client_key,
        0,
        "Made::keys must stop at invalid UTF-8 first client source"
    );

    // Control: when `x-client` is absent, `x-proxy` supplies the client key.
    let mut absent_first = HeaderMap::new();
    absent_first.insert(
        HeaderName::from_static("x-proxy"),
        HeaderValue::from_static("10.0.0.9"),
    );
    let req_proxy = PlaceRequest {
        headers: &absent_first,
        ..PlaceRequest::of(MODEL, WorkerLists::Single(members.lent()))
    };
    let made_proxy = Made::asked(engine.loaded(), &req_proxy, &call);
    let _ = made_proxy.shown_unkeyed(engine.standing_spec());
    assert_ne!(
        made_proxy.make(engine.standing_spec()).facts.client_key,
        0,
        "absent first client source falls through to later client source"
    );
}

/// `pick_direct` keeps `Turns` and `Draws` O(1) without scanning the pool or decrementing the
/// rotation counter, and defers custom pickers without invoking them.
#[test]
fn pick_direct_bounds_turns_draws_and_defers_custom_pickers_without_scanning_pool() {
    #[derive(Debug)]
    struct FirstOnly;
    impl Lifecycle for FirstOnly {}
    impl Picker for FirstOnly {
        fn name(&self) -> &'static str {
            "first-only"
        }
        fn refuses_by_reports(&self) -> bool {
            false
        }
        fn picks_alone(&self) -> bool {
            true
        }
        fn pick_alone(
            &self,
            pool: &PoolWord<'_>,
            keep: &mut dyn FnMut(usize) -> bool,
        ) -> Option<usize> {
            (pool.rows > 0 && keep(0)).then_some(0)
        }
        fn pick(
            &self,
            _: &RequestFacts<'_>,
            candidates: &[Candidate],
            kept: &[u32],
            _: &[f32],
            _: TieBand,
            out: &mut Targets,
        ) {
            push_drawn(candidates, kept, out);
        }
    }

    let mut catalog = StageRegistry::builtin();
    catalog
        .picker("first-only", || Box::new(FirstOnly))
        .expect("free picker name");
    let spec_json = r#"{"apiVersion":"smg.policy/v1","generation":1,
        "view":{"headers":["x-tier"]},
        "profiles":{
          "turns":{"filter":["healthy","not-overloaded","not-tried"],"pick":"round-robin"},
          "draws":{"filter":["healthy","not-overloaded","not-tried"],"pick":"random"},
          "custom":{"filter":["healthy","not-overloaded","not-tried"],"pick":"first-only"}},
        "bindings":[
          {"match":{"model":"*","header":{"name":"x-tier","values":["turns"]}},"profile":"turns"},
          {"match":{"model":"*","header":{"name":"x-tier","values":["draws"]}},"profile":"draws"},
          {"match":{"model":"*"},"profile":"custom"}]}"#;
    let doc: PolicySpec = serde_json::from_str(spec_json).expect("valid spec");
    let applied = AppliedSpec::validate_in(&doc, &catalog, &[]).expect("validates");
    let engine = hosted(InProcess::new(applied));
    let loaded = engine.loaded();

    let profile_of = |tier: Option<&str>| {
        let carried = tier.map(|v| [("x-tier", v)]);
        let headers = match &carried {
            Some(pair) => shown(&loaded.document.spec, pair, |_| None),
            None => shown(&loaded.document.spec, &(), |_| None),
        };
        let facts = RequestFacts {
            model: MODEL,
            phase: Phase::Single,
            headers: headers.as_slice(),
            ..RequestFacts::default()
        };
        loaded
            .document
            .spec
            .engine()
            .drawn_profile_of(&facts)
            .0
            .expect("profile resolves")
    };
    let turns_profile = profile_of(Some("turns"));
    let draws_profile = profile_of(Some("draws"));
    let custom_profile = profile_of(None);

    let workers = pool(64);
    let published = PublishedList::new(Arc::clone(&workers));
    let pool_members = loaded.members_of(published.lent());
    assert!(
        pool_members.records.get().is_some(),
        "published list has records so an unbounded pass_listed would scan all 64 workers"
    );

    // 1. Round-robin (`OwnPicker::Turns`): refused turn probes 1 worker, leaves word unchanged.
    workers[0].set_overloaded(true);
    pool_members.rotation.0.store(0, atomic::Ordering::Relaxed);
    let probes = Cell::new(0_usize);
    let picked = loaded.pick_direct(turns_profile, pool_members, |state| {
        probes.set(probes.get() + 1);
        state.eligible()
    });
    assert_eq!(
        (picked, probes.get()),
        (None, 1),
        "refused round-robin turn must probe once and defer to whole decision"
    );
    assert_eq!(
        pool_members.rotation.0.load(atomic::Ordering::Relaxed),
        0,
        "refused round-robin turn must not modify rotation word"
    );

    // Direct-to-whole handoff places on a ready worker and advances the rotation word once.
    let turns_hdr = [("x-tier", "turns")];
    let turns_req = PlaceRequest {
        headers: &turns_hdr,
        ..PlaceRequest::of(MODEL, WorkerLists::Single(published.lent()))
    };
    let call = Call::default();
    let made = Made::asked(loaded, &turns_req, &call);
    let mut whole = None;
    let (pick, _) = decide(loaded, &made, made.plain(), &mut whole).expect("decided");
    assert!(
        pick.is_none(),
        "refused direct turn must hand off to whole decision"
    );
    let (outcome, _) = whole.expect("whole-decision fallback must run");
    let decided =
        super::picked(&outcome.decision).expect("whole-decision fallback picks a ready worker");
    assert_eq!(loaded.label_at(decided.trace.profile), "turns");
    assert_ne!(
        decided.targets.first().expect("target").position,
        0,
        "fallback must pick a ready worker rather than overloaded worker 0"
    );
    assert_eq!(
        pool_members.rotation.0.load(atomic::Ordering::Relaxed),
        1,
        "fallback decision advances rotation word once"
    );

    // 2. Custom picker (`own_picker == None`): deferred before probing any worker.
    probes.set(0);
    let picked = loaded.pick_direct(custom_profile, pool_members, |state| {
        probes.set(probes.get() + 1);
        state.eligible()
    });
    assert_eq!(
        (picked, probes.get()),
        (None, 0),
        "custom picker under pick_direct must defer before probing workers"
    );

    // 3. Random (`OwnPicker::Draws`) and all-overloaded `Turns`: bounded to DRAW_BOUND / 1 probes.
    for w in workers.iter() {
        w.set_overloaded(true);
    }
    probes.set(0);
    let picked = loaded.pick_direct(draws_profile, pool_members, |state| {
        probes.set(probes.get() + 1);
        state.eligible()
    });
    assert_eq!(
        (picked, probes.get()),
        (None, DRAW_BOUND as usize),
        "exhausted random draws must probe at most DRAW_BOUND workers"
    );
    pool_members.rotation.0.store(0, atomic::Ordering::Relaxed);
    probes.set(0);
    let picked = loaded.pick_direct(turns_profile, pool_members, |state| {
        probes.set(probes.get() + 1);
        state.eligible()
    });
    assert_eq!((picked, probes.get()), (None, 1));
    assert_eq!(pool_members.rotation.0.load(atomic::Ordering::Relaxed), 0);
}

/// View-listed client headers must reuse the initial `ShownHeaders` snapshot on both
/// `states_key_at` (`RingKey` short path) and `Made::keys` (whole decision), distinguishing
/// valid UTF-8, invalid UTF-8, and absent headers without rereading the raw request.
#[test]
fn view_listed_client_header_reuses_snapshot_for_ring_and_whole_decision() {
    struct ClientFlip {
        first: Option<&'static [u8]>,
        second: Option<&'static [u8]>,
        proxy: Option<&'static [u8]>,
        reads: Cell<u32>,
    }
    impl HeaderRead for ClientFlip {
        fn header(&self, name: &str) -> Option<&[u8]> {
            match name {
                "x-tier" => Some(b"gold"),
                "x-proxy" => self.proxy,
                "x-client" => {
                    let n = self.reads.get();
                    self.reads.set(n + 1);
                    if n == 0 {
                        self.first
                    } else {
                        self.second
                    }
                }
                _ => None,
            }
        }
    }

    let spec_json = r#"{"apiVersion":"smg.policy/v1","generation":1,
        "view":{"headers":["x-tier","x-client"],
          "routing_key":{"sources":[
            {"header":"x-smg-routing-key"},
            {"header":"x-client","client":true},
            {"header":"x-proxy","client":true}]}},
        "profiles":{
          "gold":{"filter":["healthy","not-overloaded","not-tried"],"score":["consistent-hash"],"pick":"best"},
          "base":{"filter":["healthy","not-overloaded","not-tried"],"score":["consistent-hash"],"pick":"best"}},
        "bindings":[
          {"match":{"model":"*","header":{"name":"x-tier","values":["gold"]}},"profile":"gold"},
          {"match":{"model":"*"},"profile":"base"}]}"#;
    let doc: PolicySpec = serde_json::from_str(spec_json).expect("valid spec");
    let engine = hosted(engine_of(&doc));
    let members = PublishedList::new(pool(4));
    let call = Call::default();

    // 1. Valid `x-client` captured in snapshot then flipping to absent: `RingKey` short path
    // must keep the captured client key and defer to the ring decision (not random assignment).
    let flip_ring = ClientFlip {
        first: Some(b"10.0.0.1"),
        second: None,
        proxy: None,
        reads: Cell::new(0),
    };
    let req_ring = PlaceRequest {
        headers: &flip_ring,
        ..PlaceRequest::of(MODEL, WorkerLists::Single(members.lent()))
    };
    let made_ring = Made::asked(engine.loaded(), &req_ring, &call);
    let mut whole = None;
    let (pick, _) = decide(engine.loaded(), &made_ring, made_ring.plain(), &mut whole).expect("ok");
    assert!(
        pick.is_none() && whole.is_some(),
        "captured client key must defer RingKey binding to the whole ring decision"
    );
    assert_eq!(flip_ring.reads.get(), 1, "x-client must be read once");

    // 2. Whole-decision path with `made.headers` snapshotted: `Made::keys` keeps `client_key`.
    let flip_whole = ClientFlip {
        first: Some(b"10.0.0.1"),
        second: None,
        proxy: None,
        reads: Cell::new(0),
    };
    let req_whole = PlaceRequest {
        headers: &flip_whole,
        ..PlaceRequest::of(MODEL, WorkerLists::Single(members.lent()))
    };
    let made_whole = Made::asked(engine.loaded(), &req_whole, &call);
    let _ = made_whole.shown_unkeyed(engine.standing_spec());
    assert_ne!(
        made_whole.make(engine.standing_spec()).facts.client_key,
        0,
        "Made::keys must reuse captured client header instead of rereading absent"
    );
    assert_eq!(flip_whole.reads.get(), 1, "x-client must be read once");

    // 3. Invalid UTF-8 `x-client` captured in snapshot then flipping to absent: must still stop
    // client-key search before `x-proxy` without rereading `x-client`.
    let flip_invalid = ClientFlip {
        first: Some(&[0xFF, 0xFE]),
        second: None,
        proxy: Some(b"10.0.0.9"),
        reads: Cell::new(0),
    };
    let req_invalid = PlaceRequest {
        headers: &flip_invalid,
        ..PlaceRequest::of(MODEL, WorkerLists::Single(members.lent()))
    };
    let made_invalid = Made::asked(engine.loaded(), &req_invalid, &call);
    let _ = made_invalid.shown_unkeyed(engine.standing_spec());
    assert_eq!(
        made_invalid.make(engine.standing_spec()).facts.client_key,
        0,
        "captured non-UTF-8 client header must still stop search before x-proxy"
    );
    assert_eq!(flip_invalid.reads.get(), 1, "x-client must be read once");

    // 4. Absent `x-client` captured in snapshot then flipping to valid: falls through to `x-proxy`
    // without rereading `x-client`.
    let flip_absent = ClientFlip {
        first: None,
        second: Some(b"10.0.0.1"),
        proxy: Some(b"10.0.0.9"),
        reads: Cell::new(0),
    };
    let req_absent = PlaceRequest {
        headers: &flip_absent,
        ..PlaceRequest::of(MODEL, WorkerLists::Single(members.lent()))
    };
    let made_absent = Made::asked(engine.loaded(), &req_absent, &call);
    let _ = made_absent.shown_unkeyed(engine.standing_spec());
    assert_eq!(
        made_absent.make(engine.standing_spec()).facts.client_key,
        fingerprint(b"10.0.0.9"),
        "captured absent client header must fall through to x-proxy without rereading"
    );
    assert_eq!(flip_absent.reads.get(), 1, "x-client must be read once");
}

/// A scanning custom picker on the request-matched short path must be deferred before `pick_alone`
/// is invoked so it cannot scan the whole pool on an overloaded fleet.
#[test]
fn direct_short_path_defers_scanning_custom_picker_before_invoking_it() {
    #[derive(Debug)]
    struct ScanningPicker {
        alone_calls: Arc<AtomicU32>,
        probes: Arc<AtomicU32>,
        decisions: Arc<AtomicU32>,
    }
    impl Lifecycle for ScanningPicker {}
    impl Picker for ScanningPicker {
        fn name(&self) -> &'static str {
            "scanning"
        }
        fn refuses_by_reports(&self) -> bool {
            false
        }
        fn picks_alone(&self) -> bool {
            true
        }
        fn pick_alone(
            &self,
            pool: &PoolWord<'_>,
            keep: &mut dyn FnMut(usize) -> bool,
        ) -> Option<usize> {
            self.alone_calls.fetch_add(1, atomic::Ordering::Relaxed);
            (0..pool.rows).find(|&place| {
                self.probes.fetch_add(1, atomic::Ordering::Relaxed);
                keep(place)
            })
        }
        fn pick(
            &self,
            _: &RequestFacts<'_>,
            candidates: &[Candidate],
            kept: &[u32],
            _: &[f32],
            _: TieBand,
            out: &mut Targets,
        ) {
            self.decisions.fetch_add(1, atomic::Ordering::Relaxed);
            push_drawn(candidates, kept, out);
        }
    }

    let alone_calls = Arc::new(AtomicU32::new(0));
    let probes = Arc::new(AtomicU32::new(0));
    let decisions = Arc::new(AtomicU32::new(0));
    let (a_ref, p_ref, d_ref) = (
        Arc::clone(&alone_calls),
        Arc::clone(&probes),
        Arc::clone(&decisions),
    );
    let mut catalog = StageRegistry::builtin();
    catalog
        .picker("scanning", move || {
            Box::new(ScanningPicker {
                alone_calls: Arc::clone(&a_ref),
                probes: Arc::clone(&p_ref),
                decisions: Arc::clone(&d_ref),
            })
        })
        .expect("free picker name");

    let spec_json = r#"{"apiVersion":"smg.policy/v1","generation":1,
        "view":{"headers":["x-tier","x-talk"]},
        "profiles":{
          "gold":{"filter":["healthy","not-overloaded","not-tried"],"pick":"scanning"},
          "base":{"filter":["healthy","not-overloaded","not-tried"],"pick":"scanning"}},
        "sessions":{"sticky":{"sticky_header":"x-talk"}},
        "bindings":[
          {"match":{"model":"*","header":{"name":"x-tier","values":["gold"]}},"profile":"gold","sessions":"sticky"},
          {"match":{"model":"*"},"profile":"base","sessions":"sticky"}]}"#;
    let doc: PolicySpec = serde_json::from_str(spec_json).expect("valid spec");
    let applied = AppliedSpec::validate_in(&doc, &catalog, &[]).expect("validates");
    let engine = hosted(InProcess::new(applied));

    let workers = pool(64);
    for w in workers.iter() {
        w.set_overloaded(true);
    }
    let members = PublishedList::new(Arc::clone(&workers));
    let hdr = [("x-tier", "gold")];
    let req = PlaceRequest {
        headers: &hdr,
        ..PlaceRequest::of(MODEL, WorkerLists::Single(members.lent()))
    };
    let placed = engine.place(&req).expect("whole decision lifts overload");
    assert_eq!(placed.profile, "gold");
    assert_eq!(
        (
            alone_calls.load(atomic::Ordering::Relaxed),
            probes.load(atomic::Ordering::Relaxed),
            decisions.load(atomic::Ordering::Relaxed),
        ),
        (0, 0, 1),
        "custom picker without bounded-probe guarantee must defer before pick_alone"
    );
}

/// A bounded round-robin miss interleaved with another request claiming the next turn must not
/// rewind the rotation counter and replay that request's turn on fallback.
#[test]
fn bounded_round_robin_miss_does_not_replay_concurrent_turn() {
    let spec_json = r#"{"apiVersion":"smg.policy/v1","generation":1,
        "view":{"headers":["x-tier"]},
        "profiles":{
          "turns":{"filter":["healthy","not-overloaded","not-tried"],"pick":"round-robin"},
          "base":{"filter":["healthy","not-overloaded","not-tried"],"pick":"passthrough"}},
        "bindings":[
          {"match":{"model":"*","header":{"name":"x-tier","values":["turns"]}},"profile":"turns"},
          {"match":{"model":"*"},"profile":"base"}]}"#;
    let doc: PolicySpec = serde_json::from_str(spec_json).expect("valid spec");
    let engine = hosted(engine_of(&doc));
    let loaded = engine.loaded();

    let hdr = shown(&loaded.document.spec, &[("x-tier", "turns")], |_| None);
    let facts = RequestFacts {
        model: MODEL,
        phase: Phase::Single,
        headers: hdr.as_slice(),
        ..RequestFacts::default()
    };
    let turns_profile = loaded
        .document
        .spec
        .engine()
        .drawn_profile_of(&facts)
        .0
        .expect("turns profile");

    let workers = pool(3);
    workers[0].set_overloaded(true);
    let published = PublishedList::new(Arc::clone(&workers));
    let pool_members = loaded.members_of(published.lent());
    pool_members.rotation.0.store(0, atomic::Ordering::Relaxed);

    let interleaved = Cell::new(false);
    let b_pick = Cell::new(None);
    let a_pick = loaded.pick_direct(turns_profile, pool_members, |state| {
        if !interleaved.replace(true) {
            if pool_members.rotation.0.load(atomic::Ordering::Relaxed) == 0 {
                pool_members.rotation.0.store(1, atomic::Ordering::Relaxed);
            }
            b_pick.set(loaded.pick_direct(turns_profile, pool_members, |s| s.eligible()));
        }
        state.eligible()
    });
    assert_eq!((a_pick, b_pick.get()), (None, Some(1)));
    assert_eq!(
        pool_members.rotation.0.load(atomic::Ordering::Relaxed),
        2,
        "refused bounded round-robin turn must not rewind B's committed turn"
    );

    // Forced whole-decision fallback takes turn 2 (worker 2), never replaying B's turn 1.
    let turns_hdr = [("x-tier", "turns")];
    let turns_req = PlaceRequest {
        headers: &turns_hdr,
        ..PlaceRequest::of(MODEL, WorkerLists::Single(published.lent()))
    };
    let call = Call::default();
    let made = Made::asked(loaded, &turns_req, &call);
    let mut whole = None;
    let (pick, _) = decide(loaded, &made, None, &mut whole).expect("decided");
    assert!(pick.is_none());
    let (outcome, _) = whole.expect("whole-decision fallback must run");
    let decided = picked(&outcome.decision).expect("fallback places on worker 2");
    assert_eq!(
        decided.targets.first().expect("target").position,
        2,
        "fallback must pick worker 2 rather than replaying B's worker 1"
    );
    assert_eq!(pool_members.rotation.0.load(atomic::Ordering::Relaxed), 3);

    // Contended eligible turn: CAS failure defers without decrementing the counter.
    workers[0].set_overloaded(false);
    pool_members.rotation.0.store(0, atomic::Ordering::Relaxed);
    let contended = Cell::new(false);
    let winner = Cell::new(None);
    let loser = loaded.pick_direct(turns_profile, pool_members, |state| {
        if !contended.replace(true) {
            winner.set(loaded.pick_direct(turns_profile, pool_members, |s| s.eligible()));
        }
        state.eligible()
    });
    assert_eq!((loser, winner.get()), (None, Some(0)));
    assert_eq!(
        pool_members.rotation.0.load(atomic::Ordering::Relaxed),
        1,
        "contended CAS failure must leave the winner's committed turn intact"
    );
}

/// A header-matched round-robin profile whose whole decision does not draw the list turn
/// (`!engine.draws_turn(profile)`, such as `round-robin` with the prefill-only `bucket` scorer)
/// must advance `rotation.0` directly in `pick_direct` so a refused turn does not pin later
/// requests to the unavailable worker and concurrent callers receive distinct turns.
#[test]
fn pick_direct_round_robin_without_draws_turn_advances_on_refusal_and_contention() {
    let spec_json = r#"{"apiVersion":"smg.policy/v1","generation":1,
        "view":{"headers":["x-tier"]},
        "profiles":{
          "turns_bucket":{
            "filter":["healthy","not-overloaded","not-tried"],
            "score":["bucket"],
            "pick":"round-robin"},
          "base":{"filter":["healthy","not-overloaded","not-tried"],"pick":"passthrough"}},
        "bindings":[
          {"match":{"model":"*","header":{"name":"x-tier","values":["turns"]}},"profile":"turns_bucket"},
          {"match":{"model":"*"},"profile":"base"}]}"#;
    let doc: PolicySpec = serde_json::from_str(spec_json).expect("valid spec");
    let engine = hosted(engine_of(&doc));
    let loaded = engine.loaded();

    let hdr = shown(&loaded.document.spec, &[("x-tier", "turns")], |_| None);
    let facts = RequestFacts {
        model: MODEL,
        phase: Phase::Single,
        headers: hdr.as_slice(),
        ..RequestFacts::default()
    };
    let turns_profile = loaded
        .document
        .spec
        .engine()
        .drawn_profile_of(&facts)
        .0
        .expect("turns_bucket profile");
    assert!(
        !loaded.document.spec.engine().draws_turn(turns_profile),
        "bucket scorer prevents draws_turn so whole decisions do not touch rotation.0"
    );

    let workers = pool(3);
    workers[0].set_overloaded(true);
    let published = PublishedList::new(Arc::clone(&workers));
    let pool_members = loaded.members_of(published.lent());
    pool_members.rotation.0.store(0, atomic::Ordering::Relaxed);

    let turns_hdr = [("x-tier", "turns")];
    let req = PlaceRequest {
        headers: &turns_hdr,
        ..PlaceRequest::of(MODEL, WorkerLists::Single(published.lent()))
    };
    let call = Call::default();

    // First request probes overloaded worker 0, falls back to whole decision, and advances rotation.
    let made1 = Made::asked(loaded, &req, &call);
    let mut whole1 = None;
    let (pick1, _) = decide(loaded, &made1, made1.plain(), &mut whole1).expect("decided");
    assert!(pick1.is_none());
    let (outcome1, _) = whole1.expect("refused turn falls back to whole decision");
    let decided1 = picked(&outcome1.decision).expect("fallback picks a ready worker");
    assert_eq!(loaded.label_at(decided1.trace.profile), "turns_bucket");
    assert_eq!(
        decided1.trace.survivors.get(),
        Some(2),
        "refused turn must run the whole-decision filter pass over the two ready workers"
    );
    assert_ne!(decided1.targets.first().expect("target").position, 0);
    assert_eq!(
        pool_members.rotation.0.load(atomic::Ordering::Relaxed),
        1,
        "refused !draws_turn pick must advance rotation.0"
    );

    // Next request probes worker 1 and stays on the noted direct short path (no pool scan).
    let made2 = Made::asked(loaded, &req, &call);
    let mut whole2 = None;
    let (pick2, _) = decide(loaded, &made2, made2.plain(), &mut whole2).expect("decided");
    assert!(
        pick2.is_none(),
        "bucket listens to leases so direct picks note into whole"
    );
    let (outcome2, _) = whole2.expect("noted direct pick writes outcome");
    let decided2 = picked(&outcome2.decision).expect("direct pick names worker 1");
    assert_eq!(decided2.targets.first().expect("target").position, 1);
    assert_eq!(
        decided2.trace.survivors.get(),
        None,
        "next request must stay on the direct short path without scanning survivors"
    );
    assert_eq!(pool_members.rotation.0.load(atomic::Ordering::Relaxed), 2);

    // Contended eligible turns claim distinct slots without deferring or repeating the winner.
    workers[0].set_overloaded(false);
    pool_members.rotation.0.store(0, atomic::Ordering::Relaxed);
    let interleaved = Cell::new(false);
    let b_pick = Cell::new(None);
    let a_pick = loaded.pick_direct(turns_profile, pool_members, |state| {
        if !interleaved.replace(true) {
            b_pick.set(loaded.pick_direct(turns_profile, pool_members, |s| s.eligible()));
        }
        state.eligible()
    });
    assert_eq!(
        (a_pick, b_pick.get()),
        (Some(0), Some(1)),
        "contended !draws_turn calls must take distinct turns directly"
    );
    assert_eq!(pool_members.rotation.0.load(atomic::Ordering::Relaxed), 2);
}

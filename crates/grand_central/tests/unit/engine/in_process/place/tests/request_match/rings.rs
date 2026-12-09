//! The cases of a hash ring in a document one of whose bindings matches by
//! a fact of the request. What makes a request states its heads' places on
//! the ring its caller lends by the model's first profile that reads a
//! ring, for every request of the model: a binding whose profile reads the
//! ring walks it, and a request that a profile with no ring decides reads
//! none of the places. A shadow that reads the ring is lent it inside its
//! own run. A ring's profile stands beside one that reads who holds a
//! prompt. The cases of two profiles that read a ring stand in
//! `second_ring.rs`.
//!
//! A ring's profile may place by the routing key's own text. Its key is
//! the request's own binding's, in a host that keys a request by that
//! binding, and what makes a request states that key's place on a lent
//! ring. Beside a second binding whose profile places by a prompt's heads,
//! each request is stated the place its own binding's profile reads.

use super::{
    super::lent_ring_shadows::Walked,
    sessions::{keyed_by_binding, moved, Host},
    *,
};

/// A lent ring whose one owner is `owner`, with a count of its walks.
pub(super) fn owned_by(owner: &Arc<dyn Worker>) -> Walked {
    Walked(Lent(vec![owner.url().to_owned()]), AtomicU32::new(0))
}

/// How often `ring` was walked.
pub(super) fn walks(ring: &Walked) -> u32 {
    ring.1.load(atomic::Ordering::Relaxed)
}

/// A document of two profiles: `ring`, which places by a prompt's heads on
/// a hash ring, and `idle`, which takes the worker with the fewest
/// requests. Prompts of 512 tokens or more are the first binding's, stated
/// by `long`, and every other request is `idle`'s.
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

/// The worker a prompt of `tokens` token ids is placed on, by its place in
/// `list`, with `ring` lent.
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

/// The profile that reads the ring walks the ring its request's caller
/// lends, beside a match on the request: a long prompt is placed on the
/// lent ring's owner, though that worker holds two requests and the other
/// holds none. A short prompt is the other binding's. It is stated the
/// same places, its profile reads none, and the lent ring is walked no
/// more: it takes the idle worker.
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

/// A shadow that reads the ring is lent it beside a match on the request,
/// as under one binding: the long prompts' binding decides by `idle` and
/// names `ring` as its shadow. The live decision takes the idle worker.
/// The shadow is stated its own heads' places inside its run, walks the
/// lent ring to its owner, and is counted under its binding as another
/// target. A short prompt's binding names no shadow: nothing more is
/// walked, and nothing is counted.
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
    // Agreed, another target, another outcome, skipped.
    assert_eq!(engine.shadow_kinds(0), [0, 1, 0, 0]);
    assert_eq!(placed_on(engine, &list, &ring, 64), Some(1));
    assert_eq!(walks(&ring), walked, "a short prompt asks no shadow's ring");
    assert_eq!(engine.shadow_kinds(0), [0, 1, 0, 0]);
    assert_eq!(engine.shadow_kinds(1), [0; 4]);
}

/// One profile that reads the ring and one that reads who holds a prompt
/// decide one model's requests side by side. Here the cache-aware policy
/// takes prompts of 128 tokens or more, and the profile of the prefix ring
/// takes the rest. A long prompt is named its holders: sent again it goes
/// to the worker that was sent it, and the lent ring is not walked for it.
/// A short prompt goes to the lent ring's owner.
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
    // A long prompt is the cache-aware profile's: its next request goes to
    // the worker that was sent it, which holds it. No ring is walked.
    let long: Vec<u32> = (0..256).collect();
    let (profile, holder, first) = place(&long);
    assert_eq!((profile, first), (held.as_str(), 0));
    let (_, again, blocks) = place(&long);
    assert_eq!(again, holder);
    assert_ne!(blocks, 0);
    assert_eq!(walks(&lent), 0, "a request the holders' profile decides");
    // A short prompt is the ring's: it goes to the lent ring's owner.
    let (profile, id, _) = place(&long[..64]);
    assert_eq!((profile, id), ("ring", worker_id(list[3].as_ref())));
    assert_ne!(walks(&lent), 0, "the ring's profile walks the lent ring");
}

/// A document of three profiles: `ring`, whose hash ring places by the
/// routing key's own text, `turns`, which takes the next worker in
/// rotation, and `idle`, which takes the worker with the fewest requests.
/// Prompts of eight token ids or more are the first binding's, decided by
/// `ring` and keyed by the header `x-talk`. Every other request is the
/// second binding's, decided by `rest` and keyed by the header `x-chat`.
fn by_key_ring(rest: &str) -> PolicySpec {
    let text = format!(
        r#"{{"apiVersion":"smg.policy/v1","generation":1,"explain":{{"sample":1}},
            "view":{{"headers":["x-talk","x-chat"]}},
            "profiles":{{
              "idle":{{"filter":["healthy"],"score":["least-requests"],"pick":"best"}},
              "ring":{{"filter":["healthy"],"score":["consistent-hash"],"pick":"best"}},
              "turns":{{"filter":["healthy"],"pick":"round-robin"}}}},
            "bindings":[
              {{"match":{{"model":"*","prompt_tokens":{{"min":8}}}},"profile":"ring",
                "routing_key":{{"sources":[{{"header":"x-talk"}}]}}}},
              {{"match":{{"model":"*"}},"profile":"{rest}",
                "routing_key":{{"sources":[{{"header":"x-chat"}}]}}}}]}}"#
    );
    serde_json::from_str(&text).expect("a well-formed document")
}

/// A hash ring that places by the routing key stands beside a match on the
/// request, in a host that keys a request by the request's own binding. A
/// long prompt is the ring's. Its key is read in its own binding's header,
/// and every turn of one key goes to one worker: the worker the same
/// profile takes for that key under a document of one binding. The keys
/// spread over the list. The other binding's header is no key of a long
/// prompt. A short prompt is the other binding's: it names its own key and
/// takes the list's turns.
#[test]
fn a_ring_by_the_routing_key_places_by_the_key_of_the_binding_that_takes_the_request() {
    let stock = StageRegistry::builtin;
    let host = Host::of(keyed_by_binding(&by_key_ring("turns"), stock()));
    // The same profile under one binding, which asks nothing of the request.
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
    // The other binding's header is no key of a long prompt.
    for (_, key, at) in host.four(8, &[("x-chat", "c-1")]) {
        assert_eq!((key, at), (None, Some(0)));
    }
    // A short prompt names its own binding's key and takes turns.
    let short = host.four(7, &[("x-talk", "t-1"), ("x-chat", "c-1")]);
    assert!(moved(&short), "{short:?}");
    for (_, key, at) in short {
        assert_eq!((key.as_deref(), at), (Some("c-1"), Some(1)));
    }
}

/// [`Lent`], with the keys it was asked the place of and a count of its
/// walks.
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

/// Over a ring its caller lends, what makes a request states where the
/// request's key stands on it, and the key is its own binding's. The
/// lender is asked the place of a long prompt's `x-talk` value, never of
/// its `x-chat` value, and no head's. The ring's profile walks the lent
/// ring to its owner, though that worker holds two requests and the other
/// holds none. A short prompt is stated the place of its own key, by the
/// model's word. Its profile reads none: the lent ring is walked no more,
/// and the request takes the idle worker.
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

/// A ring by the routing key and a ring by a prompt's heads decide one
/// model's requests side by side, in a host that keys a request by the
/// request's own binding. A long prompt is `ring`'s: the lender is asked
/// where its `x-talk` value stands, and about no head. A short prompt is
/// `near`'s, which places by a head of sixteen tokens. It carries no value
/// of its own binding's header, so its one head is its prompt's: the
/// lender is asked where a head stands, and never where the other
/// binding's key does. Each walks the lent ring to its owner, though that
/// worker holds two requests and the other holds none.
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

/// A shadow whose ring places by the routing key is lent the ring beside a
/// match on the request, as under one binding. The long prompts' binding
/// decides by `idle` and names `ring` as its shadow. The live decision
/// takes the idle worker. The shadow is stated its own key's place inside
/// its run, by the key of the binding that takes the request, walks the
/// lent ring to its owner, and is counted under its binding as another
/// target. A short prompt's binding names no shadow: the lender is asked
/// nothing more, and nothing is counted.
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
    // Agreed, another target, another outcome, skipped.
    assert_eq!(engine.shadow_kinds(0), [0, 1, 0, 0]);
    assert_eq!(placed(7), Some(1));
    assert_eq!(*ring.1.lock(), ["t-1"], "a short prompt asks no place");
    assert_eq!(walks(), walked, "a short prompt asks no shadow's ring");
    assert_eq!(engine.shadow_kinds(0), [0, 1, 0, 0]);
    assert_eq!(engine.shadow_kinds(1), [0; 4]);
}

/// Over the stock catalog a request's key is read by its model, so the
/// bindings one request can be taken by name one key: here a sessions rule
/// that reads `x-talk`, stated alike on both. A ring by the routing key
/// stands there too. A long prompt's first turn goes where the same
/// profile sends that key under a document of one binding, and its rule
/// pins it there.
#[test]
fn a_ring_by_the_routing_key_places_the_one_key_a_models_bindings_name_alike() {
    const BY_TALK: &str = r#"{"sticky_header":"x-talk"}"#;
    let ruled = |bindings: usize| {
        let mut document = by_key_ring("turns");
        document.bindings.truncate(bindings);
        let rule = serde_json::from_str(BY_TALK).expect("a sessions rule");
        document.sessions.insert("sticky".to_owned(), rule);
        for binding in &mut document.bindings {
            binding.routing_key = None;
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

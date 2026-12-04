//! The cases of a hash ring in a document one of whose bindings matches by
//! a fact of the request. What makes a request states its heads' places on
//! the ring its caller lends by the model's one profile that reads a ring,
//! for every request of the model: the binding whose profile reads the
//! ring walks it, and a request another binding takes reads none of the
//! places. A shadow that reads the ring is lent it inside its own run. The
//! ring's profile stands beside one that reads who holds a prompt.

use super::{super::lent_ring_shadows::Walked, *};

/// A lent ring whose one owner is `owner`, with a count of its walks.
fn owned_by(owner: &Arc<dyn Worker>) -> Walked {
    Walked(Lent(vec![owner.url().to_owned()]), AtomicU32::new(0))
}

/// How often `ring` was walked.
fn walks(ring: &Walked) -> u32 {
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
    let held = rest.profile.clone().expect("the preset's profile");
    document.bindings[0].matcher.prompt_tokens = serde_json::from_str(r#"{"min":128}"#).ok();
    assert!(document.bindings[0].matcher.prompt_tokens.is_some());
    document.bindings.push(rest);
    document.bindings[1].profile = Some("ring".to_owned());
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

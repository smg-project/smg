//! The cases of a request placed under a document one of whose bindings
//! matches by a fact of the request: the call makes the request, and the
//! binding the request resolves to decides it and names its kept record.

use super::*;
use crate::engine::{framework::InTheWay, view::fingerprint};

mod sessions;

/// Prompts of eight tokens or more under `long`, every other request
/// under `short`, with every decision kept as a sample.
fn by_size() -> &'static InProcess {
    let text = r#"{"apiVersion":"smg.policy/v1","generation":1,"explain":{"sample":1},
        "profiles":{
          "long":{"filter":["healthy","not-tried"],"score":["least-requests"],"pick":"best"},
          "short":{"filter":["healthy","not-overloaded","not-tried"],"pick":"round-robin"}},
        "bindings":[
          {"match":{"model":"*","prompt_tokens":{"min":8}},"profile":"long"},
          {"match":{"model":"*"},"profile":"short"}]}"#;
    let document: PolicySpec = serde_json::from_str(text).expect("a well-formed document");
    hosted(engine_of(&document))
}

/// A request is placed by the binding its prompt's size names: by its
/// count of token ids, and by its text's bytes over four where it states
/// text alone. A request that states no prompt has the size zero. The
/// second binding's profile would be picked alone under a document that
/// states no request field: here the call makes each request, and its
/// place says so. The record kept of a decision names the binding the
/// request resolved to.
#[test]
fn a_request_is_placed_by_the_binding_its_prompt_size_names() {
    let engine = by_size();
    assert_eq!(
        engine.spec().place_for(MODEL, Phase::Single),
        Place::NotAlone {
            profile: "long",
            in_the_way: InTheWay::RequestMatch
        }
    );
    let list = pool(4);
    let members = PublishedList::new(Arc::clone(&list));
    let placed_by = |prompt: Prompt<'_>, id: &str| {
        let request = PlaceRequest {
            prompt,
            request_id: Some(id),
            ..PlaceRequest::of(MODEL, WorkerLists::Single(members.lent()))
        };
        let profile = engine.place(&request).expect("a placement").profile;
        let record = engine
            .explained(id.as_bytes())
            .expect("the decision is kept");
        (profile, record.binding)
    };
    let tokens = |tokens| Prompt {
        tokens: Some(tokens),
        ..Prompt::NONE
    };
    let text = |text| Prompt {
        text: Some(text),
        ..Prompt::NONE
    };
    assert_eq!(placed_by(tokens(&[7; 7]), "seven"), ("short", Some(1)));
    assert_eq!(placed_by(tokens(&[7; 8]), "eight"), ("long", Some(0)));
    let (under, at) = ("x".repeat(31), "x".repeat(32));
    assert_eq!(placed_by(text(&under), "text-31"), ("short", Some(1)));
    assert_eq!(placed_by(text(&at), "text-32"), ("long", Some(0)));
    assert_eq!(placed_by(Prompt::NONE, "none"), ("short", Some(1)));
}

/// A request is placed by the binding its tenant, its priority band or a
/// header of it names, as its host states each one: the tenant by its
/// text, or by its fingerprint where the host holds that alone, the band
/// by its number, and the header among the request's own. A request that
/// states none of the three falls to the last binding. The host is one
/// that states a tenant and a band.
#[test]
fn a_request_is_placed_by_the_binding_its_tenant_band_or_header_names() {
    let text = r#"{"apiVersion":"smg.policy/v1","generation":1,"explain":{"sample":1},
        "view":{"headers":["x-tier"]},
        "profiles":{
          "reserved":{"filter":["healthy","not-tried"],"score":["least-requests"],"pick":"best"},
          "shared":{"filter":["healthy","not-overloaded","not-tried"],"pick":"round-robin"}},
        "bindings":[
          {"match":{"model":"*","tenant":"acme"},"profile":"reserved"},
          {"match":{"model":"*","header":{"name":"x-tier","values":["gold"]}},
           "profile":"reserved"},
          {"match":{"model":"*","priority":{"min":10}},"profile":"reserved"},
          {"match":{"model":"*"},"profile":"shared"}]}"#;
    let document: PolicySpec = serde_json::from_str(text).expect("a well-formed document");
    // The host states each request's tenant and its band, and its catalog
    // says so: the two fields validate over no other.
    let catalog = StageRegistry::builtin()
        .stating_tenants()
        .stating_priorities();
    let applied = AppliedSpec::validate_in(&document, &catalog, &[]);
    let engine = hosted(InProcess::new(applied.expect("the document validates")));
    let list = pool(4);
    let members = PublishedList::new(Arc::clone(&list));
    let placed = |tenant: Option<&str>, priority: i32, headers: &dyn HeaderRead, id: &str| {
        let request = PlaceRequest {
            tenant,
            priority,
            headers,
            request_id: Some(id),
            ..PlaceRequest::of(MODEL, WorkerLists::Single(members.lent()))
        };
        let profile = engine.place(&request).expect("a placement").profile;
        let record = engine
            .explained(id.as_bytes())
            .expect("the decision is kept");
        (profile, record.binding)
    };
    let (gold, bronze) = ([("x-tier", "gold")], [("x-tier", "bronze")]);
    assert_eq!(placed(Some("acme"), 0, &(), "acme"), ("reserved", Some(0)));
    assert_eq!(placed(Some("other"), 0, &(), "other"), ("shared", Some(3)));
    assert_eq!(placed(None, 0, &gold, "gold"), ("reserved", Some(1)));
    assert_eq!(placed(None, 0, &bronze, "bronze"), ("shared", Some(3)));
    assert_eq!(placed(None, 10, &(), "band-10"), ("reserved", Some(2)));
    assert_eq!(placed(None, 9, &(), "band-9"), ("shared", Some(3)));
    assert_eq!(placed(None, 0, &(), "plain"), ("shared", Some(3)));

    // A host that holds a tenant's fingerprint alone states that: the
    // tenant's binding takes the request as it takes the text, and another
    // fingerprint is not its. Where a request states both, the text is the
    // one read.
    let by_hash = |tenant: Option<&str>, tenant_hash: u64| {
        let request = PlaceRequest {
            tenant,
            tenant_hash,
            ..PlaceRequest::of(MODEL, WorkerLists::Single(members.lent()))
        };
        engine.place(&request).expect("a placement").profile
    };
    let acme = fingerprint(b"acme");
    assert_eq!(by_hash(None, acme), "reserved");
    assert_eq!(by_hash(None, acme ^ 1), "shared");
    assert_eq!(by_hash(Some("other"), acme), "shared");
}

/// One profile of a document that matches by a fact of the request may
/// read who holds a prompt: here the cache-aware policy takes prompts of
/// 128 tokens or more, and a profile that reads no holder takes the rest.
/// A request the first decides is named its holders: its prompt's next
/// request goes to the worker that was sent it, and the pick states what
/// that worker holds. A request the other decides is stated nothing, and
/// nothing is kept of where its prompt went: its requests go round the
/// list, and a longer prompt that begins with it reads a miss.
#[test]
fn a_request_is_named_its_holders_under_the_binding_whose_profile_reads_them() {
    use crate::engine::{
        decision::{Overlap, OverlapSource},
        in_process::single::tests::keyed_by_block,
    };

    let mut document = PolicySpec::preset("cache_aware").expect("a built-in preset");
    document.generation = 1;
    let mut document = keyed_by_block(document);
    let plain = r#"{"filter":["healthy"],"pick":"round-robin"}"#;
    let plain = serde_json::from_str(plain).expect("a profile");
    document.profiles.insert("plain".to_owned(), plain);
    let aware = document.bindings[0].clone();
    let held = aware.profile.clone().expect("the preset's profile");
    document.bindings[0].matcher.prompt_tokens = serde_json::from_str(r#"{"min":128}"#).ok();
    assert!(document.bindings[0].matcher.prompt_tokens.is_some());
    document.bindings.push(aware);
    document.bindings[1].profile = Some("plain".to_owned());
    let engine = hosted(engine_of(&document));

    let list = pool(4);
    let members = PublishedList::new(Arc::clone(&list));
    let place = |tokens: &[u32]| {
        let prompt = Prompt {
            tokens: Some(tokens),
            ..Prompt::NONE
        };
        let request = PlaceRequest {
            prompt,
            ..PlaceRequest::of(MODEL, WorkerLists::Single(members.lent()))
        };
        let placed = engine.place(&request).expect("a placement");
        (placed.profile, placed.id(), placed.overlap)
    };
    let miss = |overlap: Overlap| {
        assert_ne!(overlap.of, 0, "a miss is stated of the request's blocks");
        let none = Overlap {
            of: overlap.of,
            ..Overlap::NONE
        };
        assert_eq!(overlap, none);
    };

    let long: Vec<u32> = (0..256).collect();
    let (profile, holder, first) = place(&long);
    assert_eq!(profile, held);
    miss(first);
    let all = Overlap {
        blocks: first.of,
        source: OverlapSource::Predictor,
        ..first
    };
    assert_eq!(place(&long), (profile, holder, all));

    // Under the other binding: nothing is stated, and one prompt's four
    // requests go round the four workers.
    let short: Vec<u32> = (1_000..1_064).collect();
    let mut took = BTreeSet::new();
    for _ in 0..4 {
        let (profile, id, overlap) = place(&short);
        assert_eq!((profile, overlap), ("plain", Overlap::NONE));
        took.insert(id);
    }
    assert_eq!(took.len(), 4);

    // The record learned nothing of it: a long prompt that begins with it
    // reads a miss, and the first long prompt is still its holder's.
    let grown: Vec<u32> = (1_000..1_256).collect();
    let (profile, _, overlap) = place(&grown);
    assert_eq!(profile, held);
    miss(overlap);
    assert_eq!(place(&long), (profile, holder, all));
}

/// A canary stands beside a binding that matches by the request, and
/// decides a share of that binding's requests. Here prompts of eight
/// tokens or more are the first binding's, whose canary takes half of
/// them, and every other request is the second's, which names none. The
/// call gives each request a seed of its own, and no session key stands
/// under such a document: each long prompt is drawn anew, about half fall
/// to the canary, and one prompt sent again may change sides. The
/// placement names the profile that decided, and the kept record the
/// binding the request resolved to. No short prompt is the canary's.
#[test]
fn a_canary_beside_a_request_match_takes_a_share_of_its_bindings_requests() {
    let text = r#"{"apiVersion":"smg.policy/v1","generation":1,"explain":{"sample":1},
        "profiles":{
          "long":{"filter":["healthy","not-tried"],"score":["least-requests"],"pick":"best"},
          "next":{"filter":["healthy","not-tried"],"pick":"random"},
          "short":{"filter":["healthy","not-overloaded","not-tried"],"pick":"round-robin"}},
        "bindings":[
          {"match":{"model":"*","prompt_tokens":{"min":8}},"profile":"long",
           "canary":{"profile":"next","percent":50}},
          {"match":{"model":"*"},"profile":"short"}]}"#;
    let document: PolicySpec = serde_json::from_str(text).expect("a well-formed document");
    let engine = hosted(engine_of(&document));
    let list = pool(4);
    let members = PublishedList::new(Arc::clone(&list));
    let placed_by = |tokens: &[u32], id: &str| {
        let prompt = Prompt {
            tokens: Some(tokens),
            ..Prompt::NONE
        };
        let request = PlaceRequest {
            prompt,
            request_id: Some(id),
            ..PlaceRequest::of(MODEL, WorkerLists::Single(members.lent()))
        };
        let profile = engine.place(&request).expect("a placement").profile;
        let record = engine
            .explained(id.as_bytes())
            .expect("the decision is kept");
        (profile, record.binding)
    };
    let mut taken = 0;
    for at in 0..400 {
        let (profile, binding) = placed_by(&[7; 8], &format!("long-{at}"));
        assert_eq!(binding, Some(0), "request {at}");
        assert!(
            ["long", "next"].contains(&profile),
            "request {at}: {profile}"
        );
        taken += u32::from(profile == "next");
        let short = placed_by(&[7; 7], &format!("short-{at}"));
        assert_eq!(short, ("short", Some(1)), "request {at}");
    }
    assert!(
        (150..=250).contains(&taken),
        "{taken} of 400 at a share of 50"
    );
}

/// A limit of record. A request that states a route's rule, of a model
/// whose first binding asks a fact of the request, is not held ahead of
/// its first decision. The picker's word of its turns is read by the
/// model alone, and no one profile is such a model's. So its rule is
/// asked of its decision's targets in their order, under the binding
/// whose picker takes turns too, and the fault the hold cures stands for
/// it. This case holds the fault as it stands: over three workers with
/// the first refused, 600 such requests go 0, 400 and 200, where a
/// document that states no request field sends them 300 and 300. The
/// worker behind the refused one takes that worker's turns too. The rule
/// is asked of the workers the decisions name and of no other: once for a
/// turn of a worker it takes, and twice for a turn of the refused one.
///
/// The cure finds the request's own binding ahead of the hold, by facts
/// of the request made once. The piece that brings it turns this case.
#[test]
fn a_ruled_request_of_a_model_bound_by_a_request_fact_is_not_held_ahead() {
    let engine = by_size();
    let list = pool(3);
    let members = PublishedList::new(Arc::clone(&list));
    let refused = worker_id(list[0].as_ref());
    let asked = Cell::new(0_u32);
    let admits = |worker: &dyn Worker| {
        asked.set(asked.get() + 1);
        worker_id(worker) != refused
    };
    // A request with no prompt is the second binding's, whose picker
    // takes turns.
    let request = PlaceRequest {
        admits: Some(&admits),
        ..PlaceRequest::of(MODEL, WorkerLists::Single(members.lent()))
    };
    let mut shares = [0; 3];
    for _ in 0..600 {
        let placement = engine.place(&request).expect("a placement");
        assert_eq!(placement.profile, "short");
        let placed = |worker| Arc::ptr_eq(worker, &placement.worker);
        shares[list.iter().position(placed).expect("a worker of the list")] += 1;
    }
    assert_eq!(shares, [0, 400, 200]);
    assert_eq!(asked.get(), 800, "the list is never asked");
}

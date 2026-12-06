//! The cases of a frame whose model's binding holds its workers to labels
//! (`match.labels`): the served decision is made among the workers whose
//! registrations carry them, a single request's and a pair's.

use super::*;
use crate::service::controller::Controller;

/// A ready single worker of [`MODEL`] named `name`, whose registration
/// carries `tier` under the label of that name.
fn of_tier(store: &MemoryStore, objects: &Objects<Members>, name: &str, tier: &str) -> WorkerId {
    let key = format!("http://{name}:8000");
    let facts = WorkerFacts {
        key: key.clone(),
        engine: key,
        incarnation: 1,
        role: Role::Single,
        models: vec![MODEL.to_owned()],
        dp_size: 1,
        max_running: Some(4),
        labels: [("tier".to_owned(), tier.to_owned())].into(),
        ..WorkerFacts::default()
    };
    written_ready(store, objects, facts)
}

/// The document of generation `generation` whose one binding holds every
/// request to the workers of `tier`, as a controller's store applies it:
/// validated over the catalog a controller serves, which says of itself
/// that it holds a binding's labels.
fn held_to(tier: &str, generation: u64) -> AppliedSpec {
    let text = format!(
        r#"{{"apiVersion":"smg.policy/v1","generation":{generation},
            "view":{{"labels":["tier={tier}"]}},
            "profiles":{{"turns":{{"filter":["healthy"],"pick":"round-robin"}}}},
            "bindings":[
              {{"match":{{"model":"*","labels":["tier={tier}"]}},"profile":"turns"}}]}}"#
    );
    let document: PolicySpec = serde_json::from_str(&text).expect("a well-formed document");
    staged(
        &document,
        &Controller::served_catalog(StageRegistry::builtin()),
    )
}

/// A frame of a model whose binding lists labels is answered workers that
/// carry them and no other. Over two workers of each of two tiers, 48
/// frames name the two of the binding's tier, alternates too. Under a
/// document whose binding asks a tier no worker carries, the frame is shed
/// with no endpoint under the engine's own name for the labels.
#[test]
fn a_frame_is_decided_among_the_workers_that_carry_its_bindings_labels() {
    let store = Arc::new(MemoryStore::new());
    let objects = holder(&store);
    let gold = ["g0", "g1"].map(|name| of_tier(&store, &objects, name, "gold"));
    for name in ["s0", "s1"] {
        of_tier(&store, &objects, name, "silver");
    }
    let applied = store.apply(held_to("gold", 1));
    applied.expect("above the unbound start");
    let now = Instant::now();
    let decided = |id: u8| {
        let frame = frame_for(MODEL, id, u64::from(id));
        served(&store, &objects, frame, GATEWAY, (now, now), None)
    };
    let mut named = BTreeSet::new();
    for id in 1..=48 {
        let decision = decided(id);
        let pick = decision.pick().expect("a pick");
        named.extend(pick.targets.as_slice().iter().map(|target| target.id));
    }
    assert_eq!(named, BTreeSet::from(gold));

    let applied = store.apply(held_to("bronze", 2));
    applied.expect("the next generation");
    let shed = shed_of(&decided(49));
    assert_eq!(shed, Some((ShedReason::NoEndpoints, "binding-labels")));
}

/// A ready member `name` of [`PAIRED`] on `role`'s side, on the HTTP wire,
/// whose registration carries `tier` under the label of that name.
fn side_of_tier(
    store: &MemoryStore,
    objects: &Objects<Members>,
    (name, role): (&str, Role),
    tier: &str,
) -> WorkerId {
    let key = format!("http://{name}:8000");
    let facts = WorkerFacts {
        key: key.clone(),
        engine: key,
        incarnation: 1,
        role,
        wire_modes: WireModes::HTTP,
        models: vec![PAIRED.to_owned()],
        dp_size: 1,
        max_running: Some(4),
        labels: [("tier".to_owned(), tier.to_owned())].into(),
        ..WorkerFacts::default()
    };
    written_ready(store, objects, facts)
}

/// The pair plan's document of generation `generation` whose pair binding
/// holds its workers to those of `tier`, each side by a seeded draw, as a
/// controller's store applies it.
fn pair_held_to(tier: &str, generation: u64) -> AppliedSpec {
    let text = format!(
        r#"{{"apiVersion":"smg.policy/v1","generation":{generation},
            "view":{{"labels":["tier={tier}"]}},
            "profiles":{{
              "prefills":{{"filter":["healthy"],"pick":"random"}},
              "decodes":{{"filter":["healthy"],"pick":"random"}}}},
            "bindings":[
              {{"match":{{"phase":["prefill","decode"],"labels":["tier={tier}"]}},
                "plan":"pd-pair","profiles":{{"prefill":"prefills","decode":"decodes"}}}},
              {{"profile":"prefills"}}]}}"#
    );
    let document: PolicySpec = serde_json::from_str(&text).expect("a well-formed document");
    staged(
        &document,
        &Controller::served_catalog(StageRegistry::builtin()),
    )
}

/// A pair's frame of a model whose binding lists labels is answered a
/// prefill and a decode that carry them, and no other. Over two workers of
/// the binding's tier and one of another on each side, 48 frames name the
/// two of its tier on each side, alternates too. Under a document whose
/// binding asks a tier no worker carries, the frame is shed with no
/// endpoint under the engine's own name for the labels.
#[test]
fn a_pairs_frame_is_decided_among_the_workers_of_each_side_that_carry_its_labels() {
    let store = Arc::new(MemoryStore::new());
    let objects = holder(&store);
    let of = |side, tier| side_of_tier(&store, &objects, side, tier);
    let prefills = [("p0", Role::Prefill), ("p1", Role::Prefill)].map(|side| of(side, "gold"));
    let decodes = [("d0", Role::Decode), ("d1", Role::Decode)].map(|side| of(side, "gold"));
    for side in [("p2", Role::Prefill), ("d2", Role::Decode)] {
        of(side, "silver");
    }
    let applied = store.apply(pair_held_to("gold", 1));
    applied.expect("above the unbound start");
    let now = Instant::now();
    let decided = |n: u8| {
        let frame = at_prefill(n, WireModes::HTTP, None);
        served_pair(&store, &objects, frame, GATEWAY, now)
    };
    let mut named = [BTreeSet::new(), BTreeSet::new()];
    for n in 1..=48 {
        for (prefill, decode) in pairs_of(&decided(n)) {
            named[0].insert(prefill);
            named[1].insert(decode);
        }
    }
    assert_eq!(named, [BTreeSet::from(prefills), BTreeSet::from(decodes)]);

    let applied = store.apply(pair_held_to("bronze", 2));
    applied.expect("the next generation");
    let shed = shed_of(&decided(49));
    assert_eq!(shed, Some((ShedReason::NoEndpoints, "binding-labels")));
}

/// The pair plan's document of two pair bindings told apart by a prompt's
/// size, each side by a seeded draw, as a controller's store applies it.
/// The first takes a prompt of 1,024 tokens and more and holds its workers
/// to those of the tier `gold`. The second takes the rest and lists no
/// label.
fn long_pairs_held_to_gold() -> AppliedSpec {
    let text = r#"{"apiVersion":"smg.policy/v1","generation":1,
        "view":{"labels":["tier=gold"]},
        "profiles":{
          "prefills":{"filter":["healthy"],"pick":"random"},
          "decodes":{"filter":["healthy"],"pick":"random"}},
        "bindings":[
          {"match":{"phase":["prefill","decode"],"prompt_tokens":{"min":1024},
                    "labels":["tier=gold"]},
           "plan":"pd-pair","profiles":{"prefill":"prefills","decode":"decodes"}},
          {"match":{"phase":["prefill","decode"]},
           "plan":"pd-pair","profiles":{"prefill":"prefills","decode":"decodes"}},
          {"profile":"prefills"}]}"#;
    let document: PolicySpec = serde_json::from_str(text).expect("a well-formed document");
    staged(
        &document,
        &Controller::served_catalog(StageRegistry::builtin()),
    )
}

/// A fact of the request chooses the labels a pair is held to through a
/// served controller: each frame states the request's facts, and the
/// pair's binding is found by them. One prefill stands, and one decode of
/// three carries the tier. A long prompt's frame is the labelled binding's:
/// it is answered that decode, at the pair's first frame and at its decode
/// call. A short prompt's frame is the binding's that lists no label: its
/// frames are answered each of the three decodes.
#[test]
fn a_fact_of_the_request_chooses_a_pairs_labels_through_a_served_controller() {
    let store = Arc::new(MemoryStore::new());
    let objects = holder(&store);
    let of = |side, tier| side_of_tier(&store, &objects, side, tier);
    let prefill = of(("p0", Role::Prefill), "gold");
    let gold = of(("d0", Role::Decode), "gold");
    for name in ["d1", "d2"] {
        of((name, Role::Decode), "silver");
    }
    let applied = store.apply(long_pairs_held_to_gold());
    applied.expect("above the unbound start");
    let now = Instant::now();
    let unread = Arc::new(LoadSnapshot::default());
    // A frame that states its prompt's size.
    let sized = |mut frame: proto::DecideRequest, tokens: u32| {
        let facts = frame.facts.as_mut().expect("the case's frame has facts");
        facts.prompt_tokens = tokens;
        frame
    };
    // The decode a pair's first frame is given.
    let pair = |n: u8, tokens: u32| {
        let frame = sized(at_prefill(n, WireModes::HTTP, None), tokens);
        served_pair(&store, &objects, frame, GATEWAY, now)
    };
    // The decode of the call behind the pair's prefill, which was sent.
    let call = |n: u8, tokens: u32| {
        let frame = sized(at_call(n, LeaseId(1), WireModes::HTTP, None), tokens);
        let (asked, given) = ((GATEWAY, now), (&unread, None));
        served_call(&store, &objects, frame, asked, (prefill, None), given)
    };
    let decode = |decision: &Decision| pairs_of(decision).first().map(|&(_, decode)| decode);
    let (mut long, mut short) = (BTreeSet::new(), BTreeSet::new());
    let (mut long_call, mut short_call) = (BTreeSet::new(), BTreeSet::new());
    for n in 1..=24 {
        long.extend(decode(&pair(n, 1024)));
        short.extend(decode(&pair(n, 1023)));
        long_call.extend(decode(&call(n, 1024)));
        short_call.extend(decode(&call(n, 1023)));
    }
    let labelled = BTreeSet::from([gold]);
    assert_eq!(long, labelled, "a long pair");
    assert_eq!(long_call, labelled, "a long call");
    assert_eq!(short.len(), 3, "a short pair");
    assert_eq!(short_call.len(), 3, "a short call");
}

/// A gateway's veto holds its worker back from a frame that worker alone
/// can take by its binding's labels, to the veto's own end. One worker of
/// the binding's tier stands beside one of another tier. With no veto a
/// frame is answered the tier's worker. While the gateway's veto stands on
/// it, the frame is shed with no endpoint under `healthy`: the binding
/// holds the request to that worker, and the filter that reads the veto
/// takes it. At the veto's end the frame is answered the worker again.
///
/// The veto ends by its length alone, and a controller reads no breaker of
/// its gateway. So a gateway whose breaker lets a request through ahead of
/// its veto's end is answered the shed until then, where its own engine,
/// which holds the labels too, would place the request on the worker.
#[test]
fn a_veto_sheds_the_frame_its_bindings_one_worker_alone_can_take_until_the_veto_ends() {
    let store = Arc::new(MemoryStore::new());
    let objects = holder(&store);
    let gold = of_tier(&store, &objects, "g0", "gold");
    of_tier(&store, &objects, "s0", "silver");
    let applied = store.apply(held_to("gold", 1));
    applied.expect("above the unbound start");
    let now = Instant::now();
    let end = now + Duration::from_secs(60);
    // The workers that eight answers at `at` name, alternates too, or the
    // one shed each of them was.
    let answered = |at: Instant| -> Result<BTreeSet<WorkerId>, Shed> {
        let picks = together((1..=8).map(|id: u8| {
            let frame = frame_for(MODEL, id, u64::from(id));
            let decision = served(&store, &objects, frame, GATEWAY, (at, at), None);
            let Some(pick) = decision.pick() else {
                return Err(shed_of(&decision));
            };
            let targets = pick.targets.as_slice().iter();
            Ok(targets.map(|target| target.id).collect::<Vec<_>>())
        }))?;
        Ok(picks.into_iter().flatten().collect())
    };
    let only: Result<BTreeSet<WorkerId>, Shed> = Ok(BTreeSet::from([gold]));
    let shed = Err(Some((ShedReason::NoEndpoints, "healthy")));
    assert_eq!(answered(now), only, "with no veto");
    store.gateway_veto(GATEWAY, gold, Some(end));
    assert_eq!(answered(now), shed, "while the veto stands");
    let last = end - Duration::from_millis(1);
    assert_eq!(answered(last), shed, "to the veto's last instant");
    assert_eq!(answered(end), only, "at the veto's end");
}

use super::*;
use crate::service::controller::Controller;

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

fn held_to(tier: &str, generation: u64) -> AppliedSpec {
    let text = format!(
        r#"{{"apiVersion":"smg.policy/v1","generation":{generation},
            "view":{{"labels":["tier={tier}"]}},
            "profiles":{{"turns":{{"filter":["healthy"],"pick":"round-robin"}}}},
            "bindings":[
              {{"match":{{"model":"*"}},"labels":["tier={tier}"],"profile":"turns"}}]}}"#
    );
    let document: PolicySpec = serde_json::from_str(&text).expect("a well-formed document");
    staged(
        &document,
        &Controller::served_catalog(StageRegistry::builtin()),
    )
}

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

fn pair_held_to(tier: &str, generation: u64) -> AppliedSpec {
    let text = format!(
        r#"{{"apiVersion":"smg.policy/v1","generation":{generation},
            "view":{{"labels":["tier={tier}"]}},
            "profiles":{{
              "prefills":{{"filter":["healthy"],"pick":"random"}},
              "decodes":{{"filter":["healthy"],"pick":"random"}}}},
            "bindings":[
              {{"labels":["tier={tier}"],
                "plan":"pd-pair","profile":{{"prefill":"prefills","decode":"decodes"}}}},
              {{"profile":"prefills"}}]}}"#
    );
    let document: PolicySpec = serde_json::from_str(&text).expect("a well-formed document");
    staged(
        &document,
        &Controller::served_catalog(StageRegistry::builtin()),
    )
}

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

/// The gold tier applies from 1,024 prompt tokens inclusive. Shorter prompts have no tier limit.
fn long_pairs_held_to_gold() -> AppliedSpec {
    let text = r#"{"apiVersion":"smg.policy/v1","generation":1,
        "view":{"labels":["tier=gold"]},
        "profiles":{
          "prefills":{"filter":["healthy"],"pick":"random"},
          "decodes":{"filter":["healthy"],"pick":"random"}},
        "bindings":[
          {"match":{"prompt_tokens":{"min":1024}},
           "labels":["tier=gold"],
           "plan":"pd-pair","profile":{"prefill":"prefills","decode":"decodes"}},
          {
           "plan":"pd-pair","profile":{"prefill":"prefills","decode":"decodes"}},
          {"profile":"prefills"}]}"#;
    let document: PolicySpec = serde_json::from_str(text).expect("a well-formed document");
    staged(
        &document,
        &Controller::served_catalog(StageRegistry::builtin()),
    )
}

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
    let sized = |mut frame: proto::DecideRequest, tokens: u32| {
        let facts = frame.facts.as_mut().expect("the case's frame has facts");
        facts.prompt_tokens = tokens;
        frame
    };
    let pair = |n: u8, tokens: u32| {
        let frame = sized(at_prefill(n, WireModes::HTTP, None), tokens);
        served_pair(&store, &objects, frame, GATEWAY, now)
    };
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

#[test]
fn a_wire_filtered_labelled_frame_in_a_mixed_transport_pool_borrows_precomputed_cuts_without_scanning(
) {
    use crate::{engine::records::PoolRecords, service::controller::warm_lists};

    let store = Arc::new(MemoryStore::new());
    let objects = holder(&store);
    let add = |name: &str, tier: &str, wire: WireModes| {
        let scheme = if wire == WireModes::HTTP {
            "http"
        } else {
            "grpc"
        };
        let key = format!("{scheme}://{name}:8000");
        let facts = WorkerFacts {
            key: key.clone(),
            engine: key,
            incarnation: 1,
            role: Role::Single,
            wire_modes: wire,
            models: vec![MODEL.to_owned()],
            dp_size: 1,
            max_running: Some(4),
            labels: [("tier".to_owned(), tier.to_owned())].into(),
            ..WorkerFacts::default()
        };
        written_ready(&store, &objects, facts)
    };
    let http_gold = [
        add("hg0", "gold", WireModes::HTTP),
        add("hg1", "gold", WireModes::HTTP),
    ];
    let grpc_gold = [
        add("gg0", "gold", WireModes::GRPC),
        add("gg1", "gold", WireModes::GRPC),
        add("gg2", "gold", WireModes::GRPC),
    ];
    add("hs0", "silver", WireModes::HTTP);
    add("gs0", "silver", WireModes::GRPC);

    store
        .apply(held_to("gold", 1))
        .expect("apply labelled spec");
    warm_lists::warm_all(&store, &objects);
    let now = Instant::now();
    let decide_wire = |id: u8, wire: WireModes| {
        let mut frame = frame_for(MODEL, id, u64::from(id));
        frame.constraints = Some(proto::Constraints {
            wire_modes: u32::from(wire.bits()),
            ..proto::Constraints::default()
        });
        served(&store, &objects, frame, GATEWAY, (now, now), None)
    };

    let _ = PoolRecords::take_wire_cut_builds();
    let _ = PoolRecords::take_carrying_among_scans();
    let mut picked_http = BTreeSet::new();
    for id in 1..=8 {
        let decision = decide_wire(id, WireModes::HTTP);
        let pick = decision.pick().expect("HTTP pick");
        picked_http.extend(pick.targets.as_slice().iter().map(|t| t.id));
    }
    assert_eq!(picked_http, BTreeSet::from(http_gold));
    assert_eq!(PoolRecords::take_wire_cut_builds(), 0);
    assert_eq!(
        PoolRecords::take_carrying_among_scans(),
        0,
        "HTTP wire-filtered labelled decisions must borrow precomputed wire/label cuts"
    );

    let mut picked_grpc = BTreeSet::new();
    for id in 9..=18 {
        let decision = decide_wire(id, WireModes::GRPC);
        let pick = decision.pick().expect("gRPC pick");
        picked_grpc.extend(pick.targets.as_slice().iter().map(|t| t.id));
    }
    assert_eq!(picked_grpc, BTreeSet::from(grpc_gold));
    assert_eq!(PoolRecords::take_wire_cut_builds(), 0);
    assert_eq!(
        PoolRecords::take_carrying_among_scans(),
        0,
        "gRPC wire-filtered labelled decisions must borrow precomputed wire/label cuts"
    );

    // Membership change adds another HTTP gold worker (both wire slices now have 4 workers).
    // Do NOT call warm_all: a decision beating the async warmer must do zero wire-cut builds.
    let hg2 = add("hg2", "gold", WireModes::HTTP);
    let _ = PoolRecords::take_wire_cut_builds();
    let _ = PoolRecords::take_carrying_among_scans();
    let mut expanded = BTreeSet::new();
    for id in 19..=30 {
        let decision = decide_wire(id, WireModes::HTTP);
        let pick = decision.pick().expect("expanded HTTP pick");
        expanded.extend(pick.targets.as_slice().iter().map(|t| t.id));
    }
    assert_eq!(expanded, BTreeSet::from([http_gold[0], http_gold[1], hg2]));
    let mut equal_len_grpc = BTreeSet::new();
    for id in 31..=42 {
        let decision = decide_wire(id, WireModes::GRPC);
        let pick = decision.pick().expect("equal-length gRPC pick");
        equal_len_grpc.extend(pick.targets.as_slice().iter().map(|t| t.id));
    }
    assert_eq!(
        equal_len_grpc,
        BTreeSet::from(grpc_gold),
        "equal-length gRPC slice must not collide with HTTP slice in wire_cuts"
    );
    assert_eq!(
        PoolRecords::take_wire_cut_builds(),
        0,
        "cold narrowed decision after membership change must perform zero wire-cut builds"
    );
    assert_eq!(PoolRecords::take_carrying_among_scans(), 0);

    // Policy change to empty intersection still sheds under binding-labels with zero scans.
    store
        .apply(held_to("bronze", 2))
        .expect("apply empty-intersection spec");
    warm_lists::warm_all(&store, &objects);
    let _ = PoolRecords::take_wire_cut_builds();
    let _ = PoolRecords::take_carrying_among_scans();
    assert_eq!(
        shed_of(&decide_wire(43, WireModes::HTTP)),
        Some((ShedReason::NoEndpoints, "binding-labels"))
    );
    assert_eq!(PoolRecords::take_wire_cut_builds(), 0);
    assert_eq!(PoolRecords::take_carrying_among_scans(), 0);
}

#[test]
fn host_local_owner_only_and_merged_wire_filtered_labelled_frames_borrow_cuts_and_bitsets_without_scanning(
) {
    use crate::{
        engine::records::PoolRecords, service::controller::warm_lists, store::Reachability,
        worker_host::reach::Projected,
    };

    let add = |store: &MemoryStore,
               objects: &Objects<Members>,
               name: &str,
               tier: &str,
               wire: WireModes,
               from: Reachability| {
        let scheme = if wire == WireModes::HTTP {
            "http"
        } else {
            "grpc"
        };
        let key = format!("{scheme}://{name}:8000");
        let facts = WorkerFacts {
            key: key.clone(),
            engine: key,
            incarnation: 1,
            role: Role::Single,
            wire_modes: wire,
            reachable_from: from,
            models: vec![MODEL.to_owned()],
            dp_size: 1,
            max_running: Some(4),
            labels: [("tier".to_owned(), tier.to_owned())].into(),
            ..WorkerFacts::default()
        };
        written_ready(store, objects, facts)
    };

    // Part A: merged projection (`hg0` owned by GATEWAY, rest Reachability::Any).
    let store = Arc::new(MemoryStore::new());
    let objects = holder(&store);
    let hg0 = add(
        &store,
        &objects,
        "hg0",
        "gold",
        WireModes::HTTP,
        Reachability::Gateway(GATEWAY),
    );
    let hg1 = add(
        &store,
        &objects,
        "hg1",
        "gold",
        WireModes::HTTP,
        Reachability::Any,
    );
    let gg0 = add(
        &store,
        &objects,
        "gg0",
        "gold",
        WireModes::GRPC,
        Reachability::Any,
    );
    let gg1 = add(
        &store,
        &objects,
        "gg1",
        "gold",
        WireModes::GRPC,
        Reachability::Any,
    );
    add(
        &store,
        &objects,
        "hs0",
        "silver",
        WireModes::HTTP,
        Reachability::Any,
    );
    add(
        &store,
        &objects,
        "gs0",
        "silver",
        WireModes::GRPC,
        Reachability::Any,
    );

    store
        .apply(held_to("gold", 1))
        .expect("apply labelled spec");
    warm_lists::warm_all(&store, &objects);
    let now = Instant::now();
    let decide_for = |store: &MemoryStore,
                      objects: &Objects<Members>,
                      gw: GatewayId,
                      id: u8,
                      wire: Option<WireModes>| {
        let mut frame = frame_for(MODEL, id, u64::from(id));
        if let Some(wire) = wire {
            frame.constraints = Some(proto::Constraints {
                wire_modes: u32::from(wire.bits()),
                ..proto::Constraints::default()
            });
        }
        served(store, objects, frame, gw, (now, now), None)
    };

    // Verify merged HTTP projection has both zero scans and a cached bitset.
    {
        let generation = objects
            .registry()
            .model_generation(MODEL)
            .expect("model gen");
        let reach = objects.reach(&generation, Role::Single);
        let world = store.snapshot();
        let front = world.front();
        let records = front
            .members_of(objects.lent(&generation, Role::Single))
            .records(world.spec(), front.clock());
        let mask = world.spec().engine().label_masks()[0];
        let mut hold = None;
        let Projected::Narrowed(merged, _) =
            reach.project(GATEWAY, Some(WireModes::HTTP), None, &mut hold)
        else {
            panic!("expected merged HTTP projection for GATEWAY");
        };
        let mut kept = Vec::new();
        let _ = PoolRecords::take_carrying_among_scans();
        let cut = records.carrying_among(mask, Some(merged), &mut kept);
        assert_eq!(cut.len(), 2);
        assert_eq!(
            PoolRecords::take_carrying_among_scans(),
            0,
            "merged HTTP projection must borrow precomputed cut without scanning"
        );
        assert!(
            records.bits_of(cut).is_some(),
            "merged HTTP projection must cache bitset"
        );
    }

    let _ = PoolRecords::take_wire_cut_builds();
    let _ = PoolRecords::take_carrying_among_scans();
    let mut whole_picks = BTreeSet::new();
    for id in 1..=12 {
        let decision = decide_for(&store, &objects, GATEWAY, id, None);
        let pick = decision.pick().expect("whole pick");
        whole_picks.extend(pick.targets.as_slice().iter().map(|t| t.id));
    }
    assert_eq!(whole_picks, BTreeSet::from([hg0, hg1, gg0, gg1]));

    let mut merged_picks = BTreeSet::new();
    for id in 13..=20 {
        let decision = decide_for(&store, &objects, GATEWAY, id, Some(WireModes::HTTP));
        let pick = decision.pick().expect("merged HTTP pick");
        merged_picks.extend(pick.targets.as_slice().iter().map(|t| t.id));
    }
    assert_eq!(merged_picks, BTreeSet::from([hg0, hg1]));

    let mut foreign_picks = BTreeSet::new();
    for id in 21..=26 {
        let decision = decide_for(&store, &objects, OTHER, id, Some(WireModes::HTTP));
        let pick = decision.pick().expect("foreign HTTP pick");
        foreign_picks.extend(pick.targets.as_slice().iter().map(|t| t.id));
    }
    assert_eq!(foreign_picks, BTreeSet::from([hg1]));
    assert_eq!(PoolRecords::take_wire_cut_builds(), 0);
    assert_eq!(
        PoolRecords::take_carrying_among_scans(),
        0,
        "merged and foreign HTTP decisions must scan zero times"
    );

    // Cold membership change with host-local merged slice and NO warm_all call.
    let hg2 = add(
        &store,
        &objects,
        "hg2",
        "gold",
        WireModes::HTTP,
        Reachability::Gateway(GATEWAY),
    );
    let _ = PoolRecords::take_wire_cut_builds();
    let _ = PoolRecords::take_carrying_among_scans();
    let mut cold_merged = BTreeSet::new();
    for id in 27..=38 {
        let decision = decide_for(&store, &objects, GATEWAY, id, Some(WireModes::HTTP));
        let pick = decision.pick().expect("cold merged HTTP pick");
        cold_merged.extend(pick.targets.as_slice().iter().map(|t| t.id));
    }
    assert_eq!(cold_merged, BTreeSet::from([hg0, hg1, hg2]));
    assert_eq!(
        PoolRecords::take_wire_cut_builds(),
        0,
        "cold merged decision after membership change must perform zero wire-cut builds"
    );
    assert_eq!(
        PoolRecords::take_carrying_among_scans(),
        0,
        "cold merged decision after membership change must perform zero scans"
    );

    // Part B: owner-only projection (GATEWAY owns HTTP+gRPC, Any has only gRPC).
    let owner_store = Arc::new(MemoryStore::new());
    let owner_objects = holder(&owner_store);
    let own_hg = add(
        &owner_store,
        &owner_objects,
        "own-hg",
        "gold",
        WireModes::HTTP,
        Reachability::Gateway(GATEWAY),
    );
    add(
        &owner_store,
        &owner_objects,
        "own-hs",
        "silver",
        WireModes::HTTP,
        Reachability::Gateway(GATEWAY),
    );
    add(
        &owner_store,
        &owner_objects,
        "own-gg",
        "gold",
        WireModes::GRPC,
        Reachability::Gateway(GATEWAY),
    );
    add(
        &owner_store,
        &owner_objects,
        "any-gg",
        "gold",
        WireModes::GRPC,
        Reachability::Any,
    );
    owner_store
        .apply(held_to("gold", 1))
        .expect("apply owner-only labelled spec");
    warm_lists::warm_all(&owner_store, &owner_objects);

    {
        let generation = owner_objects
            .registry()
            .model_generation(MODEL)
            .expect("owner model gen");
        let reach = owner_objects.reach(&generation, Role::Single);
        let world = owner_store.snapshot();
        let front = world.front();
        let records = front
            .members_of(owner_objects.lent(&generation, Role::Single))
            .records(world.spec(), front.clock());
        let mask = world.spec().engine().label_masks()[0];
        let mut hold = None;
        let Projected::Narrowed(owner_only, _) =
            reach.project(GATEWAY, Some(WireModes::HTTP), None, &mut hold)
        else {
            panic!("expected owner-only HTTP projection for GATEWAY");
        };
        let mut kept = Vec::new();
        let _ = PoolRecords::take_carrying_among_scans();
        let cut = records.carrying_among(mask, Some(owner_only), &mut kept);
        assert_eq!(cut.len(), 1);
        assert_eq!(
            PoolRecords::take_carrying_among_scans(),
            0,
            "owner-only HTTP projection must borrow precomputed cut without scanning"
        );
        assert!(
            records.bits_of(cut).is_some(),
            "owner-only HTTP projection must cache bitset"
        );
    }

    let _ = PoolRecords::take_wire_cut_builds();
    let _ = PoolRecords::take_carrying_among_scans();
    let mut owner_picks = BTreeSet::new();
    for id in 40..=45 {
        let decision = decide_for(
            &owner_store,
            &owner_objects,
            GATEWAY,
            id,
            Some(WireModes::HTTP),
        );
        let pick = decision.pick().expect("owner-only HTTP pick");
        owner_picks.extend(pick.targets.as_slice().iter().map(|t| t.id));
    }
    assert_eq!(owner_picks, BTreeSet::from([own_hg]));
    assert_eq!(PoolRecords::take_wire_cut_builds(), 0);
    assert_eq!(
        PoolRecords::take_carrying_among_scans(),
        0,
        "owner-only HTTP decisions must scan zero times"
    );

    // Part C: shadow copies_world cold membership change.
    let copy_store = Arc::new(MemoryStore::new());
    let copy_objects = holder(&copy_store);
    let shadow_text = r#"{"apiVersion":"smg.policy/v1","generation":1,
        "view":{"labels":["tier=live","tier=trial"]},
        "profiles":{"turns":{"filter":["healthy"],"pick":"round-robin"}},
        "bindings":[
          {"match":{"model":"*"},"labels":["tier=live"],"profile":"turns",
           "shadow":{"percent":100,"labels":["tier=trial"]}}]}"#;
    let shadow_doc: PolicySpec = serde_json::from_str(shadow_text).expect("shadow spec");
    copy_store
        .apply(staged(
            &shadow_doc,
            &Controller::served_catalog(StageRegistry::builtin()),
        ))
        .expect("apply shadow spec");
    add(
        &copy_store,
        &copy_objects,
        "live0",
        "live",
        WireModes::HTTP,
        Reachability::Any,
    );
    let t0 = add(
        &copy_store,
        &copy_objects,
        "t0",
        "trial",
        WireModes::HTTP,
        Reachability::Gateway(GATEWAY),
    );
    let t1 = add(
        &copy_store,
        &copy_objects,
        "t1",
        "trial",
        WireModes::HTTP,
        Reachability::Any,
    );
    add(
        &copy_store,
        &copy_objects,
        "tg0",
        "trial",
        WireModes::GRPC,
        Reachability::Any,
    );
    // No warm_all called after adding shadow workers: copies_world cuts must be ready before publish.
    let _ = PoolRecords::take_wire_cut_builds();
    let _ = PoolRecords::take_carrying_among_scans();
    let mut mirror_picks = BTreeSet::new();
    for id in 50..=57 {
        let mut frame = frame_for(MODEL, id, u64::from(id));
        frame.mirror = true;
        frame.constraints = Some(proto::Constraints {
            wire_modes: u32::from(WireModes::HTTP.bits()),
            ..proto::Constraints::default()
        });
        let req = Checked::new(frame).expect("mirror frame");
        let taken = taken_at(&req, GATEWAY, (now, now), None);
        let mut frames = FrameBuffers::default();
        let own = Part::default();
        let loads = Arc::new(LoadSnapshot::default());
        let decision = copy_store
            .deciding(|world| {
                let copies = world.copies_world().expect("copies world");
                decide(
                    &copy_store,
                    copies,
                    &copy_objects,
                    &taken,
                    &mut frames,
                    &loads,
                    &own,
                )
            })
            .expect("mirror decides")
            .0;
        let pick = decision.pick().expect("mirror pick");
        mirror_picks.extend(pick.targets.as_slice().iter().map(|t| t.id));
    }
    assert_eq!(mirror_picks, BTreeSet::from([t0, t1]));
    assert_eq!(
        PoolRecords::take_wire_cut_builds(),
        0,
        "cold mirror decision on copies_world must perform zero wire-cut builds"
    );
    assert_eq!(
        PoolRecords::take_carrying_among_scans(),
        0,
        "cold mirror decision on copies_world must perform zero scans"
    );
}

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

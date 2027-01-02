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
        let _ask = PoolRecords::with_asking(
            GATEWAY,
            Some(WireModes::HTTP),
            false,
            [Some(merged), None, None],
        );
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
        let restricted = records.carrying_among(mask, Some(&merged[..1]), &mut kept);
        assert!(restricted.len() <= 1, "restricted slice must not widen");
        let _ = PoolRecords::take_carrying_among_scans();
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
        let _ask = PoolRecords::with_asking(
            GATEWAY,
            Some(WireModes::HTTP),
            false,
            [Some(owner_only), None, None],
        );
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

#[test]
fn a_saturated_merge_cache_still_borrows_precomputed_wire_label_cuts_without_scanning() {
    use crate::{
        engine::records::PoolRecords,
        service::controller::warm_lists,
        store::Reachability,
        worker_host::reach::{ListReach, Projected, Reach},
    };

    let store = Arc::new(MemoryStore::new());
    let objects = holder(&store);
    let add = |name: &str, tier: &str, wire: WireModes, from: Reachability| {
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
        written_ready(&store, &objects, facts)
    };
    let shared_http_gold = add("any-hg", "gold", WireModes::HTTP, Reachability::Any);
    add("any-hs", "silver", WireModes::HTTP, Reachability::Any);
    add("any-gg", "gold", WireModes::GRPC, Reachability::Any);
    add("any-gs", "silver", WireModes::GRPC, Reachability::Any);
    let mut owned = Vec::with_capacity(256);
    for i in 0..256u64 {
        let gw = GatewayId(100 + i);
        let id = add(
            &format!("own-hg-{i}"),
            "gold",
            WireModes::HTTP,
            Reachability::Gateway(gw),
        );
        owned.push((gw, id));
    }

    store
        .apply(held_to("gold", 1))
        .expect("apply labelled spec");
    warm_lists::warm_all(&store, &objects);
    let now = Instant::now();
    let _ = PoolRecords::take_wire_cut_builds();
    let _ = PoolRecords::take_carrying_among_scans();
    for &(gw, own_id) in &[owned[0], owned[127], owned[255]] {
        let mut picks = BTreeSet::new();
        for id in 1..=6u8 {
            let mut frame = frame_for(MODEL, id, u64::from(id));
            frame.constraints = Some(proto::Constraints {
                wire_modes: u32::from(WireModes::HTTP.bits()),
                ..proto::Constraints::default()
            });
            let decision = served(&store, &objects, frame, gw, (now, now), None);
            let pick = decision.pick().expect("saturated HTTP pick");
            picks.extend(pick.targets.as_slice().iter().map(|t| t.id));
        }
        assert_eq!(picks, BTreeSet::from([shared_http_gold, own_id]));
    }
    assert_eq!(PoolRecords::take_wire_cut_builds(), 0);
    assert_eq!(
        PoolRecords::take_carrying_among_scans(),
        0,
        "256-owner saturation must not skip HTTP wire-label cuts"
    );

    // Direct bounded-cache eviction saturation using with_local_bounds(2, 16).
    let generation = objects
        .registry()
        .model_generation(MODEL)
        .expect("model gen");
    let world = store.snapshot();
    let lent = objects.lent(&generation, Role::Single);
    let records = PoolRecords::new(lent.workers, world.spec(), world.front().clock());
    let reach_workers: Vec<Reach> = objects.reach(&generation, Role::Single).workers().to_vec();
    let bounded = ListReach::new(reach_workers).with_local_bounds(2, 16);
    records.prepare_wire_cuts(&bounded);
    let mask = world.spec().engine().label_masks()[0];
    let mut kept = Vec::new();
    let _ = PoolRecords::take_carrying_among_scans();
    for round in 0..2 {
        for &(gw, _) in &owned[..4] {
            let mut hold = None;
            let Projected::Narrowed(slice, _) =
                bounded.project(gw, Some(WireModes::HTTP), None, &mut hold)
            else {
                panic!("expected narrowed HTTP slice on round {round}");
            };
            let _ask = PoolRecords::with_asking(
                gw,
                Some(WireModes::HTTP),
                false,
                [Some(slice), None, None],
            );
            let cut = records.carrying_among(mask, Some(slice), &mut kept);
            assert_eq!(cut.len(), 2);
        }
    }
    assert_eq!(
        PoolRecords::take_carrying_among_scans(),
        0,
        "with_local_bounds(2, 16) eviction must not cause carrying_among scans"
    );
}

#[test]
fn many_single_worker_owners_do_not_retain_quadratic_wire_cut_bitmaps() {
    use smg_worker::{
        identity::{basic::Worker, builder::BasicWorkerBuilder},
        test_support::no_health_check,
    };

    use crate::{
        engine::{records::PoolRecords, DecisionClock},
        store::Reachability,
        worker_host::reach::{ListReach, Reach},
    };

    const OWNERS: usize = 512;
    const MASKS: usize = 16;
    let labels: Vec<String> = (0..MASKS).map(|i| format!("t=m{i}")).collect();
    let bindings: Vec<String> = (0..MASKS)
        .map(|i| format!(r#"{{"match":{{"model":"m{i}"}},"labels":["t=m{i}"],"profile":"turns"}}"#))
        .collect();
    let text = format!(
        r#"{{"apiVersion":"smg.policy/v1","generation":1,
            "view":{{"labels":{}}},
            "profiles":{{"turns":{{"filter":["healthy"],"pick":"round-robin"}}}},
            "bindings":[{}]}}"#,
        serde_json::to_string(&labels).expect("labels json"),
        bindings.join(","),
    );
    let doc: PolicySpec = serde_json::from_str(&text).expect("multi-mask spec");
    let spec = staged(&doc, &Controller::served_catalog(StageRegistry::builtin()));
    let mut workers: Vec<Arc<dyn Worker>> = Vec::with_capacity(OWNERS);
    let mut reaches = Vec::with_capacity(OWNERS);
    for i in 0..OWNERS {
        let w = <BasicWorkerBuilder>::new(format!("http://own-{i}:8000"))
            .health_config(no_health_check())
            .label("t", format!("m{}", i % MASKS))
            .build();
        workers.push(Arc::new(w));
        reaches.push(Reach {
            wires: WireModes::HTTP,
            from: Reachability::Gateway(GatewayId(1_000 + i as u64)),
        });
    }
    let clock = DecisionClock::new();
    let records = PoolRecords::new(&workers, &spec, &clock);
    let reach = ListReach::new(reaches);
    records.prepare_wire_cuts(&reach);
    assert_eq!(
        records.wire_cut_bitmap_words(),
        0,
        "small single-worker owner cuts and empty masks must retain zero pool-sized bitmap words"
    );
}

#[test]
fn wildcard_labelled_wire_filtered_decisions_on_tagged_single_model_fleet_do_not_scan() {
    use smg_worker::UNKNOWN_MODEL_ID;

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
    let hg0 = add("wc-hg0", "gold", WireModes::HTTP);
    add("wc-hs0", "silver", WireModes::HTTP);
    let gg0 = add("wc-gg0", "gold", WireModes::GRPC);
    add("wc-gs0", "silver", WireModes::GRPC);

    store
        .apply(held_to("gold", 1))
        .expect("apply labelled spec");
    warm_lists::warm_all(&store, &objects);
    let now = Instant::now();
    let decide_wc = |id: u8, wire: WireModes| {
        let mut frame = frame_for(UNKNOWN_MODEL_ID, id, u64::from(id));
        frame.constraints = Some(proto::Constraints {
            wire_modes: u32::from(wire.bits()),
            ..proto::Constraints::default()
        });
        served(&store, &objects, frame, GATEWAY, (now, now), None)
    };

    let _ = PoolRecords::take_wire_cut_builds();
    let _ = PoolRecords::take_carrying_among_scans();
    let http_decision = decide_wc(1, WireModes::HTTP);
    let http_pick = http_decision.pick().expect("wc HTTP pick");
    assert_eq!(http_pick.targets.as_slice()[0].id, hg0);
    let grpc_decision = decide_wc(2, WireModes::GRPC);
    let grpc_pick = grpc_decision.pick().expect("wc gRPC pick");
    assert_eq!(grpc_pick.targets.as_slice()[0].id, gg0);
    assert_eq!(PoolRecords::take_wire_cut_builds(), 0);
    assert_eq!(
        PoolRecords::take_carrying_among_scans(),
        0,
        "labelled wildcard decisions over a single-model tagged fleet must not scan"
    );

    // Cold membership change with NO warm_all call must also prewarm fleet wire cuts.
    let hg1 = add("wc-hg1", "gold", WireModes::HTTP);
    let _ = PoolRecords::take_wire_cut_builds();
    let _ = PoolRecords::take_carrying_among_scans();
    let mut picks = BTreeSet::new();
    for id in 3..=10 {
        let decision = decide_wc(id, WireModes::HTTP);
        let pick = decision.pick().expect("cold wc HTTP pick");
        picks.extend(pick.targets.as_slice().iter().map(|t| t.id));
    }
    assert_eq!(picks, BTreeSet::from([hg0, hg1]));
    assert_eq!(PoolRecords::take_wire_cut_builds(), 0);
    assert_eq!(
        PoolRecords::take_carrying_among_scans(),
        0,
        "cold wildcard decisions after membership change must not scan"
    );
}

#[test]
fn policy_republication_warms_wire_cuts_without_locking_live_merged_cache_or_building_in_again() {
    use std::sync::mpsc;

    use crate::{
        document::operator::Format,
        engine::records::PoolRecords,
        service::controller::{policy::generations::Generations, replication::standby::Lag},
        store::Reachability,
    };

    let store = Arc::new(MemoryStore::new());
    let objects = Arc::new(holder(&store));
    let catalog = Arc::new(Controller::served_catalog(StageRegistry::builtin()));
    let lag = Lag::new(Duration::ZERO).1;
    let door = Arc::new(Generations::stating(
        Arc::clone(&store),
        catalog,
        Arc::clone(&objects),
        None,
        lag,
        None,
    ));
    let add = |name: &str, tier: &str, wire: WireModes, from: Reachability| {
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
        written_ready(&store, &objects, facts)
    };
    let hg0 = add(
        "repub-hg0",
        "gold",
        WireModes::HTTP,
        Reachability::Gateway(GATEWAY),
    );
    let hg1 = add("repub-hg1", "gold", WireModes::HTTP, Reachability::Any);
    add("repub-gg0", "gold", WireModes::GRPC, Reachability::Any);

    let spec_json = |generation: u64| {
        format!(
            r#"{{"apiVersion":"smg.policy/v1","generation":{generation},
                "view":{{"labels":["tier=gold"]}},
                "profiles":{{"turns":{{"filter":["healthy"],"pick":"round-robin"}}}},
                "bindings":[{{"match":{{"model":"*"}},"labels":["tier=gold"],"profile":"turns"}}]}}"#
        )
    };
    door.apply(spec_json(1).into_bytes(), Format::Json)
        .expect("gen 1 applies");

    let live_gen = objects
        .registry()
        .model_generation(MODEL)
        .expect("live gen");
    let live_reach = objects.reach(&live_gen, Role::Single);
    let merged_guard = live_reach
        .hold_merged_write()
        .expect("local pool has merged lock");

    let (tx, rx) = mpsc::channel();
    let door_bg = Arc::clone(&door);
    let handle = std::thread::spawn(move || {
        let _ = PoolRecords::take_wire_cut_builds();
        let res = door_bg.apply(spec_json(2).into_bytes(), Format::Json);
        let _ = tx.send(res.is_ok());
    });
    let outcome = rx.recv_timeout(Duration::from_millis(500));
    drop(merged_guard);
    handle.join().expect("republish thread joins");
    assert_eq!(
        outcome,
        Ok(true),
        "policy republication must not block on the live generation's LocalReach::merged lock"
    );

    let _ = PoolRecords::take_wire_cut_builds();
    objects.publish_again();
    assert_eq!(
        PoolRecords::take_wire_cut_builds(),
        0,
        "Members::again during publish_again must not build wire cuts under registry locks"
    );

    // Re-apply gen 3 cleanly and verify zero builds / zero scans on narrowed HTTP decisions.
    door.apply(spec_json(3).into_bytes(), Format::Json)
        .expect("gen 3 applies");
    let now = Instant::now();
    let _ = PoolRecords::take_wire_cut_builds();
    let _ = PoolRecords::take_carrying_among_scans();
    let mut picks = BTreeSet::new();
    for id in 1..=6u8 {
        let mut frame = frame_for(MODEL, id, u64::from(id));
        frame.constraints = Some(proto::Constraints {
            wire_modes: u32::from(WireModes::HTTP.bits()),
            ..proto::Constraints::default()
        });
        let decision = served(&store, &objects, frame, GATEWAY, (now, now), None);
        let pick = decision.pick().expect("post-republish HTTP pick");
        picks.extend(pick.targets.as_slice().iter().map(|t| t.id));
    }
    assert_eq!(picks, BTreeSet::from([hg0, hg1]));
    assert_eq!(PoolRecords::take_wire_cut_builds(), 0);
    assert_eq!(PoolRecords::take_carrying_among_scans(), 0);
}

#[test]
fn wire_cut_budget_overflow_uses_shared_slice_plus_owner_additions_without_scanning() {
    use crate::{
        engine::records::PoolRecords, service::controller::warm_lists, store::Reachability,
    };

    let store = Arc::new(MemoryStore::new());
    let objects = holder(&store);
    let add = |name: &str, tier: &str, wire: WireModes, from: Reachability| {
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
        written_ready(&store, &objects, facts)
    };
    let shared_http = [
        add("ovf-ah0", "gold", WireModes::HTTP, Reachability::Any),
        add("ovf-ah1", "gold", WireModes::HTTP, Reachability::Any),
        add("ovf-ah2", "gold", WireModes::HTTP, Reachability::Any),
        add("ovf-ah3", "gold", WireModes::HTTP, Reachability::Any),
    ];
    add("ovf-as0", "silver", WireModes::HTTP, Reachability::Any);
    let shared_grpc = add("ovf-ag0", "gold", WireModes::GRPC, Reachability::Any);
    let owners: Vec<(GatewayId, WorkerId)> = (0..12u64)
        .map(|i| {
            let gw = GatewayId(300 + i);
            let id = add(
                &format!("ovf-own-{i}"),
                "gold",
                WireModes::HTTP,
                Reachability::Gateway(gw),
            );
            (gw, id)
        })
        .collect();

    store
        .apply(held_to("gold", 1))
        .expect("apply labelled spec");
    PoolRecords::with_wire_cut_budget(12, || warm_lists::warm_all(&store, &objects));

    let generation = objects
        .registry()
        .model_generation(MODEL)
        .expect("model gen");
    let world = store.snapshot();
    let lent = objects.lent(&generation, Role::Single);
    let records = world
        .front()
        .members_of(lent)
        .records(world.spec(), world.front().clock());
    assert!(
        records.wire_cut_places_len() < 48,
        "overflow cuts must store shared slice + compact owner additions, got {}",
        records.wire_cut_places_len()
    );

    let now = Instant::now();
    let _ = PoolRecords::take_wire_cut_builds();
    let _ = PoolRecords::take_carrying_among_scans();
    for &(gw, own_id) in &owners {
        let mut http_picks = BTreeSet::new();
        let mut any_picks = BTreeSet::new();
        for id in 1..=10u8 {
            let mut http = frame_for(MODEL, id, u64::from(id));
            http.constraints = Some(proto::Constraints {
                wire_modes: u32::from(WireModes::HTTP.bits()),
                ..proto::Constraints::default()
            });
            let d = served(&store, &objects, http, gw, (now, now), None);
            let p = d.pick().expect("overflow HTTP pick");
            http_picks.extend(p.targets.as_slice().iter().map(|t| t.id));

            let all = frame_for(MODEL, 20 + id, u64::from(20 + id));
            let d = served(&store, &objects, all, gw, (now, now), None);
            let p = d.pick().expect("overflow unfiltered pick");
            any_picks.extend(p.targets.as_slice().iter().map(|t| t.id));
        }
        let mut want_http: BTreeSet<_> = shared_http.into_iter().collect();
        want_http.insert(own_id);
        assert_eq!(http_picks, want_http);
        let mut want_any = want_http;
        want_any.insert(shared_grpc);
        assert_eq!(any_picks, want_any);
    }
    assert_eq!(PoolRecords::take_wire_cut_builds(), 0);
    assert_eq!(
        PoolRecords::take_carrying_among_scans(),
        0,
        "overflow wire-label cuts must splice shared + owner additions without scanning"
    );
}

fn served_mirror(
    store: &MemoryStore,
    objects: &Objects<Members>,
    frame: proto::DecideRequest,
    gateway: GatewayId,
    now: Instant,
) -> Decision {
    let request = Checked::new(frame).expect("a mirror frame the record holds");
    let taken = taken_at(&request, gateway, (now, now), None);
    let mut frames = FrameBuffers::default();
    let own = Part::default();
    let loads = Arc::new(LoadSnapshot::default());
    let decided = store.deciding(|world| {
        let copies = world.copies_world().expect("copies world");
        decide(store, copies, objects, &taken, &mut frames, &loads, &own)
    });
    decided.expect("the mirror engine decides").0
}

#[test]
fn policy_reload_publishes_prewarmed_cells_before_warm_all_for_concurrent_decisions() {
    use std::sync::mpsc;

    use crate::{
        document::operator::Format,
        engine::records::PoolRecords,
        service::controller::{
            policy::generations::{tests::on_after_publish_again, Generations},
            replication::standby::Lag,
        },
        store::Reachability,
    };

    let store = Arc::new(MemoryStore::new());
    let objects = Arc::new(holder(&store));
    let catalog = Arc::new(Controller::served_catalog(StageRegistry::builtin()));
    let lag = Lag::new(Duration::ZERO).1;
    let door = Arc::new(Generations::stating(
        Arc::clone(&store),
        catalog,
        Arc::clone(&objects),
        None,
        lag,
        None,
    ));
    let add = |name: &str, tier: &str, wire: WireModes, from: Reachability| {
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
        written_ready(&store, &objects, facts)
    };
    let hg0 = add(
        "reload-hg0",
        "gold",
        WireModes::HTTP,
        Reachability::Gateway(GATEWAY),
    );
    let hg1 = add("reload-hg1", "gold", WireModes::HTTP, Reachability::Any);
    add("reload-gg0", "gold", WireModes::GRPC, Reachability::Any);
    add("reload-hs0", "silver", WireModes::HTTP, Reachability::Any);
    add("reload-live0", "live", WireModes::HTTP, Reachability::Any);

    let spec_json = |generation: u64, shadow_tier: &str| {
        format!(
            r#"{{"apiVersion":"smg.policy/v1","generation":{generation},
                "view":{{"labels":["tier=live","tier=gold","tier=silver"]}},
                "profiles":{{"turns":{{"filter":["healthy"],"pick":"round-robin"}}}},
                "bindings":[{{"match":{{"model":"*"}},"labels":["tier=live"],"profile":"turns",
                    "shadow":{{"percent":100,"labels":["tier={shadow_tier}"]}}}}]}}"#
        )
    };
    door.apply(spec_json(1, "silver").into_bytes(), Format::Json)
        .expect("gen 1 applies");

    let live_gen = objects
        .registry()
        .model_generation(MODEL)
        .expect("live gen");
    let merged_guard = objects
        .reach(&live_gen, Role::Single)
        .hold_merged_write()
        .expect("local pool has merged lock");

    let store_mid = Arc::clone(&store);
    let objects_mid = Arc::clone(&objects);
    let (pub_tx, pub_rx) = mpsc::channel();
    let (go_tx, go_rx) = mpsc::channel();
    let (mid_tx, mid_rx) = mpsc::channel();
    let (done_tx, done_rx) = mpsc::channel();
    let door_bg = Arc::clone(&door);
    let handle = std::thread::spawn(move || {
        on_after_publish_again(move || {
            let _ = pub_tx.send(());
            let _ = go_rx.recv();
            let now = Instant::now();
            let gen_now = objects_mid
                .registry()
                .model_generation(MODEL)
                .expect("republished model gen");
            let lent = objects_mid.lent(&gen_now, Role::Single);
            let cell_before = format!("{:?}", lent.cell);
            let _ = PoolRecords::take_wire_cut_builds();
            let _ = PoolRecords::take_carrying_among_scans();
            let mut picks = BTreeSet::new();
            for id in 1..=6u8 {
                let mut mirror = frame_for(MODEL, id, u64::from(id));
                mirror.mirror = true;
                mirror.constraints = Some(proto::Constraints {
                    wire_modes: u32::from(WireModes::HTTP.bits()),
                    ..proto::Constraints::default()
                });
                let d = served_mirror(&store_mid, &objects_mid, mirror, GATEWAY, now);
                picks.extend(
                    d.pick()
                        .expect("mid-reload mirror HTTP pick")
                        .targets
                        .as_slice()
                        .iter()
                        .map(|t| t.id),
                );
            }
            let mut live = frame_for(MODEL, 99, 99);
            live.constraints = Some(proto::Constraints {
                wire_modes: u32::from(WireModes::HTTP.bits()),
                ..proto::Constraints::default()
            });
            let live_ok = served(&store_mid, &objects_mid, live, GATEWAY, (now, now), None)
                .pick()
                .is_some();
            let scans = PoolRecords::take_carrying_among_scans();
            let builds = PoolRecords::take_wire_cut_builds();
            let _ = mid_tx.send((cell_before, picks, live_ok, scans, builds));
        });
        let res = door_bg.apply(spec_json(2, "gold").into_bytes(), Format::Json);
        let _ = done_tx.send(res.is_ok());
    });

    pub_rx
        .recv_timeout(Duration::from_secs(2))
        .expect("publish_again must not block on held LocalReach::merged write lock");
    drop(merged_guard);
    let _ = go_tx.send(());
    let (cell_before, picks, live_ok, scans, builds) = mid_rx
        .recv_timeout(Duration::from_secs(2))
        .expect("mid-reload decisions complete before warm_all");
    let applied = done_rx
        .recv_timeout(Duration::from_secs(2))
        .expect("reload completes");
    handle.join().expect("reload thread joins");
    assert!(applied);
    assert!(
        !cell_before.contains("values: 0,"),
        "republished generation cell must already be warm before warm_all: {cell_before}"
    );
    assert_eq!(picks, BTreeSet::from([hg0, hg1]));
    assert!(live_ok);
    assert_eq!(
        builds, 0,
        "concurrent decision during reload must not build wire cuts"
    );
    assert_eq!(
        scans, 0,
        "concurrent decision during reload must not scan carrying_among before warm_all"
    );
}

#[test]
fn cold_labelled_http_mirror_decision_does_not_materialize_unlabelled_merge() {
    use crate::{engine::records::PoolRecords, store::Reachability};

    let store = Arc::new(MemoryStore::new());
    let objects = holder(&store);
    let add = |name: &str, model: &str, tier: &str, wire: WireModes, from: Reachability| {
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
            models: vec![model.to_owned()],
            dp_size: 1,
            max_running: Some(4),
            labels: [("tier".to_owned(), tier.to_owned())].into(),
            ..WorkerFacts::default()
        };
        written_ready(&store, &objects, facts)
    };
    let text = format!(
        r#"{{"apiVersion":"smg.policy/v1","generation":1,
            "view":{{"labels":["tier=gold","tier=live"]}},
            "profiles":{{"turns":{{"filter":["healthy"],"pick":"round-robin"}}}},
            "bindings":[
              {{"match":{{"model":"{MODEL}"}},"labels":["tier=live"],"profile":"turns",
                "shadow":{{"percent":100,"labels":["tier=gold"]}}}}]}}"#
    );
    let doc: PolicySpec = serde_json::from_str(&text).expect("shadow spec");
    store
        .apply(staged(
            &doc,
            &Controller::served_catalog(StageRegistry::builtin()),
        ))
        .expect("apply shadow spec");

    let hg0 = add(
        "cold-hg0",
        MODEL,
        "gold",
        WireModes::HTTP,
        Reachability::Gateway(GATEWAY),
    );
    let hg1 = add(
        "cold-hg1",
        MODEL,
        "gold",
        WireModes::HTTP,
        Reachability::Any,
    );
    add(
        "cold-live0",
        MODEL,
        "live",
        WireModes::HTTP,
        Reachability::Any,
    );
    add(
        "cold-gg0",
        MODEL,
        "gold",
        WireModes::GRPC,
        Reachability::Any,
    );

    let generation = objects
        .registry()
        .model_generation(MODEL)
        .expect("cold generation");
    let reach = objects.reach(&generation, Role::Single);
    let merges_before = reach.merges();
    let now = Instant::now();
    let _ = PoolRecords::take_wire_cut_builds();
    let _ = PoolRecords::take_carrying_among_scans();
    let mut mirror_picks = BTreeSet::new();
    for id in 1..=6u8 {
        let mut frame = frame_for(MODEL, id, u64::from(id));
        frame.mirror = true;
        frame.constraints = Some(proto::Constraints {
            wire_modes: u32::from(WireModes::HTTP.bits()),
            ..proto::Constraints::default()
        });
        let d = served_mirror(&store, &objects, frame, GATEWAY, now);
        let pick = d.pick().expect("cold HTTP mirror pick");
        mirror_picks.extend(pick.targets.as_slice().iter().map(|t| t.id));
    }
    assert_eq!(mirror_picks, BTreeSet::from([hg0, hg1]));
    assert_eq!(PoolRecords::take_wire_cut_builds(), 0);
    assert_eq!(PoolRecords::take_carrying_among_scans(), 0);
    assert_eq!(
        reach.merges(),
        merges_before,
        "cold labelled HTTP mirror decision must not materialize an unlabelled ListReach merge"
    );

    // Unlabelled binding alongside a labelled binding still returns both shared and owner HTTP workers.
    let mixed_text = format!(
        r#"{{"apiVersion":"smg.policy/v1","generation":2,
            "view":{{"labels":["tier=gold"]}},
            "profiles":{{"turns":{{"filter":["healthy"],"pick":"round-robin"}}}},
            "bindings":[
              {{"match":{{"model":"{MODEL}"}},"labels":["tier=gold"],"profile":"turns"}},
              {{"match":{{"model":"plain-model"}},"profile":"turns"}}]}}"#
    );
    let mixed_doc: PolicySpec = serde_json::from_str(&mixed_text).expect("mixed spec");
    store
        .apply(staged(
            &mixed_doc,
            &Controller::served_catalog(StageRegistry::builtin()),
        ))
        .expect("apply mixed spec");
    let plain_own = add(
        "plain-own",
        "plain-model",
        "silver",
        WireModes::HTTP,
        Reachability::Gateway(GATEWAY),
    );
    let plain_any = add(
        "plain-any",
        "plain-model",
        "silver",
        WireModes::HTTP,
        Reachability::Any,
    );
    add(
        "plain-grpc",
        "plain-model",
        "silver",
        WireModes::GRPC,
        Reachability::Any,
    );
    let mut plain_picks = BTreeSet::new();
    for id in 1..=6u8 {
        let mut frame = frame_for("plain-model", id, u64::from(id));
        frame.constraints = Some(proto::Constraints {
            wire_modes: u32::from(WireModes::HTTP.bits()),
            ..proto::Constraints::default()
        });
        let d = served(&store, &objects, frame, GATEWAY, (now, now), None);
        let pick = d.pick().expect("plain HTTP pick");
        plain_picks.extend(pick.targets.as_slice().iter().map(|t| t.id));
    }
    assert_eq!(plain_picks, BTreeSet::from([plain_own, plain_any]));
}

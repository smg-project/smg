use std::{collections::BTreeSet, sync::Arc, time::Instant};

use super::{
    super::{shed_of, written_ready},
    encode_frame, encoders_of, holder, pairs_of, served_encode, staged, GATEWAY,
};
use crate::{
    document::spec::{AppliedSpec, PolicySpec},
    engine::{
        decision::{Decision, PairSide, ShedReason},
        view::{Role, WireModes, WorkerId},
    },
    service::controller::{decision_slots::tests::encode::ENCODED, Controller},
    stages::registry::StageRegistry,
    store::{EncodeHandoff, EncodeOffer, MemoryStore, WorkerFacts},
    worker_host::{Members, Objects},
};

fn of_tier(
    store: &MemoryStore,
    objects: &Objects<Members>,
    (name, role): (&str, Role),
    tier: &str,
) -> WorkerId {
    let key = format!("http://{name}:8000");
    let encode = match role {
        Role::Encode | Role::Prefill => EncodeOffer {
            handoff: EncodeHandoff::Push,
            producer: role == Role::Encode,
            consumer: role == Role::Prefill,
            connector: Some("a".to_owned()),
            references: false,
            contract: None,
        },
        _ => EncodeOffer::default(),
    };
    let facts = WorkerFacts {
        key: key.clone(),
        engine: key,
        engine_kind: "one".to_owned(),
        incarnation: 1,
        role,
        wire_modes: WireModes::HTTP,
        models: vec![ENCODED.to_owned()],
        dp_size: 1,
        max_running: Some(4),
        encode,
        labels: [("tier".to_owned(), tier.to_owned())].into(),
        ..WorkerFacts::default()
    };
    written_ready(store, objects, facts)
}

fn long_requests_held_to_gold() -> AppliedSpec {
    let text = r#"{"apiVersion":"smg.policy/v1","generation":1,
        "view":{"labels":["tier=gold"]},
        "profiles":{
          "encoders":{"filter":["healthy"],"pick":"random"},
          "prefills":{"filter":["healthy"],"pick":"random"},
          "decodes":{"filter":["healthy"],"pick":"random"}},
        "bindings":[
          {"match":{"prompt_tokens":{"min":1024}},"labels":["tier=gold"],
           "plan":"epd",
           "profile":{"encode":"encoders","prefill":"prefills","decode":"decodes"}},
          {"plan":"epd",
           "profile":{"encode":"encoders","prefill":"prefills","decode":"decodes"}}]}"#;
    let document: PolicySpec = serde_json::from_str(text).expect("a well-formed document");
    staged(
        &document,
        &Controller::served_catalog(StageRegistry::builtin()),
    )
}

#[test]
fn a_fact_of_the_request_chooses_an_encode_requests_labels_through_a_served_controller() {
    let store = Arc::new(MemoryStore::new());
    let objects = holder(&store);
    let of = |side, tier| of_tier(&store, &objects, side, tier);
    of(("p0", Role::Prefill), "gold");
    let decode = of(("d0", Role::Decode), "gold");
    let encoder = of(("e0", Role::Encode), "gold");
    let decodes = ["d1", "d2"].map(|name| (name, Role::Decode));
    let encoders = ["e1", "e2"].map(|name| (name, Role::Encode));
    for side in decodes.into_iter().chain(encoders) {
        of(side, "silver");
    }
    let applied = store.apply(long_requests_held_to_gold());
    applied.expect("above the unbound start");
    let now = Instant::now();
    let named = |tokens: u32| {
        let (mut decodes, mut encoders) = (BTreeSet::new(), BTreeSet::new());
        for n in 1..=24 {
            let mut frame = encode_frame(n, 2);
            let facts = frame.facts.as_mut().expect("the case's frame has facts");
            facts.prompt_tokens = tokens;
            let (answer, placed) = served_encode(&store, &objects, frame, GATEWAY, now);
            decodes.extend(pairs_of(&answer).into_iter().map(|(_, decode)| decode));
            encoders.extend(encoders_of(placed.as_ref()));
        }
        (decodes, encoders)
    };
    let labelled = (BTreeSet::from([decode]), BTreeSet::from([encoder]));
    assert_eq!(named(1024), labelled, "a long request");
    let (decodes, encoders) = named(1023);
    assert_eq!((decodes.len(), encoders.len()), (3, 3), "a short request");
}

fn named_decodes_held_to_gold() -> AppliedSpec {
    let presets = PolicySpec::epd_presets("random", "round_robin", "consistent_hashing");
    let mut document = presets.expect("presets of this build");
    document.generation = 1;
    document.view.labels = vec!["tier=gold".to_owned()];
    document.bindings[0].labels = vec!["tier=gold".to_owned()];
    staged(
        &document,
        &Controller::served_catalog(StageRegistry::builtin()),
    )
}

/// Decode numbers index the full list lent to the frame, including workers excluded by labels.
#[test]
fn a_labelled_frame_named_on_its_decode_side_alone_counts_the_decodes_its_labels_leave_out() {
    let store = Arc::new(MemoryStore::new());
    let objects = holder(&store);
    let of = |side, tier| of_tier(&store, &objects, side, tier);
    of(("p0", Role::Prefill), "gold");
    let decode = of(("d0", Role::Decode), "gold");
    let encoder = of(("e0", Role::Encode), "gold");
    of(("d1", Role::Decode), "silver");
    of(("e1", Role::Encode), "silver");
    let applied = store.apply(named_decodes_held_to_gold());
    applied.expect("above the unbound start");
    let now = Instant::now();
    let labelled = (BTreeSet::from([decode]), BTreeSet::from([encoder]));
    let mut frame = encode_frame(1, 2);
    frame.named_worker = Some(0);
    let (answer, placed) = served_encode(&store, &objects, frame, GATEWAY, now);
    let decodes = pairs_of(&answer).into_iter().map(|(_, decode)| decode);
    let named = (
        decodes.collect::<BTreeSet<_>>(),
        encoders_of(placed.as_ref()).into_iter().collect(),
    );
    assert_eq!(named, labelled, "the number of the decode that carries");
    let missed = Some((ShedReason::NoEndpoints, "target-worker"));
    for number in 1..3 {
        let mut frame = encode_frame(1, 2);
        frame.named_worker = Some(number);
        let (answer, placed) = served_encode(&store, &objects, frame, GATEWAY, now);
        assert!(placed.is_none(), "{number}: a shed names no encoder");
        let side = match &answer {
            Decision::Shed(shed) => shed.side,
            other => panic!("{number}: a shed, not {other:?}"),
        };
        let said = (shed_of(&answer), side);
        assert_eq!(said, (missed, Some(PairSide::Decode)), "{number}");
    }
    let (mut decodes, mut encoders) = (BTreeSet::new(), BTreeSet::new());
    for n in 1..=8 {
        let (answer, placed) = served_encode(&store, &objects, encode_frame(n, 2), GATEWAY, now);
        decodes.extend(pairs_of(&answer).into_iter().map(|(_, decode)| decode));
        encoders.extend(encoders_of(placed.as_ref()));
    }
    assert_eq!(
        (decodes, encoders),
        labelled,
        "a frame that names no worker"
    );
}

#[test]
fn ignored_named_worker_on_narrowed_pd_and_epd_uses_precomputed_wire_cuts_without_scanning() {
    use super::super::{at_prefill, served_pair, PAIRED};
    use crate::{
        engine::records::PoolRecords,
        service::{controller::warm_lists, proto},
        store::Reachability,
    };

    let store = Arc::new(MemoryStore::new());
    let objects = holder(&store);
    let add = |model: &str, name: &str, role: Role, tier: &str, wire: WireModes| {
        let scheme = if wire == WireModes::HTTP {
            "http"
        } else {
            "grpc"
        };
        let key = format!("{scheme}://{name}:8000");
        let encode = match role {
            Role::Encode | Role::Prefill if model == ENCODED => EncodeOffer {
                handoff: EncodeHandoff::Push,
                producer: role == Role::Encode,
                consumer: role == Role::Prefill,
                connector: Some("a".to_owned()),
                references: false,
                contract: None,
            },
            _ => EncodeOffer::default(),
        };
        let facts = WorkerFacts {
            key: key.clone(),
            engine: key,
            engine_kind: "one".to_owned(),
            incarnation: 1,
            role,
            wire_modes: wire,
            reachable_from: Reachability::Any,
            models: vec![model.to_owned()],
            dp_size: 1,
            max_running: Some(4),
            encode,
            labels: [("tier".to_owned(), tier.to_owned())].into(),
            ..WorkerFacts::default()
        };
        written_ready(&store, &objects, facts)
    };
    let pd_p = add(PAIRED, "pd-ph0", Role::Prefill, "gold", WireModes::HTTP);
    add(PAIRED, "pd-pg0", Role::Prefill, "gold", WireModes::GRPC);
    let pd_d = add(PAIRED, "pd-dh0", Role::Decode, "gold", WireModes::HTTP);
    add(PAIRED, "pd-dg0", Role::Decode, "gold", WireModes::GRPC);

    let epd_p = add(ENCODED, "epd-ph0", Role::Prefill, "gold", WireModes::HTTP);
    add(ENCODED, "epd-pg0", Role::Prefill, "gold", WireModes::GRPC);
    let epd_d = add(ENCODED, "epd-dh0", Role::Decode, "gold", WireModes::HTTP);
    add(ENCODED, "epd-dg0", Role::Decode, "gold", WireModes::GRPC);
    let epd_e = add(ENCODED, "epd-eh0", Role::Encode, "gold", WireModes::HTTP);
    add(ENCODED, "epd-eg0", Role::Encode, "gold", WireModes::GRPC);

    let text = format!(
        r#"{{"apiVersion":"smg.policy/v1","generation":1,
            "view":{{"labels":["tier=gold"],
              "routing_key":{{"sources":[{{"header":"x-talk"}},{{"header":"x-smg-target-worker","target":true}}]}}}},
            "profiles":{{
              "turns":{{"filter":["healthy"],"pick":"round-robin"}},
              "named":{{"filter":["healthy"],"score":["consistent-hash"],"pick":"best"}}}},
            "bindings":[
              {{"match":{{"model":"{PAIRED}"}},"labels":["tier=gold"],"plan":"pd-pair",
                "profile":{{"prefill":"turns","decode":"turns"}}}},
              {{"match":{{"model":"{ENCODED}","prompt_tokens":{{"max":100}}}},"labels":["tier=gold"],"plan":"epd",
                "profile":{{"encode":"turns","prefill":"turns","decode":"turns"}}}},
              {{"match":{{"model":"{ENCODED}"}},"labels":["tier=gold"],"plan":"epd",
                "profile":{{"encode":"turns","prefill":"turns","decode":"named"}}}}]}}"#
    );
    let doc: PolicySpec = serde_json::from_str(&text).expect("pd+epd labelled spec");
    store
        .apply(staged(
            &doc,
            &Controller::served_catalog(StageRegistry::builtin()),
        ))
        .expect("apply spec");
    warm_lists::warm_all(&store, &objects);
    let now = Instant::now();

    let _ = PoolRecords::take_carrying_among_scans();
    let mut pd_frame = at_prefill(1, WireModes::HTTP, None);
    pd_frame.named_worker = Some(0);
    let pd_ans = served_pair(&store, &objects, pd_frame, GATEWAY, now);
    assert_eq!(pairs_of(&pd_ans), vec![(pd_p, pd_d)]);

    let mut epd_frame = encode_frame(2, 2);
    epd_frame.facts.as_mut().expect("facts").prompt_tokens = 50;
    epd_frame.named_worker = Some(0);
    epd_frame.constraints = Some(proto::Constraints {
        wire_modes: u32::from(WireModes::HTTP.bits()),
        ..Default::default()
    });
    let (epd_ans, placed) = served_encode(&store, &objects, epd_frame, GATEWAY, now);
    assert_eq!(pairs_of(&epd_ans), vec![(epd_p, epd_d)]);
    assert_eq!(encoders_of(placed.as_ref()), vec![epd_e, epd_e]);
    assert_eq!(
        PoolRecords::take_carrying_among_scans(),
        0,
        "ignored named_worker forwarding unchanged PD/EPD projections must not scan"
    );

    // Honored named_worker targeting an out-of-range index must stay restricted (shed), not fall back to wire cut.
    let mut honored = encode_frame(3, 2);
    honored.facts.as_mut().expect("facts").prompt_tokens = 200;
    honored.named_worker = Some(9);
    honored.constraints = Some(proto::Constraints {
        wire_modes: u32::from(WireModes::HTTP.bits()),
        ..Default::default()
    });
    let (honored_ans, honored_placed) = served_encode(&store, &objects, honored, GATEWAY, now);
    assert!(honored_placed.is_none());
    assert_eq!(
        shed_of(&honored_ans),
        Some((ShedReason::NoEndpoints, "target-worker"))
    );
}

#[test]
fn narrowed_pd_epd_and_later_decode_borrow_precomputed_wire_cuts_without_scanning() {
    use smg_worker::load::state::LoadSnapshot;

    use super::super::{at_call, at_prefill, served_call, served_pair, OTHER, PAIRED};
    use crate::{
        engine::records::PoolRecords,
        service::{controller::warm_lists, proto},
        store::Reachability,
        tracking::LeaseId,
    };

    let store = Arc::new(MemoryStore::new());
    let objects = holder(&store);
    let add =
        |model: &str, name: &str, role: Role, tier: &str, wire: WireModes, from: Reachability| {
            let scheme = if wire == WireModes::HTTP {
                "http"
            } else {
                "grpc"
            };
            let key = format!("{scheme}://{name}:8000");
            let encode = match role {
                Role::Encode | Role::Prefill if model == ENCODED => EncodeOffer {
                    handoff: EncodeHandoff::Push,
                    producer: role == Role::Encode,
                    consumer: role == Role::Prefill,
                    connector: Some("a".to_owned()),
                    references: false,
                    contract: None,
                },
                _ => EncodeOffer::default(),
            };
            let facts = WorkerFacts {
                key: key.clone(),
                engine: key,
                engine_kind: "one".to_owned(),
                incarnation: 1,
                role,
                wire_modes: wire,
                reachable_from: from,
                models: vec![model.to_owned()],
                dp_size: 1,
                max_running: Some(4),
                encode,
                labels: [("tier".to_owned(), tier.to_owned())].into(),
                ..WorkerFacts::default()
            };
            written_ready(&store, &objects, facts)
        };

    let pd_p = add(
        PAIRED,
        "np-ph0",
        Role::Prefill,
        "gold",
        WireModes::HTTP,
        Reachability::Any,
    );
    add(
        PAIRED,
        "np-ps0",
        Role::Prefill,
        "silver",
        WireModes::HTTP,
        Reachability::Any,
    );
    add(
        PAIRED,
        "np-pg0",
        Role::Prefill,
        "gold",
        WireModes::GRPC,
        Reachability::Any,
    );
    let pd_d_any = add(
        PAIRED,
        "np-dh-any",
        Role::Decode,
        "gold",
        WireModes::HTTP,
        Reachability::Any,
    );
    let pd_d_gw = add(
        PAIRED,
        "np-dh-gw",
        Role::Decode,
        "gold",
        WireModes::HTTP,
        Reachability::Gateway(GATEWAY),
    );
    add(
        PAIRED,
        "np-dh-other",
        Role::Decode,
        "gold",
        WireModes::HTTP,
        Reachability::Gateway(OTHER),
    );
    add(
        PAIRED,
        "np-ds0",
        Role::Decode,
        "silver",
        WireModes::HTTP,
        Reachability::Any,
    );
    add(
        PAIRED,
        "np-dg0",
        Role::Decode,
        "gold",
        WireModes::GRPC,
        Reachability::Any,
    );

    let epd_p = add(
        ENCODED,
        "ne-ph0",
        Role::Prefill,
        "gold",
        WireModes::HTTP,
        Reachability::Any,
    );
    add(
        ENCODED,
        "ne-pg0",
        Role::Prefill,
        "gold",
        WireModes::GRPC,
        Reachability::Any,
    );
    let epd_d_any = add(
        ENCODED,
        "ne-dh-any",
        Role::Decode,
        "gold",
        WireModes::HTTP,
        Reachability::Any,
    );
    let epd_d_gw = add(
        ENCODED,
        "ne-dh-gw",
        Role::Decode,
        "gold",
        WireModes::HTTP,
        Reachability::Gateway(GATEWAY),
    );
    add(
        ENCODED,
        "ne-dh-other",
        Role::Decode,
        "gold",
        WireModes::HTTP,
        Reachability::Gateway(OTHER),
    );
    add(
        ENCODED,
        "ne-dg0",
        Role::Decode,
        "gold",
        WireModes::GRPC,
        Reachability::Any,
    );
    let epd_e = add(
        ENCODED,
        "ne-eh0",
        Role::Encode,
        "gold",
        WireModes::HTTP,
        Reachability::Any,
    );
    add(
        ENCODED,
        "ne-es0",
        Role::Encode,
        "silver",
        WireModes::HTTP,
        Reachability::Any,
    );
    add(
        ENCODED,
        "ne-eg0",
        Role::Encode,
        "gold",
        WireModes::GRPC,
        Reachability::Any,
    );

    let text = format!(
        r#"{{"apiVersion":"smg.policy/v1","generation":1,
            "view":{{"labels":["tier=gold"]}},
            "profiles":{{"turns":{{"filter":["healthy"],"pick":"round-robin"}}}},
            "bindings":[
              {{"match":{{"model":"{PAIRED}"}},"labels":["tier=gold"],"plan":"pd-pair",
                "profile":{{"prefill":"turns","decode":"turns"}}}},
              {{"match":{{"model":"{ENCODED}"}},"labels":["tier=gold"],"plan":"epd",
                "profile":{{"encode":"turns","prefill":"turns","decode":"turns"}}}}]}}"#
    );
    let doc: PolicySpec = serde_json::from_str(&text).expect("pd+epd labelled spec");
    store
        .apply(staged(
            &doc,
            &Controller::served_catalog(StageRegistry::builtin()),
        ))
        .expect("apply spec");
    warm_lists::warm_all(&store, &objects);
    let now = Instant::now();
    let loads = Arc::new(LoadSnapshot::default());

    let pd_gen = objects.registry().model_generation(PAIRED).expect("pd gen");
    let pd_decode_reach = objects.reach(&pd_gen, Role::Decode);
    let epd_gen = objects
        .registry()
        .model_generation(ENCODED)
        .expect("epd gen");
    let epd_decode_reach = objects.reach(&epd_gen, Role::Decode);
    let (pd_merges_0, epd_merges_0) = (pd_decode_reach.merges(), epd_decode_reach.merges());

    let _ = PoolRecords::take_carrying_among_scans();
    let mut pd_decodes = BTreeSet::new();
    for n in 1..=6u8 {
        let ans = served_pair(
            &store,
            &objects,
            at_prefill(n, WireModes::HTTP, None),
            GATEWAY,
            now,
        );
        let pairs = pairs_of(&ans);
        assert!(!pairs.is_empty());
        for (p, d) in pairs {
            assert_eq!(p, pd_p);
            pd_decodes.insert(d);
        }
    }
    assert_eq!(pd_decodes, BTreeSet::from([pd_d_any, pd_d_gw]));

    let mut later_decodes = BTreeSet::new();
    for n in 1..=6u8 {
        let call = at_call(20 + n, LeaseId(u64::from(n)), WireModes::HTTP, None);
        let ans = served_call(
            &store,
            &objects,
            call,
            (GATEWAY, now),
            (pd_p, None),
            (&loads, None),
        );
        let pairs = pairs_of(&ans);
        assert!(!pairs.is_empty());
        for (p, d) in pairs {
            assert_eq!(p, pd_p);
            later_decodes.insert(d);
        }
    }
    assert_eq!(later_decodes, BTreeSet::from([pd_d_any, pd_d_gw]));

    let mut epd_decodes = BTreeSet::new();
    for n in 1..=6u8 {
        let mut frame = encode_frame(40 + n, 2);
        frame.constraints = Some(proto::Constraints {
            wire_modes: u32::from(WireModes::HTTP.bits()),
            ..Default::default()
        });
        let (ans, placed) = served_encode(&store, &objects, frame, GATEWAY, now);
        let pairs = pairs_of(&ans);
        assert!(!pairs.is_empty());
        for (p, d) in pairs {
            assert_eq!(p, epd_p);
            epd_decodes.insert(d);
        }
        assert_eq!(encoders_of(placed.as_ref()), vec![epd_e, epd_e]);
    }
    assert_eq!(epd_decodes, BTreeSet::from([epd_d_any, epd_d_gw]));

    assert_eq!(
        PoolRecords::take_carrying_among_scans(),
        0,
        "narrowed PD, EPD, and later-decode must borrow precomputed cuts without scanning"
    );
    assert_eq!(pd_decode_reach.merges(), pd_merges_0);
    assert_eq!(epd_decode_reach.merges(), epd_merges_0);
}

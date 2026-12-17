//! A matched binding's labels restrict all three pools by registration.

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

/// The encoders and prefills share one runtime and form one push class.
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

/// Each role uses a seeded draw among eligible workers.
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

/// Only the decode ring reads the worker number.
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

//! The cases of an encode request's frame whose binding holds its workers
//! to labels (`match.labels`): the served decision holds each of the
//! request's three lists to the workers whose registrations carry them.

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

/// A ready member `name` of [`ENCODED`] in `role`, dialed on the HTTP wire,
/// whose registration carries `tier` under the label of that name. An
/// encoder and a prefill state their ends of one push under one runtime, as
/// the members of the other encode cases do: one encode class.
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

/// The encode plan's document of two `epd` bindings told apart by a
/// prompt's size, each side by a seeded draw, as a controller's store
/// applies it. The first takes a prompt of 1,024 tokens and more and holds
/// its workers to those of the tier `gold`. The second takes the rest and
/// lists no label.
fn long_requests_held_to_gold() -> AppliedSpec {
    let text = r#"{"apiVersion":"smg.policy/v1","generation":1,
        "view":{"labels":["tier=gold"]},
        "profiles":{
          "encoders":{"filter":["healthy"],"pick":"random"},
          "prefills":{"filter":["healthy"],"pick":"random"},
          "decodes":{"filter":["healthy"],"pick":"random"}},
        "bindings":[
          {"match":{"prompt_tokens":{"min":1024},"labels":["tier=gold"]},
           "plan":"epd",
           "profiles":{"encode":"encoders","prefill":"prefills","decode":"decodes"}},
          {"plan":"epd",
           "profiles":{"encode":"encoders","prefill":"prefills","decode":"decodes"}}]}"#;
    let document: PolicySpec = serde_json::from_str(text).expect("a well-formed document");
    staged(
        &document,
        &Controller::served_catalog(StageRegistry::builtin()),
    )
}

/// A fact of the request chooses the labels an encode request's lists are
/// held to through a served controller: the frame states the request's
/// facts, and its binding is found by them. One prefill stands, and one
/// decode of three and one encoder of three carry the tier. A long prompt's
/// frame is the labelled binding's: it is answered that decode, and each of
/// its items that encoder. A short prompt's frame is the binding's that
/// lists no label: its frames are answered each of the three decodes and
/// each of the three encoders.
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
    // The decodes and the encoders that 24 frames of two items each are
    // answered, for requests of `tokens` token ids.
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

/// The encode plan's document whose decode side alone is the plain hash
/// ring, so that side alone reads a request's number, with its one binding
/// held to the workers of the tier `gold`, as a controller's store applies
/// it.
fn named_decodes_held_to_gold() -> AppliedSpec {
    let presets = PolicySpec::epd_presets("random", "round_robin", "consistent_hashing");
    let mut document = presets.expect("presets of this build");
    document.generation = 1;
    document.view.labels = vec!["tier=gold".to_owned()];
    document.bindings[0].matcher.labels = vec!["tier=gold".to_owned()];
    staged(
        &document,
        &Controller::served_catalog(StageRegistry::builtin()),
    )
}

/// An encode request's frame named on its decode side alone has its number
/// counted among the decodes it is lent, whatever their labels, where its
/// binding lists labels. One prefill, one decode of two and one encoder of
/// two carry the tier. The number of the decode that carries it is
/// answered that decode, and each item the encoder that carries it. The
/// number of the other decode, and one past the count, are shed under
/// `target-worker`, for the decode's side. A frame that names no worker is
/// answered the decode and the encoder that carry the tier.
///
/// The one call:
/// `a_labelled_encode_request_named_on_its_decode_side_alone_counts_the_decodes_its_labels_leave_out`.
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

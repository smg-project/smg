//! The cases of an encode request's frame whose binding holds its workers
//! to labels (`match.labels`): the served decision holds each of the
//! request's three lists to the workers whose registrations carry them.

use std::{collections::BTreeSet, sync::Arc, time::Instant};

use super::{
    super::written_ready, encode_frame, encoders_of, holder, pairs_of, served_encode, staged,
    GATEWAY,
};
use crate::{
    document::spec::{AppliedSpec, PolicySpec},
    engine::view::{Role, WireModes, WorkerId},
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

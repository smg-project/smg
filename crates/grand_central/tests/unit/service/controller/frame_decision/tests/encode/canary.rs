//! The cases of an `epd` binding's canary that names a profile for the
//! encode side, at a controller's deciding call. An encode request's frame
//! is decided by the engine's one pass, which asks the canary for that
//! profile ahead of the pair, by the frame's own facts. So a frame the
//! canary takes has each item placed by the canary's encode profile and
//! its pair decided by the canary's, and every other frame has both from
//! the binding's own. Beside a match on the request the canary is the one
//! of the binding the frame's facts find.

use std::{
    sync::{Arc, OnceLock},
    time::Instant,
};

use super::{encoders_of, holder, member, served_encode, staged, GATEWAY};
use crate::{
    document::spec::PolicySpec,
    engine::{
        framework::Filter,
        view::{Candidate, Constraints, RequestFacts, Role, WireModes, WorkerId},
    },
    service::{
        controller::{
            decision_slots::tests::encode::{frame_of, ENCODED, PUSHING},
            Controller,
        },
        proto,
    },
    stages::{lifecycle::Lifecycle, registry::StageRegistry},
    store::MemoryStore,
};

/// A filter of a host's own build that refuses one worker: the one its
/// cell names, once the case has written its workers.
#[derive(Debug)]
struct Refuses(&'static str, Arc<OnceLock<WorkerId>>);

impl Lifecycle for Refuses {}

impl Filter for Refuses {
    fn name(&self) -> &'static str {
        self.0
    }

    fn keep(&self, _: &RequestFacts<'_>, row: &Candidate, _: &Constraints<'_>) -> bool {
        self.1.get() != Some(&row.id)
    }
}

/// An `epd` binding's canary names a profile for each of the three sides,
/// and takes the frames that carry its header. The binding's own encode
/// profile refuses the second encoder and the canary's the first, so an
/// item's encoder says which profile placed it. A frame that carries the
/// header is the canary's on both counts: its pair is decided by the
/// canary's prefill profile, and each of its items goes to the second
/// encoder. A frame without it is the binding's own on both.
///
/// The spec stands over the catalog a controller validates a document
/// over, which says of itself that a later decode follows its pair's first
/// decision: the standalone service takes the canary's encode profile
/// where it takes the pair's canary.
#[test]
fn an_encode_frames_items_are_its_canarys_where_its_pair_is_at_a_controller() {
    // The places of the two prefill profiles among the document's six,
    // which it orders by name.
    const NEXT_PREFILLS: u16 = 4;
    const PREFILLS: u16 = 5;
    let (first, second) = (Arc::new(OnceLock::new()), Arc::new(OnceLock::new()));
    let mut catalog = StageRegistry::builtin();
    for (name, cell) in [("not-first", &first), ("not-second", &second)] {
        let cell = Arc::clone(cell);
        let stage = move || -> Box<dyn Filter> { Box::new(Refuses(name, Arc::clone(&cell))) };
        catalog.filter(name, stage).expect("a free name");
    }
    let document: PolicySpec = serde_json::from_str(
        r#"{
          "apiVersion": "smg.policy/v1",
          "generation": 1,
          "view": { "headers": ["x-canary"] },
          "profiles": {
            "decodes": { "filter": ["healthy"], "pick": "random" },
            "encoders": { "filter": ["healthy", "not-second"], "pick": "random" },
            "next-decodes": { "filter": ["healthy"], "pick": "random" },
            "next-encoders": { "filter": ["healthy", "not-first"], "pick": "random" },
            "next-prefills": { "filter": ["healthy"], "pick": "random" },
            "prefills": { "filter": ["healthy"], "pick": "random" }
          },
          "bindings": [
            { "plan": "epd",
              "profiles": { "encode": "encoders", "prefill": "prefills", "decode": "decodes" },
              "canary": { "header": { "name": "x-canary", "values": ["on"] },
                "profiles": { "encode": "next-encoders", "prefill": "next-prefills",
                              "decode": "next-decodes" } } }
          ]
        }"#,
    )
    .expect("a policy document");
    let served = Controller::served_catalog(catalog);
    let store = Arc::new(MemoryStore::new());
    let objects = holder(&store);
    store
        .apply(staged(&document, &served))
        .expect("above the unbound start");
    member(&store, &objects, "p0", Role::Prefill, PUSHING);
    member(&store, &objects, "d0", Role::Decode, PUSHING);
    let e0 = member(&store, &objects, "e0", Role::Encode, PUSHING);
    let e1 = member(&store, &objects, "e1", Role::Encode, PUSHING);
    first.set(e0).expect("written once");
    second.set(e1).expect("written once");
    let now = Instant::now();
    for n in 1..=32_u8 {
        let canary = n % 2 == 0;
        let mut frame = frame_of(ENCODED, n, 2, WireModes::NONE, None);
        if canary {
            // A frame names a header by its place in the view.
            let facts = frame.facts.as_mut().expect("the case's frame has facts");
            facts.headers = vec![proto::Header {
                name: 0,
                value: "on".to_owned(),
            }];
        }
        let (decision, placed) = served_encode(&store, &objects, frame, GATEWAY, now);
        let (prefills, encoder) = if canary {
            (NEXT_PREFILLS, e1)
        } else {
            (PREFILLS, e0)
        };
        assert_eq!(decision.trace().made_under(), Some(prefills), "frame {n}");
        assert_eq!(encoders_of(placed.as_ref()), [encoder; 2], "frame {n}");
    }
}

/// Two `epd` bindings by a prompt's size at a controller's deciding call,
/// each with a canary. A prompt of a hundred tokens or more takes the
/// first binding, whose canary takes the frames that carry its header and
/// names a profile for the prefill side and for the encode side. Every
/// other frame takes the second binding, whose canary takes every frame of
/// its own and names a prefill profile alone. An encode request's frame is
/// asked the canary of the binding its own facts find. A long prompt that
/// carries the header is the first canary's on both counts, and one
/// without it the bindings' own on both. A short prompt's pair is the
/// second canary's and its items go by the bindings' own encode profile,
/// with the header or without it.
#[test]
fn an_encode_frame_beside_a_match_is_asked_the_canary_of_the_binding_its_facts_find() {
    // The places of the three prefill profiles among the document's six,
    // which it orders by name.
    const LONG_PREFILLS: u16 = 3;
    const PREFILLS: u16 = 4;
    const SHORT_PREFILLS: u16 = 5;
    let (first, second) = (Arc::new(OnceLock::new()), Arc::new(OnceLock::new()));
    let mut catalog = StageRegistry::builtin();
    for (name, cell) in [("not-first", &first), ("not-second", &second)] {
        let cell = Arc::clone(cell);
        let stage = move || -> Box<dyn Filter> { Box::new(Refuses(name, Arc::clone(&cell))) };
        catalog.filter(name, stage).expect("a free name");
    }
    let document: PolicySpec = serde_json::from_str(
        r#"{
          "apiVersion": "smg.policy/v1",
          "generation": 1,
          "view": { "headers": ["x-canary"] },
          "profiles": {
            "decodes": { "filter": ["healthy"], "pick": "random" },
            "encoders": { "filter": ["healthy", "not-second"], "pick": "random" },
            "long-encoders": { "filter": ["healthy", "not-first"], "pick": "random" },
            "long-prefills": { "filter": ["healthy"], "pick": "random" },
            "prefills": { "filter": ["healthy"], "pick": "random" },
            "short-prefills": { "filter": ["healthy"], "pick": "random" }
          },
          "bindings": [
            { "match": { "prompt_tokens": { "min": 100 } }, "plan": "epd",
              "profiles": { "encode": "encoders", "prefill": "prefills", "decode": "decodes" },
              "canary": { "header": { "name": "x-canary", "values": ["on"] },
                "profiles": { "encode": "long-encoders", "prefill": "long-prefills" } } },
            { "plan": "epd",
              "profiles": { "encode": "encoders", "prefill": "prefills", "decode": "decodes" },
              "canary": { "percent": 100, "profiles": { "prefill": "short-prefills" } } }
          ]
        }"#,
    )
    .expect("a policy document");
    let served = Controller::served_catalog(catalog);
    let store = Arc::new(MemoryStore::new());
    let objects = holder(&store);
    store
        .apply(staged(&document, &served))
        .expect("above the unbound start");
    member(&store, &objects, "p0", Role::Prefill, PUSHING);
    member(&store, &objects, "d0", Role::Decode, PUSHING);
    let e0 = member(&store, &objects, "e0", Role::Encode, PUSHING);
    let e1 = member(&store, &objects, "e1", Role::Encode, PUSHING);
    first.set(e0).expect("written once");
    second.set(e1).expect("written once");
    let now = Instant::now();
    for n in 1..=32_u8 {
        let (long, carried) = (n % 2 == 0, n % 4 < 2);
        let mut frame = frame_of(ENCODED, n, 2, WireModes::NONE, None);
        let facts = frame.facts.as_mut().expect("the case's frame has facts");
        facts.prompt_tokens = if long { 100 } else { 99 };
        if carried {
            // A frame names a header by its place in the view.
            facts.headers = vec![proto::Header {
                name: 0,
                value: "on".to_owned(),
            }];
        }
        let (decision, placed) = served_encode(&store, &objects, frame, GATEWAY, now);
        let (prefills, encoder) = match (long, carried) {
            (true, true) => (LONG_PREFILLS, e1),
            (true, false) => (PREFILLS, e0),
            (false, _) => (SHORT_PREFILLS, e0),
        };
        let stated = (n, long, carried);
        assert_eq!(decision.trace().made_under(), Some(prefills), "{stated:?}");
        assert_eq!(encoders_of(placed.as_ref()), [encoder; 2], "{stated:?}");
    }
}

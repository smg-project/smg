//! The matched `epd` binding's canary uses the frame's facts before the pair decision.
//! Its choice covers both the pair and the items. If the canary omits an encode profile,
//! the binding's own profile places the items. Under the controller's catalog, a later
//! decode follows the initial canary choice.
//! Profile indices follow name order. Header indices follow the view.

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

/// The filter is registered before the fixture knows the worker ID.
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

/// Opposite exclusions identify the encode profile independently of the prefill trace.
#[test]
fn an_encode_frames_items_are_its_canarys_where_its_pair_is_at_a_controller() {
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
              "profile": { "encode": "encoders", "prefill": "prefills", "decode": "decodes" },
              "canary": { "header": { "name": "x-canary", "values": ["on"] },
                "profile": { "encode": "next-encoders", "prefill": "next-prefills",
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

/// The short prompt always takes its prefill-only canary, regardless of the header.
#[test]
fn an_encode_frame_beside_a_match_is_asked_the_canary_of_the_binding_its_facts_find() {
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
              "profile": { "encode": "encoders", "prefill": "prefills", "decode": "decodes" },
              "canary": { "header": { "name": "x-canary", "values": ["on"] },
                "profile": { "encode": "long-encoders", "prefill": "long-prefills" } } },
            { "plan": "epd",
              "profile": { "encode": "encoders", "prefill": "prefills", "decode": "decodes" },
              "canary": { "percent": 100, "profile": { "prefill": "short-prefills" } } }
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

//! A frame whose request names a profile, under a binding with a canary, with and without a
//! shadow, at a controller.

use super::*;
use crate::{engine::decision::PROFILE_OVERRIDE, service::controller::Controller};

/// One binding written as `binding`, over `first` (the first worker each time), `shade`
/// (`first` under another name) and `turns` (the next worker in rotation).
fn served_spec(binding: &str) -> AppliedSpec {
    let text = format!(
        r#"{{"apiVersion":"smg.policy/v1","generation":1,
            "profiles":{{
              "first":{{"filter":["healthy"],"pick":"passthrough"}},
              "shade":{{"filter":["healthy"],"pick":"passthrough"}},
              "turns":{{"filter":["healthy"],"pick":"round-robin"}}}},
            "bindings":[{binding}]}}"#
    );
    let document: PolicySpec = serde_json::from_str(&text).expect("a well-formed document");
    staged(
        &document,
        &Controller::served_catalog(StageRegistry::builtin()),
    )
}

fn naming(id: u8, name: &[u8]) -> proto::DecideRequest {
    proto::DecideRequest {
        named_profile: name.to_vec(),
        ..frame_for(MODEL, id, u64::from(id))
    }
}

/// A frame that names the binding's own profile is decided as one that names none, so the
/// canary draws it: here the canary takes every request, and its rotation decides them.
#[test]
fn a_frame_that_names_the_bindings_own_profile_is_drawn_by_its_canary() {
    let store = Arc::new(MemoryStore::new());
    let objects = holder(&store);
    fleet(&store, &objects);
    let canary = r#""canary":{"profile":"turns","percent":100}"#;
    let binding = format!(r#"{{"profile":"first","override":"allowed",{canary}}}"#);
    store
        .apply(served_spec(&binding))
        .expect("above the unbound start");
    let now = Instant::now();
    let decided = |id: u8, name: &[u8]| {
        served(
            &store,
            &objects,
            naming(id, name),
            GATEWAY,
            (now, now),
            None,
        )
    };
    let (mut plain, mut own) = (BTreeSet::new(), BTreeSet::new());
    for id in 1..=8 {
        plain.extend(first(&decided(id, b"")));
        own.extend(first(&decided(id, b"first")));
    }
    assert_eq!(
        plain.len(),
        3,
        "the canary's rotation decides a plain frame"
    );
    assert_eq!(own.len(), 3, "and one that names the binding's own profile");
}

/// Beside a canary, the shadow is due for a frame that names another profile: the override
/// skips the draw. A frame that names the shadow's profile is declined.
#[test]
fn a_shadow_beside_a_canary_is_due_for_each_frame_that_names_another_profile() {
    let store = Arc::new(MemoryStore::new());
    let objects = holder(&store);
    fleet(&store, &objects);
    let canary = r#""canary":{"profile":"turns","percent":50}"#;
    let binding =
        format!(r#"{{"profile":"first","shadow":"shade","override":"allowed",{canary}}}"#);
    store
        .apply(served_spec(&binding))
        .expect("above the unbound start");
    let now = Instant::now();
    let decided = |id: u8, name: &[u8]| {
        let frame = naming(id, name);
        served_booked(&store, &objects, frame, GATEWAY, (now, now), None)
    };
    let mut turned = BTreeSet::new();
    for id in 1..=6 {
        let (decision, booked) = decided(id, b"turns");
        turned.extend(first(&decision));
        let said = booked.said.map(|said| said.binding);
        assert_eq!(said, Some(0), "frame {id}: the binding's shadow is due");
    }
    assert_eq!(turned.len(), 3, "the named profile takes turns");
    let declined = Some((ShedReason::PolicyDeclined, PROFILE_OVERRIDE));
    let (shed, _) = decided(7, b"shade");
    assert_eq!(shed_of(&shed), declined, "the shadow's name");
}

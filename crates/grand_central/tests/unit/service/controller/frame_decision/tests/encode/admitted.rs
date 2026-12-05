//! An encode request's frame under an admission of its `epd` binding, in
//! the standalone service. The deciding thread's entry asks the admission
//! ahead of the decision, under `log-only`: the request is counted, and
//! decided all the same. Under `enforce` the service's door refuses the
//! spec: a frame with an item takes no ticket there.

use super::*;
use crate::{
    document::spec::SpecError,
    engine::AdmissionResult,
    service::controller::{decision_slots::tests::admitted::admitting, Controller},
};

/// What the store's admission counted of band 0: the requests that
/// passed, then those it would hold.
fn judged(store: &MemoryStore) -> [u64; 2] {
    let mut judged = [0; 2];
    store.deciding(|world| {
        let admitted = world.spec().engine().admitted();
        let admitted = admitted.expect("an admission that is on");
        admitted.counts(|count| {
            if count.band == Some(0) {
                judged[usize::from(count.result == AdmissionResult::WouldHold)] = count.count;
            }
        });
    });
    judged
}

/// A frame with items under an `epd` binding whose admission is on. The
/// service asks the admission once a request, at the deciding thread's
/// entry, and decides the request for its pair and its item's encoder.
/// The line counts the prefills' sends against a capacity the case does
/// not reach, so each request is counted `passed`.
#[test]
fn an_encode_requests_frame_is_asked_of_its_bindings_admission() {
    let line = r#"{ "pool": "prefill", "used": { "sent.requests": 1 }, "capacity": 4 }"#;
    let binding = r#"{ "plan": "epd", "admission": "batch",
        "profiles": { "encode": "p", "prefill": "p", "decode": "p" } }"#;
    let store = Arc::new(MemoryStore::new());
    let applied = store.apply(admitting(line, binding));
    applied.expect("above the unbound start");
    let objects = holder(&store);
    let p = member(&store, &objects, "p0", Role::Prefill, PUSHING);
    let d = member(&store, &objects, "d0", Role::Decode, PUSHING);
    let e = member(&store, &objects, "e0", Role::Encode, PUSHING);
    let now = Instant::now();
    for n in 1..=2 {
        let frame = encode_frame(n, 1);
        let (answer, placed) = served_encode(&store, &objects, frame, GATEWAY, now);
        assert_eq!(pairs_of(&answer), [(p, d)], "frame {n}: {answer:?}");
        assert_eq!(encoders_of(placed.as_ref()), [e], "frame {n}");
    }
    assert_eq!(judged(&store), [2, 0], "each request is asked once");
}

/// The service's door refuses an admission with a line under `enforce` on
/// an `epd` binding, by the binding's `admission`, as not in this build.
/// A frame with an item is decided where no lease is issued, and takes no
/// step there: the service takes no spec whose hold it would not keep. A
/// host that holds requests in its own process takes the same spec.
#[test]
fn the_services_door_refuses_enforce_on_an_epd_binding() {
    let document = r#"{
          "apiVersion": "smg.policy/v1",
          "generation": 1,
          "view": { "max_report_age_ms": 60000 },
          "profiles": { "p": { "pick": "random" } },
          "admissions": { "batch": {
            "enabled": true,
            "mode": "enforce",
            "priority": { "min": 0, "max": 0 },
            "lines": [{ "pool": "prefill", "used": { "sent.requests": 1 }, "capacity": 1 }],
            "queue_timeout_ms": 60000,
            "queue_size": 8,
            "retry_after_s": { "min": 1, "max": 2 }
          } },
          "bindings": [{ "plan": "epd", "admission": "batch",
            "profiles": { "encode": "p", "prefill": "p", "decode": "p" } }]
        }"#;
    let document: PolicySpec = serde_json::from_str(document).expect("a document of this build");
    let served = Controller::served_catalog(StageRegistry::builtin());
    let Err(refused) = AppliedSpec::validate_in(&document, &served, &[]) else {
        panic!("the service takes `enforce` on an `epd` binding");
    };
    let SpecError::NotInBuild { path, .. } = refused else {
        panic!("another refusal: {refused}");
    };
    assert_eq!(path, "bindings[0].admission");
    let own = StageRegistry::builtin()
        .stating_priorities()
        .holding_requests();
    let taken = AppliedSpec::validate_in(&document, &own, &[]);
    assert!(taken.is_ok(), "a host's own process holds such a request");
}

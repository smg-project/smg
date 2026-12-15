//! A replica that led before keeps its own rate-limit counters at its
//! next lead, refilled since: none is copied, and none starts full again.

use super::*;

/// Two requests a minute in `enforce`, the controller's whole amount,
/// under the document of `generation`.
fn two_a_minute(generation: u64) -> AppliedSpec {
    let limits = json!([{ "by": "admission", "requests_per_minute": 2, "mode": "enforce" }]);
    served_spec(&limiting(false, generation, 1.0, &limits))
}

/// A replica's store with two ready workers under [`two_a_minute`].
fn replica() -> (Arc<MemoryStore>, Arc<Objects<Members>>) {
    let store = Arc::new(MemoryStore::new());
    let objects = holder(&store);
    for name in ["w0", "w1"] {
        ready(&store, &objects, name, MODEL, Role::Single, WireModes::HTTP);
    }
    store
        .apply(two_a_minute(1))
        .expect("above the unbound start");
    (store, objects)
}

/// Takes the lead under `term`, as the election's take does.
fn leads(store: &MemoryStore, term: u64) {
    store.lead_taken();
    store.set_term(term);
}

/// Whether request `id`, decided at `at`, passes the limit.
fn passes(store: &MemoryStore, objects: &Objects<Members>, id: u8, at: Instant) -> bool {
    let frame = frame_for(MODEL, id, u64::from(id));
    let decision = served(store, objects, frame, GATEWAY, (at, at), None);
    let _unfiled = take_unfiled();
    decision.pick().is_some()
}

/// The replica spends its counter, gives the lead up and takes it again:
/// the counter stays spent, and refills at its rate from the earlier lead.
#[test]
fn a_replica_that_leads_again_keeps_its_spent_counter_refilled_since() {
    let (store, objects) = replica();
    let now = Instant::now();
    leads(&store, 1);
    assert!(passes(&store, &objects, 1, now));
    assert!(passes(&store, &objects, 2, now));
    assert!(
        !passes(&store, &objects, 3, now),
        "the minute's two are spent"
    );

    leads(&store, 3);
    assert!(!passes(&store, &objects, 4, now), "kept, not started full");
    let refilled = now + Duration::from_secs(31);
    assert!(
        passes(&store, &objects, 5, refilled),
        "one request refilled"
    );
    assert!(!passes(&store, &objects, 6, refilled), "and only one");
}

/// Between its leads the replica applies the generation that another
/// leader journaled, with the same limits: its counter carries over.
#[test]
fn a_replica_keeps_its_counter_through_a_generation_it_followed() {
    let (store, objects) = replica();
    let now = Instant::now();
    leads(&store, 1);
    assert!(passes(&store, &objects, 1, now));
    assert!(passes(&store, &objects, 2, now));

    store.apply(two_a_minute(2)).expect("a later generation");
    leads(&store, 3);
    assert!(!passes(&store, &objects, 3, now), "kept through the follow");
}

/// A standby that never led starts its counter full at its first lead,
/// whatever its leader spent.
#[test]
fn a_replica_that_never_led_starts_its_counter_full() {
    let (leader, leaders) = replica();
    let (standby, standbys) = replica();
    let now = Instant::now();
    leads(&leader, 1);
    assert!(passes(&leader, &leaders, 1, now));
    assert!(passes(&leader, &leaders, 2, now));

    leads(&standby, 2);
    assert!(passes(&standby, &standbys, 3, now));
    assert!(passes(&standby, &standbys, 4, now));
    assert!(!passes(&standby, &standbys, 5, now), "one full counter");
}

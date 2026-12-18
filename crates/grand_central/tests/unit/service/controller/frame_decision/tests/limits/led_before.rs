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

/// Takes the lead under `term` through the election's take.
fn leads(store: &MemoryStore, term: u64) {
    assert!(taken(store, term, true), "the log follows no term yet");
}

/// Whether request `id`, decided at `at` under the store's term, passes
/// the limit. A request that does not is the limit's shed for want of
/// requests, or the case fails.
fn passes(store: &MemoryStore, objects: &Objects<Members>, id: u8, at: Instant) -> bool {
    let request =
        Checked::new(frame_for(MODEL, id, u64::from(id))).expect("a frame the record holds");
    let mut taken = taken_at(&request, GATEWAY, (at, at), None);
    taken.term = store.term();
    let (mut frames, own) = (FrameBuffers::default(), Part::default());
    let loads = Arc::new(LoadSnapshot::default());
    let decided =
        store.deciding(|world| decide(store, world, objects, &taken, &mut frames, &loads, &own));
    let (decision, _) = decided.expect("the engine decides");
    let _unfiled = take_unfiled();
    let passed = decision.pick().is_some();
    assert!(
        passed || lacking(&decision) == Some(LimitAmount::Requests),
        "not the limit's shed: {decision:?}"
    );
    passed
}

/// A replica that led under term 1 and spent both requests of its minute
/// at `now`, then gave the lead up.
fn spent_at(now: Instant) -> (Arc<MemoryStore>, Arc<Objects<Members>>) {
    let (store, objects) = replica();
    leads(&store, 1);
    assert!(passes(&store, &objects, 1, now));
    assert!(passes(&store, &objects, 2, now));
    assert!(
        !passes(&store, &objects, 3, now),
        "the minute's two are spent"
    );
    (store, objects)
}

/// The replica takes the lead again at once: the counter stays spent.
#[test]
fn a_replica_that_leads_again_keeps_its_spent_counter() {
    let now = Instant::now();
    let (store, objects) = spent_at(now);
    leads(&store, 3);
    assert!(!passes(&store, &objects, 4, now), "kept, not started full");
}

/// The replica takes the lead again a half minute on: its first decision
/// finds the counter refilled by that time, one request's worth.
#[test]
fn a_replica_that_leads_again_finds_its_counter_refilled_by_the_time_since() {
    let now = Instant::now();
    let (store, objects) = spent_at(now);
    leads(&store, 3);
    let refilled = now + Duration::from_secs(31);
    assert!(
        passes(&store, &objects, 4, refilled),
        "one request refilled"
    );
    assert!(!passes(&store, &objects, 5, refilled), "and only one");
}

/// Between its leads the replica applies the generation that another
/// leader journaled, with the same limits: its counter carries over.
#[test]
fn a_replica_keeps_its_counter_through_a_generation_it_followed() {
    let now = Instant::now();
    let (store, objects) = spent_at(now);
    store.apply(two_a_minute(2)).expect("a later generation");
    leads(&store, 3);
    assert!(!passes(&store, &objects, 4, now), "kept through the follow");
}

/// A standby that never led starts its counter full at its first lead,
/// though it laid its leader's whole cut, the spent counter with it.
#[test]
fn a_replica_that_never_led_starts_its_counter_full() {
    let now = Instant::now();
    let (leader, leaders) = spent_at(now);
    let (standby, standbys) = replica();
    assert!(standbys.restore_from(&standby, leaders.checkpoint(&leader)));
    leads(&standby, 2);
    assert!(passes(&standby, &standbys, 4, now));
    assert!(passes(&standby, &standbys, 5, now));
    assert!(!passes(&standby, &standbys, 6, now), "one full counter");
}

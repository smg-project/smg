use super::*;

fn two_a_minute(generation: u64) -> AppliedSpec {
    let limits = json!([{ "by": "admission", "requests_per_minute": 2, "mode": "enforce" }]);
    served_spec(&limiting(false, generation, 1.0, &limits))
}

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

fn leads(store: &MemoryStore, term: u64) {
    assert!(taken(store, term, true), "the log follows no term yet");
}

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

#[test]
fn a_replica_that_leads_again_keeps_its_spent_counter() {
    let now = Instant::now();
    let (store, objects) = spent_at(now);
    leads(&store, 3);
    assert!(!passes(&store, &objects, 4, now), "kept, not started full");
}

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

#[test]
fn a_replica_keeps_its_counter_through_a_generation_it_followed() {
    let now = Instant::now();
    let (store, objects) = spent_at(now);
    store.apply(two_a_minute(2)).expect("a later generation");
    leads(&store, 3);
    assert!(!passes(&store, &objects, 4, now), "kept through the follow");
}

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

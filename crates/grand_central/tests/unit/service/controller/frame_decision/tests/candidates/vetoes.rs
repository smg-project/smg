//! A decision takes its world before reading the registry list. The gateway's veto follows the
//! worker wherever that list names it, even if the world disagrees about its models.
//! Pass `taken_of_members` the vetoes from the decision's world. Each veto requires a row there,
//! so the removal check cannot hold the vetoed place a second time.
//!
//! In `demands` and `labelled`, the veto on the sole match lasts its full duration.
//! The controller does not read the gateway's breaker. If the breaker lets a request through early,
//! the gateway would use the sole match locally while the controller still sheds the request.

use std::rc::Rc;

use super::{super::taken_of_members, leaving::inside_removal, *};
use crate::{
    service::controller::gateway_places::{Asking, GatewayPlaces, Taken},
    store::{MembershipChange, Registrant, StoreSnapshot},
    worker_host::tests::JournaledReplica,
};

/// One more model, which no worker of the fleet serves at its start.
const ADDED: &str = "model-b";

/// The fleet starts with three singles of `MODEL`.
fn singles() -> (Arc<MemoryStore>, Arc<Objects<Members>>, Vec<WorkerId>) {
    let store = Arc::new(MemoryStore::new());
    let objects = holder(&store);
    let (singles, _) = fleet(&store, &objects);
    store
        .apply(preset("random", 1))
        .expect("above the unbound start");
    (store, objects, singles)
}

/// Collect alternates too, using the supplied world with the list lent at decision time.
fn answered(
    store: &MemoryStore,
    world: &StoreSnapshot,
    objects: &Objects<Members>,
    model: &str,
    now: Instant,
) -> BTreeSet<WorkerId> {
    let mut named = BTreeSet::new();
    for (id, seed) in (1..=48).zip(1..) {
        let request = Checked::new(frame_for(model, id, seed)).expect("a frame the record holds");
        let taken = taken_at(&request, GATEWAY, (now, now), None);
        let (mut frames, own) = (FrameBuffers::default(), Part::default());
        let loads = Arc::new(LoadSnapshot::default());
        let decided = decide(store, world, objects, &taken, &mut frames, &loads, &own);
        let (decision, _) = decided.expect("the engine decides");
        let pick = decision.pick().expect("a pick");
        named.extend(pick.targets.as_slice().iter().map(|target| target.id));
    }
    named
}

#[test]
fn a_decision_in_flight_across_a_gain_holds_the_vetoed_worker_back() {
    let (store, objects, singles) = singles();
    let now = Instant::now();
    let (vetoed, beside) = (singles[0], singles[1]);
    store.gateway_veto(GATEWAY, vetoed, Some(now + Duration::from_secs(60)));
    // Hold the veto in a world that predates both workers gaining the model.
    let held = store.snapshot();
    for worker in [beside, vetoed] {
        let mut facts = objects.read_row(worker).expect("the row").facts;
        facts.models.push(ADDED.to_owned());
        let written = objects.upsert(&store, facts, Registrant::Control);
        assert_eq!(written.expect("the store takes the write").id(), worker);
    }
    let named = answered(&store, &held, &objects, ADDED, now);
    assert_eq!(named, BTreeSet::from([beside]));
}

/// Stop after the store publishes the model change, while the registry still lists the old model.
#[test]
fn a_decision_inside_a_write_that_takes_a_model_off_holds_the_vetoed_worker_back() {
    let (store, objects, singles) = singles();
    let now = Instant::now();
    let vetoed = singles[0];
    store.gateway_veto(GATEWAY, vetoed, Some(now + Duration::from_secs(60)));
    let before = objects.read_row(vetoed).expect("the row");
    let mut facts = before.facts.clone();
    facts.models = vec![ADDED.to_owned()];
    let written = store.upsert_handed(facts, before);
    assert_eq!(written.map(|change| change.id()), Some(vetoed));
    let named = answered(&store, &store.snapshot(), &objects, MODEL, now);
    assert_eq!(named, BTreeSet::from([singles[1], singles[2]]));
}

/// With no models in this row, the registry uses its `model_id` label.
#[test]
fn a_veto_holds_back_a_worker_whose_row_names_no_model() {
    let (store, objects, singles) = singles();
    let now = Instant::now();
    let key = String::from("http://bare:8000");
    let bare = WorkerFacts {
        key: key.clone(),
        engine: key,
        incarnation: 1,
        role: Role::Single,
        dp_size: 1,
        max_running: Some(4),
        labels: [("model_id".to_owned(), MODEL.to_owned())].into(),
        ..WorkerFacts::default()
    };
    let bare = written_ready(&store, &objects, bare);
    let listed = answered(&store, &store.snapshot(), &objects, MODEL, now);
    assert!(listed.contains(&bare), "the registry lists it: {listed:?}");
    store.gateway_veto(GATEWAY, bare, Some(now + Duration::from_secs(60)));
    let named = answered(&store, &store.snapshot(), &objects, MODEL, now);
    assert_eq!(named, BTreeSet::from_iter(singles));
}

/// Here the overload switch updates the registry after a card refresh without writing the store.
#[test]
fn a_veto_holds_back_a_worker_laid_again_under_a_model_its_row_does_not_name() {
    let (store, objects, singles) = singles();
    let now = Instant::now();
    let (vetoed, beside) = (singles[0], singles[1]);
    store.gateway_veto(GATEWAY, vetoed, Some(now + Duration::from_secs(60)));
    let registry = objects.registry();
    let card = openai_protocol::model_card::ModelCard::new;
    for name in ["w0", "w1"] {
        let object = registry.get_id_by_url(&format!("http://{name}:8000"));
        let worker = registry
            .get(&object.expect("its object"))
            .expect("the worker");
        assert!(registry.refresh_models(&worker, vec![card(MODEL), card(ADDED)]));
    }
    let published = store.publications();
    let laid = objects.state_overload_switch(&store, false, &|| true);
    assert!(laid >= 2, "the two objects are laid again: {laid}");
    assert_eq!(store.publications(), published, "no write of the store");
    let named = answered(&store, &store.snapshot(), &objects, ADDED, now);
    assert_eq!(named, BTreeSet::from([beside]));
}

/// Numbers skip held places once in list order. With the first two held, zero reaches the third.
#[test]
fn a_named_ask_inside_the_removal_of_a_vetoed_worker_counts_past_it_once() {
    let replica = Rc::new(JournaledReplica::new());
    let (store, objects) = (&replica.store, &replica.objects);
    // The stock hash ring's view names a target source.
    let spec = preset("consistent_hashing", 1);
    store.apply(spec).expect("above the unbound start");
    let written = |name: &str| {
        let key = format!("http://{name}:8000");
        let facts = WorkerFacts {
            key: key.clone(),
            engine: key.clone(),
            incarnation: 1,
            role: Role::Single,
            wire_modes: WireModes::HTTP,
            models: vec![PAIRED.to_owned()],
            dp_size: 1,
            max_running: Some(4),
            ..WorkerFacts::default()
        };
        let written = objects.upsert(store, facts, Registrant::Control);
        let id = written.expect("the store takes the write").id();
        let row = objects.read_row(id).expect("the row");
        objects.connect_row(store, id, row.revision);
        (key, id)
    };
    let members = ["s0", "s1", "s2"].map(written);
    let generation = objects.registry().model_generation(PAIRED);
    let generation = generation.expect("the model's members");
    let lent = objects.lent(&generation, Role::Single);
    let placed = |url: &str| members.iter().find(|(key, _)| key == url);
    let order = lent.workers.iter().filter_map(|at| placed(at.url()));
    let order: Vec<WorkerId> = order.map(|&(_, id)| id).collect();
    let [leaves, vetoed, free] = order[..] else {
        panic!("the list holds the three: {order:?}");
    };
    let now = Instant::now();
    let until = Some(now + Duration::from_secs(60));
    store.gateway_veto(GATEWAY, leaves, until);
    store.gateway_veto(GATEWAY, vetoed, until);
    let older = store.snapshot();
    assert!(older.lists(leaves), "the world before the removal");
    let reached = inside_removal(&replica, leaves, move |store, objects| {
        let mut frame = frame_for(PAIRED, 1, 7);
        frame.named_worker = Some(0);
        let request = Checked::new(frame).expect("a frame the record holds");
        let taken = taken_at(&request, GATEWAY, (now, now), None);
        let (mut frames, own) = (FrameBuffers::default(), Part::default());
        let loads = Arc::new(LoadSnapshot::default());
        let decided = decide(store, &older, objects, &taken, &mut frames, &loads, &own);
        first(&decided.expect("the engine decides").0)
    });
    assert_eq!(reached, Some(free), "the count passes both held workers");
}

/// The returned ID belongs to the second single of `PAIRED`, which `GATEWAY` vetoes at `now`.
fn a_vetoed_member(now: Instant) -> (Arc<MemoryStore>, Arc<Objects<Members>>, WorkerId) {
    let store = Arc::new(MemoryStore::new());
    let objects = holder(&store);
    let spec = preset("random", 1);
    store.apply(spec).expect("above the unbound start");
    side_member(&store, &objects, "s0", Role::Single, None);
    let key = String::from("http://late:8000");
    let facts = WorkerFacts {
        key: key.clone(),
        engine: key,
        incarnation: 1,
        role: Role::Single,
        wire_modes: WireModes::HTTP,
        models: vec![PAIRED.to_owned()],
        dp_size: 1,
        max_running: Some(4),
        ..WorkerFacts::default()
    };
    let written = objects.upsert(&store, facts, Registrant::Control);
    let late = written.expect("the store takes the write").id();
    let row = objects.read_row(late).expect("the row");
    objects.connect_row(&store, late, row.revision);
    store.gateway_veto(GATEWAY, late, Some(now + Duration::from_secs(60)));
    (store, objects, late)
}

/// Remove the worker after reading the last veto, before checking for departing members.
#[test]
fn a_removal_that_lands_among_a_decisions_reads_states_the_place_once() {
    let now = Instant::now();
    let (store, objects, late) = a_vetoed_member(now);
    let older = store.snapshot();
    assert!(older.lists(late), "the world before the removal");
    let generation = objects.registry().model_generation(PAIRED);
    let generation = generation.expect("the model's members");
    let lent = objects.lent(&generation, Role::Single);
    let front = older.front();
    let records = front.members_of(lent).records(older.spec(), front.clock());
    let reach = objects.reach(&generation, Role::Single);
    let place = records.ids().iter().position(|&id| id == late);
    let place = u32::try_from(place.expect("the list names it")).expect("a place");
    let request = Checked::new(frame_for(PAIRED, 1, 7)).expect("a frame the record holds");
    let asking = Asking::of(GATEWAY, &request);
    let mut vetoes = older
        .gateway_vetoes(GATEWAY)
        .standing_among(records.by_id(), now);
    let mut removal = Some(|| {
        let row = objects.read_row(late).expect("the row stands");
        let removed = objects.remove(&store, late, row.revision);
        assert_eq!(removed, Some(MembershipChange::Removed { id: late }));
    });
    let vetoes = std::iter::from_fn(|| {
        let next = vetoes.next();
        if next.is_none() {
            if let Some(removal) = removal.take() {
                removal();
            }
        }
        next
    });
    let mut places = GatewayPlaces::default();
    let leaving = (&*store, &*older);
    let taken = taken_of_members(&mut places, leaving, (reach, records), asking, vetoes);
    let Taken::Held(held) = taken else {
        panic!("the gateway dials the list: {taken:?}");
    };
    assert_eq!(held.stalled, [place], "the place is stated once");
    assert_eq!(held.held, [place], "and held once");
    assert!(!store.lists(late), "the removal landed");
}

#[cfg(debug_assertions)]
#[test]
#[should_panic(expected = "a veto names a member")]
fn vetoes_of_an_older_world_than_the_holds_fail_its_assert() {
    let now = Instant::now();
    let (store, objects, late) = a_vetoed_member(now);
    let older = store.snapshot();
    let generation = objects.registry().model_generation(PAIRED);
    let generation = generation.expect("the model's members");
    let lent = objects.lent(&generation, Role::Single);
    let front = older.front();
    let records = front.members_of(lent).records(older.spec(), front.clock());
    let reach = objects.reach(&generation, Role::Single);
    let request = Checked::new(frame_for(PAIRED, 1, 7)).expect("a frame the record holds");
    let asking = Asking::of(GATEWAY, &request);
    let row = objects.read_row(late).expect("the row stands");
    let removed = objects.remove(&store, late, row.revision);
    assert_eq!(removed, Some(MembershipChange::Removed { id: late }));
    let newer = store.snapshot();
    let vetoes = older
        .gateway_vetoes(GATEWAY)
        .standing_among(records.by_id(), now);
    let mut places = GatewayPlaces::default();
    let leaving = (&*store, &*newer);
    let taken = taken_of_members(&mut places, leaving, (reach, records), asking, vetoes);
    let Taken::Held(held) = taken else {
        panic!("the gateway dials the list: {taken:?}");
    };
    assert_eq!(held.stalled.len(), 2, "the place is stated twice");
}

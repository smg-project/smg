//! The cases of the asking gateway's vetoes where the worker list and the
//! world disagree on the model a worker serves. A decision takes its world
//! at its door and its list from the registry later, and a veto holds its
//! worker back wherever the list names it.

use super::*;
use crate::store::{Registrant, StoreSnapshot};

/// One more model, which no worker of the fleet serves at its start.
const ADDED: &str = "model-b";

/// A store under a random pick, the holder of its objects, and the fleet's
/// three singles of [`MODEL`].
fn singles() -> (Arc<MemoryStore>, Arc<Objects<Members>>, Vec<WorkerId>) {
    let store = Arc::new(MemoryStore::new());
    let objects = holder(&store);
    let (singles, _) = fleet(&store, &objects);
    store
        .apply(preset("random", 1))
        .expect("above the unbound start");
    (store, objects, singles)
}

/// Every worker that forty-eight seeded requests of [`GATEWAY`] for `model`
/// are answered, an alternate too, each decided over `world` and over the
/// list `objects` lends when it is asked.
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

/// A decision in flight across a write that gives a listed worker one more
/// model took its world ahead of the write and reads the list behind the
/// holder's put. Its gateway's veto holds the worker back all the same.
#[test]
fn a_decision_in_flight_across_a_gain_holds_the_vetoed_worker_back() {
    let (store, objects, singles) = singles();
    let now = Instant::now();
    let (vetoed, beside) = (singles[0], singles[1]);
    store.gateway_veto(GATEWAY, vetoed, Some(now + Duration::from_secs(60)));
    // The world a decision in flight holds: the veto stands in it, and no
    // worker serves the new model.
    let held = store.snapshot();
    for worker in [beside, vetoed] {
        let mut facts = store.get(worker).expect("the row").facts;
        facts.models.push(ADDED.to_owned());
        let written = objects.upsert(&store, facts, Registrant::Control);
        assert_eq!(written.expect("the store takes the write").id(), worker);
    }
    let named = answered(&store, &held, &objects, ADDED, now);
    assert_eq!(named, BTreeSet::from([beside]));
}

/// A write that takes a worker off a model publishes its world ahead of
/// the holder's put. A decision between the two takes the new world and
/// the list that still names the worker under the model, and the veto
/// holds the worker back.
#[test]
fn a_decision_inside_a_write_that_takes_a_model_off_holds_the_vetoed_worker_back() {
    let (store, objects, singles) = singles();
    let now = Instant::now();
    let vetoed = singles[0];
    store.gateway_veto(GATEWAY, vetoed, Some(now + Duration::from_secs(60)));
    // The store's half of the write alone: the registry keeps the object
    // that serves the model until the holder's put.
    let mut facts = store.get(vetoed).expect("the row").facts;
    facts.models = vec![ADDED.to_owned()];
    assert_eq!(store.upsert(facts).id(), vetoed);
    let named = answered(&store, &store.snapshot(), &objects, MODEL, now);
    assert_eq!(named, BTreeSet::from([singles[1], singles[2]]));
}

/// A row that names no model is listed by the registry under the model its
/// label states. A veto on it holds it back from the requests for that
/// model all the same.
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

/// A host lays a worker's object again with no write of the store: here
/// behind the overload switch, once another writer of the registry set one
/// more model on the object. The registry then names the worker under a
/// model its row does not, and a veto holds it back there all the same.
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
    let builds = store.membership_builds();
    let laid = objects.state_overload_switch(&store, false, &|| true);
    assert!(laid >= 2, "the two objects are laid again: {laid}");
    assert_eq!(store.membership_builds(), builds, "no write of the store");
    let named = answered(&store, &store.snapshot(), &objects, ADDED, now);
    assert_eq!(named, BTreeSet::from([beside]));
}

//! A whole read reports standing ids so stages can discard request state even for workers whose
//! entire lifetime the channel dropped.

use std::{
    fmt,
    sync::{
        atomic::{AtomicBool, AtomicUsize, Ordering},
        Arc,
    },
    time::Duration,
};

use parking_lot::Mutex;
use rustc_hash::FxHashMap;
use smg_worker::{
    identity::{basic::Worker, builder::BasicWorkerBuilder},
    model_card::ModelCard,
    registry::{event::WorkerEvent, Generation, WorkerId as ObjectId, WorkerRegistry},
    test_support::{no_health_check, ready_worker},
    worker::WorkerStatus,
};
use tokio::{
    sync::broadcast::{
        self,
        error::{RecvError, TryRecvError},
        Receiver, Sender,
    },
    task::JoinHandle,
    time::sleep,
};

use super::{Follow, Members};
use crate::{
    document::spec::{AppliedSpec, PolicySpec},
    engine::{
        decision_engine::DecisionEngine,
        in_process::{
            lists::PublishedList,
            single::tests::{decided, hearing, keyed_by_block, pool, request, Asks, Heard},
            InProcess,
        },
        prompt_hashes::HashSeeds,
        records::worker_id,
        view::{FixedFacts, WorkerId},
    },
};

#[cfg(debug_assertions)]
mod counts;
pub(in crate::engine::in_process) mod fills;
mod left;

const MODEL: &str = "model-a";

pub(in crate::engine::in_process) struct Listed(Arc<[Arc<dyn Worker>]>);

impl fmt::Debug for Listed {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_tuple("Listed").field(&self.0.len()).finish()
    }
}

impl Generation for Listed {
    fn of(members: Arc<[Arc<dyn Worker>]>) -> Self {
        Self(members)
    }

    fn members(&self) -> &Arc<[Arc<dyn Worker>]> {
        &self.0
    }
}

pub(in crate::engine::in_process) type Registry = WorkerRegistry<Listed>;

type Words = Vec<(&'static str, WorkerId)>;

fn url(at: usize) -> String {
    format!("http://worker-{at}:8000")
}

pub(in crate::engine::in_process) fn id(at: usize) -> WorkerId {
    worker_id(ready_worker(&url(at), MODEL).as_ref())
}

pub(in crate::engine::in_process) fn registry(workers: usize) -> Arc<Registry> {
    let registry = Arc::new(Registry::new());
    for at in 0..workers {
        register(&registry, at);
    }
    registry
}

pub(in crate::engine::in_process) fn register(registry: &Registry, at: usize) {
    let registered = registry.register(ready_worker(&url(at), MODEL));
    registered.expect("a free address");
}

fn object(registry: &Registry, at: usize) -> ObjectId {
    registry.get_id_by_url(&url(at)).expect("a worker there")
}

pub(in crate::engine::in_process) fn remove(registry: &Registry, at: usize) {
    let removed = registry.remove(&object(registry, at));
    removed.expect("the worker was removed");
}

fn replace(registry: &Registry, at: usize) {
    let standing = object(registry, at);
    assert!(registry.replace(&standing, ready_worker(&url(at), MODEL)));
}

fn flood(registry: &Registry, at: usize) {
    let mut witness = registry.subscribe_events();
    let standing = object(registry, at);
    for turn in 0..1_100 {
        let status = if turn % 2 == 0 {
            WorkerStatus::NotReady
        } else {
            WorkerStatus::Ready
        };
        let moved = registry.transition_status(&standing, status);
        assert!(moved.is_some(), "turn {turn}");
    }
    let dropped = matches!(witness.try_recv(), Err(TryRecvError::Lagged(_)));
    assert!(dropped, "the channel dropped its oldest events");
}

pub(in crate::engine::in_process) fn in_id_order(mut words: Words) -> Words {
    words.sort_by_key(|&(word, id)| (id.0, word));
    words
}

/// Drains the recorder, discarding `standing` entries.
pub(in crate::engine::in_process) fn told(heard: &Heard) -> Words {
    told_and_standing(heard).0
}

fn told_and_standing(heard: &Heard) -> (Words, Vec<WorkerId>) {
    let words = std::mem::take(&mut *heard.lock());
    let words = words.into_iter().map(|(word, id, _)| (word, id));
    let (standing, single): (Words, Words) = words.partition(|&(word, _)| word == "standing");
    let standing = standing.into_iter().map(|(_, id)| id).collect();
    (single, sorted(standing))
}

fn sorted(mut ids: Vec<WorkerId>) -> Vec<WorkerId> {
    ids.sort_unstable();
    ids
}

fn held(follow: &Follow) -> Vec<WorkerId> {
    sorted(follow.workers.values().map(|held| held.id).collect())
}

fn drain(engine: &InProcess, follow: &mut Follow) {
    loop {
        let events = follow.events.as_mut().expect("a subscription");
        let word = match events.try_recv() {
            Ok(event) => Ok(event),
            Err(TryRecvError::Lagged(skipped)) => Err(RecvError::Lagged(skipped)),
            Err(TryRecvError::Closed) => Err(RecvError::Closed),
            Err(TryRecvError::Empty) => return,
        };
        if !engine.tells(follow, word) {
            return;
        }
    }
}

fn registered(object: &ObjectId, worker: &Arc<dyn Worker>) -> WorkerEvent {
    WorkerEvent::Registered {
        worker_id: object.clone(),
        worker: Arc::clone(worker),
    }
}

fn removed(object: &ObjectId, worker: &Arc<dyn Worker>) -> WorkerEvent {
    WorkerEvent::Removed {
        worker_id: object.clone(),
        worker: Arc::clone(worker),
    }
}

fn replaced(object: &ObjectId, old: &Arc<dyn Worker>, new: &Arc<dyn Worker>) -> WorkerEvent {
    WorkerEvent::Replaced {
        worker_id: object.clone(),
        old: Arc::clone(old),
        new: Arc::clone(new),
        old_models: Arc::default(),
        new_models: Arc::default(),
    }
}

pub(in crate::engine::in_process) fn handed(
    registry: &Arc<impl Members + 'static>,
) -> Arc<dyn Members> {
    Arc::clone(registry) as Arc<dyn Members>
}

fn started(engine: &InProcess) -> Option<Follow> {
    let mut members = None;
    engine.follow_registry(&mut members);
    members
}

fn following(registry: &Arc<impl Members + 'static>) -> (InProcess, Heard, Follow) {
    let (engine, heard) = hearing(false);
    engine.set_registry(handed(registry));
    let follow = started(&engine).expect("a registry was handed");
    (engine, heard, follow)
}

fn running(engine: &Arc<InProcess>) -> JoinHandle<()> {
    let engine = Arc::clone(engine);
    #[expect(
        clippy::disallowed_methods,
        reason = "the case holds the task's handle and ends the task"
    )]
    tokio::spawn(async move { engine.run().await })
}

/// Lets the task take what stands ready for it: no second passes.
async fn settle() {
    sleep(Duration::from_millis(1)).await;
}

struct Stating {
    registry: Arc<Registry>,
    ids: Mutex<FxHashMap<String, WorkerId>>,
    panics: AtomicBool,
}

impl Stating {
    fn over(registry: &Arc<Registry>) -> Arc<Self> {
        Arc::new(Self {
            registry: Arc::clone(registry),
            ids: Mutex::default(),
            panics: AtomicBool::new(false),
        })
    }

    fn state(&self, at: usize, id: u64) {
        self.ids.lock().insert(url(at), WorkerId(id));
    }
}

impl Members for Stating {
    fn events(&self) -> Receiver<WorkerEvent> {
        assert!(!self.panics.load(Ordering::Relaxed), "the host's own code");
        self.registry.subscribe_events()
    }

    fn standing(&self) -> Vec<(ObjectId, Arc<dyn Worker>)> {
        self.registry.get_all_with_ids()
    }

    fn facts_of(&self, worker: &Arc<dyn Worker>) -> FixedFacts {
        assert!(!self.panics.load(Ordering::Relaxed), "the host's own code");
        FixedFacts {
            id: self.ids.lock().get(worker.url()).copied(),
            ..FixedFacts::default()
        }
    }

    fn id_by_url(&self, url: &str) -> Option<Option<ObjectId>> {
        Members::id_by_url(&*self.registry, url)
    }

    fn worker(&self, id: &ObjectId) -> Option<Option<Arc<dyn Worker>>> {
        Members::worker(&*self.registry, id)
    }
}

#[test]
fn a_registration_and_a_removal_of_the_registry_are_told_to_the_stages() {
    let (unhanded, _) = hearing(false);
    assert!(started(&unhanded).is_none());

    let registry = registry(2);
    let (engine, heard, mut follow) = following(&registry);
    let stand = vec![("joined", id(0)), ("joined", id(1))];
    assert_eq!(in_id_order(told(&heard)), in_id_order(stand));
    // A later hand-over is ignored.
    engine.set_registry(handed(&Arc::new(Registry::new())));

    register(&registry, 2);
    remove(&registry, 0);
    drain(&engine, &mut follow);
    assert_eq!(told(&heard), [("joined", id(2)), ("left", id(0))]);
    assert!(
        !follow.unread,
        "a word of a host that states no id owes no read"
    );

    remove(&registry, 1);
    register(&registry, 1);
    drain(&engine, &mut follow);
    assert_eq!(told(&heard), [("left", id(1)), ("joined", id(1))]);
}

#[test]
fn a_replaced_object_and_a_status_change_tell_the_stages_nothing() {
    let registry = registry(2);
    let (engine, heard, mut follow) = following(&registry);
    let _ = told(&heard);

    replace(&registry, 0);
    let moved = registry.transition_status(&object(&registry, 0), WorkerStatus::NotReady);
    assert!(moved.is_some());
    drain(&engine, &mut follow);
    assert_eq!(told(&heard), []);
    assert_eq!(held(&follow), sorted(vec![id(0), id(1)]));
    assert!(
        !follow.unread,
        "a replacement of a worker whose host states no id owes no read"
    );

    remove(&registry, 0);
    drain(&engine, &mut follow);
    assert_eq!(told(&heard), [("left", id(0))]);
}

#[test]
fn a_replacement_that_takes_a_model_tells_the_stages_the_model_left() {
    let registry = registry(2);
    let (engine, heard, mut follow) = following(&registry);
    let _ = told(&heard);

    let standing = object(&registry, 0);
    assert!(registry.replace(&standing, ready_worker(&url(0), "model-b")));
    drain(&engine, &mut follow);
    assert_eq!(told(&heard), [("left a model", id(0))]);
    assert_eq!(held(&follow), sorted(vec![id(0), id(1)]));
}

#[test]
fn a_replacement_that_takes_two_models_of_three_tells_both_in_one_word() {
    let registry = registry(0);
    let cards = [MODEL, "model-b", "model-c"].map(ModelCard::new).to_vec();
    let built = <BasicWorkerBuilder>::new(url(0)).models(cards);
    let three = Arc::new(built.health_config(no_health_check()).build()) as Arc<dyn Worker>;
    registry.register(three).expect("a free address");
    let (engine, heard, mut follow) = following(&registry);
    let _ = told(&heard);

    let standing = object(&registry, 0);
    assert!(registry.replace(&standing, ready_worker(&url(0), "model-c")));
    drain(&engine, &mut follow);
    let words = std::mem::take(&mut *heard.lock());
    assert_eq!(words, [("left models", id(0), 0b011)]);
}

#[test]
fn a_replacement_that_changes_the_stated_id_is_a_leave_and_a_join() {
    let registry = registry(1);
    let host = Stating::over(&registry);
    host.state(0, 7);
    let (engine, heard, mut follow) = following(&host);
    assert_eq!(told(&heard), [("joined", WorkerId(7))]);

    host.state(0, 8);
    replace(&registry, 0);
    drain(&engine, &mut follow);
    let another_life = [("left", WorkerId(7)), ("joined", WorkerId(8))];
    assert_eq!(told(&heard), another_life);

    replace(&registry, 0);
    drain(&engine, &mut follow);
    assert_eq!(told(&heard), []);

    // The host knows the worker no more by the time its removal is heard.
    host.ids.lock().clear();
    remove(&registry, 0);
    drain(&engine, &mut follow);
    assert_eq!(told(&heard), [("left", WorkerId(8))]);
    assert_eq!(held(&follow), []);
}

#[test]
fn a_replacement_that_changes_the_id_and_the_model_tells_no_model_left() {
    for found in [false, true] {
        let registry = registry(1);
        let host = Stating::over(&registry);
        host.state(0, 7);
        let (engine, heard, mut follow) = following(&host);
        assert_eq!(told(&heard), [("joined", WorkerId(7))]);

        host.state(0, 8);
        let standing = object(&registry, 0);
        assert!(registry.replace(&standing, ready_worker(&url(0), "model-b")));
        if found {
            flood(&registry, 0);
        }
        drain(&engine, &mut follow);
        let another_life = [("left", WorkerId(7)), ("joined", WorkerId(8))];
        assert_eq!(told(&heard), another_life, "found by a read: {found}");
    }
}

#[test]
fn a_follow_that_fell_behind_reads_the_registry_whole() {
    let registry = registry(2);
    let (engine, heard, mut follow) = following(&registry);
    let _ = told(&heard);

    remove(&registry, 0);
    register(&registry, 2);
    flood(&registry, 1);
    follow.unread = true;
    drain(&engine, &mut follow);
    let moved = vec![("left", id(0)), ("joined", id(2))];
    assert_eq!(in_id_order(told(&heard)), in_id_order(moved));
    assert_eq!(held(&follow), sorted(vec![id(1), id(2)]));
    assert!(!follow.unread, "the lag's read is the read owed");
}

#[test]
fn a_removal_heard_behind_a_whole_read_tells_no_leave_of_a_standing_worker() {
    let registry = registry(1);
    let (engine, heard, mut follow) = following(&registry);
    let _ = told(&heard);

    flood(&registry, 0);
    register(&registry, 1);
    remove(&registry, 1);
    register(&registry, 1);
    drain(&engine, &mut follow);
    let read_then_heard = [("joined", id(1)), ("left", id(1)), ("joined", id(1))];
    assert_eq!(told(&heard), read_then_heard);
    assert_eq!(held(&follow), sorted(vec![id(0), id(1)]));
}

#[test]
fn a_whole_read_tells_the_stages_the_ids_that_stand() {
    let registry = registry(2);
    let (engine, heard, mut follow) = following(&registry);
    let (joined, standing) = told_and_standing(&heard);
    assert_eq!(joined.len(), 2);
    assert_eq!(standing, sorted(vec![id(0), id(1)]), "at its start");

    register(&registry, 2);
    remove(&registry, 2);
    flood(&registry, 1);
    drain(&engine, &mut follow);
    let (single, standing) = told_and_standing(&heard);
    assert_eq!(single, [], "the follow never held the worker");
    assert_eq!(standing, sorted(vec![id(0), id(1)]));
}

/// Registering a different worker under a held id clears the prior life with a leave first.
#[test]
fn a_registration_heard_ahead_of_the_removal_it_follows_is_the_ids_next_life() {
    let registry = registry(0);
    let (engine, heard, mut follow) = following(&registry);
    let (first, next) = (ObjectId::new(), ObjectId::new());
    let (earlier, later) = (ready_worker(&url(0), MODEL), ready_worker(&url(0), MODEL));

    assert!(engine.tells(&mut follow, Ok(registered(&first, &earlier))));
    assert_eq!(told(&heard), [("joined", id(0))]);

    assert!(engine.tells(&mut follow, Ok(registered(&next, &later))));
    assert_eq!(told(&heard), [("left", id(0)), ("joined", id(0))]);

    assert!(engine.tells(&mut follow, Ok(removed(&first, &earlier))));
    assert_eq!(told(&heard), [], "the id's next life stands");

    assert!(engine.tells(&mut follow, Ok(removed(&next, &later))));
    assert_eq!(told(&heard), [("left", id(0))]);
    assert_eq!(held(&follow), []);
}

#[test]
fn a_replacement_of_an_object_the_follow_does_not_hold_tells_nothing() {
    let registry = registry(0);
    let host = Stating::over(&registry);
    host.state(0, 7);
    let (engine, heard, mut follow) = following(&host);
    let object = ObjectId::new();
    let worker = || ready_worker(&url(0), MODEL);
    let (earlier, standing, later) = (worker(), worker(), worker());

    assert!(engine.tells(&mut follow, Ok(replaced(&object, &earlier, &later))));
    assert_eq!(told(&heard), []);
    assert_eq!(held(&follow), []);

    assert!(engine.tells(&mut follow, Ok(registered(&object, &standing))));
    assert_eq!(told(&heard), [("joined", WorkerId(7))]);

    host.state(0, 8);
    assert!(engine.tells(&mut follow, Ok(replaced(&object, &earlier, &later))));
    assert_eq!(told(&heard), [], "the worker held stands under its id");
    assert_eq!(held(&follow), [WorkerId(7)]);

    assert!(engine.tells(&mut follow, Ok(replaced(&object, &standing, &later))));
    let rekeyed = [("left", WorkerId(7)), ("joined", WorkerId(8))];
    assert_eq!(told(&heard), rekeyed, "the replacement of the object held");
}

#[test]
fn the_removal_of_a_replacement_the_follow_never_heard_is_the_workers_leave() {
    let registry = registry(0);
    let (engine, heard, mut follow) = following(&registry);
    let object = ObjectId::new();
    let worker = || ready_worker(&url(0), MODEL);
    let (first, second, stranger) = (worker(), worker(), worker());
    let inherited = second.inherit_shared_state_from(first.as_ref());
    assert!(inherited, "a replacement takes its worker's state");

    assert!(engine.tells(&mut follow, Ok(registered(&object, &first))));
    assert_eq!(told(&heard), [("joined", id(0))]);

    assert!(engine.tells(&mut follow, Ok(removed(&object, &stranger))));
    assert_eq!(told(&heard), [], "another life's removal");

    assert!(engine.tells(&mut follow, Ok(removed(&object, &second))));
    assert_eq!(told(&heard), [("left", id(0))]);
    assert_eq!(held(&follow), []);
}

/// The registry can free its id before announcing removal, allowing reuse by a new object.
#[test]
fn a_registry_id_registered_again_ahead_of_its_removal_is_the_workers_next_life() {
    let registry = registry(0);
    let (engine, heard, mut follow) = following(&registry);
    let object = ObjectId::new();
    let (earlier, later) = (ready_worker(&url(0), MODEL), ready_worker(&url(0), MODEL));

    assert!(engine.tells(&mut follow, Ok(registered(&object, &earlier))));
    assert_eq!(told(&heard), [("joined", id(0))]);

    assert!(engine.tells(&mut follow, Ok(registered(&object, &later))));
    assert_eq!(told(&heard), [("left", id(0)), ("joined", id(0))]);
    assert!(engine.tells(&mut follow, Ok(registered(&object, &later))));
    assert_eq!(told(&heard), [], "the object held, said again");

    assert!(engine.tells(&mut follow, Ok(removed(&object, &earlier))));
    assert_eq!(told(&heard), [], "the removal of the earlier life");
    assert_eq!(held(&follow), [id(0)]);

    assert!(engine.tells(&mut follow, Ok(removed(&object, &later))));
    assert_eq!(told(&heard), [("left", id(0))]);
    assert_eq!(held(&follow), []);
}

#[test]
fn a_registration_heard_behind_the_read_that_found_its_worker_tells_nothing() {
    let registry = registry(1);
    let (engine, heard, mut follow) = following(&registry);
    let _ = told(&heard);

    flood(&registry, 0);
    register(&registry, 1);
    drain(&engine, &mut follow);
    assert_eq!(told(&heard), [("joined", id(1))], "told by the read alone");

    remove(&registry, 1);
    drain(&engine, &mut follow);
    assert_eq!(told(&heard), [("left", id(1))]);
    assert_eq!(held(&follow), [id(0)]);
}

#[test]
fn a_replacement_inside_dropped_events_that_keeps_every_model_is_told_nothing_by_the_read() {
    let registry = registry(2);
    let (engine, heard, mut follow) = following(&registry);
    let _ = told(&heard);

    replace(&registry, 0);
    flood(&registry, 1);
    drain(&engine, &mut follow);
    assert_eq!(
        told(&heard),
        [],
        "the worker stands, with what the stages keep"
    );
    assert_eq!(held(&follow), sorted(vec![id(0), id(1)]));

    remove(&registry, 0);
    drain(&engine, &mut follow);
    assert_eq!(told(&heard), [("left", id(0))]);
}

/// An address lookup can skip an intermediate id when both replacements are read together.
#[test]
fn a_replacement_that_changes_the_id_told_owes_a_whole_read() {
    let registry = registry(1);
    let host = Stating::over(&registry);
    host.state(0, 7);
    let (engine, heard, follow) = following(&host);
    let mut members = Some(follow);
    let _ = told(&heard);

    replace(&registry, 0);
    replace(&registry, 0);
    host.state(0, 9);
    drain(&engine, members.as_mut().expect("the follow"));
    let rekeyed = [("left", WorkerId(7)), ("joined", WorkerId(9))];
    assert_eq!(told_and_standing(&heard), (rekeyed.to_vec(), vec![]));

    engine.follow_registry(&mut members);
    assert_eq!(told_and_standing(&heard), (vec![], vec![WorkerId(9)]));

    engine.follow_registry(&mut members);
    assert_eq!(told_and_standing(&heard), (vec![], vec![]));
}

/// An id can revert before either lookup, leaving request state under the intermediate id.
#[test]
fn a_replacement_under_a_stated_id_that_stands_owes_a_whole_read() {
    let registry = registry(1);
    let host = Stating::over(&registry);
    host.state(0, 7);
    let (engine, heard, follow) = following(&host);
    let mut members = Some(follow);
    let _ = told(&heard);

    host.state(0, 8);
    replace(&registry, 0);
    host.state(0, 7);
    replace(&registry, 0);
    drain(&engine, members.as_mut().expect("the follow"));
    assert_eq!(told_and_standing(&heard), (vec![], vec![]));

    engine.follow_registry(&mut members);
    assert_eq!(told_and_standing(&heard), (vec![], vec![WorkerId(7)]));
}

#[test]
fn a_replacement_that_changes_the_id_told_to_one_not_stated_owes_a_whole_read() {
    let registry = registry(1);
    let host = Stating::over(&registry);
    host.state(0, 7);
    let (engine, heard, follow) = following(&host);
    let mut members = Some(follow);
    let _ = told(&heard);

    host.state(0, 8);
    replace(&registry, 0);
    host.ids.lock().remove(&url(0));
    drain(&engine, members.as_mut().expect("the follow"));
    let rekeyed = [("left", WorkerId(7)), ("joined", id(0))];
    assert_eq!(told_and_standing(&heard), (rekeyed.to_vec(), vec![]));

    engine.follow_registry(&mut members);
    assert_eq!(told_and_standing(&heard), (vec![], vec![id(0)]));
}

#[test]
fn a_registration_and_a_removal_under_a_host_that_states_ids_owe_a_whole_read() {
    let registry = registry(1);
    let host = Stating::over(&registry);
    host.state(0, 7);
    let (engine, heard, follow) = following(&host);
    let mut members = Some(follow);
    let _ = told(&heard);

    register(&registry, 1);
    drain(&engine, members.as_mut().expect("the follow"));
    assert_eq!(told_and_standing(&heard), (vec![("joined", id(1))], vec![]));
    engine.follow_registry(&mut members);
    let both = sorted(vec![WorkerId(7), id(1)]);
    assert_eq!(told_and_standing(&heard), (vec![], both));

    remove(&registry, 1);
    drain(&engine, members.as_mut().expect("the follow"));
    assert_eq!(told_and_standing(&heard), (vec![("left", id(1))], vec![]));
    engine.follow_registry(&mut members);
    assert_eq!(told_and_standing(&heard), (vec![], vec![WorkerId(7)]));

    let moved = registry.transition_status(&object(&registry, 0), WorkerStatus::NotReady);
    assert!(moved.is_some());
    drain(&engine, members.as_mut().expect("the follow"));
    assert!(
        !members.as_ref().is_some_and(|follow| follow.unread),
        "a change of status owes no read"
    );
}

#[test]
fn the_word_whose_ask_first_answers_with_an_id_owes_a_whole_read() {
    let registry = registry(0);
    let host = Stating::over(&registry);
    let (engine, heard, mut follow) = following(&host);
    let _ = told(&heard);

    register(&registry, 0);
    drain(&engine, &mut follow);
    assert_eq!(told(&heard), [("joined", id(0))]);
    assert!(!follow.unread, "a host that has stated no id owes no read");

    host.state(1, 9);
    register(&registry, 1);
    drain(&engine, &mut follow);
    assert_eq!(told(&heard), [("joined", WorkerId(9))]);
    assert!(
        follow.unread,
        "the word whose ask first answers with an id owes the read"
    );
}

#[test]
fn a_worker_given_another_id_leaves_the_id_it_shared_standing() {
    let registry = registry(2);
    let host = Stating::over(&registry);
    host.state(0, 7);
    host.state(1, 7);
    let (engine, heard, mut follow) = following(&host);
    let one_id = WorkerId(7);
    let shared = [("joined", one_id), ("left", one_id), ("joined", one_id)];
    assert_eq!(
        told(&heard),
        shared,
        "the second worker is the id's next life"
    );

    host.state(0, 8);
    replace(&registry, 0);
    drain(&engine, &mut follow);
    assert_eq!(told(&heard), [("joined", WorkerId(8))]);

    remove(&registry, 1);
    drain(&engine, &mut follow);
    assert_eq!(told(&heard), [("left", one_id)]);
    assert_eq!(held(&follow), [WorkerId(8)]);
}

#[test]
fn a_join_and_a_leave_of_the_follow_forget_the_ids_sent_prefixes() {
    let mut document = PolicySpec::preset("cache_aware").expect("a built-in preset");
    document.generation = 1;
    let spec = AppliedSpec::validate(&keyed_by_block(document)).expect("the document validates");
    let engine = InProcess::new(spec);
    let registry = registry(0);
    engine.set_registry(handed(&registry));
    let mut follow = started(&engine).expect("a registry was handed");
    let list = pool(8);
    let members = PublishedList::new(Arc::clone(&list));
    let sent = |prompt: u32, seed: u64| {
        let tokens: Vec<u32> = (prompt * 100_000..prompt * 100_000 + 1_024).collect();
        let hashes = engine.prompt_hashes(MODEL, Some(&tokens), None, HashSeeds::PLAIN);
        let mut asked = request();
        asked.facts.seed = seed;
        hashes.write_to(&mut asked.facts);
        let asks = Asks::of(asked, Some(&members));
        let decided = decided(&engine, &asks);
        let pick = decided.decision.pick().expect("a pick");
        pick.targets.first().expect("a target").position
    };
    let places = |seeds: u64| -> Vec<u32> {
        (0..16)
            .map(|prompt| sent(prompt, seeds + u64::from(prompt)))
            .collect()
    };
    let first = places(0);
    assert_eq!(places(100), first, "a prompt stays where it was sent");

    for at in 0..8 {
        register(&registry, at);
    }
    drain(&engine, &mut follow);
    let second = places(200);
    assert_ne!(second, first, "a join starts with no sent prefixes");
    assert_eq!(places(300), second);

    for at in 0..8 {
        remove(&registry, at);
    }
    drain(&engine, &mut follow);
    assert_ne!(places(400), second, "a leave forgets the sent prefixes");
}

#[test]
fn a_whole_read_forgets_the_sent_prefixes_of_an_id_that_stands_no_more() {
    let mut document = PolicySpec::preset("cache_aware").expect("a built-in preset");
    document.generation = 1;
    let spec = AppliedSpec::validate(&keyed_by_block(document)).expect("the document validates");
    let engine = InProcess::new(spec);
    let registry = registry(0);
    engine.set_registry(handed(&registry));
    let mut follow = started(&engine).expect("a registry was handed");
    let list = pool(8);
    let members = PublishedList::new(Arc::clone(&list));
    let sent = |prompt: u32, seed: u64| {
        let tokens: Vec<u32> = (prompt * 100_000..prompt * 100_000 + 1_024).collect();
        let hashes = engine.prompt_hashes(MODEL, Some(&tokens), None, HashSeeds::PLAIN);
        let mut asked = request();
        asked.facts.seed = seed;
        hashes.write_to(&mut asked.facts);
        let asks = Asks::of(asked, Some(&members));
        let decided = decided(&engine, &asks);
        let pick = decided.decision.pick().expect("a pick");
        pick.targets.first().expect("a target").position
    };
    let places = |seeds: u64| -> Vec<u32> {
        (0..16)
            .map(|prompt| sent(prompt, seeds + u64::from(prompt)))
            .collect()
    };
    let first = places(0);
    assert_eq!(places(100), first, "a prompt stays where it was sent");

    engine.heard(Some(&mut follow), Err(RecvError::Lagged(1)));
    let second = places(200);
    assert_ne!(
        second, first,
        "the read forgets a worker that stands no more"
    );

    for at in 0..8 {
        register(&registry, at);
    }
    drain(&engine, &mut follow);
    let third = places(300);
    engine.heard(Some(&mut follow), Err(RecvError::Lagged(1)));
    assert_eq!(places(400), third, "the read keeps a worker that stands");
}

#[test]
fn a_replacement_that_takes_a_model_forgets_the_workers_sent_prefixes() {
    let mut document = PolicySpec::preset("cache_aware").expect("a built-in preset");
    document.generation = 1;
    let spec = AppliedSpec::validate(&keyed_by_block(document)).expect("the document validates");
    let engine = InProcess::new(spec);
    let registry = registry(8);
    engine.set_registry(handed(&registry));
    let mut follow = started(&engine).expect("a registry was handed");
    let list = pool(8);
    let members = PublishedList::new(Arc::clone(&list));
    let sent = |prompt: u32, seed: u64| {
        let tokens: Vec<u32> = (prompt * 100_000..prompt * 100_000 + 1_024).collect();
        let hashes = engine.prompt_hashes(MODEL, Some(&tokens), None, HashSeeds::PLAIN);
        let mut asked = request();
        asked.facts.seed = seed;
        hashes.write_to(&mut asked.facts);
        let asks = Asks::of(asked, Some(&members));
        let decided = decided(&engine, &asks);
        let pick = decided.decision.pick().expect("a pick");
        pick.targets.first().expect("a target").position
    };
    let places = |seeds: u64| -> Vec<u32> {
        (0..16)
            .map(|prompt| sent(prompt, seeds + u64::from(prompt)))
            .collect()
    };
    let first = places(0);
    assert_eq!(places(100), first, "a prompt stays where it was sent");

    for at in 0..8 {
        replace(&registry, at);
    }
    drain(&engine, &mut follow);
    assert_eq!(
        places(150),
        first,
        "a replacement that keeps the model keeps its sent prefixes"
    );

    for at in 0..8 {
        let standing = object(&registry, at);
        assert!(registry.replace(&standing, ready_worker(&url(at), "model-b")));
    }
    drain(&engine, &mut follow);
    assert_ne!(
        places(200),
        first,
        "a worker that left the model keeps no sent prefix of it"
    );

    for at in 0..8 {
        replace(&registry, at);
    }
    drain(&engine, &mut follow);
    let second = places(250);
    for (model, kept) in [(MODEL, true), ("model-b", false)] {
        for at in 0..8 {
            let standing = object(&registry, at);
            assert!(registry.replace(&standing, ready_worker(&url(at), model)));
        }
        flood(&registry, 0);
        drain(&engine, &mut follow);
        assert_eq!(places(300) == second, kept, "found serving {model}");
    }

    let third = places(350);
    for at in 0..8 {
        let standing = object(&registry, at);
        let held = follow.workers.get_mut(&standing);
        held.expect("a worker held").models = None;
        assert!(registry.replace(&standing, ready_worker(&url(at), "model-b")));
    }
    flood(&registry, 0);
    drain(&engine, &mut follow);
    assert_ne!(places(450), third, "found with no models kept");
}

#[tokio::test(start_paused = true)]
async fn a_record_leaves_once_no_worker_states_its_model() {
    let mut document = PolicySpec::preset("cache_aware").expect("a built-in preset");
    document.generation = 1;
    let spec = AppliedSpec::validate(&keyed_by_block(document)).expect("the document validates");
    let engine = Arc::new(InProcess::new(spec));
    let registry = registry(2);
    engine.set_registry(handed(&registry));
    let task = running(&engine);
    settle().await;
    let sent = |list: &PublishedList| {
        for prompt in 0..16u32 {
            let tokens: Vec<u32> = (prompt * 100_000..prompt * 100_000 + 1_024).collect();
            let hashes = engine.prompt_hashes(MODEL, Some(&tokens), None, HashSeeds::PLAIN);
            let mut asked = request();
            asked.facts.seed = u64::from(prompt);
            hashes.write_to(&mut asked.facts);
            let decided = decided(&engine, &Asks::of(asked, Some(list)));
            assert!(decided.decision.pick().is_some());
        }
    };
    let models = || {
        let held = engine.affinity.held();
        let mut models: Vec<Box<str>> = held.into_iter().map(|(model, _)| model).collect();
        models.sort();
        models
    };
    let list = PublishedList::new(pool(2));
    sent(&list);
    drop(list);
    sleep(Duration::from_secs(1)).await;
    assert_eq!(models(), [Box::from(MODEL)], "its workers state the model");

    let renamed: Arc<[Arc<dyn Worker>]> = (0..2)
        .map(|at| {
            let card = ModelCard::new("model-b").with_alias(MODEL);
            let built = <BasicWorkerBuilder>::new(url(at)).models(vec![card]);
            Arc::new(built.health_config(no_health_check()).build()) as Arc<dyn Worker>
        })
        .collect();
    assert!(registry.replace(&object(&registry, 0), Arc::clone(&renamed[0])));
    sleep(Duration::from_secs(1)).await;
    assert_eq!(models(), [Box::from(MODEL)], "one worker states it yet");
    assert!(registry.replace(&object(&registry, 1), Arc::clone(&renamed[1])));
    let list = PublishedList::new(Arc::clone(&renamed));
    sent(&list);
    sleep(Duration::from_secs(1)).await;
    assert_eq!(
        models(),
        [Box::from("model-b")],
        "no list reads the first record"
    );
    task.abort();
}

#[tokio::test(start_paused = true)]
async fn a_record_of_a_model_listed_behind_the_first_stays() {
    const SHARED: &str = "model-s";
    let mut document = PolicySpec::preset("cache_aware").expect("a built-in preset");
    document.generation = 1;
    let spec = AppliedSpec::validate(&keyed_by_block(document)).expect("the document validates");
    let engine = Arc::new(InProcess::new(spec));
    let registry = registry(2);
    engine.set_registry(handed(&registry));
    let task = running(&engine);
    settle().await;
    let shared: Arc<[Arc<dyn Worker>]> = [MODEL, "model-b"]
        .into_iter()
        .enumerate()
        .map(|(at, first)| {
            let cards = vec![ModelCard::new(first), ModelCard::new(SHARED)];
            let built = <BasicWorkerBuilder>::new(url(at)).models(cards);
            Arc::new(built.health_config(no_health_check()).build()) as Arc<dyn Worker>
        })
        .collect();
    for at in 0..2 {
        assert!(registry.replace(&object(&registry, at), Arc::clone(&shared[at])));
    }
    let list = PublishedList::new(Arc::clone(&shared));
    for prompt in 0..16u32 {
        let tokens: Vec<u32> = (prompt * 100_000..prompt * 100_000 + 1_024).collect();
        let hashes = engine.prompt_hashes(SHARED, Some(&tokens), None, HashSeeds::PLAIN);
        let mut asked = request();
        asked.facts.model = SHARED;
        asked.facts.seed = u64::from(prompt);
        hashes.write_to(&mut asked.facts);
        let decided = decided(&engine, &Asks::of(asked, Some(&list)));
        assert!(decided.decision.pick().is_some());
    }
    drop(list);
    register(&registry, 2);
    sleep(Duration::from_secs(1)).await;
    let held = engine.affinity.held();
    let models: Vec<Box<str>> = held.into_iter().map(|(model, _)| model).collect();
    assert_eq!(
        models,
        [Box::from(SHARED)],
        "a worker that stands lists the model"
    );
    task.abort();
}

#[test]
fn the_registry_is_asked_once_of_a_listed_model_no_list_holds() {
    struct Counting {
        registry: Arc<Registry>,
        asks: AtomicUsize,
    }
    impl Members for Counting {
        fn events(&self) -> Receiver<WorkerEvent> {
            self.registry.subscribe_events()
        }

        fn standing(&self) -> Vec<(ObjectId, Arc<dyn Worker>)> {
            self.asks.fetch_add(1, Ordering::Relaxed);
            self.registry.get_all_with_ids()
        }
    }
    const SHARED: &str = "model-s";
    let mut document = PolicySpec::preset("cache_aware").expect("a built-in preset");
    document.generation = 1;
    let spec = AppliedSpec::validate(&keyed_by_block(document)).expect("the document validates");
    let engine = InProcess::new(spec);
    let registry = registry(2);
    let host = Arc::new(Counting {
        registry: Arc::clone(&registry),
        asks: AtomicUsize::new(0),
    });
    engine.set_registry(handed(&host));
    let mut members = started(&engine);
    let firsts = [MODEL, "model-b"];
    let shared: Arc<[Arc<dyn Worker>]> = firsts
        .into_iter()
        .enumerate()
        .map(|(at, first)| {
            let cards = vec![ModelCard::new(first), ModelCard::new(SHARED)];
            let built = <BasicWorkerBuilder>::new(url(at)).models(cards);
            Arc::new(built.health_config(no_health_check()).build()) as Arc<dyn Worker>
        })
        .collect();
    for at in 0..2 {
        assert!(registry.replace(&object(&registry, at), Arc::clone(&shared[at])));
    }
    engine.follow_so_far(&mut members);
    let list = PublishedList::new(Arc::clone(&shared));
    for model in [MODEL, SHARED] {
        for prompt in 0..16u32 {
            let tokens: Vec<u32> = (prompt * 100_000..prompt * 100_000 + 1_024).collect();
            let hashes = engine.prompt_hashes(model, Some(&tokens), None, HashSeeds::PLAIN);
            let mut asked = request();
            asked.facts.model = model;
            asked.facts.seed = u64::from(prompt);
            hashes.write_to(&mut asked.facts);
            let decided = decided(&engine, &Asks::of(asked, Some(&list)));
            assert!(decided.decision.pick().is_some());
        }
    }
    drop(list);
    let records = || engine.affinity.held().len();
    let asked = || host.asks.load(Ordering::Relaxed);
    let before = asked();
    for _ in 0..3 {
        engine.follow_registry(&mut members);
    }
    assert_eq!(
        asked() - before,
        1,
        "the registry is asked once of the records"
    );
    assert_eq!(records(), 2, "standing workers serve both models");
    register(&registry, 2);
    engine.follow_so_far(&mut members);
    for _ in 0..2 {
        engine.follow_registry(&mut members);
    }
    assert_eq!(
        asked() - before,
        2,
        "and once more behind a word of membership"
    );
    assert_eq!(records(), 2, "standing workers still serve both models");
    for (at, first) in firsts.into_iter().enumerate() {
        assert!(registry.refresh_models(&shared[at], vec![ModelCard::new(first)]));
    }
    for _ in 0..2 {
        engine.follow_registry(&mut members);
    }
    assert_eq!(asked() - before, 3, "a card dropped in place is read once");
    assert_eq!(
        records(),
        1,
        "the dropped card's record leaves while the primary model's stays"
    );
}

#[tokio::test(start_paused = true)]
async fn the_engines_task_tells_the_stages_what_the_registry_says() {
    let (engine, heard) = hearing(false);
    let engine = Arc::new(engine);
    let registry = registry(2);
    let task = running(&engine);
    settle().await;
    assert_eq!(told(&heard), [], "no registry is handed yet");

    engine.set_registry(handed(&registry));
    sleep(Duration::from_secs(1)).await;
    let stand = vec![("joined", id(0)), ("joined", id(1))];
    assert_eq!(in_id_order(told(&heard)), in_id_order(stand));

    remove(&registry, 0);
    register(&registry, 2);
    settle().await;
    assert_eq!(told(&heard), [("left", id(0)), ("joined", id(2))]);
    task.abort();
}

#[tokio::test(start_paused = true)]
async fn a_panic_of_the_hosts_code_does_not_end_the_engines_task() {
    let registry = registry(1);
    let host = Stating::over(&registry);
    host.state(0, 7);
    let (engine, heard) = hearing(false);
    let engine = Arc::new(engine);
    host.panics.store(true, Ordering::Relaxed);
    engine.set_registry(handed(&host));
    let task = running(&engine);
    settle().await;
    assert_eq!(told(&heard), [], "the host handed no subscription");
    assert_eq!(engine.upkeep_faults(), 1);
    assert!(!task.is_finished(), "the task goes on");

    host.panics.store(false, Ordering::Relaxed);
    sleep(Duration::from_secs(1)).await;
    assert_eq!(told(&heard), [("joined", WorkerId(7))]);
    assert_eq!(engine.upkeep_faults(), 1);

    host.panics.store(true, Ordering::Relaxed);
    register(&registry, 1);
    settle().await;
    assert_eq!(told(&heard), [], "the host's answer panicked");
    assert_eq!(engine.upkeep_faults(), 2);

    sleep(Duration::from_secs(1)).await;
    assert_eq!(engine.upkeep_faults(), 3);
    assert!(!task.is_finished(), "the task goes on");

    host.panics.store(false, Ordering::Relaxed);
    host.state(1, 8);
    sleep(Duration::from_secs(1)).await;
    assert_eq!(told(&heard), [("joined", WorkerId(8))]);
    assert_eq!(engine.upkeep_faults(), 3);
    assert_eq!(engine.faults(), 0, "no decision panicked");
    task.abort();
}

struct Closing {
    registry: Arc<Registry>,
    sender: Mutex<Option<Sender<WorkerEvent>>>,
    shut: AtomicBool,
    subscriptions: AtomicUsize,
}

impl Closing {
    fn over(registry: &Arc<Registry>) -> Arc<Self> {
        Arc::new(Self {
            registry: Arc::clone(registry),
            sender: Mutex::default(),
            shut: AtomicBool::new(false),
            subscriptions: AtomicUsize::new(0),
        })
    }

    fn close(&self) {
        drop(self.sender.lock().take());
    }

    fn subscriptions(&self) -> usize {
        self.subscriptions.load(Ordering::Relaxed)
    }
}

impl Members for Closing {
    fn events(&self) -> Receiver<WorkerEvent> {
        self.subscriptions.fetch_add(1, Ordering::Relaxed);
        let (sender, events) = broadcast::channel(8);
        if !self.shut.load(Ordering::Relaxed) {
            *self.sender.lock() = Some(sender);
        }
        events
    }

    fn standing(&self) -> Vec<(ObjectId, Arc<dyn Worker>)> {
        self.registry.get_all_with_ids()
    }
}

#[tokio::test(start_paused = true)]
async fn a_closed_channel_is_taken_again_and_no_standing_worker_is_told_twice() {
    let registry = registry(2);
    let host = Closing::over(&registry);
    let (engine, heard) = hearing(false);
    let engine = Arc::new(engine);
    engine.set_registry(handed(&host));
    let task = running(&engine);
    settle().await;
    let stand = vec![("joined", id(0)), ("joined", id(1))];
    assert_eq!(in_id_order(told(&heard)), in_id_order(stand));
    assert_eq!(host.subscriptions(), 1);

    remove(&registry, 0);
    register(&registry, 2);
    host.close();
    settle().await;
    assert_eq!(told(&heard), [], "the close tells nothing");
    assert_eq!(host.subscriptions(), 1, "taken again at an upkeep alone");

    sleep(Duration::from_secs(1)).await;
    let moved = vec![("left", id(0)), ("joined", id(2))];
    assert_eq!(in_id_order(told(&heard)), in_id_order(moved));
    assert_eq!(host.subscriptions(), 2);

    host.shut.store(true, Ordering::Relaxed);
    host.close();
    sleep(Duration::from_secs(3)).await;
    assert_eq!(told(&heard), [], "no standing worker is told again");
    assert_eq!(host.subscriptions(), 5, "one subscription a second");
    assert_eq!(engine.upkeep_faults(), 0, "a close is no fault");
    assert!(!task.is_finished(), "the task goes on");
    task.abort();
}

#[test]
fn a_record_no_standing_worker_serves_leaves_without_a_removal() {
    struct MutableStanding {
        words: Sender<WorkerEvent>,
        standing: Mutex<Vec<(ObjectId, Arc<dyn Worker>)>>,
    }
    impl Members for MutableStanding {
        fn events(&self) -> Receiver<WorkerEvent> {
            self.words.subscribe()
        }

        fn standing(&self) -> Vec<(ObjectId, Arc<dyn Worker>)> {
            self.standing.lock().clone()
        }
    }
    let mut document = PolicySpec::preset("cache_aware").expect("a built-in preset");
    document.generation = 1;
    let spec = AppliedSpec::validate(&keyed_by_block(document)).expect("the document validates");
    let engine = InProcess::new(spec);
    let worker = ready_worker(&url(0), MODEL);
    let weak = Arc::downgrade(&worker);
    let host = Arc::new(MutableStanding {
        words: broadcast::channel(4).0,
        standing: Mutex::new(vec![(ObjectId::new(), worker)]),
    });
    engine.set_registry(handed(&host));
    let mut members = started(&engine);
    let list = PublishedList::new(pool(2));
    for prompt in 0..16u32 {
        let tokens: Vec<u32> = (prompt * 100_000..prompt * 100_000 + 1_024).collect();
        let hashes = engine.prompt_hashes(MODEL, Some(&tokens), None, HashSeeds::PLAIN);
        let mut asked = request();
        asked.facts.seed = u64::from(prompt);
        hashes.write_to(&mut asked.facts);
        let decided = decided(&engine, &Asks::of(asked, Some(&list)));
        assert!(decided.decision.pick().is_some());
    }
    drop(list);
    assert_eq!(engine.affinity.held().len(), 1);

    host.standing.lock().clear();
    assert!(
        weak.upgrade().is_none(),
        "clearing standing releases the worker handle"
    );
    engine.follow_registry(&mut members);
    assert_eq!(
        engine.affinity.held().len(),
        0,
        "record leaves once no standing worker serves its model"
    );
}

#[test]
fn a_load_source_panic_during_read_whole_leaves_membership_untouched() {
    struct PanickingSource {
        registry: Arc<Registry>,
        words: Sender<WorkerEvent>,
        panic_on: Mutex<Option<ObjectId>>,
    }
    impl Members for PanickingSource {
        fn events(&self) -> Receiver<WorkerEvent> {
            self.words.subscribe()
        }

        fn standing(&self) -> Vec<(ObjectId, Arc<dyn Worker>)> {
            self.registry.get_all_with_ids()
        }

        fn load_source(
            &self,
            id: &ObjectId,
            _worker: &Arc<dyn Worker>,
        ) -> Option<Option<Arc<dyn Worker>>> {
            assert!(
                self.panic_on.lock().as_ref() != Some(id),
                "load_source panic during read_whole"
            );
            None
        }
    }

    let reg = registry(2);
    let host = Arc::new(PanickingSource {
        registry: Arc::clone(&reg),
        words: broadcast::channel(4).0,
        panic_on: Mutex::new(None),
    });
    let (engine, heard) = hearing(false);
    engine.set_registry(handed(&host));
    let mut members = started(&engine);
    let _ = told_and_standing(&heard);

    remove(&reg, 0);
    register(&reg, 2);
    register(&reg, 3);
    *host.panic_on.lock() = Some(object(&reg, 2));
    engine.members.owe_read();
    engine.follow_registry(&mut members);

    let follow = members.as_ref().expect("follow");
    assert_eq!(engine.upkeep_faults(), 1);
    assert_eq!(
        told_and_standing(&heard),
        (vec![], vec![]),
        "a load_source panic in read_whole must not emit partial Left or Joined events"
    );
    assert_eq!(
        held(follow),
        sorted(vec![id(0), id(1)]),
        "a load_source panic in read_whole must leave held workers untouched"
    );

    *host.panic_on.lock() = None;
    engine.follow_registry(&mut members);
    let (single, standing) = told_and_standing(&heard);
    assert_eq!(
        in_id_order(single),
        in_id_order(vec![("left", id(0)), ("joined", id(2)), ("joined", id(3))])
    );
    assert_eq!(standing, sorted(vec![id(1), id(2), id(3)]));
    assert_eq!(engine.upkeep_faults(), 1);
}

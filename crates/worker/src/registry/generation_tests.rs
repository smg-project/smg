use std::{
    any::Any,
    cell::{Cell, RefCell},
    fmt,
    sync::{mpsc, Weak},
};

use async_trait::async_trait;

use super::*;
use crate::{
    connection::engine::{EngineConnection, NoConnector},
    health::{circuit_breaker::CircuitState, resilience::ResolvedResilience},
    identity::{
        basic::{ConnectionMode, WorkerMetadata},
        builder::BasicWorkerBuilder,
        error::WorkerResult,
    },
    labels::SHADOW_LABEL,
    runtime::WorkerRuntime,
    test_support::ready_worker,
    worker::{WorkerStatus, WorkerType},
};

type Watched = (Weak<WorkerRegistry<Counted>>, &'static str);

thread_local! {
    static BUILT: Cell<usize> = const { Cell::new(0) };
    static STANDING: Cell<usize> = const { Cell::new(0) };
    static WATCHED: RefCell<Option<Watched>> = const { RefCell::new(None) };
    static FELL_LOCKED: Cell<usize> = const { Cell::new(0) };
    static AFTER_FLEET_SWAP_HOOK: RefCell<Option<Box<dyn FnOnce()>>> =
        const { RefCell::new(None) };
}

pub(super) fn run_after_fleet_swap_hook() {
    if let Some(hook) = AFTER_FLEET_SWAP_HOOK.with(|cell| cell.borrow_mut().take()) {
        hook();
    }
}

#[derive(Debug)]
struct Counted(Arc<[Arc<dyn Worker>]>);

impl Generation for Counted {
    fn of(members: Arc<[Arc<dyn Worker>]>) -> Self {
        BUILT.set(BUILT.get() + 1);
        STANDING.set(STANDING.get() + 1);
        Self(members)
    }

    fn members(&self) -> &Arc<[Arc<dyn Worker>]> {
        &self.0
    }
}

impl Drop for Counted {
    fn drop(&mut self) {
        STANDING.set(STANDING.get() - 1);
        let watched = WATCHED.with_borrow(|watched| {
            let (registry, model) = watched.as_ref()?;
            Some((registry.upgrade()?, *model))
        });
        if let Some((registry, model)) = watched {
            if registry.model_index.try_get(model).is_locked() {
                FELL_LOCKED.set(FELL_LOCKED.get() + 1);
            }
        }
    }
}

fn a_changed_card() -> Vec<ModelCard> {
    vec![ModelCard::new("m").with_context_length(4_096)]
}

#[test]
fn the_first_global_read_after_a_write_builds_nothing() {
    let registry = WorkerRegistry::<Counted>::new();
    let check = |expected| {
        let before = BUILT.get();
        let global = registry.global_generation();
        assert_eq!(global.members().len(), expected);
        assert_eq!(BUILT.get() - before, 0, "built on the first read");
        assert!(Arc::ptr_eq(&global, &registry.generation(UNKNOWN_MODEL_ID)));
    };
    let first = ready_worker("http://a:8000", "m");
    let id = registry.register(Arc::clone(&first)).expect("register");
    check(1);
    assert!(registry.refresh_models(&first, a_changed_card()));
    check(1);
    assert!(registry.replace(&id, ready_worker("http://a:8000", "n")));
    check(1);
    registry.publish_again();
    check(1);
    registry.remove(&id).expect("remove");
    check(0);
}

#[test]
fn a_shadow_worker_is_in_its_set_alone() {
    let registry = WorkerRegistry::<Counted>::new();
    let labelled = |url: &str, set: &str| {
        let worker = BasicWorkerBuilder::<NoConnector>::new(url).models(vec![ModelCard::new("m")]);
        Arc::new(worker.label(SHADOW_LABEL, set).build()) as Arc<dyn Worker>
    };
    let urls = |list: &[Arc<dyn Worker>]| -> Vec<String> {
        list.iter().map(|worker| worker.url().to_owned()).collect()
    };
    let shows = |live: &[&str], sets: &[(&str, &str)]| {
        assert_eq!(urls(&registry.get_by_model("m")), live);
        assert_eq!(registry.global_generation().members().len(), live.len());
        assert_eq!(registry.get_by_type(WorkerType::Regular).len(), live.len());
        let shown = registry.shadow_sets("m").unwrap_or_default();
        let shown = shown.iter();
        let shown: BTreeMap<_, _> = shown
            .map(|(name, set)| (Arc::clone(name), urls(set.members())))
            .collect();
        let sets = sets
            .iter()
            .map(|&(name, url)| (name.into(), vec![url.to_owned()]));
        assert_eq!(shown, sets.collect());
    };
    let (a, b, c) = ("http://a:8000", "http://b:8000", "http://c:8000");
    let joined = registry.register(labelled(b, "new")).expect("register");
    shows(&[], &[("new", b)]);
    registry.register(ready_worker(a, "m")).expect("register");
    let other = registry.register(labelled(c, "flags")).expect("register");
    shows(&[a], &[("flags", c), ("new", b)]);
    assert!(registry.replace(&other, labelled(c, "")));
    shows(&[a], &[("new", b)]);
    assert!(registry.replace(&other, ready_worker(c, "m")));
    shows(&[a, c], &[("new", b)]);
    assert!(registry.replace(&other, labelled(c, "new2")));
    registry.remove(&joined).expect("remove");
    shows(&[a], &[("new2", c)]);
    let moved = registry.get(&other).expect("registered");
    assert!(registry.refresh_models(&moved, vec![ModelCard::new("n")]));
    shows(&[a], &[]);
    assert_eq!(registry.shadow_sets("n").expect("sets").len(), 1);
}

#[test]
fn a_batch_publishes_one_fleet_before_releasing_its_events() {
    let registry = WorkerRegistry::<Counted>::new();
    let mut events = registry.subscribe_events();
    let before = BUILT.get();
    let (first, second) = registry.batch_membership(2, || {
        let first = registry
            .register(ready_worker("http://a:8000", "m"))
            .expect("register first");
        let second = registry
            .register(ready_worker("http://b:8000", "n"))
            .expect("register second");
        assert!(events.is_empty());
        assert!(registry.global_generation().members().is_empty());
        (first, second)
    });
    assert_eq!(BUILT.get() - before, 3, "two models and one fleet");
    assert_eq!(registry.global_generation().members().len(), 2);
    for id in [&first, &second] {
        assert!(matches!(
            events.try_recv(),
            Ok(WorkerEvent::Registered { worker_id, .. }) if &worker_id == id
        ));
    }
    let third = registry.batch_membership(2, || {
        let third = registry
            .register(ready_worker("http://c:8000", "m"))
            .expect("register third");
        registry.remove(&first).expect("remove first");
        assert!(events.is_empty());
        third
    });
    assert!(matches!(
        events.try_recv(),
        Ok(WorkerEvent::Registered { worker_id, .. }) if worker_id == third
    ));
    assert!(matches!(
        events.try_recv(),
        Ok(WorkerEvent::Removed { worker_id, .. }) if worker_id == first
    ));
    assert_eq!(registry.global_generation().members().len(), 2);
    assert!(events.is_empty());
}

#[test]
fn inside_a_batch_only_a_replacement_publishes_at_once() {
    use crate::test_support::{worker_with_model_aliases, Members};

    type Write = fn(&WorkerRegistry<Members>, &WorkerId);
    let cases: [(&str, Write, bool); 4] = [
        (
            "a worker entering",
            |registry, _| {
                let plain = ready_worker("http://b:8000", "m");
                registry.register(plain).expect("registered");
            },
            false,
        ),
        (
            "a worker entering with a new alias",
            |registry, _| {
                let aliased = worker_with_model_aliases(
                    "http://b:8000",
                    "m",
                    &["alias"],
                    WorkerType::Regular,
                );
                registry.register(aliased).expect("registered");
            },
            false,
        ),
        (
            "a worker leaving",
            |registry, id| {
                registry.remove(id).expect("removed");
            },
            false,
        ),
        (
            "a worker replaced in another role",
            |registry, id| {
                let decode =
                    worker_with_model_aliases("http://a:8000", "m", &[], WorkerType::Decode);
                assert!(registry.replace(id, decode));
            },
            true,
        ),
    ];
    let mut wrong = Vec::new();
    for (case, write, at_once) in cases {
        let registry = WorkerRegistry::<Members>::new();
        let id = registry
            .register(ready_worker("http://a:8000", "m"))
            .expect("standing");
        let shown = || {
            let fleet = registry.global_generation();
            let live = registry.get_all();
            fleet.members().len() == live.len()
                && live
                    .iter()
                    .all(|worker| fleet.members().iter().any(|m| Arc::ptr_eq(m, worker)))
        };
        let (inside, alias_ahead) = registry.batch_membership(2, || {
            write(&registry, &id);
            let shows = shown();
            (
                shows,
                !shows && registry.resolve_model_alias("alias").is_some(),
            )
        });
        if inside != at_once || alias_ahead || !shown() {
            wrong.push(case);
        }
    }
    assert!(wrong.is_empty(), "{wrong:?}");
}

#[test]
fn each_model_count_is_the_models_of_the_state_it_counts() {
    use std::thread;

    use crate::test_support::Members;

    type Write = fn(&WorkerRegistry<Members>, &[WorkerId]);
    type Counts = (usize, usize, bool);
    type Case = (&'static str, Write, [Counts; 2]);
    let cases: [Case; 8] = [
        (
            "a model's last worker leaving",
            |registry, ids| {
                registry.remove(&ids[2]).expect("removed");
            },
            [(2, 1, false), (1, 1, false)],
        ),
        (
            "another worker of a model the fleet shows",
            |registry, _| {
                let replica = ready_worker("http://d:8000", "m");
                registry.register(replica).expect("registered");
            },
            [(2, 2, false), (2, 2, false)],
        ),
        (
            "a model emptied and served again",
            |registry, ids| {
                registry.remove(&ids[2]).expect("removed");
                let again = ready_worker("http://d:8000", "n");
                registry.register(again).expect("registered");
            },
            [(2, 2, false), (2, 2, false)],
        ),
        (
            "another writer emptying a model the batch left",
            |registry, ids| {
                let a = registry.get(&ids[0]).expect("a");
                thread::scope(|threads| {
                    threads.spawn(|| {
                        let update = registry.global_routing_update.lock();
                        registry.workers.remove(&ids[0]);
                        registry.membership_changed(update, false);
                    });
                });
                registry.remove(&ids[1]).expect("removed");
                thread::scope(|threads| {
                    threads.spawn(|| registry.remove_worker_from_model_index("m", &a));
                });
            },
            [(2, 1, false), (1, 1, false)],
        ),
        (
            "a new model's first worker entering",
            |registry, _| {
                let new = ready_worker("http://d:8000", "o");
                registry.register(new).expect("registered");
            },
            [(3, 3, false), (3, 3, false)],
        ),
        (
            "a worker that edits the body beside workers that edit none",
            |registry, _| {
                let rank = crate::test_support::BasicWorkerBuilder::new("http://d:8000")
                    .dp_config(0, 2)
                    .model(ModelCard::new("m"))
                    .health_config(crate::test_support::no_health_check())
                    .build();
                rank.set_status(WorkerStatus::Ready);
                registry.register(Arc::new(rank)).expect("registered");
            },
            [(2, 2, true), (2, 2, false)],
        ),
        (
            "a worker whose refreshed cards left out its model leaving",
            |registry, ids| {
                let c = registry.get(&ids[2]).expect("c");
                registry.refresh_models(&c, vec![ModelCard::new("m")]);
                registry.remove(&ids[2]).expect("removed");
            },
            [(2, 1, false), (1, 1, false)],
        ),
        (
            "an untagged worker whose refreshed cards name a model",
            |registry, _| {
                let untagged = ready_worker("http://d:8000", UNKNOWN_MODEL_ID);
                registry
                    .register(Arc::clone(&untagged))
                    .expect("registered");
                registry.refresh_models(&untagged, vec![ModelCard::new("m")]);
            },
            [(3, 3, false), (3, 3, false)],
        ),
    ];
    let mut wrong = Vec::new();
    for (case, write, expected) in cases {
        let registry = WorkerRegistry::<Members>::new();
        let ids: Vec<WorkerId> = [
            ("http://a:8000", "m"),
            ("http://b:8000", "m"),
            ("http://c:8000", "n"),
        ]
        .into_iter()
        .map(|(url, model)| {
            registry
                .register(ready_worker(url, model))
                .expect("standing")
        })
        .collect();
        let counts = || {
            (
                registry.model_count(),
                registry.indexed_model_count(),
                registry.fleet_and_held_back_body_edit().1,
            )
        };
        let inside = registry.batch_membership(2, || {
            write(&registry, &ids);
            counts()
        });
        let found = [inside, counts()];
        if found != expected {
            wrong.push((case, found));
        }
    }
    assert!(wrong.is_empty(), "{wrong:?}");
}

#[test]
fn a_refresh_writes_the_cards_under_the_publication_lock() {
    use crate::test_support::Members;

    let registry = Box::leak(Box::new(WorkerRegistry::<Members>::new()));
    let watched = Arc::new(WritesCards {
        inner: ready_worker("http://a:8000", "m"),
        registry: Some(registry),
        written_under_lock: parking_lot::Mutex::new(None),
        on_models: parking_lot::Mutex::new(None),
    });
    let worker = Arc::clone(&watched) as Arc<dyn Worker>;
    registry.register(Arc::clone(&worker)).expect("registered");

    assert!(registry.refresh_models(&worker, vec![ModelCard::new("n")]));
    assert_eq!(*watched.written_under_lock.lock(), Some(true));
    assert_eq!(registry.model_count(), 2, "primary `m` and the card `n`");
}

#[test]
fn a_wrapper_names_a_model_by_the_cards_it_shows() {
    let wrapper = WritesCards {
        inner: ready_worker("http://a:8000", "m"),
        registry: None,
        written_under_lock: parking_lot::Mutex::new(None),
        on_models: parking_lot::Mutex::new(None),
    };
    wrapper.set_models(vec![ModelCard::new("n").with_alias("second")]);
    assert_eq!(wrapper.canonical_model_id("second").as_deref(), Some("n"));
    assert_eq!(wrapper.canonical_model_id("m"), None);
}

#[test]
fn a_fleet_read_beside_its_flag_keeps_a_body_edit_published_between_them() {
    use std::{sync::mpsc, thread, time::Duration};

    use crate::test_support::Members;

    let registry = WorkerRegistry::<Members>::new();
    registry
        .register(ready_worker("http://a:8000", "m"))
        .expect("standing");
    let rank = crate::test_support::BasicWorkerBuilder::new("http://b:8000")
        .dp_config(0, 2)
        .model(ModelCard::new("m"))
        .health_config(crate::test_support::no_health_check())
        .build();
    rank.set_status(WorkerStatus::Ready);
    let (reached, at_pause) = mpsc::channel();
    let (resume, paused) = mpsc::channel();

    let (fleet, held_back) = thread::scope(|scope| {
        let read = registry.batch_membership(2, || {
            registry.register(Arc::new(rank)).expect("registered");
            registry.transition_test_hooks.lock().between_fleet_reads = Some((reached, paused));
            let read = scope.spawn(|| registry.fleet_and_held_back_body_edit());
            at_pause
                .recv_timeout(Duration::from_secs(10))
                .expect("the read pauses between its two reads");
            assert!(
                registry.transition_test_hooks.try_lock().is_some(),
                "between_fleet_reads pause must drop transition_test_hooks before waiting"
            );
            read
        });
        resume.send(()).expect("the read waits");
        read.join().expect("the read ends")
    });
    assert!(held_back || fleet.members().len() == 2);
}

struct WritesCards {
    inner: Arc<dyn Worker>,
    registry: Option<&'static WorkerRegistry<crate::test_support::Members>>,
    written_under_lock: parking_lot::Mutex<Option<bool>>,
    on_models: parking_lot::Mutex<Option<mpsc::Sender<()>>>,
}

impl fmt::Debug for WritesCards {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Debug::fmt(&self.inner, f)
    }
}

#[async_trait]
impl Worker for WritesCards {
    fn as_any(&self) -> &dyn Any {
        self
    }

    fn url(&self) -> &str {
        self.inner.url()
    }

    fn api_key(&self) -> Option<&String> {
        self.inner.api_key()
    }

    fn worker_type(&self) -> &WorkerType {
        self.inner.worker_type()
    }

    fn connection_mode(&self) -> &ConnectionMode {
        self.inner.connection_mode()
    }

    fn status(&self) -> WorkerStatus {
        self.inner.status()
    }

    fn set_status(&self, status: WorkerStatus) {
        self.inner.set_status(status);
    }

    fn runtime_state(&self) -> Option<Arc<WorkerRuntime>> {
        self.inner.runtime_state()
    }

    fn load(&self) -> usize {
        self.inner.load()
    }

    fn increment_load(&self) {
        self.inner.increment_load();
    }

    fn decrement_load(&self) {
        self.inner.decrement_load();
    }

    fn routing_key_load(&self) -> usize {
        self.inner.routing_key_load()
    }

    fn routing_key_inflight(&self, routing_key: &str) -> usize {
        self.inner.routing_key_inflight(routing_key)
    }

    fn increment_routing_key_load(&self, routing_key: &str) {
        self.inner.increment_routing_key_load(routing_key);
    }

    fn decrement_routing_key_load(&self, routing_key: &str) {
        self.inner.decrement_routing_key_load(routing_key);
    }

    fn processed_requests(&self) -> usize {
        self.inner.processed_requests()
    }

    fn increment_processed(&self) {
        self.inner.increment_processed();
    }

    fn metadata(&self) -> &WorkerMetadata {
        self.inner.metadata()
    }

    fn circuit_breaker_state(&self) -> CircuitState {
        self.inner.circuit_breaker_state()
    }

    fn circuit_breaker_can_execute(&self) -> bool {
        self.inner.circuit_breaker_can_execute()
    }

    fn record_circuit_breaker_outcome(&self, success: bool) {
        self.inner.record_circuit_breaker_outcome(success);
    }

    fn resilience(&self) -> &ResolvedResilience {
        self.inner.resilience()
    }

    fn http_client(&self) -> Arc<reqwest::Client> {
        self.inner.http_client()
    }

    fn http_client_handle_if_initialized(&self) -> Option<Arc<reqwest::Client>> {
        self.inner.http_client_handle_if_initialized()
    }

    async fn check_health_async(&self) -> WorkerResult<()> {
        self.inner.check_health_async().await
    }

    async fn engine_connection(&self) -> WorkerResult<Option<Arc<dyn EngineConnection>>> {
        self.inner.engine_connection().await
    }

    fn models(&self) -> Vec<ModelCard> {
        if let Some(tx) = self.on_models.lock().take() {
            let _ = tx.send(());
        }
        self.inner.models()
    }

    fn any_model(&self, pred: &mut dyn FnMut(&ModelCard) -> bool) -> bool {
        self.inner.any_model(pred)
    }

    fn set_models(&self, models: Vec<ModelCard>) {
        if let Some(registry) = self.registry {
            *self.written_under_lock.lock() = Some(registry.global_routing_update.is_locked());
        }
        self.inner.set_models(models);
    }
}

#[test]
fn a_batch_publishes_completed_writes_even_on_early_return() {
    let registry = WorkerRegistry::<Counted>::new();
    let mut events = registry.subscribe_events();
    let result = registry.batch_membership(2, || {
        for _ in 0..2 {
            registry.register(ready_worker("http://a:8000", "m"))?;
        }
        Some(())
    });
    assert_eq!(result, None);
    assert_eq!(registry.global_generation().members().len(), 1);
    assert!(matches!(
        events.try_recv(),
        Ok(WorkerEvent::Registered { .. })
    ));
    registry
        .register(ready_worker("http://b:8000", "n"))
        .expect("next registration");
    assert_eq!(registry.global_generation().members().len(), 2);
}

#[test]
fn a_batch_publishes_its_new_aliases_with_one_fleet() {
    use crate::test_support::{worker_with_model_aliases, Members};

    let registry = WorkerRegistry::<Members>::new();
    let models = ["m", "n", "o"];
    let alias = |model: &str| format!("{model}-alias");
    let before = registry.fleet_builds();
    registry.batch_membership(models.len(), || {
        for model in models {
            let (url, name) = (format!("http://{model}:8000"), alias(model));
            let worker =
                worker_with_model_aliases(&url, model, &[name.as_str()], WorkerType::Regular);
            registry.register(worker).expect("registered");
        }
    });
    assert_eq!(registry.fleet_builds() - before, 1);
    for model in models {
        assert_eq!(
            registry.resolve_model_alias(&alias(model)).as_deref(),
            Some(model)
        );
    }
}

#[test]
fn a_held_alias_whose_worker_left_in_the_batch_never_resolves() {
    use crate::test_support::{worker_with_model_aliases, Members};

    let registry = WorkerRegistry::<Members>::new();
    registry
        .register(ready_worker("http://a:8000", "m"))
        .expect("plain");
    registry.batch_membership(2, || {
        let aliased =
            worker_with_model_aliases("http://b:8000", "m", &["alias"], WorkerType::Regular);
        let id = registry.register(aliased).expect("aliased");
        registry.remove(&id).expect("removed");
    });
    assert_eq!(registry.resolve_model_alias("alias"), None);
}

#[test]
fn a_writer_outside_a_batch_publishes_every_preceding_change() {
    use std::thread;

    use crate::test_support::Members;

    let registry = WorkerRegistry::<Members>::new();
    let mut events = registry.subscribe_events();
    registry.batch_membership(2, || {
        let first = registry
            .register(ready_worker("http://a:8000", "m"))
            .expect("first");
        thread::scope(|threads| {
            threads.spawn(|| {
                registry
                    .transition_status(&first, WorkerStatus::NotReady)
                    .expect("change status");
                assert_eq!(registry.global_generation().members().len(), 1);
                registry.remove(&first).expect("remove first");
                assert!(registry.global_generation().members().is_empty());
            });
        });
        assert!(matches!(
            events.try_recv(),
            Ok(WorkerEvent::Registered { .. })
        ));
        assert!(matches!(
            events.try_recv(),
            Ok(WorkerEvent::StatusChanged { .. })
        ));
        assert!(matches!(events.try_recv(), Ok(WorkerEvent::Removed { .. })));
        registry
            .register(ready_worker("http://b:8000", "m"))
            .expect("second");
    });
    assert_eq!(
        registry.global_generation().members()[0].url(),
        "http://b:8000"
    );
}

#[test]
fn every_publish_builds_one_value() {
    let start = BUILT.get();
    let built = || BUILT.get() - start;
    let registry = WorkerRegistry::<Counted>::new();
    assert_eq!(built(), 1, "the empty generation, with the registry");

    let first = ready_worker("http://a:8000", "m");
    let first_id = registry.register(Arc::clone(&first)).unwrap();
    assert_eq!(built(), 3, "the model and the global generation");
    let second_id = registry
        .register(ready_worker("http://b:8000", "m"))
        .unwrap();
    assert_eq!(built(), 5, "a member joins");

    registry.global_generation();
    assert_eq!(built(), 5, "the global generation is already built");
    registry.global_generation();
    assert_eq!(built(), 5, "later reads also reuse it");

    assert!(registry.refresh_models(&first, a_changed_card()));
    assert_eq!(built(), 7, "a refresh that changes a card");
    assert!(registry.replace(&first_id, ready_worker("http://a:8000", "m")));
    assert_eq!(built(), 9, "a property rebuild");

    registry.remove(&second_id).unwrap();
    assert_eq!(built(), 11, "a member leaves");
    registry.remove(&first_id).unwrap();
    assert_eq!(built(), 13, "the last member leaves");
}

#[test]
fn a_generation_has_one_value_built_from_its_members() {
    let registry = WorkerRegistry::<Counted>::new();
    registry
        .register(ready_worker("http://a:8000", "m"))
        .unwrap();

    let taken = registry.model_generation("m").unwrap();
    assert!(Arc::ptr_eq(&taken, &registry.generation("m")));
    assert!(
        Arc::ptr_eq(taken.members(), &registry.get_by_model("m")),
        "the members it answers are the index's own"
    );

    registry
        .register(ready_worker("http://b:8000", "m"))
        .unwrap();
    let next = registry.generation("m");
    assert!(!Arc::ptr_eq(&taken, &next), "a change ends the generation");
    assert_eq!(
        taken.members().len(),
        1,
        "the value taken keeps its members"
    );
    assert_eq!(next.members().len(), 2);
}

#[test]
fn a_replaced_value_falls_once_its_write_let_the_index_go() {
    let (standing, fell_locked) = (STANDING.get(), FELL_LOCKED.get());
    let registry = Arc::new(WorkerRegistry::<Counted>::new());
    WATCHED.set(Some((Arc::downgrade(&registry), "m")));

    let first = ready_worker("http://a:8000", "m");
    let first_id = registry.register(Arc::clone(&first)).unwrap();
    let second_id = registry
        .register(ready_worker("http://b:8000", "m"))
        .unwrap();
    assert_eq!(
        STANDING.get() - standing,
        3,
        "the empty, model and global generations"
    );
    assert!(registry.refresh_models(&first, a_changed_card()));
    registry.remove(&second_id).unwrap();
    assert_eq!(STANDING.get() - standing, 3);
    registry.remove(&first_id).unwrap();
    assert_eq!(
        STANDING.get() - standing,
        2,
        "the model's went with its entry"
    );

    assert_eq!(
        FELL_LOCKED.get() - fell_locked,
        0,
        "none fell under the guard"
    );
    WATCHED.set(None);
}

#[test]
fn the_model_less_generation_carries_a_value_like_any_other() {
    let start = BUILT.get();
    let registry = WorkerRegistry::<Counted>::new();
    let unknown = registry.generation("no-such-model");
    assert!(unknown.members().is_empty());
    assert!(Arc::ptr_eq(&unknown, &registry.generation("another")));
    assert_eq!(
        BUILT.get() - start,
        1,
        "one empty generation, the registry's"
    );

    registry
        .register(ready_worker("http://a:8000", "m"))
        .unwrap();
    registry
        .register(ready_worker("http://b:8000", "n"))
        .unwrap();
    let global = registry.generation(UNKNOWN_MODEL_ID);
    assert_eq!(global.members().len(), 2, "every registered worker");
    assert!(Arc::ptr_eq(&global, &registry.global_generation()));

    registry
        .register(ready_worker("http://c:8000", "m"))
        .unwrap();
    let next = registry.global_generation();
    assert!(
        !Arc::ptr_eq(&global, &next),
        "a change ends it like any other"
    );
    assert_eq!(next.members().len(), 3);
}

#[test]
fn publishing_all_models_again_builds_one_global_value_over_the_same_list() {
    let registry = WorkerRegistry::<Counted>::new();
    for model in ["m", "n", "o"] {
        registry
            .register(ready_worker(&format!("http://{model}:8000"), model))
            .expect("registered");
    }
    let old = registry.global_generation();
    let before = BUILT.get();
    registry.publish_again();
    assert_eq!(BUILT.get() - before, 4, "three models and one global value");
    let new = registry.global_generation();
    assert!(!Arc::ptr_eq(&old, &new));
    assert!(Arc::ptr_eq(old.members(), new.members()));
}

#[test]
fn a_superseded_model_less_value_falls_at_the_next_membership_change() {
    let registry = WorkerRegistry::<Counted>::new();
    registry
        .register(ready_worker("http://a:8000", "m"))
        .expect("first");
    let previous = Arc::downgrade(&registry.global_generation());
    assert!(previous.upgrade().is_some());
    registry
        .register(ready_worker("http://b:8000", "m"))
        .expect("second");
    assert!(previous.upgrade().is_none());
}

#[test]
fn alias_self_hosted_promotion_waits_for_batch_publication() {
    use crate::test_support::Members;

    let registry = WorkerRegistry::<Members>::new();
    let ext: Arc<dyn Worker> = Arc::new(
        crate::test_support::BasicWorkerBuilder::new("https://api.example.com")
            .runtime_type(RuntimeType::External)
            .model(ModelCard::new("m").with_alias("x"))
            .build(),
    );
    let ext_id = registry.register(ext).expect("external");
    assert_eq!(registry.resolve_model_alias("x").as_deref(), Some("m"));
    assert_eq!(registry.resolve_self_hosted_model_alias("x"), None);

    let kept_local: Arc<dyn Worker> = Arc::new(
        crate::test_support::BasicWorkerBuilder::new("http://local-2:8000")
            .model(ModelCard::new("m").with_alias("x"))
            .build(),
    );
    let kept_id = registry.batch_membership(3, || {
        let transient: Arc<dyn Worker> = Arc::new(
            crate::test_support::BasicWorkerBuilder::new("http://local-1:8000")
                .model(ModelCard::new("m").with_alias("x"))
                .build(),
        );
        let transient_id = registry.register(transient).expect("transient");
        let kept_id = registry.register(Arc::clone(&kept_local)).expect("kept");
        registry.remove(&transient_id).expect("remove transient");
        assert_eq!(registry.resolve_self_hosted_model_alias("x"), None);
        kept_id
    });
    assert_eq!(
        registry.resolve_self_hosted_model_alias("x").as_deref(),
        Some("m")
    );

    assert!(registry.refresh_models(&kept_local, vec![ModelCard::new("m")]));
    assert_eq!(
        registry.resolve_self_hosted_model_alias("x").as_deref(),
        Some("m")
    );

    registry.remove(&kept_id).expect("remove kept");
    assert_eq!(registry.resolve_model_alias("x").as_deref(), Some("m"));
    assert_eq!(registry.resolve_self_hosted_model_alias("x"), None);

    registry.remove(&ext_id).expect("remove external");
    assert_eq!(registry.resolve_model_alias("x"), None);
}

#[test]
fn stale_deferred_promotion_does_not_outrank_first_surviving_claimant_in_batch() {
    use crate::test_support::Members;

    let registry = WorkerRegistry::<Members>::new();
    let ext_a: Arc<dyn Worker> = Arc::new(
        crate::test_support::BasicWorkerBuilder::new("https://ext-a.example.com")
            .runtime_type(RuntimeType::External)
            .model(ModelCard::new("A").with_alias("x"))
            .build(),
    );
    let ext_a_id = registry.register(ext_a).expect("ext A");

    registry.batch_membership(6, || {
        let local_a1: Arc<dyn Worker> = Arc::new(
            crate::test_support::BasicWorkerBuilder::new("http://local-a1:8000")
                .model(ModelCard::new("A").with_alias("x"))
                .build(),
        );
        let local_a1_id = registry.register(local_a1).expect("local A1");
        registry.remove(&ext_a_id).expect("remove ext A");
        registry.remove(&local_a1_id).expect("remove local A1");

        let local_b: Arc<dyn Worker> = Arc::new(
            crate::test_support::BasicWorkerBuilder::new("http://local-b:8000")
                .model(ModelCard::new("B").with_alias("x"))
                .build(),
        );
        let local_a2: Arc<dyn Worker> = Arc::new(
            crate::test_support::BasicWorkerBuilder::new("http://local-a2:8000")
                .model(ModelCard::new("A").with_alias("x"))
                .build(),
        );
        registry.register(local_b).expect("local B");
        registry.register(local_a2).expect("local A2");
    });

    assert_eq!(registry.resolve_model_alias("x").as_deref(), Some("B"));
    assert_eq!(
        registry.resolve_self_hosted_model_alias("x").as_deref(),
        Some("B")
    );
}

#[test]
fn stale_deferred_promotion_does_not_outrank_first_surviving_claimant_in_atomic_batch() {
    use crate::test_support::Members;

    let registry = WorkerRegistry::<Members>::new();
    let ext_a: Arc<dyn Worker> = Arc::new(
        crate::test_support::BasicWorkerBuilder::new("https://ext-a.example.com")
            .runtime_type(RuntimeType::External)
            .model(ModelCard::new("A").with_alias("x"))
            .build(),
    );
    let ext_a_id = registry.register(ext_a).expect("ext A");

    registry.batch_membership_atomic(6, || {
        let local_a1: Arc<dyn Worker> = Arc::new(
            crate::test_support::BasicWorkerBuilder::new("http://local-a1:8000")
                .model(ModelCard::new("A").with_alias("x"))
                .build(),
        );
        let local_a1_id = registry.register(local_a1).expect("local A1");
        registry.remove(&ext_a_id).expect("remove ext A");
        registry.remove(&local_a1_id).expect("remove local A1");

        let local_b: Arc<dyn Worker> = Arc::new(
            crate::test_support::BasicWorkerBuilder::new("http://local-b:8000")
                .model(ModelCard::new("B").with_alias("x"))
                .build(),
        );
        let local_a2: Arc<dyn Worker> = Arc::new(
            crate::test_support::BasicWorkerBuilder::new("http://local-a2:8000")
                .model(ModelCard::new("A").with_alias("x"))
                .build(),
        );
        registry.register(local_b).expect("local B");
        registry.register(local_a2).expect("local A2");
    });

    assert_eq!(registry.resolve_model_alias("x").as_deref(), Some("B"));
    assert_eq!(
        registry.resolve_self_hosted_model_alias("x").as_deref(),
        Some("B")
    );

    let registry2 = WorkerRegistry::<Members>::new();
    let a1: Arc<dyn Worker> = Arc::new(
        crate::test_support::BasicWorkerBuilder::new("http://a1:8000")
            .model(ModelCard::new("A").with_alias("y"))
            .build(),
    );
    let b1: Arc<dyn Worker> = Arc::new(
        crate::test_support::BasicWorkerBuilder::new("http://b1:8000")
            .model(ModelCard::new("B").with_alias("y"))
            .build(),
    );
    let a1_id = registry2.register(a1).expect("a1");
    registry2.register(b1).expect("b1");
    assert_eq!(registry2.resolve_model_alias("y").as_deref(), Some("A"));

    registry2.batch_membership_atomic(2, || {
        registry2.remove(&a1_id).expect("remove a1");
        let a2: Arc<dyn Worker> = Arc::new(
            crate::test_support::BasicWorkerBuilder::new("http://a2:8000")
                .model(ModelCard::new("A").with_alias("y"))
                .build(),
        );
        registry2.register(a2).expect("register a2");
    });

    assert_eq!(registry2.resolve_model_alias("y").as_deref(), Some("B"));
    assert_eq!(
        registry2.resolve_self_hosted_model_alias("y").as_deref(),
        Some("B")
    );
}

#[test]
fn cross_model_handoff_in_batch_waits_for_fleet_publication() {
    use crate::test_support::Members;

    let registry = WorkerRegistry::<Members>::new();
    let ext_a: Arc<dyn Worker> = Arc::new(
        crate::test_support::BasicWorkerBuilder::new("https://ext-a.example.com")
            .runtime_type(RuntimeType::External)
            .model(ModelCard::new("A").with_alias("x"))
            .build(),
    );
    let ext_a_id = registry.register(ext_a).expect("ext A");

    let local_b_id = registry.batch_membership(2, || {
        let local_b: Arc<dyn Worker> = Arc::new(
            crate::test_support::BasicWorkerBuilder::new("http://local-b:8000")
                .model(ModelCard::new("B").with_alias("x"))
                .build(),
        );
        let local_b_id = registry.register(local_b).expect("local B");
        registry.remove(&ext_a_id).expect("remove ext A");
        assert_eq!(registry.resolve_self_hosted_model_alias("x"), None);
        assert_eq!(registry.resolve_model_alias("x").as_deref(), Some("B"));
        assert!(registry.fleet_and_held_back_body_edit().1);
        local_b_id
    });

    assert_eq!(registry.resolve_model_alias("x").as_deref(), Some("B"));
    assert_eq!(
        registry.resolve_self_hosted_model_alias("x").as_deref(),
        Some("B")
    );

    let local_c: Arc<dyn Worker> = Arc::new(
        crate::test_support::BasicWorkerBuilder::new("http://local-c:8000")
            .model(ModelCard::new("C").with_alias("x"))
            .build(),
    );
    let local_d: Arc<dyn Worker> = Arc::new(
        crate::test_support::BasicWorkerBuilder::new("http://local-d:8000")
            .model(ModelCard::new("D").with_alias("x"))
            .build(),
    );
    let local_c_id = registry.register(local_c).expect("local C");
    registry.register(local_d).expect("local D");
    registry.batch_membership(2, || {
        registry.remove(&local_b_id).expect("remove local B");
        registry.remove(&local_c_id).expect("remove local C");
        assert_eq!(registry.resolve_model_alias("x").as_deref(), Some("D"));
        assert_eq!(registry.resolve_self_hosted_model_alias("x"), None);
    });
    assert_eq!(
        registry.resolve_self_hosted_model_alias("x").as_deref(),
        Some("D")
    );
}

#[test]
fn racing_stale_lock_and_mesh_reimport_do_not_double_count_alias_claims() {
    use std::{thread, time::Duration};

    use crate::test_support::Members;

    let registry = WorkerRegistry::<Members>::new();
    // Keep an unaliased `m` peer registered so post-removal alias lookups
    // verify alias cleanup rather than `m` leaving `model_index`.
    let plain_peer: Arc<dyn Worker> = Arc::new(
        crate::test_support::BasicWorkerBuilder::new("http://plain-m-peer:8000")
            .model(ModelCard::new("m"))
            .build(),
    );
    registry.register(plain_peer).expect("plain peer");

    let url = "http://race-reimport:8000";
    let initial: Arc<dyn Worker> = Arc::new(
        crate::test_support::BasicWorkerBuilder::new(url)
            .model(ModelCard::new("m").with_alias("x"))
            .build(),
    );
    let worker_id = registry.register(initial).expect("initial");
    let stale_lock = registry
        .worker_mutation_locks
        .get(&worker_id)
        .expect("mutation lock")
        .clone();
    registry.remove(&worker_id).expect("remove initial");

    registry
        .url_to_id
        .insert(url.to_string(), worker_id.clone());
    registry
        .worker_mutation_locks
        .insert(worker_id.clone(), Arc::clone(&stale_lock));
    let hold_stale = stale_lock.lock();

    let (models_tx, models_rx) = mpsc::channel();
    let local_worker: Arc<dyn Worker> = Arc::new(WritesCards {
        inner: Arc::new(
            crate::test_support::BasicWorkerBuilder::new(url)
                .model(ModelCard::new("m").with_alias("x"))
                .build(),
        ),
        registry: None,
        written_under_lock: parking_lot::Mutex::new(None),
        on_models: parking_lot::Mutex::new(Some(models_tx.clone())),
    });
    let mesh_worker: Arc<dyn Worker> = Arc::new(WritesCards {
        inner: Arc::new(
            crate::test_support::BasicWorkerBuilder::new(url)
                .model(ModelCard::new("m").with_alias("x"))
                .build(),
        ),
        registry: None,
        written_under_lock: parking_lot::Mutex::new(None),
        on_models: parking_lot::Mutex::new(Some(models_tx)),
    });

    let (local_res, mesh_res) = thread::scope(|scope| {
        let local_handle =
            scope.spawn(|| registry.register_inner(local_worker, WorkerOrigin::Local, true));
        while Arc::strong_count(&stale_lock) < 3 {
            thread::yield_now();
        }
        registry.worker_mutation_locks.remove(&worker_id);

        let hold_update = registry.global_routing_update.lock();
        drop(hold_stale);
        let mesh_handle =
            scope.spawn(|| registry.register_inner(mesh_worker, WorkerOrigin::Mesh, true));

        for _ in 0..2 {
            models_rx
                .recv_timeout(Duration::from_secs(10))
                .expect("both registrants reach the publication lock");
        }
        drop(hold_update);

        (
            local_handle.join().expect("local registrant"),
            mesh_handle.join().expect("mesh registrant"),
        )
    });

    match (&local_res, &mesh_res) {
        (Some(id), None) => {
            assert_eq!(id, &worker_id);
            assert_eq!(registry.origin_of(&worker_id), Some(WorkerOrigin::Local));
        }
        (None, Some(id)) => {
            assert_eq!(id, &worker_id);
            assert_eq!(registry.origin_of(&worker_id), Some(WorkerOrigin::Mesh));
        }
        other => panic!("expected exactly one registration to succeed, got {other:?}"),
    }

    assert!(registry.remove(&worker_id).is_some());
    assert_eq!(registry.get_by_model("m").len(), 1);
    assert_eq!(registry.resolve_model_alias("x"), None);
    assert_eq!(registry.resolve_self_hosted_model_alias("x"), None);
}

#[test]
fn competing_registration_during_batch_cannot_steal_deferred_alias() {
    use std::thread;

    use crate::test_support::Members;

    let registry = WorkerRegistry::<Members>::new();
    registry.batch_membership(2, || {
        let local_b: Arc<dyn Worker> = Arc::new(
            crate::test_support::BasicWorkerBuilder::new("http://local-b:8000")
                .model(ModelCard::new("B").with_alias("x"))
                .build(),
        );
        registry.register(local_b).expect("local B");
        thread::scope(|scope| {
            scope.spawn(|| {
                let local_c: Arc<dyn Worker> = Arc::new(
                    crate::test_support::BasicWorkerBuilder::new("http://local-c:8000")
                        .model(ModelCard::new("C").with_alias("x"))
                        .build(),
                );
                registry.register(local_c).expect("local C");
            });
        });
    });

    assert_eq!(registry.resolve_model_alias("x").as_deref(), Some("B"));
    assert_eq!(
        registry.resolve_self_hosted_model_alias("x").as_deref(),
        Some("B")
    );

    let ext_a: Arc<dyn Worker> = Arc::new(
        crate::test_support::BasicWorkerBuilder::new("https://ext-a2.example.com")
            .runtime_type(RuntimeType::External)
            .model(ModelCard::new("A2").with_alias("y"))
            .build(),
    );
    let local_b2: Arc<dyn Worker> = Arc::new(
        crate::test_support::BasicWorkerBuilder::new("http://local-b2:8000")
            .model(ModelCard::new("B2").with_alias("y"))
            .build(),
    );
    let ext_a_id = registry.register(ext_a).expect("ext A2");
    registry.register(local_b2).expect("local B2");
    registry.batch_membership(2, || {
        registry.remove(&ext_a_id).expect("remove ext A2");
        thread::scope(|scope| {
            scope.spawn(|| {
                let local_c2: Arc<dyn Worker> = Arc::new(
                    crate::test_support::BasicWorkerBuilder::new("http://local-c2:8000")
                        .model(ModelCard::new("C2").with_alias("y"))
                        .build(),
                );
                registry.register(local_c2).expect("local C2");
            });
        });
    });

    assert_eq!(registry.resolve_model_alias("y").as_deref(), Some("B2"));
    assert_eq!(
        registry.resolve_self_hosted_model_alias("y").as_deref(),
        Some("B2")
    );
}

#[test]
fn replacing_pending_claimant_in_batch_preserves_claim_order() {
    use crate::test_support::Members;

    let registry = WorkerRegistry::<Members>::new();
    registry.batch_membership(3, || {
        let local_a: Arc<dyn Worker> = Arc::new(
            crate::test_support::BasicWorkerBuilder::new("http://local-a:8000")
                .model(ModelCard::new("A").with_alias("x"))
                .build(),
        );
        let ext_b: Arc<dyn Worker> = Arc::new(
            crate::test_support::BasicWorkerBuilder::new("https://ext-b.example.com")
                .runtime_type(RuntimeType::External)
                .model(ModelCard::new("B").with_alias("x"))
                .build(),
        );
        let local_a_id = registry.register(local_a).expect("local A");
        registry.register(ext_b).expect("ext B");

        let local_a_next: Arc<dyn Worker> = Arc::new(
            crate::test_support::BasicWorkerBuilder::new("http://local-a:8000")
                .model(ModelCard::new("A").with_alias("x"))
                .build(),
        );
        assert!(registry.replace(&local_a_id, local_a_next));
    });

    assert_eq!(registry.resolve_model_alias("x").as_deref(), Some("A"));
    assert_eq!(
        registry.resolve_self_hosted_model_alias("x").as_deref(),
        Some("A")
    );
}

#[test]
fn held_aliases_wait_until_after_fleet_swap_during_publish() {
    use std::{thread, time::Duration};

    thread_local! {
        static PAUSE_BUILD: RefCell<Option<(mpsc::Sender<()>, mpsc::Receiver<()>)>> =
            const { RefCell::new(None) };
    }

    #[derive(Debug)]
    struct PausingMembers(Arc<[Arc<dyn Worker>]>);

    impl Generation for PausingMembers {
        fn of(members: Arc<[Arc<dyn Worker>]>) -> Self {
            if let Some((reached, resume)) = PAUSE_BUILD.with_borrow_mut(Option::take) {
                let _ = reached.send(());
                let _ = resume.recv_timeout(Duration::from_secs(10));
            }
            Self(members)
        }

        fn members(&self) -> &Arc<[Arc<dyn Worker>]> {
            &self.0
        }
    }

    let registry = WorkerRegistry::<PausingMembers>::new();
    let ext_a: Arc<dyn Worker> = Arc::new(
        crate::test_support::BasicWorkerBuilder::new("https://ext-a.example.com")
            .runtime_type(RuntimeType::External)
            .model(ModelCard::new("A").with_alias("x"))
            .build(),
    );
    let ext_a_id = registry.register(ext_a).expect("ext A");

    let (reached_tx, reached_rx) = mpsc::channel();
    let (resume_tx, resume_rx) = mpsc::channel();

    let registry_ref = &registry;
    let during_swap = thread::scope(|scope| {
        let observer = scope.spawn(move || {
            reached_rx
                .recv_timeout(Duration::from_secs(10))
                .expect("publish_global enters G::of before swapping fleet");
            let fleet_urls: Vec<String> = registry_ref
                .global_generation()
                .members()
                .iter()
                .map(|w| w.url().to_owned())
                .collect();
            let observed = (
                fleet_urls,
                registry_ref.fleet_and_held_back_body_edit().1,
                registry_ref.resolve_model_alias("x"),
                registry_ref.resolve_self_hosted_model_alias("x"),
                registry_ref.resolve_model_alias("y"),
                registry_ref.resolve_self_hosted_model_alias("y"),
            );
            resume_tx.send(()).expect("resume publish_global");
            observed
        });

        registry.batch_membership(2, || {
            let local_b: Arc<dyn Worker> = Arc::new(
                crate::test_support::BasicWorkerBuilder::new("http://local-b:8000")
                    .model(ModelCard::new("B").with_alias("x").with_alias("y"))
                    .build(),
            );
            registry.register(local_b).expect("local B");
            registry.remove(&ext_a_id).expect("remove ext A");
            // Arm only for the batch-end `publish_global` build, after the
            // per-model index writes have finished their own `G::of` calls.
            PAUSE_BUILD.set(Some((reached_tx, resume_rx)));
        });

        observer.join().expect("observer finished")
    });

    assert_eq!(during_swap.0, vec!["https://ext-a.example.com"]);
    assert!(during_swap.1);
    assert_eq!(during_swap.2.as_deref(), Some("B"));
    assert_eq!(during_swap.3, None);
    assert_eq!(during_swap.4, None);
    assert_eq!(during_swap.5, None);

    let after_fleet = registry.global_generation();
    let after_urls: Vec<&str> = after_fleet.members().iter().map(|w| w.url()).collect();
    assert_eq!(after_urls, vec!["http://local-b:8000"]);
    assert!(!registry.fleet_and_held_back_body_edit().1);
    assert_eq!(registry.resolve_model_alias("x").as_deref(), Some("B"));
    assert_eq!(
        registry.resolve_self_hosted_model_alias("x").as_deref(),
        Some("B")
    );
    assert_eq!(registry.resolve_model_alias("y").as_deref(), Some("B"));
    assert_eq!(
        registry.resolve_self_hosted_model_alias("y").as_deref(),
        Some("B")
    );
}

#[test]
fn canonical_generation_ignores_model_aliases() {
    let registry = WorkerRegistry::<Counted>::new();
    let worker = crate::test_support::BasicWorkerBuilder::new("http://backup:8000")
        .worker_type(WorkerType::Regular)
        .model(ModelCard::new("backup").with_alias("prod"))
        .build();
    worker.set_status(WorkerStatus::Ready);
    registry.register(Arc::new(worker)).expect("registered");

    assert!(registry.model_generation("prod").is_some());
    assert!(registry.canonical_model_generation("prod").is_none());
    assert!(registry.canonical_generation("prod").members().is_empty());
    assert!(registry.get_canonical_by_model("prod").is_empty());
    assert!(!registry.contains_canonical_model("prod"));

    assert!(registry.canonical_model_generation("backup").is_some());
    assert_eq!(registry.canonical_generation("backup").members().len(), 1);
    assert_eq!(registry.get_canonical_by_model("backup").len(), 1);
    assert!(registry.contains_canonical_model("backup"));
}

#[test]
fn publish_again_uses_generation_again_while_membership_and_card_refreshes_use_of() {
    thread_local! {
        static OF: Cell<usize> = const { Cell::new(0) };
        static AGAIN: Cell<usize> = const { Cell::new(0) };
    }

    #[derive(Debug)]
    struct Split {
        members: Arc<[Arc<dyn Worker>]>,
        shared: Arc<()>,
    }

    impl Generation for Split {
        fn of(members: Arc<[Arc<dyn Worker>]>) -> Self {
            OF.set(OF.get() + 1);
            Self {
                members,
                shared: Arc::new(()),
            }
        }

        fn again(&self) -> Self {
            AGAIN.set(AGAIN.get() + 1);
            Self {
                members: Arc::clone(&self.members),
                shared: Arc::clone(&self.shared),
            }
        }

        fn members(&self) -> &Arc<[Arc<dyn Worker>]> {
            &self.members
        }
    }

    let (of0, again0) = (OF.get(), AGAIN.get());
    let registry = WorkerRegistry::<Split>::new();
    let first = ready_worker("http://a:8000", "m");
    let first_id = registry.register(Arc::clone(&first)).expect("first");
    registry
        .register(ready_worker("http://b:8000", "n"))
        .expect("second");
    assert_eq!(AGAIN.get() - again0, 0, "registration uses of");

    let m1 = registry.model_generation("m").expect("model m");
    let n1 = registry.model_generation("n").expect("model n");
    let g1 = registry.global_generation();
    let of_before = OF.get();
    registry.publish_again();
    assert_eq!(OF.get() - of_before, 0, "publish_again does not call of");
    assert_eq!(
        AGAIN.get() - again0,
        3,
        "two models and unchanged global use again"
    );
    let m2 = registry.model_generation("m").expect("model m");
    let n2 = registry.model_generation("n").expect("model n");
    let g2 = registry.global_generation();
    assert!(!Arc::ptr_eq(&m1, &m2) && Arc::ptr_eq(&m1.shared, &m2.shared));
    assert!(!Arc::ptr_eq(&n1, &n2) && Arc::ptr_eq(&n1.shared, &n2.shared));
    assert!(!Arc::ptr_eq(&g1, &g2) && Arc::ptr_eq(&g1.shared, &g2.shared));

    let (of_before, again_before) = (OF.get(), AGAIN.get());
    assert!(registry.refresh_models(&first, a_changed_card()));
    assert_eq!(
        AGAIN.get() - again_before,
        0,
        "refresh_models never uses again"
    );
    assert_eq!(OF.get() - of_before, 2, "model and global rebuilt via of");
    let m3 = registry.model_generation("m").expect("model m");
    let g3 = registry.global_generation();
    assert!(!Arc::ptr_eq(&m2.shared, &m3.shared));
    assert!(!Arc::ptr_eq(&g2.shared, &g3.shared));

    registry.batch_membership(2, || {
        registry.remove(&first_id).expect("remove first");
        let (of_before, again_before) = (OF.get(), AGAIN.get());
        registry.publish_again();
        assert_eq!(
            AGAIN.get() - again_before,
            1,
            "remaining model n uses again"
        );
        assert_eq!(
            OF.get() - of_before,
            1,
            "changed global builds fresh via of"
        );
        let g4 = registry.global_generation();
        assert_eq!(g4.members().len(), 1);
        assert!(!Arc::ptr_eq(&g3.shared, &g4.shared));
    });
    assert!(OF.get() > of0);
}

#[test]
fn publish_again_during_refresh_models_updates_model_count_before_multi_model_fleet() {
    use std::{sync::mpsc, thread, time::Duration};

    let registry = WorkerRegistry::<RoutingSnapshot>::new();
    let worker = ready_worker("http://a:8000", "m");
    registry.register(Arc::clone(&worker)).expect("registered");
    let before_fleet = registry.global_generation();
    assert!(!before_fleet.several_models());
    assert_eq!(registry.model_count(), 1);

    let (reached, at_pause) = mpsc::channel();
    let (resume, paused) = mpsc::channel();
    registry.transition_test_hooks.lock().after_card_write = Some((reached, paused));

    thread::scope(|scope| {
        let refresh = scope.spawn(|| {
            registry.refresh_models(&worker, vec![ModelCard::new("m"), ModelCard::new("n")])
        });
        at_pause
            .recv_timeout(Duration::from_secs(10))
            .expect("refresh pauses after writing cards");
        assert!(
            registry.transition_test_hooks.try_lock().is_some(),
            "after_card_write pause must drop transition_test_hooks before waiting"
        );

        registry.publish_again();
        let mid_fleet = registry.global_generation();
        assert!(mid_fleet.several_models(), "republish saw the new cards");
        assert!(
            Arc::ptr_eq(before_fleet.members(), mid_fleet.members()),
            "card refresh republishes over the same member slice"
        );
        assert_eq!(
            registry.model_count(),
            2,
            "multi-model fleet must not publish while model_count() still reports 1"
        );

        resume.send(()).expect("refresh waits");
        assert!(refresh.join().expect("refresh ends"));
    });

    assert!(registry.global_generation().several_models());
    assert_eq!(registry.model_count(), 2);

    #[derive(Debug)]
    struct Shared {
        members: Arc<[Arc<dyn Worker>]>,
        shared: Arc<()>,
    }

    thread_local! {
        static OBSERVED_BEFORE_SWAP: Cell<Option<(usize, usize)>> = const { Cell::new(None) };
        static OBSERVED_REGISTRY: RefCell<Option<Arc<WorkerRegistry<Shared>>>> =
            const { RefCell::new(None) };
    }

    impl Generation for Shared {
        fn of(members: Arc<[Arc<dyn Worker>]>) -> Self {
            OBSERVED_REGISTRY.with(|slot| {
                if let Some(reg) = slot.borrow().as_ref() {
                    let count = reg.model_count();
                    let snapshot_ptr = Arc::as_ptr(&reg.global_generation()) as usize;
                    OBSERVED_BEFORE_SWAP.with(|c| c.set(Some((count, snapshot_ptr))));
                }
            });
            Self {
                members,
                shared: Arc::new(()),
            }
        }

        fn again(&self) -> Self {
            Self {
                members: Arc::clone(&self.members),
                shared: Arc::clone(&self.shared),
            }
        }

        fn members(&self) -> &Arc<[Arc<dyn Worker>]> {
            &self.members
        }
    }

    let (reached, at_pause) = mpsc::channel();
    let (resume, paused) = mpsc::channel();
    let split = Arc::new(WorkerRegistry::<Shared>::new());
    let w2 = ready_worker("http://b:8000", "m");
    split.register(Arc::clone(&w2)).expect("registered");
    let before = split.global_generation();
    split.transition_test_hooks.lock().after_card_write = Some((reached, paused));
    thread::scope(|scope| {
        let refresh = scope
            .spawn(|| split.refresh_models(&w2, vec![ModelCard::new("m"), ModelCard::new("n")]));
        at_pause
            .recv_timeout(Duration::from_secs(10))
            .expect("refresh pauses after writing cards");
        OBSERVED_BEFORE_SWAP.with(|c| c.set(None));
        OBSERVED_REGISTRY.with(|slot| *slot.borrow_mut() = Some(Arc::clone(&split)));
        split.publish_again();
        OBSERVED_REGISTRY.with(|slot| *slot.borrow_mut() = None);
        assert_eq!(
            OBSERVED_BEFORE_SWAP.with(|c| c.get()),
            Some((2, Arc::as_ptr(&before) as usize)),
            "model_count() must rise before swapping the multi-model global snapshot"
        );
        let mid = split.global_generation();
        assert!(
            !Arc::ptr_eq(&before.shared, &mid.shared),
            "pending card refresh uses Generation::of on global snapshot"
        );
        assert_eq!(split.model_count(), 2);

        split.publish_again();
        let after = split.global_generation();
        assert!(
            Arc::ptr_eq(&mid.shared, &after.shared),
            "subsequent publish_again returns to Generation::again"
        );

        resume.send(()).expect("refresh waits");
        assert!(refresh.join().expect("refresh ends"));
    });
    assert_eq!(split.model_count(), 2);
}

#[derive(Debug)]
struct FleetWithAliases {
    members: Arc<[Arc<dyn Worker>]>,
    aliases: Vec<PublishedModelAlias>,
}

impl Generation for FleetWithAliases {
    fn of(members: Arc<[Arc<dyn Worker>]>) -> Self {
        Self {
            members,
            aliases: Vec::new(),
        }
    }

    fn of_fleet(
        members: &Arc<[Arc<dyn Worker>]>,
        aliases: impl FnOnce() -> Vec<PublishedModelAlias>,
    ) -> Option<Self> {
        Some(Self {
            members: Arc::clone(members),
            aliases: aliases(),
        })
    }

    fn members(&self) -> &Arc<[Arc<dyn Worker>]> {
        &self.members
    }
}

#[test]
fn fleet_publication_carries_alias_self_hosted_ownership_and_respects_batches() {
    let registry = WorkerRegistry::<FleetWithAliases>::new();
    let anchor_id = registry
        .register(ready_worker("http://anchor:8000", "other"))
        .expect("anchor");
    let ext: Arc<dyn Worker> = Arc::new(
        crate::test_support::BasicWorkerBuilder::new("https://api.example.com")
            .runtime_type(RuntimeType::External)
            .model(ModelCard::new("m").with_alias("x"))
            .build(),
    );
    let ext_id = registry.register(ext).expect("external");
    assert_eq!(
        registry.global_generation().aliases,
        vec![PublishedModelAlias {
            alias: "x".to_string(),
            canonical_id: Arc::from("m"),
            self_hosted: false,
        }]
    );

    let kept_local: Arc<dyn Worker> = Arc::new(
        crate::test_support::BasicWorkerBuilder::new("http://local-2:8000")
            .model(ModelCard::new("m").with_alias("x"))
            .build(),
    );
    let builds_before = registry.fleet_builds();
    let kept_id = registry.batch_membership(3, || {
        let transient: Arc<dyn Worker> = Arc::new(
            crate::test_support::BasicWorkerBuilder::new("http://local-1:8000")
                .model(ModelCard::new("m").with_alias("x"))
                .build(),
        );
        let transient_id = registry.register(transient).expect("transient");
        let kept_id = registry.register(Arc::clone(&kept_local)).expect("kept");
        registry.remove(&transient_id).expect("remove transient");
        assert_eq!(registry.fleet_builds(), builds_before);
        kept_id
    });
    assert_eq!(registry.fleet_builds(), builds_before + 1);
    assert_eq!(
        registry.global_generation().aliases,
        vec![PublishedModelAlias {
            alias: "x".to_string(),
            canonical_id: Arc::from("m"),
            self_hosted: true,
        }]
    );

    assert!(registry.refresh_models(&kept_local, vec![ModelCard::new("m")]));
    assert!(registry.global_generation().aliases[0].self_hosted);

    registry.remove(&kept_id).expect("remove kept");
    assert_eq!(
        registry.global_generation().aliases,
        vec![PublishedModelAlias {
            alias: "x".to_string(),
            canonical_id: Arc::from("m"),
            self_hosted: false,
        }]
    );

    let builds_before = registry.fleet_builds();
    let mid_batch_local_id = registry.batch_membership(2, || {
        let local: Arc<dyn Worker> = Arc::new(
            crate::test_support::BasicWorkerBuilder::new("http://local-mid:8000")
                .model(ModelCard::new("m").with_alias("x"))
                .build(),
        );
        let id = registry.register(local).expect("mid-batch local");
        assert_eq!(registry.fleet_builds(), builds_before);
        assert!(registry.replace(&anchor_id, ready_worker("http://anchor:8000", "other")));
        assert_eq!(registry.fleet_builds(), builds_before + 1);
        assert_eq!(
            registry.global_generation().aliases,
            vec![PublishedModelAlias {
                alias: "x".to_string(),
                canonical_id: Arc::from("m"),
                self_hosted: true,
            }]
        );
        id
    });
    registry
        .remove(&mid_batch_local_id)
        .expect("remove mid-batch local");
    registry.remove(&ext_id).expect("remove external");
    assert!(registry.global_generation().aliases.is_empty());

    let builds_before = registry.fleet_builds();
    let vacant_id = registry.batch_membership(2, || {
        let local: Arc<dyn Worker> = Arc::new(
            crate::test_support::BasicWorkerBuilder::new("http://local-3:8000")
                .model(ModelCard::new("n").with_alias("y"))
                .build(),
        );
        let id = registry.register(local).expect("local");
        assert_eq!(registry.fleet_builds(), builds_before);
        id
    });
    assert_eq!(registry.fleet_builds(), builds_before + 1);
    assert_eq!(
        registry.global_generation().aliases,
        vec![PublishedModelAlias {
            alias: "y".to_string(),
            canonical_id: Arc::from("n"),
            self_hosted: true,
        }]
    );
    registry.remove(&vacant_id).expect("remove local");
    assert!(registry.global_generation().aliases.is_empty());

    let builds_before = registry.fleet_builds();
    let mid_batch_vacant_id = registry.batch_membership(2, || {
        let local: Arc<dyn Worker> = Arc::new(
            crate::test_support::BasicWorkerBuilder::new("http://local-4:8000")
                .model(ModelCard::new("n").with_alias("y"))
                .build(),
        );
        let id = registry.register(local).expect("mid-batch vacant");
        assert_eq!(registry.fleet_builds(), builds_before);
        assert!(registry.replace(&anchor_id, ready_worker("http://anchor:8000", "other")));
        assert_eq!(registry.fleet_builds(), builds_before + 1);
        assert_eq!(
            registry.global_generation().aliases,
            vec![PublishedModelAlias {
                alias: "y".to_string(),
                canonical_id: Arc::from("n"),
                self_hosted: true,
            }]
        );
        id
    });
    registry
        .remove(&mid_batch_vacant_id)
        .expect("remove mid-batch vacant");
    assert!(registry.global_generation().aliases.is_empty());
}

#[test]
fn publish_again_preserves_fleet_aliases_without_bypassing_again_overrides() {
    let aliased_worker = || -> Arc<dyn Worker> {
        Arc::new(
            crate::test_support::BasicWorkerBuilder::new("https://api.example.com")
                .runtime_type(RuntimeType::External)
                .model(ModelCard::new("m").with_alias("x"))
                .build(),
        )
    };
    let expected = vec![PublishedModelAlias {
        alias: "x".to_string(),
        canonical_id: Arc::from("m"),
        self_hosted: false,
    }];
    let collections = || ACTIVE_ALIASES_CALLS.with(Cell::get);

    let start = collections();
    let registry = WorkerRegistry::<FleetWithAliases>::new();
    registry.register(aliased_worker()).expect("external");
    let before = registry.global_generation();
    assert_eq!(before.aliases, expected);

    registry.publish_again();
    let after = registry.global_generation();
    assert!(!Arc::ptr_eq(&before, &after));
    assert_eq!(after.aliases, expected);
    assert_eq!(collections() - start, 2, "one for each fleet build");

    #[derive(Debug)]
    struct AgainOnly {
        members: Arc<[Arc<dyn Worker>]>,
        shared: Arc<()>,
    }

    impl Generation for AgainOnly {
        fn of(members: Arc<[Arc<dyn Worker>]>) -> Self {
            Self {
                members,
                shared: Arc::new(()),
            }
        }

        fn again(&self) -> Self {
            Self {
                members: Arc::clone(&self.members),
                shared: Arc::clone(&self.shared),
            }
        }

        fn members(&self) -> &Arc<[Arc<dyn Worker>]> {
            &self.members
        }
    }

    let start = collections();
    let again_only = WorkerRegistry::<AgainOnly>::new();
    again_only.register(aliased_worker()).expect("external");
    let g1 = again_only.global_generation();
    again_only.publish_again();
    let g2 = again_only.global_generation();
    assert!(!Arc::ptr_eq(&g1, &g2) && Arc::ptr_eq(&g1.shared, &g2.shared));
    assert_eq!(collections() - start, 0, "the host takes no aliases");

    #[derive(Debug)]
    struct CustomFleetAgain {
        members: Arc<[Arc<dyn Worker>]>,
        aliases: Vec<PublishedModelAlias>,
        shared: Arc<()>,
    }

    impl Generation for CustomFleetAgain {
        fn of(members: Arc<[Arc<dyn Worker>]>) -> Self {
            Self {
                members,
                aliases: Vec::new(),
                shared: Arc::new(()),
            }
        }

        fn of_fleet(
            members: &Arc<[Arc<dyn Worker>]>,
            aliases: impl FnOnce() -> Vec<PublishedModelAlias>,
        ) -> Option<Self> {
            Some(Self {
                members: Arc::clone(members),
                aliases: aliases(),
                shared: Arc::new(()),
            })
        }

        fn again_fleet(&self, _aliases: impl FnOnce() -> Vec<PublishedModelAlias>) -> Option<Self> {
            Some(Self {
                members: Arc::clone(&self.members),
                aliases: self.aliases.clone(),
                shared: Arc::clone(&self.shared),
            })
        }

        fn members(&self) -> &Arc<[Arc<dyn Worker>]> {
            &self.members
        }
    }

    let start = collections();
    let custom = WorkerRegistry::<CustomFleetAgain>::new();
    custom.register(aliased_worker()).expect("external");
    let c1 = custom.global_generation();
    assert_eq!(c1.aliases, expected);
    custom.publish_again();
    let c2 = custom.global_generation();
    assert!(!Arc::ptr_eq(&c1, &c2) && Arc::ptr_eq(&c1.shared, &c2.shared));
    assert_eq!(c2.aliases, expected);
    assert_eq!(collections() - start, 1, "one, at registration");
}

#[test]
fn external_readiness_generation_tracks_external_readiness_edges_only() {
    let all_scope = ExternalReadinessScope::new(None, None, false, |_| true, true);
    let realtime_scope = ExternalReadinessScope::new(
        Some(WorkerType::Regular),
        Some(ConnectionMode::Http),
        true,
        |_| true,
        true,
    );
    let anthropic_scope = ExternalReadinessScope::new(
        None,
        None,
        false,
        |p| matches!(p, Some(ProviderType::Anthropic)),
        false,
    );
    let make_external = || -> Arc<dyn Worker> {
        Arc::new(
            crate::test_support::BasicWorkerBuilder::new("https://api.example.com")
                .runtime_type(RuntimeType::External)
                .model(ModelCard::new("declared-model"))
                .health_config(crate::worker::HealthCheckConfig {
                    disable_health_check: true,
                    ..Default::default()
                })
                .build(),
        )
    };

    let registry = WorkerRegistry::<RoutingSnapshot>::new();
    let local_id = registry
        .register(ready_worker("http://127.0.0.1:19101", "local-model"))
        .expect("register local");
    let external = make_external();
    let external_id = registry
        .register(Arc::clone(&external))
        .expect("register external");

    let g0 = registry.external_readiness_generation(all_scope);
    assert_eq!(g0, Some(0));

    registry.transition_status(&local_id, WorkerStatus::NotReady);
    registry.transition_status(&local_id, WorkerStatus::Ready);
    assert_eq!(registry.external_readiness_generation(all_scope), g0);

    assert!(registry.refresh_models(&external, vec![ModelCard::new("listed-model")]));
    assert_eq!(registry.external_readiness_generation(all_scope), g0);

    registry.transition_status(&external_id, WorkerStatus::NotReady);
    let g1 = registry.external_readiness_generation(all_scope);
    assert!(g1 > g0);
    assert_eq!(
        registry.external_readiness_generation(realtime_scope),
        Some(0)
    );
    assert_eq!(
        registry.external_readiness_generation(anthropic_scope),
        Some(0)
    );

    registry.transition_status(&external_id, WorkerStatus::Failed);
    assert_eq!(registry.external_readiness_generation(all_scope), g1);

    registry.transition_status(&external_id, WorkerStatus::Ready);
    let g2 = registry.external_readiness_generation(all_scope);
    assert!(g2 > g1);

    registry.register_or_replace_starting_anew(make_external(), false);
    let g3 = registry.external_readiness_generation(all_scope);
    assert!(g3 > g2);
    let rev = registry.get(&external_id).expect("present").revision();
    assert!(registry.replace_claiming_local(&external_id, make_external(), rev));
    let g4 = registry.external_readiness_generation(all_scope);
    assert!(g4 > g3);

    registry.remove(&external_id).expect("remove external");
    assert!(registry.external_readiness_generation(all_scope) > g4);
}

#[test]
fn a_proxy_that_names_no_provider_moves_the_readiness_of_its_declared_cards_provider() {
    let of = |provider: Option<ProviderType>| {
        ExternalReadinessScope::new(None, None, false, |p| p == provider.as_ref(), false)
    };
    let declared = || {
        let card = ModelCard::new("claude-x").with_provider(ProviderType::Anthropic);
        crate::test_support::BasicWorkerBuilder::new("http://proxy:8000")
            .runtime_type(RuntimeType::External)
            .label("realtime", "true")
            .model(card)
            .health_config(crate::test_support::no_health_check())
    };
    let cards = declared().build().metadata().spec.models.clone();
    let discovered = declared().discovered_models(true);
    let both = declared().discovered_models(true).declared_models(&cards);
    let moved = [declared(), discovered, both].map(|proxy| {
        let registry = WorkerRegistry::<RoutingSnapshot>::new();
        let proxy = Arc::new(proxy.build());
        let id = registry.register(proxy).expect("registered");
        registry.transition_status(&id, WorkerStatus::NotReady);
        [
            of(None),
            of(None).by_registered_provider(),
            of(Some(ProviderType::Anthropic)),
            of(Some(ProviderType::Gemini)),
        ]
        .map(|scope| registry.external_readiness_generation(scope))
    });
    let by_its_cards = [Some(1), Some(0), Some(1), Some(0)];
    let by_none = [Some(1), Some(1), Some(0), Some(0)];
    assert_eq!(moved, [by_its_cards, by_none, by_its_cards]);
}

#[test]
fn cross_runtime_replacement_demoting_external_worker_bumps_token_before_publish() {
    use std::time::Duration;

    let ext_scope = ExternalReadinessScope::new(
        Some(WorkerType::Regular),
        Some(ConnectionMode::Http),
        true,
        |_| true,
        true,
    );
    let registry = Arc::new(WorkerRegistry::<RoutingSnapshot>::new());
    let old: Arc<dyn Worker> = Arc::new(
        crate::test_support::BasicWorkerBuilder::new("https://api.example.com")
            .runtime_type(RuntimeType::External)
            .label("realtime", "true")
            .model(ModelCard::new("declared-model"))
            .health_config(crate::worker::HealthCheckConfig {
                disable_health_check: true,
                ..Default::default()
            })
            .build(),
    );
    registry.register(Arc::clone(&old)).expect("register old");
    let before = registry.global_generation();
    let g0 = registry.external_readiness_generation(ext_scope);
    let (reached_rx, resume_tx) = registry.arm_before_model_deindex_pause();

    let reg = Arc::clone(&registry);
    let handle = std::thread::spawn(move || {
        let local: Arc<dyn Worker> = Arc::new(
            crate::test_support::BasicWorkerBuilder::new("https://api.example.com")
                .runtime_type(RuntimeType::Sglang)
                .model(ModelCard::new("local-model"))
                .build(),
        );
        reg.register_or_replace_starting_anew(local, false);
    });

    reached_rx
        .recv_timeout(Duration::from_secs(5))
        .expect("replacement paused before publish");
    assert!(Arc::ptr_eq(
        before.members(),
        registry.global_generation().members()
    ));
    assert!(!old.is_healthy());
    assert!(registry.external_readiness_generation(ext_scope) > g0);

    resume_tx.send(()).expect("resume replacement");
    handle.join().expect("replacement thread finished");
}

#[test]
fn cross_runtime_replacement_promoting_local_worker_keeps_external_token() {
    use crate::{test_support::BasicWorkerBuilder, worker::HealthCheckConfig};

    let ext_scope = ExternalReadinessScope::new(
        Some(WorkerType::Regular),
        Some(ConnectionMode::Http),
        true,
        |_| true,
        true,
    );
    let registry = WorkerRegistry::<RoutingSnapshot>::new();
    let old: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new("https://api.example.com")
            .runtime_type(RuntimeType::External)
            .label("realtime", "true")
            .model(ModelCard::new("declared-model"))
            .health_config(HealthCheckConfig {
                disable_health_check: true,
                ..Default::default()
            })
            .build(),
    );
    let id = registry.register(old).expect("register old");
    registry.transition_status(&id, WorkerStatus::Failed);
    let g_before = registry
        .external_readiness_generation(ext_scope)
        .expect("settled readiness token");

    let local: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new("https://api.example.com")
            .runtime_type(RuntimeType::Sglang)
            .model(ModelCard::new("local-model"))
            .health_config(HealthCheckConfig {
                disable_health_check: true,
                ..Default::default()
            })
            .build(),
    );
    registry.register_or_replace_clearing_drain(local);

    let current = registry.get(&id).expect("replaced worker");
    assert_eq!(current.metadata().spec.runtime_type, RuntimeType::Sglang);
    assert!(current.is_healthy());
    assert_eq!(
        registry.external_readiness_generation(ext_scope),
        Some(g_before)
    );
}

#[test]
fn external_readiness_generation_returns_none_while_multiple_writers_are_in_flight() {
    use std::time::Duration;

    use crate::identity::basic::BasicWorker;

    #[derive(Debug)]
    struct PausedStatusWorker {
        inner: BasicWorker,
        entered: mpsc::Sender<()>,
        release: parking_lot::Mutex<Option<mpsc::Receiver<()>>>,
    }

    #[async_trait]
    impl Worker for PausedStatusWorker {
        fn as_any(&self) -> &dyn Any {
            self
        }
        fn url(&self) -> &str {
            self.inner.url()
        }
        fn api_key(&self) -> Option<&String> {
            self.inner.api_key()
        }
        fn worker_type(&self) -> &WorkerType {
            self.inner.worker_type()
        }
        fn connection_mode(&self) -> &ConnectionMode {
            self.inner.connection_mode()
        }
        fn status(&self) -> WorkerStatus {
            self.inner.status()
        }
        fn set_status(&self, status: WorkerStatus) {
            let _ = self.entered.send(());
            if let Some(rx) = self.release.lock().take() {
                rx.recv_timeout(Duration::from_secs(5))
                    .expect("release paused status write");
            }
            self.inner.set_status(status);
        }
        fn load(&self) -> usize {
            self.inner.load()
        }
        fn increment_load(&self) {
            self.inner.increment_load();
        }
        fn decrement_load(&self) {
            self.inner.decrement_load();
        }
        fn routing_key_load(&self) -> usize {
            self.inner.routing_key_load()
        }
        fn routing_key_inflight(&self, key: &str) -> usize {
            self.inner.routing_key_inflight(key)
        }
        fn increment_routing_key_load(&self, key: &str) {
            self.inner.increment_routing_key_load(key);
        }
        fn decrement_routing_key_load(&self, key: &str) {
            self.inner.decrement_routing_key_load(key);
        }
        fn processed_requests(&self) -> usize {
            self.inner.processed_requests()
        }
        fn increment_processed(&self) {
            self.inner.increment_processed();
        }
        fn metadata(&self) -> &WorkerMetadata {
            self.inner.metadata()
        }
        fn circuit_breaker_state(&self) -> CircuitState {
            self.inner.circuit_breaker_state()
        }
        fn circuit_breaker_can_execute(&self) -> bool {
            self.inner.circuit_breaker_can_execute()
        }
        fn record_circuit_breaker_outcome(&self, success: bool) {
            self.inner.record_circuit_breaker_outcome(success);
        }
        fn resilience(&self) -> &ResolvedResilience {
            self.inner.resilience()
        }
        fn http_client(&self) -> Arc<reqwest::Client> {
            self.inner.http_client()
        }
        fn http_client_handle_if_initialized(&self) -> Option<Arc<reqwest::Client>> {
            self.inner.http_client_handle_if_initialized()
        }
        async fn check_health_async(&self) -> WorkerResult<()> {
            self.inner.check_health_async().await
        }
        async fn engine_connection(&self) -> WorkerResult<Option<Arc<dyn EngineConnection>>> {
            self.inner.engine_connection().await
        }
    }

    let make = |url: &str| {
        let (entered_tx, entered_rx) = mpsc::channel();
        let (release_tx, release_rx) = mpsc::channel();
        let inner = crate::test_support::BasicWorkerBuilder::new(url)
            .runtime_type(RuntimeType::External)
            .model(ModelCard::new("m"))
            .health_config(crate::worker::HealthCheckConfig {
                disable_health_check: true,
                ..Default::default()
            })
            .build();
        let worker: Arc<dyn Worker> = Arc::new(PausedStatusWorker {
            inner,
            entered: entered_tx,
            release: parking_lot::Mutex::new(Some(release_rx)),
        });
        (worker, entered_rx, release_tx)
    };

    let scope = ExternalReadinessScope::new(None, None, false, |_| true, true);
    let registry = Arc::new(WorkerRegistry::<RoutingSnapshot>::new());
    let (w1, entered1, release1) = make("https://ext-1.example.com");
    let (w2, entered2, release2) = make("https://ext-2.example.com");
    let id1 = registry.register(w1).expect("register w1");
    let id2 = registry.register(w2).expect("register w2");
    let g0 = registry.external_readiness_generation(scope);
    assert_eq!(g0, Some(0));
    let healthy = || {
        let lists = registry.healthy_external_urls(scope);
        lists.map(|urls| urls.len()).sum::<usize>()
    };
    assert_eq!(healthy(), 2);

    let t1 = {
        let registry = Arc::clone(&registry);
        std::thread::spawn(move || registry.transition_status(&id1, WorkerStatus::NotReady))
    };
    let t2 = {
        let registry = Arc::clone(&registry);
        std::thread::spawn(move || registry.transition_status(&id2, WorkerStatus::NotReady))
    };

    entered1
        .recv_timeout(Duration::from_secs(5))
        .expect("writer 1 entered set_status");
    entered2
        .recv_timeout(Duration::from_secs(5))
        .expect("writer 2 entered set_status");
    assert_eq!(registry.external_readiness_generation(scope), None);
    assert_eq!(healthy(), 2);

    release1.send(()).expect("release writer 1");
    t1.join().expect("writer 1 finished");
    assert_eq!(registry.external_readiness_generation(scope), None);
    assert_eq!(healthy(), 1);

    release2.send(()).expect("release writer 2");
    t2.join().expect("writer 2 finished");
    assert_eq!(healthy(), 0);
    let g_after = registry.external_readiness_generation(scope);
    assert!(g_after > g0);
}

#[test]
fn healthy_external_urls_follow_the_fleet_and_readiness_and_read_no_worker() {
    use std::{sync::atomic::AtomicU8, thread};

    use crate::{
        test_support::{
            no_health_check, panicking_reads, BasicWorkerBuilder, PANIC_METADATA, PANIC_STATUS,
        },
        worker::WorkerSpec,
    };

    let barred = Arc::new(AtomicU8::new(0));
    let free = Arc::new(AtomicU8::new(0));
    let registry = WorkerRegistry::<RoutingSnapshot>::new();
    let join_as = |url: &str, runtime, provider, reads: &Arc<AtomicU8>| {
        let mut spec = WorkerSpec::new(url);
        spec.runtime_type = runtime;
        spec.provider = provider;
        let worker = BasicWorkerBuilder::from_spec(spec)
            .health_config(no_health_check())
            .build();
        let worker = panicking_reads(Arc::new(worker), Arc::clone(reads));
        registry.register(worker).expect("registered")
    };
    let join = |url: &str, runtime, provider| join_as(url, runtime, provider, &barred);
    let bar = |reads| barred.store(reads, Ordering::SeqCst);
    let urls = |provider: Option<ProviderType>| {
        let scope =
            ExternalReadinessScope::new(None, None, false, |p| p == provider.as_ref(), false);
        bar(PANIC_STATUS | PANIC_METADATA);
        let lists = registry.healthy_external_urls(scope);
        let mut urls: Vec<_> = lists.flat_map(|urls| urls.to_vec()).collect();
        bar(0);
        urls.sort_unstable();
        urls.iter().map(|url| url.to_string()).collect::<Vec<_>>()
    };
    const NAMED: &str = "http://claude-proxy:8000";
    const BY_URL: &str = "https://api.anthropic.com";
    let anthropic = Some(ProviderType::Anthropic);

    join("http://engine:8000", RuntimeType::Sglang, None);
    join("http://proxy:8000", RuntimeType::External, None);
    let named = join_as(NAMED, RuntimeType::External, anthropic.clone(), &free);
    assert_eq!(urls(anthropic.clone()), [NAMED]);
    let by_url = join(BY_URL, RuntimeType::External, None);
    assert_eq!(urls(anthropic.clone()), [NAMED, BY_URL]);
    assert_eq!(urls(None), ["http://proxy:8000"]);

    // A readiness change reads the worker it is about and no other.
    let turn = |status| {
        bar(PANIC_STATUS | PANIC_METADATA);
        registry.transition_status(&named, status);
        bar(0);
    };
    turn(WorkerStatus::NotReady);
    assert_eq!(urls(anthropic.clone()), [BY_URL]);
    turn(WorkerStatus::Ready);
    assert_eq!(urls(anthropic.clone()), [NAMED, BY_URL]);
    registry.remove(&by_url).expect("removed");
    assert_eq!(urls(anthropic.clone()), [NAMED]);
    let builds = registry.fleet_builds();
    registry.batch_membership(2, || {
        let by_url = join(BY_URL, RuntimeType::External, None);
        registry.transition_status(&by_url, WorkerStatus::NotReady);
        registry.transition_status(&by_url, WorkerStatus::Ready);
        join("https://eu.anthropic.com", RuntimeType::External, None);
        assert_eq!(
            urls(anthropic.clone()),
            [NAMED],
            "the batch is not published"
        );
    });
    assert_eq!(registry.fleet_builds(), builds + 1);
    assert_eq!(
        urls(anthropic.clone()),
        [NAMED, BY_URL, "https://eu.anthropic.com"]
    );

    // A batch replaces a worker that is not ready by one of another provider at its URL: right
    // behind the swap of the fleet, the publication holds the lock that a readiness update takes.
    turn(WorkerStatus::NotReady);
    let mut spec = WorkerSpec::new(NAMED);
    spec.runtime_type = RuntimeType::External;
    let unnamed = BasicWorkerBuilder::from_spec(spec)
        .health_config(no_health_check())
        .status(WorkerStatus::NotReady)
        .build();
    let unnamed = panicking_reads(Arc::new(unnamed), Arc::clone(&free));
    let published = || {
        let fleet = registry.global_generation();
        fleet.members().iter().any(|w| Arc::ptr_eq(w, &unnamed))
    };
    thread::scope(|threads| {
        let (reached, at_swap) = mpsc::channel();
        let (resume, resumed) = mpsc::channel();
        let pause = move || {
            let _ = reached.send(());
            let _ = resumed.recv();
        };
        let replacing = threads.spawn(|| {
            registry.batch_membership_atomic(2, || {
                registry.register_or_replace(Arc::clone(&unnamed));
                AFTER_FLEET_SWAP_HOOK.set(Some(Box::new(pause)));
            });
        });
        at_swap.recv().expect("the batch publishes the fleet");
        assert!(published());
        assert!(
            registry.external_urls_update.try_lock().is_none(),
            "the lists' lock is free behind the swap of the fleet"
        );
        resume.send(()).expect("the batch goes on");
        replacing.join().expect("replaced");
    });
    assert_eq!(urls(None), ["http://proxy:8000"]);
    turn(WorkerStatus::Ready);
    assert_eq!(urls(anthropic), [BY_URL, "https://eu.anthropic.com"]);
    assert_eq!(urls(None), [NAMED, "http://proxy:8000"]);
}

#[test]
fn healthy_external_urls_group_providerless_proxies_by_declared_card_provider() {
    use crate::{
        test_support::{no_health_check, BasicWorkerBuilder},
        worker::WorkerModels,
    };

    let registry = WorkerRegistry::<RoutingSnapshot>::new();
    let claude = ModelCard::new("claude-x").with_provider(ProviderType::Anthropic);
    let gpt = ModelCard::new("gpt-4o").with_provider(ProviderType::OpenAI);
    let declared = WorkerModels::from(vec![claude.clone()]);

    let declared_proxy = BasicWorkerBuilder::new("http://declared-claude:8000")
        .runtime_type(RuntimeType::External)
        .models(vec![claude.clone()])
        .health_config(no_health_check())
        .build();
    let discovered_declared = BasicWorkerBuilder::new("http://discovered-declared:8000")
        .runtime_type(RuntimeType::External)
        .models(vec![claude.clone(), gpt])
        .discovered_models(true)
        .declared_models(&declared)
        .health_config(no_health_check())
        .build();
    let discovered_only = BasicWorkerBuilder::new("http://discovered-only:8000")
        .runtime_type(RuntimeType::External)
        .models(vec![claude])
        .discovered_models(true)
        .health_config(no_health_check())
        .build();

    let id_declared = registry.register(Arc::new(declared_proxy)).expect("reg");
    registry
        .register(Arc::new(discovered_declared))
        .expect("reg");
    registry.register(Arc::new(discovered_only)).expect("reg");

    let urls = |provider: Option<ProviderType>, by_registered: bool| {
        let mut scope =
            ExternalReadinessScope::new(None, None, false, |p| p == provider.as_ref(), false);
        if by_registered {
            scope = scope.by_registered_provider();
        }
        let mut out: Vec<_> = registry
            .healthy_external_urls(scope)
            .flat_map(|list| list.to_vec())
            .map(|u| u.to_string())
            .collect();
        out.sort_unstable();
        out
    };

    let expected_anthropic = [
        "http://declared-claude:8000",
        "http://discovered-declared:8000",
    ];
    let expected_none = ["http://discovered-only:8000"];
    assert_eq!(
        urls(Some(ProviderType::Anthropic), false),
        expected_anthropic
    );
    assert_eq!(
        urls(Some(ProviderType::Anthropic), true),
        expected_anthropic
    );
    assert_eq!(urls(None, false), expected_none);
    assert_eq!(urls(None, true), expected_none);

    registry.transition_status(&id_declared, WorkerStatus::NotReady);
    assert_eq!(
        urls(Some(ProviderType::Anthropic), true),
        ["http://discovered-declared:8000"]
    );
    registry.transition_status(&id_declared, WorkerStatus::Ready);
    assert_eq!(
        urls(Some(ProviderType::Anthropic), true),
        expected_anthropic
    );
}

#[test]
fn healthy_external_urls_of_any_number_of_custom_providers_are_one_list() {
    let registry = WorkerRegistry::<RoutingSnapshot>::new();
    for n in 0..40 {
        let mut spec = crate::worker::WorkerSpec::new(format!("http://custom-{n}:8000"));
        spec.runtime_type = RuntimeType::External;
        spec.provider = Some(ProviderType::Custom(format!("custom-{n}")));
        let worker = crate::test_support::BasicWorkerBuilder::from_spec(spec)
            .health_config(crate::test_support::no_health_check())
            .build();
        registry.register(Arc::new(worker)).expect("registered");
    }
    let lists = |provider: ProviderType, custom| {
        let takes = |p: Option<&ProviderType>| p == Some(&provider);
        let scope = ExternalReadinessScope::new(None, None, false, takes, custom);
        let lists = registry.healthy_external_urls(scope);
        lists.map(|urls| urls.len()).collect::<Vec<_>>()
    };
    assert_eq!(lists(ProviderType::Anthropic, false), [0]);
    assert_eq!(lists(ProviderType::OpenAI, true), [0, 40]);
}

#[test]
fn of_model_receives_exact_model_index_key() {
    #[derive(Debug)]
    struct Keyed {
        members: Arc<[Arc<dyn Worker>]>,
        key: Option<String>,
    }

    impl Generation for Keyed {
        fn of(members: Arc<[Arc<dyn Worker>]>) -> Self {
            Self { members, key: None }
        }

        fn of_model(model_id: &str, members: &Arc<[Arc<dyn Worker>]>) -> Option<Self> {
            Some(Self {
                members: Arc::clone(members),
                key: Some(model_id.to_owned()),
            })
        }

        fn members(&self) -> &Arc<[Arc<dyn Worker>]> {
            &self.members
        }
    }

    let registry = WorkerRegistry::<Keyed>::new();
    let w1: Arc<dyn Worker> = Arc::new(
        crate::test_support::BasicWorkerBuilder::new("http://w1:8000")
            .model(ModelCard::new("m"))
            .build(),
    );
    let w2: Arc<dyn Worker> = Arc::new(
        crate::test_support::BasicWorkerBuilder::new("http://w2:8000")
            .model(ModelCard::new("m"))
            .build(),
    );
    let u1: Arc<dyn Worker> =
        Arc::new(crate::test_support::BasicWorkerBuilder::new("http://u1:8000").build());
    let id1 = registry.register(Arc::clone(&w1)).expect("w1");
    assert_eq!(
        registry.model_generation("m").unwrap().key.as_deref(),
        Some("m")
    );
    assert_eq!(registry.global_generation().key.as_deref(), None);

    registry.register(Arc::clone(&w2)).expect("w2");
    assert_eq!(
        registry.model_generation("m").unwrap().key.as_deref(),
        Some("m")
    );

    registry.register(Arc::clone(&u1)).expect("u1");
    assert_eq!(
        registry
            .model_generation(UNKNOWN_MODEL_ID)
            .unwrap()
            .key
            .as_deref(),
        Some(UNKNOWN_MODEL_ID)
    );
    assert_eq!(registry.global_generation().key.as_deref(), None);

    let m_before = registry.model_generation("m").unwrap();
    let u_before = registry.model_generation(UNKNOWN_MODEL_ID).unwrap();
    let g_before = registry.global_generation();
    registry.publish_again();
    let m_after = registry.model_generation("m").unwrap();
    let u_after = registry.model_generation(UNKNOWN_MODEL_ID).unwrap();
    let g_after = registry.global_generation();
    assert!(!Arc::ptr_eq(&m_before, &m_after));
    assert!(!Arc::ptr_eq(&u_before, &u_after));
    assert!(!Arc::ptr_eq(&g_before, &g_after));
    assert_eq!(m_after.key.as_deref(), Some("m"));
    assert_eq!(u_after.key.as_deref(), Some(UNKNOWN_MODEL_ID));
    assert_eq!(g_after.key.as_deref(), None);

    assert!(registry.refresh_models(&w1, vec![ModelCard::new("m"), ModelCard::new("m2")]));
    assert_eq!(
        registry.model_generation("m").unwrap().key.as_deref(),
        Some("m")
    );

    registry.remove(&id1);
    assert_eq!(
        registry.model_generation("m").unwrap().key.as_deref(),
        Some("m")
    );

    #[derive(Debug)]
    struct AgainOnlyModel {
        members: Arc<[Arc<dyn Worker>]>,
        shared: Arc<()>,
    }

    impl Generation for AgainOnlyModel {
        fn of(members: Arc<[Arc<dyn Worker>]>) -> Self {
            Self {
                members,
                shared: Arc::new(()),
            }
        }

        fn again(&self) -> Self {
            Self {
                members: Arc::clone(&self.members),
                shared: Arc::clone(&self.shared),
            }
        }

        fn members(&self) -> &Arc<[Arc<dyn Worker>]> {
            &self.members
        }
    }

    let again_only = WorkerRegistry::<AgainOnlyModel>::new();
    again_only.register(Arc::clone(&w2)).expect("again_only w2");
    let a1 = again_only.model_generation("m").unwrap();
    again_only.publish_again();
    let a2 = again_only.model_generation("m").unwrap();
    assert!(!Arc::ptr_eq(&a1, &a2) && Arc::ptr_eq(&a1.shared, &a2.shared));

    #[derive(Debug)]
    struct CustomModelAgain {
        members: Arc<[Arc<dyn Worker>]>,
        key: Option<String>,
        shared: Arc<()>,
    }

    impl Generation for CustomModelAgain {
        fn of(members: Arc<[Arc<dyn Worker>]>) -> Self {
            Self {
                members,
                key: None,
                shared: Arc::new(()),
            }
        }

        fn of_model(model_id: &str, members: &Arc<[Arc<dyn Worker>]>) -> Option<Self> {
            Some(Self {
                members: Arc::clone(members),
                key: Some(model_id.to_owned()),
                shared: Arc::new(()),
            })
        }

        fn again_model(&self, model_id: &str) -> Option<Self> {
            Some(Self {
                members: Arc::clone(&self.members),
                key: Some(model_id.to_owned()),
                shared: Arc::clone(&self.shared),
            })
        }

        fn members(&self) -> &Arc<[Arc<dyn Worker>]> {
            &self.members
        }
    }

    let custom = WorkerRegistry::<CustomModelAgain>::new();
    custom.register(Arc::clone(&w2)).expect("custom w2");
    let c1 = custom.model_generation("m").unwrap();
    assert_eq!(c1.key.as_deref(), Some("m"));
    custom.publish_again();
    let c2 = custom.model_generation("m").unwrap();
    assert!(!Arc::ptr_eq(&c1, &c2) && Arc::ptr_eq(&c1.shared, &c2.shared));
    assert_eq!(c2.key.as_deref(), Some("m"));
}

#[test]
fn concurrent_identical_refresh_models_publishes_pending_fleet_cards() {
    use std::{sync::mpsc, thread, time::Duration};

    let registry = WorkerRegistry::<RoutingSnapshot>::new();
    let worker = ready_worker("http://refresh-race:8000", "old-model");
    registry.register(Arc::clone(&worker)).expect("registered");

    let cards = vec![ModelCard::new("old-model"), ModelCard::new("new-model")];
    let (reached, at_pause) = mpsc::channel();
    let (resume, paused) = mpsc::channel();
    registry.pause_after_card_write(reached, paused);

    thread::scope(|scope| {
        let first = scope.spawn(|| registry.refresh_models(&worker, cards.clone()));
        at_pause
            .recv_timeout(Duration::from_secs(10))
            .expect("first refresh pauses after writing cards");

        assert!(
            !registry.refresh_models(&worker, cards.clone()),
            "second identical refresh observes already-written cards"
        );
        let fleet = registry.global_generation();
        let found: Vec<&str> = fleet
            .eligible_for_model(
                "new-model",
                (None, None, None),
                None::<fn(Option<&ProviderType>) -> bool>,
            )
            .expect("fleet snapshot carries provider index")
            .map(|w| w.url())
            .collect();
        resume.send(()).expect("resume first refresh");
        assert!(first.join().expect("first refresh finishes"));
        assert_eq!(
            found,
            vec!["http://refresh-race:8000"],
            "unchanged refresh must publish pending card changes before returning"
        );
    });
}

#[test]
fn an_unchanged_refresh_leaves_an_atomic_batch_to_publish_at_its_end() {
    use std::{thread, time::Duration};

    let registry = WorkerRegistry::<RoutingSnapshot>::new();
    let worker = ready_worker("http://batch-refresh:8000", "old-model");
    registry.register(Arc::clone(&worker)).expect("registered");
    let cards = vec![ModelCard::new("old-model"), ModelCard::new("new-model")];
    let serving_new = || {
        registry
            .global_generation()
            .eligible_for_model(
                "new-model",
                (None, None, None),
                None::<fn(Option<&ProviderType>) -> bool>,
            )
            .expect("fleet snapshot carries provider index")
            .count()
    };

    let (started, at_start) = mpsc::channel();
    let (done_tx, done_rx) = mpsc::channel();
    thread::scope(|scope| {
        let before = registry.global_generation();
        let other = registry.batch_membership_atomic(2, || {
            assert!(registry.refresh_models(&worker, cards.clone()));
            assert!(!registry.refresh_models(&worker, cards.clone()));
            let other = scope.spawn(|| {
                started.send(()).expect("the batch's thread listens");
                assert!(!registry.refresh_models(&worker, cards.clone()));
                let count = serving_new();
                let _ = done_tx.send(count);
                count
            });
            at_start
                .recv_timeout(Duration::from_secs(10))
                .expect("the other thread starts");
            assert!(
                done_rx.recv_timeout(Duration::from_millis(50)).is_err(),
                "an unchanged refresh on another thread must wait for the atomic batch"
            );
            assert!(
                Arc::ptr_eq(&registry.global_generation(), &before),
                "an unchanged refresh must not publish inside an atomic batch"
            );
            other
        });
        assert_eq!(
            other.join().expect("the other refresh finishes"),
            1,
            "an unchanged refresh returns only after the batch has published its cards"
        );
    });
}

#[test]
fn a_refresh_that_waited_for_an_atomic_batch_writes_cards_that_the_batch_took_back() {
    use std::{thread, time::Duration};

    let registry = WorkerRegistry::<RoutingSnapshot>::new();
    let worker = ready_worker("http://batch-takes-back:8000", "old-model");
    registry.register(Arc::clone(&worker)).expect("registered");
    let old = vec![ModelCard::new("old-model")];
    let new = vec![ModelCard::new("old-model"), ModelCard::new("new-model")];

    // The other refresh stops just ahead of the gate, so the batch takes the cards back at a known
    // point of that call, with no timing.
    let (reached, at_gate) = mpsc::channel();
    let (resume, paused) = mpsc::channel();
    thread::scope(|scope| {
        let other = registry.batch_membership_atomic(2, || {
            assert!(registry.refresh_models(&worker, new.clone()));
            registry.transition_test_hooks.lock().before_refresh_gate = Some((reached, paused));
            let other = scope.spawn(|| registry.refresh_models(&worker, new.clone()));
            at_gate
                .recv_timeout(Duration::from_secs(10))
                .expect("the other refresh reaches the gate while the cards read `new`");
            assert!(registry.refresh_models(&worker, old.clone()));
            resume
                .send(())
                .expect("the other refresh waits ahead of the gate");
            other
        });
        assert!(
            other.join().expect("the other refresh finishes"),
            "a refresh that waited for the batch must write its cards: the batch took them back"
        );
    });
    let serving_new = registry
        .global_generation()
        .eligible_for_model(
            "new-model",
            (None, None, None),
            None::<fn(Option<&ProviderType>) -> bool>,
        )
        .expect("fleet snapshot carries provider index")
        .count();
    assert_eq!(
        serving_new, 1,
        "the fleet index serves the cards of the refresh that waited"
    );
}

#[test]
fn atomic_batch_publishes_replacements_and_model_moves_once_at_end() {
    let registry = WorkerRegistry::<Counted>::new();
    let old_a = ready_worker("http://a:8000", "m");
    let old_b = ready_worker("http://b:8000", "m");
    let id_a = registry.register(Arc::clone(&old_a)).expect("register a");
    let id_b = registry.register(Arc::clone(&old_b)).expect("register b");

    let before_builds = BUILT.get();
    let before_model = registry.model_generation("m").expect("model m");
    let before_fleet = registry.global_generation();
    let new_a = ready_worker("http://a:8000", "m");
    let new_b = ready_worker("http://b:8000", "m");
    registry.batch_membership_atomic(2, || {
        assert!(registry.replace(&id_a, Arc::clone(&new_a)));
        let mid_model = registry.model_generation("m").expect("mid model");
        let mid_fleet = registry.global_generation();
        assert!(Arc::ptr_eq(&mid_model, &before_model));
        assert!(Arc::ptr_eq(&mid_fleet, &before_fleet));
        assert_eq!(BUILT.get() - before_builds, 0);
        assert!(registry.replace(&id_b, Arc::clone(&new_b)));
        assert_eq!(BUILT.get() - before_builds, 0);
    });
    assert_eq!(BUILT.get() - before_builds, 2, "one model and one fleet");
    let after_model = registry.model_generation("m").expect("after model");
    let after_fleet = registry.global_generation();
    assert_eq!(after_model.members().len(), 2);
    assert!(after_model.members().iter().any(|w| Arc::ptr_eq(w, &new_a)));
    assert!(after_model.members().iter().any(|w| Arc::ptr_eq(w, &new_b)));
    assert_eq!(after_fleet.members().len(), 2);
    assert!(after_fleet.members().iter().any(|w| Arc::ptr_eq(w, &new_a)));
    assert!(after_fleet.members().iter().any(|w| Arc::ptr_eq(w, &new_b)));

    let moved_b = ready_worker("http://b:8000", "n");
    let rebuilt_a = ready_worker("http://a:8000", "m");
    let added_c = ready_worker("http://c:8000", "m");
    registry.batch_membership_atomic(3, || {
        assert!(registry.replace(&id_a, Arc::clone(&rebuilt_a)));
        assert!(registry.replace(&id_b, Arc::clone(&moved_b)));
        let mid_m = registry.model_generation("m").expect("mid m");
        assert!(Arc::ptr_eq(&mid_m, &after_model));
        assert!(registry.model_generation("n").is_none());
        assert!(registry.register(Arc::clone(&added_c)).is_some());
    });
    let final_m = registry.model_generation("m").expect("final m");
    let final_n = registry.model_generation("n").expect("final n");
    assert_eq!(final_m.members().len(), 2);
    assert!(final_m.members().iter().any(|w| Arc::ptr_eq(w, &rebuilt_a)));
    assert!(final_m.members().iter().any(|w| Arc::ptr_eq(w, &added_c)));
    assert_eq!(final_n.members().len(), 1);
    assert!(Arc::ptr_eq(&final_n.members()[0], &moved_b));

    let refilled_n = ready_worker("http://d:8000", "n");
    registry.batch_membership_atomic(2, || {
        assert!(registry.remove(&id_b).is_some());
        assert!(Arc::ptr_eq(
            &registry.model_generation("n").expect("still stands"),
            &final_n
        ));
        assert_eq!(registry.indexed_model_count(), 2);
        assert!(registry.register(Arc::clone(&refilled_n)).is_some());
    });
    let n_after = registry.model_generation("n").expect("refilled n");
    assert_eq!(n_after.members().len(), 1);
    assert!(Arc::ptr_eq(&n_after.members()[0], &refilled_n));
    assert_eq!(registry.indexed_model_count(), 2);
}

#[test]
fn atomic_batch_defers_aliases_and_serializes_concurrent_writers() {
    use std::{
        panic::{catch_unwind, AssertUnwindSafe},
        sync::{mpsc, Arc as StdArc},
        thread,
        time::Duration,
    };

    use crate::test_support::{worker_with_model_aliases, Members};

    let registry = StdArc::new(WorkerRegistry::<Members>::new());
    let mut events = registry.subscribe_events();
    let w_a = worker_with_model_aliases("http://a:8000", "m", &["alias"], WorkerType::Regular);
    let w_b = ready_worker("http://b:8000", "m");
    let id_a = registry.register(Arc::clone(&w_a)).expect("register a");
    let id_b = registry.register(Arc::clone(&w_b)).expect("register b");
    while events.try_recv().is_ok() {}

    let (mid_tx, mid_rx) = mpsc::channel();
    let (go_tx, go_rx) = mpsc::channel();
    let before_m = registry.model_generation("m").expect("m");
    let before_fleet = registry.global_generation();

    let writer_reg = StdArc::clone(&registry);
    let probe_reg = StdArc::clone(&registry);
    let other_reg = StdArc::clone(&registry);
    let id_a_copy = id_a.clone();
    let id_b_copy = id_b.clone();

    thread::scope(|scope| {
        let batch = scope.spawn(move || {
            writer_reg.batch_membership_atomic(3, || {
                let rep_a = worker_with_model_aliases(
                    "http://a:8000",
                    "n",
                    &["alias"],
                    WorkerType::Regular,
                );
                assert!(writer_reg.replace(&id_a_copy, rep_a));
                assert_eq!(
                    writer_reg.resolve_model_alias("alias").as_deref(),
                    Some("m")
                );
                mid_tx.send(()).expect("signal mid batch");
                go_rx.recv_timeout(Duration::from_secs(10)).expect("resume");
                assert!(writer_reg.remove(&id_b_copy).is_some());
                assert!(writer_reg
                    .register(ready_worker("http://c:8000", "n"))
                    .is_some());
            });
        });

        mid_rx
            .recv_timeout(Duration::from_secs(10))
            .expect("paused");
        assert!(Arc::ptr_eq(
            &registry.model_generation("m").expect("m"),
            &before_m
        ));
        assert!(Arc::ptr_eq(&registry.global_generation(), &before_fleet));

        let status = scope.spawn(move || {
            probe_reg
                .transition_status(&id_b, WorkerStatus::NotReady)
                .expect("status transition");
        });
        status.join().expect("status finished without blocking");
        assert!(
            Arc::ptr_eq(&registry.global_generation(), &before_fleet),
            "status transition must not prematurely publish atomic batch"
        );
        assert!(events.try_recv().is_err());

        let (entered_tx, entered_rx) = mpsc::channel();
        let (done_tx, done_rx) = mpsc::channel();
        let concurrent = scope.spawn(move || {
            entered_tx.send(()).expect("entered");
            let id_d = other_reg
                .register(ready_worker("http://d:8000", "p"))
                .expect("register d");
            assert!(other_reg.model_generation("p").is_some());
            done_tx.send(id_d).expect("done");
        });
        entered_rx
            .recv_timeout(Duration::from_secs(10))
            .expect("concurrent writer started");
        assert!(
            done_rx.recv_timeout(Duration::from_millis(50)).is_err(),
            "concurrent writer waits until atomic batch finishes"
        );

        go_tx.send(()).expect("release batch");
        batch.join().expect("batch finished");
        let _id_d = done_rx
            .recv_timeout(Duration::from_secs(10))
            .expect("concurrent writer completed");
        concurrent.join().expect("concurrent thread joined");
    });

    assert!(registry.model_generation("m").is_none());
    assert_eq!(
        registry.model_generation("n").expect("n").members().len(),
        2
    );
    assert_eq!(
        registry.model_generation("p").expect("p").members().len(),
        1
    );
    assert_eq!(registry.resolve_model_alias("alias").as_deref(), Some("n"));

    let panicked = catch_unwind(AssertUnwindSafe(|| {
        registry.batch_membership_atomic(2, || {
            registry
                .register(ready_worker("http://e:8000", "q"))
                .expect("register e");
            panic!("simulated failure");
        });
    }));
    assert!(panicked.is_err());
    assert_eq!(
        registry.model_generation("q").expect("q").members().len(),
        1
    );
    assert!(registry
        .register(ready_worker("http://f:8000", "r"))
        .is_some());
    assert_eq!(
        registry.model_generation("r").expect("r").members().len(),
        1
    );
}

#[test]
fn atomic_batch_alias_handoff_never_exposes_none_during_flush() {
    use std::{
        sync::{mpsc, Arc as StdArc},
        thread,
        time::Duration,
    };

    use crate::test_support::{worker_with_model_aliases, Members};

    let registry = StdArc::new(WorkerRegistry::<Members>::new());
    let w_a = worker_with_model_aliases("http://a:8000", "m", &["alias"], WorkerType::Regular);
    let w_b = ready_worker("http://b:8000", "m");
    let id_a = registry.register(Arc::clone(&w_a)).expect("register a");
    let id_b = registry.register(Arc::clone(&w_b)).expect("register b");
    let before_m = registry.model_generation("m").expect("m");

    let (reached1_tx, reached1_rx) = mpsc::channel();
    let (resume1_tx, resume1_rx) = mpsc::channel();
    let (reached2_tx, reached2_rx) = mpsc::channel();
    let (resume2_tx, resume2_rx) = mpsc::channel();
    {
        let mut hooks = registry.transition_test_hooks.lock();
        hooks.after_atomic_model_flush = Some((reached1_tx, resume1_rx));
        hooks.before_atomic_empty_remove = Some((reached2_tx, resume2_rx));
    }

    let writer_reg = StdArc::clone(&registry);
    let rep_a = worker_with_model_aliases("http://a:8000", "n", &["alias"], WorkerType::Regular);
    let w_c = ready_worker("http://c:8000", "n");
    let rep_a_check = Arc::clone(&rep_a);
    let w_c_check = Arc::clone(&w_c);

    thread::scope(|scope| {
        let batch = scope.spawn(move || {
            writer_reg.batch_membership_atomic(3, || {
                assert!(writer_reg.replace(&id_a, rep_a));
                assert!(writer_reg.remove(&id_b).is_some());
                assert!(writer_reg.register(w_c).is_some());
            });
        });

        reached1_rx
            .recv_timeout(Duration::from_secs(10))
            .expect("paused after non-empty model flush");
        let mid1 = registry
            .model_generation("alias")
            .expect("alias must stay resolvable during atomic batch flush");
        assert!(
            Arc::ptr_eq(&mid1, &before_m),
            "before alias redirect, alias must still resolve to old generation"
        );
        resume1_tx.send(()).expect("resume to alias redirect");

        reached2_rx
            .recv_timeout(Duration::from_secs(10))
            .expect("paused after alias redirect, before empty model removal");
        let mid2 = registry
            .model_generation("alias")
            .expect("alias must stay resolvable after redirect before empty removal");
        let is_new = mid2.members().len() == 2
            && mid2.members().iter().any(|w| Arc::ptr_eq(w, &rep_a_check))
            && mid2.members().iter().any(|w| Arc::ptr_eq(w, &w_c_check));
        assert!(
            is_new,
            "after alias redirect, alias must resolve to new generation"
        );
        resume2_tx.send(()).expect("resume empty removal");
        batch.join().expect("batch finished");
    });

    assert!(registry.model_generation("m").is_none());
    let after = registry.model_generation("alias").expect("alias after");
    assert_eq!(after.members().len(), 2);
    assert!(after.members().iter().any(|w| Arc::ptr_eq(w, &rep_a_check)));
    assert!(after.members().iter().any(|w| Arc::ptr_eq(w, &w_c_check)));
}

#[test]
fn get_by_model_never_returns_unrelated_workers_after_alias_handoff() {
    use std::{
        sync::{mpsc, Arc as StdArc},
        thread,
        time::Duration,
    };

    use crate::test_support::{worker_with_model_aliases, Members};

    let registry = StdArc::new(WorkerRegistry::<Members>::new());
    let w_m =
        worker_with_model_aliases("http://alias-race-m:8000", "m", &["x"], WorkerType::Regular);
    let w_n =
        worker_with_model_aliases("http://alias-race-n:8000", "n", &["x"], WorkerType::Regular);
    let id_m = registry.register(Arc::clone(&w_m)).expect("register m");
    registry.register(Arc::clone(&w_n)).expect("register n");

    let (reached_tx, reached_rx) = mpsc::channel();
    let (resume_tx, resume_rx) = mpsc::channel();
    registry.transition_test_hooks.lock().after_alias_resolve = Some((reached_tx, resume_rx));

    let unrelated_m = ready_worker("http://alias-race-unrelated:8000", "m");
    let unrelated_check = Arc::clone(&unrelated_m);
    let reader_reg = StdArc::clone(&registry);
    let writer_reg = StdArc::clone(&registry);

    let got = thread::scope(|scope| {
        let reader = scope.spawn(move || reader_reg.get_by_model("x"));
        reached_rx
            .recv_timeout(Duration::from_secs(5))
            .expect("reader paused after alias lookup");

        let (writer_done_tx, writer_done_rx) = mpsc::channel();
        let writer = scope.spawn(move || {
            assert!(writer_reg.remove(&id_m).is_some());
            assert!(writer_reg.register(unrelated_m).is_some());
            let _ = writer_done_tx.send(());
        });

        let _ = writer_done_rx.recv_timeout(Duration::from_millis(50));
        resume_tx.send(()).expect("resume reader");

        let workers = reader.join().expect("reader finished");
        writer.join().expect("writer finished");
        workers
    });

    assert!(
        !got.iter().any(|w| Arc::ptr_eq(w, &unrelated_check)),
        "get_by_model(\"x\") must never return unrelated worker registered under old canonical m"
    );
    assert!(
        got.iter()
            .all(|w| Arc::ptr_eq(w, &w_m) || Arc::ptr_eq(w, &w_n)),
        "every worker returned for alias x must have actually served x"
    );

    let reg2 = StdArc::new(WorkerRegistry::<Members>::new());
    let w_m1 =
        worker_with_model_aliases("http://alias-ab-m1:8000", "m", &["x"], WorkerType::Regular);
    let w_n1 =
        worker_with_model_aliases("http://alias-ab-n1:8000", "n", &["x"], WorkerType::Regular);
    let id_m1 = reg2.register(Arc::clone(&w_m1)).expect("register m1");
    reg2.register(Arc::clone(&w_n1)).expect("register n1");
    let unrelated_m2 = ready_worker("http://alias-ab-m2:8000", "m");
    let unrelated_m2_check = Arc::clone(&unrelated_m2);

    let (r1_tx, r1_rx) = mpsc::channel();
    let (go1_tx, go1_rx) = mpsc::channel();
    reg2.transition_test_hooks.lock().after_atomic_model_flush = Some((r1_tx, go1_rx));

    let batch_reg = StdArc::clone(&reg2);
    thread::scope(|scope| {
        let writer = scope.spawn(move || {
            batch_reg.batch_membership_atomic(2, || {
                assert!(batch_reg.remove(&id_m1).is_some());
                assert!(batch_reg.register(unrelated_m2).is_some());
            });
        });

        r1_rx
            .recv_timeout(Duration::from_secs(5))
            .expect("paused after atomic model flush");
        let mid = reg2.get_by_model("x");
        assert!(
            !mid.iter().any(|w| Arc::ptr_eq(w, &unrelated_m2_check)),
            "atomic batch flush must not expose unrelated worker under m before alias x redirects"
        );
        go1_tx.send(()).expect("resume batch");
        writer.join().expect("batch finished");
    });

    let after = reg2.get_by_model("x");
    assert_eq!(after.len(), 1);
    assert!(Arc::ptr_eq(&after[0], &w_n1));
}

#[test]
fn atomic_alias_handoff_to_deferred_target_never_exposes_old_target_workers() {
    use std::{
        sync::{mpsc, Arc as StdArc},
        thread,
        time::Duration,
    };

    use crate::test_support::{worker_with_model_aliases, Members};

    let registry = StdArc::new(WorkerRegistry::<Members>::new());
    let old_a = worker_with_model_aliases(
        "http://def-handoff-a:8000",
        "m",
        &["x"],
        WorkerType::Regular,
    );
    let old_b = worker_with_model_aliases(
        "http://def-handoff-b:8000",
        "n",
        &["y"],
        WorkerType::Regular,
    );
    let id_a = registry.register(Arc::clone(&old_a)).expect("register a");
    let id_b = registry.register(Arc::clone(&old_b)).expect("register b");

    let (r1_tx, r1_rx) = mpsc::channel();
    let (g1_tx, g1_rx) = mpsc::channel();
    let (r2_tx, r2_rx) = mpsc::channel();
    let (g2_tx, g2_rx) = mpsc::channel();
    {
        let mut hooks = registry.transition_test_hooks.lock();
        hooks.after_atomic_model_flush = Some((r1_tx, g1_rx));
        hooks.before_atomic_empty_remove = Some((r2_tx, g2_rx));
    }

    let new_a = worker_with_model_aliases(
        "http://def-handoff-a:8000",
        "n",
        &["x"],
        WorkerType::Regular,
    );
    let new_b = ready_worker("http://def-handoff-b:8000", "p");
    let new_a_check = Arc::clone(&new_a);
    let new_b_check = Arc::clone(&new_b);
    let writer_reg = StdArc::clone(&registry);

    thread::scope(|scope| {
        let batch = scope.spawn(move || {
            writer_reg.batch_membership_atomic(2, || {
                assert!(writer_reg.replace(&id_a, new_a));
                assert!(writer_reg.replace(&id_b, new_b));
            });
        });

        r1_rx
            .recv_timeout(Duration::from_secs(5))
            .expect("paused at after_atomic_model_flush");
        let x_hook1 = registry.get_by_model("x");
        assert_eq!(x_hook1.len(), 1);
        assert!(
            Arc::ptr_eq(&x_hook1[0], &old_a),
            "at after_atomic_model_flush, alias x must resolve to old A"
        );
        let y_hook1 = registry.get_by_model("y");
        assert_eq!(y_hook1.len(), 1);
        assert!(
            Arc::ptr_eq(&y_hook1[0], &old_b),
            "at after_atomic_model_flush, alias y must resolve to old B"
        );
        g1_tx.send(()).expect("resume to alias reconcile");

        r2_rx
            .recv_timeout(Duration::from_secs(5))
            .expect("paused at before_atomic_empty_remove");
        let x_hook2 = registry.get_by_model("x");
        assert!(
            !x_hook2.iter().any(|w| Arc::ptr_eq(w, &old_b)),
            "at before_atomic_empty_remove, alias x must never return old B (which only served y)"
        );
        assert_eq!(x_hook2.len(), 1);
        assert!(
            Arc::ptr_eq(&x_hook2[0], &old_a) || Arc::ptr_eq(&x_hook2[0], &new_a_check),
            "at before_atomic_empty_remove, alias x must resolve to a worker serving x"
        );
        let canonical = registry
            .resolve_model_alias("x")
            .expect("at before_atomic_empty_remove, alias x must still resolve");
        let by_canonical = registry.get_by_model(&canonical);
        assert!(
            !by_canonical.iter().any(|w| Arc::ptr_eq(w, &old_b)),
            "at before_atomic_empty_remove, resolve_model_alias + get_by_model must never return old B"
        );
        assert_eq!(by_canonical.len(), 1);
        assert!(
            Arc::ptr_eq(&by_canonical[0], &old_a) || Arc::ptr_eq(&by_canonical[0], &new_a_check),
            "resolve_model_alias + get_by_model must resolve to a worker serving x"
        );
        assert!(
            registry.get_by_model("y").is_empty(),
            "at before_atomic_empty_remove, dropped alias y must be empty"
        );
        g2_tx.send(()).expect("resume deferred install");
        batch.join().expect("batch finished");
    });

    let x_after = registry.get_by_model("x");
    assert_eq!(x_after.len(), 1);
    assert!(Arc::ptr_eq(&x_after[0], &new_a_check));
    let n_after = registry.get_by_model("n");
    assert_eq!(n_after.len(), 1);
    assert!(Arc::ptr_eq(&n_after[0], &new_a_check));
    let p_after = registry.get_by_model("p");
    assert_eq!(p_after.len(), 1);
    assert!(Arc::ptr_eq(&p_after[0], &new_b_check));
    assert!(registry.get_by_model("m").is_empty());
    assert!(registry.get_by_model("y").is_empty());

    // Mutual swap between two deferred models: neither direct nor router-style lookup exposes old target.
    let swap_reg = StdArc::new(WorkerRegistry::<Members>::new());
    let sw_old_a = worker_with_model_aliases(
        "http://swap-handoff-a:8000",
        "m",
        &["x"],
        WorkerType::Regular,
    );
    let sw_old_b = worker_with_model_aliases(
        "http://swap-handoff-b:8000",
        "n",
        &["y"],
        WorkerType::Regular,
    );
    let sw_id_a = swap_reg.register(Arc::clone(&sw_old_a)).expect("reg a");
    let sw_id_b = swap_reg.register(Arc::clone(&sw_old_b)).expect("reg b");
    let (sr_tx, sr_rx) = mpsc::channel();
    let (sg_tx, sg_rx) = mpsc::channel();
    swap_reg
        .transition_test_hooks
        .lock()
        .before_atomic_empty_remove = Some((sr_tx, sg_rx));
    let sw_new_a = worker_with_model_aliases(
        "http://swap-handoff-a:8000",
        "m",
        &["y"],
        WorkerType::Regular,
    );
    let sw_new_b = worker_with_model_aliases(
        "http://swap-handoff-b:8000",
        "n",
        &["x"],
        WorkerType::Regular,
    );
    let sw_new_a_check = Arc::clone(&sw_new_a);
    let sw_new_b_check = Arc::clone(&sw_new_b);
    let sw_writer = StdArc::clone(&swap_reg);
    thread::scope(|scope| {
        let batch = scope.spawn(move || {
            sw_writer.batch_membership_atomic(2, || {
                assert!(sw_writer.replace(&sw_id_a, sw_new_a));
                assert!(sw_writer.replace(&sw_id_b, sw_new_b));
            });
        });
        sr_rx
            .recv_timeout(Duration::from_secs(5))
            .expect("paused during mutual deferred swap");
        let x_target = swap_reg.resolve_model_alias("x");
        let x_via_router = swap_reg.get_by_model(x_target.as_deref().unwrap_or("x"));
        assert!(
            !x_via_router.iter().any(|w| Arc::ptr_eq(w, &sw_old_b)),
            "mutual deferred swap must never expose old B via resolve_model_alias + get_by_model"
        );
        assert_eq!(x_via_router.len(), 1);
        assert!(Arc::ptr_eq(&x_via_router[0], &sw_new_b_check));
        sg_tx.send(()).expect("resume swap");
        batch.join().expect("swap finished");
    });
    assert_eq!(swap_reg.resolve_model_alias("x").as_deref(), Some("n"));
    assert_eq!(swap_reg.resolve_model_alias("y").as_deref(), Some("m"));
    assert!(Arc::ptr_eq(&swap_reg.get_by_model("x")[0], &sw_new_b_check));
    assert!(Arc::ptr_eq(&swap_reg.get_by_model("y")[0], &sw_new_a_check));
}

#[test]
fn atomic_alias_handoff_remove_both_and_register_deferred_target_never_exposes_old_worker() {
    use std::{
        sync::{mpsc, Arc as StdArc},
        thread,
        time::Duration,
    };

    use crate::test_support::{worker_with_model_aliases, Members};

    let registry = StdArc::new(WorkerRegistry::<Members>::new());
    let old_m = worker_with_model_aliases("http://rm-reg-m:8000", "m", &["x"], WorkerType::Regular);
    let old_n = worker_with_model_aliases("http://rm-reg-n:8000", "n", &["y"], WorkerType::Regular);
    let id_m = registry.register(Arc::clone(&old_m)).expect("register m");
    let id_n = registry.register(Arc::clone(&old_n)).expect("register n");

    let (r1_tx, r1_rx) = mpsc::channel();
    let (g1_tx, g1_rx) = mpsc::channel();
    let (r2_tx, r2_rx) = mpsc::channel();
    let (g2_tx, g2_rx) = mpsc::channel();
    {
        let mut hooks = registry.transition_test_hooks.lock();
        hooks.after_atomic_model_flush = Some((r1_tx, g1_rx));
        hooks.before_atomic_empty_remove = Some((r2_tx, g2_rx));
    }

    let new_n =
        worker_with_model_aliases("http://rm-reg-new-n:8000", "n", &["x"], WorkerType::Regular);
    let new_n_check = Arc::clone(&new_n);
    let writer_reg = StdArc::clone(&registry);

    thread::scope(|scope| {
        let batch = scope.spawn(move || {
            writer_reg.batch_membership_atomic(3, || {
                assert!(writer_reg.remove(&id_m).is_some());
                assert!(writer_reg.remove(&id_n).is_some());
                assert!(writer_reg.register(new_n).is_some());
            });
        });

        r1_rx
            .recv_timeout(Duration::from_secs(5))
            .expect("paused at after_atomic_model_flush");
        let x_hook1 = registry.get_by_model("x");
        assert_eq!(x_hook1.len(), 1);
        assert!(Arc::ptr_eq(&x_hook1[0], &old_m));
        let y_hook1 = registry.get_by_model("y");
        assert_eq!(y_hook1.len(), 1);
        assert!(Arc::ptr_eq(&y_hook1[0], &old_n));
        g1_tx.send(()).expect("resume to alias reconcile");

        r2_rx
            .recv_timeout(Duration::from_secs(5))
            .expect("paused at before_atomic_empty_remove");
        let x_hook2 = registry.get_by_model("x");
        assert!(
            !x_hook2.iter().any(|w| Arc::ptr_eq(w, &old_n)),
            "get_by_model(\"x\") must never return old y-only worker under deferred target n"
        );
        assert_eq!(x_hook2.len(), 1);
        assert!(
            Arc::ptr_eq(&x_hook2[0], &old_m) || Arc::ptr_eq(&x_hook2[0], &new_n_check),
            "get_by_model(\"x\") must resolve to a worker that served x"
        );
        let resolved = registry.resolve_model_alias("x");
        let by_resolved = registry.get_by_model(resolved.as_deref().unwrap_or("x"));
        assert!(
            !by_resolved.iter().any(|w| Arc::ptr_eq(w, &old_n)),
            "resolve_model_alias + get_by_model must never return old y-only worker"
        );
        assert_eq!(by_resolved.len(), 1);
        assert!(Arc::ptr_eq(&by_resolved[0], &old_m) || Arc::ptr_eq(&by_resolved[0], &new_n_check));
        assert!(registry.get_by_model("y").is_empty());
        g2_tx.send(()).expect("resume deferred install");
        batch.join().expect("batch finished");
    });

    let x_after = registry.get_by_model("x");
    assert_eq!(x_after.len(), 1);
    assert!(Arc::ptr_eq(&x_after[0], &new_n_check));
    let n_after = registry.get_by_model("n");
    assert_eq!(n_after.len(), 1);
    assert!(Arc::ptr_eq(&n_after[0], &new_n_check));
    assert!(registry.get_by_model("m").is_empty());
    assert!(registry.get_by_model("y").is_empty());
}

#[test]
fn resolve_model_generation_uses_registry_alias_ownership_including_pinned_handoffs() {
    use std::time::Duration;

    use crate::{
        realtime::{
            NativeRealtimeCapabilities, RealtimeAudioEncoding, RealtimeAudioFormat,
            RealtimeOperation, RealtimeSessionLimits, RealtimeTurnDetection,
            REALTIME_NATIVE_CAPABILITIES_LABEL, REALTIME_PROTOCOL_VERSION,
        },
        registry::RoutingSnapshot,
        test_support::BasicWorkerBuilder,
        worker::WorkerModels,
    };

    let make_caps = |model: &str| {
        let pcm = RealtimeAudioFormat {
            encoding: RealtimeAudioEncoding::PcmS16le,
            sample_rate_hz: 16_000,
            channels: 1,
        };
        NativeRealtimeCapabilities {
            protocol_version: REALTIME_PROTOCOL_VERSION,
            min_protocol_version: REALTIME_PROTOCOL_VERSION,
            max_protocol_version: REALTIME_PROTOCOL_VERSION,
            engine: "vllm".to_owned(),
            model_id: model.to_owned(),
            model_revision: String::new(),
            operations: vec![RealtimeOperation::Transcription],
            supported_input_formats: vec![pcm],
            native_input_format: pcm,
            supported_turn_detection: vec![RealtimeTurnDetection::Manual],
            max_sessions: 4,
            data_parallel_size: 1,
            available_dp_ranks: vec![0],
            limits: RealtimeSessionLimits::default(),
            emits_provisional_partials: false,
            supports_language_hint: false,
            supports_prompt_hint: false,
            emits_pre_commit_partials: false,
            segment_duration_ms: None,
        }
        .encode_label()
        .expect("valid caps")
    };

    let registry = WorkerRegistry::<RoutingSnapshot>::new();
    let worker_b: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new("grpc://b:50051")
            .connection_mode(ConnectionMode::Grpc)
            .models(WorkerModels::Single(Box::new(ModelCard::new("B"))))
            .status(WorkerStatus::Ready)
            .build(),
    );
    registry.register(worker_b).expect("register B");
    let worker_a_native: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new("grpc://a-native:50051")
            .connection_mode(ConnectionMode::Grpc)
            .models(WorkerModels::Single(Box::new(
                ModelCard::new("A").with_alias("B"),
            )))
            .label(REALTIME_NATIVE_CAPABILITIES_LABEL, make_caps("A"))
            .status(WorkerStatus::Ready)
            .build(),
    );
    registry.register(worker_a_native).expect("register A");
    let (canon_a, snap_a) = registry.resolve_model_generation("A").expect("A resolves");
    assert_eq!(canon_a.as_ref(), "A");
    assert!(snap_a.native_realtime_view("A").is_some());
    assert!(
        snap_a.native_realtime_view("B").is_none(),
        "rejected alias B must not be authorized by A's snapshot"
    );
    let (canon_b, snap_b) = registry.resolve_model_generation("B").expect("B resolves");
    assert_eq!(canon_b.as_ref(), "B");
    assert!(snap_b.native_realtime_view(&canon_b).is_none());

    let worker_a_peer: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new("http://a-peer:8000")
            .connection_mode(ConnectionMode::Http)
            .models(WorkerModels::Single(Box::new(
                ModelCard::new("A").with_alias("peer-alias"),
            )))
            .status(WorkerStatus::Ready)
            .build(),
    );
    registry.register(worker_a_peer).expect("register A peer");
    let (canon_peer, snap_peer) = registry
        .resolve_model_generation("peer-alias")
        .expect("peer alias resolves");
    assert_eq!(canon_peer.as_ref(), "A");
    let view = snap_peer
        .native_realtime_view(&canon_peer)
        .expect("native view via non-native peer alias");
    assert_eq!(view.worker_count(), 1);

    let old_m: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new("grpc://swap-m:50051")
            .connection_mode(ConnectionMode::Grpc)
            .models(WorkerModels::Single(Box::new(
                ModelCard::new("m").with_alias("x"),
            )))
            .label(REALTIME_NATIVE_CAPABILITIES_LABEL, make_caps("m"))
            .status(WorkerStatus::Ready)
            .build(),
    );
    let old_n: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new("grpc://swap-n:50051")
            .connection_mode(ConnectionMode::Grpc)
            .models(WorkerModels::Single(Box::new(
                ModelCard::new("n").with_alias("y"),
            )))
            .status(WorkerStatus::Ready)
            .build(),
    );
    let id_m = registry.register(old_m).expect("register old m");
    let id_n = registry.register(old_n).expect("register old n");
    let new_m: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new("grpc://swap-m:50051")
            .connection_mode(ConnectionMode::Grpc)
            .models(WorkerModels::Single(Box::new(
                ModelCard::new("m").with_alias("y"),
            )))
            .status(WorkerStatus::Ready)
            .build(),
    );
    let new_n: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new("grpc://swap-n:50051")
            .connection_mode(ConnectionMode::Grpc)
            .models(WorkerModels::Single(Box::new(
                ModelCard::new("n").with_alias("x"),
            )))
            .label(REALTIME_NATIVE_CAPABILITIES_LABEL, make_caps("n"))
            .status(WorkerStatus::Ready)
            .build(),
    );
    let new_n_check = Arc::clone(&new_n);

    let (r_tx, r_rx) = mpsc::channel();
    let (g_tx, g_rx) = mpsc::channel();
    registry
        .transition_test_hooks
        .lock()
        .before_atomic_empty_remove = Some((r_tx, g_rx));
    std::thread::scope(|scope| {
        let reg = &registry;
        let handle = scope.spawn(move || {
            reg.batch_membership_atomic(2, || {
                assert!(reg.replace(&id_m, new_m));
                assert!(reg.replace(&id_n, new_n));
            });
        });
        r_rx.recv_timeout(Duration::from_secs(5))
            .expect("paused during pinned alias handoff");
        assert!(
            registry.resolve_model_alias("x").is_none(),
            "resolve_model_alias returns None while x is pinned"
        );
        let (canon_x, snap_x) = registry
            .resolve_model_generation("x")
            .expect("resolve_model_generation resolves pinned x");
        assert_eq!(canon_x.as_ref(), "n");
        let view_x = snap_x
            .native_realtime_view(&canon_x)
            .expect("pinned generation serves native realtime under canonical n");
        assert_eq!(view_x.worker_count(), 1);
        assert!(Arc::ptr_eq(&view_x.workers()[0], &new_n_check));
        g_tx.send(()).expect("resume handoff");
        handle.join().expect("handoff complete");
    });
}

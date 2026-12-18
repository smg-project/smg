//! Model losses belong to an id. A worker can lose a model while another under that id
//! still names it. If the id itself leaves, its leave covers all models.

use std::sync::Arc;

use parking_lot::Mutex;
use smg_worker::{
    identity::{basic::Worker, builder::BasicWorkerBuilder},
    model_card::ModelCard,
    registry::{event::WorkerEvent, WorkerId as ObjectId},
    test_support::{no_health_check, ready_worker},
};
use tokio::sync::broadcast::{self, error::RecvError, Receiver, Sender};

use super::{
    drain, flood, following, handed, id, in_id_order, object, register, registered, registry,
    remove, removed, replaced, started, told, url, Follow, Members, Registry, Stating, MODEL,
};
use crate::{
    document::spec::{AppliedSpec, PolicySpec},
    engine::{
        decision_engine::DecisionEngine,
        in_process::{
            lists::PublishedList,
            single::tests::{decided, keyed_by_block, pool, request, Asks},
            InProcess,
        },
        prompt_hashes::HashSeeds,
        view::WorkerId,
    },
};

fn serves(registry: &Registry, at: usize, model: &str) {
    let standing = object(registry, at);
    assert!(registry.replace(&standing, ready_worker(&url(at), model)));
}

fn of_models(at: usize, models: &[&str]) -> Arc<dyn Worker> {
    let cards: Vec<ModelCard> = models.iter().copied().map(ModelCard::new).collect();
    let built = <BasicWorkerBuilder>::new(url(at)).models(cards);
    Arc::new(built.health_config(no_health_check()).build())
}

#[test]
fn a_model_is_told_left_once_no_worker_held_under_its_id_names_it() {
    for (first, second) in [(0, 1), (1, 0)] {
        let registry = registry(1);
        let host = Stating::over(&registry);
        host.state(0, 7);
        host.state(1, 7);
        let (engine, heard, mut follow) = following(&host);
        let one_id = WorkerId(7);
        assert_eq!(told(&heard), [("joined", one_id)]);

        register(&registry, 1);
        drain(&engine, &mut follow);
        let next_life = [("left", one_id), ("joined", one_id)];
        assert_eq!(told(&heard), next_life);

        serves(&registry, first, "model-b");
        drain(&engine, &mut follow);
        assert_eq!(told(&heard), [], "worker {second} names the model");

        serves(&registry, second, "model-b");
        drain(&engine, &mut follow);
        let left = [("left a model", one_id)];
        assert_eq!(told(&heard), left, "worker {second} left it too");
    }
}

/// `None` simulates a panic reading models. No later event will recover this loss.
#[test]
fn a_worker_the_follow_keeps_no_models_of_keeps_no_model_for_its_id() {
    let registry = registry(2);
    let host = Stating::over(&registry);
    host.state(0, 7);
    host.state(1, 7);
    let (engine, heard, mut follow) = following(&host);
    let _ = told(&heard);
    let unknown = follow.workers.get_mut(&object(&registry, 1));
    unknown.expect("a worker held").models = None;

    serves(&registry, 0, "model-b");
    drain(&engine, &mut follow);
    assert_eq!(told(&heard), [("left a model", WorkerId(7))]);
}

/// Group losses by id. Include the losing worker in the check only if still held under that id.
#[test]
fn an_id_left_the_models_no_worker_held_under_it_names() {
    let registry = registry(1);
    for (at, model) in [(1, "model-b"), (2, "model-c"), (3, MODEL)] {
        let another = registry.register(ready_worker(&url(at), model));
        another.expect("a free address");
    }
    let host = Stating::over(&registry);
    for (at, id) in [(0, 7), (1, 7), (2, 7), (3, 8)] {
        host.state(at, id);
    }
    let (_engine, _heard, mut follow) = following(&host);
    let [first, second, third, fourth] = [0, 1, 2, 3].map(|at| object(&registry, at));
    let (shared, own, unheld) = (WorkerId(7), WorkerId(8), WorkerId(9));
    let named = |models: &[&str]| models.iter().copied().map(String::from).collect::<Vec<_>>();
    let lost = || named(&[MODEL, "model-b", "model-c", "model-d"]);
    let left = |follow: &mut Follow, id, by: Option<&ObjectId>, lost| {
        follow.lost.push((id, by.cloned(), lost));
        follow.left()
    };

    let answer = left(&mut follow, shared, Some(&first), lost());
    assert_eq!(answer, [(shared, named(&["model-d"]))]);
    let answer = left(&mut follow, shared, None, lost());
    assert_eq!(answer, [(shared, named(&["model-d"]))]);
    let answer = left(&mut follow, own, Some(&fourth), lost());
    assert_eq!(answer, [(own, named(&["model-b", "model-c", "model-d"]))]);
    let answer = left(&mut follow, own, Some(&second), named(&["model-b"]));
    let of_own = [(own, named(&["model-b"]))];
    assert_eq!(answer, of_own, "the second names it under another id");
    assert_eq!(left(&mut follow, unheld, None, lost()), []);

    follow
        .workers
        .get_mut(&third)
        .expect("a worker held")
        .models = None;
    let answer = left(&mut follow, shared, Some(&first), lost());
    assert_eq!(answer, [(shared, named(&["model-c", "model-d"]))]);

    follow
        .lost
        .push((shared, Some(second), named(&[MODEL, "model-x"])));
    follow.lost.push((own, Some(fourth), named(&["model-y"])));
    let answer = left(
        &mut follow,
        shared,
        Some(&first),
        named(&["model-x", "model-z"]),
    );
    let of_shared = named(&["model-x", "model-z"]);
    assert_eq!(answer, [(shared, of_shared), (own, named(&["model-y"]))]);
    assert!(follow.lost.is_empty(), "the answer empties the list");
}

/// Both registration and replacement can reach the follow before the prior removal.
#[test]
fn the_removal_of_one_of_an_ids_two_workers_tells_the_models_it_alone_named() {
    let registry = registry(0);
    let (engine, heard, mut follow) = following(&registry);
    let (first, next) = (ObjectId::new(), ObjectId::new());
    let (earlier, later) = (ready_worker(&url(0), MODEL), ready_worker(&url(0), MODEL));
    assert!(engine.tells(&mut follow, Ok(registered(&first, &earlier))));
    assert!(engine.tells(&mut follow, Ok(registered(&next, &later))));
    let _ = told(&heard);

    let another = ready_worker(&url(0), "model-b");
    assert!(engine.tells(&mut follow, Ok(replaced(&next, &later, &another))));
    assert_eq!(told(&heard), [], "the earlier worker names the model");

    assert!(engine.tells(&mut follow, Ok(removed(&first, &earlier))));
    assert_eq!(told(&heard), [("left a model", id(0))]);
}

/// The second change triggers the loss, after the join if the id changes second.
#[test]
fn a_worker_given_another_id_takes_the_models_it_alone_named_from_the_id_it_leaves() {
    for way in ["the model first", "the id first", "a whole read"] {
        let registry = registry(2);
        let host = Stating::over(&registry);
        host.state(0, 7);
        host.state(1, 7);
        let (engine, heard, mut follow) = following(&host);
        let _ = told(&heard);
        let another_model = || serves(&registry, 0, "model-b");
        let another_id = || {
            host.state(1, 8);
            serves(&registry, 1, MODEL);
        };
        let (left, joined) = (("left a model", WorkerId(7)), ("joined", WorkerId(8)));

        match way {
            "the model first" => {
                another_model();
                drain(&engine, &mut follow);
                assert_eq!(told(&heard), [], "worker 1 names the model");
                another_id();
                drain(&engine, &mut follow);
                assert_eq!(told(&heard), [joined, left]);
            }
            "the id first" => {
                another_id();
                drain(&engine, &mut follow);
                assert_eq!(told(&heard), [joined], "worker 0 names the model");
                another_model();
                drain(&engine, &mut follow);
                assert_eq!(told(&heard), [left]);
            }
            _ => {
                another_model();
                another_id();
                flood(&registry, 0);
                drain(&engine, &mut follow);
                assert_eq!(in_id_order(told(&heard)), [left, joined]);
            }
        }
    }
}

/// With state inherited under the same id, a whole read reports losses before standing ids.
#[test]
fn a_whole_read_tells_the_models_a_replacement_it_finds_took() {
    let registry = registry(2);
    let (engine, heard, mut follow) = following(&registry);
    let _ = told(&heard);

    serves(&registry, 0, "model-b");
    flood(&registry, 1);
    drain(&engine, &mut follow);
    let words = std::mem::take(&mut *heard.lock());
    let said: Vec<&str> = words.iter().map(|&(word, ..)| word).collect();
    assert_eq!(said, ["left a model", "standing", "standing"]);
    assert_eq!(words[0].1, id(0));
}

#[test]
fn a_whole_read_tells_two_models_a_replacement_took_in_one_word() {
    let registry = registry(0);
    let three = of_models(0, &[MODEL, "model-b", "model-c"]);
    registry.register(three).expect("a free address");
    register(&registry, 1);
    let (engine, heard, mut follow) = following(&registry);
    let _ = told(&heard);

    serves(&registry, 0, "model-c");
    flood(&registry, 1);
    drain(&engine, &mut follow);
    let words = std::mem::take(&mut *heard.lock());
    assert_eq!(words[0], ("left models", id(0), 0b011));
    assert_eq!(words.len(), 3, "one word, then the two ids that stand");
}

/// Fresh state under the same registry id starts a new life, even if the event was lost.
#[test]
fn a_whole_read_tells_a_next_life_of_another_model_a_leave_and_a_join_alone() {
    /// Only whole reads expose changes to `standing`.
    struct Handing {
        words: Sender<WorkerEvent>,
        standing: Mutex<Vec<(ObjectId, Arc<dyn Worker>)>>,
    }
    impl Members for Handing {
        fn events(&self) -> Receiver<WorkerEvent> {
            self.words.subscribe()
        }

        fn standing(&self) -> Vec<(ObjectId, Arc<dyn Worker>)> {
            self.standing.lock().clone()
        }
    }
    let object = ObjectId::new();
    let host = Arc::new(Handing {
        words: broadcast::channel(4).0,
        standing: Mutex::new(vec![(object.clone(), ready_worker(&url(0), MODEL))]),
    });
    let (engine, heard, mut follow) = following(&host);
    assert_eq!(told(&heard), [("joined", id(0))]);

    *host.standing.lock() = vec![(object, ready_worker(&url(0), "model-b"))];
    assert!(engine.tells(&mut follow, Err(RecvError::Lagged(1))));
    assert_eq!(told(&heard), [("left", id(0)), ("joined", id(0))]);
}

/// For the old object, an event uses its cards when handled. A whole read uses the saved cards.
#[test]
fn a_whole_read_judges_a_replacement_by_the_models_named_where_the_worker_was_taken() {
    let cards = |both: bool| {
        let both = both.then(|| ModelCard::new("model-b"));
        [ModelCard::new(MODEL)].into_iter().chain(both).collect()
    };
    for (gained, found) in [(true, false), (true, true), (false, false), (false, true)] {
        let registry = registry(0);
        let taken: Vec<ModelCard> = cards(!gained);
        let built = <BasicWorkerBuilder>::new(url(0)).models(taken);
        let worker = Arc::new(built.health_config(no_health_check()).build()) as Arc<dyn Worker>;
        registry
            .register(Arc::clone(&worker))
            .expect("a free address");
        let (engine, heard, mut follow) = following(&registry);
        let _ = told(&heard);

        // Only the event reports `model-b` lost after a gain. Only the read does after a drop.
        assert!(registry.refresh_models(&worker, cards(gained)));
        serves(&registry, 0, MODEL);
        if found {
            flood(&registry, 0);
        }
        drain(&engine, &mut follow);
        let words = std::mem::take(&mut *heard.lock());
        let left: Vec<_> = words
            .iter()
            .filter(|(word, ..)| *word != "standing")
            .collect();
        let told_left = [&("left models", id(0), 0b010)];
        let expected: &[_] = if gained == found { &[] } else { &told_left };
        assert_eq!(left, expected, "gained in place: {gained}; found: {found}");
    }
}

#[test]
fn a_whole_read_tells_a_model_left_once_no_worker_held_under_its_id_names_it() {
    let registry = registry(2);
    let host = Stating::over(&registry);
    host.state(0, 7);
    host.state(1, 7);
    let (engine, heard, mut follow) = following(&host);
    let _ = told(&heard);

    serves(&registry, 0, "model-b");
    drain(&engine, &mut follow);
    assert_eq!(told(&heard), [], "worker 1 names the model");

    serves(&registry, 1, "model-b");
    flood(&registry, 0);
    drain(&engine, &mut follow);
    assert_eq!(told(&heard), [("left a model", WorkerId(7))]);
}

/// Visit order must not affect losses when workers exchange models or both lose one.
#[test]
fn a_whole_read_judges_an_ids_workers_as_the_read_leaves_them() {
    let (left, gone) = (("left a model", WorkerId(7)), ("left", WorkerId(7)));
    let ways: [(&str, &[(&str, WorkerId)]); 4] = [
        ("gone, and its model named", &[]),
        ("gone, and its model dropped", &[left]),
        ("both gone", &[gone]),
        ("exchanged", &[]),
    ];
    for (way, words) in ways {
        let registry = registry(1);
        let both = [MODEL, "model-b"];
        let second: &[&str] = match way {
            "gone, and its model dropped" => &both,
            _ => &both[1..],
        };
        let second = registry.register(of_models(1, second));
        second.expect("a free address");
        register(&registry, 2);
        let host = Stating::over(&registry);
        host.state(0, 7);
        host.state(1, 7);
        let (engine, heard, mut follow) = following(&host);
        let _ = told(&heard);

        let standing = object(&registry, 1);
        match way {
            "gone, and its model named" => {
                remove(&registry, 0);
                assert!(registry.replace(&standing, of_models(1, &both)));
            }
            "gone, and its model dropped" => {
                remove(&registry, 0);
                serves(&registry, 1, "model-b");
            }
            "both gone" => {
                remove(&registry, 0);
                remove(&registry, 1);
            }
            _ => {
                serves(&registry, 0, "model-b");
                serves(&registry, 1, MODEL);
            }
        }
        flood(&registry, 2);
        drain(&engine, &mut follow);
        assert_eq!(told(&heard), words, "{way}");
    }
}

/// A host panic can interrupt a read after a record changes but before stages hear the loss.
#[test]
fn a_loss_the_follow_kept_is_told_behind_the_next_word_or_read() {
    for read in [false, true] {
        let registry = registry(2);
        let (engine, heard, mut follow) = following(&registry);
        serves(&registry, 0, "model-b");
        drain(&engine, &mut follow);
        let _ = told(&heard);
        let kept = (id(0), Some(object(&registry, 0)), vec![MODEL.to_owned()]);
        follow.lost.push(kept);

        register(&registry, 2);
        if read {
            flood(&registry, 1);
        }
        drain(&engine, &mut follow);
        let words = std::mem::take(&mut *heard.lock());
        let said: Vec<_> = words.iter().map(|&(word, id, _)| (word, id)).collect();
        let owed = [("joined", id(2)), ("left a model", id(0))];
        assert_eq!(said[..2], owed, "by a whole read: {read}");
        assert_eq!(said.len(), if read { 5 } else { 2 }, "the ids that stand");
        assert!(follow.lost.is_empty());
    }
}

/// Recheck pending losses against the records at notification time.
#[test]
fn a_loss_the_follow_kept_is_told_no_more_once_its_worker_names_the_model_again() {
    let registry = registry(2);
    let (engine, heard, mut follow) = following(&registry);
    let _ = told(&heard);
    let kept = (id(0), Some(object(&registry, 0)), vec![MODEL.to_owned()]);

    follow.lost.push(kept.clone());
    serves(&registry, 0, MODEL);
    flood(&registry, 1);
    drain(&engine, &mut follow);
    assert_eq!(told(&heard), [], "found with the model again");
    assert!(follow.lost.is_empty());

    serves(&registry, 0, "model-b");
    drain(&engine, &mut follow);
    assert_eq!(told(&heard), [("left a model", id(0))]);
    follow.lost.push(kept);
    serves(&registry, 0, MODEL);
    drain(&engine, &mut follow);
    let words = std::mem::take(&mut *heard.lock());
    assert_eq!(words, [("left models", id(0), 0b010)]);
}

/// Prefixes are keyed by id and may have gone to the worker that stopped serving the model.
#[test]
fn the_records_forget_an_id_where_one_of_its_two_workers_left_a_model() {
    let mut document = PolicySpec::preset("cache_aware").expect("a built-in preset");
    document.generation = 1;
    let spec = AppliedSpec::validate(&keyed_by_block(document)).expect("the document validates");
    let engine = InProcess::new(spec);
    let registry = registry(16);
    let host = Stating::over(&registry);
    for at in 0..8 {
        host.state(8 + at, id(at).0);
    }
    engine.set_registry(handed(&host));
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
    let serve = |model: &str| {
        for at in 8..16 {
            serves(&registry, at, model);
        }
    };
    let first = places(0);
    assert_eq!(places(100), first, "a prompt stays where it was sent");

    serve("model-b");
    drain(&engine, &mut follow);
    assert_ne!(places(200), first, "what the id was sent may be its");

    serve(MODEL);
    drain(&engine, &mut follow);
    let second = places(300);
    serve("model-b");
    flood(&registry, 0);
    drain(&engine, &mut follow);
    assert_ne!(places(400), second, "found: the same");
}

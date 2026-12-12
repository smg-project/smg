//! The cases of the models an id left: what the stages are told where a
//! worker held under an id names a model no more, by a replacement, a
//! removal or another id, while another worker may stand under that id.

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

/// Replaces the worker at `url(at)` under its id by a registration of
/// `model` alone.
fn serves(registry: &Registry, at: usize, model: &str) {
    let standing = object(registry, at);
    assert!(registry.replace(&standing, ready_worker(&url(at), model)));
}

/// A worker at `url(at)` that lists a card of each of `models`.
fn of_models(at: usize, models: &[&str]) -> Arc<dyn Worker> {
    let cards: Vec<ModelCard> = models.iter().copied().map(ModelCard::new).collect();
    let built = <BasicWorkerBuilder>::new(url(at)).models(cards);
    Arc::new(built.health_config(no_health_check()).build())
}

/// Two workers stand under one stated id, the second registered as the
/// id's next life, and one of them is replaced by a registration of
/// another model. The id serves the model while the other names it: the
/// stages are told no model left. The other is replaced the same way, and
/// the word comes. Either of the two may lose the model first.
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

/// A worker the follow keeps no models of names none, as behind a panic of
/// its code at the ask: the other worker under its id is replaced by a
/// registration of another model, and the stages are told the model left
/// at once. A silence there would stand for good: no later word tells a
/// model the id names no more. No worker of these cases panics, so the
/// case writes that state itself.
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

/// What each id left, by the follow's own answer. Three workers stand
/// under one id, of the cases' model, of `model-b` and of `model-c`, and a
/// fourth stands alone under its own. Of four models lost under the shared
/// id, the id left the one that none of the three names: the worker that
/// lost them is asked like the others. The id of one worker asks that
/// worker's record alone. A loss whose worker stands under another id asks
/// the id's own workers. An id the follow holds no worker under is
/// answered nothing. A worker the follow keeps no models of names none: no
/// worker of these cases panics, so the case writes that state itself. Two
/// workers' losses under one id are one answer that names a model once,
/// though another id's loss stands between them.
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
    // The follow's answer to one worker's loss.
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

/// A registry can say a registration at an address ahead of the removal it
/// follows, and the new worker can be replaced by one of another model
/// ahead of that removal too. The id serves the first model while the
/// earlier worker is held: the replacement tells no model left. The
/// earlier worker's removal takes the model from the id, and the stages
/// are told it left.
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

/// Two workers stand under one stated id. One is replaced by a
/// registration of another model, and the host gives the other, which
/// serves the model still, another id: it leaves the id they shared and
/// takes the model from it. The stages are told the model left once, at
/// the second of the two words, whichever comes first: behind the new id's
/// join where the worker's leave is the second. A whole read that finds
/// both changes tells the same two words.
#[test]
fn a_worker_given_another_id_takes_the_models_it_alone_named_from_the_id_it_leaves() {
    for way in ["the model first", "the id first", "a whole read"] {
        let registry = registry(2);
        let host = Stating::over(&registry);
        host.state(0, 7);
        host.state(1, 7);
        let (engine, heard, mut follow) = following(&host);
        let _ = told(&heard);
        // The worker at `url(0)` registers another model.
        let another_model = || serves(&registry, 0, "model-b");
        // The host gives the worker at `url(1)` another id.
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

/// A replacement the channel dropped that takes a model is told by the
/// whole read that finds its object, a worker replaced under the id held
/// with its state kept: the stages hear the model the id left, ahead of
/// the ids that stand.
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

/// A worker of three models replaced inside dropped events by a
/// registration of the last of them: the whole read that finds its object
/// tells one word that names both models the id left.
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
    // The first two of the recorder's bits: the cases' model and `model-b`.
    assert_eq!(words[0], ("left models", id(0), 0b011));
    assert_eq!(words.len(), 3, "one word, then the two ids that stand");
}

/// A worker replaced inside dropped events that keeps no state is its
/// id's next life: a registration builds its state anew, so the whole read
/// finds another object under the registry id the follow holds and knows
/// no worker by it. It tells a leave and a join of the id and no model
/// left, though the object found serves another model. The host here says
/// no word and hands the read the workers the case sets.
#[test]
fn a_whole_read_tells_a_next_life_of_another_model_a_leave_and_a_join_alone() {
    /// A host whose registry says no word and hands the workers it is set.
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

/// A replacement told judges by the models the old object names at the
/// word; one a whole read finds judges by the models the worker named
/// where the follow took it, a limit of the read. A model the worker's
/// cards gained in place since, which the new object serves no more, is
/// told left by the word and not by the read. A model its cards dropped in
/// place is told by the read and not by the word.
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

        // In place the cards gain `model-b`, or drop it; the new object
        // serves the cases' model alone.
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
        // The recorder's second bit: `model-b`.
        let told_left = [&("left models", id(0), 0b010)];
        let expected: &[_] = if gained == found { &[] } else { &told_left };
        assert_eq!(left, expected, "gained in place: {gained}; found: {found}");
    }
}

/// Two workers stand under one stated id. One loses the model by a
/// replacement that is heard: no model left, the other names it. The other
/// loses it by a replacement the channel dropped: the whole read that
/// finds its object tells the model left.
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

/// A whole read judges the workers of an id against the records as it
/// leaves them, in whatever order it visits them. Two workers stand under
/// one stated id, the first of the cases' model, and both change inside
/// dropped events. The first is gone and the second, of `model-b`, is
/// replaced by one that names both models: no word. The first is gone and
/// the second, of both models, is replaced by one of `model-b` alone: one
/// word of the model, though two workers lost it. Both are gone: the id's
/// leave alone. The two are replaced with their models exchanged: no word.
/// A third worker stands apart, for the events that fill the channel.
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

/// The follow keeps the models a worker lost until a word or a whole read
/// ends, so a loss that a read found ahead of a panic of the host's code is
/// told behind the next word or read. No host of these cases panics inside
/// a read that has turned a record, so the case writes the kept loss
/// itself: a worker replaced by a registration of another model, its
/// record turned and its word not told. The next word tells the model left
/// behind its own join, and a whole read tells it ahead of the ids that
/// stand.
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

/// A loss the follow kept is judged by the records as they stand where it
/// is told, its own worker's among them. A whole read finds a worker
/// replaced by a registration of another model and does not end, behind a
/// panic of the host's code: no host of these cases panics there, so the
/// case writes that kept loss itself. Where the next read finds the worker
/// with the model again, no stage is told the model left. Where the read
/// had turned the worker's record and a word of the registry gives the
/// worker the model back, that word tells the model it took, and not the
/// kept one.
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
    // The recorder's second bit: `model-b`, which this word took.
    assert_eq!(words, [("left models", id(0), 0b010)]);
}

/// Two workers stand under each of eight ids: the host states, of the
/// worker at each of eight more addresses, the id of one the lists name.
/// The second worker of each id is replaced by a registration of another
/// model. The first names the model still, and no stage is told it left,
/// but the records of sent prefixes are kept by id: what the id was sent
/// may be the worker's that left, so the records forget the id. A
/// replacement the channel dropped is judged the same way by the whole
/// read that finds its object.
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
    // The second worker of each id registers `model`.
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

    // The same of a replacement the channel dropped, found by a whole read.
    serve(MODEL);
    drain(&engine, &mut follow);
    let second = places(300);
    serve("model-b");
    flood(&registry, 0);
    drain(&engine, &mut follow);
    assert_ne!(places(400), second, "found: the same");
}

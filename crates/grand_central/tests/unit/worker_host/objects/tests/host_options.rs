//! What a host asks of the holder for the objects it builds: a host-local
//! row's checks off, each row's overload thresholds, its document's
//! overload switch, its own names for models, and its breaker settings.

use smg_worker::health::circuit_breaker::CircuitState;

use super::*;

/// A host that is no gateway asks for a host-local row's object with
/// its checks off, whatever the row's policy says. The object of a row
/// any gateway dials keeps its checks, and so does the row's own once
/// its reach turns. A holder that was not asked builds each as its
/// policy says.
#[test]
fn a_host_local_rows_object_is_unchecked_where_the_host_asked() {
    let checked = |replica: &Replica, url| {
        !replica
            .at(url)
            .metadata()
            .health_config
            .disable_health_check
    };
    let local = WorkerFacts {
        reachable_from: Reachability::Gateway(GatewayId(1)),
        ..facts(A, 1)
    };
    let mut outside = Replica::new();
    let registry = Arc::clone(outside.objects.registry());
    outside.objects = Arc::new(Objects::new(registry).with_host_local_unchecked());
    for (replica, asked) in [(Replica::new(), false), (outside, true)] {
        replica.write(local.clone());
        replica.write(facts(B, 1));
        assert_eq!(checked(&replica, A), !asked, "the host-local row");
        assert!(checked(&replica, B), "a row any gateway dials");

        replica.write(facts(A, 1));
        assert!(checked(&replica, A), "the row once any gateway dials it");
    }
}

/// A host whose own load monitor judges overload asks for each object
/// built with its row's thresholds, each over the host's default for
/// its signal. A row whose thresholds move is laid again, and its
/// object states the new ones. A holder that was not asked builds an
/// object that states none, so its host's monitor writes no verdict.
#[test]
fn an_object_states_its_rows_thresholds_where_the_host_judges_overload() {
    let defaults = OverloadThresholds {
        waiting_requests: Some(8),
        token_usage: Some(0.8),
    };
    let none = OverloadThresholds::default();
    let stated = |replica: &Replica, url| replica.at(url).metadata().overload;
    let mut judging = Replica::new();
    let registry = Arc::clone(judging.objects.registry());
    judging.objects = Arc::new(Objects::new(registry).with_overload_thresholds(defaults));
    for (replica, asked) in [(Replica::new(), false), (judging, true)] {
        replica.write(facts(A, 1));
        replica.write(WorkerFacts {
            overload: Overload {
                kv_usage_permille: Some(650),
                waiting_requests: None,
            },
            ..facts(B, 1)
        });
        let own = OverloadThresholds {
            waiting_requests: Some(8),
            token_usage: Some(0.65),
        };
        assert_eq!(stated(&replica, A), if asked { defaults } else { none });
        assert_eq!(stated(&replica, B), if asked { own } else { none });

        // The row's thresholds move: its object is laid again.
        let moved = Overload {
            kv_usage_permille: None,
            waiting_requests: Some(3),
        };
        replica.patch(
            B,
            WorkerPatch {
                overload: Some(moved),
                ..WorkerPatch::default()
            },
        );
        let own = OverloadThresholds {
            waiting_requests: Some(3),
            token_usage: Some(0.8),
        };
        assert_eq!(stated(&replica, B), if asked { own } else { none });
    }
}

/// A gateway's refresh grows a worker's cards, and the host's overload
/// switch then lays the worker's object again. That lay writes no row.
/// So a read of the row states the cards the object serves, the row
/// before a write states the models the row stated, and the removal
/// behind it hands the store the row its table holds: a debug build's
/// hold of the handed row stands.
#[test]
fn a_row_laid_again_behind_a_refresh_keeps_the_models_its_row_stated() {
    let defaults = OverloadThresholds {
        waiting_requests: Some(8),
        token_usage: Some(0.8),
    };
    let mut replica = Replica::new();
    let registry = Arc::clone(replica.objects.registry());
    let objects = Objects::new(Arc::clone(&registry)).with_overload_thresholds(defaults);
    replica.objects = Arc::new(objects);
    let id = replica.write(facts(A, 1));
    let card = openai_protocol::model_card::ModelCard::new;
    let refreshed = vec![card("m"), card("late")];
    assert!(registry.refresh_models(&replica.at(A), refreshed));
    assert_eq!(switch(&replica, false), 1, "the object is laid again");
    let read = replica.objects.row(id).expect("the row");
    assert_eq!(read.facts.models, ["m", "late"], "as the object serves");
    let before = replica.objects.row_before(id).expect("the row before");
    assert_eq!(before.facts.models, ["m"], "as the row stated");
    replica.remove(A);
    assert!(registry.is_empty(), "the removal landed");
}

/// The overload switch stated on `replica`'s holder, as a replica that
/// leads states it: how many objects were laid again.
fn switch(replica: &Replica, on: bool) -> usize {
    let store = replica.store.as_ref();
    replica.objects.state_overload_switch(store, on, &|| true)
}

/// A replica whose host states overload defaults, with one row under A:
/// a row the overload switch lays again. The row states `engine_id` as
/// its worker's KV transfer engine id, where one is given.
fn engine_row(engine_id: Option<&str>) -> Replica {
    let defaults = OverloadThresholds {
        waiting_requests: Some(8),
        token_usage: Some(0.8),
    };
    let mut replica = Replica::new();
    let registry = Arc::clone(replica.objects.registry());
    replica.objects = Arc::new(Objects::new(registry).with_overload_thresholds(defaults));
    let label = engine_id.map(|id| ("kv_engine_id".to_owned(), id.to_owned()));
    replica.write(WorkerFacts {
        labels: label.into_iter().collect(),
        ..facts(A, 1)
    });
    replica
}

/// The KV transfer engine id A's row states: the one its object was
/// built with. The store keeps no row of a member its holder wrote,
/// and the row the holder reads back states the id in force.
fn engine_id_stated(replica: &Replica) -> Option<String> {
    replica.at(A).metadata().spec.kv_engine_id.clone()
}

/// The tell behind a probe of A's object that passed at `probed`: the
/// revision of the object the probe is judged over.
fn tell(replica: &Replica, probed: u64) -> Option<u64> {
    let (store, object) = (replica.store.as_ref(), replica.id(A));
    replica
        .objects
        .tell_engine_id(store, &object, probed, SoleLead::TERM)
}

/// A health loop reads a worker's KV transfer engine id again, and the
/// host's overload switch lays the worker's object again ahead of the
/// telling. That lay writes no row, so the id stays to tell: the object
/// laid again keeps it in force over the one its row states, and the
/// tell behind the next probe that passes writes the row with it, once.
/// A row that states an id and one that states none go alike.
#[test]
fn an_engine_id_read_again_is_told_behind_the_overload_switch() {
    for stated in [None, Some("engine-1")] {
        let replica = engine_row(stated);
        let stated = stated.map(str::to_owned);
        let in_force = || replica.at(A).kv_engine_id();
        let read = Some("engine-2".to_owned());
        assert!(replica.at(A).refresh_kv_engine_id(read.clone()));
        assert_eq!(switch(&replica, false), 1, "the object is laid again");
        assert_eq!(in_force(), read, "on the object laid again");
        assert_eq!(engine_id_stated(&replica), stated, "the lay wrote no row");

        // The probe that passes next tells it, and the one behind it
        // finds nothing to tell.
        let probed = replica.at(A).revision();
        let laid = tell(&replica, probed).expect("the object stands");
        assert_ne!(laid, probed, "the row is written, and its object laid");
        assert_eq!(engine_id_stated(&replica), read, "as the engine reported");
        assert_eq!(in_force(), read);
        assert_eq!(tell(&replica, laid), Some(laid), "told once");
    }
}

/// The object the switch lays again is built of the labels its row
/// states. So an id that goes back to the row's own behind the lay
/// leaves nothing to tell, and no row is written.
#[test]
fn an_engine_id_back_at_its_rows_own_behind_the_switch_writes_no_row() {
    let replica = engine_row(Some("engine-1"));
    let read = |id: &str| replica.at(A).refresh_kv_engine_id(Some(id.to_owned()));
    assert!(read("engine-2"));
    assert_eq!(switch(&replica, false), 1, "the object is laid again");
    assert!(read("engine-1"));
    let (probed, written) = (replica.at(A).revision(), replica.row(A).revision);
    assert_eq!(tell(&replica, probed), Some(probed), "nothing to tell");
    assert_eq!(replica.row(A).revision, written, "the row stands");
}

/// A worker whose re-read of its KV transfer engine id did not complete
/// stays unconfirmed across the switch's lay: the object laid again
/// shares the standing object's mark, so its next probe reads the id
/// again.
#[test]
fn an_engine_id_re_read_still_owed_stays_owed_behind_the_overload_switch() {
    let replica = engine_row(Some("engine-1"));
    replica.at(A).set_kv_engine_id_confirmed(false);
    assert_eq!(switch(&replica, false), 1, "the object is laid again");
    assert!(!replica.at(A).kv_engine_id_confirmed(), "the mark stands");
}

/// A probe launched on the standing object may read the id behind the
/// switch's lay. What it reads reaches the object laid again, and the
/// tell behind the next probe that passes writes the row with it.
#[test]
fn an_engine_id_read_behind_the_switchs_lay_reaches_the_object_laid_again() {
    let replica = engine_row(Some("engine-1"));
    let stood = replica.at(A);
    let in_force = || replica.at(A).kv_engine_id();
    assert_eq!(switch(&replica, false), 1, "the object is laid again");
    let read = Some("engine-2".to_owned());
    assert!(stood.refresh_kv_engine_id(read.clone()), "where it stood");
    assert_eq!(in_force(), read, "on the object laid again");
    let probed = replica.at(A).revision();
    let laid = tell(&replica, probed).expect("the object stands");
    assert_ne!(laid, probed, "the row is written, and its object laid");
    assert_eq!(engine_id_stated(&replica), read, "as the engine reported");
}

/// A host states its document's overload switch on the holder. Off, the
/// object of an engine's row states its row's own thresholds alone, and
/// on again the host's default under them. A moved word lays again the
/// objects it changes and no other: a row that names both of its own
/// and an external row keep their objects. The same word again lays
/// nothing. A row laid again keeps its id,
/// its status and its count in flight, and loses its overload verdict
/// alone. A row that comes under a word is built by it, once.
#[test]
fn the_overload_switch_lays_again_the_rows_whose_default_it_changes() {
    let defaults = OverloadThresholds {
        waiting_requests: Some(8),
        token_usage: Some(0.8),
    };
    let set = |waiting_requests, token_usage| OverloadThresholds {
        waiting_requests,
        token_usage,
    };
    let own = |kv_usage_permille, waiting_requests| Overload {
        kv_usage_permille,
        waiting_requests,
    };
    let mut replica = Replica::new();
    let registry = Arc::clone(replica.objects.registry());
    replica.objects = Arc::new(Objects::new(registry).with_overload_thresholds(defaults));
    // A names none, B a usage alone, C both, and D is external.
    replica.write(facts(A, 1));
    replica.write(WorkerFacts {
        overload: own(Some(650), None),
        ..facts(B, 1)
    });
    replica.write(WorkerFacts {
        overload: own(Some(650), Some(3)),
        ..facts(C, 1)
    });
    replica.write(WorkerFacts {
        engine_kind: "external".to_string(),
        ..facts(D, 1)
    });
    let urls = [A, B, C, D];
    let stated = |replica: &Replica, url| replica.at(url).metadata().overload;
    // Every standing object runs: a request in flight, ready, vetoed.
    let before = urls.map(|url| replica.at(url));
    let ids = urls.map(|url| replica.id(url));
    for worker in &before {
        worker.increment_load();
        worker.set_status(ObjectStatus::Ready);
        assert!(replica
            .objects
            .registry()
            .set_worker_overloaded(worker, true));
    }
    replica.told();

    // On is the word a holder starts under: stated again, it lays none.
    assert_eq!(switch(&replica, true), 0);
    assert!(replica.told().is_empty());
    // Off: the two rows that took a default are laid again.
    assert_eq!(switch(&replica, false), 2);
    let mut replaced = replica.told();
    replaced.retain(|told| told.0 == "replaced");
    replaced.sort_by(|one, other| one.1.as_str().cmp(other.1.as_str()));
    let mut laid = vec![("replaced", ids[0].clone()), ("replaced", ids[1].clone())];
    laid.sort_by(|one, other| one.1.as_str().cmp(other.1.as_str()));
    assert_eq!(replaced, laid);
    assert_eq!(stated(&replica, A), set(None, None));
    assert_eq!(stated(&replica, B), set(None, Some(0.65)));
    assert_eq!(stated(&replica, C), set(Some(3), Some(0.65)));
    assert_eq!(stated(&replica, D), set(None, None));
    for (at, url) in urls.into_iter().enumerate() {
        let (after, again) = (replica.at(url), at < 2);
        assert_eq!(!Arc::ptr_eq(&before[at], &after), again, "{url}");
        assert_eq!(replica.id(url), ids[at], "{url}: the same id");
        let running = (after.status(), after.load());
        assert_eq!(
            running,
            (ObjectStatus::Ready, 1),
            "{url}: its running state"
        );
        assert_eq!(after.is_overloaded(), !again, "{url}: the verdict alone");
    }

    // The same word again lays nothing.
    assert_eq!(switch(&replica, false), 0);
    assert!(replica.told().is_empty());
    // A row that comes under the word is built by it, once.
    replica.write(facts(E, 1));
    assert_eq!(replica.told(), [("registered", replica.id(E))]);
    assert_eq!(stated(&replica, E), set(None, None));

    // On again: each row that takes a default is laid again.
    assert_eq!(switch(&replica, true), 3);
    let replaced = replica
        .told()
        .into_iter()
        .filter(|told| told.0 == "replaced");
    assert_eq!(replaced.count(), 3);
    assert_eq!(stated(&replica, A), defaults);
    assert_eq!(stated(&replica, B), set(Some(8), Some(0.65)));
    assert_eq!(stated(&replica, C), set(Some(3), Some(0.65)));
    assert_eq!(stated(&replica, D), set(None, None));
    assert_eq!(stated(&replica, E), defaults);
}

/// A host that states the word ahead of its first write builds each
/// object once, by that word: nothing stands to lay again. A holder
/// that was handed no thresholds keeps the word and lays nothing: its
/// objects state none under either word.
#[test]
fn the_overload_switch_stated_ahead_of_the_first_write_builds_each_object_once() {
    let defaults = OverloadThresholds {
        waiting_requests: Some(8),
        token_usage: Some(0.8),
    };
    let none = OverloadThresholds::default();
    let mut judging = Replica::new();
    let registry = Arc::clone(judging.objects.registry());
    judging.objects = Arc::new(Objects::new(registry).with_overload_thresholds(defaults));
    for (mut replica, asked) in [(Replica::new(), false), (judging, true)] {
        assert_eq!(switch(&replica, false), 0);
        assert!(replica.told().is_empty(), "nothing is built by the word");
        replica.write(facts(A, 1));
        replica.write(facts(B, 1));
        let built: Vec<_> = replica.told().into_iter().map(|told| told.0).collect();
        assert_eq!(built, ["registered", "registered"], "each object once");
        for url in [A, B] {
            assert_eq!(replica.at(url).metadata().overload, none, "{url}");
        }
        // The word back on changes a holder with thresholds alone.
        let laid = switch(&replica, true);
        assert_eq!(laid, if asked { 2 } else { 0 });
        let stands = if asked { defaults } else { none };
        for url in [A, B] {
            assert_eq!(replica.at(url).metadata().overload, stands, "{url}");
        }
    }
}

/// The switch lays again a row as the holder holds it, and reads no row
/// of the store. A row that left and came back under its id, neither
/// read by the holder yet, is another life. A moved word lays the first
/// life's object again under the word, and nothing of the second life
/// takes its place: the second takes no status and no count in flight
/// of the first.
#[test]
fn the_overload_switch_lays_no_row_the_holder_has_not_read() {
    let defaults = OverloadThresholds {
        waiting_requests: Some(8),
        token_usage: Some(0.8),
    };
    let none = OverloadThresholds::default();
    let mut replica = Replica::new();
    let registry = Arc::clone(replica.objects.registry());
    replica.objects = Arc::new(Objects::new(registry).with_overload_thresholds(defaults));
    // The first life stands relabelled "iron": the second life's row
    // states "gold".
    let first = replica.write(facts(A, 1));
    replica.patch(A, labels("iron"));
    let (old_id, before) = (replica.id(A), replica.at(A));
    before.increment_load();
    before.set_status(ObjectStatus::Ready);
    replica.told();

    // The second life stands in the store alone.
    replica.remove_around(A);
    assert_eq!(replica.store.upsert(labelled(A, 1, "gold")).id(), first);
    assert_eq!(switch(&replica, false), 1);
    let replaced = replica
        .told()
        .into_iter()
        .filter(|told| told.0 == "replaced");
    assert_eq!(replaced.collect::<Vec<_>>(), [("replaced", old_id)]);
    // The first life's object under the word: its status and its count,
    // and no label of the second life.
    let laid = replica.at(A);
    assert_eq!(
        replica.tier(A).as_deref(),
        Some("iron"),
        "the first life's row"
    );
    assert_eq!(laid.metadata().overload, none);
    assert_eq!((laid.status(), laid.load()), (ObjectStatus::Ready, 1));
}

/// A report that lands inside the registry's replacement leaves no
/// verdict on an object the switch laid with no threshold. A writer
/// judges as a load monitor does: it writes its verdict through the
/// object the registry holds, where that object states a threshold. It
/// runs against the switch's moves, off and on. The registry releases
/// a verdict ahead of its swap, so the writer's verdict lands between
/// the two in some round, and the object laid with no threshold would
/// stand vetoed with no report left to judge it.
#[test]
fn the_overload_switch_leaves_no_verdict_a_report_set_inside_a_replacement() {
    /// Stops the writer where the case ends, a failed case too.
    struct Stop<'a>(&'a AtomicBool);
    impl Drop for Stop<'_> {
        fn drop(&mut self) {
            self.0.store(true, Relaxed);
        }
    }
    let defaults = OverloadThresholds {
        waiting_requests: Some(8),
        token_usage: None,
    };
    let mut replica = Replica::new();
    let registry = Arc::clone(replica.objects.registry());
    replica.objects =
        Arc::new(Objects::new(Arc::clone(&registry)).with_overload_thresholds(defaults));
    replica.write(facts(A, 1));
    let stopped = AtomicBool::new(false);
    thread::scope(|scope| {
        let _stop = Stop(&stopped);
        scope.spawn(|| {
            while !stopped.load(Relaxed) {
                let judged = registry
                    .get_by_url(A)
                    .filter(|object| object.metadata().overload.is_enabled());
                if let Some(object) = judged {
                    registry.set_worker_overloaded(&object, true);
                }
            }
        });
        for round in 0..400 {
            assert_eq!(switch(&replica, false), 1);
            let laid = replica.at(A);
            assert!(!laid.metadata().overload.is_enabled());
            assert!(!laid.is_overloaded(), "round {round}");
            assert_eq!(switch(&replica, true), 1);
        }
    });
}

/// The overload switch settles a status with the table behind each
/// lay. A health driver moved the standing object, and its telling
/// finds that object replaced and tells nothing: the object laid again
/// took the moved status, and the table holds its own. On a replica
/// that leads the table is told the object's status by the time the
/// call returns. One that does not lead writes no row, and its object
/// takes the status its row holds.
#[test]
fn the_overload_switch_settles_a_status_that_moved_ahead_of_its_lay() {
    let defaults = OverloadThresholds {
        waiting_requests: Some(8),
        token_usage: None,
    };
    for leads in [true, false] {
        let mut replica = Replica::new();
        let registry = Arc::clone(replica.objects.registry());
        replica.objects = Arc::new(Objects::new(registry).with_overload_thresholds(defaults));
        let row = replica.write(facts(A, 1));
        let before = replica
            .objects
            .told_row(&replica.store, row)
            .expect("the row");
        assert_eq!(before.status, WorkerStatus::Pending);
        // The driver's move, with no word to the table.
        replica.at(A).set_status(ObjectStatus::Ready);
        let epoch = replica.store.epoch();
        let store = replica.store.as_ref();
        let laid = replica
            .objects
            .state_overload_switch(store, false, &|| leads);
        assert_eq!(laid, 1);
        let after = replica
            .objects
            .told_row(&replica.store, row)
            .expect("the row");
        let object = replica.at(A).status();
        if leads {
            assert_eq!(after.status, WorkerStatus::Ready, "the table is told");
            assert_eq!(object, ObjectStatus::Ready);
        } else {
            assert_eq!(replica.store.epoch(), epoch, "no row is written");
            assert_eq!(after.status, WorkerStatus::Pending);
            assert_eq!(object, ObjectStatus::Pending, "its row's status");
        }
    }
}

/// The overload switch holds the holder's turn over its lays, so every
/// build reads one word. Its caller's word of the lead is asked behind
/// a lay, and finds the turn held. Behind the call the turn is free.
#[test]
fn the_overload_switch_holds_the_holders_turn_over_its_lays() {
    let defaults = OverloadThresholds {
        waiting_requests: Some(8),
        token_usage: None,
    };
    let mut replica = Replica::new();
    let registry = Arc::clone(replica.objects.registry());
    replica.objects = Arc::new(Objects::new(registry).with_overload_thresholds(defaults));
    replica.write(facts(A, 1));
    let (objects, store) = (&replica.objects, replica.store.as_ref());
    let turns = RefCell::new(Vec::new());
    let leads = || {
        turns.borrow_mut().push(objects.turn.is_locked());
        true
    };
    assert_eq!(objects.state_overload_switch(store, false, &leads), 1);
    let turns = turns.into_inner();
    assert!(!turns.is_empty(), "the lay asks for the lead");
    assert!(turns.iter().all(|&held| held), "inside the turn");
    assert!(!objects.turn.is_locked(), "the turn is let go");
}

/// The overload switch takes the holder's turn ahead of its word. While
/// another holds the turn the call waits there and the word stands, as
/// a read under that turn builds every object by one word.
#[test]
fn the_overload_switch_takes_the_holders_turn_ahead_of_its_word() {
    let defaults = OverloadThresholds {
        waiting_requests: Some(8),
        token_usage: None,
    };
    let mut replica = Replica::new();
    let registry = Arc::clone(replica.objects.registry());
    replica.objects = Arc::new(Objects::new(registry).with_overload_thresholds(defaults));
    replica.write(facts(A, 1));
    let (objects, store) = (&replica.objects, replica.store.as_ref());
    let (stated, state) = mpsc::channel();
    let turn = objects.turn.lock();
    thread::scope(|scope| {
        let call = scope.spawn(move || {
            let laid = objects.state_overload_switch(store, false, &|| true);
            let _ = stated.send(());
            laid
        });
        assert_eq!(
            state.recv_timeout(Duration::from_millis(200)),
            Err(mpsc::RecvTimeoutError::Timeout)
        );
        assert!(objects.defaults_on.load(Relaxed), "the word waits");
        drop(turn);
        assert_eq!(call.join().expect("the call ends"), 1);
    });
    assert!(!objects.defaults_on.load(Relaxed), "the word moved");
}

/// A default that states one signal alone changes the rows that take
/// that signal, and no other: a row that names it keeps its object
/// under either word, whatever it leaves out of the other signal.
#[test]
fn the_overload_switch_leaves_a_row_that_takes_no_signal_of_the_default() {
    let count = Overload {
        kv_usage_permille: None,
        waiting_requests: Some(3),
    };
    let usage = Overload {
        kv_usage_permille: Some(650),
        waiting_requests: None,
    };
    let stating = |waiting_requests, token_usage| OverloadThresholds {
        waiting_requests,
        token_usage,
    };
    // Each default with the row that takes it and the row that names it.
    for (defaults, takes, names) in [
        (stating(Some(8), None), usage, count),
        (stating(None, Some(0.8)), count, usage),
    ] {
        let mut replica = Replica::new();
        let registry = Arc::clone(replica.objects.registry());
        replica.objects = Arc::new(Objects::new(registry).with_overload_thresholds(defaults));
        replica.write(WorkerFacts {
            overload: takes,
            ..facts(A, 1)
        });
        replica.write(WorkerFacts {
            overload: names,
            ..facts(B, 1)
        });
        let (took, named) = (replica.at(A), replica.at(B));
        let stated = named.metadata().overload;
        for on in [false, true] {
            let laid = switch(&replica, on);
            assert_eq!(laid, 1, "{defaults:?} switched to {on}");
            assert!(!Arc::ptr_eq(&took, &replica.at(A)), "{defaults:?}");
            assert!(Arc::ptr_eq(&named, &replica.at(B)), "{defaults:?}");
            assert_eq!(replica.at(B).metadata().overload, stated);
        }
    }
}

/// A row that states the external runtime takes no default: its object
/// states the thresholds its row names and no other, a queue alone or a
/// usage alone, and in any spelling of the runtime's name. An engine's
/// row takes the default, one that names its runtime too. A gateway
/// registers an engine's worker with its default thresholds (its
/// registration workflow's `overload_defaults`) and an external worker
/// with none (`build_external_worker`), so until that worker's first
/// update its monitor judges it by nothing.
#[test]
fn an_external_rows_object_states_no_default_threshold() {
    let defaults = OverloadThresholds {
        waiting_requests: Some(8),
        token_usage: Some(0.8),
    };
    let mut replica = Replica::new();
    let registry = Arc::clone(replica.objects.registry());
    replica.objects = Arc::new(Objects::new(registry).with_overload_thresholds(defaults));
    let of_kind = |url, kind: &str| WorkerFacts {
        engine_kind: kind.to_string(),
        ..facts(url, 1)
    };
    replica.write(of_kind(A, "external"));
    replica.write(WorkerFacts {
        overload: Overload {
            kv_usage_permille: None,
            waiting_requests: Some(3),
        },
        ..of_kind(B, "external")
    });
    replica.write(facts(C, 1));
    replica.write(WorkerFacts {
        overload: Overload {
            kv_usage_permille: Some(500),
            waiting_requests: None,
        },
        ..of_kind(D, "external")
    });
    replica.write(of_kind(E, "vllm"));
    replica.write(of_kind(F, "EXTERNAL"));

    let stated = |url| replica.at(url).metadata().overload;
    let queue = OverloadThresholds {
        waiting_requests: Some(3),
        token_usage: None,
    };
    let usage = OverloadThresholds {
        waiting_requests: None,
        token_usage: Some(0.5),
    };
    let none = OverloadThresholds::default();
    assert_eq!(stated(A), none);
    assert_eq!(stated(B), queue, "an external row states its own alone");
    assert_eq!(stated(D), usage, "and no default queue beside its usage");
    assert_eq!(stated(F), none, "in any spelling of the name");
    assert_eq!(stated(C), defaults, "an engine's row takes the default");
    assert_eq!(stated(E), defaults, "one that names its runtime too");
}

/// A host that names models itself hands the holder its aliases, an alias
/// to its model. A card built from a row then carries the aliases that
/// name its model, as a registration on that host adds them: the registry
/// answers a lookup under the alias with the model's workers, over a
/// lay-again too. An alias of a model no row names reaches no card. A
/// holder that was handed none builds each card with no alias.
#[test]
fn an_objects_card_carries_the_hosts_aliases_for_its_model() {
    let aliases = HashMap::from([
        ("an-alias".to_string(), "m".to_string()),
        ("another".to_string(), "a-model-no-row-names".to_string()),
    ]);
    let mut naming = Replica::new();
    let registry = Arc::clone(naming.objects.registry());
    naming.objects = Arc::new(Objects::new(registry).with_model_aliases(aliases));
    for (replica, asked) in [(Replica::new(), false), (naming, true)] {
        let registry = replica.objects.registry();
        let found = |name: &str| registry.get_by_model(name).len();
        let carried = || {
            let cards = replica.at(A).models();
            cards
                .into_iter()
                .flat_map(|card| card.aliases)
                .collect::<Vec<_>>()
        };
        let own = if asked {
            vec!["an-alias".to_string()]
        } else {
            Vec::new()
        };

        replica.write(facts(A, 1));
        assert_eq!(found("m"), 1, "the model's own name");
        assert_eq!(carried(), own);
        assert_eq!(found("an-alias"), usize::from(asked));
        let resolved = registry.resolve_model_alias("an-alias");
        assert_eq!(resolved.as_deref(), asked.then_some("m"));
        assert_eq!(found("another"), 0, "an alias of a model no row names");

        // The row's labels move: its object is laid again, with the alias.
        replica.write(labelled(A, 1, "gold"));
        let labels = replica.at(A).metadata().spec.labels.clone();
        assert_eq!(labels.get("tier").map(String::as_str), Some("gold"));
        assert_eq!(carried(), own, "over a lay-again");
        assert_eq!(found("an-alias"), usize::from(asked), "over a lay-again");
    }
}

/// A lay-again builds a row's object by the holder's one builder, so its
/// card carries the host's aliases again, and the registry answers under
/// the alias across the replacement. Here the overload switch lays the
/// row again: its object stated the host's default and states none now.
#[test]
fn a_lay_again_keeps_the_hosts_aliases_on_a_card() {
    let defaults = OverloadThresholds {
        waiting_requests: Some(8),
        token_usage: Some(0.8),
    };
    let aliases = HashMap::from([("an-alias".to_string(), "m".to_string())]);
    let mut replica = Replica::new();
    let registry = Arc::clone(replica.objects.registry());
    replica.objects = Arc::new(
        Objects::new(registry)
            .with_overload_thresholds(defaults)
            .with_model_aliases(aliases),
    );
    replica.write(facts(A, 1));
    assert_eq!(replica.at(A).metadata().overload, defaults);

    assert_eq!(switch(&replica, false), 1, "the row's object is laid again");
    let again = replica.at(A);
    assert_eq!(again.metadata().overload, OverloadThresholds::default());
    let carried = again.models().into_iter().flat_map(|card| card.aliases);
    assert_eq!(carried.collect::<Vec<_>>(), ["an-alias"]);
    let registry = replica.objects.registry();
    assert_eq!(registry.get_by_model("an-alias").len(), 1);
    let resolved = registry.resolve_model_alias("an-alias");
    assert_eq!(resolved.as_deref(), Some("m"));
}

/// The breaker settings `object` was built with.
fn breaker_settings(object: &Arc<dyn Worker>) -> CircuitBreakerConfig {
    let object = object.as_any().downcast_ref::<BasicWorker>();
    object.expect("a holder's object").circuit_breaker_config()
}

/// How many failed ends in a row, from here, open `object`'s breaker.
fn opens_after(object: &Arc<dyn Worker>) -> u32 {
    let mut failures = 0;
    while object.circuit_breaker_state() == CircuitState::Closed {
        assert!(failures < 64, "the breaker never opened");
        object.record_outcome(502);
        failures += 1;
    }
    failures
}

/// A replica whose holder the host handed `settings` for its objects'
/// breakers.
fn handed_breaker(settings: CircuitBreakerConfig) -> Replica {
    let mut replica = Replica::new();
    let registry = Arc::clone(replica.objects.registry());
    replica.objects = Arc::new(Objects::new(registry).with_circuit_breaker(settings));
    replica
}

/// A host hands the holder its own breaker settings, and each object is
/// built with them: its breaker opens at the host's count of failures in a
/// row.
#[test]
fn an_objects_breaker_takes_the_hosts_settings() {
    let hosts = CircuitBreakerConfig {
        failure_threshold: 7,
        success_threshold: 3,
        timeout_duration: Duration::from_secs(45),
        window_duration: Duration::from_secs(90),
    };
    let replica = handed_breaker(hosts.clone());
    replica.write(facts(A, 1));
    let object = replica.at(A);
    assert_eq!(breaker_settings(&object), hosts);
    assert_eq!(opens_after(&object), 7);
}

/// A holder that was handed no breaker settings builds each object on the
/// worker crate's default, as before: five failures in a row open it.
#[test]
fn with_no_settings_handed_an_objects_breaker_runs_on_the_worker_crates_default() {
    let replica = Replica::new();
    replica.write(facts(A, 1));
    let object = replica.at(A);
    assert_eq!(breaker_settings(&object), CircuitBreakerConfig::default());
    assert_eq!(opens_after(&object), 5);
}

/// A row that changes in place is laid again by the holder's one builder,
/// under the same breaker settings. So the object laid in its place keeps
/// the standing one's breaker: failures counted ahead of a relabel count
/// behind it, and a breaker that stands open stays open.
#[test]
fn a_lay_again_keeps_a_standing_breaker_under_the_hosts_settings() {
    let hosts = CircuitBreakerConfig {
        failure_threshold: 3,
        ..CircuitBreakerConfig::default()
    };
    let replica = handed_breaker(hosts.clone());
    replica.write(facts(A, 1));
    let standing = replica.at(A);
    standing.record_outcome(502);
    standing.record_outcome(502);

    // The row's labels move: its object is laid again.
    replica.write(labelled(A, 1, "gold"));
    let again = replica.at(A);
    let labels = again.metadata().spec.labels.clone();
    assert_eq!(labels.get("tier").map(String::as_str), Some("gold"));
    assert_eq!(breaker_settings(&again), hosts);
    assert_eq!(opens_after(&again), 1, "the two failures ahead of the lay");

    replica.write(labelled(A, 1, "silver"));
    let open = replica.at(A).circuit_breaker_state();
    assert_eq!(open, CircuitState::Open, "over a second lay");
}

/// A host that follows a controller is told its own gateway. Its holder
/// then puts a row that names another gateway as an entry alone. The
/// registry holds no object of it, and one another writer left under
/// the row's address leaves. The row stands among no engine's ranks and
/// holds no lane in the host's KV tables.
///
/// The lay the overload switch orders goes through the same put, and
/// leaves the entry alone. So does a cut that states the row again. A
/// row that names the host gets its object, in a next life and in
/// place, and one that turns away loses it. The row's removal leaves no
/// id reserved for its address.
#[test]
fn a_row_that_names_another_gateway_is_put_alone_where_the_host_was_told_its_own() {
    let defaults = OverloadThresholds {
        waiting_requests: Some(8),
        token_usage: Some(0.8),
    };
    let tables = Arc::new(KvTables::default());
    let mut replica = Replica::new();
    let registry = Arc::clone(replica.objects.registry());
    let objects = Objects::new(registry).with_overload_thresholds(defaults);
    replica.objects = Arc::new(objects.with_kv_tables(Arc::clone(&tables)));
    replica.objects.follow_as(GatewayId(9));
    // A row that asks for cache events: one its host dials takes a lane.
    let named = |only: u64, incarnation: u64| WorkerFacts {
        reachable_from: Reachability::Gateway(GatewayId(only)),
        signals: crate::store::Signals {
            events: true,
            ..crate::store::Signals::default()
        },
        incarnation,
        ..rank_facts(A, C, 0)
    };
    // Whether the row's entry stands alone: under the id reserved for
    // its address, with no object in the registry, among no engine's
    // ranks and with no lane.
    let alone = |replica: &Replica, row: WorkerId| {
        let objects = &replica.objects;
        let registry = objects.registry();
        let reserved = registry.get_id_by_url_or_reservation(A);
        assert_eq!(reserved, objects.object(row), "the id of its address");
        let ranked = !objects.rank_rows(row).is_empty();
        assert_eq!(tables.holds_lane(row, 0), ranked, "a lane with its rank");
        assert_eq!(registry.get_by_url(A).is_some(), ranked);
        !ranked
    };

    // An object another writer left under the address gives way to the
    // row, as to any row: it leaves, and no object takes its place.
    let foreign: Arc<dyn Worker> = Arc::new(<BasicWorkerBuilder>::new(A).build());
    let stranger = replica.objects.registry().register(foreign);
    let stranger = stranger.expect("a free URL");
    let row = replica.write(named(7, 1));
    assert!(alone(&replica, row), "another gateway's row");
    let told = replica.told();
    assert_eq!(
        told,
        [("registered", stranger.clone()), ("removed", stranger)]
    );

    let store = Arc::clone(&replica.store);
    let laid = replica
        .objects
        .state_overload_switch(&store, false, &|| true);
    assert_eq!(laid, 1, "the row takes the host's default");
    assert!(alone(&replica, row), "behind the switch's lay");

    let own = replica.write(named(9, 2));
    assert!(!alone(&replica, own), "a next life that names the host");
    let away = replica.write(named(7, 3));
    assert!(alone(&replica, away), "a next life that turned away");
    assert_eq!(replica.write(named(9, 3)), away, "in place");
    assert!(!alone(&replica, away), "the row names the host again");
    assert_eq!(replica.write(named(7, 3)), away, "in place");
    assert!(alone(&replica, away), "and turned away in place");

    // A cut states the row again, from another maker's time: the entry
    // takes the statement and stays alone.
    let mut stated = replica.row(A);
    stated.admitted_at += Duration::from_secs(1);
    replica.objects.restate(&stated);
    assert!(alone(&replica, away), "stated again by a cut");
    assert_eq!(replica.row(A).admitted_at, stated.admitted_at);

    replica.remove(A);
    let reserved = replica.objects.registry().get_id_by_url_or_reservation(A);
    assert_eq!(reserved, None, "the removal leaves no id reserved");
}

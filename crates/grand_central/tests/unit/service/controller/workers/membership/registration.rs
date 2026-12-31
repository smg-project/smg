use super::*;

#[test]
fn a_registration_writes_the_row_its_caller_stated_and_answers_it_pending() {
    let (store, door) = door();
    let told = door
        .register(&operator(), under(TERM), &ask(spec(URL), Mode::Add))
        .expect("registered");
    let id = numbered(URL, 0);
    let stored = door
        .objects
        .told_row(&store, id)
        .expect("the row is in the store");
    assert_eq!(
        told,
        proto::WorkerEvent {
            seq: 2,
            membership_epoch: 1,
            event: Some(Event::Registered(super::super::worker_wire::row(&stored))),
            term: TERM,
            ..Default::default()
        }
    );
    let row = row_of(&told);
    assert_eq!(
        (row.id, row.incarnation, row.revision, row.status),
        (id.0, life(TERM, 0), 1, proto::WorkerStatus::Pending as i32)
    );
    assert_eq!(
        (stored.status, stored.revision, store.epoch()),
        (WorkerStatus::Pending, 1, 1)
    );
    let other = "grpc://10.0.0.6:8000";
    let unset = proto::RegisterWorkerRequest {
        spec: Some(spec(other)),
        ..Default::default()
    };
    let told = door
        .register(&operator(), under(TERM), &unset)
        .expect("registered");
    assert!(matches!(told.event, Some(Event::Registered(_))));
    assert_eq!((told.membership_epoch, told.seq, told.term), (2, 3, TERM));
}

#[test]
fn a_second_add_is_refused_and_writes_nothing() {
    let (store, door) = door();
    door.register(&operator(), under(TERM), &ask(spec(URL), Mode::Add))
        .expect("registered");
    let refused = door
        .register(&operator(), under(TERM), &ask(spec(URL), Mode::Add))
        .expect_err("the URL stands");
    assert_eq!(refused.code(), Code::AlreadyExists);
    assert_eq!(
        refused.message(),
        format!(
            "the URL is registered as worker {:016x} at revision 1",
            numbered(URL, 0).0
        )
    );
    assert!(!refused.message().contains("10.0.0.5"));
    assert_eq!(store.epoch(), 1);
}

#[test]
fn an_add_over_a_row_written_around_the_holder_is_refused_and_lays_nothing() {
    for engine in [URL, ""] {
        let (store, door) = door();
        let facts = WorkerFacts {
            key: URL.to_owned(),
            engine: engine.to_owned(),
            incarnation: 1,
            wire_modes: WireModes::GRPC,
            models: vec!["model-a".to_owned()],
            ..WorkerFacts::default()
        };
        store.upsert_by(facts, Registrant::Control);
        let stood = (store.epoch(), store.by_key(URL));
        let refused = |code: Code, why: &str| {
            let refused = door
                .register(&operator(), under(TERM), &ask(spec(URL), Mode::Add))
                .expect_err(why);
            assert_eq!(refused.code(), code, "engine {engine:?}: {why}");
            assert_eq!((store.epoch(), store.by_key(URL)), stood);
        };
        for _ in 0..2 {
            refused(Code::Aborted, "decided over no object");
            assert!(door.objects.is_empty(), "a refused add lays nothing");
        }
        lay_standing(&door.objects, &store);
        refused(Code::AlreadyExists, "the URL stands");
        assert_eq!(door.objects.len(), 1, "the cut laid it");
    }
}

#[test]
fn a_replace_wants_a_standing_row_and_makes_its_next_incarnation() {
    let (store, door) = door();
    let absent = door
        .register(&operator(), under(TERM), &ask(spec(URL), Mode::Replace))
        .expect_err("nothing to replace");
    assert_eq!(absent.code(), Code::NotFound);
    let bare = proto::WorkerSpec {
        url: URL.to_owned(),
        models: vec!["model-a".to_owned()],
        ..Default::default()
    };
    let roleless = proto::WorkerSpec {
        wire: proto::WireMode::Grpc as i32,
        ..bare.clone()
    };
    for unsaid in [bare.clone(), roleless] {
        let absent = door
            .register(&operator(), under(TERM), &ask(unsaid, Mode::Replace))
            .expect_err("nothing to replace");
        assert_eq!(
            (absent.code(), absent.message()),
            (Code::NotFound, "no worker is registered under the URL")
        );
    }
    let wide = |over: proto::WorkerSpec| proto::WorkerSpec {
        models: vec!["m".repeat(257)],
        ..over
    };
    let labelled = |over: proto::WorkerSpec| proto::WorkerSpec {
        labels: (0..129)
            .map(|n| (format!("label-{n}"), String::new()))
            .collect(),
        ..over
    };
    let models = "spec.models: a model id is at most 256 bytes";
    let labels = "spec.labels: a row holds at most 128 labels";
    for (past, field) in [
        (wide(spec(URL)), models),
        (wide(bare.clone()), models),
        (labelled(spec(URL)), labels),
        (labelled(bare.clone()), labels),
    ] {
        let refused = door
            .register(&operator(), under(TERM), &ask(past, Mode::Replace))
            .expect_err("past a bound");
        assert_eq!(
            (refused.code(), refused.message()),
            (Code::InvalidArgument, field)
        );
    }
    let unnamed = door
        .register(&operator(), under(TERM), &ask(bare, Mode::Upsert))
        .expect_err("a new row names its wire");
    assert_eq!(unnamed.code(), Code::InvalidArgument);
    assert_eq!(store.epoch(), 0);

    door.register(&operator(), under(TERM), &ask(spec(URL), Mode::Add))
        .expect("registered");
    let old = door
        .objects
        .told_row(&store, numbered(URL, 0))
        .expect("the first life");
    door.connect_row(old.id, old.revision, TERM);
    let old = door
        .objects
        .told_row(&store, old.id)
        .expect("the first life, ready");

    let told = door
        .register(&operator(), under(TERM), &ask(spec(URL), Mode::Replace))
        .expect("replaced");
    let new = door
        .objects
        .told_row(&store, numbered(URL, 1))
        .expect("the second life");
    assert_eq!(door.objects.read_row(old.id), None);
    assert_eq!(
        told.event,
        Some(Event::Replaced(proto::Replaced {
            old: Some(super::super::worker_wire::row(&old)),
            new: Some(super::super::worker_wire::row(&new)),
            state_carried: true,
        }))
    );
    assert_eq!((new.status, new.revision), (WorkerStatus::Ready, 1));
}

#[test]
fn many_short_model_ids_register_and_a_list_past_the_row_size_is_refused() {
    let (store, door) = door();
    let heavy = proto::WorkerSpec {
        models: vec!["m".repeat(256); 64],
        ..spec(URL)
    };
    let status = door
        .register(&operator(), under(TERM), &ask(heavy, Mode::Add))
        .expect_err("past the row's size");
    assert_eq!(
        (status.code(), status.message()),
        (
            Code::InvalidArgument,
            "spec: a row is at most 16384 bytes on the wire"
        )
    );
    assert_eq!(store.epoch(), 0);

    let short = proto::WorkerSpec {
        models: (0..129).map(|n| n.to_string()).collect(),
        ..spec(URL)
    };
    let wrote = door
        .register(&operator(), under(TERM), &ask(short.clone(), Mode::Add))
        .expect("the ids fit");
    assert_eq!(row_of(&wrote).models, short.models);
    assert_eq!(
        door.objects
            .read_row_under(URL)
            .expect("the row")
            .facts
            .models,
        short.models
    );
}

#[test]
fn a_replacement_says_carried_only_where_the_status_came_over() {
    let (store, door) = door();
    let waited = |spec, mode| proto::RegisterWorkerRequest {
        wait_ready: true,
        ..ask(spec, mode)
    };
    door.register(&operator(), under(TERM), &waited(unchecked(URL), Mode::Add))
        .expect("registered");
    let told = door
        .register(
            &operator(),
            under(TERM),
            &waited(unchecked(URL), Mode::Replace),
        )
        .expect("replaced");
    let Some(Event::Replaced(same)) = told.event else {
        panic!("a replacement: {told:?}");
    };
    assert!(same.state_carried);
    let other = proto::WorkerSpec {
        models: vec!["model-b".to_owned()],
        ..unchecked(URL)
    };
    let told = door
        .register(&operator(), under(TERM), &waited(other, Mode::Replace))
        .expect("replaced");
    let Some(Event::Replaced(fresh)) = told.event else {
        panic!("a replacement: {told:?}");
    };
    assert!(!fresh.state_carried);
    assert_eq!(
        fresh.new.map(|new| new.status),
        Some(proto::WorkerStatus::Ready as i32)
    );
    assert_eq!(
        door.objects
            .told_row_under(&store, URL)
            .map(|row| row.status),
        Some(WorkerStatus::Ready)
    );
}

#[test]
fn an_upsert_of_equal_facts_writes_nothing_and_answers_the_row_unmoved() {
    let (store, door) = door();
    door.register(&operator(), under(TERM), &ask(spec(URL), Mode::Upsert))
        .expect("registered");
    let stood = door
        .objects
        .told_row(&store, numbered(URL, 0))
        .expect("the row");
    for _ in 0..3 {
        let told = door
            .register(&operator(), under(TERM), &ask(spec(URL), Mode::Upsert))
            .expect("answered");
        assert_eq!(
            told,
            proto::WorkerEvent {
                seq: 2,
                membership_epoch: 1,
                event: Some(Event::Relabelled(super::super::worker_wire::row(&stood))),
                term: TERM,
                ..Default::default()
            }
        );
    }
    assert_eq!(store.epoch(), 1);
    assert_eq!(door.objects.told_row(&store, stood.id), Some(stood));
}

#[test]
fn an_upsert_changes_a_standing_row_in_place_or_makes_a_new_incarnation() {
    let (_, door) = door();
    door.register(&operator(), under(TERM), &ask(spec(URL), Mode::Add))
        .expect("registered");
    let first = numbered(URL, 0);

    let labelled = proto::WorkerSpec {
        labels: [("tier".to_owned(), "gold".to_owned())].into(),
        ..spec(URL)
    };
    let told = door
        .register(
            &operator(),
            under(TERM),
            &ask(labelled.clone(), Mode::Upsert),
        )
        .expect("relabelled");
    assert!(matches!(told.event, Some(Event::Relabelled(_))));
    let row = row_of(&told);
    assert_eq!(
        (row.id, row.incarnation, row.revision),
        (first.0, life(TERM, 0), 2)
    );
    assert_eq!(row.labels.get("tier").map(String::as_str), Some("gold"));
    assert_eq!(told.membership_epoch, 2);

    let decode = proto::WorkerSpec {
        role: proto::Role::Decode as i32,
        ..labelled
    };
    let told = door
        .register(&operator(), under(TERM), &ask(decode.clone(), Mode::Upsert))
        .expect("replaced");
    let Some(Event::Replaced(replaced)) = told.event else {
        panic!("a change of role is a replacement: {told:?}");
    };
    assert!(!replaced.state_carried);
    let new = replaced.new.expect("the new row");
    assert_eq!(
        (new.id, new.incarnation, new.revision),
        (numbered(URL, 1).0, life(TERM, 1), 1)
    );
    assert_eq!(replaced.old.map(|old| old.id), Some(first.0));
    assert_eq!(door.objects.read_row(first), None);

    let remodelled = proto::WorkerSpec {
        models: vec!["model-b".to_owned()],
        ..decode
    };
    let rewired = proto::WorkerSpec {
        wire: proto::WireMode::Http as i32,
        ..remodelled.clone()
    };
    for (what, changed) in [("models", remodelled), ("wire", rewired.clone())] {
        let stood = door.objects.read_row_under(URL).expect("the row");
        let told = door
            .register(&operator(), under(TERM), &ask(changed, Mode::Upsert))
            .expect("replaced");
        let Some(Event::Replaced(replaced)) = told.event else {
            panic!("a change of {what} is a replacement: {told:?}");
        };
        assert_eq!(replaced.old.map(|old| old.id), Some(stood.id.0), "{what}");
        assert_eq!(door.objects.read_row(stood.id), None, "{what}");
    }

    // The row takes images since its first registration, which stated no word of them: the word
    // that moves it is that the worker takes none.
    let stating = proto::WorkerSpec {
        demand_facts: Some(proto::DemandFacts {
            runtime: 7,
            ..Default::default()
        }),
        ..rewired
    };
    let blind = proto::WorkerSpec {
        vision: Some(false),
        ..stating.clone()
    };
    let changes = [
        ("demand facts", stating.clone()),
        ("whether it takes images", blind.clone()),
    ];
    for (what, changed) in changes {
        let stood = door.objects.read_row_under(URL).expect("the row");
        let told = door
            .register(&operator(), under(TERM), &ask(changed, Mode::Upsert))
            .expect("relabelled");
        assert!(
            matches!(told.event, Some(Event::Relabelled(_))),
            "a change of {what} is made in place: {told:?}"
        );
        let row = row_of(&told);
        assert_eq!(
            (row.id, row.incarnation, row.revision),
            (stood.id.0, stood.facts.incarnation, stood.revision + 1),
            "{what}"
        );
        let stands = door.objects.read_row_under(URL).expect("the row");
        assert_eq!(
            (stands.id, stands.status),
            (stood.id, stood.status),
            "{what}"
        );
    }

    // A bit left out keeps the row's, so a registration that states the block and leaves the bit
    // out writes nothing.
    let stood = door.objects.read_row_under(URL).expect("the row");
    assert_eq!(stood.facts.demand_facts.runtime, 7);
    assert!(!stood.facts.vision);
    for again in [blind, stating] {
        let told = door
            .register(&operator(), under(TERM), &ask(again, Mode::Upsert))
            .expect("answered");
        assert!(matches!(told.event, Some(Event::Relabelled(_))));
        assert_eq!(door.objects.read_row_under(URL).as_ref(), Some(&stood));
    }
}

#[test]
fn an_upsert_of_the_same_models_in_another_order_is_made_in_place() {
    let (store, door) = door();
    let listing = |models: &[&str]| proto::WorkerSpec {
        models: models.iter().map(|&model| model.to_owned()).collect(),
        ..unchecked(URL)
    };
    let two = listing(&["model-a", "model-b"]);
    let told = door
        .register(&operator(), under(TERM), &ask(two.clone(), Mode::Add))
        .expect("registered");
    let first = row_of(&told);
    assert_eq!(
        door.objects
            .told_row_under(&store, URL)
            .map(|row| row.status),
        Some(WorkerStatus::Ready)
    );
    for stated in [
        &["model-b", "model-a"][..],
        &["model-a", "model-b", "model-a"][..],
    ] {
        let told = door
            .register(
                &operator(),
                under(TERM),
                &ask(listing(stated), Mode::Upsert),
            )
            .expect("reordered");
        let Some(Event::Relabelled(row)) = told.event else {
            panic!("a reorder is made in place: {told:?}");
        };
        assert_eq!((row.id, row.incarnation), (first.id, first.incarnation));
        assert_eq!(row.models, stated);
        assert_eq!(row.status, proto::WorkerStatus::Ready as i32);
    }
    let told = door
        .register(&operator(), under(TERM), &ask(two, Mode::Replace))
        .expect("replaced");
    let Some(Event::Replaced(replaced)) = told.event else {
        panic!("a replacement: {told:?}");
    };
    assert!(replaced.state_carried);
}

#[test]
fn a_wait_for_a_checked_worker_and_a_request_out_of_order_are_refused_by_name() {
    let (store, door) = door();
    let waited = proto::RegisterWorkerRequest {
        wait_ready: true,
        ..ask(spec(URL), Mode::Add)
    };
    let bare = proto::RegisterWorkerRequest::default();
    let unknown = proto::RegisterWorkerRequest {
        mode: 9,
        ..ask(spec(URL), Mode::Add)
    };
    let wide = ask(
        proto::WorkerSpec {
            dp_size: 65,
            ..spec(URL)
        },
        Mode::Add,
    );
    for (request, path) in [
        (waited, "wait_ready: "),
        (bare, "spec: "),
        (unknown, "mode: "),
        (wide, "spec.dp_size: "),
    ] {
        let refused = door
            .register(&operator(), under(TERM), &request)
            .expect_err("refused");
        assert_eq!(refused.code(), Code::InvalidArgument, "{path}");
        assert!(
            refused.message().starts_with(path),
            "{path}: {}",
            refused.message()
        );
    }
    assert_eq!(store.epoch(), 0);
}

#[test]
fn an_answer_carries_the_place_of_its_calls_write_under_that_places_term() {
    let (store, door) = door();
    let told = door
        .register(&operator(), under(TERM), &ask(unchecked(URL), Mode::Add))
        .expect("registered");
    assert_eq!((told.seq, told.term, told.membership_epoch), (2, TERM, 1));
    assert_eq!(row_of(&told).status, proto::WorkerStatus::Pending as i32);
    let other = "grpc://10.0.0.6:8000";
    let waited = proto::RegisterWorkerRequest {
        wait_ready: true,
        ..ask(unchecked(other), Mode::Add)
    };
    let told = door
        .register(&operator(), under(TERM), &waited)
        .expect("registered");
    assert_eq!((told.seq, told.term, told.membership_epoch), (5, TERM, 4));
    assert_eq!(row_of(&told).status, proto::WorkerStatus::Ready as i32);
    MemoryStore::set_term(store.as_ref(), TERM + 1);
    let told = door
        .register(
            &operator(),
            under(TERM + 1),
            &ask(unchecked(other), Mode::Upsert),
        )
        .expect("answered");
    assert_eq!(
        (told.seq, told.term, told.membership_epoch),
        (6, TERM + 1, 4)
    );
    let drain = proto::DeregisterWorkerRequest {
        worker_id: row_of(&told).id,
        revision: row_of(&told).revision,
        drain: true,
    };
    let told = door
        .deregister(&operator(), under(TERM + 1), &drain)
        .expect("draining");
    assert_eq!(
        (told.seq, told.term, told.membership_epoch),
        (7, TERM + 1, 5)
    );
}

#[test]
fn a_row_past_a_bound_is_refused_by_name_and_nothing_is_written() {
    fn labelled(count: usize) -> proto::WorkerSpec {
        let labels = (0..count).map(|n| (n.to_string(), "v".repeat(4_096)));
        proto::WorkerSpec {
            labels: labels.collect(),
            ..spec(URL)
        }
    }
    let (store, door) = door();
    let long = ask(spec(&"u".repeat(2_049)), Mode::Add);
    let heavy = ask(labelled(4), Mode::Add);
    for (request, path) in [(long, "spec.url: "), (heavy, "spec: ")] {
        let refused = door
            .register(&operator(), under(TERM), &request)
            .expect_err("refused");
        assert_eq!(refused.code(), Code::InvalidArgument, "{path}");
        assert!(
            refused.message().starts_with(path),
            "{path}: {}",
            refused.message()
        );
    }
    assert_eq!(store.epoch(), 0);
    let row = row_of(
        &door
            .register(&operator(), under(TERM), &ask(labelled(3), Mode::Add))
            .expect("registered"),
    );
    let fourth = proto::PatchWorkerRequest {
        worker_id: row.id,
        labels: [("3".to_owned(), "v".repeat(4_096))].into(),
        revision: row.revision,
        ..Default::default()
    };
    let refused = door
        .patch(&operator(), under(TERM), &fourth)
        .expect_err("refused");
    assert_eq!(refused.code(), Code::InvalidArgument);
    assert!(
        refused.message().starts_with("labels: "),
        "{}",
        refused.message()
    );
    let stands = door.objects.read_row(numbered(URL, 0)).expect("the row");
    assert_eq!(
        (stands.revision, stands.facts.labels.len(), store.epoch()),
        (1, 3, 1)
    );
}

#[test]
fn a_registration_states_its_bootstrap_port_and_a_change_of_it_is_made_in_place() {
    let (store, door) = door();
    let with = |bootstrap_port| proto::WorkerSpec {
        pairing: Some(proto::PairingDescriptor {
            bootstrap_port,
            ..Default::default()
        }),
        ..spec(URL)
    };
    let port =
        |told: &proto::WorkerEvent| row_of(told).pairing.map(|pairing| pairing.bootstrap_port);
    let told = door
        .register(&operator(), under(TERM), &ask(with(8_998), Mode::Add))
        .expect("registered");
    let first = row_of(&told);
    assert_eq!(port(&told), Some(8_998));
    assert_eq!(
        door.objects
            .read_row_under(URL)
            .and_then(|row| row.facts.bootstrap_port),
        Some(8_998)
    );

    let told = door
        .register(&operator(), under(TERM), &ask(with(9_001), Mode::Upsert))
        .expect("relabelled");
    assert!(matches!(told.event, Some(Event::Relabelled(_))));
    let moved = row_of(&told);
    assert_eq!((moved.id, moved.revision), (first.id, first.revision + 1));
    assert_eq!(port(&told), Some(9_001));

    let told = door
        .register(&operator(), under(TERM), &ask(spec(URL), Mode::Upsert))
        .expect("answered");
    assert_eq!(port(&told), Some(9_001));
    assert_eq!((told.membership_epoch, store.epoch()), (2, 2));

    let told = door
        .register(&operator(), under(TERM), &ask(spec(URL), Mode::Replace))
        .expect("replaced");
    let next = row_of(&told);
    assert_ne!(next.id, first.id, "a life of its own");
    assert_eq!(port(&told), Some(9_001));

    let removal = proto::DeregisterWorkerRequest {
        worker_id: next.id,
        revision: next.revision,
        drain: false,
    };
    door.deregister(&operator(), under(TERM), &removal)
        .expect("removed");
    let told = door
        .register(&operator(), under(TERM), &ask(spec(URL), Mode::Add))
        .expect("registered again");
    assert_eq!(row_of(&told).pairing, None);

    let other = "grpc://10.0.0.6:8000";
    let told = door
        .register(&operator(), under(TERM), &ask(spec(other), Mode::Add))
        .expect("registered");
    assert_eq!(row_of(&told).pairing, None);
}

#[test]
fn a_membership_reply_after_a_same_term_restore_refuses_to_name_the_replacement_leader() {
    use crate::service::elector::Take;

    let (_, door_a) = door();
    let take_a = Take {
        holder: "leader-a@10.0.0.1:30100".to_owned(),
        stamp: 11,
    };
    let take_b = Take {
        holder: "leader-b@10.0.0.2:30100".to_owned(),
        stamp: 22,
    };
    door_a.log.note_take(TERM, None, false, take_a.clone());

    let normal = door_a
        .register(
            &operator(),
            under(TERM),
            &ask(spec("grpc://10.0.0.9:8000"), Mode::Add),
        )
        .expect("registered");
    assert_eq!(
        (normal.acquired_at_micros, normal.acquired_by.as_str()),
        (take_a.stamp, take_a.holder.as_str())
    );

    let by = operator();
    let request = ask(spec(URL), Mode::Add);
    let result = door_a.call("RegisterWorker", &by, under(TERM), |term| {
        let told = door_a.upsert(&by, &Registrant::Control, term, &request)?;
        assert!(door_a.log.retire_lead(TERM, || true), "retired old lead");
        door_a
            .log
            .restoring_as(Some(&(take_b.clone(), TERM)), || {
                door_a.log.restart(Position {
                    seq: told.seq,
                    term: TERM,
                })
            })
            .expect("restored under replacement take");
        Ok(told)
    });
    let told = result.expect("original write still answers");
    assert_eq!(
        (told.acquired_at_micros, told.acquired_by.as_str()),
        (take_a.stamp, take_a.holder.as_str()),
        "reply must carry the take that wrote the event, not the replacement leader"
    );

    // An unchanged read before a same-term restore keeps its writer, and one after is refused.
    let (_, door_b) = door();
    door_b.log.note_take(TERM, None, false, take_a.clone());
    door_b
        .register(&operator(), under(TERM), &ask(spec(URL), Mode::Add))
        .expect("seeded");
    let unchanged_req = ask(spec(URL), Mode::Upsert);
    let kept = door_b
        .call("RegisterWorker", &by, under(TERM), |term| {
            let told = door_b.upsert(&by, &Registrant::Control, term, &unchanged_req)?;
            assert!(door_b.log.retire_lead(TERM, || true), "retired old lead");
            door_b
                .log
                .restoring_as(Some(&(take_b.clone(), TERM)), || {
                    door_b.log.restart(Position {
                        seq: told.seq,
                        term: TERM,
                    })
                })
                .expect("restored under replacement take");
            Ok(told)
        })
        .expect("pre-restore read keeps its writer");
    assert_eq!(
        (kept.acquired_at_micros, kept.acquired_by.as_str()),
        (take_a.stamp, take_a.holder.as_str())
    );

    let (_, door_c) = door();
    door_c.log.note_take(TERM, None, false, take_a.clone());
    let seeded = door_c
        .register(&operator(), under(TERM), &ask(spec(URL), Mode::Add))
        .expect("seeded");
    let refused = door_c
        .call("RegisterWorker", &by, under(TERM), |term| {
            assert!(door_c.log.retire_lead(TERM, || true), "retired old lead");
            door_c
                .log
                .restoring_as(Some(&(take_b.clone(), TERM)), || {
                    door_c.log.restart(Position {
                        seq: seeded.seq,
                        term: TERM,
                    })
                })
                .expect("restored under replacement take");
            door_c.upsert(&by, &Registrant::Control, term, &unchanged_req)
        })
        .expect_err("no-write reply across a same-term restore must be refused");
    assert_eq!(refused.code(), Code::Unavailable);
}

#[test]
fn a_wait_ready_registration_after_a_same_term_restore_never_returns_an_unsigned_cursor() {
    use crate::service::elector::Take;

    let take_a = Take {
        holder: "leader-a@10.0.0.1:30100".to_owned(),
        stamp: 11,
    };
    let take_b = Take {
        holder: "leader-b@10.0.0.2:30100".to_owned(),
        stamp: 22,
    };
    let by = operator();

    // Single-rank wait_ready with unchecked worker: registration at n, connect signal at n+1.
    let (_, door_single) = door();
    door_single.log.note_take(TERM, None, false, take_a.clone());
    let wait_req = proto::RegisterWorkerRequest {
        wait_ready: true,
        ..ask(unchecked(URL), Mode::Add)
    };
    let told = door_single
        .call("RegisterWorker", &by, under(TERM), |term| {
            let told = door_single.upsert(&by, &Registrant::Control, term, &wait_req)?;
            assert!(door_single.log.retire_lead(TERM, || true), "retired");
            door_single
                .log
                .restoring_as(Some(&(take_b.clone(), TERM)), || {
                    door_single.log.restart(Position {
                        seq: told.seq,
                        term: TERM,
                    })
                })
                .expect("restored");
            Ok(told)
        })
        .expect("wait_ready write answers with its own writer");
    assert_eq!(told.seq, 3, "connect signal advanced past registration seq");
    assert_eq!(
        (told.acquired_at_micros, told.acquired_by.as_str()),
        (take_a.stamp, take_a.holder.as_str()),
        "wait_ready reply must carry leader-a, never an unsigned cursor or leader-b"
    );

    // Multi-rank wait_ready with unchecked workers also carries leader-a across a restore.
    let (_, door_ranks) = door();
    door_ranks.log.note_take(TERM, None, false, take_a.clone());
    let ranks_req = proto::RegisterWorkerRequest {
        wait_ready: true,
        ..ask(
            proto::WorkerSpec {
                dp_size: 2,
                ..unchecked(URL)
            },
            Mode::Add,
        )
    };
    let told = door_ranks
        .call("RegisterWorker", &by, under(TERM), |term| {
            let told = door_ranks.upsert(&by, &Registrant::Control, term, &ranks_req)?;
            assert!(door_ranks.log.retire_lead(TERM, || true), "retired");
            door_ranks
                .log
                .restoring_as(Some(&(take_b.clone(), TERM)), || {
                    door_ranks.log.restart(Position {
                        seq: told.seq,
                        term: TERM,
                    })
                })
                .expect("restored");
            Ok(told)
        })
        .expect("ranks wait_ready answers with its own writer");
    assert_eq!(
        (told.acquired_at_micros, told.acquired_by.as_str()),
        (take_a.stamp, take_a.holder.as_str())
    );

    // A position mismatch after a restart must be refused rather than returned unsigned.
    let (_, door_mismatch) = door();
    door_mismatch
        .log
        .note_take(TERM, None, false, take_a.clone());
    let req = ask(spec(URL), Mode::Add);
    let refused = door_mismatch
        .call("RegisterWorker", &by, under(TERM), |term| {
            let mut told = door_mismatch.upsert(&by, &Registrant::Control, term, &req)?;
            told.seq += 1;
            assert!(door_mismatch.log.retire_lead(TERM, || true), "retired");
            door_mismatch
                .log
                .restoring_as(Some(&(take_b.clone(), TERM)), || {
                    door_mismatch.log.restart(Position {
                        seq: told.seq,
                        term: TERM,
                    })
                })
                .expect("restored");
            Ok(told)
        })
        .expect_err("position mismatch after restore must not return an unsigned cursor");
    assert_eq!(refused.code(), Code::Unavailable);

    // A same-term restore between lay_row and published() must keep the committed write's own
    // position and writer, never adopting the replacement leader's restored head or take.
    let (_, log, _) = journaled_from(&LeasePlace::Process, 0);
    struct RestoresAfterWrite {
        log: Arc<replication::Log>,
        take_b: Take,
        done: AtomicBool,
    }
    impl store::Journal for RestoresAfterWrite {
        fn member(
            &self,
            at: Option<Position>,
            term: Option<u64>,
            epoch: u64,
            change: store::MembershipChange,
            row: Option<&WorkerRow>,
            left: Option<&WorkerRow>,
        ) -> bool {
            let ok = self.log.member(at, term, epoch, change, row, left);
            if !self.done.swap(true, Ordering::Relaxed) {
                assert!(self.log.retire_lead(TERM, || true));
                self.log
                    .restoring_as(Some(&(self.take_b.clone(), TERM)), || {
                        self.log.restart(Position {
                            seq: 40,
                            term: TERM,
                        })
                    })
                    .expect("same-term restore");
            }
            ok
        }
        fn status(
            &self,
            at: Option<Position>,
            term: Option<u64>,
            epoch: u64,
            id: WorkerId,
            from: WorkerStatus,
            to: WorkerStatus,
            overloaded: bool,
            models: Arc<[String]>,
        ) -> bool {
            self.log
                .status(at, term, epoch, id, from, to, overloaded, models)
        }
        fn generation(&self, at: Option<Position>, generation: u64) {
            self.log.generation(at, generation);
        }
        fn term_rose(&self, term: u64) {
            self.log.term_rose(term);
        }
        fn term_followed(&self, at: Position) {
            self.log.term_followed(at);
        }
        fn head(&self) -> Position {
            self.log.head()
        }
        fn followed(&self) -> Option<u64> {
            self.log.followed()
        }
        fn led(&self) -> Option<u64> {
            self.log.led()
        }
        fn released(&self) {
            self.log.released();
        }
        fn restart(&self, at: Position) -> bool {
            self.log.restart(at).is_ok()
        }
    }
    let journal = Arc::new(RestoresAfterWrite {
        log: Arc::clone(&log),
        take_b: take_b.clone(),
        done: AtomicBool::new(false),
    });
    let store = Arc::new(MemoryStore::journaled(journal).with_decision_slots(1));
    MemoryStore::set_term(store.as_ref(), TERM);
    log.note_take(TERM, None, false, take_a.clone());
    let door_mid = MembershipCalls::based(Arc::clone(&store), log, 0, holder(&store));
    let told = door_mid
        .register(&by, under(TERM), &wait_req)
        .expect("committed write answers its own position");
    assert_eq!((told.seq, told.term), (2, TERM));
    assert_eq!(
        (told.acquired_at_micros, told.acquired_by.as_str()),
        (take_a.stamp, take_a.holder.as_str()),
        "mid-call same-term restore must not adopt replacement head or take"
    );
}

#[test]
fn a_wait_ready_restore_after_connect_never_rewinds_the_cursor_behind_ready() {
    use crate::service::elector::Take;

    let take_a = Take {
        holder: "leader-a@10.0.0.1:30100".to_owned(),
        stamp: 11,
    };
    let take_b = Take {
        holder: "leader-b@10.0.0.2:30100".to_owned(),
        stamp: 22,
    };
    let by = operator();
    let wait_req = proto::RegisterWorkerRequest {
        wait_ready: true,
        ..ask(unchecked(URL), Mode::Add)
    };

    // Case 1: restore lands right after connect_row commits Ready at seq 3 (before published_health).
    // Case 2: restore lands inside head(), which published_health calls before it reads any health.
    for restore_in_head in [false, true] {
        let (_, log, _) = journaled_from(&LeasePlace::Process, 0);
        struct RestoresAfterConnect {
            log: Arc<replication::Log>,
            take_b: Take,
            restore_in_head: bool,
            connected: AtomicBool,
            done: AtomicBool,
        }
        impl RestoresAfterConnect {
            fn trigger(&self) {
                if !self.done.swap(true, Ordering::Relaxed) {
                    assert!(self.log.retire_lead(TERM, || true));
                    self.log
                        .restoring_as(Some(&(self.take_b.clone(), TERM)), || {
                            self.log.restart(Position {
                                seq: 40,
                                term: TERM,
                            })
                        })
                        .expect("same-term restore");
                }
            }
        }
        impl store::Journal for RestoresAfterConnect {
            fn member(
                &self,
                at: Option<Position>,
                term: Option<u64>,
                epoch: u64,
                change: store::MembershipChange,
                row: Option<&WorkerRow>,
                left: Option<&WorkerRow>,
            ) -> bool {
                self.log.member(at, term, epoch, change, row, left)
            }
            fn status(
                &self,
                at: Option<Position>,
                term: Option<u64>,
                epoch: u64,
                id: WorkerId,
                from: WorkerStatus,
                to: WorkerStatus,
                overloaded: bool,
                models: Arc<[String]>,
            ) -> bool {
                let ok = self
                    .log
                    .status(at, term, epoch, id, from, to, overloaded, models);
                self.connected.store(true, Ordering::Relaxed);
                if !self.restore_in_head {
                    self.trigger();
                }
                ok
            }
            fn generation(&self, at: Option<Position>, generation: u64) {
                self.log.generation(at, generation);
            }
            fn term_rose(&self, term: u64) {
                self.log.term_rose(term);
            }
            fn term_followed(&self, at: Position) {
                self.log.term_followed(at);
            }
            fn head(&self) -> Position {
                let head = self.log.head();
                if self.restore_in_head && self.connected.load(Ordering::Relaxed) {
                    self.trigger();
                }
                head
            }
            fn followed(&self) -> Option<u64> {
                self.log.followed()
            }
            fn led(&self) -> Option<u64> {
                self.log.led()
            }
            fn released(&self) {
                self.log.released();
            }
            fn restart(&self, at: Position) -> bool {
                self.log.restart(at).is_ok()
            }
        }
        let journal = Arc::new(RestoresAfterConnect {
            log: Arc::clone(&log),
            take_b: take_b.clone(),
            restore_in_head,
            connected: AtomicBool::new(false),
            done: AtomicBool::new(false),
        });
        let store = Arc::new(MemoryStore::journaled(journal).with_decision_slots(1));
        MemoryStore::set_term(store.as_ref(), TERM);
        log.note_take(TERM, None, false, take_a.clone());
        let door_c = MembershipCalls::based(Arc::clone(&store), log, 0, holder(&store));
        let refused = door_c
            .register(&by, under(TERM), &wait_req)
            .expect_err("wait_ready after connect succeeded must not fall back to Pending");
        assert_eq!(
            refused.code(),
            Code::Unavailable,
            "restore_in_head={restore_in_head}: must return Unavailable after connect + restore"
        );
    }
}

#[test]
fn a_wait_ready_relabel_across_an_equal_epoch_checkpoint_restore_never_returns_restored_health() {
    use std::sync::Weak;

    use crate::service::elector::Take;

    let take_a = Take {
        holder: "leader-a@10.0.0.1:30100".to_owned(),
        stamp: 11,
    };
    let take_b = Take {
        holder: "leader-b@10.0.0.2:30100".to_owned(),
        stamp: 22,
    };
    let by = operator();
    let initial = proto::RegisterWorkerRequest {
        wait_ready: true,
        ..ask(unchecked(URL), Mode::Add)
    };

    // Leader B starts from the same unchecked Ready worker (epoch 2, seq 3) and drains it at
    // epoch 3, seq 4.
    let (store_b, door_b) = door();
    door_b.log.note_take(TERM, None, false, take_b.clone());
    let ready_b = door_b
        .register(&by, under(TERM), &initial)
        .expect("B registers ready");
    let id_b = row_of(&ready_b).id;
    let rev_b = row_of(&ready_b).revision;
    let drained_b = door_b
        .deregister(
            &by,
            under(TERM),
            &proto::DeregisterWorkerRequest {
                worker_id: id_b,
                revision: rev_b,
                drain: true,
            },
        )
        .expect("B drains worker");
    assert_eq!((drained_b.seq, drained_b.membership_epoch), (4, 3));
    let cut_b = door_b.objects.checkpoint(&store_b);
    assert_eq!((cut_b.at.seq, cut_b.epoch), (4, 3));
    assert_eq!(cut_b.rows[0].status, WorkerStatus::Draining);

    // Leader A restores B's equal-epoch Draining checkpoint right after A's relabel commits at
    // epoch 3, seq 4 (before published() runs).
    let (_, log_a, _) = journaled_from(&LeasePlace::Process, 0);
    struct RestoresCheckpoint {
        log: Arc<replication::Log>,
        store: Mutex<Weak<MemoryStore>>,
        cut: Mutex<Option<store::StoreCheckpoint>>,
        take_b: Take,
        armed: AtomicBool,
    }
    impl store::Journal for RestoresCheckpoint {
        fn member(
            &self,
            at: Option<Position>,
            term: Option<u64>,
            epoch: u64,
            change: store::MembershipChange,
            row: Option<&WorkerRow>,
            left: Option<&WorkerRow>,
        ) -> bool {
            self.log.member(at, term, epoch, change, row, left)
        }
        fn status(
            &self,
            at: Option<Position>,
            term: Option<u64>,
            epoch: u64,
            id: WorkerId,
            from: WorkerStatus,
            to: WorkerStatus,
            overloaded: bool,
            models: Arc<[String]>,
        ) -> bool {
            self.log
                .status(at, term, epoch, id, from, to, overloaded, models)
        }
        fn generation(&self, at: Option<Position>, generation: u64) {
            self.log.generation(at, generation);
        }
        fn term_rose(&self, term: u64) {
            self.log.term_rose(term);
        }
        fn term_followed(&self, at: Position) {
            self.log.term_followed(at);
        }
        fn head(&self) -> Position {
            self.log.head()
        }
        fn followed(&self) -> Option<u64> {
            self.log.followed()
        }
        fn led(&self) -> Option<u64> {
            self.log.led()
        }
        fn released(&self) {
            self.log.released();
            if self.armed.swap(false, Ordering::Relaxed) {
                let cut = self.cut.lock().expect("cut").take().expect("armed cut");
                let store = self
                    .store
                    .lock()
                    .expect("store")
                    .upgrade()
                    .expect("store alive");
                assert!(self.log.retire_lead(TERM, || true));
                self.log
                    .restoring_as(Some(&(self.take_b.clone(), TERM)), || {
                        assert!(store.restore_from(cut), "equal-epoch checkpoint restored");
                    });
            }
        }
        fn restart(&self, at: Position) -> bool {
            self.log.restart(at).is_ok()
        }
    }
    let journal = Arc::new(RestoresCheckpoint {
        log: Arc::clone(&log_a),
        store: Mutex::new(Weak::new()),
        cut: Mutex::new(Some(cut_b)),
        take_b: take_b.clone(),
        armed: AtomicBool::new(false),
    });
    let store_a = Arc::new(MemoryStore::journaled(journal.clone()).with_decision_slots(1));
    *journal.store.lock().expect("store") = Arc::downgrade(&store_a);
    MemoryStore::set_term(store_a.as_ref(), TERM);
    log_a.note_take(TERM, None, false, take_a.clone());
    let door_a = MembershipCalls::based(Arc::clone(&store_a), log_a, 0, holder(&store_a));
    let ready_a = door_a
        .register(&by, under(TERM), &initial)
        .expect("A registers ready");
    assert_eq!(row_of(&ready_a).id, id_b);
    assert_eq!((ready_a.seq, ready_a.membership_epoch), (3, 2));

    journal.armed.store(true, Ordering::Relaxed);
    let relabel = proto::RegisterWorkerRequest {
        wait_ready: true,
        ..ask(
            proto::WorkerSpec {
                labels: [("tier".to_owned(), "gold".to_owned())].into(),
                ..unchecked(URL)
            },
            Mode::Upsert,
        )
    };
    let told = door_a
        .register(&by, under(TERM), &relabel)
        .expect("committed relabel answers from its own write");
    assert_eq!((told.seq, told.term, told.membership_epoch), (4, TERM, 3));
    assert_eq!(
        (told.acquired_at_micros, told.acquired_by.as_str()),
        (take_a.stamp, take_a.holder.as_str())
    );
    let answered = row_of(&told);
    assert_eq!(
        answered.status,
        proto::WorkerStatus::Ready as i32,
        "reply must keep leader A's Ready status, never leader B's restored Draining health"
    );
    assert_eq!(
        answered.labels.get("tier").map(String::as_str),
        Some("gold")
    );

    // Multi-rank equal-epoch checkpoint restore: B drains both ranks while A relabels both.
    let ranks_initial = proto::RegisterWorkerRequest {
        wait_ready: true,
        ..ask(
            proto::WorkerSpec {
                dp_size: 2,
                ..unchecked(URL)
            },
            Mode::Add,
        )
    };
    let (store_rb, door_rb) = door();
    door_rb.log.note_take(TERM, None, false, take_b.clone());
    let rb = door_rb
        .register(&by, under(TERM), &ranks_initial)
        .expect("B registers ranks ready");
    let Some(Event::Ranks(ranks_b)) = rb.event else {
        panic!("expected Ranks: {rb:?}");
    };
    for rank in &ranks_b.rows {
        let Some(proto::rank_row::Made::Registered(r)) = &rank.made else {
            panic!("expected Registered rank: {rank:?}");
        };
        door_rb
            .deregister(
                &by,
                under(TERM),
                &proto::DeregisterWorkerRequest {
                    worker_id: r.id,
                    revision: r.revision,
                    drain: true,
                },
            )
            .expect("B drains rank");
    }
    let cut_rb = door_rb.objects.checkpoint(&store_rb);
    assert_eq!(cut_rb.epoch, 6);
    assert!(cut_rb
        .rows
        .iter()
        .all(|r| r.status == WorkerStatus::Draining));

    let (_, log_ra, _) = journaled_from(&LeasePlace::Process, 0);
    struct RestoresAfterNthRelease {
        log: Arc<replication::Log>,
        store: Mutex<Weak<MemoryStore>>,
        cut: Mutex<Option<store::StoreCheckpoint>>,
        take_b: Take,
        remaining: AtomicUsize,
        fire: AtomicBool,
    }
    impl store::Journal for RestoresAfterNthRelease {
        fn member(
            &self,
            at: Option<Position>,
            term: Option<u64>,
            epoch: u64,
            change: store::MembershipChange,
            row: Option<&WorkerRow>,
            left: Option<&WorkerRow>,
        ) -> bool {
            let ok = self.log.member(at, term, epoch, change, row, left);
            if ok && self.remaining.fetch_sub(1, Ordering::Relaxed) == 1 {
                self.fire.store(true, Ordering::Relaxed);
            }
            ok
        }
        fn status(
            &self,
            at: Option<Position>,
            term: Option<u64>,
            epoch: u64,
            id: WorkerId,
            from: WorkerStatus,
            to: WorkerStatus,
            overloaded: bool,
            models: Arc<[String]>,
        ) -> bool {
            self.log
                .status(at, term, epoch, id, from, to, overloaded, models)
        }
        fn generation(&self, at: Option<Position>, generation: u64) {
            self.log.generation(at, generation);
        }
        fn term_rose(&self, term: u64) {
            self.log.term_rose(term);
        }
        fn term_followed(&self, at: Position) {
            self.log.term_followed(at);
        }
        fn head(&self) -> Position {
            self.log.head()
        }
        fn followed(&self) -> Option<u64> {
            self.log.followed()
        }
        fn led(&self) -> Option<u64> {
            self.log.led()
        }
        fn released(&self) {
            self.log.released();
            if self.fire.swap(false, Ordering::Relaxed) {
                let cut = self.cut.lock().expect("cut").take().expect("cut");
                let store = self
                    .store
                    .lock()
                    .expect("store")
                    .upgrade()
                    .expect("store alive");
                assert!(self.log.retire_lead(TERM, || true));
                self.log
                    .restoring_as(Some(&(self.take_b.clone(), TERM)), || {
                        assert!(store.restore_from(cut), "ranks checkpoint restored");
                    });
            }
        }
        fn restart(&self, at: Position) -> bool {
            self.log.restart(at).is_ok()
        }
    }
    let journal_r = Arc::new(RestoresAfterNthRelease {
        log: Arc::clone(&log_ra),
        store: Mutex::new(Weak::new()),
        cut: Mutex::new(Some(cut_rb)),
        take_b,
        remaining: AtomicUsize::new(usize::MAX),
        fire: AtomicBool::new(false),
    });
    let store_ra = Arc::new(MemoryStore::journaled(journal_r.clone()).with_decision_slots(1));
    *journal_r.store.lock().expect("store") = Arc::downgrade(&store_ra);
    MemoryStore::set_term(store_ra.as_ref(), TERM);
    log_ra.note_take(TERM, None, false, take_a.clone());
    let door_ra = MembershipCalls::based(Arc::clone(&store_ra), log_ra, 0, holder(&store_ra));
    door_ra
        .register(&by, under(TERM), &ranks_initial)
        .expect("A registers ranks ready");
    let ranks_relabel = proto::RegisterWorkerRequest {
        wait_ready: true,
        ..ask(
            proto::WorkerSpec {
                dp_size: 2,
                labels: [("tier".to_owned(), "gold".to_owned())].into(),
                ..unchecked(URL)
            },
            Mode::Upsert,
        )
    };
    // Relabeling 2 ranks produces 2 member releases; fire on the 2nd before published_health.
    journal_r.remaining.store(2, Ordering::Relaxed);
    let told_r = door_ra
        .register(&by, under(TERM), &ranks_relabel)
        .expect("committed ranks relabel answers from its own writes");
    assert_eq!(
        (told_r.seq, told_r.term, told_r.membership_epoch),
        (7, TERM, 6)
    );
    assert_eq!(
        (told_r.acquired_at_micros, told_r.acquired_by.as_str()),
        (take_a.stamp, take_a.holder.as_str())
    );
    let Some(Event::Ranks(ranks_a)) = told_r.event else {
        panic!("expected Ranks: {told_r:?}");
    };
    assert_eq!(ranks_a.rows.len(), 2);
    for rank in &ranks_a.rows {
        let Some(proto::rank_row::Made::Relabelled(r)) = &rank.made else {
            panic!("expected Relabelled rank: {rank:?}");
        };
        assert_eq!(
            r.status,
            proto::WorkerStatus::Ready as i32,
            "ranks reply must keep leader A's Ready status, never leader B's Draining health"
        );
        assert_eq!(r.labels.get("tier").map(String::as_str), Some("gold"));
    }
}

#[test]
fn a_wait_ready_registration_whose_row_is_removed_without_a_restart_returns_aborted() {
    use std::sync::Weak;

    use crate::service::elector::Take;

    let take_a = Take {
        holder: "leader-a@10.0.0.1:30100".to_owned(),
        stamp: 11,
    };
    let (_, log, _) = journaled_from(&LeasePlace::Process, 0);
    struct RemovesRowWithoutRestart {
        log: Arc<replication::Log>,
        store: Mutex<Weak<MemoryStore>>,
        remove_row: Mutex<Option<WorkerRow>>,
    }
    impl store::Journal for RemovesRowWithoutRestart {
        fn member(
            &self,
            at: Option<Position>,
            term: Option<u64>,
            epoch: u64,
            change: store::MembershipChange,
            row: Option<&WorkerRow>,
            left: Option<&WorkerRow>,
        ) -> bool {
            let ok = self.log.member(at, term, epoch, change, row, left);
            if ok && matches!(change, store::MembershipChange::Registered { .. }) {
                *self.remove_row.lock().expect("row") = row.cloned();
            }
            ok
        }
        fn status(
            &self,
            at: Option<Position>,
            term: Option<u64>,
            epoch: u64,
            id: WorkerId,
            from: WorkerStatus,
            to: WorkerStatus,
            overloaded: bool,
            models: Arc<[String]>,
        ) -> bool {
            self.log
                .status(at, term, epoch, id, from, to, overloaded, models)
        }
        fn generation(&self, at: Option<Position>, generation: u64) {
            self.log.generation(at, generation);
        }
        fn term_rose(&self, term: u64) {
            self.log.term_rose(term);
        }
        fn term_followed(&self, at: Position) {
            self.log.term_followed(at);
        }
        fn head(&self) -> Position {
            self.log.head()
        }
        fn followed(&self) -> Option<u64> {
            self.log.followed()
        }
        fn led(&self) -> Option<u64> {
            self.log.led()
        }
        fn released(&self) {
            self.log.released();
            let row = self.remove_row.lock().expect("row").take();
            if let Some(mut row) = row {
                // Incremental replication removal without restarting the log.
                let store = self
                    .store
                    .lock()
                    .expect("store")
                    .upgrade()
                    .expect("store alive");
                assert!(self.log.retire_lead(TERM, || true));
                let next = Position {
                    seq: self.log.head().seq + 1,
                    term: TERM + 1,
                };
                let _guard = self.log.adopt(next).expect("adopt incremental removal");
                let id = row.id;
                assert!(store.follow_landed(
                    next,
                    2,
                    store::MembershipChange::Removed { id },
                    None,
                    Some(&mut row),
                ));
            }
        }
        fn restart(&self, at: Position) -> bool {
            self.log.restart(at).is_ok()
        }
    }
    let journal = Arc::new(RemovesRowWithoutRestart {
        log: Arc::clone(&log),
        store: Mutex::new(Weak::new()),
        remove_row: Mutex::new(None),
    });
    let store = Arc::new(MemoryStore::journaled(journal.clone()).with_decision_slots(1));
    *journal.store.lock().expect("store") = Arc::downgrade(&store);
    MemoryStore::set_term(store.as_ref(), TERM);
    log.note_take(TERM, None, false, take_a);
    let door = MembershipCalls::based(Arc::clone(&store), log, 0, holder(&store));
    let wait_req = proto::RegisterWorkerRequest {
        wait_ready: true,
        ..ask(unchecked(URL), Mode::Add)
    };
    let refused = door
        .register(&operator(), under(TERM), &wait_req)
        .expect_err("row removed without a log restart must return ABORTED");
    assert_eq!(refused.code(), Code::Aborted);
}

#[test]
fn a_wait_ready_ranks_registration_after_rank0_connect_and_restore_returns_unavailable() {
    use crate::service::elector::Take;

    let take_a = Take {
        holder: "leader-a@10.0.0.1:30100".to_owned(),
        stamp: 11,
    };
    let take_b = Take {
        holder: "leader-b@10.0.0.2:30100".to_owned(),
        stamp: 22,
    };
    let (_, log, _) = journaled_from(&LeasePlace::Process, 0);
    struct RestoresAfterSecondRankMember {
        log: Arc<replication::Log>,
        take_b: Take,
        members: AtomicUsize,
    }
    impl store::Journal for RestoresAfterSecondRankMember {
        fn member(
            &self,
            at: Option<Position>,
            term: Option<u64>,
            epoch: u64,
            change: store::MembershipChange,
            row: Option<&WorkerRow>,
            left: Option<&WorkerRow>,
        ) -> bool {
            let ok = self.log.member(at, term, epoch, change, row, left);
            // Rank 0 registers at seq 2 and connects Ready at seq 3; rank 1 registers at seq 4,
            // then a same-term restore lands before published_health.
            if ok && self.members.fetch_add(1, Ordering::Relaxed) == 1 {
                assert!(self.log.retire_lead(TERM, || true));
                self.log
                    .restoring_as(Some(&(self.take_b.clone(), TERM)), || {
                        self.log.restart(Position {
                            seq: 40,
                            term: TERM,
                        })
                    })
                    .expect("same-term restore");
            }
            ok
        }
        fn status(
            &self,
            at: Option<Position>,
            term: Option<u64>,
            epoch: u64,
            id: WorkerId,
            from: WorkerStatus,
            to: WorkerStatus,
            overloaded: bool,
            models: Arc<[String]>,
        ) -> bool {
            self.log
                .status(at, term, epoch, id, from, to, overloaded, models)
        }
        fn generation(&self, at: Option<Position>, generation: u64) {
            self.log.generation(at, generation);
        }
        fn term_rose(&self, term: u64) {
            self.log.term_rose(term);
        }
        fn term_followed(&self, at: Position) {
            self.log.term_followed(at);
        }
        fn head(&self) -> Position {
            self.log.head()
        }
        fn followed(&self) -> Option<u64> {
            self.log.followed()
        }
        fn led(&self) -> Option<u64> {
            self.log.led()
        }
        fn released(&self) {
            self.log.released();
        }
        fn restart(&self, at: Position) -> bool {
            self.log.restart(at).is_ok()
        }
    }
    let journal = Arc::new(RestoresAfterSecondRankMember {
        log: Arc::clone(&log),
        take_b,
        members: AtomicUsize::new(0),
    });
    let store = Arc::new(MemoryStore::journaled(journal).with_decision_slots(1));
    MemoryStore::set_term(store.as_ref(), TERM);
    log.note_take(TERM, None, false, take_a);
    let door = MembershipCalls::based(Arc::clone(&store), log, 0, holder(&store));
    let req = proto::RegisterWorkerRequest {
        wait_ready: true,
        ..ask(
            proto::WorkerSpec {
                dp_size: 2,
                ..unchecked(URL)
            },
            Mode::Add,
        )
    };
    let refused = door
        .register(&operator(), under(TERM), &req)
        .expect_err("wait_ready ranks after rank 0 connected Ready must return Unavailable");
    assert_eq!(refused.code(), Code::Unavailable);
}

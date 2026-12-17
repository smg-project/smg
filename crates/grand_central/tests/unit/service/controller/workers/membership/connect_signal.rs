//! Control registrations default to health checks even on in-place updates. With checks off,
//! writing a row triggers a connect signal. Equal retries can signal rows still awaiting it.
//! With `wait_ready`, the reply reflects the row after the attempt, even if the term ended.
//! Without it, the reply reflects the row before the attempt.

use smg_worker::identity::basic::ConnectionMode;

use super::*;
use crate::worker_host::stated;

#[test]
fn a_registration_with_its_checks_off_is_ready_at_once() {
    let (store, door) = door();
    // A status change advances the epoch but preserves the row revision.
    let told = door
        .register(&operator(), under(TERM), &ask(unchecked(URL), Mode::Add))
        .expect("registered");
    let row = row_of(&told);
    assert_eq!(
        (row.status, row.revision, told.membership_epoch),
        (proto::WorkerStatus::Pending as i32, 1, 1)
    );
    let stored = door
        .objects
        .told_row(&store, numbered(URL, 0))
        .expect("the row");
    assert_eq!(
        (stored.status, stored.revision, store.epoch()),
        (WorkerStatus::Ready, 1, 2)
    );

    let other = "grpc://10.0.0.6:8000";
    let waited = proto::RegisterWorkerRequest {
        wait_ready: true,
        ..ask(unchecked(other), Mode::Add)
    };
    let told = door
        .register(&operator(), under(TERM), &waited)
        .expect("registered");
    let row = row_of(&told);
    assert_eq!(
        (row.status, row.revision, told.membership_epoch),
        (proto::WorkerStatus::Ready as i32, 1, 4)
    );
    assert_eq!(row.health, proto::HealthFlag::Healthy as u32);

    let third = "grpc://10.0.0.7:8000";
    door.register(&operator(), under(TERM), &ask(spec(third), Mode::Add))
        .expect("registered");
    door.register(
        &operator(),
        under(TERM),
        &ask(unchecked(third), Mode::Upsert),
    )
    .expect("relabelled");
    let stored = door.objects.told_row_under(&store, third).expect("the row");
    assert_eq!(stored.status, WorkerStatus::Ready);
}

#[test]
fn an_equal_registration_that_does_not_wait_answers_the_row_ahead_of_its_signal() {
    let (store, door, _) = lost_its_lead_at(0, &ask(unchecked(URL), Mode::Add));
    MemoryStore::set_term(store.as_ref(), TERM + 2);
    let stood = door.objects.told_row_under(&store, URL).expect("the row");
    let refused = door
        .register(
            &operator(),
            under(TERM + 2),
            &ask(unchecked(URL), Mode::Add),
        )
        .expect_err("the row stands");
    assert_eq!(refused.code(), Code::AlreadyExists);
    assert_eq!(
        door.objects.told_row(&store, stood.id).as_ref(),
        Some(&stood)
    );
    let told = door
        .register(
            &operator(),
            under(TERM + 2),
            &ask(unchecked(URL), Mode::Upsert),
        )
        .expect("unmoved");
    assert_eq!(
        told.event,
        Some(Event::Relabelled(super::super::worker_wire::row(&stood)))
    );
    assert_eq!(told.membership_epoch, 1);
    let ready = door.objects.told_row(&store, stood.id).expect("the row");
    assert_eq!(
        (ready.status, ready.revision, store.epoch()),
        (WorkerStatus::Ready, stood.revision, 2)
    );
}

/// An add can resume only with missing ranks and matching existing rows. The retry's term
/// also governs signals to unchanged ranks still waiting for them.
#[test]
fn an_add_called_again_sends_an_unmoved_ranks_connect_signal_again() {
    use proto::rank_row::Made;
    let ranks = || proto::WorkerSpec {
        dp_size: 3,
        ..unchecked(URL)
    };
    let (store, door, lost) = lost_its_lead_at(0, &ask(ranks(), Mode::Add));
    let lost = lost.expect_err("the lead was lost at the second rank");
    assert_eq!(lost.code(), Code::Unavailable);
    MemoryStore::set_term(store.as_ref(), TERM + 2);
    let first = door
        .objects
        .told_row_under(&store, &format!("{URL}@0"))
        .expect("the first rank");
    assert_eq!(
        (
            first.status,
            store.epoch(),
            door.objects.all_rows(&store).1.len()
        ),
        (WorkerStatus::Pending, 1, 1)
    );
    let again = proto::RegisterWorkerRequest {
        wait_ready: true,
        ..ask(ranks(), Mode::Add)
    };
    let ended = door
        .register(&operator(), under(TERM), &again)
        .expect_err("its term ended");
    assert_eq!(ended.code(), Code::Unavailable);
    assert_eq!(
        door.objects.told_row(&store, first.id).as_ref(),
        Some(&first)
    );
    let told = door
        .register(&operator(), under(TERM + 2), &again)
        .expect("the same add");
    let made = made_of(&told);
    let ready = proto::WorkerStatus::Ready as i32;
    assert!(
        matches!(
            made.as_slice(),
            [Made::Relabelled(stood), Made::Registered(second), Made::Registered(third)]
                if (stood.id, stood.revision) == (first.id.0, first.revision)
                    && [stood.status, second.status, third.status] == [ready; 3]
        ),
        "{made:?}"
    );
    let (_, rows) = door.objects.all_rows(&store);
    assert_eq!(rows.len(), 3);
    for row in rows {
        assert_eq!(row.status, WorkerStatus::Ready, "{}", row.facts.key);
    }
    assert_eq!(
        door.objects
            .told_row(&store, first.id)
            .map(|row| row.revision),
        Some(first.revision)
    );
}

#[test]
fn an_add_over_an_engine_that_stands_whole_sends_no_signal_and_an_upsert_sends_it() {
    use proto::rank_row::Made;
    let ranks = || proto::WorkerSpec {
        dp_size: 2,
        ..unchecked(URL)
    };
    // Leadership ends after the last row write but before its signal.
    let (store, door, told) = lost_its_lead_at(2, &ask(ranks(), Mode::Add));
    assert_eq!(made_of(&told.expect("both ranks registered")).len(), 2);
    let status = |rank: u32| {
        let row = door
            .objects
            .told_row_under(&store, &format!("{URL}@{rank}"));
        row.map(|row| row.status)
    };
    let (ready, pending) = (Some(WorkerStatus::Ready), Some(WorkerStatus::Pending));
    assert_eq!((status(0), status(1), store.epoch()), (ready, pending, 3));
    MemoryStore::set_term(store.as_ref(), TERM + 2);
    let whole = door
        .register(&operator(), under(TERM + 2), &ask(ranks(), Mode::Add))
        .expect_err("the engine stands whole");
    assert_eq!(whole.code(), Code::AlreadyExists);
    assert_eq!((status(1), store.epoch()), (pending, 3));
    let waiting = door
        .objects
        .told_row_under(&store, &format!("{URL}@1"))
        .expect("the last rank");
    let told = door
        .register(&operator(), under(TERM + 2), &ask(ranks(), Mode::Upsert))
        .expect("unmoved");
    let made = made_of(&told);
    assert!(
        matches!(
            made.as_slice(),
            [Made::Relabelled(first), Made::Relabelled(last)]
                if first.status == proto::WorkerStatus::Ready as i32
                    && *last == super::super::worker_wire::row(&waiting)
        ),
        "{made:?}"
    );
    assert_eq!((status(0), status(1), store.epoch()), (ready, ready, 4));
    assert_eq!(
        door.objects
            .told_row(&store, waiting.id)
            .map(|row| row.revision),
        Some(waiting.revision)
    );
}

#[test]
fn a_pending_row_whose_checks_are_on_takes_no_signal_from_equal_facts() {
    let (store, door) = door();
    for stated in [spec(URL), wide("grpc://10.0.0.6:8000", 2)] {
        door.register(&operator(), under(TERM), &ask(stated.clone(), Mode::Add))
            .expect("registered");
        let epoch = store.epoch();
        door.register(&operator(), under(TERM), &ask(stated, Mode::Upsert))
            .expect("unmoved");
        assert_eq!(store.epoch(), epoch);
    }
    let (_, rows) = door.objects.all_rows(&store);
    assert_eq!(rows.len(), 3);
    for row in rows {
        let held = door.row(row.id).map(|row| row.status);
        assert_eq!(
            (row.status, held),
            (WorkerStatus::Pending, Some(WorkerStatus::Pending)),
            "{}",
            row.facts.key
        );
    }
}

#[test]
fn a_registration_that_states_no_policy_is_checked_whatever_stood_under_its_url() {
    let (store, door) = door();
    let status = |url: &str| {
        door.objects
            .told_row_under(&store, url)
            .map(|row| row.status)
    };
    door.register(&operator(), under(TERM), &ask(unchecked(URL), Mode::Add))
        .expect("registered");
    assert_eq!(status(URL), Some(WorkerStatus::Ready));
    // Replacing the model here carries no status over. Checked rows reject handshake waits.
    let other = proto::WorkerSpec {
        models: vec!["model-b".to_owned()],
        ..spec(URL)
    };
    let waited = proto::RegisterWorkerRequest {
        wait_ready: true,
        ..ask(other.clone(), Mode::Replace)
    };
    let refused = door
        .register(&operator(), under(TERM), &waited)
        .expect_err("no handshake runs");
    assert_eq!(refused.code(), Code::InvalidArgument);
    let told = door
        .register(&operator(), under(TERM), &ask(other, Mode::Replace))
        .expect("replaced");
    let row = row_of(&told);
    assert_eq!(
        (row.status, row.health_policy.map(|policy| policy.disabled)),
        (proto::WorkerStatus::Pending as i32, Some(false))
    );
    assert_eq!(status(URL), Some(WorkerStatus::Pending));

    // Re-enabling checks in place leaves the current status for the prober to judge.
    let third = "grpc://10.0.0.7:8000";
    door.register(&operator(), under(TERM), &ask(unchecked(third), Mode::Add))
        .expect("registered");
    let told = door
        .register(&operator(), under(TERM), &ask(spec(third), Mode::Upsert))
        .expect("in place");
    assert!(matches!(told.event, Some(Event::Relabelled(_))));
    let row = row_of(&told);
    assert_eq!(
        (row.status, row.health_policy.map(|policy| policy.disabled)),
        (proto::WorkerStatus::Ready as i32, Some(false))
    );
}

/// A checked gRPC worker like one built by discovery.
fn built(url: &str, model: &str) -> Arc<dyn Worker> {
    let worker = <BasicWorkerBuilder>::new(url)
        .connection_mode(ConnectionMode::Grpc)
        .model(ModelCard::new(model));
    Arc::new(worker.build())
}

/// Discovery already dialed the gRPC worker and read its models, so even a checked new row
/// gets a connect attempt. A checked row registered from facts alone waits for a passing probe.
#[test]
fn a_registration_that_built_its_worker_leaves_its_row_ready() {
    let (store, door) = hosted_door();
    let maker = found("pods/a");
    let epoch = store.epoch();
    let wrote = door.found_built(&maker, Precondition::Any, &built(URL, "model-a"), None);
    let row = door.read_under(URL).expect("the registered row");
    assert_eq!(wrote, Ok(MembershipWriteOutcome::Registered(row.id)));
    assert!(row.facts.health.probes, "its checks are on");
    assert_eq!(
        (row.status, row.revision, store.epoch()),
        (WorkerStatus::Ready, 1, epoch + 2)
    );

    let other = "grpc://10.0.0.6:8000";
    let facts = |_: Option<&WorkerFacts>| WorkerFacts {
        key: other.to_owned(),
        engine: other.to_owned(),
        ..found_facts()
    };
    door.found_one(&maker, other, &facts).expect("registered");
    let stated = door.read_under(other).map(|row| row.status);
    assert_eq!(stated, Some(WorkerStatus::Pending));
}

/// For a checked gRPC worker built by discovery, only registration or a new life triggers
/// the signal. Unchanged and relabelled rows remain under the health loop's control.
#[test]
fn a_built_registration_readies_the_row_it_registers_and_no_row_it_left() {
    let (store, door) = hosted_door();
    let maker = found("pods/a");
    let first = built(URL, "model-a");
    let facts = stated(first.as_ref(), None, None);
    door.found_one(&maker, URL, &|_| facts.clone())
        .expect("registered");
    let pending = door.read_under(URL).expect("the stated row");
    assert_eq!(pending.status, WorkerStatus::Pending);

    let epoch = store.epoch();
    assert_eq!(
        door.found_built(&maker, Precondition::Any, &first, None),
        Ok(MembershipWriteOutcome::Unmoved(pending.id))
    );
    assert_eq!(
        (door.read_under(URL).as_ref(), store.epoch()),
        (Some(&pending), epoch)
    );

    let labelled = <BasicWorkerBuilder>::new(URL)
        .connection_mode(ConnectionMode::Grpc)
        .model(ModelCard::new("model-a"))
        .label("tier", "gold");
    let labelled: Arc<dyn Worker> = Arc::new(labelled.build());
    assert_eq!(
        door.found_built(&maker, Precondition::Any, &labelled, None),
        Ok(MembershipWriteOutcome::InPlace(pending.id))
    );
    let in_place = door.read_under(URL).map(|row| row.status);
    assert_eq!(
        (in_place, store.epoch()),
        (Some(WorkerStatus::Pending), epoch + 1)
    );

    let wrote = door.found_built(&maker, Precondition::Any, &built(URL, "model-b"), None);
    let next = door.read_under(URL).expect("the next life");
    let another = MembershipWriteOutcome::Another {
        old: pending.id,
        new: next.id,
    };
    assert_eq!(wrote, Ok(another));
    assert_eq!(next.status, WorkerStatus::Ready);
}

/// As at a gateway, a checked host-local worker waits for its handshake even in a new life.
#[test]
fn a_built_worker_of_the_host_local_wire_waits_for_its_handshake() {
    let (_, door) = hosted_door();
    let maker = found("pods/a");
    let local = |model: &str| -> Arc<dyn Worker> {
        let worker = <BasicWorkerBuilder>::new(URL)
            .connection_mode(ConnectionMode::Zmq)
            .model(ModelCard::new(model));
        Arc::new(worker.build())
    };
    let facts = WorkerFacts {
        reachable_from: Reachability::Gateway(GatewayId(7)),
        ..stated(local("model-a").as_ref(), None, None)
    };
    door.found_one(&maker, URL, &|_| facts.clone())
        .expect("registered");
    let first = door.read_under(URL).expect("the stated row");
    let wrote = door.found_built(&maker, Precondition::Any, &local("model-b"), None);
    let next = door.read_under(URL).expect("the next life");
    let another = MembershipWriteOutcome::Another {
        old: first.id,
        new: next.id,
    };
    assert_eq!(wrote, Ok(another));
    assert_eq!(
        (next.facts.wire_modes, next.status),
        (WireModes::ZMQ, WorkerStatus::Pending)
    );
}

/// The signal requires the writer's term. The next leader's health loop judges the pending row.
#[test]
fn a_built_registration_whose_lead_left_behind_its_write_leaves_the_row_pending() {
    let (_, log, _) = journaled_from(&LeasePlace::Process, 0);
    let journal = Arc::new(LosesTheLead {
        log: Arc::clone(&log),
        holds: AtomicUsize::new(0),
    });
    let store = Arc::new(MemoryStore::journaled(journal).with_decision_slots(1));
    MemoryStore::set_term(store.as_ref(), TERM);
    let calls = MembershipCalls::based(Arc::clone(&store), log, 0, holder(&store));
    let calls = Arc::new(calls);
    let hosted = ReplicaMembershipWriter::new(Arc::clone(&calls), operator(), under(TERM));
    let worker = built(URL, "model-a");
    let wrote = hosted.found_built(&found("pods/a"), Precondition::Any, &worker, None);
    let row = hosted.read_under(URL).expect("the registered row");
    assert_eq!(wrote, Ok(MembershipWriteOutcome::Registered(row.id)));
    let held = calls.row(row.id).map(|row| row.status);
    assert_eq!(
        (row.status, held, store.epoch()),
        (WorkerStatus::Pending, Some(WorkerStatus::Pending), 1),
        "the registration's write alone"
    );
}

//! The health slice and the loads slice: what each tells of a worker, and which workers both name.

use super::*;

/// The health slice tells what a decision reads of each worker object at
/// the take, in the contract's bits. It tells the gateways whose veto
/// stands on the worker at the take: a veto past its instant is not
/// counted. The rows come in the worker rows' order. The slices that are
/// not asked stay empty.
///
/// No probe of these workers failed, so `probe_failures` reads zero.
/// `reporting_ok` reads zero: it is not told. Each status was dated ahead
/// of the take, so each `since_ms` reads the two seconds the take stands
/// behind `now`, and no less.
#[test]
fn the_health_slice_tells_what_a_decision_reads_of_each_worker() {
    let store = Arc::new(MemoryStore::new());
    let objects = holder();
    let (plain, _) = ready(&objects, &store, &url(1), "model-a");
    let (loaded, object) = ready(&objects, &store, &url(2), "model-a");
    assert!(object.set_overloaded(true), "the verdict is new");
    // Registered and not ready yet.
    let written = objects.upsert(&store, stated(&url(3), "model-a"), Registrant::Control);
    let waiting = written.expect("the store takes the write").id();
    let now = Instant::now();
    for gateway in [GatewayId(1), GatewayId(2)] {
        store.gateway_veto(gateway, plain, Some(now + Duration::from_secs(60)));
    }
    store.gateway_veto(GatewayId(1), loaded, Some(now + Duration::from_secs(1)));
    let generations = Generations::new(Arc::clone(&store), Arc::new(StageRegistry::builtin()));
    let loads = no_report();
    let asked = SnapshotQuery {
        workers: false,
        health: true,
        ..ROWS
    };
    let answer = taken(
        &asked,
        3,
        "controller-0",
        || Rows::Shared(Arc::new(objects.checkpoint(&store))),
        &held(&objects, &store, &loads),
        &generations,
        now + Duration::from_secs(2),
    )
    .expect("the health");
    let healthy = proto::HealthFlag::Healthy as u32;
    let overloaded = proto::HealthFlag::Overloaded as u32;
    let told: Vec<(u64, u32, u32)> = answer
        .health
        .iter()
        .map(|row| (row.worker_id, row.health, row.vetoing_gateways))
        .collect();
    assert_eq!(
        told,
        [
            (plain.0, healthy, 2),
            (loaded.0, healthy | overloaded, 0),
            (waiting.0, 0, 0)
        ]
    );
    for row in &answer.health {
        assert_eq!((row.probe_failures, row.reporting_ok), (0, 0));
        assert!((2_000..62_000).contains(&row.since_ms), "{row:?}");
    }
    assert!(answer.workers.is_empty() && answer.loads.is_empty() && !answer.truncated);
}

/// A health row's `since_ms` is how long the worker's status has stood at
/// this replica, at least: the time since the holder dated that status,
/// behind its move. A longer time than the field holds reads its largest
/// value. A status that moved and is not dated yet reads zero, never the
/// time of the status it left. The tell behind the move starts the time
/// anew.
#[test]
fn a_health_row_tells_how_long_its_workers_status_stood_at_least() {
    let store = Arc::new(MemoryStore::new());
    let objects = holder();
    let facts = WorkerFacts {
        health: HealthPolicy {
            failure_threshold: 1,
            success_threshold: 1,
            ..HealthPolicy::default()
        },
        ..stated(&url(1), "model-a")
    };
    let written = objects.upsert(&store, facts, Registrant::Control);
    let row = written.expect("the store takes the write").id();
    let connects = Instant::now();
    objects.connect_row(&store, row, 1);
    let connected = Instant::now();
    let id = objects.object(row).expect("the row's object");
    let registry = objects.registry().as_ref();
    let object = registry.get(&id).expect("it stands");
    let generations = Generations::new(Arc::clone(&store), Arc::new(StageRegistry::builtin()));
    let loads = no_report();
    let asked = SnapshotQuery {
        workers: false,
        health: true,
        ..ROWS
    };
    // The row's bits and its time, at a take at `now`.
    let told = |now: Instant| {
        let answer = taken(
            &asked,
            3,
            "controller-0",
            || Rows::Shared(Arc::new(objects.checkpoint(&store))),
            &held(&objects, &store, &loads),
            &generations,
            now,
        )
        .expect("the health");
        let [health] = answer.health.as_slice() else {
            panic!("one health row: {:?}", answer.health);
        };
        (health.health, health.since_ms)
    };
    // What the write between two instants adds to a time read behind the
    // second, at most.
    let within = |from: Instant, to: Instant| {
        let took = to.saturating_duration_since(from).as_millis();
        u32::try_from(took).expect("a brief write") + 1
    };
    let healthy = proto::HealthFlag::Healthy as u32;

    // Dated behind the connect signal's move: no later than `connected`.
    let (bits, stood) = told(connected + Duration::from_secs(5));
    assert_eq!(bits, healthy);
    let most = 5_000 + within(connects, connected);
    assert!((5_000..=most).contains(&stood), "{stood} of {most}");
    let (_, stood) = told(connected + Duration::from_secs(60 * 24 * 3_600));
    assert_eq!(stood, u32::MAX, "sixty days");

    // A probe's verdict moves the object, and nothing is dated yet.
    let revision = object.revision();
    let verdict = HealthSink::probe_outcome(registry, &id, false, revision, object.status());
    let ProbeAnswer::Moved { old, new } = verdict else {
        panic!("one failed probe of one moves a ready worker: {verdict:?}");
    };
    assert_eq!(told(Instant::now() + Duration::from_secs(5)), (0, 0));

    // The tell behind it dates the status the object stands in.
    let tells = Instant::now();
    let told_store = objects.tell_status(&store, &id, revision, (old, new), &|| true);
    assert!(told_store.stands().is_some(), "the store took the status");
    let dated = Instant::now();
    let (bits, stood) = told(dated + Duration::from_secs(1));
    assert_eq!(bits, 0);
    let most = 1_000 + within(tells, dated);
    assert!((1_000..=most).contains(&stood), "{stood} of {most}");
}

/// A health row never tells one status's bits with the time another
/// stood. The holder reads the status the time is of, and the row's bits
/// are read behind it, as a decision reads them. A move of the object
/// between the two reads leaves the row its bits and no time. The moves
/// are a probe's verdict either way, a verdict between two statuses that
/// state the same bits, and a drain.
#[test]
fn a_health_row_tells_no_time_where_its_worker_moved_between_the_two_reads() {
    let store = Arc::new(MemoryStore::new());
    let objects = holder();
    let facts = WorkerFacts {
        health: HealthPolicy {
            failure_threshold: 1,
            success_threshold: 1,
            ..HealthPolicy::default()
        },
        ..stated(&url(1), "model-a")
    };
    let written = objects.upsert(&store, facts, Registrant::Control);
    let row = written.expect("the store takes the write").id();
    objects.connect_row(&store, row, 1);
    let id = objects.object(row).expect("the row's object");
    let registry = objects.registry().as_ref();
    let revision = registry.get(&id).expect("it stands").revision();
    // One probe, judged with no word to the holder yet: the object's move,
    // the status it left and the one it took, where the probe moved it.
    let probe = |passed: bool| {
        let launched = registry.get(&id).expect("it stands").status();
        match HealthSink::probe_outcome(registry, &id, passed, revision, launched) {
            ProbeAnswer::Moved { old, new } => Some((old, new)),
            ProbeAnswer::Stood(_) => None,
            stale @ ProbeAnswer::Stale => panic!("the registry judges the probe: {stale:?}"),
        }
    };
    // The tell behind a verdict dates the status the object stands in.
    let tell = |moved: Option<(ObjectStatus, ObjectStatus)>| {
        let moved = moved.expect("the probe moved the object");
        let told = objects.tell_status(&store, &id, revision, moved, &|| true);
        assert!(told.stands().is_some(), "the store took the status");
    };
    // The bits and the time of the row a take a minute on tells, where
    // `moves` moves the object between the holder's read of its status and
    // the read of the bits.
    let torn = |moves: &dyn Fn()| {
        let read = objects.read_object(row, |object, dated| {
            moves();
            let minute = Duration::from_secs(60);
            let stood = dated.map(|(status, since)| (status, since.elapsed() + minute));
            let told = health_row(row, object, 0, stood);
            (told.health, told.since_ms)
        });
        read.expect("the row's object")
    };
    let healthy = proto::HealthFlag::Healthy as u32;
    let draining = proto::HealthFlag::Draining as u32;
    let moved = Cell::new(None);

    // Ready at the holder's read, and not ready at the read of the bits.
    let fails = || moved.set(probe(false));
    assert_eq!(torn(&fails), (0, 0), "a ready worker's minute");
    tell(moved.take());
    // Not ready at the holder's read, and ready at the read of the bits.
    let passes = || moved.set(probe(true));
    assert_eq!(torn(&passes), (healthy, 0), "a minute out of rotation");
    tell(moved.take());
    // Not ready at the holder's read, and failed at the read of the bits.
    // The two statuses state the same bits: the status read again behind
    // the bits tells the move.
    tell(probe(false));
    let stood = (probe(false), probe(false));
    assert_eq!(
        stood,
        (None, None),
        "two failed probes of the three that fail it"
    );
    assert_eq!(torn(&fails), (0, 0), "a not ready worker's minute");
    let failed = Some((ObjectStatus::NotReady, ObjectStatus::Failed));
    assert_eq!(moved.get(), failed, "the third failed probe");
    tell(moved.take());
    // Failed at the holder's read, and drained at the read of the bits.
    let drains = || {
        let drained = |_: &Arc<dyn Worker>| ((), Some(ObjectStatus::Draining));
        let written = registry.apply_if_revision(&id, revision, drained);
        assert!(written.is_some(), "the object drains");
    };
    assert_eq!(torn(&drains), (draining, 0), "a minute before the drain");
}

/// The time a status has stood is told beside the bits that status states
/// alone. Bits read inside a move that went there and back are another
/// status's. The status read again behind them is the dated one, and the
/// bits still tell no time with it: by the ready bit, and by the draining
/// bit.
#[test]
fn a_time_is_not_told_beside_the_bits_of_a_move_that_went_there_and_back() {
    let store = Arc::new(MemoryStore::new());
    let objects = holder();
    let facts = WorkerFacts {
        health: HealthPolicy {
            failure_threshold: 1,
            success_threshold: 1,
            ..HealthPolicy::default()
        },
        ..stated(&url(1), "model-a")
    };
    let written = objects.upsert(&store, facts, Registrant::Control);
    let row = written.expect("the store takes the write").id();
    objects.connect_row(&store, row, 1);
    let id = objects.object(row).expect("the row's object");
    let registry = objects.registry().as_ref();
    let object = registry.get(&id).expect("it stands");
    let revision = object.revision();
    // The bits a decision reads of the object now.
    let bits = || records::object_stated(object.as_ref()).0;
    // Whether the time of `status` is told beside `health`.
    let told = |status: ObjectStatus, health| stands(object.as_ref(), status, health);
    assert!(told(ObjectStatus::Ready, bits()), "a ready worker at rest");

    // A probe's verdict moves the ready object, its bits are read, and a
    // tell under a term that ended takes the move back.
    let verdict = HealthSink::probe_outcome(registry, &id, false, revision, object.status());
    let ProbeAnswer::Moved { old, new } = verdict else {
        panic!("one failed probe of one moves a ready worker: {verdict:?}");
    };
    let moved = bits();
    let refused = objects.tell_status(&store, &id, revision, (old, new), &|| false);
    assert!(refused.stands().is_none(), "the store took no word");
    assert_eq!(
        object.status(),
        ObjectStatus::Ready,
        "the move is taken back"
    );
    assert!(
        !told(ObjectStatus::Ready, moved),
        "the bits of a not ready worker"
    );
    assert!(told(ObjectStatus::Ready, bits()), "at rest again");

    // Another writer drains a not ready object and puts it back: the two
    // statuses differ in the draining bit alone.
    let write = |status: ObjectStatus| {
        let lays = |_: &Arc<dyn Worker>| ((), Some(status));
        let written = registry.apply_if_revision(&id, revision, lays);
        assert!(written.is_some(), "the registry's own write");
    };
    write(ObjectStatus::NotReady);
    let stood = bits();
    write(ObjectStatus::Draining);
    let drained = bits();
    write(ObjectStatus::NotReady);
    assert!(
        told(ObjectStatus::NotReady, stood),
        "a not ready worker at rest"
    );
    assert!(
        !told(ObjectStatus::NotReady, drained),
        "the bits of a drain"
    );
}

/// A health row's `probe_failures` is the count the worker's next health
/// verdict stands on. It is the failed probes in a row its object counts,
/// as the registry's state machine steps them for the health adapter. A
/// verdict the count brought sets it to zero, and so does a passed probe.
#[test]
fn a_health_row_tells_the_failed_probes_its_next_verdict_stands_on() {
    let store = Arc::new(MemoryStore::new());
    let objects = holder();
    let facts = WorkerFacts {
        health: HealthPolicy {
            failure_threshold: 3,
            success_threshold: 1,
            ..HealthPolicy::default()
        },
        ..stated(&url(1), "model-a")
    };
    let written = objects.upsert(&store, facts, Registrant::Control);
    let row = written.expect("the store takes the write").id();
    objects.connect_row(&store, row, 1);
    let id = objects.object(row).expect("the row's object");
    let registry = objects.registry().as_ref();
    let object = registry.get(&id).expect("it stands");
    // One probe, judged by the registry's own state machine as the health
    // adapter hands it on.
    let probe = |passed: bool| {
        HealthSink::probe_outcome(registry, &id, passed, object.revision(), object.status())
    };
    let generations = Generations::new(Arc::clone(&store), Arc::new(StageRegistry::builtin()));
    let loads = no_report();
    let asked = SnapshotQuery {
        workers: false,
        health: true,
        ..ROWS
    };
    // The row's bits and its count, at a take.
    let told = || {
        let answer = taken(
            &asked,
            3,
            "controller-0",
            || Rows::Shared(Arc::new(objects.checkpoint(&store))),
            &held(&objects, &store, &loads),
            &generations,
            Instant::now(),
        )
        .expect("the health");
        let [health] = answer.health.as_slice() else {
            panic!("one health row: {:?}", answer.health);
        };
        (health.health, health.probe_failures)
    };
    let healthy = proto::HealthFlag::Healthy as u32;
    assert_eq!(told(), (healthy, 0), "no probe failed yet");
    for failed in 1..=2 {
        assert!(matches!(probe(false), ProbeAnswer::Stood(_)));
        assert_eq!(told(), (healthy, failed), "under the threshold of three");
    }
    // The third failed probe brings the verdict, and the count starts
    // again toward the next one.
    assert!(matches!(probe(false), ProbeAnswer::Moved { .. }));
    assert_eq!(told(), (0, 0), "the verdict the count brought");
    assert!(matches!(probe(false), ProbeAnswer::Stood(_)));
    assert_eq!(told(), (0, 1), "toward the verdict that fails the worker");
    assert!(matches!(probe(true), ProbeAnswer::Moved { .. }));
    assert_eq!(told(), (healthy, 0), "a passed probe");
}

/// The loads slice tells each worker's report as a decision's record
/// states it, aged at the take: one sample a worker under no rank, the
/// ranks of its report summed. A worker the load monitor holds no report
/// of has no sample.
#[test]
fn the_loads_slice_tells_each_workers_report_aged_at_the_take() {
    let store = Arc::new(MemoryStore::new());
    let objects = holder();
    let (reporting, _) = ready(&objects, &store, &url(1), "model-a");
    ready(&objects, &store, &url(2), "model-a");
    let oldest = Instant::now();
    let pushed = oldest + Duration::from_secs(1);
    let (address, mut two_ranks) = report(&url(1), &[(3, 2, 8), (1, 4, 8)], pushed);
    two_ranks.loads[0].sampled_at = Some(oldest);
    two_ranks.loads[1].dp_rank = 1;
    two_ranks.loads[1].sampled_at = Some(pushed);
    let loads = LoadSnapshot::from_loads_for_test(vec![(address, two_ranks)]);
    let generations = Generations::new(Arc::clone(&store), Arc::new(StageRegistry::builtin()));
    let asked = SnapshotQuery {
        workers: false,
        loads: true,
        ..ROWS
    };
    let answer = taken(
        &asked,
        3,
        "controller-0",
        || Rows::Shared(Arc::new(objects.checkpoint(&store))),
        &held(&objects, &store, &loads),
        &generations,
        pushed + Duration::from_millis(250),
    )
    .expect("the loads");
    let [sample] = answer.loads.as_slice() else {
        panic!("one sample: {:?}", answer.loads);
    };
    let load = sample.load.as_ref().expect("the report's row");
    assert_eq!(
        (sample.worker_id, sample.dp_rank, sample.resident_counted),
        (reporting.0, 0, false)
    );
    assert_eq!(
        (
            load.queued,
            load.running,
            load.max_running,
            load.report_age_ms
        ),
        (4, 6, 16, 1_250)
    );
    assert_eq!(load.source, proto::SignalSource::Poll as i32);
    assert!(answer.workers.is_empty() && answer.health.is_empty() && !answer.truncated);
}

/// The health and the loads name the workers the worker rows name: the
/// models asked, the rows' order and the limit a slice, by either road of
/// the read. A limit that leaves a worker out is said, and no limit names
/// every worker of the model.
#[test]
fn the_health_and_the_loads_name_the_workers_the_rows_name() {
    let store = Arc::new(MemoryStore::new());
    let objects = holder();
    let (first, _) = ready(&objects, &store, &url(1), "model-a");
    ready(&objects, &store, &url(2), "model-b");
    let (second, _) = ready(&objects, &store, &url(3), "model-a");
    let (third, _) = ready(&objects, &store, &url(4), "model-a");
    let now = Instant::now();
    let reports = (1..=4).map(|n| report(&url(n), &[(0, 1, 8)], now));
    let loads = LoadSnapshot::from_loads_for_test(reports.collect());
    let generations = Generations::new(Arc::clone(&store), Arc::new(StageRegistry::builtin()));
    let take = |asked: &SnapshotQuery, shared: bool| {
        let read = || {
            if shared {
                return Rows::Shared(Arc::new(objects.checkpoint(&store)));
            }
            let (rows, serving) =
                objects.rows_serving(&store, &asked.rows.models, asked.rows.limit);
            Rows::Told(rows, serving)
        };
        let held = held(&objects, &store, &loads);
        taken(asked, 3, "controller-0", read, &held, &generations, now).expect("the slices")
    };
    for shared in [true, false] {
        let answer = take(&three(2), shared);
        let two = vec![first.0, second.0];
        assert_eq!(named(&answer), [two.clone(), two.clone(), two], "{shared}");
        assert!(answer.truncated, "the model's third worker is left out");

        let answer = take(&three(usize::MAX), shared);
        let every = vec![first.0, second.0, third.0];
        assert_eq!(named(&answer), [every.clone(), every.clone(), every]);
        assert!(!answer.truncated, "{shared}");
    }
}

/// A row whose worker object left since the rows were read is in neither
/// slice. The worker rows are the read's, and still name it.
#[test]
fn a_row_whose_object_left_since_the_read_is_in_neither_slice() {
    let store = Arc::new(MemoryStore::new());
    let objects = holder();
    let (stays, _) = ready(&objects, &store, &url(1), "model-a");
    let (leaves, _) = ready(&objects, &store, &url(2), "model-a");
    let now = Instant::now();
    let reports = (1..=2).map(|n| report(&url(n), &[(0, 1, 8)], now));
    let loads = LoadSnapshot::from_loads_for_test(reports.collect());
    let generations = Generations::new(Arc::clone(&store), Arc::new(StageRegistry::builtin()));
    let cut = Arc::new(objects.checkpoint(&store));
    objects
        .remove(&store, leaves, 1)
        .expect("the store takes the removal");
    let answer = taken(
        &three(usize::MAX),
        3,
        "controller-0",
        || Rows::Shared(cut),
        &held(&objects, &store, &loads),
        &generations,
        now,
    )
    .expect("the slices");
    assert_eq!(
        named(&answer),
        [vec![stays.0, leaves.0], vec![stays.0], vec![stays.0]]
    );
    assert!(!answer.truncated);
}

/// One page's bytes bound a worker's parts together. Two worker rows that
/// fill a page to within a health row's bytes are both told where the rows
/// are asked alone. Asked with their health and their loads, the second
/// worker's parts pass the page: it is cut from every slice at once, and
/// the mark says so. The answer of the three slices stays under the frame
/// a stock client reads.
#[test]
fn a_pages_bytes_cut_every_slice_at_one_worker() {
    const FRAME: usize = 4 * 1024 * 1024;

    // Every take reads at an instant ahead of each row's admission, so a
    // row tells no age and weighs the same at each take.
    let at = Instant::now();
    let wide = |n: usize, len: usize| format!("grpc://{n}.{}:8000", "u".repeat(len));
    // What one such row weighs in an answer, ready: its address three times.
    let weighed = |len: usize| {
        let (store, objects) = (MemoryStore::new(), holder());
        ready(&objects, &store, &wide(0, len), "model-a");
        let (told, _) = rows(&objects.checkpoint(&store).rows, &ROWS, at);
        message::encoded_len(4, &told[0])
    };
    let first = PAGE_BYTES / 6 - 100;
    let len = first + (PAGE_BYTES / 2 - weighed(first)) / 3;
    let two = 2 * weighed(len);
    assert!(two <= PAGE_BYTES && PAGE_BYTES - two < 6, "{two}");

    let store = Arc::new(MemoryStore::new());
    let objects = holder();
    let ids: Vec<u64> = (0..3)
        .map(|n| ready(&objects, &store, &wide(n, len), "model-a").0 .0)
        .collect();
    let reports = (0..3).map(|n| report(&wide(n, len), &[(0, 1, 8)], at));
    let loads = LoadSnapshot::from_loads_for_test(reports.collect());
    let generations = Generations::new(Arc::clone(&store), Arc::new(StageRegistry::builtin()));
    let take = |asked: &SnapshotQuery| {
        let read = || Rows::Shared(Arc::new(objects.checkpoint(&store)));
        let held = held(&objects, &store, &loads);
        taken(asked, 3, "controller-0", read, &held, &generations, at).expect("the slices")
    };

    let alone = take(&ROWS);
    assert_eq!(named(&alone), [ids[..2].to_vec(), Vec::new(), Vec::new()]);
    assert!(alone.truncated, "the third row passes the page");

    let every = take(&three(usize::MAX));
    let one = ids[..1].to_vec();
    assert_eq!(named(&every), [one.clone(), one.clone(), one]);
    assert!(every.truncated, "the second worker's parts pass the page");
    assert!(every.encoded_len() < FRAME, "{}", every.encoded_len());
}

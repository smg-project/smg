//! A request put out under a load limit that reads a report: its room goes on at the
//! report that states its end, and a gate that reads a report stays shut until then.

use super::*;

/// One report a worker of the two: the worker at each place states
/// `queued[place]` requests in its queue.
fn stating_queued(queued: [i32; 2]) -> Arc<LoadSnapshot> {
    let reports = queued.into_iter().enumerate();
    let reports = reports.map(|(at, queued)| (url(at), one_rank_load_reqs_only(queued, 0.0, 0.0)));
    LoadSnapshot::from_loads_for_test(reports.collect())
}

#[tokio::test]
async fn a_request_put_out_that_a_report_states_hands_its_room_on_at_the_next_report() {
    let load_limits = json!({
        "single": [
            { "limit": 1, "metrics": [{ "name": "load.queued" }, { "name": "sent.requests" }], "reopen_at_percent": 25 },
        ],
    });
    let mut document = putting_out(holding(stock("round_robin"), 1, load_limits, 4));
    document.view.max_report_age_ms = Some(15_000);
    let engine = hosted(&document);
    let members = PublishedList::new(pool(2));
    let single = |priority: i32, ticket: Option<Ticket>| {
        request(priority, 0, ticket, WorkerLists::Single(members.lent()))
    };
    // A load limit that reads a report counts no worker ahead of one: the
    // first request waits for each worker's first report.
    let Err(Unplaced::Held(first)) = engine.place(&single(-100, None)).map(|_| ()) else {
        panic!("no worker is counted ahead of its first report");
    };
    engine.reported(&stating_queued([0, 0]), Instant::now());
    assert_eq!(engine.turn(first).await, Turn::Now, "two workers of one");
    let mut stays = single_on(engine, &members, 0, -100, Some(first)).expect("room");
    let (out, wait) = engine.preemptible(|| single_on(engine, &members, 1, -100, None));
    let mut out = out.expect("room");
    let wait = wait.expect("a band under the queue is listed");
    stays.sent(Side::Single);
    out.sent(Side::Single);
    engine.reported(&stating_queued([1, 1]), Instant::now());
    assert_eq!(
        held(engine),
        (vec![2.0], 0),
        "each report states one request"
    );
    let Err(Unplaced::Held(ticket)) = engine.place(&single(-5, None)).map(|_| ()) else {
        panic!("the load limit is full: the arrival takes a ticket");
    };
    assert!(
        put_out(&wait).is_some(),
        "the one listed request is put out"
    );
    let waits = single(-5, Some(ticket));
    let waits_on = |why: &str| {
        let still = engine.place(&waits).map(|_| ());
        assert!(matches!(still, Err(Unplaced::Held(_))), "{why}: {still:?}");
    };

    // The host ends the request it was told to give up, and the upkeep
    // passes: the worker's report states the request still.
    let left = [0, 1].map(|at| i32::from(out.worker.url() != url(at)));
    drop((out, wait));
    for pass in 0..2 {
        assert_eq!(
            held(engine).0,
            [2.0],
            "pass {pass}: no part entered: the report states the request"
        );
        assert!(room_is_owed(engine), "pass {pass}: no ticket took the room");
        waits_on("each worker's report states one request still");
        engine.sweep(Instant::now());
    }

    engine.reported(&stating_queued(left), Instant::now());
    assert_eq!(held(engine).0, [1.0], "the request left the sums");
    assert_eq!(
        engine.turn(ticket).await,
        Turn::Now,
        "the report states the request no more: its worker has room"
    );
    let placed = single_on(engine, &members, 1, -5, Some(ticket)).expect("its turn came");
    assert_eq!(
        held(engine),
        (vec![2.0], 1),
        "the request that stays, and the part of the ticket's request"
    );
    engine.sweep(Instant::now());
    assert!(
        !room_is_owed(engine),
        "no ticket waits: nothing is owed more"
    );
    drop((stays, placed));
}

/// 0.31 less 40 percent reads a step over 0.186; three queued at 0.062 are 0.186 and close it.
#[test]
fn a_gate_that_reads_a_report_closes_at_its_ceiling() {
    gates_close(&[(4.0, 1.0, 75, 0, 1), (0.31, 0.062, 40, 2, 3)]);
}

/// Three queued at 0.99 read a step under 2.97, a limit of 3 less 1 percent: the gate is full.
#[test]
fn a_report_of_three_closes_the_gate() {
    gates_close(&[(3.0, 0.99, 1, 2, 3)]);
}

/// Rows: limit, multiplier, headroom percent, a queue leaving the gate open, one closing it.
fn gates_close(rows: &[(f64, f64, u8, i32, i32)]) {
    for &(limit, multiplier, headroom, open, full) in rows {
        let load_limits = json!({
            "single": [
                { "limit": 8, "metrics": [{ "name": "sent.requests" }] },
                {
                    "limit": limit,
                    "metrics": [{ "name": "load.queued", "multiplier": multiplier }],
                    "headroom_percent": headroom,
                },
            ],
        });
        let mut document = holding(stock("round_robin"), 1, load_limits, 4);
        document.view.max_report_age_ms = Some(15_000);
        let engine = hosted(&document);
        let list = pool(1);
        let members = PublishedList::new(Arc::clone(&list));
        let report = |waiting: i32| {
            thread::sleep(Duration::from_millis(2));
            let sampled = Instant::now();
            let stated = list.iter().map(|worker| {
                let mut load = one_rank_load_reqs_only(waiting, 0.0, 0.0);
                load.sampled_at = Some(sampled);
                (worker.url().to_owned(), load)
            });
            let loads = LoadSnapshot::from_loads_for_test(stated.collect());
            engine.admitted_loads(&loads, sampled);
            thread::sleep(Duration::from_millis(2));
        };
        let place = |priority: i32| {
            let request = request(priority, 0, None, WorkerLists::Single(members.lent()));
            engine.place(&request)
        };
        drop(place(0).expect("a placement"));
        report(open);
        drop(place(-100).expect("the gate is open"));
        report(full);
        let arrival = place(-100).map(|_| ());
        assert!(
            matches!(arrival, Err(Unplaced::Held(_))),
            "{limit} less {headroom} percent: the gate is full at a queue of {full}: {arrival:?}"
        );
    }
}

#[test]
fn a_gate_that_reads_a_report_stays_shut_to_the_ticket_until_its_next_report() {
    let load_limits = json!({
        "single": [{ "limit": 2, "metrics": [{ "name": "sent.requests" }] }, { "limit": 1, "metrics": [{ "name": "load.queued" }] }],
    });
    let mut document = putting_out(holding(stock("round_robin"), 1, load_limits, 4));
    document.view.max_report_age_ms = Some(15_000);
    let engine = hosted(&document);
    let list = pool(2);
    let members = PublishedList::new(Arc::clone(&list));
    let report = |queues: [i32; 2]| {
        thread::sleep(Duration::from_millis(2));
        let sampled = Instant::now();
        let stated = list.iter().zip(queues).map(|(worker, waiting)| {
            let mut load = one_rank_load_reqs_only(waiting, 0.0, 0.0);
            load.sampled_at = Some(sampled);
            (worker.url().to_owned(), load)
        });
        let loads = LoadSnapshot::from_loads_for_test(stated.collect());
        engine.admitted_loads(&loads, sampled);
        thread::sleep(Duration::from_millis(2));
    };
    let place = |priority: i32, ticket: Option<Ticket>| {
        let request = request(priority, 0, ticket, WorkerLists::Single(members.lent()));
        engine.preemptible(|| engine.place(&request))
    };
    // An unheld request registers both workers before the first report.
    drop(place(0, None).0.expect("a placement"));
    report([0, 0]);
    let (first, first_wait) = place(-100, None);
    let (second, second_wait) = place(-100, None);
    let (mut first, mut second) = (first.expect("room"), second.expect("room"));
    first.sent(Side::Single);
    second.sent(Side::Single);
    assert_eq!(held(engine), (vec![2.0, 0.0], 0), "two sends, no queue");

    // Each worker's next report states its send and one request in its
    // queue: the engine's own count lets the sends go, and the gate is full.
    report([1, 1]);
    assert_eq!(held(engine).0, [0.0, 2.0], "the gate is full");
    let (arrival, _) = place(-5, None);
    let Err(Unplaced::Held(ticket)) = arrival.map(|_| ()) else {
        panic!("the gate is full: the arrival takes a ticket");
    };
    let second_wait = second_wait.expect("listed");
    assert!(
        put_out(&second_wait).is_some(),
        "the request placed last is put out"
    );

    // Its host ends its call to the worker, and ends the placement. No
    // report came: the gate stands full, and no booking passes it.
    let left = second.worker.url().to_owned();
    drop(second);
    let (waits, _) = place(-5, Some(ticket));
    let Err(Unplaced::Held(ticket)) = waits.map(|_| ()) else {
        panic!("the gate is full still: the ticket's ask is held");
    };
    assert_eq!(held(engine), (vec![0.0, 2.0], 0), "none passed the gate");
    // The ticket asked again, and an arrival of its band comes behind it:
    // neither puts the request placed first out.
    let first_wait = first_wait.expect("listed");
    let (behind, _) = place(-5, None);
    let Err(Unplaced::Held(_)) = behind.map(|_| ()) else {
        panic!("the gate is full: the arrival behind takes a ticket");
    };
    assert!(
        put_out(&first_wait).is_none(),
        "one request is put out for one that waits"
    );

    report(std::array::from_fn(|at| i32::from(list[at].url() != left)));
    let (placed, _) = place(-5, Some(ticket));
    let placed = placed.expect("the gate opened: the ticket's turn came");
    drop((first, first_wait, second_wait, placed));
}

#[test]
fn an_arrival_that_lacks_room_under_a_time_limit_puts_nobody_out() {
    // A profile whose stage reads the count of sends, each send for most
    // of a second, and a load limit of one request a worker.
    let limit_ms = 800;
    let engine_of = |workers: usize| {
        let load_limits =
            json!({ "single": [{ "limit": 1, "metrics": [{ "name": "sent.requests" }] }] });
        let mut document = stock("least_load");
        let profile = document.profiles.get_mut("least_load");
        profile.expect("the preset's profile").sent_ttl_ms = Some(limit_ms);
        let engine = hosted(&putting_out(holding(document, 1, load_limits, 4)));
        (engine, PublishedList::new(pool(workers)))
    };
    let held_back = |answer: Result<Placement<'_>, Unplaced>| {
        let held = matches!(answer, Err(Unplaced::Held(_)));
        assert!(held, "the load limit is full: the arrival takes a ticket");
    };

    // One listed request, sent: its send counts, and its end would free
    // no room.
    let (engine, members) = engine_of(1);
    let single = |priority: i32| request(priority, 0, None, WorkerLists::Single(members.lent()));
    let listed = single(-100);
    let (placed, wait) = engine.preemptible(|| engine.place(&listed));
    let mut placed = placed.expect("room");
    let wait = wait.expect("a band under the queue is listed");
    placed.sent(Side::Single);
    assert_eq!(held(engine).0, [1.0], "one send");
    held_back(engine.place(&single(-5)));
    assert!(
        put_out(&wait).is_none(),
        "no end frees room under a time limit"
    );
    drop((placed, wait));

    let (engine, members) = engine_of(2);
    let single = |priority: i32| request(priority, 0, None, WorkerLists::Single(members.lent()));
    let listed = [0, 1].map(|at| {
        let (placed, wait) = engine.preemptible(|| single_on(engine, &members, at, -100, None));
        let mut placed = placed.expect("room");
        placed.sent(Side::Single);
        (placed, wait.expect("a band under the queue is listed"))
    });
    let sent_by = Instant::now();
    assert_eq!(held(engine).0, [2.0], "two sends");
    engine.sweep(sent_by + Duration::from_millis(u64::from(limit_ms) + 1));
    assert_eq!(held(engine).0, [0.0], "both sends passed their limit");
    let unlisted = [0, 1].map(|at| single_on(engine, &members, at, -100, None).expect("room"));
    assert_eq!(held(engine).0, [2.0], "two bookings");
    held_back(engine.place(&single(-5)));
    for (_, wait) in &listed {
        assert!(
            put_out(wait).is_none(),
            "a request whose send counts no more is put out by nobody"
        );
    }
    drop((listed, unlisted));
}

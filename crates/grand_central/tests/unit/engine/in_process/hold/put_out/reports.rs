use super::*;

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
    let document = putting_out(holding(stock("round_robin"), 1, load_limits, 4));
    let engine = hosted(&document);
    let members = PublishedList::new(pool(2));
    let single = |priority: i32, ticket: Option<Ticket>| {
        request(priority, 0, ticket, WorkerLists::Single(members.lent()))
    };
    engine.reported(&stating_queued([0, 0]), Instant::now());
    let mut stays = single_on(engine, &members, 0, -100, None).expect("room");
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

#[test]
fn a_gate_that_reads_a_report_closes_at_its_ceiling() {
    // 0.31 less 40% reads a float step over 0.186, so only the slack lets 3 × 0.062 close it.
    gates_close(&[(4.0, 1.0, 75, 0, 1), (0.31, 0.062, 40, 2, 3)]);
}

#[test]
fn a_report_of_three_closes_the_gate() {
    // Three at 0.99 read a float step under 2.97, so only the slack closes the gate.
    gates_close(&[(3.0, 0.99, 1, 2, 3)]);
}

fn gates_close(rows: &[(f64, f64, u8, i32, i32)]) {
    for &(limit, multiplier, headroom, open, full) in rows {
        let load_limits = json!({
            "single": [
                { "limit": 8, "metrics": [{ "name": "sent.requests" }] },
                {
                    "limit": limit,
                    "metrics": [{ "name": "load.queued", "multiplier": multiplier }, { "name": "sent.requests" }],
                    "headroom_percent": headroom,
                },
            ],
        });
        let document = holding(stock("round_robin"), 1, load_limits, 4);
        let engine = hosted(&document);
        let list = pool(1);
        let members = PublishedList::new(Arc::clone(&list));
        let report = |waiting: i32, sampled| {
            let stated = list.iter().map(|worker| {
                let mut load = one_rank_load_reqs_only(waiting, 0.0, 0.0);
                load.sampled_at = Some(sampled);
                (worker.url().to_owned(), load)
            });
            let loads = LoadSnapshot::from_loads_for_test(stated.collect());
            engine.admitted_loads(&loads, sampled);
        };
        let place = |priority: i32| {
            let request = request(priority, 0, None, WorkerLists::Single(members.lent()));
            engine.place(&request)
        };
        drop(place(0).expect("a placement"));
        let start = Instant::now();
        report(open, start);
        drop(place(-100).expect("the gate is open"));
        report(full, start + Duration::from_millis(1));
        let arrival = place(-100).map(|_| ());
        assert!(
            matches!(arrival, Err(Unplaced::Held(_))),
            "{limit} less {headroom} percent: the gate is full at a queue of {full}: {arrival:?}"
        );
    }
}

#[test]
fn a_report_only_limit_never_puts_a_request_out() {
    let load_limits = json!({
        "single": [
            { "limit": 2, "metrics": [{ "name": "sent.requests" }] },
            { "limit": 1, "metrics": [{ "name": "load.queued" }] },
        ],
    });
    let document = putting_out(holding(stock("round_robin"), 1, load_limits, 4));
    let engine = hosted(&document);
    let members = PublishedList::new(pool(2));
    let listed = two_listed(engine, &members);
    engine.reported(&stating_queued([1, 1]), Instant::now());
    assert_eq!(held(engine).0, [2.0, 2.0]);
    let arrival = request(-5, 0, None, WorkerLists::Single(members.lent()));
    let placed = engine.place(&arrival).expect("no ticket for a report");
    for (_, wait) in &listed {
        assert!(put_out(wait).is_none());
    }
    drop((placed, listed));
}

#[test]
fn an_arrival_that_lacks_room_under_a_time_limit_puts_nobody_out() {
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

#[tokio::test]
async fn delayed_report_reopens_evicted_worker_below_ceiling_at_default_reopen() {
    let load_limits = json!({
        "single": [{
            "limit": 60,
            "metrics": [{ "name": "load.queued" }, { "name": "sent.requests" }],
        }],
    });
    let queues = json!([
        { "priority": 100, "size": 8, "timeout_ms": 30_000, "can_preempt": true },
        { "priority": -100, "size": 8, "timeout_ms": 30_000, "preemptible": "before_first_byte" },
    ]);
    let engine = hosted(&queued(
        holding(stock("round_robin"), 1, load_limits, 16),
        queues,
    ));
    let list = pool(1);
    let members = PublishedList::new(Arc::clone(&list));
    let report = |queued: i32| {
        let loads = LoadSnapshot::from_loads_for_test(
            [(url(0), one_rank_load_reqs_only(queued, 0.0, 0.0))].into(),
        );
        engine.reported(&loads, Instant::now());
    };
    let single = |priority: i32, ticket: Option<Ticket>| {
        request(priority, 0, ticket, WorkerLists::Single(members.lent()))
    };

    report(59);
    let (victim, wait) = engine.preemptible(|| engine.place(&single(-100, None)));
    let mut victim = victim.expect("60th request places");
    victim.sent(Side::Single);
    let wait = wait.expect("victim listed");
    // Report absorbs the victim into load.queued = 60, clearing sent.requests.
    report(60);

    let Err(Unplaced::Held(high_ticket)) = engine.place(&single(100, None)).map(|_| ()) else {
        panic!("worker at reported 60/60 must hold high-priority arrival");
    };
    assert!(
        put_out(&wait).is_some(),
        "single victim must be evicted against ceiling 60 despite default reopen_at_percent: 90"
    );
    drop((victim, wait));

    let mut turn = pin!(engine.turn(high_ticket));
    let mut noop_cx = Context::from_waker(Waker::noop());
    assert!(
        turn.as_mut().poll(&mut noop_cx).is_pending(),
        "report still reads 60/60 before the next engine report"
    );

    // Delayed engine report drops 60 -> 59 (< 60, > 54): must reopen and wake high_ticket.
    report(59);
    assert_eq!(
        turn.as_mut().poll(&mut noop_cx),
        Poll::Ready(Turn::Now),
        "delayed report 59/60 must reopen evicted worker below ceiling"
    );
    let mut high = engine
        .place(&single(100, Some(high_ticket)))
        .expect("woken high-priority ticket places on reopened worker");
    high.sent(Side::Single);
    report(60);

    // Subsequent non-preempted report drop 60 -> 59 must honor reopen_at_percent: 90.
    let Err(Unplaced::Held(waiter)) = engine.place(&single(100, None)).map(|_| ()) else {
        panic!("worker back at 60/60");
    };
    let mut waiter_turn = pin!(engine.turn(waiter));
    report(59);
    assert!(
        waiter_turn.as_mut().poll(&mut noop_cx).is_pending(),
        "non-preempted report 59/60 must stay closed above reopen mark 54"
    );
    report(54);
    assert_eq!(
        waiter_turn.as_mut().poll(&mut noop_cx),
        Poll::Ready(Turn::Now),
        "report 54/60 reopens under reopen_at_percent: 90"
    );
    drop(high);
}

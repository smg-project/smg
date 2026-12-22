use std::{collections::HashMap, time::Duration};

use smg_worker::{
    load::state::one_rank_load_reqs_only,
    worker::{NamedValue, WorkerLoadResponse},
};

use super::*;
use crate::engine::in_process::task::tests::{monitor, publish_reports, settle, spawned};

fn stating(held: &[f64]) -> HashMap<String, WorkerLoadResponse> {
    let sampled_at = Some(tokio::time::Instant::now().into_std());
    let value = |name: &str, value: f64| NamedValue {
        name: name.into(),
        unit: "tokens".into(),
        value,
        age_ms: None,
    };
    let report = |&held: &f64| {
        let mut report = WorkerLoadResponse {
            sampled_at,
            ..one_rank_load_reqs_only(0, 0.0, 0.0)
        };
        report.loads[0].values = vec![value("ahead", 1.0), value("held", held)];
        report
    };
    let stated = held.iter().map(report).enumerate();
    stated.map(|(at, report)| (url(at), report)).collect()
}

fn declaring(mut document: PolicySpec) -> PolicySpec {
    for name in ["ahead", "held"] {
        let signal = json!({ "unit": "tokens", "max_age_ms": 60_000 });
        let signal = serde_json::from_value(signal).expect("a well-formed signal");
        document.signals.insert(name.to_owned(), signal);
    }
    document
}

#[tokio::test(start_paused = true)]
async fn a_value_that_lands_gives_a_worker_room_again_and_a_ticket_its_turn() {
    let load_limits = json!({
        "single": [
            { "limit": 100, "metrics": [{ "name": "sent.requests" }, { "name": "signal.held" }] },
        ],
    });
    let document = declaring(holding(stock("round_robin"), 1, load_limits, 1));
    let engine = hosted(&document);
    let list = pool(2);
    let members = PublishedList::new(Arc::clone(&list));
    let (feed, channel) = monitor(&stating(&[150.0, 100.0]));
    engine.set_loads(channel);
    let task = spawned(engine.run()).await;
    let place = |ticket: Option<Ticket>| {
        let request = request(-100, 0, ticket, WorkerLists::Single(members.lent()));
        engine.place(&request)
    };
    let waits = place(None).map(|_| ());
    let Err(Unplaced::Held(ticket)) = waits else {
        panic!("each worker is overloaded: {waits:?}");
    };
    assert_eq!(held(engine), (vec![250.0], 0), "150 + 100");
    assert_eq!(counted(engine, AdmissionResult::Held), 1);

    feed.publish(&stating(&[150.0, 91.0]));
    settle().await;
    assert_eq!(held(engine).0, [241.0]);
    assert!(!engine.tickets.turned_for(ticket.id, MODEL, FIRST));
    feed.publish(&stating(&[150.0, 90.0]));
    settle().await;
    assert!(engine.tickets.turned_for(ticket.id, MODEL, FIRST));
    assert_eq!(engine.turn(ticket).await, Turn::Now);
    assert_eq!(held(engine), (vec![240.0], 0), "150 + 90 at the turn");
    let placed = place(Some(ticket)).expect("its turn came");
    assert_eq!(held(engine), (vec![241.0], 1), "the pick adds one");
    drop(placed);
    assert_eq!(held(engine), (vec![240.0], 0));
    task.abort();
}

#[tokio::test(start_paused = true)]
async fn a_load_limit_of_signals_alone_is_fed_by_the_reports_its_admission_asks() {
    let load_limits = json!({
        "single": [{ "limit": 100, "metrics": [{ "name": "signal.held" }] }],
    });
    let mut document = declaring(holding(stock("round_robin"), 1, load_limits, 1));
    document
        .admissions
        .get_mut("batch")
        .expect("admission")
        .scheduler = None;
    let engine = hosted(&document);
    let list = pool(2);
    let members = PublishedList::new(Arc::clone(&list));
    let (feed, channel) = monitor(&stating(&[150.0, 100.0]));
    engine.set_loads(channel);
    let task = spawned(engine.run()).await;
    let request = request(-100, 0, None, WorkerLists::Single(members.lent()));
    drop(
        engine
            .place(&request)
            .expect("signals alone never hold a request"),
    );
    assert_eq!(counted(engine, AdmissionResult::Held), 0);
    assert_eq!(held(engine), (vec![250.0], 0));
    feed.publish(&stating(&[150.0, 90.0]));
    settle().await;
    let placed = engine.place(&request).expect("the second worker reopened");
    assert!(Arc::ptr_eq(&placed.worker, &list[1]));
    assert_eq!(held(engine), (vec![240.0], 0));
    drop(placed);
    task.abort();
}

#[tokio::test(start_paused = true)]
async fn a_share_under_one_is_a_part_of_the_room_a_signals_values_leave() {
    let load_limits = json!({ "single": [{ "limit": 100, "metrics": [{ "name": "sent.requests", "multiplier": 10 }, { "name": "signal.held" }] }] });
    let document = declaring(logging(stock("round_robin"), 1, load_limits, 0.5));
    let engine = log_hosted(&document);
    let list = pool(2);
    let members = PublishedList::new(Arc::clone(&list));
    publish_reports(engine, &stating(&[80.0, 40.0]));
    let place = || {
        let request = request(-100, 0, None, WorkerLists::Single(members.lent()));
        engine.place(&request).expect("a placement")
    };
    let passed = [place(), place(), place(), place()];
    let over = place();
    assert_eq!(counted(engine, AdmissionResult::Passed), 4);
    assert_eq!(counted(engine, AdmissionResult::WouldHold), 1);
    assert_eq!(held(engine), (vec![160.0], 4));
    assert_eq!(stood(engine), (vec![vec![90.0, 70.0]], 0));

    tokio::time::advance(Duration::from_millis(1)).await;
    publish_reports(engine, &stating(&[40.0, 40.0]));
    let fits = [place(), place()];
    let over_again = place();
    assert_eq!(counted(engine, AdmissionResult::Passed), 6);
    assert_eq!(counted(engine, AdmissionResult::WouldHold), 2);
    assert_eq!(held(engine), (vec![140.0], 6));
    assert_eq!(stood(engine), (vec![vec![70.0, 70.0]], 0));
    drop((passed, over, fits, over_again));
    assert_eq!(held(engine), (vec![80.0], 0), "the values alone");
}

#[tokio::test(start_paused = true)]
async fn the_signals_of_a_load_limit_add_up_in_the_order_of_their_names() {
    // Added in this list's order the three read a float step under 1.6; in name order, 1.6.
    let metrics = json!([
        { "name": "signal.ahead" },
        { "name": "signal.more", "multiplier": 0.4 },
        { "name": "signal.held", "multiplier": 0.2 },
        { "name": "sent.requests" },
    ]);
    let load_limits = json!({
        "single": [
            { "limit": 1000, "metrics": [{ "name": "sent.requests" }] },
            { "limit": 1.6, "metrics": metrics },
        ],
    });
    let mut document = declaring(holding(stock("round_robin"), 1, load_limits, 1));
    let more = json!({ "unit": "tokens", "max_age_ms": 60_000 });
    let more = serde_json::from_value(more).expect("a well-formed signal");
    document.signals.insert("more".to_owned(), more);
    let engine = hosted(&document);
    let members = PublishedList::new(pool(1));
    let mut stated = stating(&[1.0]);
    for report in stated.values_mut() {
        report.loads[0].values.push(NamedValue {
            name: "more".into(),
            unit: "tokens".into(),
            value: 1.0,
            age_ms: None,
        });
    }
    let (_feed, channel) = monitor(&stated);
    engine.set_loads(channel);
    let task = spawned(engine.run()).await;
    let request = request(-100, 0, None, WorkerLists::Single(members.lent()));
    let waits = engine.place(&request).map(|_| ());
    assert!(
        matches!(waits, Err(Unplaced::Held(_))),
        "the second load limit is crossed: {waits:?}"
    );
    assert_eq!(held(engine), (vec![0.0, 1.6], 0));
    task.abort();
}

#[tokio::test(flavor = "current_thread")]
async fn pair_fifo_ticket_stays_held_when_expired_prefill_panics_and_wakes_after_heal() {
    use std::{
        future::Future,
        pin::{pin, Pin},
        sync::atomic::{AtomicU8, Ordering::SeqCst},
        task::{Context, Poll, Waker},
    };

    use smg_worker::{
        load::state::LoadSnapshot,
        test_support::{panicking_reads, PANIC_ROUTING_STATE},
    };

    let poll_once = |fut: Pin<&mut dyn Future<Output = Turn>>| {
        let mut cx = Context::from_waker(Waker::noop());
        fut.poll(&mut cx)
    };
    let load_limits = json!({
        "prefill": [{
            "limit": 5,
            "metrics": [
                { "name": "load.queued" },
                { "name": "sent.requests" },
                { "name": "signal.held" },
            ],
        }],
        "decode": [{
            "limit": 5,
            "metrics": [{ "name": "load.queued" }, { "name": "sent.requests" }],
        }],
    });
    let presets = PolicySpec::pair_presets("round_robin", "round_robin").expect("presets");
    let mut document = holding(presets, 1, load_limits, 8);
    let signal = serde_json::from_value(json!({ "unit": "tokens", "max_age_ms": 1_000 }))
        .expect("a well-formed signal");
    document.signals.insert("held".to_owned(), signal);
    document
        .admissions
        .get_mut("batch")
        .expect("admission")
        .scheduler
        .as_mut()
        .expect("scheduler")
        .queues[0]
        .timeout_ms = Some(60_000);
    let engine = hosted(&document);

    let prefill_mask = Arc::new(AtomicU8::new(0));
    let prefill_spec = WorkerSpec {
        worker_type: WorkerType::Prefill,
        ..WorkerSpec::new("grpc://prefill-0:9000".to_owned())
    };
    let prefill_raw = <BasicWorkerBuilder>::from_spec(prefill_spec)
        .health_config(no_health_check())
        .build();
    prefill_raw.set_status(WorkerStatus::Ready);
    let prefill: Arc<dyn Worker> =
        panicking_reads(Arc::new(prefill_raw), Arc::clone(&prefill_mask));
    let decode = side("decode", WorkerType::Decode, 1);
    let prefill_list = PublishedList::new(Arc::from([Arc::clone(&prefill)]));
    let decode_list = PublishedList::new(decode);
    let classes = PartnerClasses::number(1, [&[0_u32][..], &[0][..]]);
    let place = |ticket: Option<Ticket>| {
        let lists = PairLists {
            prefill: prefill_list.lent(),
            decode: decode_list.lent(),
            classes: &classes,
            admission: &Open,
            prefill_places: None,
            decode_places: None,
            prefill_stalled: &[],
            prefill_held: &[],
            decode_stalled: &[],
            decode_held: &[],
        };
        engine.place(&request(-100, 0, ticket, WorkerLists::Pair(lists)))
    };

    let snap = |p_queued: Option<i32>, d_queued: i32, at: Instant| {
        let mut reports = Vec::new();
        if let Some(p_queued) = p_queued {
            let mut p = one_rank_load_reqs_only(p_queued, 0.0, 0.0);
            p.sampled_at = Some(at);
            p.loads[0].values = vec![NamedValue {
                name: "held".into(),
                unit: "tokens".into(),
                value: 0.0,
                age_ms: None,
            }];
            reports.push(("grpc://prefill-0:9000".to_owned(), p));
        }
        let mut d = one_rank_load_reqs_only(d_queued, 0.0, 0.0);
        d.sampled_at = Some(at);
        reports.push(("grpc://decode-0:9000".to_owned(), d));
        LoadSnapshot::from_loads_for_test(reports)
    };

    let t0 = Instant::now();
    engine.reported(&snap(Some(0), 10, t0), t0);
    let Err(Unplaced::Held(ticket)) = place(None).map(|_| ()) else {
        panic!("overloaded decode must hold pair ticket");
    };
    let mut wait = pin!(engine.turn(ticket));
    assert_eq!(poll_once(wait.as_mut()), Poll::Pending);

    let t_exp = t0 + Duration::from_secs(2);
    let before = engine.upkeep_faults();
    prefill_mask.store(PANIC_ROUTING_STATE, SeqCst);
    engine.reported(&snap(None, 0, t_exp), t_exp);
    assert_eq!(engine.upkeep_faults(), before + 1);
    assert_eq!(
        poll_once(wait.as_mut()),
        Poll::Pending,
        "decode recovery must not wake FIFO pair ticket against expired panicking prefill"
    );

    engine.upkeep(t_exp + Duration::from_secs(1));
    assert_eq!(
        poll_once(wait.as_mut()),
        Poll::Pending,
        "upkeep sweep must keep FIFO pair ticket held while prefill panics"
    );

    let t_heal = t_exp + Duration::from_secs(2);
    prefill_mask.store(0, SeqCst);
    engine.reported(&snap(Some(0), 0, t_heal), t_heal);
    assert_eq!(
        poll_once(wait.as_mut()),
        Poll::Ready(Turn::Now),
        "healed prefill with fresh signal must wake waiting FIFO pair ticket"
    );
    drop(place(Some(ticket)).expect("turned pair places after heal"));
}

#[tokio::test(flavor = "current_thread")]
async fn unsized_fifo_ticket_wakes_on_guard_drop_recovery_after_expired_panic() {
    use std::{
        future::Future,
        pin::{pin, Pin},
        sync::atomic::{AtomicU8, Ordering::SeqCst},
        task::{Context, Poll, Waker},
    };

    use smg_worker::{
        load::state::LoadSnapshot,
        test_support::{panicking_reads, PANIC_ROUTING_STATE},
    };

    use crate::tracking::Placed;

    let poll_once = |fut: Pin<&mut dyn Future<Output = Turn>>| {
        let mut cx = Context::from_waker(Waker::noop());
        fut.poll(&mut cx)
    };
    let load_limits = json!({
        "single": [{
            "limit": 5,
            "metrics": [
                { "name": "load.queued" },
                { "name": "candidate.in_flight" },
                { "name": "signal.held" },
            ],
        }],
    });
    let mut document = queued(
        holding(stock("round_robin"), 1, load_limits, 8),
        json!([
            { "priority": -1, "size": 8, "timeout_ms": 60_000, "can_preempt": true },
            { "priority": -11, "size": 8, "timeout_ms": 60_000, "preemptible": "before_first_byte" },
        ]),
    );
    let signal = serde_json::from_value(json!({ "unit": "tokens", "max_age_ms": 1_000 }))
        .expect("a well-formed signal");
    document.signals.insert("held".to_owned(), signal);
    let engine = in_flight::counting_hosted(&document);

    let mask = Arc::new(AtomicU8::new(0));
    let raw = <BasicWorkerBuilder>::from_spec(WorkerSpec::new("grpc://single-0:9000".to_owned()))
        .health_config(no_health_check())
        .build();
    raw.set_status(WorkerStatus::Ready);
    let worker: Arc<dyn Worker> = panicking_reads(Arc::new(raw), Arc::clone(&mask));
    let members = PublishedList::new(Arc::from([Arc::clone(&worker)]));
    let place = |ticket: Option<Ticket>| {
        engine.place(&request(
            -100,
            0,
            ticket,
            WorkerLists::Single(members.lent()),
        ))
    };

    let snap = |queued_reqs: i32, at: Instant| {
        let mut report = one_rank_load_reqs_only(queued_reqs, 0.0, 0.0);
        report.sampled_at = Some(at);
        report.loads[0].values = vec![NamedValue {
            name: "held".into(),
            unit: "tokens".into(),
            value: 0.0,
            age_ms: None,
        }];
        LoadSnapshot::from_loads_for_test(vec![("grpc://single-0:9000".to_owned(), report)])
    };

    let t0 = Instant::now();
    engine.reported(&snap(0, t0), t0);
    let (placed, preemptible) = engine.preemptible(|| place(None));
    let placed = placed.expect("initial open worker places request");
    let _preemptible = preemptible.expect("preemptible listing active");
    let guard_worker = Arc::clone(&placed.worker);
    let side = Box::new(placed.kept().sides().0);
    let guard = Placed::by_engine(guard_worker, Some(side), None).guard(None);

    let t_exp = t0 + Duration::from_secs(2);
    let before = engine.upkeep_faults();
    mask.store(PANIC_ROUTING_STATE, SeqCst);
    engine.reported(&snap(0, t_exp), t_exp);
    assert_eq!(engine.upkeep_faults(), before + 1);

    let Err(Unplaced::Held(ticket)) = place(None).map(|_| ()) else {
        panic!("expired panicking worker must hold FIFO ticket");
    };
    let mut wait = pin!(engine.turn(ticket));
    assert_eq!(poll_once(wait.as_mut()), Poll::Pending);

    mask.store(0, SeqCst);
    drop(guard);
    assert_eq!(
        poll_once(wait.as_mut()),
        Poll::Ready(Turn::Now),
        "guard-drop recovery clearing uncounted bit must wake waiting FIFO ticket"
    );
    drop(place(Some(ticket)).expect("woken FIFO ticket places after guard drop"));
}

//! While a request waits, the engine checks the workers every 100 ms and not once a second.

use std::{
    future::Future,
    panic::panic_any,
    pin::Pin,
    sync::atomic::{AtomicU8, AtomicUsize, Ordering},
    task::{Context, Poll, Waker},
    time::Duration,
};

use smg_worker::{
    health::circuit_breaker::{CircuitBreaker, CircuitBreakerConfig},
    identity::basic::BasicWorker,
    model_card::ModelCard,
    runtime::StallReason,
    test_support::{count_worker_reads, panicking_reads, PANIC_ROUTING_STATE},
};
use tokio::time::{sleep, timeout};

use super::*;
use crate::{
    engine::{framework::admission::on_rebind, in_process::task::tests::spawned},
    tracking::{lease::DISPATCH_TTL, Placement},
};

const MS: Duration = Duration::from_millis(1);
const EARLY: Duration = Duration::from_millis(100);

fn one_request(generation: u64) -> PolicySpec {
    let load_limits =
        json!({ "single": [{ "limit": 1, "metrics": [{ "name": "sent.requests" }] }] });
    // `place` reads the real clock, which a paused test runs ahead of.
    let queues = json!([{ "priority": -1, "size": 8, "timeout_ms": 60_000 }]);
    queued(
        holding(stock("round_robin"), generation, load_limits, 8),
        queues,
    )
}

fn breaker(timeout_duration: Duration) -> CircuitBreakerConfig {
    CircuitBreakerConfig {
        failure_threshold: 1,
        success_threshold: 1,
        timeout_duration,
        window_duration: Duration::from_secs(60),
    }
}

fn worker() -> Arc<BasicWorker> {
    let worker = <BasicWorkerBuilder>::new(url(0))
        .model(ModelCard::new(MODEL))
        .health_config(no_health_check())
        .circuit_breaker_config(breaker(Duration::from_secs(60)))
        .build();
    worker.set_status(WorkerStatus::Ready);
    Arc::new(worker)
}

fn listed(worker: &Arc<BasicWorker>) -> PublishedList {
    PublishedList::new(Arc::from([Arc::clone(worker) as Arc<dyn Worker>]))
}

fn asks<'a>(
    engine: &'static InProcess,
    list: &'a PublishedList,
    ticket: Option<Ticket>,
) -> Result<Placement<'a>, Unplaced> {
    engine.place(&request(-100, 0, ticket, WorkerLists::Single(list.lent())))
}

fn waits(engine: &'static InProcess, list: &PublishedList) -> Ticket {
    match asks(engine, list, None).map(|_| ()) {
        Err(Unplaced::Held(ticket)) => ticket,
        other => panic!("no worker has room: {other:?}"),
    }
}

type Waiting = Pin<Box<dyn Future<Output = Turn>>>;

fn waiting(engine: &'static InProcess, list: &PublishedList) -> Waiting {
    Box::pin(engine.turn(waits(engine, list)))
}

/// How many turns came, each told once. No wait may end otherwise.
fn came(waiting: &mut Vec<Waiting>) -> usize {
    let before = waiting.len();
    let mut cx = Context::from_waker(Waker::noop());
    waiting.retain_mut(|turn| match turn.as_mut().poll(&mut cx) {
        Poll::Pending => true,
        Poll::Ready(turn) => {
            assert_eq!(turn, Turn::Now);
            false
        }
    });
    before - waiting.len()
}

fn upkeep(engine: &InProcess) {
    engine.upkeep(tokio::time::Instant::now().into_std());
}

/// Workers that the load limit counts as open or full, not the ones that are lost.
fn counted_workers(engine: &InProcess) -> u32 {
    let mut workers = 0;
    engine.admission_load_limits(|told| workers += told.workers);
    workers
}

/// Loses the worker on `true` and brings it back on `false`.
type Kind = fn(&BasicWorker, bool);

const NOT_READY: Kind = |worker, lost| {
    worker.set_status(if lost {
        WorkerStatus::NotReady
    } else {
        WorkerStatus::Ready
    });
};
const STALL: Kind = |worker, lost| {
    assert!(worker.set_stall(lost.then_some(StallReason::Unreachable)));
};
const BREAKER_RESET: Kind = |worker, lost| {
    if lost {
        worker.record_circuit_breaker_outcome(false);
    } else {
        worker.reset_circuit_breaker();
    }
};
/// The timeout passes, which the worker publishes only when it is read.
const BREAKER_TIMEOUT: Kind = |worker, lost| {
    if lost {
        worker.record_circuit_breaker_outcome(false);
    } else {
        let expired = CircuitBreaker::with_config_and_label(breaker(Duration::ZERO), String::new());
        expired.record_outcome(false);
        worker.circuit_breaker.store(Arc::new(expired));
    }
};

#[tokio::test(start_paused = true)]
async fn a_held_request_gets_its_turn_within_100_ms_of_a_workers_recovery() {
    let kinds = [
        ("not ready", NOT_READY),
        ("stall", STALL),
        ("breaker reset", BREAKER_RESET),
        ("breaker timeout", BREAKER_TIMEOUT),
    ];
    let mut late = Vec::new();
    for (kind, turn) in kinds {
        for reload in [false, true] {
            let worker = worker();
            let list = listed(&worker);
            let engine = hosted(&one_request(1));
            let task = spawned(engine.run()).await;
            drop(asks(engine, &list, None).expect("an idle worker"));
            turn(&worker, true);
            sleep(Duration::from_secs(1)).await;
            let ticket = waits(engine, &list);
            if reload {
                let next = validated(&one_request(2));
                engine.apply(next).expect("the reload applies");
                waits(engine, &list);
            }
            sleep(40 * MS).await;
            turn(&worker, false);
            if timeout(EARLY, engine.turn(ticket)).await == Ok(Turn::Now) {
                drop(asks(engine, &list, Some(ticket)).expect("its worker is back"));
            } else {
                late.push(format!("{kind}, reload: {reload}"));
            }
            task.abort();
        }
    }
    assert!(late.is_empty(), "no turn within 100 ms: {late:?}");
}

/// The tenth early check and the upkeep fall due at the same instant, in either order.
#[tokio::test(start_paused = true)]
async fn an_early_check_and_an_upkeep_due_together_behind_a_reload_give_one_turn() {
    let list = PublishedList::new(pool(1));
    let engine = hosted(&one_request(1));
    let task = spawned(engine.run()).await;
    let _taken = asks(engine, &list, None).expect("an idle worker");
    sleep(950 * MS).await;
    let mut turns = vec![waiting(engine, &list), waiting(engine, &list)];
    let next = validated(&one_request(2));
    engine.apply(next).expect("the reload applies");
    sleep(60 * MS).await;
    assert_eq!(came(&mut turns), 1, "no request has asked the list");
    sleep(9 * EARLY).await;
    assert_eq!(came(&mut turns), 0, "the early checks give none");
    sleep(EARLY).await;
    assert_eq!(came(&mut turns), 1, "the next upkeep's");
    task.abort();
}

/// Such a turn books nothing: its request asks the list, and waits on where it brings no room.
#[tokio::test(start_paused = true)]
async fn where_no_list_stands_only_the_upkeep_gives_the_turn_that_asks_one() {
    for reload in [true, false] {
        let worker = worker();
        let list = listed(&worker);
        let engine = hosted(&one_request(1));
        drop(asks(engine, &list, None).expect("an idle worker"));
        NOT_READY(&worker, true);
        upkeep(engine);
        let mut turns = vec![waiting(engine, &list), waiting(engine, &list)];
        if reload {
            let next = validated(&one_request(2));
            engine.apply(next).expect("the reload applies");
        }
        // Behind a reload no request has asked the list; without one its host drops it.
        drop(list);
        for _ in 0..2 {
            engine.recheck();
            engine.recheck();
            assert_eq!(came(&mut turns), 0, "reload: {reload}");
            upkeep(engine);
            assert_eq!(came(&mut turns), 1, "reload: {reload}");
        }
    }
}

/// A list's first ask restates the load limits of every model, those with no list too.
#[tokio::test(start_paused = true)]
async fn another_models_new_list_gives_no_turn_where_no_list_stands() {
    let list = PublishedList::new(pool(1));
    let others = [1, 2].map(|at| {
        let worker = ready_worker(&url(at), "another-model");
        PublishedList::new(Arc::from([worker]))
    });
    let joins = |engine: &'static InProcess, at: usize| {
        let lists = WorkerLists::Single(others[at].lent());
        let asked = engine.place(&PlaceRequest::of("another-model", lists));
        asked.expect("its worker is idle")
    };
    let engine = hosted(&one_request(1));
    let task = spawned(engine.run()).await;
    let _taken = asks(engine, &list, None).expect("an idle worker");
    sleep(40 * MS).await;
    let mut turns = vec![waiting(engine, &list), waiting(engine, &list)];
    let next = validated(&one_request(2));
    engine.apply(next).expect("the reload applies");
    let _first = joins(engine, 0);
    sleep(8 * EARLY).await;
    assert_eq!(came(&mut turns), 0, "ahead of the upkeep");
    sleep(2 * EARLY).await;
    assert_eq!(came(&mut turns), 1, "the upkeep's");
    let _second = joins(engine, 1);
    sleep(8 * EARLY).await;
    assert_eq!(came(&mut turns), 0, "behind the upkeep");
    task.abort();
}

/// The upkeep panics at one model's worker, behind its look for lists and ahead of its wake.
#[tokio::test(start_paused = true)]
async fn an_early_check_gives_the_turn_that_a_panicking_upkeep_owes_another_model() {
    let [ready, bound, lost] = [worker(), worker(), worker()];
    let (stays, leaves, dropped) = (listed(&ready), listed(&bound), listed(&lost));
    let engine = hosted(&one_request(1));
    let other = |list: &PublishedList| {
        let lists = WorkerLists::Single(list.lent());
        let asked = PlaceRequest {
            priority: -100,
            ..PlaceRequest::of("another-model", lists)
        };
        engine.place(&asked).map(|_| ())
    };
    for list in [&stays, &leaves] {
        drop(asks(engine, list, None).expect("an idle worker"));
    }
    other(&dropped).expect("an idle worker");
    NOT_READY(&lost, true);
    upkeep(engine);
    let Err(Unplaced::Held(ticket)) = other(&dropped) else {
        panic!("its worker is lost");
    };
    let mut turns: Vec<Waiting> = vec![Box::pin(engine.turn(ticket))];
    drop((leaves, dropped));
    let faults = engine.upkeep_faults();
    on_rebind(|_| panic_any("a rebind"));
    upkeep(engine);
    assert_eq!(engine.upkeep_faults(), faults + 1);
    assert_eq!(came(&mut turns), 0);
    engine.recheck();
    assert_eq!(came(&mut turns), 1);
}

#[tokio::test(start_paused = true)]
async fn an_early_check_gives_every_turn_where_only_an_empty_list_stands() {
    let worker = worker();
    let (list, empty) = (listed(&worker), PublishedList::new(pool(0)));
    let engine = hosted(&one_request(1));
    drop(asks(engine, &list, None).expect("an idle worker"));
    NOT_READY(&worker, true);
    upkeep(engine);
    let mut turns = vec![waiting(engine, &list), waiting(engine, &list)];
    assert!(asks(engine, &empty, None).is_err(), "it names no worker");
    engine.recheck();
    assert_eq!(came(&mut turns), 0, "the other list stands");
    drop(list);
    engine.recheck();
    assert_eq!(came(&mut turns), 2);
}

/// A gateway that is gone leaves its ticket at the head, past the time that a turn is kept.
#[tokio::test(start_paused = true)]
async fn an_early_check_takes_a_stale_head_off_and_turns_the_request_behind_it() {
    let queues = json!([
        { "priority": -100, "size": 8, "timeout_ms": 60_000 },
        { "priority": -10, "size": 8, "timeout_ms": 1_000 },
    ]);
    let worker = worker();
    let list = listed(&worker);
    let engine = hosted(&queued(one_request(1), queues));
    drop(asks(engine, &list, None).expect("an idle worker"));
    NOT_READY(&worker, true);
    upkeep(engine);
    let head = request(-10, 0, None, WorkerLists::Single(list.lent()));
    assert!(matches!(engine.place(&head), Err(Unplaced::Held(_))));
    let mut behind = vec![waiting(engine, &list)];
    // `place` reads the real clock: ten seconds for a slow machine.
    sleep(Duration::from_secs(1 + 10) + DISPATCH_TTL).await;
    NOT_READY(&worker, false);
    engine.recheck();
    assert_eq!(came(&mut behind), 1, "the stale head took no turn");
}

#[tokio::test(start_paused = true)]
async fn a_recovery_through_a_retired_registration_gives_the_turn_within_100_ms() {
    let [retired, current] = [worker(), worker()];
    assert!(current.inherit_shared_state_from(retired.as_ref()));
    retired.abort_background_tasks();
    let list = listed(&current);
    let engine = hosted(&one_request(1));
    let task = spawned(engine.run()).await;
    drop(asks(engine, &list, None).expect("an idle worker"));
    NOT_READY(&retired, true);
    sleep(Duration::from_secs(1)).await;
    let ticket = waits(engine, &list);
    sleep(40 * MS).await;
    NOT_READY(&retired, false);
    assert_eq!(timeout(EARLY, engine.turn(ticket)).await, Ok(Turn::Now));
    task.abort();
}

/// Two registrations at one address, the bound one not ready. Its list leaves.
#[tokio::test(start_paused = true)]
async fn a_ready_registration_that_replaces_another_gives_the_turn_and_a_panic_only_delays_it() {
    for panics in [false, true] {
        let [ready, bound] = [worker(), worker()];
        let (stays, leaves) = (listed(&ready), listed(&bound));
        let engine = hosted(&one_request(1));
        let task = spawned(engine.run()).await;
        for list in [&stays, &leaves] {
            drop(asks(engine, list, None).expect("an idle worker"));
        }
        NOT_READY(&bound, true);
        sleep(Duration::from_secs(1)).await;
        let ticket = waits(engine, &leaves);
        sleep(40 * MS).await;
        let faults = engine.upkeep_faults();
        if panics {
            on_rebind(|_| panic_any("a rebind"));
        }
        drop(leaves);
        let mut turn = std::pin::pin!(engine.turn(ticket));
        if panics {
            assert!(timeout(EARLY, &mut turn).await.is_err());
            assert_eq!(engine.upkeep_faults(), faults + 1, "held as the upkeep's");
        }
        let came = timeout(EARLY, &mut turn).await;
        assert_eq!(came, Ok(Turn::Now), "panics: {panics}");
        assert_eq!(engine.upkeep_faults(), faults + u64::from(panics));
        task.abort();
    }
}

#[tokio::test(start_paused = true)]
async fn a_worker_read_that_panics_in_the_early_check_is_an_upkeep_fault() {
    let mask = Arc::new(AtomicU8::new(0));
    let worker = panicking_reads(ready_worker(&url(0), MODEL), Arc::clone(&mask));
    let list = PublishedList::new(Arc::from([worker]));
    let engine = hosted(&one_request(1));
    let task = spawned(engine.run()).await;
    let taken = asks(engine, &list, None).expect("an idle worker");
    let ticket = waits(engine, &list);
    let faults = engine.upkeep_faults();
    mask.store(PANIC_ROUTING_STATE, Ordering::SeqCst);
    sleep(EARLY).await;
    mask.store(0, Ordering::SeqCst);
    assert!(engine.upkeep_faults() > faults);
    drop(taken);
    assert_eq!(timeout(EARLY, engine.turn(ticket)).await, Ok(Turn::Now));
    task.abort();
}

#[tokio::test(start_paused = true)]
async fn a_lost_worker_is_counted_out_within_100_ms_while_a_request_waits() {
    for waiting in [true, false] {
        let list = pool(2);
        let members = PublishedList::new(Arc::clone(&list));
        let engine = hosted(&one_request(1));
        let task = spawned(engine.run()).await;
        let _taken = [(); 2].map(|()| asks(engine, &members, None).expect("room"));
        if waiting {
            waits(engine, &members);
        }
        sleep(40 * MS).await;
        assert_eq!(counted_workers(engine), 2);
        list[1].set_status(WorkerStatus::NotReady);
        sleep(EARLY).await;
        let counted = counted_workers(engine);
        assert_eq!(counted, 2 - u32::from(waiting), "waiting: {waiting}");
        task.abort();
    }
}

#[tokio::test(start_paused = true)]
async fn the_early_check_runs_only_while_a_request_waits() {
    let reads = Arc::new(AtomicUsize::new(0));
    let worker = count_worker_reads(ready_worker(&url(0), MODEL), Arc::clone(&reads));
    let list = PublishedList::new(Arc::from([worker]));
    let engine = hosted(&one_request(1));
    let task = spawned(engine.run()).await;
    let _taken = asks(engine, &list, None).expect("an idle worker");
    reads.store(0, Ordering::SeqCst);
    engine.upkeep(tokio::time::Instant::now().into_std());
    let one = reads.swap(0, Ordering::SeqCst);
    assert!(one > 0, "a sweep reads the worker");
    let sweeps = async |span: Duration| {
        reads.store(0, Ordering::SeqCst);
        sleep(span).await;
        let read = reads.load(Ordering::SeqCst);
        assert_eq!(read % one, 0);
        read / one
    };
    sleep(40 * MS).await;
    assert_eq!(sweeps(4 * EARLY).await, 0, "nobody waits");
    let ticket = waits(engine, &list);
    assert_eq!(sweeps(4 * EARLY).await, 4, "one each 100 ms");
    engine.given_up(ticket.id);
    assert_eq!(sweeps(EARLY).await, 0, "nobody waits any more");
    assert_eq!(sweeps(10 * EARLY).await, 1, "the upkeep's own");
    task.abort();
}

#[tokio::test(start_paused = true)]
async fn the_early_check_leaves_the_rate_limits_counters_to_the_upkeep() {
    let mut document = one_request(1);
    let limits = json!([{ "by": "tenant", "requests_per_minute": 6000, "mode": "enforce" }]);
    for admission in document.admissions.values_mut() {
        admission.rate_limits = serde_json::from_value(limits.clone()).expect("the limits");
    }
    let list = PublishedList::new(pool(1));
    let catalog = StageRegistry::builtin()
        .holding_requests()
        .stating_tenants();
    let applied = AppliedSpec::validate_in(&document, &catalog, &[]);
    let applied = applied.expect("the document validates");
    let engine: &'static InProcess = Box::leak(Box::new(InProcess::new(applied)));
    let task = spawned(engine.run()).await;
    let place = || {
        let asked = PlaceRequest {
            tenant: Some("one"),
            tenant_hash: 1,
            ..request(-100, 0, None, WorkerLists::Single(list.lent()))
        };
        engine.place(&asked)
    };
    let counters = || {
        let document = engine.in_force();
        let admitted = document.spec.engine().admitted().expect("an admission");
        let mut counters = 0;
        admitted.limit_counts(|_, _, by| counters += by.counters);
        counters
    };
    // `place` charges by the real clock: ten seconds behind, so that a slow machine changes nothing.
    sleep(Duration::from_secs(10) + 20 * MS).await;
    let _taken = place().expect("an idle worker");
    assert!(matches!(place(), Err(Unplaced::Held(_))));
    assert_eq!(counters(), 1);
    sleep(840 * MS).await;
    assert_eq!(
        counters(),
        1,
        "full again, and still there after eight checks"
    );
    sleep(2 * EARLY).await;
    assert_eq!(counters(), 0, "the upkeep drops it");
    task.abort();
}

use std::{
    cell::RefCell,
    sync::{mpsc, Arc},
    time::{Duration, Instant},
};

use parking_lot::Mutex;
use tokio::{runtime::Handle, task::yield_now, time::advance};

use super::*;
use crate::{
    health::{
        circuit_breaker::{CircuitBreakerConfig, CircuitState},
        liveness::{
            now_ms, on_contact, on_contact_failed, on_probe_passed, on_request_transport_failure,
            on_token_progress_at, sweep,
        },
    },
    runtime::{
        PoolRoutingSummary, PublishedRouting, WorkerReadinessObserver, WorkerRuntime,
        AVAILABLE_CODE, STALE_BIT, SUMMARY_HOOK,
    },
    test_support::{no_health_check, BasicWorkerBuilder},
    worker::WorkerStatus,
};

const COOLDOWN: Duration = Duration::from_millis(2_500);
const MOMENT: Duration = Duration::from_millis(1);
/// The wait for a thread that may be deadlocked; a busy machine can keep a sound one waiting.
const STUCK: Duration = Duration::from_secs(60);

fn built(url: &str, engine: RuntimeType, breaker_failures: u32) -> Arc<dyn Worker> {
    let worker = BasicWorkerBuilder::new(url)
        .connection_mode(ConnectionMode::Grpc)
        .runtime_type(engine)
        .health_config(no_health_check())
        .circuit_breaker_config(CircuitBreakerConfig {
            failure_threshold: breaker_failures,
            timeout_duration: Duration::from_secs(3_600),
            ..CircuitBreakerConfig::default()
        })
        .build();
    worker.set_status(WorkerStatus::Ready);
    Arc::new(worker)
}

fn ready(url: &str) -> Arc<dyn Worker> {
    built(url, RuntimeType::Sglang, 3)
}

fn runtime(worker: &Arc<dyn Worker>) -> Arc<WorkerRuntime> {
    worker.runtime_state().expect("a basic worker's runtime")
}

fn fail(worker: &Arc<dyn Worker>) {
    on_request_transport_failure(worker, "connection lost");
}

/// What the timer does at the end of the cooldown.
fn end(worker: &Arc<dyn Worker>) {
    assert_eq!(runtime(worker).end_transport_cooldown(true), None);
    let basic = worker.as_any().downcast_ref::<BasicWorker>();
    basic.expect("a basic worker").notify_stall_changed();
}

/// Lets `time` pass, and what is due then run.
async fn pass(time: Duration) {
    advance(time).await;
    yield_now().await;
}

fn reads(worker: &Arc<dyn Worker>) -> [bool; 3] {
    [
        worker.is_available(),
        worker.is_healthy_and_eligible(),
        worker.routing_state().eligible(),
    ]
}

type Read = fn(&dyn Worker) -> bool;

const EACH: [(&str, Read); 3] = [
    ("is_available", |w| w.is_available()),
    ("is_healthy_and_eligible", |w| w.is_healthy_and_eligible()),
    ("routing_state", |w| w.routing_state().eligible()),
];

#[derive(Debug)]
struct Seen(Arc<dyn Worker>, Mutex<Vec<bool>>);

impl WorkerReadinessObserver for Seen {
    fn on_readiness_changed(&self) {
        let ready = self.0.routing_state().eligible_ignoring_overload();
        self.1.lock().push(ready);
    }
}

/// Nothing reads these workers and no sweep runs, as on a gateway that follows a controller.
#[tokio::test(start_paused = true)]
async fn a_failed_transport_takes_the_worker_out_and_its_timer_alone_brings_it_back() {
    let idle = ready("grpc://idle:1");
    let busy = ready("grpc://busy:1");
    busy.set_overloaded(true);
    let pool = PoolRoutingSummary::from_workers(std::slice::from_ref(&idle)).expect("a pool");
    let any_available = || pool.try_snapshot().expect("no writer").has_available();
    let seen = [&idle, &busy].map(|worker| Arc::new(Seen(Arc::clone(worker), Mutex::default())));
    let _guards = seen.each_ref().map(|seen| {
        let observer = Arc::clone(seen) as Arc<dyn WorkerReadinessObserver>;
        runtime(&seen.0).register_readiness_observer(observer)
    });
    let told = || {
        seen.each_ref()
            .map(|seen| std::mem::take(&mut *seen.1.lock()))
    };
    let published = || [&idle, &busy].map(|worker| runtime(worker).published_routing());

    [&idle, &busy].into_iter().for_each(fail);
    assert_eq!(told(), [vec![false], vec![false]]);
    assert_eq!(reads(&idle), [false; 3]);
    assert_eq!(idle.status(), WorkerStatus::Ready);
    assert_eq!(idle.stall_reason(), Some(StallReason::Unreachable));
    assert_eq!(any_available(), Some(false));

    pass(COOLDOWN - MOMENT).await;
    assert!(told().concat().is_empty(), "a moment before the end");
    assert_eq!(published()[0], PublishedRouting::Other);
    pass(MOMENT).await;
    assert_eq!(told(), [vec![true], vec![true]]);
    let back = [PublishedRouting::Available, PublishedRouting::Overloaded];
    assert_eq!(published(), back);
    assert_eq!(any_available(), Some(true));
    assert_eq!(reads(&idle), [true; 3]);
}

#[tokio::test(start_paused = true)]
async fn a_newer_failure_moves_the_end_also_as_the_timer_is_due() {
    let worker = ready("grpc://engine:1");
    fail(&worker);
    pass(Duration::from_secs(1)).await;
    fail(&worker);
    pass(COOLDOWN - MOMENT).await;
    assert_eq!(reads(&worker), [false; 3]);

    advance(MOMENT).await;
    assert_eq!(reads(&worker), [false; 3], "the timer has yet to run");
    fail(&worker);
    pass(COOLDOWN - MOMENT).await;
    assert_eq!(reads(&worker), [false; 3]);
    pass(MOMENT).await;
    assert_eq!(reads(&worker), [true; 3]);

    fail(&worker);
    yield_now().await;
    advance(COOLDOWN * 4).await;
    assert_eq!(reads(&worker), [false; 3], "a late timer: no read ends it");
    yield_now().await;
    assert_eq!(reads(&worker), [true; 3]);
}

#[tokio::test(start_paused = true)]
async fn one_timer_serves_many_failures_and_the_engine_that_replaces_theirs() {
    let timers = || Handle::current().metrics().num_alive_tasks();
    let old = ready("grpc://engine:1");
    for _ in 0..50 {
        fail(&old);
        advance(MOMENT).await;
    }
    assert_eq!(timers(), 1);
    let new = built("grpc://engine:1", RuntimeType::Vllm, 3);
    assert!(new.inherit_shared_state_from(old.as_ref()));
    old.abort_background_tasks();
    assert_eq!(reads(&new), [true; 3]);
    pass(COOLDOWN / 2).await;
    fail(&new);
    assert_eq!(timers(), 1);
    pass(COOLDOWN - MOMENT).await;
    assert_eq!(reads(&new), [false; 3], "from its own failure on");
    pass(MOMENT).await;
    assert_eq!(reads(&new), [true; 3]);
    assert_eq!(timers(), 0);
}

#[tokio::test(start_paused = true)]
async fn the_timer_of_a_removed_worker_publishes_nothing_and_lets_go_of_it() {
    let worker = ready("grpc://engine:1");
    let rt = runtime(&worker);
    fail(&worker);
    let before = rt.published_state();
    worker.abort_background_tasks();
    let removed = Arc::downgrade(&worker);
    drop(worker);
    pass(COOLDOWN).await;
    assert_eq!(rt.published_state(), before | STALE_BIT);
    assert!(removed.upgrade().is_none());
}

#[test]
fn a_cooldown_ends_with_the_runtime_of_its_timer() {
    let started = || {
        let mut builder = tokio::runtime::Builder::new_current_thread();
        builder.enable_time().build().expect("a runtime")
    };
    let worker = ready("grpc://engine:1");
    let tokio = started();
    tokio.block_on(async { fail(&worker) });
    assert_eq!(reads(&worker), [false; 3]);
    drop(tokio);
    assert_eq!(reads(&worker), [true; 3]);
    assert_eq!(runtime(&worker).published_state(), AVAILABLE_CODE);

    let tokio = started();
    let gone = tokio.handle().clone();
    drop(tokio);
    let _entered = gone.enter();
    fail(&worker);
    assert_eq!(reads(&worker), [true; 3], "no timer can run there");
}

#[test]
fn without_a_runtime_for_its_timer_no_cooldown_starts() {
    let worker = ready("grpc://engine:1");
    fail(&worker);
    assert_eq!(reads(&worker), [true; 3]);
}

#[tokio::test(start_paused = true)]
async fn only_the_timer_ends_a_cooldown_and_only_a_contact_the_veto_beside_it() {
    let worker = ready("grpc://engine:1");
    let rt = runtime(&worker);
    let unreachable = Some(StallReason::Unreachable);
    type Heard = fn(&Arc<dyn Worker>);
    let each: [Heard; 4] = [
        on_contact,
        on_probe_passed,
        |worker| on_token_progress_at(worker, now_ms()),
        |worker| assert!(worker.set_stall(None)),
    ];
    for (place, hear) in each.into_iter().enumerate() {
        // The liveness check vetoes a dead worker under its cooldown.
        fail(&worker);
        pass(COOLDOWN - MOMENT).await;
        on_contact_failed(&worker, "load poll");
        assert_eq!(rt.liveness_veto(), unreachable, "{place}");
        hear(&worker);
        assert_eq!(rt.liveness_veto(), None, "{place}");
        assert_eq!(reads(&worker), [false; 3], "{place}: it still cools down");
        pass(MOMENT).await;
        assert_eq!(reads(&worker), [true; 3], "{place}");
    }

    fail(&worker);
    rt.note_transport_failure();
    pass(COOLDOWN - MOMENT).await;
    sweep(&worker);
    pass(MOMENT).await;
    assert_eq!(rt.stall_reason(), unreachable, "the veto outlasts it");
    assert_eq!(reads(&worker), [false; 3]);
    on_contact(&worker);
    assert_eq!(reads(&worker), [true; 3]);
}

const BEFORE_STALL_READ: u8 = 18;
const BEFORE_BREAKER_MOVE: u8 = 16;
const AFTER_STATE_STORE: u8 = 9;

/// Runs `f` with `change` in its middle: once, as `f` first passes `point`.
fn raced<T>(point: u8, change: impl FnOnce() + 'static, f: impl FnOnce() -> T) -> T {
    type Change = (u8, Box<dyn FnOnce()>);
    std::thread_local! {
        static MEANWHILE: RefCell<Option<Change>> = const { RefCell::new(None) };
    }
    struct Unhook;
    impl Drop for Unhook {
        fn drop(&mut self) {
            SUMMARY_HOOK.set(None);
        }
    }
    MEANWHILE.set(Some((point, Box::new(change))));
    let _unhook = Unhook;
    SUMMARY_HOOK.set(Some(|at| {
        let due = MEANWHILE.with_borrow_mut(|change| change.take_if(|(point, _)| *point == at));
        if let Some((_, change)) = due {
            change();
        }
    }));
    let answer = f();
    assert!(MEANWHILE.take().is_none(), "nothing passed point {point}");
    answer
}

type Change = fn(&Arc<dyn Worker>);

/// Open, and due to go on trial at the next read that asks it.
fn with_a_due_breaker() -> Arc<dyn Worker> {
    let worker = BasicWorkerBuilder::new("grpc://engine:1")
        .connection_mode(ConnectionMode::Grpc)
        .health_config(no_health_check())
        .circuit_breaker_config(CircuitBreakerConfig {
            failure_threshold: 1,
            timeout_duration: Duration::ZERO,
            ..CircuitBreakerConfig::default()
        })
        .build();
    worker.set_status(WorkerStatus::Ready);
    worker.record_circuit_breaker_outcome(false);
    Arc::new(worker)
}

/// A read asks one fact after the other, so an order of two changes within it can let in a worker
/// that was out throughout, whichever veto it is (#14808). A cooldown adds no order of its own.
#[tokio::test]
async fn a_cooldown_that_begins_or_ends_within_a_read_answers_as_a_wedge_does() {
    let cooldown: [Change; 2] = [fail, end];
    let wedge: [Change; 2] = [
        |worker| assert!(worker.set_stall(Some(StallReason::Wedged))),
        |worker| assert!(worker.set_stall(None)),
    ];
    let others: [Change; 3] = [
        |worker| worker.set_status(WorkerStatus::Draining),
        |worker| worker.set_status(WorkerStatus::NotReady),
        |worker| assert!(worker.set_overloaded(true)),
    ];
    for (name, read) in EACH {
        for (place, other) in others.into_iter().enumerate() {
            let [cooling, wedged] = [cooldown, wedge].map(|[begin, end]| {
                let worker = ready("grpc://engine:1");
                begin(&worker);
                let raced_by = Arc::clone(&worker);
                let change = move || [other, end].into_iter().for_each(|f| f(&raced_by));
                raced(BEFORE_STALL_READ, change, || read(worker.as_ref()))
            });
            assert_eq!(cooling, wedged, "{name}, then {place}");
        }
    }
    for (name, read) in [EACH[0], EACH[2]] {
        let [cooling, wedged] = [cooldown, wedge].map(|[begin, _]| {
            let worker = with_a_due_breaker();
            let raced_by = Arc::clone(&worker);
            let change = move || begin(&raced_by);
            raced(BEFORE_BREAKER_MOVE, change, || read(worker.as_ref()))
        });
        assert_eq!(cooling, wedged, "{name}, as its breaker goes on trial");
    }
}

/// One load of one word sees the wedge, both, or the cooldown.
#[tokio::test]
async fn a_wedge_that_ends_under_a_new_cooldown_lets_no_read_in() {
    let lifted: Read = |w| w.routing_state().eligible_ignoring_overload();
    for (name, read, overloaded) in [
        ("is_available", EACH[0].1, false),
        ("is_healthy_and_eligible", EACH[1].1, false),
        ("routing_state", EACH[2].1, false),
        ("overload lifted", lifted, true),
    ] {
        let worker = ready("grpc://engine:1");
        worker.set_overloaded(overloaded);
        worker.set_stall(Some(StallReason::Wedged));
        let other = Arc::clone(&worker);
        let change = move || {
            fail(&other);
            other.set_stall(None);
        };
        let admitted = raced(BEFORE_STALL_READ, change, || read(worker.as_ref()));
        assert!(!admitted, "{name}");
    }
}

#[tokio::test]
async fn a_failure_ahead_of_the_end_of_another_veto_is_seen_by_the_same_routing_state() {
    for lifted in [false, true] {
        let worker = with_a_due_breaker();
        worker.set_overloaded(lifted);
        let other = Arc::clone(&worker);
        let state = raced(
            BEFORE_BREAKER_MOVE,
            move || fail(&other),
            || worker.routing_state(),
        );
        assert!(state.can_execute && state.stalled, "{state:?}");
    }

    let worker = ready("grpc://engine:1");
    worker.set_overloaded(true);
    let other = Arc::clone(&worker);
    let change = move || {
        fail(&other);
        other.set_overloaded(false);
    };
    let state = raced(BEFORE_STALL_READ, change, || worker.routing_state());
    assert!(state.stalled, "{state:?}");
}

#[tokio::test(start_paused = true)]
async fn a_failure_during_the_timers_publish_keeps_the_worker_out() {
    let worker = ready("grpc://engine:1");
    let _summary = PoolRoutingSummary::from_workers(std::slice::from_ref(&worker));
    fail(&worker);
    // The failure moves the end and sets the bit behind the timer's look at the facts, and waits
    // for its publish.
    let failing = runtime(&worker);
    let change = move || assert_eq!(failing.extend_transport_cooldown(), (true, true));
    raced(AFTER_STATE_STORE, change, || end(&worker));
    let basic = worker.as_any().downcast_ref::<BasicWorker>();
    basic.expect("a basic worker").publish_state();
    assert_eq!(reads(&worker), [false; 3]);
    pass(COOLDOWN).await;
    assert_eq!(reads(&worker), [true; 3]);
}

#[tokio::test(start_paused = true)]
async fn a_cooldown_leaves_a_wedge_the_breaker_and_the_status_as_they_were() {
    let wedged = ready("grpc://wedged:1");
    wedged.set_stall(Some(StallReason::Wedged));
    let open = built("grpc://open:1", RuntimeType::Sglang, 1);
    open.record_circuit_breaker_outcome(false);
    let draining = ready("grpc://draining:1");
    draining.set_status(WorkerStatus::Draining);
    let overloaded = ready("grpc://overloaded:1");
    overloaded.set_overloaded(true);
    let failing = ready("grpc://failing:1");
    failing.record_circuit_breaker_outcome(false);
    failing.record_circuit_breaker_outcome(false);
    let all = [&wedged, &open, &draining, &overloaded, &failing];

    let before = all.map(|worker| runtime(worker).published_state());
    all.into_iter().for_each(fail);
    assert!(all.iter().all(|worker| worker.routing_state().stalled));
    assert!(all.iter().all(|worker| !worker.is_available()));
    assert!(!open.routing_state().can_execute);
    pass(COOLDOWN).await;
    assert_eq!(
        all.map(|worker| worker.is_available()),
        [false, false, false, false, true]
    );
    assert_eq!(all.map(|worker| runtime(worker).published_state()), before);

    assert_eq!(wedged.stall_reason(), Some(StallReason::Wedged));
    assert_eq!(open.circuit_breaker_state(), CircuitState::Open);
    assert_eq!(draining.status(), WorkerStatus::Draining);
    assert!(overloaded.is_overloaded());
    failing.record_circuit_breaker_outcome(false);
    assert_eq!(
        failing.circuit_breaker_state(),
        CircuitState::Open,
        "the third in a row"
    );
}

#[tokio::test(start_paused = true)]
async fn a_replacement_keeps_the_cooldown_of_its_own_engine_alone() {
    let url = "grpc://engine:1";
    let old = ready(url);
    fail(&old);
    let same = ready(url);
    assert!(same.inherit_shared_state_from(old.as_ref()));
    old.abort_background_tasks();
    assert_eq!(reads(&same), [false; 3]);
    pass(COOLDOWN).await;
    assert_eq!(reads(&same), [true; 3], "through the retired handle");

    fail(&same);
    let other = built(url, RuntimeType::Vllm, 3);
    assert!(other.inherit_shared_state_from(same.as_ref()));
    same.abort_background_tasks();
    assert_eq!(reads(&other), [true; 3], "another engine answers there");
    fail(&same);
    assert_eq!(
        reads(&other),
        [true; 3],
        "a request of the engine before it"
    );
    fail(&other);
    assert_eq!(reads(&other), [false; 3]);
}

#[tokio::test]
async fn a_failure_that_races_another_engines_replacement_leaves_it_in() {
    let old = ready("grpc://engine:1");
    let new = built("grpc://engine:1", RuntimeType::Vllm, 3);
    let (replaced, replacement) = mpsc::channel();
    let (failed, failure) = mpsc::channel();
    // Between the check that the failure is of the current engine and its cooldown, the
    // replacement puts itself in place and then goes as far as it can.
    let (rt, before, after) = (runtime(&old), Arc::clone(&old), Arc::clone(&new));
    assert!(rt.liveness_guard.load().is_none());
    let race = move || {
        thread::spawn(move || replaced.send(after.inherit_shared_state_from(before.as_ref())));
        let began = Instant::now();
        while rt.liveness_guard.load().is_none() {
            let waited = began.elapsed();
            assert!(waited < STUCK, "the replacement is not in place");
            thread::yield_now();
        }
        thread::sleep(Duration::from_millis(200));
    };
    // On a thread of its own: two sides that wait for each other's lock fail the test, not hang it.
    let tokio = Handle::current();
    thread::spawn(move || {
        let _entered = tokio.enter();
        LIVENESS_GUARD_HOOK.set(Some(Box::new(race)));
        fail(&old);
        failed.send(LIVENESS_GUARD_HOOK.take().is_none())
    });
    let raced = failure.recv_timeout(2 * STUCK);
    assert_eq!(raced, Ok(true), "the failure raced and ended");
    let taken_over = replacement.recv_timeout(STUCK);
    assert_eq!(taken_over, Ok(true), "the replacement ended");
    assert_eq!(reads(&new), [true; 3]);
}

#[test]
fn a_fact_not_yet_published_already_ends_a_workers_eligibility() {
    let facts: [fn(&WorkerRuntime); 4] = [
        |rt| rt.set_status(WorkerStatus::Draining),
        |rt| assert!(rt.set_overloaded(true)),
        |rt| assert!(rt.set_stall(Some(StallReason::Wedged))),
        |rt| assert_eq!(rt.extend_transport_cooldown(), (true, true)),
    ];
    for (place, store) in facts.into_iter().enumerate() {
        let worker = ready("grpc://engine:1");
        let rt = runtime(&worker);
        store(&rt);
        assert_eq!(rt.published_state(), AVAILABLE_CODE, "fact {place}");
        assert!(!worker.is_healthy_and_eligible(), "fact {place}");
    }
}

#[tokio::test(start_paused = true)]
async fn a_failure_through_a_replaced_handle_of_the_same_engine_counts() {
    let old = ready("grpc://engine:1");
    let new = ready("grpc://engine:1");
    assert!(new.inherit_shared_state_from(old.as_ref()));
    old.abort_background_tasks();
    fail(&old);
    assert_eq!(reads(&new), [false; 3]);
    pass(COOLDOWN).await;
    assert_eq!(reads(&new), [true; 3]);
}

#[tokio::test(start_paused = true)]
async fn a_failure_on_a_connection_the_replacement_did_not_take_over_does_not_count() {
    let old = ready("grpc://engine:1");
    let builder = BasicWorkerBuilder::new("grpc://engine:1")
        .connection_mode(ConnectionMode::Grpc)
        .runtime_type(RuntimeType::Sglang)
        .health_config(no_health_check());
    let rekeyed: Arc<dyn Worker> = Arc::new(builder.api_key("another key").build());
    assert!(rekeyed.inherit_shared_state_from(old.as_ref()));
    old.abort_background_tasks();
    fail(&old);
    assert_eq!(reads(&rekeyed), [true; 3]);
    fail(&rekeyed);
    assert_eq!(reads(&rekeyed), [false; 3]);
}

#[tokio::test(start_paused = true)]
async fn only_the_rank_whose_request_failed_leaves() {
    let ranks = [0, 1].map(|rank| -> Arc<dyn Worker> {
        let worker = BasicWorkerBuilder::new("grpc://engine:1")
            .dp_config(rank, 2)
            .connection_mode(ConnectionMode::Grpc)
            .health_config(no_health_check())
            .build();
        worker.set_status(WorkerStatus::Ready);
        Arc::new(worker)
    });
    assert_eq!(ranks.each_ref().map(|w| w.dp_rank()), [Some(0), Some(1)]);
    assert_eq!(ranks[0].base_url(), ranks[1].base_url(), "one engine");
    fail(&ranks[0]);
    assert_eq!(reads(&ranks[0]), [false; 3]);
    assert_eq!(reads(&ranks[1]), [true; 3]);
}

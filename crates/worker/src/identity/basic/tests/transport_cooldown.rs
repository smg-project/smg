use std::{
    future::Future,
    pin::pin,
    sync::{mpsc, Arc},
    task::{Context, Waker},
    time::{Duration, Instant},
};

use parking_lot::Mutex;
use tokio::time::advance;

use super::*;
use crate::{
    health::{
        circuit_breaker::{CircuitBreakerConfig, CircuitState},
        liveness::{on_request_transport_failure, sweep},
    },
    runtime::{
        PoolRoutingSummary, PublishedRouting, WorkerReadinessObserver, WorkerRuntime,
        AVAILABLE_CODE, SUMMARY_HOOK,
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

#[tokio::test(start_paused = true)]
async fn a_failed_transport_takes_the_worker_out_and_every_read_brings_it_back() {
    for (name, read) in EACH {
        let worker = ready("grpc://engine:1");
        let rt = runtime(&worker);
        let summary = PoolRoutingSummary::from_workers(std::slice::from_ref(&worker))
            .expect("a pool of basic workers");
        assert!(read(worker.as_ref()), "{name}");

        fail(&worker);
        assert_eq!(reads(&worker), [false; 3], "{name}");
        assert_eq!(worker.status(), WorkerStatus::Ready, "{name}");
        assert_eq!(worker.stall_reason(), None, "{name}");
        assert_eq!(rt.published_routing(), PublishedRouting::Other, "{name}");
        let snapshot = summary.try_snapshot().expect("no writer in flight");
        assert_eq!(
            snapshot.has_available(),
            None,
            "{name}: asks for a live check"
        );

        advance(COOLDOWN - MOMENT).await;
        assert!(!read(worker.as_ref()), "{name}: a moment before the end");
        advance(MOMENT).await;
        assert!(read(worker.as_ref()), "{name}: at the end");
        assert_eq!(rt.published_state(), AVAILABLE_CODE, "{name}");
        let snapshot = summary.try_snapshot().expect("no writer in flight");
        assert_eq!(snapshot.has_available(), Some(true), "{name}");
    }
}

#[tokio::test(start_paused = true)]
async fn a_later_failure_moves_the_end_also_past_an_end_nobody_read() {
    let worker = ready("grpc://engine:1");
    fail(&worker);
    advance(Duration::from_secs(1)).await;
    fail(&worker);
    advance(COOLDOWN - MOMENT).await;
    assert_eq!(reads(&worker), [false; 3]);
    advance(MOMENT).await;
    fail(&worker);
    assert_eq!(reads(&worker), [false; 3]);
    advance(COOLDOWN).await;
    assert_eq!(reads(&worker), [true; 3]);
}

struct Unhook;

impl Drop for Unhook {
    fn drop(&mut self) {
        SUMMARY_HOOK.set(None);
    }
}

#[tokio::test(start_paused = true)]
async fn a_failure_ahead_of_the_end_of_another_veto_is_seen_by_the_same_read() {
    std::thread_local! {
        static FAILING: std::cell::RefCell<Option<Arc<dyn Worker>>> =
            const { std::cell::RefCell::new(None) };
    }
    const BEFORE_BREAKER_MOVE: u8 = 16;
    let each: [(&str, bool, Read); 3] = [
        ("is_available", false, |w| w.is_available()),
        ("routing_state", false, |w| w.routing_state().eligible()),
        ("overload lifted", true, |w| {
            w.routing_state().eligible_ignoring_overload()
        }),
    ];
    let mut admitted = Vec::new();
    for (name, overloaded, read) in each {
        let worker: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new("grpc://engine:1")
                .connection_mode(ConnectionMode::Grpc)
                .health_config(no_health_check())
                .circuit_breaker_config(CircuitBreakerConfig {
                    failure_threshold: 1,
                    timeout_duration: Duration::ZERO,
                    ..CircuitBreakerConfig::default()
                })
                .build(),
        );
        worker.set_status(WorkerStatus::Ready);
        worker.set_overloaded(overloaded);
        worker.record_circuit_breaker_outcome(false);

        // The breaker's time has run out. The read that ends it meets a failure ahead of that end.
        FAILING.set(Some(Arc::clone(&worker)));
        let _unhook = Unhook;
        SUMMARY_HOOK.set(Some(|point| {
            if point == BEFORE_BREAKER_MOVE {
                if let Some(worker) = FAILING.take() {
                    fail(&worker);
                }
            }
        }));
        if read(worker.as_ref()) {
            admitted.push(name);
        }
        assert!(FAILING.take().is_none(), "{name}: the failure raced");
        advance(COOLDOWN).await;
        assert!(read(worker.as_ref()), "{name}");
    }
    assert!(admitted.is_empty(), "{admitted:?}");
}

std::thread_local! {
    static MEANWHILE: std::cell::RefCell<Option<Box<dyn FnOnce()>>> =
        const { std::cell::RefCell::new(None) };
}

/// Lets `change` happen in the middle of the next read: behind its status, ahead of its stall. It
/// lets `skipped` such places go by first.
fn meanwhile(skipped: usize, change: impl FnOnce() + 'static) -> Unhook {
    std::thread_local! {
        static SKIP: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    }
    const BEFORE_STALL_READ: u8 = 18;
    SKIP.set(skipped);
    MEANWHILE.set(Some(Box::new(change)));
    SUMMARY_HOOK.set(Some(|point| {
        if point == BEFORE_STALL_READ {
            if let Some(left) = SKIP.get().checked_sub(1) {
                SKIP.set(left);
                return;
            }
            if let Some(change) = MEANWHILE.take() {
                change();
            }
        }
    }));
    Unhook
}

/// Whether `read` lets a worker in that starts to drain under a cooldown, in a read that outlasts
/// the cooldown. The worker is out from the start: by that cooldown, or by a wedge that ends under
/// one that `begins` in the read.
fn outlasted(read: Read, skipped: usize, begins: bool, published: bool) -> bool {
    let worker = ready("grpc://engine:1");
    if begins {
        worker.set_stall(Some(StallReason::Wedged));
    } else {
        fail(&worker);
    }
    let other = Arc::clone(&worker);
    let _unhook = meanwhile(skipped, move || {
        if begins {
            fail(&other);
            other.set_stall(None);
        }
        other.set_status(WorkerStatus::Draining);
        let passed = pin!(advance(COOLDOWN));
        let _ = passed.poll(&mut Context::from_waker(Waker::noop()));
        if published {
            assert!(!other.is_available(), "another reader publishes the end");
        }
    });
    let admitted = read(worker.as_ref());
    assert!(MEANWHILE.take().is_none(), "the read was raced");
    assert!(!runtime(&worker).in_transport_cooldown(), "it is over");
    assert_eq!(reads(&worker), [false; 3], "the worker drains");
    admitted
}

#[tokio::test(start_paused = true)]
async fn a_worker_that_drains_under_a_cooldown_stays_out_of_a_read_that_outlasts_the_cooldown() {
    let mut admitted = Vec::new();
    for (begins, published) in [(false, false), (false, true), (true, false), (true, true)] {
        for (name, read) in EACH {
            if outlasted(read, 0, begins, published) {
                admitted.push((name, begins, published));
            }
        }
    }
    assert!(admitted.is_empty(), "{admitted:?}");

    // This one takes the facts twice under a published cooldown: the second time decides.
    let twice: Read = |w| w.is_healthy_and_eligible();
    assert!(!outlasted(twice, 1, false, false));
    assert!(!outlasted(twice, 1, false, true));
}

#[tokio::test(start_paused = true)]
async fn an_overload_that_ends_under_a_cooldown_lets_no_read_in() {
    let worker = ready("grpc://engine:1");
    worker.set_overloaded(true);
    let other = Arc::clone(&worker);
    let _unhook = meanwhile(0, move || {
        fail(&other);
        other.set_overloaded(false);
    });
    let state = worker.routing_state();
    assert!(MEANWHILE.take().is_none(), "the read was raced");
    assert!(!state.overloaded && state.stalled, "{state:?}");
}

#[tokio::test(start_paused = true)]
async fn a_failure_during_the_publish_of_an_expiry_keeps_the_worker_out() {
    std::thread_local! {
        static FAILING: std::cell::RefCell<Option<Arc<WorkerRuntime>>> =
            const { std::cell::RefCell::new(None) };
    }
    const AFTER_STATE_STORE: u8 = 9;

    let builder = BasicWorkerBuilder::new("grpc://engine:1").connection_mode(ConnectionMode::Grpc);
    let worker = Arc::new(builder.build());
    worker.set_status(WorkerStatus::Ready);
    let handle = Arc::clone(&worker) as Arc<dyn Worker>;
    let _summary = PoolRoutingSummary::from_workers(std::slice::from_ref(&handle));
    fail(&handle);
    advance(COOLDOWN).await;

    // The failure stores its end behind the reader's look at the facts, and publishes last.
    FAILING.set(Some(runtime(&handle)));
    let _unhook = Unhook;
    SUMMARY_HOOK.set(Some(|point| {
        if point == AFTER_STATE_STORE {
            if let Some(rt) = FAILING.take() {
                assert!(rt.extend_transport_cooldown());
            }
        }
    }));
    handle.is_available();
    assert!(FAILING.take().is_none(), "the expiry published");
    worker.publish_state();
    assert_eq!(reads(&handle), [false; 3]);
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
    advance(COOLDOWN).await;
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
    advance(COOLDOWN).await;
    assert_eq!(reads(&same), [true; 3]);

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

#[test]
fn a_failure_that_races_another_engines_replacement_leaves_it_in() {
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
    thread::spawn(move || {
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
    let facts: [fn(&WorkerRuntime); 3] = [
        |rt| rt.set_status(WorkerStatus::Draining),
        |rt| assert!(rt.set_overloaded(true)),
        |rt| assert!(rt.set_stall(Some(StallReason::Wedged))),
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
    advance(COOLDOWN).await;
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

#[derive(Debug)]
struct Seen(Arc<dyn Worker>, Mutex<Vec<bool>>);

impl WorkerReadinessObserver for Seen {
    fn on_readiness_changed(&self) {
        let ready = self.0.routing_state().eligible_ignoring_overload();
        self.1.lock().push(ready);
    }
}

#[tokio::test(start_paused = true)]
async fn the_sweep_ends_a_cooldown_nobody_reads_and_vetoes_a_dead_worker_first() {
    let idle = ready("grpc://idle:1");
    let busy = ready("grpc://busy:1");
    busy.set_overloaded(true);
    let dead = ready("grpc://dead:1");
    let seen =
        [&idle, &busy, &dead].map(|worker| Arc::new(Seen(Arc::clone(worker), Mutex::default())));
    let _guards = seen.each_ref().map(|seen| {
        let observer = Arc::clone(seen) as Arc<dyn WorkerReadinessObserver>;
        runtime(&seen.0).register_readiness_observer(observer)
    });
    let told = || {
        seen.each_ref()
            .map(|seen| std::mem::take(&mut *seen.1.lock()))
    };

    runtime(&dead).note_transport_failure();
    [&idle, &busy, &dead].into_iter().for_each(fail);
    assert_eq!(told(), [vec![false], vec![false], vec![false]]);

    // A sweep that runs late meets the stall threshold and the end of the cooldown at once.
    advance(COOLDOWN).await;
    [&idle, &busy, &dead].into_iter().for_each(sweep);
    assert_eq!(told(), [vec![true], vec![true], vec![]]);
    assert_eq!(runtime(&idle).published_state(), AVAILABLE_CODE);
    assert_eq!(
        runtime(&busy).published_routing(),
        PublishedRouting::Overloaded
    );
    assert_eq!(dead.stall_reason(), Some(StallReason::Unreachable));
}

use std::{
    cell::RefCell,
    panic::{catch_unwind, AssertUnwindSafe},
    sync::{
        atomic::{AtomicBool, Ordering},
        mpsc, Arc,
    },
    time::{Duration, Instant},
};

use parking_lot::Mutex;
use tokio::{runtime::Handle, task::yield_now, time::advance};

use super::*;
use crate::{
    health::{
        circuit_breaker::{CircuitBreakerConfig, CircuitState},
        liveness::{
            needs_recovery, now_ms, on_contact, on_contact_failed, on_probe_passed,
            on_request_transport_failure, on_token_progress_at, sweep, COOLDOWN_MS,
        },
    },
    model_card::ModelCard,
    runtime::{
        PoolRoutingSummary, PublishedRouting, WorkerReadinessObserver, WorkerRuntime,
        AVAILABLE_CODE, SUMMARY_HOOK,
    },
    test_support::{no_health_check, BasicWorkerBuilder, WorkerRegistry},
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

fn replaced(old: &Arc<dyn Worker>, new: Arc<dyn Worker>) -> Arc<dyn Worker> {
    assert!(new.inherit_shared_state_from(old.as_ref()));
    old.abort_background_tasks();
    new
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

fn shares_slot(a: &Arc<dyn Worker>, b: &Arc<dyn Worker>) -> bool {
    let a = a.as_any().downcast_ref::<BasicWorker>().expect("basic");
    let b = b.as_any().downcast_ref::<BasicWorker>().expect("basic");
    a.engine_connection
        .slot_ptr_eq(&b.engine_connection.slot_weak())
}

#[tokio::test(start_paused = true)]
async fn one_timer_serves_many_failures_also_across_a_replacement() {
    let timers = || Handle::current().metrics().num_alive_tasks();
    let old = ready("grpc://engine:1");
    for _ in 0..50 {
        fail(&old);
        advance(MOMENT).await;
    }
    let same = replaced(&old, ready("grpc://engine:1"));
    fail(&same);
    assert_eq!(timers(), 1);
    let new = replaced(&same, built("grpc://engine:1", RuntimeType::Vllm, 3));
    assert_eq!(reads(&new), [false; 3]);
    pass(COOLDOWN / 2).await;
    fail(&new);
    assert_eq!(timers(), 1, "one timer serves the replacement too");
    pass(COOLDOWN - MOMENT).await;
    assert_eq!(timers(), 1);
    assert_eq!(reads(&new), [false; 3], "from its own failure on");
    pass(MOMENT).await;
    assert_eq!(reads(&new), [true; 3]);
    assert_eq!(timers(), 0);
}

/// Nothing reads the workers here: a routing read would publish the end that the timer left out.
#[tokio::test(start_paused = true)]
async fn the_end_of_a_cooldown_shows_whoever_replaced_its_worker() {
    const URL: &str = "grpc://worker:8000";
    const OUT: &str = "excluded/unreachable";
    const IN: &str = "available/none";
    let rekeyed = BasicWorkerBuilder::new(URL)
        .connection_mode(ConnectionMode::Grpc)
        .runtime_type(RuntimeType::Sglang)
        .health_config(no_health_check())
        .api_key("another key")
        .build();
    assert!(rekeyed.key_check.result().is_ok(), "a valid gRPC key");
    rekeyed.set_status(WorkerStatus::Ready);
    for (name, new, takes_over) in [
        ("the same", ready(URL), true),
        ("another breaker", built(URL, RuntimeType::Sglang, 5), true),
        ("another key", Arc::new(rekeyed) as Arc<dyn Worker>, false),
        ("another engine", built(URL, RuntimeType::Vllm, 3), false),
    ] {
        let recorder = PrometheusBuilder::new().build_recorder();
        let handle = recorder.handle();
        let _recorded = metrics::set_default_local_recorder(&recorder);
        let shown = || state_for(&handle.render(), URL);
        let old = ready(URL);
        fail(&old);
        assert_eq!(shown(), OUT, "{name}");
        // Advance before replacing so a replacement that restarted the deadline lands past 2.5 s.
        let before_replace = Duration::from_millis(600);
        let after_replace = Duration::from_millis(400);
        pass(before_replace).await;
        let new = replaced(&old, new);
        assert_eq!(shares_slot(&new, &old), takes_over, "{name}, slot");
        assert_eq!(shown(), OUT, "{name}, replaced");
        pass(after_replace).await;
        fail(&old);
        pass(COOLDOWN - before_replace - after_replace - MOMENT).await;
        assert_eq!(shown(), OUT, "{name}, a moment before the original end");
        pass(MOMENT).await;
        if takes_over {
            assert_eq!(shown(), OUT, "{name}, a late failure of the old one");
            pass(before_replace + after_replace - MOMENT).await;
            assert_eq!(shown(), OUT, "{name}, a moment before the extended end");
            pass(MOMENT).await;
            assert_eq!(shown(), IN, "{name}, at the end");
        } else {
            assert_eq!(shown(), IN, "{name}, at the original end");
        }
        fail(&new);
        assert_eq!(shown(), OUT, "{name}, its own failure");
        pass(COOLDOWN).await;
        assert_eq!(shown(), IN, "{name}, at the end of its own");
    }
}

#[tokio::test(start_paused = true)]
async fn a_replacement_keeps_the_failed_connection_out_through_the_index_swap() {
    const URL: &str = "grpc://worker:8000";
    for (name, engine, key) in [
        ("another key", RuntimeType::Sglang, Some("another key")),
        ("another engine", RuntimeType::Vllm, None),
    ] {
        let registry = Arc::new(WorkerRegistry::new());
        let build = |runtime, api_key: Option<&str>| {
            let mut b = BasicWorkerBuilder::new(URL)
                .connection_mode(ConnectionMode::Grpc)
                .runtime_type(runtime)
                .model(ModelCard::new("m"))
                .health_config(no_health_check());
            if let Some(key) = api_key {
                b = b.api_key(key);
            }
            let worker = b.build();
            assert!(worker.key_check.result().is_ok(), "{name}: valid key");
            worker.set_status(WorkerStatus::Ready);
            Arc::new(worker) as Arc<dyn Worker>
        };
        let old = build(RuntimeType::Sglang, None);
        let id = registry.register(Arc::clone(&old)).expect("registers");
        fail(&old);
        assert_eq!(reads(&old), [false; 3], "{name}");

        let new = build(engine, key);
        let (reached_rx, resume_tx) = registry.arm_before_model_deindex_pause();
        let (reg, id_move, new_move) = (Arc::clone(&registry), id.clone(), Arc::clone(&new));
        let swapping = thread::spawn(move || reg.replace(&id_move, new_move));
        reached_rx
            .recv_timeout(STUCK)
            .expect("replace pauses before model deindex");

        let indexed = registry.get_workers_filtered(Some("m"), None, None, None, false);
        assert_eq!(indexed.len(), 1, "{name}");
        assert!(Arc::ptr_eq(&indexed[0], &old), "{name}: old still indexed");
        assert_eq!(
            reads(&old),
            [false; 3],
            "{name}: failed connection must stay out"
        );
        assert_ne!(runtime(&old).published_state(), AVAILABLE_CODE, "{name}");

        resume_tx.send(()).expect("resume replace");
        assert!(swapping.join().expect("replace finishes"), "{name}");

        let indexed = registry.get_workers_filtered(Some("m"), None, None, None, false);
        assert_eq!(indexed.len(), 1, "{name}");
        assert!(Arc::ptr_eq(&indexed[0], &new), "{name}: new now indexed");
        assert!(!shares_slot(&new, &old), "{name}: new connection slot");
        assert_eq!(reads(&new), [false; 3], "{name}: finishes cooldown");
        let step = Duration::from_secs(1);
        pass(step).await;
        fail(&old);
        pass(COOLDOWN - step).await;
        assert_eq!(reads(&new), [true; 3], "{name}: timer ends it");
        assert_eq!(runtime(&new).published_state(), AVAILABLE_CODE, "{name}");
    }
}

struct OnReady<F: Fn() + Send + Sync>(F);

impl<F: Fn() + Send + Sync> fmt::Debug for OnReady<F> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("OnReady")
    }
}

impl<F: Fn() + Send + Sync> WorkerReadinessObserver for OnReady<F> {
    fn on_readiness_changed(&self) {
        (self.0)();
    }
}

#[tokio::test(start_paused = true)]
async fn a_panicking_readiness_observer_leaves_no_worker_stuck_in_cooldown() {
    let timers = || Handle::current().metrics().num_alive_tasks();

    // Unwinding on start must still leave the timer running so the cooldown ends.
    let worker = ready("grpc://panic-start:1");
    let guard = runtime(&worker).register_readiness_observer(Arc::new(OnReady(|| {
        panic!("observer failed on start");
    })));
    assert!(catch_unwind(AssertUnwindSafe(|| fail(&worker))).is_err());
    assert_eq!(reads(&worker), [false; 3]);
    assert_eq!(timers(), 1, "timer spawned before observer unwound");
    drop(guard);
    pass(COOLDOWN).await;
    assert_eq!(reads(&worker), [true; 3]);
    assert_eq!(timers(), 0);

    // Unwinding on expiry must not cut a fresh cooldown started from the observer.
    let worker = ready("grpc://panic-end:1");
    let armed = Arc::new(AtomicBool::new(false));
    let (seen, observed) = (Arc::clone(&armed), Arc::clone(&worker));
    let guard = runtime(&worker).register_readiness_observer(Arc::new(OnReady(move || {
        if seen.load(Ordering::Acquire) && observed.routing_state().eligible() {
            seen.store(false, Ordering::Release);
            fail(&observed);
            panic!("observer failed on expiry");
        }
    })));
    fail(&worker);
    armed.store(true, Ordering::Release);
    assert_eq!(timers(), 1);
    pass(COOLDOWN).await;
    yield_now().await;
    assert!(!armed.load(Ordering::Acquire), "expiry observer ran");
    assert_eq!(
        reads(&worker),
        [false; 3],
        "unwinding timer must not cut the second cooldown"
    );
    assert_eq!(timers(), 1);
    drop(guard);
    pass(COOLDOWN).await;
    assert_eq!(reads(&worker), [true; 3]);
    assert_eq!(timers(), 0);
}

#[tokio::test(start_paused = true)]
async fn the_timer_of_a_removed_worker_publishes_nothing_and_lets_go_of_it() {
    for (name, worker, has_guard) in [
        ("standalone", ready("grpc://engine:1"), false),
        (
            "with guard",
            replaced(&ready("grpc://engine:2"), ready("grpc://engine:2")),
            true,
        ),
    ] {
        let rt = runtime(&worker);
        assert_eq!(rt.liveness_guard.load().is_some(), has_guard, "{name}");
        fail(&worker);
        let before = rt.published_state();
        worker.abort_background_tasks();
        let removed = Arc::downgrade(&worker);
        drop(worker);
        pass(COOLDOWN).await;
        assert_eq!(
            rt.stall_reason(),
            None,
            "{name}: fact cleared unconditionally"
        );
        assert_eq!(rt.published_state(), before, "{name}");
        assert!(removed.upgrade().is_none(), "{name}");
    }
}

#[tokio::test(start_paused = true)]
async fn a_same_engine_replacement_waits_for_the_timer_and_cannot_strand_the_cooldown() {
    const URL: &str = "grpc://same-engine-race:8000";
    let rekeyed = BasicWorkerBuilder::new(URL)
        .connection_mode(ConnectionMode::Grpc)
        .runtime_type(RuntimeType::Sglang)
        .health_config(no_health_check())
        .api_key("another key")
        .build();
    assert!(rekeyed.key_check.result().is_ok());
    rekeyed.set_status(WorkerStatus::Ready);
    for (name, new) in [
        ("same connection", ready(URL)),
        ("another key", Arc::new(rekeyed) as Arc<dyn Worker>),
    ] {
        let recorder = PrometheusBuilder::new().build_recorder();
        let handle = recorder.handle();
        let _recorded = metrics::set_default_local_recorder(&recorder);
        // Install a liveness guard on `old` as a registered worker has.
        let old = replaced(&ready(URL), ready(URL));
        let rt = runtime(&old);
        let old_guard = rt.liveness_guard.load_full().expect("old guard installed");
        fail(&old);
        yield_now().await;
        let (done_tx, done_rx) = mpsc::channel();
        let (hooked_tx, hooked_rx) = mpsc::channel();
        let (before, after) = (Arc::clone(&old), Arc::clone(&new));
        let (rt_hook, old_guard_hook) = (Arc::clone(&rt), Arc::clone(&old_guard));
        // Arm after `fail` so replacement launches inside the real `CooldownTimer::end`.
        LIVENESS_GUARD_HOOK.set(Some(Box::new(move || {
            thread::spawn(move || {
                assert!(after.inherit_shared_state_from(before.as_ref()));
                before.abort_background_tasks();
                done_tx.send(())
            });
            let began = Instant::now();
            while rt_hook
                .liveness_guard
                .load_full()
                .is_some_and(|g| Arc::ptr_eq(&g, &old_guard_hook))
            {
                assert!(began.elapsed() < STUCK, "{name}: new guard not stored");
                thread::yield_now();
            }
            let waited = done_rx.recv_timeout(Duration::from_millis(50)).is_err();
            let retired_early = old_guard_hook.retired.load(Ordering::Acquire);
            let published_early = rt_hook.published_state() == AVAILABLE_CODE;
            let _ = hooked_tx.send((waited, retired_early, published_early, done_rx));
        })));
        pass(COOLDOWN).await;
        assert!(
            LIVENESS_GUARD_HOOK.take().is_none(),
            "{name}: timer did not run the expiry hook"
        );
        let (waited, retired_early, published_early, done_rx) =
            hooked_rx.recv_timeout(STUCK).expect("expiry hook reported");
        assert!(
            waited,
            "{name}: replacement did not wait on the timer's liveness_lock"
        );
        assert!(
            !retired_early,
            "{name}: old guard retired while the timer held liveness_lock"
        );
        assert!(
            !published_early,
            "{name}: replacement published before acquiring liveness_lock"
        );
        assert_eq!(done_rx.recv_timeout(STUCK), Ok(()), "{name}");
        assert_eq!(reads(&new), [true; 3], "{name}");
        assert_eq!(rt.published_state(), AVAILABLE_CODE, "{name}");
        assert_eq!(state_for(&handle.render(), URL), "available/none", "{name}");
    }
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
    fail(&worker);
    assert!(
        !needs_recovery(&worker),
        "no load poll for a cooldown alone"
    );
    pass(COOLDOWN).await;
    let each: [Change; 4] = [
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

type Change = fn(&Arc<dyn Worker>);

/// Runs `read` with `change` in its middle: as it passes `point`, after `skipped` such passes. `None`
/// when it passes there less often. A publish holds a lock that the change takes, so none counts.
fn raced(
    worker: &Arc<dyn Worker>,
    (point, skipped): (u8, usize),
    change: Change,
    read: Read,
) -> Option<bool> {
    type Due = (Arc<dyn Worker>, u8, usize, Change);
    std::thread_local! {
        static DUE: RefCell<Option<Due>> = const { RefCell::new(None) };
    }
    fn step(at: u8) {
        let due = DUE.with_borrow_mut(|due| {
            let (worker, point, skipped, _) = due.as_mut()?;
            if *point != at || runtime(worker).publishing() {
                return None;
            }
            if *skipped > 0 {
                *skipped -= 1;
                return None;
            }
            due.take()
        });
        if let Some((worker, _, _, change)) = due {
            change(&worker);
        }
    }
    DUE.set(Some((Arc::clone(worker), point, skipped, change)));
    SUMMARY_HOOK.set(Some(step));
    let admitted = read(worker.as_ref());
    SUMMARY_HOOK.set(None);
    DUE.take().is_none().then_some(admitted)
}

/// Each worker here is out at every moment of the read, for a reason that changes in its middle.
#[tokio::test]
async fn no_read_lets_in_a_worker_that_a_cooldown_and_another_veto_kept_out_throughout() {
    const FACTS_READ: u8 = 18;
    const BREAKER_DUE: u8 = 16;
    let lifted: Read = |w| w.routing_state().eligible_ignoring_overload();
    // Its name, what keeps it out before, where it changes, how, and the read that does not ask.
    let orders: [(&str, Change, u8, Change, &str); 6] = [
        (
            "cooling, then draining",
            fail,
            FACTS_READ,
            |w| {
                w.set_status(WorkerStatus::Draining);
                end(w);
            },
            "",
        ),
        (
            "cooling, then not ready",
            fail,
            FACTS_READ,
            |w| {
                w.set_status(WorkerStatus::NotReady);
                end(w);
            },
            "",
        ),
        (
            "cooling, then overloaded",
            fail,
            FACTS_READ,
            |w| {
                assert!(w.set_overloaded(true));
                end(w);
            },
            "overload lifted",
        ),
        (
            "wedged, then cooling",
            |w| assert!(w.set_stall(Some(StallReason::Wedged))),
            FACTS_READ,
            |w| {
                fail(w);
                w.set_stall(None);
            },
            "",
        ),
        (
            "overloaded, then cooling",
            |w| assert!(w.set_overloaded(true)),
            FACTS_READ,
            |w| {
                fail(w);
                assert!(w.set_overloaded(false));
            },
            "overload lifted",
        ),
        (
            "its breaker due for a trial, then cooling",
            |w| w.record_circuit_breaker_outcome(false),
            BREAKER_DUE,
            fail,
            "is_healthy_and_eligible",
        ),
    ];
    let mut let_in = Vec::new();
    for (order, out, point, change, not_for) in orders {
        for (name, read) in EACH.into_iter().chain([("overload lifted", lifted)]) {
            for skipped in (0..).take_while(|_| name != not_for) {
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
                out(&worker);
                let Some(admitted) = raced(&worker, (point, skipped), change, read) else {
                    assert!(skipped > 0, "{order}: {name} was not raced");
                    break;
                };
                if admitted {
                    let_in.push((order, name, skipped));
                }
            }
        }
    }
    assert!(let_in.is_empty(), "let in: {let_in:#?}");
}

/// The timer holds the lock from its look at the time to its publish.
#[tokio::test(start_paused = true)]
async fn a_failure_that_meets_the_end_of_a_cooldown_waits_and_starts_another() {
    let timers = || Handle::current().metrics().num_alive_tasks();
    let worker = ready("grpc://engine:1");
    let rt = runtime(&worker);
    // Seed the cooldown without a task so only the second failure's fresh timer can end it.
    assert!(rt.extend_transport_cooldown_until(now_ms() + COOLDOWN_MS));
    assert_eq!(timers(), 0);
    let (started_tx, started_rx) = mpsc::channel();
    let (failed, failure) = mpsc::channel();
    let (tokio, other) = (Handle::current(), Arc::clone(&worker));
    let timer = rt.liveness_lock();
    thread::spawn(move || {
        let _entered = tokio.enter();
        let _ = started_tx.send(());
        fail(&other);
        failed.send(())
    });
    assert_eq!(started_rx.recv_timeout(STUCK), Ok(()));
    let early = failure.recv_timeout(Duration::from_millis(50));
    assert!(early.is_err(), "it did not wait");
    end(&worker);
    drop(timer);
    assert_eq!(failure.recv_timeout(STUCK), Ok(()));
    assert_eq!(timers(), 1, "the second failure started a fresh timer");
    assert_eq!(reads(&worker), [false; 3]);
    pass(COOLDOWN).await;
    assert_eq!(reads(&worker), [true; 3]);
    assert_eq!(timers(), 0);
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
    let late = ready("grpc://wedged-late:1");
    fail(&late);
    late.set_stall(Some(StallReason::Wedged));

    let before = all.map(|worker| runtime(worker).published_state());
    all.into_iter().for_each(fail);
    let unreachable = Some(StallReason::Unreachable);
    assert!(all
        .iter()
        .all(|worker| worker.stall_reason() == unreachable));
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
    assert_eq!(late.stall_reason(), Some(StallReason::Wedged));
    assert_eq!(
        runtime(&late).published_state(),
        runtime(&wedged).published_state()
    );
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
async fn a_replacement_finishes_a_running_cooldown_and_ignores_late_failures() {
    let url = "grpc://engine:1";
    let old = ready(url);
    fail(&old);
    let same = replaced(&old, ready(url));
    assert_eq!(reads(&same), [false; 3]);
    pass(COOLDOWN).await;
    assert_eq!(reads(&same), [true; 3], "through the retired handle");

    fail(&same);
    let other = replaced(&same, built(url, RuntimeType::Vllm, 3));
    assert_eq!(reads(&other), [false; 3], "finishes the running cooldown");
    let step = Duration::from_secs(1);
    pass(step).await;
    fail(&same);
    pass(COOLDOWN - step).await;
    assert_eq!(
        reads(&other),
        [true; 3],
        "a late failure of the engine before it did not extend"
    );
    fail(&same);
    assert_eq!(
        reads(&other),
        [true; 3],
        "a late failure of the engine before it does not start one"
    );
    fail(&other);
    assert_eq!(reads(&other), [false; 3]);
}

#[tokio::test(start_paused = true)]
async fn a_failure_that_races_another_engines_replacement_still_ends_on_time() {
    let old = ready("grpc://engine:1");
    let new = built("grpc://engine:1", RuntimeType::Vllm, 3);
    let (replaced, replacement) = mpsc::channel();
    let (failed, failure) = mpsc::channel();
    // Between the check that the failure is of the current engine and its cooldown, the
    // replacement puts itself in place and finishes without deadlocking.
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
    assert_eq!(reads(&new), [false; 3]);
    pass(COOLDOWN).await;
    assert_eq!(reads(&new), [true; 3]);
    assert_eq!(runtime(&new).published_state(), AVAILABLE_CODE);
}

#[test]
fn a_fact_not_yet_published_already_ends_a_workers_eligibility() {
    let facts: [fn(&WorkerRuntime); 4] = [
        |rt| rt.set_status(WorkerStatus::Draining),
        |rt| assert!(rt.set_overloaded(true)),
        |rt| assert!(rt.set_stall(Some(StallReason::Wedged))),
        |rt| {
            assert!(rt.extend_transport_cooldown_until(now_ms() + COOLDOWN_MS));
        },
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
    let new = replaced(&old, ready("grpc://engine:1"));
    fail(&old);
    assert_eq!(reads(&new), [false; 3]);
    pass(COOLDOWN).await;
    assert_eq!(reads(&new), [true; 3]);
}

#[tokio::test(start_paused = true)]
async fn a_failure_on_a_connection_the_replacement_did_not_take_over_does_not_count() {
    let old = ready("grpc://engine:1");
    let rekeyed = BasicWorkerBuilder::new("grpc://engine:1")
        .connection_mode(ConnectionMode::Grpc)
        .runtime_type(RuntimeType::Sglang)
        .health_config(no_health_check())
        .api_key("another key")
        .build();
    assert!(rekeyed.key_check.result().is_ok());
    let rekeyed = replaced(&old, Arc::new(rekeyed));
    assert!(!shares_slot(&rekeyed, &old));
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

#[tokio::test(start_paused = true)]
async fn a_late_failure_on_a_retired_http_transport_does_not_cool_the_replacement() {
    use crate::{
        connection::{
            client_factory::http_client_builder,
            http_client::{build_client, WorkerHttpClientCache, WorkerHttpClientSettings},
        },
        worker::HttpPoolConfig,
    };

    const URL: &str = "http://http-worker:8000";
    let http_worker = |http2: bool, key: Option<&str>, origin: Option<&str>, custom: bool| {
        let mut b = BasicWorkerBuilder::new(URL)
            .connection_mode(ConnectionMode::Http)
            .http2(http2)
            .health_config(no_health_check());
        if let Some(key) = key {
            b = b.api_key(key);
        }
        if let Some(origin) = origin {
            b = b.http_request_base_url(origin);
        }
        if custom {
            let client =
                build_client(http_client_builder, false, "HTTP test client").expect("client");
            b = b.http_client(Arc::new(client));
        }
        let w = b.build();
        w.set_status(WorkerStatus::Ready);
        Arc::new(w) as Arc<dyn Worker>
    };

    // Every transport-changing HTTP replacement gets a fresh slot and ignores late failures.
    for (name, old, new) in [
        (
            "http2 switched",
            http_worker(true, None, None, false),
            http_worker(false, None, None, false),
        ),
        (
            "origin changed",
            http_worker(false, None, Some("http://origin-a:8000"), false),
            http_worker(false, None, Some("http://origin-b:8000"), false),
        ),
        (
            "api key changed",
            http_worker(false, Some("old-key"), None, false),
            http_worker(false, Some("new-key"), None, false),
        ),
        (
            "custom client / TLS changed",
            http_worker(false, None, None, true),
            http_worker(false, None, None, true),
        ),
    ] {
        let new = replaced(&old, new);
        assert!(!shares_slot(&new, &old), "{name}: fresh slot");
        fail(&old);
        assert_eq!(reads(&new), [true; 3], "{name}: late failure ignored");

        // During a running cooldown on `new`, a late failure on `old` must not extend it.
        fail(&new);
        let step = Duration::from_secs(1);
        pass(step).await;
        fail(&old);
        pass(COOLDOWN - step - MOMENT).await;
        assert_eq!(reads(&new), [false; 3], "{name}: before original end");
        pass(MOMENT).await;
        assert_eq!(reads(&new), [true; 3], "{name}: not extended by old slot");
    }

    // Same-transport HTTP replacement and metadata-only PATCH adopt the slot.
    let old = http_worker(false, Some("k"), Some("http://origin:8000"), true);
    let patched = BasicWorkerBuilder::carrying(&old)
        .label("role", "updated")
        .build();
    patched.set_status(WorkerStatus::Ready);
    let patched = replaced(&old, Arc::new(patched) as Arc<dyn Worker>);
    assert!(shares_slot(&patched, &old), "metadata PATCH adopts slot");
    fail(&old);
    assert_eq!(reads(&patched), [false; 3]);
    pass(COOLDOWN).await;
    assert_eq!(reads(&patched), [true; 3]);

    // Same-spec deferred HTTP replacement also adopts the slot, even after `old` materialized.
    let old = http_worker(false, None, None, false);
    let _ = old.http_client();
    let same = replaced(&old, http_worker(false, None, None, false));
    assert!(shares_slot(&same, &old), "same spec adopts slot");
    fail(&old);
    assert_eq!(reads(&same), [false; 3]);
    pass(COOLDOWN).await;
    assert_eq!(reads(&same), [true; 3]);

    // InferencePool policy guards: metadata-only rebuild (`carrying`) preserves a live guard and
    // initialized client and adopts the slot so an in-flight failure cools the rebuilt worker;
    // rotated or distinct guards get a fresh slot.
    use std::collections::{HashMap, HashSet};

    use crate::{
        connection::backend_tls::{
            BackendTlsPolicyConfig, PoolBackendTlsRegistry, PoolTlsPolicyGuard,
        },
        inference_pool::InferencePoolKey,
    };
    let reg_a = Arc::new(PoolBackendTlsRegistry::new());
    let reg_b = Arc::new(PoolBackendTlsRegistry::new());
    let pool_a = InferencePoolKey::new("ml", "pool-a").expect("pool a");
    let pool_b = InferencePoolKey::new("ml", "pool-b").expect("pool b");
    let policy_a = Arc::new(BackendTlsPolicyConfig {
        ca_certificates: Vec::new(),
        use_well_known_roots: true,
        sni_hostname: Some("pool-a.internal".to_owned()),
        subject_alt_names: Vec::new(),
        client_identity: None,
    });
    let digest_a = policy_a.digest();
    let digest_b = [2u8; 32];
    reg_a.replace_snapshot(
        HashMap::from([(pool_a.clone(), policy_a)]),
        HashSet::from([pool_b.clone()]),
    );

    let ready_client = Arc::new(
        build_client(http_client_builder, false, "HTTP test client").expect("ready client"),
    );
    let guarded = |guard: Option<PoolTlsPolicyGuard>, client: Option<Arc<reqwest::Client>>| {
        let mut b = BasicWorkerBuilder::new(URL)
            .connection_mode(ConnectionMode::Http)
            .health_config(no_health_check());
        if let Some(c) = client {
            b = b.http_client(c);
        }
        if let Some(g) = guard {
            b = b.http_client_policy_guard(g);
        }
        let w = b.build();
        w.set_status(WorkerStatus::Ready);
        Arc::new(w) as Arc<dyn Worker>
    };
    let ip_old = guarded(
        Some(PoolTlsPolicyGuard::new(
            Arc::clone(&reg_a),
            pool_a.clone(),
            digest_a,
        )),
        Some(Arc::clone(&ready_client)),
    );
    assert!(
        ip_old
            .as_any()
            .downcast_ref::<BasicWorker>()
            .expect("basic")
            .http_client_policy_guard()
            .expect("guard")
            .is_current(),
        "seeded policy guard must be current"
    );
    let ip_patched = BasicWorkerBuilder::carrying(&ip_old)
        .label("refresh", "1")
        .build();
    ip_patched.set_status(WorkerStatus::Ready);
    assert!(ip_patched
        .http_client_policy_guard()
        .expect("carried guard")
        .is_current());
    let ip_patched = replaced(&ip_old, Arc::new(ip_patched) as Arc<dyn Worker>);
    assert!(
        Arc::ptr_eq(&ip_old.http_client(), &ip_patched.http_client()),
        "carrying must preserve the initialized InferencePool client"
    );
    assert!(
        shares_slot(&ip_patched, &ip_old),
        "InferencePool metadata PATCH adopts slot"
    );
    fail(&ip_old);
    assert_eq!(
        reads(&ip_patched),
        [false; 3],
        "in-flight failure cools metadata-rebuilt InferencePool worker"
    );
    pass(COOLDOWN).await;
    assert_eq!(reads(&ip_patched), [true; 3]);

    // Plaintext InferencePool HTTP worker: registration gives a cache-backed slot and plaintext
    // guard, so `carrying` re-wraps the slot in a new `Arc` and adoption exercises the `Cached`
    // arm of `LazyHttpClient::same_transport`.
    let clients = WorkerHttpClientCache::new(WorkerHttpClientSettings {
        client_identity: None,
        ca_certificates: Vec::new(),
        upstream_http2: false,
        request_timeout_secs: 5,
        pool_idle_timeout_secs: 30,
    });
    let cached_slot = Arc::new(
        clients
            .slot(&HttpPoolConfig::default(), false)
            .expect("cached slot"),
    );
    let plain_old_basic = BasicWorkerBuilder::new(URL)
        .connection_mode(ConnectionMode::Http)
        .health_config(no_health_check())
        .http_client_slot(cached_slot)
        .http_client_policy_guard(PoolTlsPolicyGuard::plaintext(
            Arc::clone(&reg_a),
            pool_b.clone(),
        ))
        .build();
    plain_old_basic.set_status(WorkerStatus::Ready);
    assert!(plain_old_basic
        .http_client_policy_guard()
        .expect("plaintext guard")
        .is_current());
    let plain_old: Arc<dyn Worker> = Arc::new(plain_old_basic);
    let plain_patched_basic = BasicWorkerBuilder::carrying(&plain_old)
        .label("refresh", "1")
        .build();
    plain_patched_basic.set_status(WorkerStatus::Ready);
    assert!(plain_patched_basic
        .http_client_policy_guard()
        .expect("carried plaintext guard")
        .is_current());
    let plain_old_slot = Arc::clone(
        &plain_old
            .as_any()
            .downcast_ref::<BasicWorker>()
            .expect("basic")
            .http_client,
    );
    assert!(
        !Arc::ptr_eq(&plain_old_slot, &plain_patched_basic.http_client),
        "build re-wraps the carried cached slot so same_transport's Cached arm decides"
    );
    let plain_patched = replaced(&plain_old, Arc::new(plain_patched_basic) as Arc<dyn Worker>);
    assert!(Arc::ptr_eq(
        &plain_old.http_client(),
        &plain_patched.http_client()
    ));
    assert!(
        shares_slot(&plain_patched, &plain_old),
        "plaintext pool PATCH adopts the slot"
    );
    fail(&plain_old);
    assert_eq!(reads(&plain_patched), [false; 3]);
    pass(COOLDOWN).await;
    assert_eq!(reads(&plain_patched), [true; 3]);

    for (name, next_guard) in [
        (
            "rotated digest",
            Some(PoolTlsPolicyGuard::new(
                Arc::clone(&reg_a),
                pool_a.clone(),
                digest_b,
            )),
        ),
        (
            "switched to plaintext",
            Some(PoolTlsPolicyGuard::plaintext(
                Arc::clone(&reg_a),
                pool_a.clone(),
            )),
        ),
        (
            "different pool",
            Some(PoolTlsPolicyGuard::new(
                Arc::clone(&reg_a),
                pool_b.clone(),
                digest_a,
            )),
        ),
        (
            "different registry",
            Some(PoolTlsPolicyGuard::new(
                Arc::clone(&reg_b),
                pool_a.clone(),
                digest_a,
            )),
        ),
        ("guard dropped", None),
    ] {
        let before = guarded(
            Some(PoolTlsPolicyGuard::new(
                Arc::clone(&reg_a),
                pool_a.clone(),
                digest_a,
            )),
            Some(Arc::clone(&ready_client)),
        );
        let after = replaced(
            &before,
            guarded(next_guard, Some(Arc::clone(&ready_client))),
        );
        assert!(!shares_slot(&after, &before), "{name}: fresh slot");
        fail(&before);
        assert_eq!(reads(&after), [true; 3], "{name}: late failure ignored");
    }
}

async fn wait_until_cooled(w: &Arc<dyn Worker>) {
    let wake = Arc::new(Notify::new());
    let n = wake.notified();
    tokio::pin!(n);
    n.as_mut().enable();
    let w2 = Arc::clone(&wake);
    let _obs = runtime(w).register_readiness_observer(Arc::new(OnReady(move || w2.notify_one())));
    time::timeout(Duration::from_secs(2), async {
        while w.is_available() {
            n.as_mut().await;
            n.set(wake.notified());
            n.as_mut().enable();
        }
    })
    .await
    .expect("sibling cooldown via worker manager");
}

#[tokio::test(start_paused = true)]
#[tracing_test::traced_test]
async fn a_dead_dp_engine_cools_matching_siblings_via_worker_manager_and_bounds_delay() {
    use crate::{
        connection::{
            backend_tls::{PoolBackendTlsRegistry, PoolTlsPolicyGuard},
            engine::EngineConnector,
        },
        health::{
            liveness::{cool_down_pending_siblings, on_request_endpoint_transport_failure},
            manager::{WorkerManager, WorkerManagerConfig},
        },
        inference_pool::InferencePoolKey,
        settings::UnhealthyRemovalScope,
        test_support::CountingConnector,
    };

    let registry = Arc::new(WorkerRegistry::new());
    let mut manager = WorkerManager::start(
        Arc::clone(&registry),
        WorkerManagerConfig {
            default_check_interval_secs: 600,
            remove_unhealthy: UnhealthyRemovalScope::Disabled,
        },
        None,
    );
    let make_rank = |url: &str,
                     rank: usize,
                     runtime: RuntimeType,
                     key: Option<&str>,
                     guard: Option<PoolTlsPolicyGuard>|
     -> Arc<dyn Worker> {
        let mut b = BasicWorkerBuilder::new(url)
            .dp_config(rank, 6)
            .connection_mode(ConnectionMode::Grpc)
            .runtime_type(runtime)
            .connect_signal_tx(registry.connect_signal_sender())
            .health_config(no_health_check());
        if let Some(k) = key {
            b = b.api_key(k);
        }
        if let Some(g) = guard {
            b = b.http_client_policy_guard(g);
        }
        let w = b.build();
        w.set_status(WorkerStatus::Ready);
        Arc::new(w)
    };

    // 1. Multi-rank fan-out via WorkerManager + unrelated engine at rank 1 (exercises base_url)
    //    + via warning log + synchronized cooldown expiry.
    let r0 = make_rank("grpc://engine:1", 0, RuntimeType::Sglang, Some("k1"), None);
    let r1 = make_rank("grpc://engine:1", 1, RuntimeType::Sglang, Some("k1"), None);
    let r2 = make_rank("grpc://engine:1", 2, RuntimeType::Sglang, Some("k1"), None);
    let other_engine = make_rank("grpc://other:1", 1, RuntimeType::Sglang, Some("k1"), None);
    for w in [&r0, &r1, &r2, &other_engine] {
        registry.register(Arc::clone(w)).expect("register");
    }
    on_request_endpoint_transport_failure(&r0, "connection lost");
    assert_eq!(reads(&r0), [false; 3], "failing rank cools synchronously");
    wait_until_cooled(&r1).await;
    wait_until_cooled(&r2).await;
    assert_eq!(reads(&r1), [false; 3]);
    assert_eq!(reads(&r2), [false; 3]);
    assert_eq!(reads(&other_engine), [true; 3]);
    assert!(logs_contain("via=\"grpc://engine:1@0\""));
    pass(COOLDOWN).await;
    assert_eq!(reads(&r0), [true; 3]);
    assert_eq!(reads(&r1), [true; 3]);
    assert_eq!(reads(&r2), [true; 3]);

    // 2. Keep-alive timeout (rank-local) followed by endpoint-wide failure on the SAME already-
    //    cooling rank must still wake WorkerManager and cool siblings.
    on_request_transport_failure(&r0, "keep-alive timeout");
    assert_eq!(reads(&r0), [false; 3]);
    yield_now().await;
    assert_eq!(reads(&r1), [true; 3], "keep-alive stays rank-local");
    on_request_endpoint_transport_failure(&r0, "connect failed");
    wait_until_cooled(&r1).await;
    wait_until_cooled(&r2).await;
    // A further failure on an already-cooling sibling extends without spawning duplicate timers.
    on_request_endpoint_transport_failure(&r1, "connect failed");
    yield_now().await;
    pass(COOLDOWN).await;
    assert_eq!(reads(&r0), [true; 3]);
    assert_eq!(reads(&r1), [true; 3]);
    assert_eq!(reads(&r2), [true; 3]);

    // 3. Two ranks failing at once cool the third rank cleanly with no duplicate timers.
    on_request_endpoint_transport_failure(&r0, "connection lost");
    on_request_endpoint_transport_failure(&r1, "connection lost");
    wait_until_cooled(&r2).await;
    pass(COOLDOWN).await;
    assert_eq!(reads(&r0), [true; 3]);
    assert_eq!(reads(&r1), [true; 3]);
    assert_eq!(reads(&r2), [true; 3]);

    // 4. Siblings with another runtime, key, policy guard, worker type, or TLS connector stay in.
    let reg_tls = Arc::new(PoolBackendTlsRegistry::new());
    let pool = InferencePoolKey::new("ml", "dp").expect("pool");
    let diff_runtime = make_rank("grpc://mix:1", 1, RuntimeType::Vllm, Some("k1"), None);
    let diff_key = make_rank("grpc://mix:1", 2, RuntimeType::Sglang, Some("k2"), None);
    let diff_guard = make_rank(
        "grpc://mix:1",
        3,
        RuntimeType::Sglang,
        Some("k1"),
        Some(PoolTlsPolicyGuard::plaintext(Arc::clone(&reg_tls), pool)),
    );
    let diff_type: Arc<dyn Worker> = {
        let w = BasicWorkerBuilder::new("grpc://mix:1")
            .dp_config(5, 6)
            .worker_type(WorkerType::Prefill)
            .connection_mode(ConnectionMode::Grpc)
            .runtime_type(RuntimeType::Sglang)
            .api_key("k1")
            .connect_signal_tx(registry.connect_signal_sender())
            .health_config(no_health_check())
            .build();
        w.set_status(WorkerStatus::Ready);
        Arc::new(w)
    };
    let m0 = make_rank("grpc://mix:1", 0, RuntimeType::Sglang, Some("k1"), None);
    let m_match = make_rank("grpc://mix:1", 4, RuntimeType::Sglang, Some("k1"), None);
    for w in [
        &m0,
        &m_match,
        &diff_runtime,
        &diff_key,
        &diff_guard,
        &diff_type,
    ] {
        registry.register(Arc::clone(w)).expect("register mix");
    }
    on_request_endpoint_transport_failure(&m0, "connection lost");
    wait_until_cooled(&m_match).await;
    assert_eq!(reads(&diff_runtime), [true; 3], "other runtime stays in");
    assert_eq!(reads(&diff_key), [true; 3], "other key stays in");
    assert_eq!(reads(&diff_guard), [true; 3], "other guard stays in");
    assert_eq!(reads(&diff_type), [true; 3], "other worker type stays in");
    pass(COOLDOWN).await;

    let tls_a: Arc<dyn EngineConnector> = Arc::new(CountingConnector::default().with_tls());
    let tls_b: Arc<dyn EngineConnector> = Arc::new(CountingConnector::default().with_tls());
    let make_tls = |rank: usize, conn: Option<Arc<dyn EngineConnector>>| -> Arc<dyn Worker> {
        let mut b = BasicWorkerBuilder::new("grpcs://tls-dp:1")
            .dp_config(rank, 4)
            .connection_mode(ConnectionMode::Grpc)
            .runtime_type(RuntimeType::Sglang)
            .connect_signal_tx(registry.connect_signal_sender())
            .health_config(no_health_check());
        if let Some(c) = conn {
            b = b.engine_connector(c);
        }
        let w = b.build();
        w.set_status(WorkerStatus::Ready);
        Arc::new(w)
    };
    let t0 = make_tls(0, Some(Arc::clone(&tls_a)));
    let t1_same = make_tls(1, Some(Arc::clone(&tls_a)));
    let t2_diff = make_tls(2, Some(tls_b));
    let t3_none = make_tls(3, None);
    for w in [&t0, &t1_same, &t2_diff, &t3_none] {
        registry.register(Arc::clone(w)).expect("register tls");
    }
    on_request_endpoint_transport_failure(&t0, "connection lost");
    wait_until_cooled(&t1_same).await;
    assert_eq!(reads(&t2_diff), [true; 3], "different TLS stays in");
    assert_eq!(reads(&t3_none), [true; 3], "TLS vs none stays in");
    pass(COOLDOWN).await;

    // 5. Late failure of a replaced rank cools nobody; sibling replaced after failure is not cooled.
    let r0_new = make_rank("grpc://engine:1", 0, RuntimeType::Sglang, Some("k2"), None);
    registry.register_or_replace(Arc::clone(&r0_new));
    on_request_endpoint_transport_failure(&r0, "connection lost");
    yield_now().await;
    assert_eq!(reads(&r0_new), [true; 3], "rekeyed r0 stays in");
    assert_eq!(reads(&r1), [true; 3], "stale r0 cools nobody");

    // Shut down manager, then test direct drain orders (rekeyed sibling, contacted sibling,
    // replaced origin, expired entry).
    manager.shutdown().await;
    let reg2 = Arc::new(WorkerRegistry::new());
    let mk = |url: &str, rank: usize, key: &str| -> Arc<dyn Worker> {
        let w = BasicWorkerBuilder::new(url)
            .dp_config(rank, 4)
            .connection_mode(ConnectionMode::Grpc)
            .runtime_type(RuntimeType::Sglang)
            .api_key(key)
            .health_config(no_health_check())
            .build();
        w.set_status(WorkerStatus::Ready);
        Arc::new(w)
    };
    let s0 = mk("grpc://ord:1", 0, "k1");
    let s1 = mk("grpc://ord:1", 1, "k1");
    let s2 = mk("grpc://ord:1", 2, "k1");
    let s3 = mk("grpc://ord:1", 3, "k1");
    for w in [&s0, &s1, &s2, &s3] {
        reg2.register(Arc::clone(w)).expect("reg ord");
    }
    on_request_endpoint_transport_failure(&s0, "connection lost");
    // Replace s1 with a rekeyed worker before drain; give s2 fresh contact after failure time.
    let s1_rekeyed = mk("grpc://ord:1", 1, "k2");
    reg2.register_or_replace(Arc::clone(&s1_rekeyed));
    advance(Duration::from_millis(5)).await;
    on_contact(&s2);
    cool_down_pending_siblings(&reg2, &s0);
    assert_eq!(reads(&s1_rekeyed), [true; 3], "replaced sibling stays in");
    assert_eq!(
        reads(&s2),
        [true; 3],
        "contacted-after-failure sibling stays in"
    );
    assert_eq!(reads(&s3), [false; 3], "unchanged matching sibling cools");
    pass(COOLDOWN).await;

    // Triggering rank replaced with different key before drain -> slot_ptr_eq fails, cools nobody.
    on_request_endpoint_transport_failure(&s0, "connection lost");
    let s0_rekeyed = mk("grpc://ord:1", 0, "k2");
    reg2.register_or_replace(Arc::clone(&s0_rekeyed));
    cool_down_pending_siblings(&reg2, &s0_rekeyed);
    assert_eq!(reads(&s3), [true; 3], "replaced origin cools nobody");
    pass(COOLDOWN).await;

    // Delayed drain past COOLDOWN_MS -> expired pending entry cools nobody.
    on_request_endpoint_transport_failure(&s3, "connection lost");
    advance(Duration::from_millis(COOLDOWN_MS + 1)).await;
    cool_down_pending_siblings(&reg2, &s3);
    assert_eq!(reads(&s2), [true; 3], "expired pending entry cools nobody");
    pass(COOLDOWN).await;

    // Panicking readiness observer on one sibling still cools the next sibling and arms all timers.
    let reg3 = Arc::new(WorkerRegistry::new());
    let p0 = mk("grpc://panic-dp:1", 0, "k1");
    let p1 = mk("grpc://panic-dp:1", 1, "k1");
    let p2 = mk("grpc://panic-dp:1", 2, "k1");
    for w in [&p0, &p1, &p2] {
        reg3.register(Arc::clone(w)).expect("reg panic");
    }
    let obs = runtime(&p1).register_readiness_observer(Arc::new(OnReady(|| {
        panic!("sibling observer failed");
    })));
    on_request_endpoint_transport_failure(&p0, "connection lost");
    let unwound = catch_unwind(AssertUnwindSafe(|| {
        cool_down_pending_siblings(&reg3, &p0);
    }));
    assert!(unwound.is_err());
    assert_eq!(reads(&p0), [false; 3]);
    assert_eq!(reads(&p1), [false; 3]);
    assert_eq!(
        reads(&p2),
        [false; 3],
        "second sibling cooled before unwind"
    );
    drop(obs);
    pass(COOLDOWN).await;
    assert_eq!(reads(&p0), [true; 3]);
    assert_eq!(reads(&p1), [true; 3]);
    assert_eq!(reads(&p2), [true; 3]);
}

#[tokio::test(start_paused = true)]
async fn without_a_worker_manager_endpoint_failure_cools_only_its_own_rank() {
    use crate::health::liveness::on_request_endpoint_transport_failure;

    let mk = |rank: usize| -> Arc<dyn Worker> {
        let w = BasicWorkerBuilder::new("grpc://no-mgr:1")
            .dp_config(rank, 2)
            .connection_mode(ConnectionMode::Grpc)
            .runtime_type(RuntimeType::Sglang)
            .health_config(no_health_check())
            .build();
        w.set_status(WorkerStatus::Ready);
        Arc::new(w)
    };
    let r0 = mk(0);
    let r1 = mk(1);
    let timers = || Handle::current().metrics().num_alive_tasks();
    on_request_endpoint_transport_failure(&r0, "connect failed");
    assert_eq!(reads(&r0), [false; 3], "failing rank cools as on main");
    assert_eq!(reads(&r1), [true; 3], "without manager sibling stays in");
    assert_eq!(timers(), 1);
    pass(COOLDOWN).await;
    assert_eq!(reads(&r0), [true; 3]);
    assert!(
        runtime(&r0).endpoint_cooldown.lock().is_none(),
        "pending endpoint mark cleared on cooldown expiry"
    );
    assert_eq!(timers(), 0);
}

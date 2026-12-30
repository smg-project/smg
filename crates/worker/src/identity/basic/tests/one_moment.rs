//! A routing read answers from facts that stood together at one moment of it (#14808).

use std::{
    cell::{Cell, RefCell},
    collections::VecDeque,
    sync::atomic::AtomicUsize,
};

use super::{published_routing::StopOnDrop, *};
use crate::runtime::{
    tests::PROVISIONAL_STALL_HOOK, PublishedRouting, RoutingState, AVAILABLE_CODE, STALE_BIT,
    SUMMARY_HOOK,
};

const FACTS_READ: u8 = 18;
const BREAKER_ASKED: u8 = 19;
const BREAKER_DUE: u8 = 16;
const BREAKER_MOVED: u8 = 17;
const NEVER: Duration = Duration::from_secs(3_600);

type Change = fn(&BasicWorker);
type Read = fn(&BasicWorker) -> bool;

const READS: [(&str, Read); 5] = [
    ("is_available", |w| w.is_available()),
    ("is_healthy_and_eligible", |w| w.is_healthy_and_eligible()),
    ("routing_state", |w| w.routing_state().eligible()),
    ("overload lifted", |w| {
        w.routing_state().eligible_ignoring_overload()
    }),
    ("live_routing_state", |w| w.live_routing_state().eligible()),
];

const DRAINS: (Change, Change) = (
    |w| w.set_status(WorkerStatus::Draining),
    |w| w.set_status(WorkerStatus::Ready),
);
const OVERLOADED: (Change, Change) = (
    |w| assert!(w.set_overloaded(true)),
    |w| assert!(w.set_overloaded(false)),
);
const WEDGED: (Change, Change) = (
    |w| assert!(w.set_stall(Some(StallReason::Wedged))),
    |w| assert!(w.set_stall(None)),
);
const BROKEN: (Change, Change) = (
    |w| w.record_circuit_breaker_outcome(false),
    |w| w.reset_circuit_breaker(),
);

fn ready(breaker_timeout: Duration) -> Arc<BasicWorker> {
    let worker = BasicWorkerBuilder::new("grpc://engine:1")
        .health_config(no_health_check())
        .circuit_breaker_config(CircuitBreakerConfig {
            failure_threshold: 1,
            timeout_duration: breaker_timeout,
            ..CircuitBreakerConfig::default()
        })
        .build();
    worker.set_status(WorkerStatus::Ready);
    Arc::new(worker)
}

struct Script {
    worker: Arc<BasicWorker>,
    /// Passes of the first step's point that go by before it.
    skipped: usize,
    steps: VecDeque<(u8, Change)>,
    /// Whether the steps belong into a publish, whose lock a writer's own publish waits for.
    in_publish: bool,
    breaker_moves: usize,
}

std::thread_local! {
    static SCRIPT: RefCell<Option<Script>> = const { RefCell::new(None) };
}

fn step(point: u8) {
    let due = SCRIPT.with_borrow_mut(|script| {
        let script = script.as_mut()?;
        script.breaker_moves += usize::from(point == BREAKER_MOVED);
        let publishing = script.worker.runtime.load().publishing();
        let (at, change) = *script.steps.front()?;
        if at != point || publishing != script.in_publish {
            return None;
        }
        if script.skipped > 0 {
            script.skipped -= 1;
            return None;
        }
        script.steps.pop_front();
        Some((Arc::clone(&script.worker), change))
    });
    if let Some((worker, change)) = due {
        SUMMARY_HOOK.set(None);
        change(&worker);
        SUMMARY_HOOK.set(Some(step));
    }
}

/// Runs `read` with the script's steps in its middle, in their order, each as the read passes its
/// point. Returns the answer, how many steps ran, and how often the breaker moved.
fn raced(script: Script, read: Read) -> (bool, usize, usize) {
    let (worker, steps) = (Arc::clone(&script.worker), script.steps.len());
    SCRIPT.set(Some(script));
    SUMMARY_HOOK.set(Some(step));
    let answer = read(&worker);
    SUMMARY_HOOK.set(None);
    let script = SCRIPT.take().expect("the script");
    (answer, steps - script.steps.len(), script.breaker_moves)
}

fn script(worker: &Arc<BasicWorker>, skipped: usize, steps: &[(u8, Change)]) -> Script {
    Script {
        worker: Arc::clone(worker),
        skipped,
        steps: steps.iter().copied().collect(),
        in_publish: false,
        breaker_moves: 0,
    }
}

struct Order {
    name: &'static str,
    breaker_timeout: Duration,
    out: Change,
    /// The worker is out behind each step, and between any two of its changes.
    steps: &'static [(u8, Change)],
    /// The reads that do not ask one of its vetoes.
    not_for: &'static [&'static str],
}

const ORDERS: [Order; 5] = [
    Order {
        name: "it drains, the wedge ends",
        breaker_timeout: NEVER,
        out: WEDGED.0,
        steps: &[(FACTS_READ, |w| {
            DRAINS.0(w);
            WEDGED.1(w);
        })],
        not_for: &[],
    },
    Order {
        name: "an overload begins, the wedge ends",
        breaker_timeout: NEVER,
        out: WEDGED.0,
        steps: &[(FACTS_READ, |w| {
            OVERLOADED.0(w);
            WEDGED.1(w);
        })],
        not_for: &["overload lifted"],
    },
    Order {
        name: "a wedge begins, the breaker's time ends",
        breaker_timeout: Duration::ZERO,
        out: BROKEN.0,
        steps: &[(BREAKER_DUE, WEDGED.0)],
        not_for: &["is_healthy_and_eligible"],
    },
    Order {
        name: "wedged, draining, wedged again",
        breaker_timeout: NEVER,
        out: WEDGED.0,
        steps: &[
            (FACTS_READ, |w| {
                DRAINS.0(w);
                WEDGED.1(w);
            }),
            (FACTS_READ, |w| {
                WEDGED.0(w);
                DRAINS.1(w);
            }),
        ],
        not_for: &[],
    },
    // The facts are good at both ends, and were not while the breaker let requests through.
    Order {
        name: "the breaker closes under a wedge alone",
        breaker_timeout: NEVER,
        out: BROKEN.0,
        steps: &[
            (BREAKER_ASKED, |w| {
                WEDGED.0(w);
                BROKEN.1(w);
            }),
            (FACTS_READ, |w| {
                BROKEN.0(w);
                WEDGED.1(w);
            }),
        ],
        not_for: &["is_healthy_and_eligible"],
    },
];

#[test]
fn no_read_lets_in_a_worker_that_was_out_at_every_moment_of_it() {
    let mut let_in = Vec::new();
    for order in &ORDERS {
        for (name, read) in READS {
            if order.not_for.contains(&name) {
                continue;
            }
            for skipped in 0.. {
                let worker = ready(order.breaker_timeout);
                (order.out)(&worker);
                let (answer, ran, _) = raced(script(&worker, skipped, order.steps), read);
                if ran == 0 {
                    assert!(skipped > 0, "{}: {name} was not raced", order.name);
                    break;
                }
                if answer {
                    let_in.push((order.name, name, skipped));
                }
            }
        }
    }
    assert!(let_in.is_empty(), "let in: {let_in:#?}");
}

#[test]
fn a_publish_that_is_raced_tells_no_available_worker() {
    for skipped in 0.. {
        let worker = ready(NEVER);
        WEDGED.0(&worker);
        let stores = |w: &BasicWorker| {
            let rt = w.runtime.load();
            rt.set_status(WorkerStatus::Draining);
            assert!(rt.set_stall(None));
        };
        let script = Script {
            in_publish: true,
            ..script(&worker, skipped, &[(FACTS_READ, stores)])
        };
        let (available, ran, _) = raced(script, |w| {
            w.republish_state();
            w.published_available()
        });
        if ran == 0 {
            assert!(skipped > 0, "the publish was not raced");
            break;
        }
        assert!(!available, "raced at its load {skipped}");
    }
}

#[test]
fn a_publish_that_finds_no_quiet_moment_is_stale_and_names_no_open_breaker() {
    let recorder = PrometheusBuilder::new().build_recorder();
    let handle = recorder.handle();
    let _recorded = metrics::set_default_local_recorder(&recorder);
    let worker = ready(NEVER);
    WEDGED.0(&worker);
    let rt = worker.runtime.load_full();
    let wedged = rt.published_state();
    // One move in each of the publish's two rounds. The breaker is closed throughout.
    let moves: [(u8, Change); 3] = [
        (FACTS_READ, |w| assert!(w.runtime.load().set_stall(None))),
        (FACTS_READ, |_| {}),
        (FACTS_READ, |w| {
            assert!(w.runtime.load().set_overloaded(true));
        }),
    ];
    let script = Script {
        in_publish: true,
        ..script(&worker, 1, &moves)
    };
    let (available, ran, _) = raced(script, |w| {
        w.publish_state();
        w.published_available()
    });
    assert_eq!((available, ran), (false, 3));
    assert_eq!(rt.published_state(), wedged | STALE_BIT);
    let rendered = handle.render();
    assert!(!rendered.contains("circuit_open"), "{rendered}");

    let state = worker.routing_state();
    assert!(state.overloaded && state.can_execute, "{state:?}");
    assert_eq!(rt.published_routing(), PublishedRouting::Overloaded);
}

/// The reasons whose `smg_worker_state` series is at 1.
fn shown(handle: &metrics_exporter_prometheus::PrometheusHandle) -> Vec<String> {
    let rendered = handle.render();
    let series = rendered.lines().filter_map(|line| {
        let labels = line
            .strip_prefix("smg_worker_state{")?
            .strip_suffix("} 1")?;
        Some(
            labels
                .split_once("reason=\"")?
                .1
                .split_once('"')?
                .0
                .to_owned(),
        )
    });
    series.collect()
}

#[test]
fn a_forced_publish_that_is_raced_leaves_one_series_and_its_write_is_made_up_for() {
    // One move in each round of the forced publish.
    let to_a_wedge: [(u8, Change); 3] = [
        (FACTS_READ, |w| {
            assert!(w.runtime.load().set_stall(Some(StallReason::Wedged)));
        }),
        (FACTS_READ, |_| {}),
        (FACTS_READ, |w| {
            assert!(w.runtime.load().set_overloaded(false));
        }),
    ];
    let and_back: [(u8, Change); 3] = [
        (FACTS_READ, |w| {
            assert!(w.runtime.load().set_overloaded(false));
        }),
        (FACTS_READ, |_| {}),
        (FACTS_READ, |w| {
            assert!(w.runtime.load().set_overloaded(true));
        }),
    ];
    for (steps, dropped, reason) in [
        (to_a_wedge, false, "wedged"),
        (to_a_wedge, true, "wedged"),
        (and_back, false, "overloaded"),
        (and_back, true, "overloaded"),
    ] {
        let case = format!("{reason}, series dropped: {dropped}");
        let recorder = PrometheusBuilder::new().build_recorder();
        let mut handle = recorder.handle();
        let worker = ready(NEVER);
        metrics::with_local_recorder(&recorder, || OVERLOADED.0(&worker));
        assert_eq!(shown(&handle), ["overloaded"], "{case}");

        let anew = PrometheusBuilder::new().build_recorder();
        let recorder = if dropped { anew } else { recorder };
        handle = recorder.handle();
        metrics::with_local_recorder(&recorder, || {
            let script = Script {
                in_publish: true,
                ..script(&worker, 1, &steps)
            };
            let (_, ran, _) = raced(script, |w| {
                w.republish_state();
                w.published_available()
            });
            assert_eq!(ran, 3, "{case}");
            let code = worker.runtime.load().published_state();
            assert_ne!(code & STALE_BIT, 0, "{case}");
            worker.publish_state();
        });
        assert_eq!(shown(&handle), [reason], "{case}");
    }
}

#[test]
fn a_forced_publish_ahead_of_a_writers_own_leaves_one_series() {
    let recorder = PrometheusBuilder::new().build_recorder();
    let handle = recorder.handle();
    metrics::with_local_recorder(&recorder, || {
        let worker = ready(NEVER);
        OVERLOADED.0(&worker);
        assert!(worker.runtime.load().set_overloaded(false));
        worker.republish_state();
        worker.publish_state();
    });
    assert_eq!(shown(&handle), ["none"]);
}

/// A failed contact that a newer contact takes back. No read may see it, before, amid or after.
fn failure_taken_back(worker: &BasicWorker) {
    let rt = worker.runtime.load_full();
    let (before, amid) = (rt.facts(), Arc::clone(&rt));
    PROVISIONAL_STALL_HOOK.set(Some(Box::new(move |_| {
        assert!(amid.has_stall_or_provisional());
        assert!(amid.facts() == before, "amid the failure");
        amid.note_contact();
    })));
    let observed = rt.queue_contact_failure();
    let failed = rt.note_contact_failure(Duration::ZERO, observed);
    PROVISIONAL_STALL_HOOK.set(None);
    assert_eq!(failed, None, "it is taken back");
    assert!(rt.facts() == before, "after the failure");
}

#[test]
fn a_failure_that_is_taken_back_is_no_move() {
    failure_taken_back(&ready(NEVER));
}

#[test]
fn the_live_read_leaves_the_breaker_of_a_worker_that_is_not_ready() {
    let worker = ready(Duration::ZERO);
    BROKEN.0(&worker);
    DRAINS.0(&worker);
    assert!(!worker.live_routing_state().eligible());
    let state = worker.circuit_breaker.load().peek_state();
    assert_eq!(state, CircuitState::Open);
}

#[test]
fn a_worker_that_moves_at_every_look_is_out_and_one_that_stands_is_asked_once() {
    let flips: [(u8, Change); 20] = [(BREAKER_ASKED, |w| {
        w.set_overloaded(!w.is_overloaded());
    }); 20];
    let same: [(u8, Change); 20] = [(BREAKER_ASKED, |w| w.set_status(WorkerStatus::Ready)); 20];
    let taken_back: [(u8, Change); 20] = [(BREAKER_ASKED, failure_taken_back); 20];
    for (name, read) in READS {
        if name == "is_healthy_and_eligible" {
            continue;
        }
        for (steps, rounds, lets_in) in [(flips, 2, false), (same, 1, true), (taken_back, 1, true)]
        {
            // Ready and never published, so the read goes to the facts.
            let worker = BasicWorkerBuilder::new("grpc://engine:1")
                .status(WorkerStatus::Ready)
                .build();
            assert_ne!(worker.runtime.load().published_state(), AVAILABLE_CODE);
            let (answer, ran, _) = raced(script(&Arc::new(worker), 0, &steps), read);
            assert_eq!((answer, ran), (lets_in, rounds), "{name}");
        }
    }
}

#[test]
fn a_read_that_asks_twice_puts_the_breaker_on_one_trial() {
    let worker = ready(Duration::ZERO);
    BROKEN.0(&worker);
    let overload = [(BREAKER_DUE, OVERLOADED.0)];
    let (_, ran, moves) = raced(script(&worker, 0, &overload), |w| {
        let state: RoutingState = w.routing_state();
        assert!(state.can_execute && state.overloaded, "{state:?}");
        true
    });
    assert_eq!((ran, moves), (1, 1));
    let state = worker.circuit_breaker.load().peek_state();
    assert_eq!(state, CircuitState::HalfOpen);
}

/// Holds this thread for a moment of varying length between two loads.
fn pause(_: u8) {
    std::thread_local! {
        static TURN: Cell<u32> = const { Cell::new(1) };
    }
    let turn = TURN
        .get()
        .wrapping_mul(1_664_525)
        .wrapping_add(1_013_904_223);
    TURN.set(turn);
    for _ in 0..(turn >> 25) {
        std::hint::spin_loop();
    }
}

#[test]
fn threads_that_read_a_worker_out_for_changing_reasons_never_let_it_in() {
    for (reasons, not_for) in [
        ([DRAINS, OVERLOADED, WEDGED], "overload lifted"),
        ([DRAINS, WEDGED, BROKEN], "is_healthy_and_eligible"),
    ] {
        let worker = ready(NEVER);
        reasons[0].0(&worker);
        let stop = AtomicBool::new(false);
        let let_in = READS.map(|_| AtomicUsize::new(0));
        let published = AtomicUsize::new(0);
        thread::scope(|scope| {
            // Also when a change of the worker fails its assertion: the threads end and it shows.
            let _stop = StopOnDrop(&stop);
            for _ in 0..3 {
                scope.spawn(|| {
                    SUMMARY_HOOK.set(Some(pause));
                    while !stop.load(Ordering::Relaxed) {
                        for ((name, read), let_in) in READS.iter().zip(&let_in) {
                            if *name != not_for && read(&worker) {
                                let_in.fetch_add(1, Ordering::Relaxed);
                            }
                        }
                        if worker.published_available() {
                            published.fetch_add(1, Ordering::Relaxed);
                        }
                    }
                });
            }
            scope.spawn(|| {
                SUMMARY_HOOK.set(Some(pause));
                while !stop.load(Ordering::Relaxed) {
                    worker.republish_state();
                    (0..4).for_each(pause);
                }
            });
            // Each reason begins before the one before it ends.
            let began = Instant::now();
            for turn in (0..).take_while(|_| began.elapsed() < Duration::from_millis(500)) {
                reasons[(turn + 1) % 3].0(&worker);
                reasons[turn % 3].1(&worker);
            }
        });
        let let_in = let_in.map(AtomicUsize::into_inner);
        let told = (let_in, published.into_inner());
        assert_eq!(told, ([0; 5], 0), "let in without {not_for}");
    }
}

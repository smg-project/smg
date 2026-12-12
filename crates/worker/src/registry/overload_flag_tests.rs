//! A load monitor's verdict that arrives while a replacement or a removal is
//! under way lands before the flag is lowered or is dropped once the worker
//! is out: never on a worker on its way out, where no clear reaches it again.

use std::thread;

use super::*;
use crate::test_support::{ready_worker, render_with_recorder, sorted_series, WorkerRegistry};

/// Runs `step` on another thread and stops it on `worker`'s publish lock
/// once `reached` reads true. There the worker is set overloaded as the
/// monitor would: at once where the edge lock is free, else after `step`
/// lets it go. Answers whether the set took. Each wait also ends when the
/// thread it waits on has finished, so a failing step fails the test.
fn set_overloaded_mid_step(
    registry: &WorkerRegistry,
    worker: &Arc<dyn Worker>,
    reached: impl Fn() -> bool,
    step: impl FnOnce() + Send,
) -> bool {
    let runtime = worker
        .runtime_state()
        .expect("a basic worker keeps a runtime");
    thread::scope(|scope| {
        let publish = runtime.publish_lock();
        let stepping = scope.spawn(step);
        while !reached() && !stepping.is_finished() {
            thread::yield_now();
        }
        let edge_free = registry.overload_transitions.try_lock().is_some();
        if edge_free {
            let monitor = scope.spawn(|| registry.set_worker_overloaded(worker, true));
            // The set flips the flag, then waits on the publish lock held here.
            while !worker.is_overloaded() && !monitor.is_finished() {
                thread::yield_now();
            }
            drop(publish);
            stepping.join().expect("the step ends");
            monitor.join().expect("the set ends")
        } else {
            drop(publish);
            stepping.join().expect("the step ends");
            registry.set_worker_overloaded(worker, true)
        }
    })
}

#[derive(Clone, Copy, Debug)]
enum Leaving {
    Replaced,
    Removed,
}

#[test]
fn lowering_overload_after_a_refresh_releases_only_the_models_charged() {
    for leaving in [None, Some(Leaving::Replaced), Some(Leaving::Removed)] {
        let registry = WorkerRegistry::new();
        let url = "http://127.0.0.1:9721";
        let worker = ready_worker(url, "old");
        let other = ready_worker("http://127.0.0.1:9722", "new");
        let id = registry.register(Arc::clone(&worker)).expect("registers");
        registry.register(Arc::clone(&other)).expect("registers");
        let rendered = render_with_recorder(|| {
            assert!(registry.set_worker_overloaded(&other, true));
            assert!(registry.set_worker_overloaded(&worker, true));
            assert!(registry.refresh_models(&worker, vec![ModelCard::new("new")]));
            assert!(!registry.set_worker_overloaded(&worker, true));

            match leaving {
                None => assert!(registry.set_worker_overloaded(&worker, false)),
                Some(Leaving::Replaced) => assert!(registry.replace(&id, ready_worker(url, "new"))),
                Some(Leaving::Removed) => assert!(registry.remove(&id).is_some()),
            }
        });
        let series = sorted_series(&rendered);
        assert!(
            series.contains(&r#"smg_workers_overloaded{model="old"} 0"#),
            "{rendered}"
        );
        assert!(
            series.contains(&r#"smg_workers_overloaded{model="new"} 1"#),
            "{rendered}"
        );
        assert_eq!(registry.overloaded_worker_count("old"), 0, "{leaving:?}");
        assert_eq!(registry.overloaded_worker_count("new"), 1, "{leaving:?}");
        assert_eq!(registry.overload_edges(), 3);
        assert_eq!(registry.clear_all_overload_flags(), 1);
        assert_eq!(registry.overloaded_worker_count("new"), 0);
    }
}

#[test]
fn each_new_overload_charges_the_cards_read_at_that_transition() {
    let registry = WorkerRegistry::new();
    let worker = ready_worker("http://127.0.0.1:9723", "old");
    registry.register(Arc::clone(&worker)).expect("registers");
    assert!(registry.set_worker_overloaded(&worker, true));
    let cards = vec![ModelCard::new("first"), ModelCard::new("second")];
    assert!(registry.refresh_models(&worker, cards));
    assert!(registry.set_worker_overloaded(&worker, false));
    assert!(registry.set_worker_overloaded(&worker, true));
    assert_eq!(registry.overloaded_worker_count("old"), 0);
    assert_eq!(registry.overloaded_worker_count("first"), 1);
    assert_eq!(registry.overloaded_worker_count("second"), 1);
    assert!(registry.refresh_models(&worker, vec![ModelCard::new("old")]));
    assert_eq!(registry.clear_all_overload_flags(), 1);
    assert_eq!(registry.overloaded_worker_count("first"), 0);
    assert_eq!(registry.overloaded_worker_count("second"), 0);
}

#[derive(Clone, Copy, Debug)]
enum VerdictArrives {
    Before,
    During,
    After,
}

#[test]
fn a_verdict_lands_before_a_worker_leaves_or_not_at_all() {
    use Leaving::*;
    use VerdictArrives::*;
    let rows = [
        (Replaced, Before, true),
        (Replaced, During, false),
        (Replaced, After, false),
        (Removed, Before, true),
        (Removed, During, false),
        (Removed, After, false),
    ];
    for (port, (leaving, arrives, takes)) in (9701..).zip(rows) {
        let registry = WorkerRegistry::new();
        let url = format!("http://127.0.0.1:{port}");
        let worker = ready_worker(&url, "old");
        let id = registry.register(Arc::clone(&worker)).expect("registers");
        let replacement = ready_worker(&url, "new");
        let revision = worker.revision();
        let step = || match leaving {
            Replaced => assert!(registry.replace(&id, Arc::clone(&replacement))),
            Removed => assert!(registry.remove(&id).is_some()),
        };
        let reached = || match leaving {
            Replaced => worker.revision() != revision,
            Removed => worker.status() == WorkerStatus::NotReady,
        };

        let took = match arrives {
            Before => {
                let took = registry.set_worker_overloaded(&worker, true);
                step();
                took
            }
            During => set_overloaded_mid_step(&registry, &worker, reached, step),
            After => {
                step();
                registry.set_worker_overloaded(&worker, true)
            }
        };

        let row = format!("{leaving:?}, verdict {arrives:?}");
        assert_eq!(took, takes, "{row}");
        assert!(!worker.is_overloaded(), "{row}");
        assert!(!replacement.is_overloaded(), "{row}");
        assert_eq!(registry.overloaded_worker_count("old"), 0, "{row}");
        assert_eq!(registry.overloaded_worker_count("new"), 0, "{row}");
    }
}

#[test]
fn a_leave_lowers_the_flag_and_writes_the_entry_under_one_hold() {
    for (port, replaced) in (9711..).zip([true, false]) {
        let registry = WorkerRegistry::new();
        let url = format!("http://127.0.0.1:{port}");
        let worker = ready_worker(&url, "old");
        let id = registry.register(Arc::clone(&worker)).expect("registers");
        let replacement = ready_worker(&url, "new");
        let entering = replaced.then(|| Arc::clone(&replacement));
        assert!(registry.set_worker_overloaded(&worker, true));

        let mut seen_in_prepare = None;
        let left = registry.leave_with_flag_lowered(&id, Some(&worker), entering, || {
            seen_in_prepare = Some((
                registry.overload_transitions.try_lock().is_none(),
                worker.is_overloaded(),
            ));
        });

        let row = format!("replaced: {replaced}");
        assert_eq!(seen_in_prepare, Some((true, false)), "{row}");
        assert!(
            left.is_some_and(|left| Arc::ptr_eq(&left, &worker)),
            "{row}"
        );
        assert!(!registry.is_current_handle(&worker), "{row}");
        assert_eq!(registry.is_current_handle(&replacement), replaced, "{row}");
        assert_eq!(registry.overloaded_worker_count("old"), 0, "{row}");
    }
}

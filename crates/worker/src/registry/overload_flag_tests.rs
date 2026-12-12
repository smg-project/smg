//! A load monitor's verdict that arrives while a replacement or a removal is
//! under way lands before the flag is lowered or is dropped once the worker
//! is out: never on a worker on its way out, where no clear reaches it again.

use std::thread;

use super::*;
use crate::test_support::{ready_worker, WorkerRegistry};

#[test]
fn an_overloaded_workers_count_follows_its_models_until_removal() {
    let registry = WorkerRegistry::new();
    let worker = ready_worker("http://127.0.0.1:9721", "old");
    let id = registry.register(Arc::clone(&worker)).expect("registers");
    assert!(registry.set_worker_overloaded(&worker, true));
    assert_eq!(registry.overloaded_worker_count("old"), 1);

    let cards = vec![ModelCard::new("new"), ModelCard::new("shared")];
    assert!(registry.refresh_models(&worker, cards.clone()));
    assert!(!registry.refresh_models(&worker, cards));
    assert!(worker.is_overloaded());
    assert_eq!(registry.overload_edges(), 1);
    assert_eq!(registry.overloaded_worker_count("old"), 0);
    assert_eq!(registry.overloaded_worker_count("new"), 1);
    assert_eq!(registry.overloaded_worker_count("shared"), 1);

    assert!(registry.refresh_models(&worker, vec![ModelCard::new("shared")]));
    assert_eq!(registry.overloaded_worker_count("new"), 0);
    assert_eq!(registry.overloaded_worker_count("shared"), 1);
    assert!(registry.remove(&id).is_some());
    assert_eq!(registry.overload_edges(), 2);
    for model in ["old", "new", "shared"] {
        assert_eq!(registry.overloaded_worker_count(model), 0);
        assert!(!registry.model_overloaded.contains_key(model));
    }
}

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

//! A load monitor's verdict that arrives while a replacement or a removal is
//! under way lands before the flag is lowered or is dropped once the worker
//! is out: never on a worker on its way out, where no clear reaches it again.

use std::thread;

use super::*;
use crate::test_support::{ready_worker, WorkerRegistry};

/// Runs `step` on another thread and stops it on `worker`'s publish lock
/// once `reached` reads true. There the worker is set overloaded as the
/// monitor would: at once where the edge lock is free, else after `step`
/// lets it go. Answers whether the set took.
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
        while !reached() {
            thread::yield_now();
        }
        let edge_free = registry.overload_transitions.try_lock().is_some();
        if edge_free {
            let monitor = scope.spawn(|| registry.set_worker_overloaded(worker, true));
            // The set flips the flag, then waits on the publish lock held here.
            while !worker.is_overloaded() {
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

#[test]
fn a_verdict_set_during_a_replacement_reaches_neither_the_replacement_nor_a_count() {
    let registry = WorkerRegistry::new();
    let original = ready_worker("http://127.0.0.1:9701", "old");
    let id = registry.register(Arc::clone(&original)).expect("registers");
    let replacement = ready_worker("http://127.0.0.1:9701", "new");
    let revision = original.revision();

    let took = set_overloaded_mid_step(
        &registry,
        &original,
        || original.revision() != revision,
        || assert!(registry.replace(&id, Arc::clone(&replacement))),
    );

    assert!(!replacement.is_overloaded());
    assert_eq!(registry.overloaded_worker_count("old"), 0);
    assert_eq!(registry.overloaded_worker_count("new"), 0);
    assert!(!took, "the set lands after the swap, on a handle let go");
}

#[test]
fn a_verdict_set_during_a_removal_leaves_no_count_behind() {
    let registry = WorkerRegistry::new();
    let worker = ready_worker("http://127.0.0.1:9702", "m");
    let id = registry.register(Arc::clone(&worker)).expect("registers");

    let took = set_overloaded_mid_step(
        &registry,
        &worker,
        || worker.status() == WorkerStatus::NotReady,
        || assert!(registry.remove(&id).is_some()),
    );

    assert_eq!(registry.overloaded_worker_count("m"), 0);
    assert!(!took, "the set lands after the removal, on a handle let go");
}

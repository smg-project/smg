//! Attribution controls, each started in a separate benchmark process.

use super::*;

const WINDOWS: usize = 6;
const ATTEMPTS: usize = 1024;

pub(super) fn run(mode: &str) {
    match mode {
        "--control=retire" | "--control=primed" => retirement(mode == "--control=primed"),
        _ => {
            for threads in [1, 8, 32] {
                windows(threads, mode == "--control=state");
            }
        }
    }
}

// Warm lookup and counters, not the contended mutex. Reuse these same threads
// through every window, with no channels or output in the counted regions.
fn windows(threads: usize, state_only: bool) {
    let registry = WorkerRegistry::new();
    let worker = ready_worker("http://hot:8000", MODEL);
    let id = registry.register(Arc::clone(&worker)).unwrap();
    let generation = registry.model_generation(MODEL).unwrap();
    let snapshot = RoutedGeneration::routing(generation.as_ref());
    let gate = tracked_http_gate(snapshot, &worker);
    let start = TimedBarrier::new(threads);
    let samples = thread::scope(|scope| {
        let handles: Vec<_> = (0..threads)
            .map(|_| {
                scope.spawn(|| {
                    black_box(attempt(Case::Binding, snapshot, 0));
                    black_box(thread_allocated_bytes());
                    std::array::from_fn::<_, WINDOWS, _>(|_| {
                        start.wait();
                        let before = thread_allocated_bytes();
                        let mut successes = 0;
                        for _ in 0..ATTEMPTS {
                            let ok = if state_only {
                                black_box(gate.state()) == HttpDrainState::Pending
                            } else {
                                black_box(attempt(Case::Buffered, snapshot, 0)) == Some(true)
                            };
                            successes += usize::from(ok);
                        }
                        (allocated_since(before), successes)
                    })
                })
            })
            .collect();
        handles
            .into_iter()
            .map(|h| h.join().unwrap())
            .collect::<Vec<_>>()
    });
    drop(registry.remove(&id).unwrap());
    assert_eq!(gate.state(), HttpDrainState::Drained);
    for window in 0..WINDOWS {
        let per_reader: Vec<_> = samples
            .iter()
            .map(|s| {
                assert_eq!(s[window].1, ATTEMPTS);
                s[window].0
            })
            .collect();
        let bytes: Option<u64> = per_reader.iter().copied().sum();
        println!(
            "{}",
            json!({"case": if state_only {"state"} else {"buffered"},
            "threads": threads, "window": window + 1, "attempts": ATTEMPTS * threads,
            "allocated_bytes": bytes, "per_reader": per_reader})
        );
    }
}

// Publish on the writer. Transfer one reference per retired generation to a
// fresh reader, varying which destructor runs there. Keep the gate itself
// separate so its final drop is measured independently of worker teardown.
fn retirement(prime: bool) {
    const URL: &str = "http://retire:8000";
    let registry = WorkerRegistry::new();
    let id = registry.register(ready_worker(URL, MODEL)).unwrap();
    let mut pinned = None;
    let mut held_worker = None;
    let old = std::array::from_fn::<_, WINDOWS, _>(|index| {
        let snapshot = registry.model_generation(MODEL).unwrap();
        let worker = &snapshot[0];
        let gate = Arc::clone(tracked_http_gate(
            RoutedGeneration::routing(snapshot.as_ref()),
            worker,
        ));
        let weak = Arc::downgrade(worker);
        if index == 0 {
            pinned = Some(Arc::clone(&snapshot));
        } else if index == 1 {
            held_worker = Some(Arc::clone(worker));
        }
        assert!(registry.replace(&id, ready_worker(URL, MODEL)));
        assert_eq!(gate.state(), HttpDrainState::Superseded);
        (snapshot, weak, gate)
    });
    let current = registry.model_generation(MODEL).unwrap();
    let (prime_bytes, results) = thread::spawn(move || {
        let before = thread_allocated_bytes();
        if prime {
            // BasicWorker::status loads its ArcSwap runtime without touching dispatch.
            black_box(current[0].status());
        }
        let prime_bytes = allocated_since(before);
        let live = RoutedGeneration::routing(current.as_ref());
        let results = old.map(|(snapshot, weak, gate)| {
            let before = thread_allocated_bytes();
            let admitted = black_box(attempt(Case::Buffered, live, 0));
            let send_bytes = allocated_since(before);
            assert_eq!(admitted, Some(true));
            let before = thread_allocated_bytes();
            drop(snapshot);
            let snapshot_bytes = allocated_since(before);
            let before = thread_allocated_bytes();
            drop(gate);
            let gate_bytes = allocated_since(before);
            (
                send_bytes,
                snapshot_bytes,
                gate_bytes,
                weak.strong_count() != 0,
            )
        });
        (prime_bytes, results)
    })
    .join()
    .unwrap();
    for (index, (send, snapshot, gate, worker_live)) in results.into_iter().enumerate() {
        assert_eq!(worker_live, index < 2);
        let held = match index {
            0 => "snapshot",
            1 => "worker",
            _ => "none",
        };
        println!(
            "{}",
            json!({"case": "retire", "primed": prime, "prime_bytes": prime_bytes,
            "window": index + 1, "held": held, "send_bytes": send,
            "snapshot_drop_bytes": snapshot, "gate_drop_bytes": gate, "worker_live": worker_live})
        );
    }
    drop((pinned, held_worker));
}

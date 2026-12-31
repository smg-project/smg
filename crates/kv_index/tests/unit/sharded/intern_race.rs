//! Concurrent cross-shard interning invariants for [`ShardedChainIndex`].

use std::{
    sync::{
        atomic::{AtomicBool, AtomicUsize, Ordering},
        Arc,
    },
    thread,
};

use super::*;

/// Barrier that releases all threads together and unblocks peers if any participant panics.
struct RoundGate {
    parties: usize,
    arrived: AtomicUsize,
    round: AtomicUsize,
    failed: AtomicBool,
}

impl RoundGate {
    fn new(parties: usize) -> Self {
        Self {
            parties,
            arrived: AtomicUsize::new(0),
            round: AtomicUsize::new(0),
            failed: AtomicBool::new(false),
        }
    }

    fn wait(&self) -> bool {
        if self.failed.load(Ordering::Acquire) {
            return false;
        }
        let round = self.round.load(Ordering::Acquire);
        if self.arrived.fetch_add(1, Ordering::AcqRel) + 1 == self.parties {
            self.arrived.store(0, Ordering::Relaxed);
            self.round.store(round + 1, Ordering::Release);
            return !self.failed.load(Ordering::Acquire);
        }
        let mut spins = 0u32;
        while self.round.load(Ordering::Acquire) == round {
            if self.failed.load(Ordering::Acquire) {
                return false;
            }
            if spins < 64 {
                spins += 1;
                std::hint::spin_loop();
            } else {
                thread::yield_now();
            }
        }
        !self.failed.load(Ordering::Acquire)
    }

    fn abort(&self) {
        self.failed.store(true, Ordering::Release);
    }
}

struct AbortOnPanic<'a>(&'a RoundGate);

impl Drop for AbortOnPanic<'_> {
    fn drop(&mut self) {
        if thread::panicking() {
            self.0.abort();
        }
    }
}

fn shards_holding(index: &ShardedChainIndex, name: &str) -> Vec<usize> {
    (0..index.shards())
        .filter(|&shard| index.shard(shard).worker_id(name).is_some())
        .collect()
}

fn assert_concurrent_intern_unique(
    shards: usize,
    max_workers: usize,
    threads: usize,
    rounds: usize,
    intern: impl Fn(&ShardedChainIndex, usize, &str) -> Result<u32, WorkerIdExhausted> + Sync,
) {
    let index = ShardedChainIndex::new(shards, max_workers);
    let gate = RoundGate::new(threads);
    let mut ids_by_round: Vec<_> = (0..rounds).map(|_| Vec::with_capacity(threads)).collect();

    let per_thread: Vec<Vec<u32>> = thread::scope(|scope| {
        let _scope_abort = AbortOnPanic(&gate);
        let handles: Vec<_> = (0..threads)
            .map(|tid| {
                let (index, gate, intern) = (&index, &gate, &intern);
                scope.spawn(move || {
                    let _abort = AbortOnPanic(gate);
                    let mut got = Vec::with_capacity(rounds);
                    for round in 0..rounds {
                        let name = format!("race-w-{round}");
                        if !gate.wait() {
                            return got;
                        }
                        let id = intern(index, tid, &name).expect("worker id");
                        got.push(id);
                    }
                    got
                })
            })
            .collect();
        handles
            .into_iter()
            .map(|handle| handle.join().expect("intern worker thread"))
            .collect()
    });

    for (tid, got) in per_thread.into_iter().enumerate() {
        for (round, id) in got.into_iter().enumerate() {
            ids_by_round[round].push((tid, id));
        }
    }

    let query: Vec<ContentHash> = (0..4).map(|pos| content(91, pos)).collect();
    for (round, results) in ids_by_round.into_iter().enumerate() {
        let name = format!("race-w-{round}");
        let expected = results[0].1;
        assert!(
            results.iter().all(|&(_, id)| id == expected),
            "round {round} ({name}) allocated multiple ids: {results:?}"
        );
        assert_eq!(
            shards_holding(&index, &name),
            vec![ShardedChainIndex::shard_of(expected)],
            "round {round} ({name}) present in multiple shards"
        );
        assert_eq!(index.worker_id(&name), Some(expected));

        let mut map = ChainBlockMap::default();
        index
            .apply_stored(expected, &blocks_of(&query), None, &mut map)
            .expect("store");
        let scores = index.find_matches(&query, false);
        assert_eq!(scores.scores.len(), 1, "duplicate scores for {name}");
        assert_eq!(scores.scores.get(&expected), Some(&4));

        index.remove_worker(expected, map);
        assert_eq!(index.worker_id(&name), None);
        assert!(shards_holding(&index, &name).is_empty());
    }
    assert!(index.is_empty());
}

#[test]
fn concurrent_intern_worker_in_across_shards_allocates_one_id() {
    assert_concurrent_intern_unique(4, 256, 4, 200, |index, tid, name| {
        index.intern_worker_in(tid % index.shards(), name)
    });
}

#[test]
fn concurrent_intern_worker_round_robin_allocates_one_id() {
    assert_concurrent_intern_unique(4, 256, 4, 200, |index, _, name| index.intern_worker(name));
}

#[test]
fn concurrent_mixed_intern_worker_and_intern_worker_in_allocate_one_id() {
    assert_concurrent_intern_unique(3, 256, 4, 200, |index, tid, name| {
        if tid.is_multiple_of(2) {
            index.intern_worker(name)
        } else {
            index.intern_worker_in(tid % index.shards(), name)
        }
    });
}

#[test]
fn concurrent_duplicate_intern_does_not_leak_slot_or_skip_round_robin() {
    for _ in 0..64 {
        let index = ShardedChainIndex::new(2, 1);
        let gate = RoundGate::new(4);
        let ids: Vec<u32> = thread::scope(|scope| {
            let _scope_abort = AbortOnPanic(&gate);
            let handles: Vec<_> = (0..4usize)
                .map(|_| {
                    let (index, gate) = (&index, &gate);
                    scope.spawn(move || {
                        let _abort = AbortOnPanic(gate);
                        assert!(gate.wait());
                        index.intern_worker("first").expect("first")
                    })
                })
                .collect();
            handles
                .into_iter()
                .map(|handle| handle.join().expect("racer"))
                .collect()
        });
        assert!(ids.iter().all(|&id| id == ids[0]), "diverged ids: {ids:?}");
        assert_eq!(shards_holding(&index, "first"), vec![0]);

        // Only one slot was taken and the round-robin cursor advanced once, so shard 1 is free.
        let second = index
            .intern_worker("second")
            .expect("second worker fits on shard 1");
        assert_eq!(ShardedChainIndex::shard_of(second), 1);
        assert!(index.intern_worker("third").is_err());
    }
}

#[test]
fn concurrent_intern_and_remove_of_distinct_and_same_workers_never_duplicates_or_deadlocks() {
    let index = Arc::new(ShardedChainIndex::new(3, 128));
    let gate = Arc::new(RoundGate::new(4));

    thread::scope(|scope| {
        let _scope_abort = AbortOnPanic(&gate);
        let handles: Vec<_> = (0..4usize)
            .map(|tid| {
                let (index, gate) = (Arc::clone(&index), Arc::clone(&gate));
                scope.spawn(move || {
                    let _abort = AbortOnPanic(&gate);
                    if !gate.wait() {
                        return;
                    }
                    for round in 0..80 {
                        let shared = format!("shared-{round}");
                        let id = if tid.is_multiple_of(2) {
                            index.intern_worker(&shared).expect("shared intern")
                        } else {
                            index
                                .intern_worker_in(tid % 3, &shared)
                                .expect("shared intern_in")
                        };
                        assert_eq!(
                            shards_holding(&index, &shared),
                            vec![ShardedChainIndex::shard_of(id)],
                            "{shared} present in more than one shard"
                        );

                        let own = format!("own-{tid}-{round}");
                        let own_id = index.intern_worker(&own).expect("own intern");
                        let mut map = ChainBlockMap::default();
                        let blocks = blocks_of(&[content(tid as u64 + 1, round)]);
                        index
                            .apply_stored(own_id, &blocks, None, &mut map)
                            .expect("own store");
                        index.remove_worker(own_id, map);
                        assert!(shards_holding(&index, &own).is_empty());
                    }
                })
            })
            .collect();
        for handle in handles {
            handle.join().expect("stress worker");
        }
    });

    for round in 0..80 {
        let shared = format!("shared-{round}");
        let id = index.worker_id(&shared).expect("shared present");
        assert_eq!(
            shards_holding(&index, &shared),
            vec![ShardedChainIndex::shard_of(id)]
        );
        index.remove_worker(id, ChainBlockMap::default());
        assert!(shards_holding(&index, &shared).is_empty());
    }
    assert!(index.is_empty());
}

#[test]
fn single_shard_concurrent_intern_allocates_one_id() {
    assert_concurrent_intern_unique(1, 256, 4, 100, |index, tid, name| {
        if tid.is_multiple_of(2) {
            index.intern_worker(name)
        } else {
            index.intern_worker_in(0, name)
        }
    });
}

#[test]
fn multi_shard_round_robin_order_and_existing_worker_against_full_shard() {
    let index = ShardedChainIndex::new(3, 2);
    let ids: Vec<u32> = ["w0", "w1", "w2", "w3", "w4", "w5"]
        .iter()
        .map(|name| index.intern_worker(name).expect("id"))
        .collect();
    let placed: Vec<usize> = ids
        .iter()
        .map(|&id| ShardedChainIndex::shard_of(id))
        .collect();
    assert_eq!(placed, vec![0, 1, 2, 0, 1, 2]);
    // Every shard is full (2/2): new worker fails, existing worker from another shard still hits.
    assert!(index.intern_worker("overflow").is_err());
    assert_eq!(
        index.intern_worker_in(0, "w1").expect("existing on 1"),
        ids[1]
    );
    assert_eq!(index.intern_worker("w2").expect("existing on 2"), ids[2]);
}

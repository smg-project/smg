//! Wait-free `ArcSwap` read-path, off-thread reclamation, and concurrency tests for `SentTrees`.

use std::{
    sync::{mpsc, Barrier},
    thread,
};

use super::*;

#[test]
fn token_tree_hit_and_trees_for_are_wait_free_while_standing_mutex_is_held() {
    let trees = Arc::new(SentTrees::default());
    let expected = trees.token_tree("m");
    let _held_mutex = trees.standing.lock();

    let (done_tx, done_rx) = mpsc::channel();
    let t = Arc::clone(&trees);
    let reader = thread::spawn(move || {
        let got = t.token_tree("m");
        let listed = t.trees_for(Some("m"));
        let all = t.trees_for(None);
        let _ = done_tx.send((got, listed, all));
    });

    let (got, listed, all) = done_rx
        .recv_timeout(Duration::from_secs(5))
        .expect("token_tree hit or trees_for blocked while standing mutex was held");
    drop(_held_mutex);
    reader.join().unwrap();

    assert!(Arc::ptr_eq(&got, &expected));
    assert_eq!(listed.len(), 1);
    assert!(Arc::ptr_eq(&listed[0], &expected));
    assert_eq!(all.len(), 1);
    assert!(Arc::ptr_eq(&all[0], &expected));
}

#[test]
fn reset_and_retire_defer_tree_drop_to_pass_even_with_pinned_reader() {
    let spec = sized(1 << 20, 3_600);
    let now = Instant::now();

    // Uncontended reset moves trees into `retired` without dropping them synchronously.
    let trees = SentTrees::default();
    let first = trees.token_tree("m");
    filled(&first);
    let weak = Arc::downgrade(&first);
    drop(first);
    assert_eq!(weak.strong_count(), 2);

    trees.reset();
    assert_eq!(trees.models(), 0);
    assert!(trees.models_read.load().is_empty());
    assert_eq!(weak.strong_count(), 1);
    let fresh = trees.token_tree("m");
    assert_eq!(fresh.total_token_size(), 0);
    trees.due(&spec, now).expect("retired tree due").run();
    assert_eq!(weak.strong_count(), 0);

    // Pinned reader holding the old `ArcSwap` snapshot across `reset()` still defers drop to Pass.
    let pinned_trees = SentTrees::default();
    let old = pinned_trees.token_tree("m");
    filled(&old);
    let old_weak = Arc::downgrade(&old);
    drop(old);
    let pinned = pinned_trees.models_read.load();

    pinned_trees.reset();
    assert_eq!(pinned_trees.models(), 0);
    assert!(pinned_trees.models_read.load().is_empty());
    assert_eq!(old_weak.strong_count(), 2);
    drop(pinned);
    assert_eq!(old_weak.strong_count(), 1);

    pinned_trees
        .due(&spec, now)
        .expect("retired tree due")
        .run();
    assert_eq!(old_weak.strong_count(), 0);
}

#[test]
fn concurrent_miss_insert_race_returns_single_tree_per_model() {
    let trees = Arc::new(SentTrees::default());
    let threads = 8usize;
    let keys: Vec<String> = (0..64).map(|i| format!("race-model-{i}")).collect();
    let barrier = Arc::new(Barrier::new(threads));

    let results: Vec<Vec<Arc<TokenTree>>> = thread::scope(|scope| {
        let handles: Vec<_> = (0..threads)
            .map(|_| {
                let (t, b, ks) = (Arc::clone(&trees), Arc::clone(&barrier), &keys);
                scope.spawn(move || {
                    b.wait();
                    ks.iter().map(|k| t.token_tree(k)).collect::<Vec<_>>()
                })
            })
            .collect();
        handles.into_iter().map(|h| h.join().unwrap()).collect()
    });

    assert_eq!(trees.models(), keys.len());
    assert_eq!(trees.models_read.load().len(), keys.len());
    for (idx, key) in keys.iter().enumerate() {
        let canonical = trees.token_tree(key);
        assert_eq!(canonical.page_size(), SentTrees::PAGE);
        for thread_out in &results {
            assert!(
                Arc::ptr_eq(&thread_out[idx], &canonical),
                "concurrent miss on {key} produced distinct TokenTree instances"
            );
        }
    }
}

#[test]
fn concurrent_reads_with_left_due_reset_and_forget_stay_consistent() {
    let trees = Arc::new(SentTrees::default());
    let copies = trees.for_copies();
    let spec = Arc::new(sized(32, 1));
    let base = Instant::now();
    let barrier = Arc::new(Barrier::new(8));
    let (done_tx, done_rx) = mpsc::channel();
    let mut handles = Vec::with_capacity(8);

    for reader_id in 0..5usize {
        let (t, c, b, tx) = (
            Arc::clone(&trees),
            Arc::clone(&copies),
            Arc::clone(&barrier),
            done_tx.clone(),
        );
        handles.push(thread::spawn(move || {
            b.wait();
            let mut last_gen = 0u64;
            for iter in 0..400usize {
                let model = match iter % 4 {
                    0 => "m",
                    1 => "n",
                    2 => "hot",
                    _ => "shared",
                };
                let g = t.generation();
                assert!(g >= last_gen);
                last_gen = g;
                let tree = t.token_tree(model);
                assert_eq!(tree.page_size(), SentTrees::PAGE);
                tree.insert_tokens(&[1, 2, (reader_id as u32) + 3, 4], A);
                let _ = tree.match_prefix_with_counts(&[1, 2]);
                if iter % 7 == 0 {
                    let ct = c.token_tree(model);
                    assert_eq!(ct.page_size(), SentTrees::PAGE);
                }
            }
            let _ = tx.send(());
        }));
    }

    for writer_id in 0..3usize {
        let (t, s, b, tx) = (
            Arc::clone(&trees),
            Arc::clone(&spec),
            Arc::clone(&barrier),
            done_tx.clone(),
        );
        handles.push(thread::spawn(move || {
            b.wait();
            for iter in 0..120usize {
                let now = base + Duration::from_secs((iter + 2) as u64);
                match (iter + writer_id) % 5 {
                    0 => t.left(A),
                    1 => {
                        if let Some(pass) = t.due(&s, now) {
                            pass.run();
                        }
                    }
                    2 => t.reset(),
                    3 => t.forget_workers(&[A], Some("m")),
                    _ => {
                        if let Some(pass) = t.due_all(&s, Some(&s), now, || true) {
                            pass.run();
                        }
                    }
                }
            }
            let _ = tx.send(());
        }));
    }
    drop(done_tx);

    for _ in 0..8 {
        done_rx
            .recv_timeout(Duration::from_secs(10))
            .expect("mixed SentTrees concurrency workload deadlocked");
    }
    for h in handles {
        h.join().unwrap();
    }

    trees.reset();
    let drain_now = base + Duration::from_secs(1_000);
    if let Some(pass) = trees.due_all(&spec, None, drain_now, || true) {
        pass.run();
    }
    assert_eq!(trees.models(), 0);
    assert_eq!(copies.models(), 0);
}

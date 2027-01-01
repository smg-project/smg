//! Wait-free snapshot reads, retirement fencing, off-thread reclamation, and concurrency tests.

use std::{
    panic::{catch_unwind, AssertUnwindSafe},
    sync::{mpsc, Barrier},
    thread,
};

use super::*;

#[test]
fn token_tree_hit_is_wait_free_while_standing_mutex_is_held() {
    let trees = Arc::new(SentTrees::default());
    let expected = trees.token_tree("m");
    let _held_mutex = trees.standing.lock();

    let (done_tx, done_rx) = mpsc::channel();
    let t = Arc::clone(&trees);
    let reader = thread::spawn(move || {
        let got = t.token_tree("m");
        let _ = done_tx.send(got);
    });

    let got = done_rx
        .recv_timeout(Duration::from_secs(5))
        .expect("token_tree hit blocked while standing mutex was held");
    drop(_held_mutex);
    reader.join().unwrap();

    assert!(Arc::ptr_eq(&got, &expected));
    let listed = trees.trees_for(Some("m"));
    let all = trees.trees_for(None);
    assert_eq!(listed.len(), 1);
    assert!(Arc::ptr_eq(&listed[0], &expected));
    assert_eq!(all.len(), 1);
    assert!(Arc::ptr_eq(&all[0], &expected));
}

#[test]
fn retire_if_unused_fences_token_tree_hits_during_still_in_force() {
    let spec = Arc::new(sized(1 << 20, 3_600));
    let now = Instant::now();

    // True path: a concurrent `token_tree` hit during `still_in_force()` must wait for retirement
    // and receive a fresh tree rather than the old tree being detached.
    let trees = Arc::new(SentTrees::default());
    let copies = trees.for_copies();
    let old = copies.token_tree("m");
    filled(&old);
    let old_weak = Arc::downgrade(&old);
    drop(old);
    assert_eq!(old_weak.strong_count(), 2);

    let (in_check_tx, in_check_rx) = mpsc::channel();
    let (go_tx, go_rx) = mpsc::channel();
    let (pass_tx, pass_rx) = mpsc::channel();
    let t_retire = Arc::clone(&trees);
    let spec_retire = Arc::clone(&spec);
    let retiree = thread::spawn(move || {
        let pass = t_retire.due_all(&spec_retire, None, now, || {
            let _ = in_check_tx.send(());
            go_rx
                .recv_timeout(Duration::from_secs(5))
                .expect("release retire");
            true
        });
        let _ = pass_tx.send(pass);
    });
    in_check_rx
        .recv_timeout(Duration::from_secs(5))
        .expect("entered still_in_force");
    assert!(
        copies.models_read.load().is_empty(),
        "models_read must be fenced empty during still_in_force"
    );

    let (ready_tx, ready_rx) = mpsc::channel();
    let (got_tx, got_rx) = mpsc::channel();
    let c_reader = Arc::clone(&copies);
    let reader = thread::spawn(move || {
        let _ = ready_tx.send(());
        let got = c_reader.token_tree("m");
        let _ = got_tx.send(got);
    });
    ready_rx
        .recv_timeout(Duration::from_secs(5))
        .expect("reader started");
    assert!(
        got_rx.recv_timeout(Duration::from_millis(20)).is_err(),
        "token_tree hit must fence on standing while still_in_force runs"
    );

    let _ = go_tx.send(());
    let pass = pass_rx
        .recv_timeout(Duration::from_secs(5))
        .expect("due_all finished")
        .expect("retired tree due");
    let fresh = got_rx
        .recv_timeout(Duration::from_secs(5))
        .expect("reader unblocked after retire");
    retiree.join().unwrap();
    reader.join().unwrap();

    assert_eq!(fresh.total_token_size(), 0, "reader must get a fresh tree");
    assert_eq!(
        old_weak.strong_count(),
        1,
        "retiring must keep the old tree alive for Pass rather than dropping it inline"
    );
    pass.run();
    assert_eq!(old_weak.strong_count(), 0);

    // False path: when `still_in_force()` returns false, both `token_tree` and `forget_workers`
    // serialize on `standing`, see the restored live tree, and do not miss it on an empty snapshot.
    let trees = Arc::new(SentTrees::default());
    let copies = trees.for_copies();
    let live = copies.token_tree("m");
    filled(&live);

    let (in_check_tx, in_check_rx) = mpsc::channel();
    let (go_tx, go_rx) = mpsc::channel();
    let t_check = Arc::clone(&trees);
    let spec_check = Arc::clone(&spec);
    let checker = thread::spawn(move || {
        let pass = t_check.due_all(&spec_check, None, now, || {
            let _ = in_check_tx.send(());
            go_rx
                .recv_timeout(Duration::from_secs(5))
                .expect("release false check");
            false
        });
        assert!(pass.is_none());
    });
    in_check_rx
        .recv_timeout(Duration::from_secs(5))
        .expect("entered false still_in_force");
    assert!(copies.models_read.load().is_empty());

    let (got_tx, got_rx) = mpsc::channel();
    let c_reader = Arc::clone(&copies);
    let reader = thread::spawn(move || {
        let _ = got_tx.send(c_reader.token_tree("m"));
    });
    let (forgot_tx, forgot_rx) = mpsc::channel();
    let t_forget = Arc::clone(&trees);
    let forgetter = thread::spawn(move || {
        t_forget.forget_workers(&[A], Some("m"));
        let _ = forgot_tx.send(());
    });
    assert!(got_rx.recv_timeout(Duration::from_millis(20)).is_err());

    let _ = go_tx.send(());
    let got = got_rx
        .recv_timeout(Duration::from_secs(5))
        .expect("reader received restored live tree");
    forgot_rx
        .recv_timeout(Duration::from_secs(5))
        .expect("forget_workers completed");
    checker.join().unwrap();
    reader.join().unwrap();
    forgetter.join().unwrap();

    assert!(Arc::ptr_eq(&got, &live));
    assert!(copies
        .models_read
        .load()
        .get("m")
        .is_some_and(|tree| Arc::ptr_eq(tree, &live)));
    assert_eq!(held(&live, A), 0, "forget_workers must not miss live tree");
    assert_eq!(held(&live, B), 4);
}

#[test]
fn cold_miss_shares_arc_str_keys_across_snapshots() {
    let trees = SentTrees::default();
    let _ = trees.token_tree("first");
    let first_key = Arc::clone(
        trees
            .models_read
            .load()
            .keys()
            .next()
            .expect("first key stored"),
    );

    let _ = trees.token_tree("second");
    let read = trees.models_read.load();
    let (read_key, _) = read.get_key_value("first").expect("first key in snapshot");
    assert!(
        Arc::ptr_eq(read_key, &first_key),
        "cold miss must share existing Arc<str> keys without reallocating them"
    );
    let standing = trees.standing.lock();
    let (standing_key, _) = standing
        .models
        .get_key_value("first")
        .expect("first key in standing");
    assert!(Arc::ptr_eq(standing_key, &first_key));
}

#[test]
fn reset_and_retire_defer_tree_drop_to_pass_even_with_pinned_reader() {
    let spec = sized(1 << 20, 3_600);
    let now = Instant::now();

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
            let mut seen: [Option<(u64, Arc<TokenTree>)>; 4] = Default::default();
            for iter in 0..400usize {
                let slot = iter % 4;
                let model = match slot {
                    0 => "m",
                    1 => "n",
                    2 => "hot",
                    _ => "shared",
                };
                let g_before = t.generation();
                assert!(g_before >= last_gen);
                let tree = t.token_tree(model);
                let g_after = t.generation();
                assert!(g_after >= g_before);
                last_gen = g_after;
                if let Some((prev_after_g, prev_tree)) = &seen[slot] {
                    if g_before > *prev_after_g {
                        assert!(
                            !Arc::ptr_eq(&tree, prev_tree),
                            "token_tree returned pre-reset tree for {model} after generation {prev_after_g} -> {g_before}"
                        );
                    }
                }
                seen[slot] = Some((g_after, Arc::clone(&tree)));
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
        match done_rx.recv_timeout(Duration::from_secs(10)) {
            Ok(()) => {}
            Err(mpsc::RecvTimeoutError::Disconnected) => break,
            Err(mpsc::RecvTimeoutError::Timeout) => {
                for h in handles {
                    if h.is_finished() {
                        h.join().unwrap();
                    }
                }
                panic!("mixed SentTrees concurrency workload deadlocked");
            }
        }
    }
    for h in handles {
        h.join().unwrap();
    }

    // Verify exact 1:1 parity between `standing.models` and `models_read` before resetting.
    for t in [&trees, &copies] {
        let s = t.standing.lock();
        let read = t.models_read.load();
        assert_eq!(read.len(), s.models.len());
        for (model, kept) in &s.models {
            assert!(
                read.get(model)
                    .is_some_and(|tree| Arc::ptr_eq(tree, &kept.tree)),
                "models_read diverged from standing.models for {model}"
            );
        }
    }

    trees.reset();
    let drain_now = base + Duration::from_secs(1_000);
    if let Some(pass) = trees.due_all(&spec, None, drain_now, || true) {
        pass.run();
    }
    assert_eq!(trees.models(), 0);
    assert_eq!(copies.models(), 0);
    assert!(trees.models_read.load().is_empty());
    assert!(copies.models_read.load().is_empty());
}

#[test]
fn retire_if_unused_restores_models_read_if_still_in_force_panics() {
    let spec = sized(1 << 20, 3_600);
    let now = Instant::now();
    let trees = Arc::new(SentTrees::default());
    let copies = trees.for_copies();
    let live = copies.token_tree("existing");
    filled(&live);

    let panicked = catch_unwind(AssertUnwindSafe(|| {
        let _ = trees.due_all(&spec, None, now, || panic!("still_in_force panic"));
    }));
    assert!(panicked.is_err());
    assert_eq!(copies.generation(), 0);
    assert!(
        copies
            .models_read
            .load()
            .get("existing")
            .is_some_and(|tree| Arc::ptr_eq(tree, &live)),
        "models_read must be restored if still_in_force panics"
    );

    // Wait-free read path must still work under a held standing mutex after the caught panic.
    let _held_mutex = copies.standing.lock();
    let (done_tx, done_rx) = mpsc::channel();
    let c_reader = Arc::clone(&copies);
    let reader = thread::spawn(move || {
        let _ = done_tx.send(c_reader.token_tree("existing"));
    });
    let hit = done_rx
        .recv_timeout(Duration::from_secs(5))
        .expect("token_tree hit blocked on standing after caught panic");
    drop(_held_mutex);
    reader.join().unwrap();
    assert!(Arc::ptr_eq(&hit, &live));

    // A later insert must keep models_read in 1:1 parity with standing.models.
    let newer = copies.token_tree("after_panic");
    let standing = copies.standing.lock();
    let read = copies.models_read.load();
    assert_eq!(read.len(), 2);
    assert_eq!(standing.models.len(), 2);
    assert!(read
        .get("existing")
        .is_some_and(|tree| Arc::ptr_eq(tree, &live)));
    assert!(read
        .get("after_panic")
        .is_some_and(|tree| Arc::ptr_eq(tree, &newer)));
}

#[test]
fn reset_clears_models_read_before_publishing_new_generation() {
    let trees = Arc::new(SentTrees::default());
    let spec = sized(1 << 20, 3_600);
    let now = Instant::now();

    for round in 0..1_000usize {
        let pre = trees.token_tree("m");
        let post_gen = trees.generation() + 1;
        let start = Barrier::new(5);
        let done = AtomicBool::new(false);
        thread::scope(|scope| {
            let t = &trees;
            let b = &start;
            let d = &done;
            let pre_ref = &pre;
            for _ in 0..4 {
                scope.spawn(move || {
                    b.wait();
                    while t.generation() < post_gen && !d.load(Ordering::Acquire) {
                        std::hint::spin_loop();
                    }
                    assert!(
                        t.generation() >= post_gen,
                        "round {round}: reset did not advance generation to {post_gen}"
                    );
                    let seen = t.token_tree("m");
                    assert!(
                        !Arc::ptr_eq(&seen, pre_ref),
                        "round {round}: observed generation >= {post_gen} but token_tree returned pre-reset tree"
                    );
                });
            }
            scope.spawn(move || {
                b.wait();
                t.reset();
                d.store(true, Ordering::Release);
            });
        });
        if round % 128 == 127 {
            if let Some(pass) = trees.due(&spec, now) {
                pass.run();
            }
        }
    }
}

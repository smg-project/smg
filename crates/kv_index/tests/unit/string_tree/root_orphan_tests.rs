use super::*;

struct SetDoneOnDrop<'a>(&'a AtomicBool);

impl Drop for SetDoneOnDrop<'_> {
    fn drop(&mut self) {
        self.0.store(true, Ordering::Release);
    }
}

fn live_non_root_chars(tree: &Tree, tenant_id: &TenantId) -> usize {
    let mut sum = 0usize;
    let mut stack = vec![Arc::clone(&tree.root)];
    while let Some(node) = stack.pop() {
        if !Arc::ptr_eq(&node, &tree.root)
            && node
                .tenant_last_access_time
                .contains_key(tenant_id.as_ref())
        {
            sum += node.text.read().char_count() + NODE_WEIGHT;
        }
        for child in &node.children {
            stack.push(Arc::clone(child.value()));
        }
    }
    sum
}

#[test]
fn drop_count_at_zero_clears_root_row_and_prevents_empty_prefix_match() {
    let tree = Tree::new();
    let t0_name = "root_orphan_zero_t0";
    let t0 = tenant(t0_name);
    let t0_key = intern_tenant(t0_name);

    tree.insert_text("prompt", t0_name);
    tree.evict_by_tenant(&t0, 0);
    assert_eq!(tree.tenant_char_size(&t0), 0);
    assert!(tree.root.tenant_last_access_time.contains_key(&t0_key));
    assert!(tree.tenant_char_count.contains_key(&t0_key));
    assert!(tree.root_tenants.contains(t0_key.slot()));
    assert_eq!(
        tree.match_prefix_with_counts("unmatched").tenant.as_ref(),
        t0_name,
        "warm root last_tenant cache before dropping zero count"
    );

    tree.drop_count_at_zero(&t0);

    assert!(!tree.tenant_char_count.contains_key(&t0_key));
    assert!(!tree.root_tenants.contains(t0_key.slot()));
    assert!(
        !tree.root.tenant_last_access_time.contains_key(&t0_key),
        "drop_count_at_zero must not leave an orphaned root row after dropping the count row"
    );
    assert_eq!(
        tree.match_prefix_with_counts("unmatched").tenant.as_ref(),
        "empty",
        "purged tenant must not remain as an empty-prefix root match"
    );

    tree.insert_text("prompt", t0_name);
    let expected = "prompt".len() + NODE_WEIGHT;
    tree.drop_count_at_zero(&t0);
    assert_eq!(tree.tenant_char_size(&t0), expected);
    assert!(tree.root.tenant_last_access_time.contains_key(&t0_key));
    assert!(tree.root_tenants.contains(t0_key.slot()));

    assert_eq!(tree.remove_tenant_from_node(&tree.root, &t0), 0);
    tree.drop_count_at_zero(&t0);
    assert_eq!(tree.tenant_char_size(&t0), expected);
    assert!(!tree.root.tenant_last_access_time.contains_key(&t0_key));
    assert!(!tree.root_tenants.contains(t0_key.slot()));

    tree.evict_by_tenant(&t0, 0);
    tree.tenant_char_count.insert(t0_key.clone().into(), 0);
    tree.root_tenants.insert(t0_key.slot());
    tree.drop_count_at_zero(&t0);
    assert!(!tree.tenant_char_count.contains_key(&t0_key));
    assert!(!tree.root.tenant_last_access_time.contains_key(&t0_key));
    assert!(!tree.root_tenants.contains(t0_key.slot()));
}

#[test]
fn remove_tenant_all_clears_root_row_recreated_between_root_strip_and_drop_count() {
    let tree = Tree::new();
    let t0_name = "root_orphan_det_t0";
    let t0 = tenant(t0_name);
    let t0_key = intern_tenant(t0_name);

    tree.insert_text("alpha", t0_name);
    tree.insert_text("beta", t0_name);
    let beta = Arc::clone(tree.root.children.get(&'b').unwrap().value());
    let done = AtomicBool::new(false);

    thread::scope(|scope| {
        let beta_guard = beta.text.write();
        let purger = scope.spawn(|| {
            let _worker_done = SetDoneOnDrop(&done);
            tree.remove_tenant_all(&t0);
        });

        let stripped = wait_until(|| {
            !tree.root.tenant_last_access_time.contains_key(&t0_key) || done.load(Ordering::Acquire)
        });
        assert!(
            stripped && !tree.root.tenant_last_access_time.contains_key(&t0_key),
            "remove_tenant_all never stripped the initial root row before timeout"
        );

        ensure_root_rows(
            &tree.root_tenants,
            &tree.root.tenant_last_access_time,
            &tree.tenant_char_count,
            &t0_key,
        );
        assert!(tree.root.tenant_last_access_time.contains_key(&t0_key));

        drop(beta_guard);
        purger.join().unwrap();
    });

    assert_eq!(tree.tenant_char_size(&t0), 0);
    assert!(!tree.tenant_char_count.contains_key(&t0_key));
    assert!(!tree.root_tenants.contains(t0_key.slot()));
    assert!(
        !tree.root.tenant_last_access_time.contains_key(&t0_key),
        "remove_tenant_all must not orphan a root row recreated before drop_count_at_zero"
    );
    assert_eq!(
        tree.match_prefix_with_counts("unseen").tenant.as_ref(),
        "empty"
    );

    // Delayed non-empty insert finishing after `drop_count_at_zero` must restore root + bitset
    // across new-leaf (`add_tenant_chars`), existing-node (`attach_end`), and split (`add_tenant_chars`).
    for (suffix, setup_other) in [
        ("gamma", None),
        ("shared_leaf", Some("shared_leaf")),
        ("shared_branch_new", Some("shared_branch_old")),
    ] {
        let tree = Tree::new();
        let other = "root_orphan_other";
        if let Some(seed) = setup_other {
            tree.insert_text(seed, other);
        }
        tree.insert_text("alpha", t0_name);
        tree.insert_text("beta", t0_name);
        let beta = Arc::clone(tree.root.children.get(&'b').unwrap().value());
        let done = AtomicBool::new(false);

        thread::scope(|scope| {
            let beta_guard = beta.text.write();
            let purger = scope.spawn(|| {
                let _worker_done = SetDoneOnDrop(&done);
                tree.remove_tenant_all(&t0);
            });

            let stripped = wait_until(|| {
                !tree.root.tenant_last_access_time.contains_key(&t0_key)
                    || done.load(Ordering::Acquire)
            });
            assert!(
                stripped && !tree.root.tenant_last_access_time.contains_key(&t0_key),
                "remove_tenant_all never stripped root row ({suffix})"
            );

            ensure_root_rows(
                &tree.root_tenants,
                &tree.root.tenant_last_access_time,
                &tree.tenant_char_count,
                &t0_key,
            );
            drop(beta_guard);
            purger.join().unwrap();
        });

        assert!(!tree.tenant_char_count.contains_key(&t0_key));
        assert!(!tree.root.tenant_last_access_time.contains_key(&t0_key));
        assert!(!tree.root_tenants.contains(t0_key.slot()));

        tree.insert_from(suffix, None, t0_key.clone(), Naming::None, None);

        let expected = live_non_root_chars(&tree, &t0);
        assert!(
            expected > 0,
            "surviving insert must retain chars ({suffix})"
        );
        assert_eq!(tree.tenant_char_size(&t0), expected);
        assert!(
            tree.root.tenant_last_access_time.contains_key(&t0_key),
            "delayed first credit must restore root row ({suffix})"
        );
        assert!(
            tree.root_tenants.contains(t0_key.slot()),
            "delayed first credit must restore root_tenants bit ({suffix})"
        );
        if setup_other.is_none() {
            assert_eq!(
                tree.match_prefix_with_counts("unseen").tenant.as_ref(),
                t0_name,
                "unrelated lookup must match surviving live tenant ({suffix})"
            );
        }
    }
}

#[test]
fn delayed_credit_and_attach_with_count_preserve_root_invariants() {
    let tree = Tree::new();
    let t0_name = "root_orphan_guard_t0";
    let t0 = tenant(t0_name);
    let t0_key = intern_tenant(t0_name);

    tree.insert_text("shared", "root_orphan_guard_other");
    let shared = Arc::clone(tree.root.children.get(&'s').unwrap().value());

    tree.tenant_char_count.insert(t0_key.clone().into(), 0);
    assert!(!tree.attach_with_count(&t0_key, 10, || false));
    assert!(!tree.tenant_char_count.contains_key(&t0_key));
    assert!(!tree.root.tenant_last_access_time.contains_key(&t0_key));
    assert!(!tree.root_tenants.contains(t0_key.slot()));

    tree.tenant_char_count.insert(t0_key.clone().into(), 7);
    assert!(!tree.attach_with_count(&t0_key, 10, || false));
    assert_eq!(tree.tenant_char_size(&t0), 7);
    assert!(!tree.root.tenant_last_access_time.contains_key(&t0_key));
    tree.tenant_char_count.remove(&t0_key);

    assert!(!tree.attach_with_count(&t0_key, 10, || false));
    assert!(!tree.tenant_char_count.contains_key(&t0_key));
    tree.root.tenant_last_access_time.insert(t0_key.clone(), 0);
    assert!(!tree.attach_with_count(&t0_key, 10, || false));
    assert_eq!(tree.tenant_char_count.get(&t0_key).map(|v| *v), Some(0));
    assert!(!tree.attach_with_count(&t0_key, 10, || false));
    assert_eq!(tree.tenant_char_count.get(&t0_key).map(|v| *v), Some(0));
    tree.root.tenant_last_access_time.remove(&t0_key);
    tree.tenant_char_count.remove(&t0_key);

    assert!(tree.attach_counted(&shared, &t0_key, "shared".len() + NODE_WEIGHT, 1));
    assert!(tree.root.tenant_last_access_time.contains_key(&t0_key));
    assert!(tree.root_tenants.contains(t0_key.slot()));
    assert_eq!(tree.tenant_char_size(&t0), "shared".len() + NODE_WEIGHT);

    assert_eq!(tree.remove_tenant_from_node(&tree.root, &t0), 0);
    assert!(!tree.root.tenant_last_access_time.contains_key(&t0_key));
    assert!(!tree.root_tenants.contains(t0_key.slot()));
    assert!(tree.attach_with_count(&t0_key, 4, || true));
    assert!(tree.root.tenant_last_access_time.contains_key(&t0_key));
    assert!(tree.root_tenants.contains(t0_key.slot()));
    assert_eq!(tree.tenant_char_size(&t0), "shared".len() + NODE_WEIGHT + 4);

    assert_eq!(tree.remove_tenant_from_node(&tree.root, &t0), 0);
    tree.add_tenant_chars(&t0_key, 5);
    assert!(tree.root.tenant_last_access_time.contains_key(&t0_key));
    assert!(tree.root_tenants.contains(t0_key.slot()));
    assert_eq!(tree.tenant_char_size(&t0), "shared".len() + NODE_WEIGHT + 9);
}

#[test]
fn two_concurrent_attaches_and_remove_tenant_all_never_resurrect_zero_root_row() {
    let t_name = "root_orphan_two_attach_t";
    let u_name = "root_orphan_two_attach_u";
    let t = tenant(t_name);
    let t_key = intern_tenant(t_name);

    // Deterministic zero-speculative-precredit proof: while `attach_counted`/`attach_end` is
    // blocked on `node.tenant_last_access_time`, `tenant_char_count` is already locked and
    // `total_char_size` has NOT been speculatively credited.
    for use_attach_end in [false, true] {
        let tree = Tree::new();
        tree.insert_text("shared_node", u_name);
        let node = Arc::clone(tree.root.children.get(&'s').unwrap().value());
        let size = "shared_node".len() + NODE_WEIGHT;
        let base_total = tree.total_char_size();
        ensure_root_rows(
            &tree.root_tenants,
            &tree.root.tenant_last_access_time,
            &tree.tenant_char_count,
            &t_key,
        );
        thread::scope(|scope| {
            let hold_node = node.tenant_last_access_time.read_lock();
            let tr = &tree;
            let target = &node;
            let tk = &t_key;
            let worker = scope.spawn(move || {
                if use_attach_end {
                    tr.attach_end(target, tk, size, 1);
                } else {
                    tr.attach_counted(target, tk, size, 1);
                }
            });
            assert!(
                wait_until(|| node.tenant_last_access_time.is_write_locked()),
                "use_attach_end={use_attach_end}: worker never reached node tenant write lock"
            );
            assert_eq!(
                tree.total_char_size(),
                base_total,
                "use_attach_end={use_attach_end}: must not speculatively credit before attach"
            );
            assert!(
                tree.tenant_char_count.try_get_mut(&t_key).is_locked(),
                "use_attach_end={use_attach_end}: attach must hold tenant_char_count shard lock"
            );
            drop(hold_node);
            worker.join().unwrap();
        });
        assert_eq!(tree.tenant_char_size(&t), size);
        assert!(tree.root.tenant_last_access_time.contains_key(&t_key));
        assert!(tree.root_tenants.contains(t_key.slot()));
    }

    for use_attach_end in [false, true] {
        for _ in 0..256 {
            let tree = Tree::new();
            tree.insert_text("shared_node", u_name);
            let node = Arc::clone(tree.root.children.get(&'s').unwrap().value());
            let size = "shared_node".len() + NODE_WEIGHT;
            ensure_root_rows(
                &tree.root_tenants,
                &tree.root.tenant_last_access_time,
                &tree.tenant_char_count,
                &t_key,
            );
            let barrier = Barrier::new(3);
            thread::scope(|scope| {
                for _ in 0..2 {
                    let tr = &tree;
                    let target = &node;
                    let tk = &t_key;
                    let b = &barrier;
                    scope.spawn(move || {
                        b.wait();
                        if use_attach_end {
                            tr.attach_end(target, tk, size, 1);
                        } else {
                            tr.attach_counted(target, tk, size, 1);
                        }
                    });
                }
                barrier.wait();
                tree.remove_tenant_all(&t);
            });

            let in_root = tree.root.tenant_last_access_time.contains_key(&t_key);
            let in_counts = tree.tenant_char_count.contains_key(&t_key);
            let in_bitset = tree.root_tenants.contains(t_key.slot());
            let counted = tree.tenant_char_size(&t);
            let actual = live_non_root_chars(&tree, &t);
            assert_eq!(counted, actual);
            assert!(!(in_root && !in_counts));
            assert!(!(counted > 0 && (!in_root || !in_bitset)));
            assert!(!(in_bitset && (!in_root || !in_counts)));
            if actual == 0 {
                assert!(
                    !in_root && !in_counts && !in_bitset,
                    "purged attach race leaked zero/root row (use_attach_end={use_attach_end}): in_root={in_root}, in_counts={in_counts}, in_bitset={in_bitset}"
                );
            }
        }
    }

    for round in 0..1_000 {
        let tree = Tree::new();
        tree.insert_text("shared_prefix", u_name);
        if round % 2 == 0 {
            tree.insert_text("shared_prefix", t_name);
        }
        let barrier = Barrier::new(3);
        thread::scope(|scope| {
            for idx in 0..2 {
                let tr = &tree;
                let b = &barrier;
                scope.spawn(move || {
                    b.wait();
                    let prompt = if idx == 0 {
                        "shared_prefix"
                    } else {
                        "shared_prefix_ext"
                    };
                    let _ = tr.match_and_insert_with(prompt, |_| Some(t_name));
                });
            }
            barrier.wait();
            tree.remove_tenant_all(&t);
        });

        let in_root = tree.root.tenant_last_access_time.contains_key(&t_key);
        let in_counts = tree.tenant_char_count.contains_key(&t_key);
        let in_bitset = tree.root_tenants.contains(t_key.slot());
        let counted = tree.tenant_char_size(&t);
        let actual = live_non_root_chars(&tree, &t);
        assert_eq!(counted, actual, "round={round}");
        assert!(!(in_root && !in_counts), "orphan at round={round}");
        assert!(
            !(counted > 0 && (!in_root || !in_bitset)),
            "missing root at round={round}"
        );
        assert!(
            !(in_bitset && (!in_root || !in_counts)),
            "stale bit at round={round}"
        );
        if actual == 0 {
            assert!(
                !in_root && !in_counts && !in_bitset,
                "fused 2-attach + purge leaked zero/root row at round={round}: in_root={in_root}, in_counts={in_counts}, in_bitset={in_bitset}"
            );
        }
    }
}

#[test]
fn eviction_and_purge_with_delayed_insert_never_leave_undebited_node_or_zero_root() {
    let t_name = "root_orphan_evict_t";
    let t = tenant(t_name);
    let t_key = intern_tenant(t_name);

    // 1. Atomic remove+debit: holding `tenant_char_count` prevents `evict_idle`, `evict_by_tenant`
    // (`evict_tenant_entries`), and `evict_tenant_by_size` from removing `L1` ahead of debit.
    for mode in 0..3 {
        let tree = Tree::new();
        tree.insert_text("old_leaf", t_name);
        let l1 = Arc::clone(tree.root.children.get(&'o').unwrap().value());
        let chars_l1 = "old_leaf".len() + NODE_WEIGHT;
        let cutoff = Tree::next_stamp();

        thread::scope(|scope| {
            let count_guard = tree.tenant_char_count.get_mut(&t_key).unwrap();
            let evictor = scope.spawn(|| match mode {
                0 => tree.evict_idle(cutoff),
                1 => tree.evict_tenant_entries(&t, chars_l1),
                _ => tree.evict_tenant_by_size(0),
            });
            assert!(
                wait_until(|| l1.text.try_write().is_none()),
                "mode={mode}: eviction never acquired l1.text.read() before count lock"
            );
            assert!(
                l1.tenant_last_access_time.contains_key(&t_key),
                "mode={mode}: eviction removed node before acquiring count lock"
            );
            assert_eq!(*count_guard, chars_l1);
            drop(count_guard);
            evictor.join().unwrap();
        });

        assert_eq!(tree.tenant_char_size(&t), 0);
        assert_eq!(live_non_root_chars(&tree, &t), 0);
    }

    let tree = Tree::new();
    tree.insert_text("stay_at_cutoff", t_name);
    let stay = Arc::clone(tree.root.children.get(&'s').unwrap().value());
    let cutoff = Tree::next_stamp();
    thread::scope(|scope| {
        let count_guard = tree.tenant_char_count.get_mut(&t_key).unwrap();
        let evictor = scope.spawn(|| tree.evict_idle(cutoff));
        assert!(wait_until(|| stay.text.try_write().is_none()));
        stay.tenant_last_access_time.upsert_max(&t_key, cutoff);
        drop(count_guard);
        evictor.join().unwrap();
    });
    assert!(
        stay.tenant_last_access_time.contains_key(&t_key),
        "evict_idle must keep a node refreshed to stamp == cutoff"
    );

    // 2. Predicate false and missing count-row fallback in `remove_and_debit_node_if`.
    let tree = Tree::new();
    tree.insert_text("keep_me", t_name);
    let node = Arc::clone(tree.root.children.get(&'k').unwrap().value());
    let keep_chars = "keep_me".len() + NODE_WEIGHT;
    assert_eq!(tree.remove_and_debit_node_if(&node, &t, |_| false), 0);
    assert!(node.tenant_last_access_time.contains_key(&t_key));
    assert_eq!(tree.tenant_char_size(&t), keep_chars);
    tree.tenant_char_count.remove(&t_key);
    assert_eq!(
        tree.remove_and_debit_node_if(&node, &t, |_| true),
        keep_chars
    );
    assert!(!node.tenant_last_access_time.contains_key(&t_key));

    // 3. 3-thread race: eviction (`evict_idle`/`evict_by_tenant`/`evict_tenant_by_size`) +
    // `remove_tenant_all` + non-empty insert across 900 rounds.
    for round in 0..900 {
        let tree = Tree::new();
        tree.insert_text("old_leaf", t_name);
        let cutoff = Tree::next_stamp();
        let barrier = Barrier::new(3);
        thread::scope(|scope| {
            let tr1 = &tree;
            let t1 = &t;
            let b1 = &barrier;
            scope.spawn(move || {
                b1.wait();
                match round % 3 {
                    0 => tr1.evict_idle(cutoff),
                    1 => tr1.evict_by_tenant(t1, 0),
                    _ => tr1.evict_tenant_by_size(0),
                }
            });
            let tr2 = &tree;
            let b2 = &barrier;
            scope.spawn(move || {
                b2.wait();
                tr2.insert_text("new_leaf", t_name);
            });
            barrier.wait();
            tree.remove_tenant_all(&t);
        });

        let in_root = tree.root.tenant_last_access_time.contains_key(&t_key);
        let in_counts = tree.tenant_char_count.contains_key(&t_key);
        let in_bitset = tree.root_tenants.contains(t_key.slot());
        let counted = tree.tenant_char_size(&t);
        let actual = live_non_root_chars(&tree, &t);
        assert_eq!(counted, actual, "round={round}");
        assert!(!(in_root && !in_counts), "orphan at round={round}");
        assert!(
            !(counted > 0 && (!in_root || !in_bitset)),
            "missing root at round={round}"
        );
        assert!(
            !(in_bitset && (!in_root || !in_counts)),
            "stale bit at round={round}"
        );
        if round % 3 == 0 && actual == 0 {
            assert!(
                !in_counts && !in_root && !in_bitset,
                "evict_idle + purge leaked zero/root row at round={round}"
            );
        }
    }
}

#[test]
fn from_snapshot_restores_root_only_tenant_count_row_and_bitset() {
    let t_name = "root_orphan_snap_root_only";
    let t = tenant(t_name);
    let t_key = intern_tenant(t_name);

    let tree = Tree::new();
    tree.insert_text("", t_name);
    let snap = tree.snapshot();

    let assert_root_only_invariants = |label: &str, target: &Tree| {
        assert!(
            target.root.tenant_last_access_time.contains_key(&t_key),
            "{label}: missing root row"
        );
        assert_eq!(
            target.tenant_char_count.get(&t_key).map(|v| *v),
            Some(0),
            "{label}: missing zero count row"
        );
        assert!(
            target.root_tenants.contains(t_key.slot()),
            "{label}: missing root_tenants bit"
        );
        assert_eq!(
            target.get_tenant_char_count(),
            target.get_used_size_per_tenant(),
            "{label}: count map mismatch"
        );
        target.remove_tenant_all(&t);
        assert!(!target.tenant_char_count.contains_key(&t_key));
        assert!(!target.root.tenant_last_access_time.contains_key(&t_key));
        assert!(!target.root_tenants.contains(t_key.slot()));
    };

    assert_root_only_invariants("from_snapshot", &Tree::from_snapshot(&snap));

    let merged_snap = Tree::new();
    merged_snap.merge_snapshot(&snap);
    assert_root_only_invariants("merge_snapshot", &merged_snap);

    let merged_tree = Tree::new();
    merged_tree.merge_tree(&tree);
    assert_root_only_invariants("merge_tree", &merged_tree);
}

#[test]
fn bystander_split_does_not_resurrect_off_root_tenant_or_leak_zero_count() {
    let a_name = "root_orphan_departing_a";
    let b_name = "root_orphan_bystander_b";
    let a = tenant(a_name);
    let a_key = intern_tenant(a_name);

    let tree = Tree::new();
    tree.insert_text("hello", a_name);
    assert_eq!(tree.remove_tenant_from_node(&tree.root, &a), 0);
    tree.insert_text("help", b_name);
    assert!(
        !tree.root.tenant_last_access_time.contains_key(&a_key),
        "bystander insert_text split must not resurrect off-root tenant onto root"
    );
    assert!(!tree.root_tenants.contains(a_key.slot()));
    tree.evict_by_tenant(&a, 0);
    assert!(!tree.tenant_char_count.contains_key(&a_key));
    assert!(!tree.root.tenant_last_access_time.contains_key(&a_key));
    assert!(!tree.root_tenants.contains(a_key.slot()));
    assert_eq!(
        tree.match_prefix_with_counts("unseen").tenant.as_ref(),
        b_name
    );

    let tree = Tree::new();
    tree.insert_text("hello", a_name);
    assert_eq!(tree.remove_tenant_from_node(&tree.root, &a), 0);
    let remote = Tree::new();
    remote.insert_text("help", b_name);
    tree.merge_tree(&remote);
    assert!(
        !tree.root.tenant_last_access_time.contains_key(&a_key),
        "bystander merge_tree split must not resurrect off-root tenant onto root"
    );
    assert!(!tree.root_tenants.contains(a_key.slot()));
    tree.evict_by_tenant(&a, 0);
    assert!(!tree.tenant_char_count.contains_key(&a_key));
    assert!(!tree.root.tenant_last_access_time.contains_key(&a_key));
    assert!(!tree.root_tenants.contains(a_key.slot()));

    let tree = Tree::new();
    tree.insert_text("hello", a_name);
    assert_eq!(tree.remove_tenant_from_node(&tree.root, &a), 0);
    tree.insert_from("hel", None, a_key.clone(), Naming::None, None);
    assert!(
        tree.root.tenant_last_access_time.contains_key(&a_key),
        "strict-prefix self-split must restore root row for the inserting tenant"
    );
    assert!(tree.root_tenants.contains(a_key.slot()));
}

#[test]
fn shared_leaf_eviction_holds_count_lock_across_vacant_path_and_never_inflates() {
    let a_name = "root_orphan_shared_a";
    let b_name = "root_orphan_shared_b";
    let a = tenant(a_name);
    let a_key = intern_tenant(a_name);

    let tree = Tree::new();
    tree.insert_text("shared_leaf", a_name);
    tree.insert_text("shared_leaf", b_name);
    let leaf = Arc::clone(tree.root.children.get(&'s').unwrap().value());
    let leaf_chars = "shared_leaf".len() + NODE_WEIGHT;
    tree.remove_tenant_all(&a);
    assert!(!tree.tenant_char_count.contains_key(&a_key));

    thread::scope(|scope| {
        let hold_leaf = leaf.tenant_last_access_time.read_lock();
        let tr = &tree;
        let target = &leaf;
        let a_ref = &a;
        let worker = scope.spawn(move || tr.remove_and_debit_node(target, a_ref));
        assert!(
            wait_until(|| leaf.tenant_last_access_time.is_write_locked()),
            "remove_and_debit_node never reached leaf tenant write lock on Vacant path"
        );
        assert!(
            tree.tenant_char_count.try_get_mut(&a_key).is_locked(),
            "Vacant path in remove_and_debit_node_if must hold tenant_char_count shard lock across node removal"
        );
        drop(hold_leaf);
        assert_eq!(worker.join().unwrap(), 0);
    });

    for round in 0..600 {
        let tree = Tree::new();
        tree.insert_text("shared_leaf", a_name);
        tree.insert_text("shared_leaf", b_name);
        let cutoff = Tree::next_stamp();
        let barrier = Barrier::new(3);
        thread::scope(|scope| {
            let tr1 = &tree;
            let a1 = &a;
            let b1 = &barrier;
            scope.spawn(move || {
                b1.wait();
                match round % 3 {
                    0 => tr1.evict_idle(cutoff),
                    1 => tr1.evict_tenant_entries(a1, leaf_chars),
                    _ => tr1.evict_tenant_by_size(0),
                }
            });
            let tr2 = &tree;
            let b2 = &barrier;
            scope.spawn(move || {
                b2.wait();
                let _ = tr2.match_and_insert_with("shared_leaf", |_| Some(a_name));
            });
            barrier.wait();
            tree.remove_tenant_all(&a);
        });

        let in_root = tree.root.tenant_last_access_time.contains_key(&a_key);
        let in_counts = tree.tenant_char_count.contains_key(&a_key);
        let in_bitset = tree.root_tenants.contains(a_key.slot());
        let counted = tree.tenant_char_size(&a);
        let actual = live_non_root_chars(&tree, &a);
        let b_actual = live_non_root_chars(&tree, &tenant(b_name));
        assert_eq!(counted, actual, "inflated count at round={round}");
        assert_eq!(
            tree.total_char_size(),
            actual + b_actual,
            "inflated total_char_size at round={round}"
        );
        assert!(!(in_root && !in_counts), "orphan at round={round}");
        assert!(
            !(counted > 0 && (!in_root || !in_bitset)),
            "missing root at round={round}"
        );
        assert!(
            !(in_bitset && (!in_root || !in_counts)),
            "stale bit at round={round}"
        );

        tree.remove_tenant_all(&a);
        assert!(
            !tree.tenant_char_count.contains_key(&a_key),
            "post-purge count leaked at round={round}"
        );
        assert_eq!(tree.total_char_size(), b_actual);
    }
}

#[test]
fn concurrent_insert_and_remove_tenant_all_never_orphans_root_row() {
    const ROUNDS: usize = 4_000;
    let t0_name = "root_orphan_race_t0";
    let t0 = tenant(t0_name);
    let t0_key = intern_tenant(t0_name);

    let mut orphans = 0usize;
    let mut missing_roots = 0usize;
    let mut stale_bits = 0usize;
    let mut count_mismatches = 0usize;
    let mut first_failure = String::new();

    for round in 0..ROUNDS {
        let tree = Tree::new();
        if (round >> 2) & 1 == 0 {
            tree.insert_text("shared_prefix_a", t0_name);
        }
        let barrier = Barrier::new(2);
        thread::scope(|scope| {
            let t = &tree;
            let b = &barrier;
            let t0_ref = &t0;
            scope.spawn(move || {
                b.wait();
                match round % 4 {
                    0 => t.insert_text("", t0_name),
                    1 => t.insert_text("shared_prefix_b", t0_name),
                    2 => {
                        let _ = t.match_and_insert_with("", |_| Some(t0_name));
                    }
                    _ => {
                        let _ = t.match_and_insert_with("shared_prefix_c", |_| Some(t0_name));
                    }
                }
            });
            b.wait();
            t.remove_tenant_all(t0_ref);
        });

        let in_root = tree.root.tenant_last_access_time.contains_key(&t0_key);
        let in_counts = tree.tenant_char_count.contains_key(&t0_key);
        let in_bitset = tree.root_tenants.contains(t0_key.slot());
        let counted = tree.tenant_char_size(&t0);
        let actual = live_non_root_chars(&tree, &t0);
        let total = tree.total_char_size();

        if in_root && !in_counts {
            orphans += 1;
            if first_failure.is_empty() {
                first_failure = format!(
                    "orphan at round={round}: in_root={in_root}, in_counts={in_counts}, in_bitset={in_bitset}, counted={counted}, actual={actual}"
                );
            }
        }
        if counted > 0 && (!in_root || !in_bitset) {
            missing_roots += 1;
            if first_failure.is_empty() {
                first_failure = format!(
                    "missing root at round={round}: in_root={in_root}, in_counts={in_counts}, in_bitset={in_bitset}, counted={counted}, actual={actual}"
                );
            }
        }
        if in_bitset && (!in_root || !in_counts) {
            stale_bits += 1;
            if first_failure.is_empty() {
                first_failure = format!(
                    "stale bit at round={round}: in_root={in_root}, in_counts={in_counts}, in_bitset={in_bitset}"
                );
            }
        }
        if counted != actual || total != actual {
            count_mismatches += 1;
            if first_failure.is_empty() {
                first_failure = format!(
                    "count mismatch at round={round}: counted={counted}, actual={actual}, total={total}"
                );
            }
        }
    }

    assert_eq!(
        (orphans, missing_roots, stale_bits, count_mismatches),
        (0, 0, 0, 0),
        "found orphans={orphans}, missing_roots={missing_roots}, stale_bits={stale_bits}, count_mismatches={count_mismatches} in {ROUNDS} rounds; first: {first_failure}"
    );
}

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
fn delayed_credit_and_zero_count_guard_preserve_root_invariants() {
    let tree = Tree::new();
    let t0_name = "root_orphan_guard_t0";
    let t0 = tenant(t0_name);
    let t0_key = intern_tenant(t0_name);

    tree.insert_text("shared", "root_orphan_guard_other");
    let shared = Arc::clone(tree.root.children.get(&'s').unwrap().value());

    tree.tenant_char_count.insert(t0_key.clone().into(), 0);
    tree.restore_root_row_if_counted(&t0_key);
    assert!(!tree.root.tenant_last_access_time.contains_key(&t0_key));
    assert!(!tree.root_tenants.contains(t0_key.slot()));
    tree.tenant_char_count.remove(&t0_key);

    assert!(tree.attach_counted(&shared, &t0_key, "shared".len() + NODE_WEIGHT, 1));
    assert!(tree.root.tenant_last_access_time.contains_key(&t0_key));
    assert!(tree.root_tenants.contains(t0_key.slot()));
    assert_eq!(tree.tenant_char_size(&t0), "shared".len() + NODE_WEIGHT);

    assert_eq!(tree.remove_tenant_from_node(&tree.root, &t0), 0);
    assert!(!tree.root.tenant_last_access_time.contains_key(&t0_key));
    assert!(!tree.root_tenants.contains(t0_key.slot()));
    tree.add_tenant_chars(&t0_key, 4);
    assert!(tree.root.tenant_last_access_time.contains_key(&t0_key));
    assert!(tree.root_tenants.contains(t0_key.slot()));
    assert_eq!(tree.tenant_char_size(&t0), "shared".len() + NODE_WEIGHT + 4);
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

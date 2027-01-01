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

    // Zero count with live root row: `drop_count_at_zero` must drop count, root row, and bitset.
    tree.insert_text("prompt", t0_name);
    tree.evict_by_tenant(&t0, 0);
    assert_eq!(tree.tenant_char_size(&t0), 0);
    assert!(tree.root.tenant_last_access_time.contains_key(&t0_key));
    assert!(tree.tenant_char_count.contains_key(&t0_key));
    assert!(tree.root_tenants.contains(t0_key.slot()));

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

    // Positive count with root row present: `drop_count_at_zero` must keep all three rows.
    tree.insert_text("prompt", t0_name);
    let expected = "prompt".len() + NODE_WEIGHT;
    tree.drop_count_at_zero(&t0);
    assert_eq!(tree.tenant_char_size(&t0), expected);
    assert!(tree.root.tenant_last_access_time.contains_key(&t0_key));
    assert!(tree.root_tenants.contains(t0_key.slot()));

    // Positive count with root row already stripped (e.g. concurrent eviction before debit):
    // `drop_count_at_zero` must keep the positive count and leave root absent.
    assert_eq!(tree.remove_tenant_from_node(&tree.root, &t0), 0);
    tree.drop_count_at_zero(&t0);
    assert_eq!(tree.tenant_char_size(&t0), expected);
    assert!(!tree.root.tenant_last_access_time.contains_key(&t0_key));
    assert!(!tree.root_tenants.contains(t0_key.slot()));

    // Zero count with root row already absent: `drop_count_at_zero` still clears count and bitset.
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
        let _scope_done = SetDoneOnDrop(&done);
        let beta_guard = beta.text.write();
        let purger = scope.spawn(|| {
            let _worker_done = SetDoneOnDrop(&done);
            tree.remove_tenant_all(&t0);
        });

        while tree.root.tenant_last_access_time.contains_key(&t0_key)
            && !done.load(Ordering::Acquire)
        {
            thread::yield_now();
        }
        assert!(
            !tree.root.tenant_last_access_time.contains_key(&t0_key),
            "remove_tenant_all never stripped the initial root row"
        );

        // Interleave a concurrent insert's `ensure_root_rows` before `drop_count_at_zero`.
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
}

#[test]
fn concurrent_insert_and_remove_tenant_all_never_orphans_root_row() {
    const ROUNDS: usize = 4_000;
    let t0_name = "root_orphan_race_t0";
    let t0 = tenant(t0_name);
    let t0_key = intern_tenant(t0_name);

    let mut orphans = 0usize;
    let mut stale_bits = 0usize;
    let mut count_mismatches = 0usize;
    let mut first_failure = String::new();

    for round in 0..ROUNDS {
        let tree = Tree::new();
        if round % 2 == 0 {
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
        (orphans, stale_bits, count_mismatches),
        (0, 0, 0),
        "found orphans={orphans}, stale_bits={stale_bits}, count_mismatches={count_mismatches} in {ROUNDS} rounds; first: {first_failure}"
    );
}

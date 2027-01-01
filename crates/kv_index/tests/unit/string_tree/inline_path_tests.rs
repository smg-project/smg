use std::sync::Barrier;

use super::*;

fn build_hops(tree: &Tree, hops: usize, tenant: &str, branch_prefix: &str) -> String {
    let mut prompt = String::new();
    for h in 0..hops {
        let seg = format!("p{h:02}_");
        let branch = format!("{prompt}{branch_prefix}{h:02}");
        prompt.push_str(&seg);
        tree.insert_text(&prompt, tenant);
        tree.insert_text(&branch, tenant);
    }
    prompt
}

fn collect_chain_nodes(tree: &Tree, prompt: &str) -> Vec<NodeRef> {
    let mut nodes = Vec::new();
    let mut current = Arc::clone(&tree.root);
    let mut remaining = prompt;
    while let Some(ch) = remaining.chars().next() {
        let next = Arc::clone(current.children.get(&ch).expect("hop present").value());
        let len = next.text.read().as_str().len();
        remaining = &remaining[len..];
        nodes.push(Arc::clone(&next));
        current = next;
    }
    nodes
}

#[test]
fn inline_path_matches_vec_across_empty_inline_and_overflow_depths() {
    let root = Tree::new().root;
    for depth in [
        0usize,
        1,
        2,
        INLINE_PATH_CAP - 1,
        INLINE_PATH_CAP,
        INLINE_PATH_CAP + 1,
        INLINE_PATH_CAP + OVERFLOW_INITIAL_CAP,
        INLINE_PATH_CAP + OVERFLOW_INITIAL_CAP + 1,
        30,
    ] {
        let mut path = InlinePath::default();
        let mut reference: Vec<(NodeRef, char)> = Vec::new();
        for i in 0..depth {
            let node = Tree::new().root;
            let key = char::from(b'a' + (i % 26) as u8);
            path.push(Arc::clone(&node), key);
            reference.push((node, key));
        }

        assert_eq!(path.len(), depth);
        assert_eq!(path.is_empty(), depth == 0);
        for (i, (ref_node, ref_key)) in reference.iter().enumerate() {
            let got_node = path.node(i).expect("in-bounds hop");
            assert!(Arc::ptr_eq(got_node, ref_node), "depth={depth} i={i}");
            assert_eq!(path.key(i), *ref_key, "depth={depth} i={i}");
            let expected_parent = i.checked_sub(1).map_or(&root, |p| &reference[p].0);
            assert!(
                Arc::ptr_eq(path.parent(&root, i), expected_parent),
                "depth={depth} i={i}"
            );
        }
        assert!(path.node(depth).is_none());
        if depth <= INLINE_PATH_CAP {
            assert!(path.node(INLINE_PATH_CAP).is_none());
        }

        let expected_last = reference.last().map_or(&root, |(n, _)| n);
        assert!(Arc::ptr_eq(path.last_node(&root), expected_last));

        if depth <= INLINE_PATH_CAP {
            assert!(path.overflow.is_empty());
            assert_eq!(path.overflow.capacity(), 0);
        } else {
            assert_eq!(path.overflow.len(), depth - INLINE_PATH_CAP);
            if depth <= INLINE_PATH_CAP + OVERFLOW_INITIAL_CAP {
                assert_eq!(
                    path.overflow.capacity(),
                    OVERFLOW_INITIAL_CAP,
                    "depth={depth} must stay within one {OVERFLOW_INITIAL_CAP}-slot spill"
                );
            } else {
                assert!(path.overflow.capacity() >= OVERFLOW_INITIAL_CAP);
            }
        }
    }
}

#[test]
fn match_and_insert_exact_parity_across_zero_inline_and_overflow_hops() {
    for hops in [
        0usize,
        1,
        2,
        INLINE_PATH_CAP - 1,
        INLINE_PATH_CAP,
        INLINE_PATH_CAP + 1,
        INLINE_PATH_CAP + OVERFLOW_INITIAL_CAP,
        INLINE_PATH_CAP + OVERFLOW_INITIAL_CAP + 4,
    ] {
        let tree = Tree::new();
        let prompt = build_hops(&tree, hops, "w1", "x");
        assert_eq!(collect_chain_nodes(&tree, &prompt).len(), hops);

        let hit = tree.match_and_insert_with(&prompt, |r| {
            assert_eq!(r.matched_char_count, prompt.len());
            assert_eq!(r.input_char_count, prompt.len());
            Some("w1")
        });
        assert_eq!(hit.matched_char_count, prompt.len());
        if hops > 0 {
            assert_eq!(hit.tenant.as_ref(), "w1");
            assert_eq!(hit.matched_tenants.len(), 1);
        }

        let other = tree.match_and_insert_with(&prompt, |r| {
            assert_eq!(r.matched_char_count, prompt.len());
            Some("w2")
        });
        assert_eq!(other.matched_char_count, prompt.len());
        for (hop, node) in collect_chain_nodes(&tree, &prompt).iter().enumerate() {
            assert!(
                node.tenant_last_access_time.contains_key("w2"),
                "hops={hops} hop={hop}: w2 must be attached"
            );
        }
        assert_eq!(
            tree.tenant_char_size(&Arc::from("w2")),
            prompt.len() + hops * NODE_WEIGHT
        );

        let extended = format!("{prompt}tail_suffix");
        let partial = tree.match_and_insert_with(&extended, |r| {
            assert_eq!(r.matched_char_count, prompt.len());
            assert_eq!(r.input_char_count, extended.len());
            Some("w2")
        });
        assert_eq!(partial.matched_char_count, prompt.len());
        assert_eq!(
            tree.match_prefix_with_counts(&extended).matched_char_count,
            extended.len()
        );

        let read_only = tree.match_and_insert_with(&extended, |_| None);
        assert_eq!(read_only.matched_char_count, extended.len());
        assert_eq!(read_only.tenant.as_ref(), "w2");
    }
}

#[test]
fn overflow_path_partial_attach_and_root_hit_preserve_exact_counts() {
    let tree = Tree::new();
    let prompt = build_hops(&tree, 12, "w1", "q");
    let nodes = collect_chain_nodes(&tree, &prompt);
    assert_eq!(nodes.len(), 12);

    // Attach w2 to the first 9 hops (crossing the 8-hop inline boundary) so replay exercises
    // both inline hits and overflow hits before attaching the remaining tail hops.
    let prefix9: String = (0..9).map(|h| format!("p{h:02}_")).collect();
    tree.insert_text(&prefix9, "w2");
    assert!(nodes[8].tenant_last_access_time.contains_key("w2"));
    assert!(!nodes[9].tenant_last_access_time.contains_key("w2"));

    // Verify replay succeeds in-place (reaching `on_insert_end` without falling back to
    // `insert_from`) and holds `ExtendGuard` on the parent for `i > 0` hops.
    let replay_reached_end = Arc::new(AtomicBool::new(false));
    let flag_end = Arc::clone(&replay_reached_end);
    AFTER_END_STAMP_HOOK.with(|h| {
        *h.borrow_mut() = Some(Box::new(move || flag_end.store(true, Ordering::SeqCst)));
    });
    let parent_locked = Arc::new(AtomicBool::new(false));
    let flag_lock = Arc::clone(&parent_locked);
    let hop8 = Arc::clone(&nodes[8]);
    BEFORE_EXTEND_PUBLISH_HOOK.with(|h| {
        *h.borrow_mut() = Some(Box::new(move || {
            flag_lock.store(
                hop8.leaf_state.load(Ordering::Acquire) != 0,
                Ordering::SeqCst,
            );
        }));
    });

    let res = tree.match_and_insert_with(&prompt, |_| Some("w2"));
    AFTER_END_STAMP_HOOK.with(|h| *h.borrow_mut() = None);
    BEFORE_EXTEND_PUBLISH_HOOK.with(|h| *h.borrow_mut() = None);
    assert_eq!(res.matched_char_count, prompt.len());
    assert!(
        replay_reached_end.load(Ordering::SeqCst),
        "replay_attach_from must attach without falling back to insert_from"
    );
    assert!(
        parent_locked.load(Ordering::SeqCst),
        "replay_attach_from must hold ExtendGuard on parent for i > 0"
    );
    for (hop, node) in nodes.iter().enumerate() {
        assert!(
            node.tenant_last_access_time.contains_key("w2"),
            "hop {hop} missing w2"
        );
    }
    let w2 = intern_tenant("w2");
    assert_eq!(nodes[9].tenant_last_access_time.get(&w2), Some(0));
    let leaf_ts1 = nodes[11]
        .tenant_last_access_time
        .get(&w2)
        .expect("leaf stamped");
    assert!(leaf_ts1 > 0, "leaf attach must use end_stamp > 0");
    assert_eq!(
        tree.tenant_char_size(&Arc::from("w2")),
        prompt.len() + 12 * NODE_WEIGHT
    );

    // Second warm hit across all 12 hops stamps leaf via overflow path without touching hop 9.
    let res2 = tree.match_and_insert_with(&prompt, |_| Some("w2"));
    assert_eq!(res2.matched_char_count, prompt.len());
    assert_eq!(nodes[9].tenant_last_access_time.get(&w2), Some(0));
    assert!(nodes[11].tenant_last_access_time.get(&w2).unwrap() > leaf_ts1);

    let hop0_end = Arc::new(AtomicBool::new(false));
    let flag_h0 = Arc::clone(&hop0_end);
    AFTER_END_STAMP_HOOK.with(|h| {
        *h.borrow_mut() = Some(Box::new(move || flag_h0.store(true, Ordering::SeqCst)));
    });
    let r_w3 = tree.match_and_insert_with(&prompt, |_| Some("w3"));
    AFTER_END_STAMP_HOOK.with(|h| *h.borrow_mut() = None);
    assert_eq!(r_w3.matched_char_count, prompt.len());
    assert!(hop0_end.load(Ordering::SeqCst));
    assert_eq!(
        tree.tenant_char_size(&Arc::from("w3")),
        prompt.len() + 12 * NODE_WEIGHT
    );

    let empty_tree = Tree::new();
    let w_root = intern_tenant("w_root");
    let r0 = empty_tree.match_and_insert_with("", |_| Some("w_root"));
    assert_eq!(r0.matched_char_count, 0);
    assert_eq!(r0.input_char_count, 0);
    let root_ts1 = empty_tree
        .root
        .tenant_last_access_time
        .get(&w_root)
        .expect("root stamped");
    let _ = empty_tree.match_and_insert_with("", |_| Some("w_root"));
    let root_ts2 = empty_tree
        .root
        .tenant_last_access_time
        .get(&w_root)
        .expect("root stamped again");
    assert!(
        root_ts2 > root_ts1,
        "empty-text hit must advance root stamp"
    );
}

#[test]
fn concurrent_deep_hits_and_evictions_keep_exact_accounting() {
    const HOPS: usize = 26;
    const THREADS: usize = 8;
    const ROUNDS: usize = 64;

    let tree = Tree::new();
    let prompt = build_hops(&tree, HOPS, "w0", "z");
    assert_eq!(collect_chain_nodes(&tree, &prompt).len(), HOPS);
    for t in 1..4 {
        tree.insert_text(&prompt, &format!("w{t}"));
    }

    let barrier = Barrier::new(THREADS);
    thread::scope(|scope| {
        for t in 0..THREADS {
            let tree = &tree;
            let prompt = &prompt;
            let barrier = &barrier;
            scope.spawn(move || {
                let name = format!("w{}", t % 4);
                barrier.wait();
                for round in 0..ROUNDS {
                    if t == 7 && round % 4 == 0 && round <= 48 {
                        tree.remove_tenant_all(&Arc::from("w3"));
                    } else {
                        let res = tree.match_and_insert_with(prompt, |_| Some(name.as_str()));
                        assert_eq!(
                            res.matched_char_count,
                            prompt.len(),
                            "t={t} round={round}: w0..w2 keep all {HOPS} hops live"
                        );
                        assert!(!res.matched_tenants.is_empty());
                    }
                }
            });
        }
    });

    assert_eq!(
        tree.tenant_char_size(&Arc::from("w3")),
        prompt.len() + HOPS * NODE_WEIGHT
    );
    for (hop, node) in collect_chain_nodes(&tree, &prompt).iter().enumerate() {
        assert!(
            node.tenant_last_access_time.contains_key("w3"),
            "w3 missing from hop {hop}"
        );
    }
    let mut accounted: HashMap<String, usize> = HashMap::new();
    let mut stack = vec![Arc::clone(&tree.root)];
    while let Some(node) = stack.pop() {
        let weight = node.text.read().char_count() + NODE_WEIGHT;
        if !Arc::ptr_eq(&node, &tree.root) {
            for (tenant, _) in node.tenant_last_access_time.snapshot_sorted() {
                *accounted.entry(tenant.to_string()).or_default() += weight;
            }
        }
        for child in &node.children {
            stack.push(Arc::clone(child.value()));
        }
    }
    for (tenant, actual) in accounted {
        assert_eq!(
            tree.tenant_char_size(&Arc::from(tenant.as_str())),
            actual,
            "tenant {tenant} char size drift"
        );
    }
}

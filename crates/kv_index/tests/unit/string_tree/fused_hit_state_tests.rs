//! Fused `StringTree::match_and_insert*` one-state consistency and prefix-closure tests.

use std::rc::Rc;

use super::{
    hit_state_tests::{
        apply, is_answer, state, with_forced_sample, CASES, FALLBACK_STEPS, HIT_GAPS,
        MISSING_CHILD_HOOK,
    },
    *,
};

fn unowned_a_peer() -> Arc<Tree> {
    let peer = Tree::new();
    peer.insert_text("a", "t9");
    peer.insert_text("ab", "t1");
    peer.remove_tenant_all(&tenant("t9"));
    peer.evict_by_tenant(&tenant("t1"), NODE_WEIGHT + 1);
    Arc::new(peer)
}

#[test]
fn a_fused_hit_answers_from_states_the_tree_was_in_while_it_ran() {
    let (mut wrong, mut met) = (Vec::new(), 0);
    for (made, prompt, changes) in CASES {
        for gap in 0.. {
            let tree = Arc::new(Tree::new());
            made.split(' ').for_each(|change| apply(&tree, change));
            let states = Rc::new(RefCell::new(vec![state(&tree, prompt)]));
            let (inside, seen) = (Arc::clone(&tree), Rc::clone(&states));
            HIT_GAPS.with(|cell| {
                *cell.borrow_mut() = (
                    gap,
                    Some(Box::new(move || {
                        for change in changes.split(' ') {
                            apply(&inside, change);
                            seen.borrow_mut().push(state(&inside, prompt));
                        }
                    })),
                );
            });
            let hit = tree.match_and_insert_with(prompt, |_| None);
            if HIT_GAPS.with(|cell| cell.take().1).is_some() {
                break;
            }
            met += 1;
            assert_eq!(hit.input_char_count, prompt.len());
            if !is_answer(&hit, &states.borrow()) {
                let len = hit.matched_char_count;
                wrong.push((changes, gap, len, hit.tenant, hit.matched_tenants));
            }
        }
    }
    assert_eq!(wrong, [], "(changes, gap, length, named, listed)");
    assert_eq!(met, 14, "gaps the changes ran in");
}

#[test]
fn a_fused_fast_path_restarts_from_root_when_merge_splits_an_ancestor() {
    let peer_a = unowned_a_peer();
    let peer_b = {
        let peer = Tree::new();
        peer.insert_text("a", "t9");
        peer.insert_text("ab", "t9");
        peer.insert_text("abc", "t1");
        peer.remove_tenant_all(&tenant("t9"));
        peer.evict_by_tenant(&tenant("t1"), NODE_WEIGHT + 1);
        Arc::new(peer)
    };
    for (setup, query, peer) in [
        (&["ab"][..], "ab", &peer_a),
        (&["ab", "abcd"][..], "abcd", &peer_a),
        (&["ab", "abcd"][..], "abcdef", &peer_a),
        (&["a", "abc"][..], "abc", &peer_b),
        (&["a", "abc", "abcde"][..], "abcde", &peer_b),
    ] {
        let tree = Arc::new(Tree::new());
        for text in setup {
            tree.insert_text(text, "t0");
        }
        let calls = Cell::new(0usize);
        let hit = tree.match_and_insert_with(query, |res| {
            calls.set(calls.get() + 1);
            assert_eq!(res.tenant, tenant("t0"));
            tree.merge_tree(peer);
            Some("t1")
        });
        assert_eq!(calls.get(), 1);
        assert_eq!(hit.tenant, tenant("t0"));
        assert_eq!(
            tree.prefix_match_tenant(query, "t1"),
            query,
            "setup={setup:?}, query={query}"
        );
        assert_tenant_counts_match(&tree);
    }

    // Fused fast path refreshes stale `last_tenant` when `tenants_of_hit` switches to a live holder,
    // and replays an already-held end stamp without taking the parent's `children` write lock.
    {
        let tree = Arc::new(Tree::new());
        for id in ["t0", "t1", "t2"] {
            tree.insert_text("abcd", id);
        }
        let left = tree.match_and_insert_with("abcd", |_| None).tenant;
        tree.remove_tenant_all(&left);
        let named = tree.match_and_insert_with("abcd", |_| None).tenant;
        assert_ne!(named, left);
        let node = Arc::clone(tree.root.children.get(&'a').unwrap().value());
        assert_eq!(
            node.last_tenant.read().clone().map(TenantId::from),
            Some(named.clone())
        );

        let saw_unlocked = Rc::new(Cell::new(false));
        let (probe, flag) = (Arc::clone(&tree), Rc::clone(&saw_unlocked));
        let holder = named.to_string();
        tree.match_and_insert_with("abcd", |_| {
            AFTER_TOUCH_DRAW_HOOK.with(|cell| {
                *cell.borrow_mut() = Some(Box::new(move || {
                    flag.set(probe.root.children.try_entry('a').is_some());
                }));
            });
            Some(holder.as_str())
        });
        assert!(
            saw_unlocked.get(),
            "quiescent fused replay must stamp without falling back to insert_from"
        );
    }
}

#[test]
fn a_fused_fallback_restarts_insertion_from_root_and_calls_select_once() {
    // When fallback fires from either an unowned stop or an empty/reparented hit while a merged
    // split leaves `t1` on `b` under unowned `a`, `match_and_insert_held` calls `select` once and
    // inserts from root so `a`, `b`, `c`, `d` are all attached.
    let peer = unowned_a_peer();

    // Unowned missing-child stop on `c`: falls back, calls `select` once, inserts from root.
    {
        let tree = Arc::new(Tree::new());
        tree.insert_text("ab", "t0");
        tree.insert_text("abc", "t0");
        tree.evict_by_tenant(&tenant("t0"), 0);
        let (inside, src) = (Arc::clone(&tree), Arc::clone(&peer));
        FALLBACK_STEPS.with(|cell| {
            *cell.borrow_mut() = (0, Some(Box::new(move || inside.merge_tree(&src))));
        });
        let calls = Cell::new(0usize);
        let hit = tree.match_and_insert_with("abcd", |res| {
            calls.set(calls.get() + 1);
            assert_eq!((res.matched_char_count, &res.tenant), (2, &tenant("t1")));
            Some("t1")
        });
        assert!(FALLBACK_STEPS.with(|cell| cell.take().1).is_none());
        assert_eq!(calls.get(), 1);
        assert_eq!((hit.matched_char_count, hit.tenant), (2, tenant("t1")));
        assert_eq!(tree.prefix_match_tenant("abcd", "t1"), "abcd");
        assert_tenant_counts_match(&tree);
    }

    // Path 2: `tenants_of_hit` empty fallback on exact fast walk.
    {
        let tree = Arc::new(Tree::new());
        tree.insert_text("ab", "t0");
        tree.insert_text("abc", "t0");
        let (inside, src) = (Arc::clone(&tree), Arc::clone(&peer));
        HIT_GAPS.with(|cell| {
            *cell.borrow_mut() = (
                1,
                Some(Box::new(move || {
                    inside.evict_by_tenant(&tenant("t0"), 0);
                    inside.merge_tree(&src);
                })),
            );
        });
        let calls = Cell::new(0usize);
        let hit = tree.match_and_insert_with("abc", |res| {
            calls.set(calls.get() + 1);
            assert_eq!((res.matched_char_count, &res.tenant), (2, &tenant("t1")));
            Some("t1")
        });
        assert!(HIT_GAPS.with(|cell| cell.take().1).is_none());
        assert_eq!(calls.get(), 1);
        assert_eq!((hit.matched_char_count, hit.tenant), (2, tenant("t1")));
        assert_eq!(tree.prefix_match_tenant("abc", "t1"), "abc");
        assert_tenant_counts_match(&tree);
    }

    // Path 3: `match_and_insert_with_hash` on fallback still records the path hash.
    {
        let tree = Tree::new();
        tree.insert_text("ab", "t0");
        tree.evict_by_tenant(&tenant("t0"), 0);
        let hit = tree.match_and_insert_with_hash("ab", Some(42), |_| Some("t1"));
        assert_eq!(hit.matched_char_count, 0);
        assert!(tree.insert_tenant_by_hash(42, "t2"));
        assert_eq!(tree.prefix_match_tenant("ab", "t2"), "ab");
    }
}

#[test]
fn a_fused_partial_hit_and_missing_child_guard_handle_splits_merges_and_churn() {
    let peer = unowned_a_peer();

    // Partial "ax" against "ab" reparented by merge_tree while t0 is evicted falls back cleanly.
    {
        let tree = Arc::new(Tree::new());
        tree.insert_text("ab", "t0");
        let states = Rc::new(RefCell::new(vec![state(&tree, "ax")]));
        let (inside, seen, src) = (Arc::clone(&tree), Rc::clone(&states), Arc::clone(&peer));
        HIT_GAPS.with(|cell| {
            *cell.borrow_mut() = (
                1,
                Some(Box::new(move || {
                    inside.merge_tree(&src);
                    seen.borrow_mut().push(state(&inside, "ax"));
                    inside.evict_by_tenant(&tenant("t0"), 0);
                    seen.borrow_mut().push(state(&inside, "ax"));
                })),
            );
        });
        let hit = tree.match_and_insert_with("ax", |_| None);
        assert!(HIT_GAPS.with(|cell| cell.take().1).is_none());
        assert!(is_answer(&hit, &states.borrow()), "hit={hit:?}");
        assert_eq!(hit.matched_char_count, 0);
        assert!(hit.matched_tenants.is_empty());
    }

    // Unowned partial/missing-child stops skip `resolve_lookup` (0 HIT_GAPS consumed before
    // entering `match_and_insert_held` when a shorter held prefix exists).
    {
        let tree = Tree::new();
        tree.insert_text("ab", "t0");
        tree.insert_text("abcdx", "t1");
        tree.evict_by_tenant(&tenant("t1"), 0);
        HIT_GAPS.with(|cell| *cell.borrow_mut() = (0, Some(Box::new(|| {}))));
        let hit = tree.match_and_insert_with("abcdy", |_| None);
        assert!(
            HIT_GAPS.with(|cell| cell.take().1).is_some(),
            "unowned partial stop must skip resolve_lookup before match_and_insert_held"
        );
        assert_eq!((hit.matched_char_count, hit.tenant), (2, tenant("t0")));
    }

    // Quiescent fused partial/missing-child stays on fast path without touching fallback, and
    // partial fast hit never stamps under forced sampling.
    {
        let tree = Tree::new();
        tree.insert_text("abcdefgh", "t0");
        let node = Arc::clone(tree.root.children.get(&'a').unwrap().value());
        node.tenant_last_access_time.insert(intern_tenant("t0"), 1);
        for query in ["abc", "abcdefghx"] {
            FALLBACK_STEPS.with(|cell| *cell.borrow_mut() = (0, Some(Box::new(|| {}))));
            let hit = with_forced_sample(|| tree.match_and_insert_with(query, |_| None));
            assert!(
                FALLBACK_STEPS.with(|cell| cell.take().1).is_some(),
                "quiescent fused {query} must stay on fast path"
            );
            assert_eq!(hit.tenant, tenant("t0"));
            if query == "abc" {
                assert_eq!(node.tenant_last_access_time.get("t0"), Some(1));
            }
        }
    }

    // Paused insert + children_epoch bump rejects a stale missing-child check on the fused path.
    #[cfg(not(miri))]
    {
        let tree = Arc::new(Tree::new());
        tree.insert_text("a", "t0");
        let (a_paused_tx, a_paused_rx) = mpsc::channel();
        let (a_go_tx, a_go_rx) = mpsc::channel();
        let ta_tree = Arc::clone(&tree);
        let ta = thread::spawn(move || {
            BEFORE_EXTEND_PUBLISH_HOOK.with(|c| {
                *c.borrow_mut() = Some(Box::new(move || {
                    a_paused_tx.send(()).unwrap();
                    a_go_rx.recv().unwrap();
                }));
            });
            ta_tree.insert_text("ab", "t0");
        });
        a_paused_rx.recv().unwrap();
        tree.evict_by_tenant(&tenant("t0"), 0);
        let states = Rc::new(RefCell::new(vec![state(&tree, "ab")]));
        let (t1_tree, s1) = (Arc::clone(&tree), Rc::clone(&states));
        MISSING_CHILD_HOOK.with(|cell| {
            *cell.borrow_mut() = Some(Box::new(move || {
                a_go_tx.send(()).unwrap();
                ta.join().unwrap();
                s1.borrow_mut().push(state(&t1_tree, "ab"));
                t1_tree.insert_text("a", "t2");
                s1.borrow_mut().push(state(&t1_tree, "ab"));
            }));
        });
        let hit = tree.match_and_insert_with("ab", |_| None);
        assert!(MISSING_CHILD_HOOK.with(|c| c.borrow_mut().take()).is_none());
        assert!(is_answer(&hit, &states.borrow()), "hit={hit:?}");
        assert_eq!(hit.matched_char_count, 2);
    }

    // Fused fallback returns promptly while whole-tree eviction is held open.
    #[cfg(not(miri))]
    {
        let tree = Arc::new(Tree::new());
        tree.insert_text("cold/1", "victim");
        tree.insert_text("cold/2", "victim");
        tree.insert_text("hot/prefix", "keep");
        tree.insert_text("hot/prefix/tail", "ghost");
        tree.evict_by_tenant(&tenant("ghost"), 0);
        let keep_budget = tree.tenant_char_size(&tenant("keep"));

        let (paused_tx, paused_rx) = mpsc::channel();
        let (release_tx, release_rx) = mpsc::channel();
        let ev_tree = Arc::clone(&tree);
        let ev = thread::spawn(move || {
            let sent = Cell::new(false);
            BEFORE_EVICT_PARENT_READ_HOOK.with(|c| {
                *c.borrow_mut() = Some(Box::new(move || {
                    if !sent.replace(true) {
                        paused_tx.send(()).unwrap();
                        release_rx.recv().unwrap();
                    }
                }));
            });
            ev_tree.evict_tenant_by_size(keep_budget);
            BEFORE_EVICT_PARENT_READ_HOOK.with(|c| *c.borrow_mut() = None);
        });
        paused_rx.recv().unwrap();

        let (done_tx, done_rx) = mpsc::channel();
        let hit_tree = Arc::clone(&tree);
        let worker = thread::spawn(move || {
            let hit = hit_tree.match_and_insert_with("hot/prefix/tail", |_| None);
            let _ = done_tx.send(hit);
        });
        let outcome = done_rx.recv_timeout(Duration::from_secs(2));
        let _ = release_tx.send(());
        ev.join().unwrap();
        let hit = outcome.expect("fused fallback timed out while whole-tree eviction was open");
        worker.join().unwrap();
        assert_eq!((hit.matched_char_count, hit.tenant), (10, tenant("keep")));
    }

    // Real 2-thread handoff and leaf churn on the fused path never drop to a miss.
    #[cfg(not(miri))]
    {
        let tree = Arc::new(Tree::new());
        tree.insert_text("a", "t1");
        tree.insert_text("ab", "t1");
        tree.evict_by_tenant(&tenant("t1"), NODE_WEIGHT + 1);
        let stop = Arc::new(AtomicBool::new(false));
        let (wt, ws) = (Arc::clone(&tree), Arc::clone(&stop));
        let writer = thread::spawn(move || {
            let t1 = tenant("t1");
            let churn = tenant("churn");
            while !ws.load(Ordering::Relaxed) {
                wt.insert_text("abc", "churn");
                wt.insert_text("a", "t1");
                wt.evict_by_tenant(&t1, NODE_WEIGHT + 1);
                wt.remove_tenant_all(&churn);
                wt.insert_text("ab", "t1");
                wt.evict_by_tenant(&t1, NODE_WEIGHT + 1);
            }
        });
        for _ in 0..2_000usize {
            let hit = tree.match_and_insert_with("abc", |_| None);
            assert!(
                hit.matched_char_count >= 1,
                "fused handoff + leaf churn must never miss: {hit:?}"
            );
        }
        stop.store(true, Ordering::Relaxed);
        writer.join().expect("writer thread");
    }
}

//! Quiesced exact final-pass, deep-split, and mixed-load lock-order tests for `StringTree`.

use super::{
    hit_state_tests::{build_deep_chain, insert_chain, with_forced_sample, FALLBACK_STEPS},
    *,
};

fn replace_edge_preserving_tail(parent: &NodeRef, ch: char) {
    let Some((_, old)) = parent.children.remove(&ch) else {
        return;
    };
    let text = old.text.read().clone_text();
    let fresh = Arc::new(Node {
        children: new_children_map(),
        children_epoch: AtomicU64::new(0),
        text: RwLock::new(text),
        tenant_last_access_time: old.tenant_last_access_time.clone(),
        parent: RwLock::new(Some(Arc::downgrade(parent))),
        parent_ptr: AtomicUsize::new(Arc::as_ptr(parent) as usize),
        last_tenant: RwLock::new(old.last_tenant.read().clone()),
        leaf_state: AtomicU32::new(0),
        path_hash: AtomicU64::new(0),
    });
    for entry in &old.children {
        let child = Arc::clone(entry.value());
        *child.parent.write() = Some(Arc::downgrade(&fresh));
        child
            .parent_ptr
            .store(Arc::as_ptr(&fresh) as usize, Ordering::Release);
        fresh.children.insert(*entry.key(), child);
    }
    parent.children.insert(ch, fresh);
}

fn arm_ancestor_churn(
    tree: Arc<Tree>,
    edges: Vec<char>,
    total_steps: usize,
    step_in_frame: usize,
    level: usize,
    attempts: Arc<AtomicUsize>,
) {
    FALLBACK_STEPS.with(|cell| {
        *cell.borrow_mut() = (
            step_in_frame,
            Some(Box::new(move || {
                let mut parent = Arc::clone(&tree.root);
                for &ch in &edges[..level] {
                    let next = Arc::clone(parent.children.get(&ch).unwrap().value());
                    parent = next;
                }
                replace_edge_preserving_tail(&parent, edges[level]);
                let next_level = level + 1;
                if next_level <= LOCK_CHUNK_BUDGET {
                    let next_steps = total_steps - next_level - 1;
                    arm_ancestor_churn(tree, edges, total_steps, next_steps, next_level, attempts);
                } else {
                    attempts.fetch_add(1, Ordering::AcqRel);
                    // Keep arming unconditionally: every optimistic attempt loses to >16 changes,
                    // proving the quiesced final pass terminates and returns the exact answer.
                    arm_ancestor_churn(tree, edges, total_steps, total_steps - 1, 0, attempts);
                }
            })),
        );
    });
}

fn run_quiesced_lookup(
    tree: &Arc<Tree>,
    edges: Vec<char>,
    total_steps: usize,
    query: String,
) -> (PrefixMatchResult, usize) {
    let attempts = Arc::new(AtomicUsize::new(0));
    let (done_tx, done_rx) = mpsc::channel();
    let (t, a) = (Arc::clone(tree), Arc::clone(&attempts));
    let worker = thread::spawn(move || {
        arm_ancestor_churn(Arc::clone(&t), edges, total_steps, total_steps - 1, 0, a);
        let hit = t.match_prefix_with_counts(&query);
        FALLBACK_STEPS.with(|cell| *cell.borrow_mut() = (0, None));
        let _ = done_tx.send(hit);
    });
    let hit = done_rx
        .recv_timeout(Duration::from_secs(2))
        .expect("quiesced final pass timed out");
    worker.join().unwrap();
    (hit, attempts.load(Ordering::Acquire))
}

#[test]
fn a_quiesced_final_pass_returns_exact_hits_below_the_budget_cutoff() {
    let depth = LOCK_CHUNK_BUDGET + 6;
    let chain = build_deep_chain(depth);
    let edges: Vec<char> = chain.chars().collect();

    // Case A & B: held node at depth 21 (> LOCK_CHUNK_BUDGET), with either unowned ancestors or a
    // shorter held ancestor at depth 1; all 64 optimistic attempts lose to 17 ancestor changes.
    for hold_first in [false, true] {
        let tree = Arc::new(Tree::new());
        if hold_first {
            tree.insert_text(&chain[..1], "t0");
        }
        insert_chain(&tree, &chain, 1, "ghost");
        tree.evict_by_tenant(&tenant("ghost"), 0);
        let nodes = path_nodes(&tree, &chain);
        let deep_node = Arc::clone(&nodes[depth - 2]);
        deep_node.attach_tenant_if_absent(&intern_tenant("t1"), 1);
        *deep_node.last_tenant.write() = Some(intern_tenant("stale"));

        let (hit, tries) = run_quiesced_lookup(&tree, edges.clone(), depth, chain.clone());
        assert_eq!(
            (hit.matched_char_count, hit.input_char_count),
            (depth - 1, depth)
        );
        assert_eq!(tries, MAX_HIT_RETRIES);
        assert_eq!(
            (hit.tenant, hit.matched_tenants),
            (tenant("t1"), vec![tenant("t1")])
        );
        assert_eq!(
            deep_node.last_tenant.read().clone().map(TenantId::from),
            Some(tenant("t1"))
        );
    }

    // Case C: quiesced partial-edge hit computes exact input_char_count and does not stamp.
    {
        let tree = Arc::new(Tree::new());
        let prefix = build_deep_chain(LOCK_CHUNK_BUDGET + 4);
        insert_chain(&tree, &prefix, 1, "ghost");
        let leaf_text = format!("{prefix}xxxx");
        tree.insert_text(&leaf_text, "ghost");
        tree.evict_by_tenant(&tenant("ghost"), 0);
        let leaf = Arc::clone(path_nodes(&tree, &leaf_text).last().unwrap());
        let leaf_attach = Arc::clone(&leaf);

        let mut partial_edges: Vec<char> = prefix.chars().collect();
        partial_edges.push('x');
        let query = format!("{prefix}xxyy");
        let attempts = Arc::new(AtomicUsize::new(0));
        let (done_tx, done_rx) = mpsc::channel();
        let (t, a, q) = (Arc::clone(&tree), Arc::clone(&attempts), query.clone());
        let step_total = prefix.len() + 1;
        let worker = thread::spawn(move || {
            arm_ancestor_churn(
                Arc::clone(&t),
                partial_edges,
                step_total,
                step_total - 1,
                0,
                a,
            );
            let prev_hook = FALLBACK_STEPS.with(|c| c.borrow_mut().1.take()).unwrap();
            FALLBACK_STEPS.with(|c| {
                c.borrow_mut().1 = Some(Box::new(move || {
                    leaf_attach.attach_tenant_if_absent(&intern_tenant("t1"), 1);
                    prev_hook();
                }));
            });
            let hit = with_forced_sample(|| t.match_prefix_with_counts(&q));
            FALLBACK_STEPS.with(|cell| *cell.borrow_mut() = (0, None));
            let _ = done_tx.send(hit);
        });
        let hit = done_rx
            .recv_timeout(Duration::from_secs(2))
            .expect("quiesced partial pass timed out");
        worker.join().unwrap();
        assert_eq!(attempts.load(Ordering::Acquire), MAX_HIT_RETRIES);
        assert_eq!(
            (hit.matched_char_count, hit.input_char_count),
            (prefix.len() + 2, query.len())
        );
        assert_eq!(hit.tenant, tenant("t1"));
        assert_eq!(leaf.tenant_last_access_time.get("t1"), Some(1));
    }

    // Case D: quiesced root miss resolves root's tenant from the frozen state and updates cache.
    {
        let tree = Arc::new(Tree::new());
        tree.insert_text("zz", "t9");
        insert_chain(&tree, &chain, 1, "ghost");
        tree.evict_by_tenant(&tenant("ghost"), 0);
        *tree.root.last_tenant.write() = Some(intern_tenant("stale"));

        let (hit, tries) = run_quiesced_lookup(&tree, edges.clone(), depth, chain.clone());
        assert_eq!(tries, MAX_HIT_RETRIES);
        assert_eq!((hit.matched_char_count, hit.input_char_count), (0, depth));
        assert!(hit.matched_tenants.is_empty());
        assert_eq!(hit.tenant, tenant("t9"));
        assert_eq!(
            tree.root.last_tenant.read().clone().map(TenantId::from),
            Some(tenant("t9"))
        );
    }

    // Case E: quiesced final pass waits for an in-flight whole-tree pass and clears quiesce_waiters.
    {
        let tree = Arc::new(Tree::new());
        tree.insert_text("cold/prefix/1", "victim");
        tree.insert_text("cold/prefix/2", "victim");
        tree.insert_text("cold/prefix/3", "victim");
        insert_chain(&tree, &chain, 1, "ghost");
        tree.evict_by_tenant(&tenant("ghost"), 0);
        let deep_node = Arc::clone(&path_nodes(&tree, &chain)[depth - 2]);
        deep_node.attach_tenant_if_absent(&intern_tenant("t1"), u64::MAX);

        let (paused_tx, paused_rx) = mpsc::channel();
        let (release_tx, release_rx) = mpsc::channel();
        let ev_tree = Arc::clone(&tree);
        let ev = thread::spawn(move || {
            let sent = Cell::new(false);
            BEFORE_EVICT_PARENT_READ_HOOK.with(|c| {
                *c.borrow_mut() = Some(Box::new(move || {
                    if !sent.replace(true) {
                        let _ = paused_tx.send(());
                        let _ = release_rx.recv();
                    }
                }));
            });
            ev_tree.evict_tenant_by_size(NODE_WEIGHT + 16);
            BEFORE_EVICT_PARENT_READ_HOOK.with(|c| *c.borrow_mut() = None);
        });
        paused_rx.recv().unwrap();

        let (done_tx, done_rx) = mpsc::channel();
        let (rt, re, rq) = (Arc::clone(&tree), edges.clone(), chain.clone());
        let attempts = Arc::new(AtomicUsize::new(0));
        let ra = Arc::clone(&attempts);
        let reader = thread::spawn(move || {
            arm_ancestor_churn(Arc::clone(&rt), re, depth, depth - 1, 0, ra);
            let hit = rt.match_prefix_with_counts(&rq);
            FALLBACK_STEPS.with(|cell| *cell.borrow_mut() = (0, None));
            let _ = done_tx.send(hit);
        });

        let wait_start = Instant::now();
        while tree.quiesce.quiesce_waiters.load(Ordering::Acquire) == 0 {
            assert!(
                wait_start.elapsed() < Duration::from_secs(2),
                "reader never reached match_prefix_quiesced"
            );
            thread::yield_now();
        }
        let _ = release_tx.send(());
        ev.join().unwrap();
        let hit = done_rx
            .recv_timeout(Duration::from_secs(2))
            .expect("quiesced reader stalled after eviction finished");
        reader.join().unwrap();
        assert_eq!(attempts.load(Ordering::Acquire), MAX_HIT_RETRIES);
        assert_eq!(hit.matched_char_count, depth - 1);
        assert_eq!(hit.tenant, tenant("t1"));
        assert_eq!(tree.quiesce.quiesce_waiters.load(Ordering::Acquire), 0);
    }
}

#[test]
fn a_real_merge_splitting_over_sixteen_ancestors_returns_exact_deep_hit() {
    let peer = Arc::new(Tree::new());
    let mut prefix = String::with_capacity(1_201);
    for _ in 0..1_200 {
        prefix.push('a');
        peer.insert_text(&prefix, "t9");
    }
    prefix.push('x');
    peer.insert_text(&prefix, "t2");
    peer.remove_tenant_all(&tenant("t9"));
    peer.evict_by_tenant(&tenant("t2"), NODE_WEIGHT + 1);
    assert!(peer
        .root
        .children
        .get(&'a')
        .unwrap()
        .value()
        .tenant_last_access_time
        .is_empty());

    let long_a = "a".repeat(2_000);
    let held_b = format!("{long_a}b");
    let query = format!("{held_b}c");

    for hold_first in [false, true] {
        let tree = Arc::new(Tree::new());
        if hold_first {
            tree.insert_text("a", "t0");
        }
        tree.insert_text(&long_a, "t9");
        tree.insert_text(&held_b, "t1");
        tree.insert_text(&query, "ghost");
        tree.remove_tenant_all(&tenant("t9"));
        tree.evict_by_tenant(&tenant("ghost"), 0);
        tree.evict_by_tenant(&tenant("t1"), NODE_WEIGHT + 1);

        let stop = Arc::new(AtomicBool::new(false));
        let (mt, mp, ms) = (Arc::clone(&tree), Arc::clone(&peer), Arc::clone(&stop));
        let merger = thread::spawn(move || {
            mt.merge_tree(&mp);
            ms.store(true, Ordering::Release);
        });

        let (done_tx, done_rx) = mpsc::channel();
        let (rt, rq, rs) = (Arc::clone(&tree), query.clone(), Arc::clone(&stop));
        let reader = thread::spawn(move || {
            let mut hits = 0usize;
            while !rs.load(Ordering::Acquire) || hits < 8 {
                let hit = rt.match_prefix_with_counts(&rq);
                assert_eq!(
                    hit.matched_char_count, 2_001,
                    "hold_first={hold_first}: {hit:?}"
                );
                assert_eq!(hit.tenant, tenant("t1"));
                assert_eq!(hit.matched_tenants, vec![tenant("t1")]);
                hits += 1;
            }
            let _ = done_tx.send(hits);
        });

        let hits = done_rx
            .recv_timeout(Duration::from_secs(5))
            .expect("reader timed out during 1200-split merge_tree");
        merger.join().unwrap();
        reader.join().unwrap();
        assert!(hits >= 8);
    }
}

#[test]
fn mixed_four_and_eight_thread_load_never_deadlocks_and_keeps_exact_hits() {
    for total_threads in [4usize, 8] {
        let readers = total_threads / 2;
        let writers = total_threads - readers;
        let tree = Arc::new(Tree::new());
        let old_cutoff = Tree::next_stamp();
        let anchor = "anchor/prefix";
        tree.insert_text(anchor, "keep");

        let peer = Arc::new(Tree::new());
        for i in 1..=24 {
            peer.insert_text(&format!("{anchor}/{}", "a".repeat(i)), "peer_tmp");
        }
        peer.insert_text(&format!("{anchor}/{}z", "a".repeat(24)), "peer");
        peer.remove_tenant_all(&tenant("peer_tmp"));
        peer.evict_by_tenant(&tenant("peer"), NODE_WEIGHT + 1);

        let barrier = Arc::new(Barrier::new(total_threads));
        let stop = Arc::new(AtomicBool::new(false));
        let (done_tx, done_rx) = mpsc::channel();
        let mut handles = Vec::with_capacity(total_threads);

        for r in 0..readers {
            let (t, b, s, tx) = (
                Arc::clone(&tree),
                Arc::clone(&barrier),
                Arc::clone(&stop),
                done_tx.clone(),
            );
            handles.push(thread::spawn(move || {
                b.wait();
                let queries = [
                    format!("{anchor}/{}x", "a".repeat(24)),
                    format!("{anchor}/tail/{r}"),
                    format!("other/miss/{r}"),
                ];
                for iter in 0..400usize {
                    let q = &queries[iter % queries.len()];
                    let hit = t.match_prefix_with_counts(q);
                    if hit.matched_char_count > 0 {
                        assert!(hit.matched_tenants.contains(&hit.tenant), "hit={hit:?}");
                    } else {
                        assert!(hit.matched_tenants.is_empty(), "hit={hit:?}");
                    }
                    if q.starts_with(anchor) {
                        assert!(hit.matched_char_count >= anchor.len(), "hit={hit:?}");
                    }
                    if s.load(Ordering::Relaxed) && iter >= 50 {
                        break;
                    }
                }
                let _ = tx.send(());
            }));
        }

        for w in 0..writers {
            let (t, p, b, tx) = (
                Arc::clone(&tree),
                Arc::clone(&peer),
                Arc::clone(&barrier),
                done_tx.clone(),
            );
            handles.push(thread::spawn(move || {
                b.wait();
                let churn_id = format!("churn_{w}");
                let churn = tenant(&churn_id);
                for iter in 0..120usize {
                    let path = format!("{anchor}/{}b", "a".repeat(24));
                    t.insert_text(&path, &churn_id);
                    if iter % 5 == 0 {
                        t.merge_tree(&p);
                    }
                    if iter % 3 == 0 {
                        t.evict_by_tenant(&churn, 0);
                    } else if iter % 7 == 0 {
                        t.evict_idle(old_cutoff);
                    } else {
                        let _ = t.match_and_insert(&format!("{anchor}/tail/{w}/{iter}"), &churn_id);
                    }
                    if iter % 11 == 0 {
                        t.remove_tenant_all(&churn);
                    }
                }
                let _ = tx.send(());
            }));
        }
        drop(done_tx);

        for _ in 0..total_threads {
            done_rx
                .recv_timeout(Duration::from_secs(10))
                .unwrap_or_else(|_| panic!("{total_threads}-thread mixed load deadlocked"));
        }
        stop.store(true, Ordering::Relaxed);
        for h in handles {
            h.join().unwrap();
        }
        assert_eq!(tree.quiesce.quiesce_waiters.load(Ordering::Acquire), 0);
        assert_tenant_counts_match(&tree);
    }

    // Also mix whole-tree `evict_tenant_by_size` + `merge_tree` + lookups across 8 threads.
    {
        let tree = Arc::new(Tree::new());
        let peer = Arc::new(Tree::new());
        for i in 1..=20 {
            peer.insert_text(&"a".repeat(i), "p_tmp");
        }
        peer.insert_text(&format!("{}z", "a".repeat(20)), "p1");
        peer.remove_tenant_all(&tenant("p_tmp"));
        peer.evict_by_tenant(&tenant("p1"), NODE_WEIGHT + 1);
        let barrier = Arc::new(Barrier::new(8));
        let (done_tx, done_rx) = mpsc::channel();
        let mut handles = Vec::with_capacity(8);
        for id in 0..8usize {
            let (t, p, b, tx) = (
                Arc::clone(&tree),
                Arc::clone(&peer),
                Arc::clone(&barrier),
                done_tx.clone(),
            );
            handles.push(thread::spawn(move || {
                b.wait();
                let q = format!("{}x", "a".repeat(20));
                if id < 4 {
                    for _ in 0..300 {
                        let hit = t.match_prefix_with_counts(&q);
                        if hit.matched_char_count > 0 {
                            assert!(hit.matched_tenants.contains(&hit.tenant), "hit={hit:?}");
                        } else {
                            assert!(hit.matched_tenants.is_empty(), "hit={hit:?}");
                        }
                    }
                } else {
                    let who = format!("w{id}");
                    for iter in 0..80 {
                        t.insert_text(&format!("{}b", "a".repeat(20)), &who);
                        if iter % 4 == 0 {
                            t.merge_tree(&p);
                        }
                        if iter % 3 == 0 {
                            t.evict_tenant_by_size(NODE_WEIGHT * 4);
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
                .expect("8-thread evict_tenant_by_size mixed load deadlocked");
        }
        for h in handles {
            h.join().unwrap();
        }
        assert_eq!(tree.quiesce.quiesce_waiters.load(Ordering::Acquire), 0);
        assert_tenant_counts_match(&tree);
    }
}

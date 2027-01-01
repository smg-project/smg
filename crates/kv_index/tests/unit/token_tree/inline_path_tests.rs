use std::{cell::Cell, sync::Barrier};

use super::*;

thread_local! {
    static LAST_TENANT_TRY_WRITES: Cell<usize> = const { Cell::new(0) };
}

pub(in crate::token_tree) struct LastTenantLock<T>(ParkingLotRwLock<T>);

impl<T> LastTenantLock<T> {
    pub(in crate::token_tree) fn new(value: T) -> Self {
        Self(ParkingLotRwLock::new(value))
    }

    pub(in crate::token_tree) fn read(&self) -> parking_lot::RwLockReadGuard<'_, T> {
        self.0.read()
    }

    pub(in crate::token_tree) fn write(&self) -> parking_lot::RwLockWriteGuard<'_, T> {
        self.0.write()
    }

    pub(in crate::token_tree) fn try_write(&self) -> Option<parking_lot::RwLockWriteGuard<'_, T>> {
        LAST_TENANT_TRY_WRITES.with(|n| n.set(n.get() + 1));
        self.0.try_write()
    }
}

fn last_tenant_try_writes_during<R>(f: impl FnOnce() -> R) -> (R, usize) {
    let before = LAST_TENANT_TRY_WRITES.with(Cell::get);
    let out = f();
    let after = LAST_TENANT_TRY_WRITES.with(Cell::get);
    (out, after - before)
}

fn page_tokens(page_id: u32) -> [TokenId; PAGE_SIZE] {
    let base = page_id * PAGE_SIZE as u32 + 1;
    std::array::from_fn(|i| base + i as u32)
}

/// Inserts a chain of `hops` single-page nodes (with a side branch at each hop so no two hops
/// compress into one edge) and returns the full `hops`-page prompt.
fn build_hops(tree: &TokenTree, hops: usize, owner: &str, branch_base: u32) -> Vec<TokenId> {
    let mut prompt = Vec::with_capacity(hops * PAGE_SIZE);
    for hop in 0..hops {
        prompt.extend_from_slice(&page_tokens(hop as u32));
        if hop > 0 {
            let mut fork = prompt[..hop * PAGE_SIZE].to_vec();
            fork.extend_from_slice(&page_tokens(branch_base + hop as u32));
            tree.insert_tokens(&fork, owner);
        }
    }
    tree.insert_tokens(&prompt, owner);
    prompt
}

fn collect_chain_nodes(tree: &TokenTree, prompt: &[TokenId]) -> Vec<NodeRef> {
    let mut out = Vec::new();
    let mut cur = Arc::clone(&tree.root);
    let mut rest = prompt;
    while rest.len() >= PAGE_SIZE {
        let key = page_key_of(rest, PAGE_SIZE);
        let next = Arc::clone(cur.children.get(&key).expect("chain node").value());
        let len = next.tokens.read().len();
        out.push(Arc::clone(&next));
        cur = next;
        rest = &rest[len..];
    }
    out
}

fn make_step(id: u32) -> ReplayStep {
    ReplayStep {
        node: Arc::new(Node::new(make_tokens(id + 1, 1))),
        stamped: Some(intern_tenant(&format!("t{id}"))),
        key: u64::from(id) + 100,
        end: (id as usize + 1) * PAGE_SIZE,
    }
}

#[test]
fn inline_path_matches_vec_across_empty_inline_and_overflow_depths() {
    assert_eq!(
        size_of::<Option<ReplayStep>>(),
        size_of::<ReplayStep>(),
        "Option<ReplayStep> must keep Arc niche with zero discriminant overhead"
    );

    let mut empty = InlinePath::new();
    assert_eq!(empty.len(), 0);
    assert!(empty.last().is_none());
    assert!(empty.get(0).is_none());
    assert!(empty.get(2).is_none());
    assert!(empty.pop().is_none());
    assert_eq!(PathPrefix::EMPTY.len(), 0);
    assert!(PathPrefix::EMPTY.get(0).is_none());

    for depth in [1usize, 2, 3, 8, 9, 17, 18, 19, 24, 36] {
        let mut path = InlinePath::new();
        let mut expected_keys = Vec::with_capacity(depth);
        for id in 0..depth {
            let step = make_step(id as u32);
            expected_keys.push(step.key);
            path.push(step);
            assert_eq!(path.len(), id + 1, "depth={depth} after push {id}");
            assert_eq!(
                path.last().map(|s| s.key),
                Some(expected_keys[id]),
                "depth={depth} last after push {id}"
            );
        }
        assert_eq!(path.len(), depth);
        if depth <= INLINE_PATH_CAP {
            assert!(
                path.overflow.is_empty() && path.overflow.capacity() == 0,
                "depth={depth} must stay stack-inline"
            );
        } else {
            assert_eq!(path.overflow.len(), depth - INLINE_PATH_CAP);
            if depth <= INLINE_PATH_CAP + OVERFLOW_INITIAL_CAP {
                assert_eq!(
                    path.overflow.capacity(),
                    OVERFLOW_INITIAL_CAP,
                    "depth={depth} must stay within one {OVERFLOW_INITIAL_CAP}-slot overflow allocation"
                );
            } else {
                assert!(
                    path.overflow.capacity() >= OVERFLOW_INITIAL_CAP,
                    "depth={depth} must reserve at least {OVERFLOW_INITIAL_CAP} on first spill"
                );
            }
        }
        let pref = path.prefix(depth - 1);
        assert_eq!(pref.len(), depth - 1);
        assert!(pref.get(depth - 1).is_none());
        if depth > 1 {
            assert_eq!(
                pref.get(depth - 2).map(|s| s.key),
                Some(expected_keys[depth - 2])
            );
        }
        for (i, &want) in expected_keys.iter().enumerate() {
            let got = path.get(i).expect("in-bounds step");
            assert_eq!(got.key, want, "depth={depth} idx={i}");
            assert_eq!(got.end, (i + 1) * PAGE_SIZE);
        }
        assert!(path.get(depth).is_none());
        assert!(path.get(depth + 5).is_none());

        for want in expected_keys.into_iter().rev() {
            let popped = path.pop().expect("non-empty pop");
            assert_eq!(popped.key, want, "depth={depth} pop");
            assert_eq!(
                path.last().map(|s| s.key),
                path.len()
                    .checked_sub(1)
                    .and_then(|i| path.get(i))
                    .map(|s| s.key)
            );
        }
        assert_eq!(path.len(), 0);
        assert!(path.last().is_none());
        assert!(path.pop().is_none());
    }
}

#[test]
fn match_and_insert_exact_parity_across_zero_inline_and_overflow_hops() {
    // 0-hop miss: select returning None leaves tree empty; select returning Some inserts cleanly.
    let empty_tree = TokenTree::new();
    let miss_prompt = make_tokens(1, 2);
    let miss_none = empty_tree.match_and_insert_with(&miss_prompt, |_| None);
    assert_eq!(miss_none.matched_token_count, 0);
    assert!(miss_none.matched_tenants.is_empty());
    assert_eq!(empty_tree.total_token_size(), 0);

    let miss_insert = empty_tree.match_and_insert_with(&miss_prompt, |_| Some("w0"));
    assert_eq!(miss_insert.matched_token_count, 0);
    assert_eq!(
        empty_tree.tenant_token_size(&Arc::from("w0")),
        2 * PAGE_SIZE
    );

    for hops in [1usize, 2, 3, 8, 9, 17, 18, 19, 24] {
        let tree = TokenTree::new();
        let prompt = build_hops(&tree, hops, "w1", 5_000);
        let nodes = collect_chain_nodes(&tree, &prompt);
        assert_eq!(nodes.len(), hops, "expected {hops} distinct hops");

        // Warm hit selecting existing owner.
        let hit = tree.match_and_insert_with(&prompt, |r| {
            assert_eq!(r.matched_token_count, hops * PAGE_SIZE);
            Some("w1")
        });
        assert_eq!(hit.matched_token_count, hops * PAGE_SIZE);
        assert_eq!(hit.tenant.as_ref(), "w1");
        assert_eq!(hit.matched_tenants.len(), 1);

        // Warm hit selecting a second tenant replays and attaches across inline (<= 2) and overflow hops.
        let other = tree.match_and_insert_with(&prompt, |r| {
            assert_eq!(r.matched_token_count, hops * PAGE_SIZE);
            Some("w2")
        });
        assert_eq!(other.matched_token_count, hops * PAGE_SIZE);
        assert_eq!(tree.tenant_token_size(&Arc::from("w2")), hops * PAGE_SIZE);

        // Extending one extra page beyond the terminal hop preserves all prior hops and path hash.
        let mut extended = prompt.clone();
        extended.extend_from_slice(&page_tokens(9_000 + hops as u32));
        let ext = tree.match_and_insert_with_hash(&extended, Some(777 + hops as u64), |r| {
            assert_eq!(r.matched_token_count, hops * PAGE_SIZE);
            Some("w2")
        });
        assert_eq!(ext.matched_token_count, hops * PAGE_SIZE);
        assert_eq!(
            tree.tenant_token_size(&Arc::from("w2")),
            (hops + 1) * PAGE_SIZE
        );

        // Second hit on extended chain matches all hops + 1 for w2.
        let check = tree.match_and_insert_with(&extended, |_| Some("w2"));
        assert_eq!(check.matched_token_count, (hops + 1) * PAGE_SIZE);
        assert_eq!(check.tenant.as_ref(), "w2");
    }
}

#[test]
fn overflow_path_lfu_retry_and_lost_edge_replay_credit_exact_hits() {
    const HOPS: usize = 22;

    // 1. Direct RetryInsert with 22-hop InlinePath (> 18 single-spill ceiling: 2 inline + 16 overflow)
    //    avoids double-crediting LFU.
    let tree = TokenTree::with_config(PAGE_SIZE, EvictionPolicy::Lfu);
    let prompt = build_hops(&tree, HOPS, "w1", 6_000);
    let nodes = collect_chain_nodes(&tree, &prompt);
    assert_eq!(nodes.len(), HOPS);
    for node in &nodes {
        node.hit_count.store(1, Ordering::Relaxed);
    }

    let mut path = InlinePath::new();
    for (i, node) in nodes.iter().enumerate() {
        let key = page_key_of(&prompt[i * PAGE_SIZE..], PAGE_SIZE);
        path.push(ReplayStep {
            node: Arc::clone(node),
            stamped: Some(intern_tenant("w1")),
            key,
            end: (i + 1) * PAGE_SIZE,
        });
    }
    let mut select = |_: &PrefixMatchResult| None;
    let mut retry = RetryInsert {
        tokens: &prompt,
        input_token_count: prompt.len(),
        path_hash: None,
        select: &mut select,
        credited_path: path.prefix(HOPS),
        emptied: &nodes[HOPS - 1],
        emptied_end: HOPS * PAGE_SIZE,
    };
    let retried = tree.retry_match_and_insert(&mut retry, || {});
    assert_eq!(retried.matched_token_count, HOPS * PAGE_SIZE);
    for (i, node) in nodes.iter().enumerate() {
        assert_eq!(
            node.hit_count.load(Ordering::Relaxed),
            1,
            "hop {i} must not be double-credited on LFU retry"
        );
    }

    // 2. LostEdge at hop 20 (inside overflow) via retry_insert_from_root preserves LFU counts on
    //    hops 0..20 while crediting hops 20..22 exactly once.
    let tree2 = TokenTree::with_config(PAGE_SIZE, EvictionPolicy::Lfu);
    let prompt2 = build_hops(&tree2, HOPS, "w1", 7_000);
    let nodes2 = collect_chain_nodes(&tree2, &prompt2);
    assert_eq!(nodes2.len(), HOPS);
    for node in &nodes2 {
        node.hit_count.store(0, Ordering::Relaxed);
    }
    let mut replayed = InlinePath::new();
    for (i, node) in nodes2.iter().enumerate() {
        let key = page_key_of(&prompt2[i * PAGE_SIZE..], PAGE_SIZE);
        replayed.push(ReplayStep {
            node: Arc::clone(node),
            stamped: Some(intern_tenant("w1")),
            key,
            end: (i + 1) * PAGE_SIZE,
        });
    }
    let w1 = intern_tenant("w1");
    let _ = tree2.retry_insert_from_root(
        &prompt2,
        w1,
        next_timestamp(),
        true,
        PAGE_SIZE,
        replayed.prefix(20),
    );
    for (i, node) in nodes2.iter().enumerate() {
        let expected = if i < 20 { 0 } else { 1 };
        assert_eq!(
            node.hit_count.load(Ordering::Relaxed),
            expected,
            "hop {i} LFU count after retry_insert_from_root(replayed_len=20)"
        );
    }
}

#[test]
fn touch_any_tenant_hit_skips_write_lock_and_miss_refreshes_cache() {
    let node = Node::new(make_tokens(1, 1));
    let (w1, w2) = (intern_tenant("w1"), intern_tenant("w2"));
    node.touch_tenant(&w1, 1, false);
    node.touch_tenant(&w2, 2, false);
    *node.last_tenant.write() = Some(w1.clone());

    // The wrapper counter proves cached hits at ts = 16, 32, 48 never attempt
    // `last_tenant.try_write()` (even unlocked), and holding a shared read guard across the final
    // `(64, true)` hit proves timestamp + LFU updates still succeed without a writer lock.
    let ((), hit_writes) = last_tenant_try_writes_during(|| {
        for ts in 10..=63 {
            let track_lfu = ts % 2 == 0;
            let picked = node.touch_any_tenant(ts, track_lfu).expect("owned");
            assert!(Arc::ptr_eq(&picked, &w1));
            assert_eq!(node.tenant_last_access_time.get(&w1), Some(ts));
        }
    });
    assert_eq!(hit_writes, 0, "cached hits must skip last_tenant.try_write");
    assert_eq!(node.hit_count.load(Ordering::Relaxed), 27);

    let read_guard = node.last_tenant.read();
    let (picked_under_read, guarded_writes) =
        last_tenant_try_writes_during(|| node.touch_any_tenant(64, true).expect("owned"));
    assert!(Arc::ptr_eq(&picked_under_read, &w1));
    assert_eq!(guarded_writes, 0);
    assert_eq!(node.tenant_last_access_time.get(&w1), Some(64));
    assert_eq!(node.hit_count.load(Ordering::Relaxed), 28);
    let (contended_write, contended_writes) =
        last_tenant_try_writes_during(|| node.last_tenant.try_write());
    assert!(contended_write.is_none());
    assert_eq!(contended_writes, 1);
    drop(read_guard);

    // Miss when cached tenant is evicted calls `last_tenant.try_write()` once and counts LFU.
    node.tenant_last_access_time.remove("w1");
    let (picked, miss_writes) =
        last_tenant_try_writes_during(|| node.touch_any_tenant(70, true).expect("w2 remains"));
    assert_eq!(
        miss_writes, 1,
        "cache miss must attempt last_tenant.try_write once"
    );
    assert!(Arc::ptr_eq(&picked, &w2));
    assert_eq!(node.tenant_last_access_time.get(&w2), Some(70));
    assert_eq!(node.hit_count.load(Ordering::Relaxed), 29);
    assert!(node
        .last_tenant
        .read()
        .as_ref()
        .is_some_and(|t| Arc::ptr_eq(t, &w2)));

    // Confirm `touch_existing_tenant` at `ts & 0xF == 0` trips the counter, proving the hit test
    // above would catch a regression calling `touch_existing_tenant`.
    let (touched, existing_writes) =
        last_tenant_try_writes_during(|| node.touch_existing_tenant(&w2, 80, false));
    assert!(touched);
    assert_eq!(existing_writes, 1);

    // Empty node returns None and neither writes `last_tenant` nor bumps hit_count.
    node.tenant_last_access_time.remove("w2");
    let (empty_pick, empty_writes) =
        last_tenant_try_writes_during(|| node.touch_any_tenant(81, true));
    assert!(empty_pick.is_none());
    assert_eq!(empty_writes, 0);
    assert_eq!(node.hit_count.load(Ordering::Relaxed), 29);
}

#[test]
fn concurrent_deep_hits_and_evictions_keep_exact_accounting() {
    for policy in [EvictionPolicy::Lru, EvictionPolicy::Lfu] {
        let tree = TokenTree::with_config(PAGE_SIZE, policy);
        let prompt = build_hops(&tree, 20, "w0", 8_000);
        for w in 1..4 {
            tree.insert_tokens(&prompt, &format!("w{w}"));
        }
        let barrier = Barrier::new(8);
        thread::scope(|scope| {
            for t in 0..8 {
                let (tree, prompt, barrier) = (&tree, &prompt, &barrier);
                scope.spawn(move || {
                    barrier.wait();
                    let name = format!("w{}", t % 4);
                    for round in 0..64 {
                        if t == 7 && round % 16 == 0 {
                            tree.evict_tenant(&Arc::from("w3"), 5 * PAGE_SIZE);
                        } else {
                            let res = tree.match_and_insert_with(prompt, |_| Some(name.as_str()));
                            assert_eq!(
                                res.matched_token_count,
                                prompt.len(),
                                "policy={policy:?} t={t} round={round}: w0..w2 keep all 20 pages live"
                            );
                            assert!(!res.matched_tenants.is_empty());
                        }
                    }
                });
            }
        });
        // Thread 7 performs 15 full-chain inserts for w3 after its final eviction at round 48.
        assert_eq!(
            tree.tenant_token_size(&Arc::from("w3")),
            prompt.len(),
            "policy={policy:?}: w3 must re-own all 20 pages after join"
        );
        for (hop, node) in collect_chain_nodes(&tree, &prompt).iter().enumerate() {
            assert!(
                node.tenant_last_access_time.contains_key("w3"),
                "policy={policy:?}: w3 missing from hop {hop}"
            );
        }
        let mut accounted: HashMap<String, usize> = HashMap::new();
        let mut stack = vec![Arc::clone(&tree.root)];
        while let Some(node) = stack.pop() {
            let edge_len = node.tokens.read().len();
            if edge_len > 0 {
                for entry in &node.tenant_last_access_time {
                    *accounted.entry(entry.key().to_string()).or_default() += edge_len;
                }
            }
            for child in &node.children {
                stack.push(Arc::clone(child.value()));
            }
        }
        for (tenant, expected) in accounted {
            assert_eq!(
                tree.tenant_token_size(&Arc::from(tenant.as_str())),
                expected,
                "policy={policy:?} tenant={tenant}"
            );
        }
    }
}

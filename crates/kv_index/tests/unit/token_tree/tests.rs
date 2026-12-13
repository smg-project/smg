use std::{
    sync::{atomic::AtomicBool, Arc},
    thread,
    time::{Duration, Instant},
};

use super::*;

/// `body(tree, t)` on `num_threads` scoped threads at once, `t` the thread's
/// index; every thread is joined, and a panic in one re-raised, before this
/// returns.
fn on_threads(tree: &TokenTree, num_threads: usize, body: impl Fn(&TokenTree, usize) + Sync) {
    let body = &body;
    thread::scope(|scope| {
        for t in 0..num_threads {
            scope.spawn(move || body(tree, t));
        }
    });
}

/// Helper to create a page-aligned token sequence starting from `base`.
/// Creates `pages` full pages of tokens.
fn make_tokens(base: u32, pages: usize) -> Vec<TokenId> {
    (0..(pages * PAGE_SIZE)).map(|i| base + i as u32).collect()
}

/// Three page-aligned paths that share their first page and differ in the
/// second: the branching shape the matching and eviction tests read.
fn branching_paths() -> (Vec<TokenId>, Vec<TokenId>, Vec<TokenId>) {
    let branch = |second: u32| {
        let mut tokens = make_tokens(1, 1);
        tokens.extend(make_tokens(second, 1));
        tokens
    };
    (branch(100), branch(200), branch(300))
}

#[test]
fn test_basic_insert_match() {
    let tree = TokenTree::new();

    // Insert 2 pages (32 tokens)
    let tokens = make_tokens(1, 2);
    tree.insert_tokens(&tokens, "tenant1");

    // Exact match
    let result = tree.match_prefix_with_counts(&tokens);
    assert_eq!(result.matched_token_count, 32);
    assert_eq!(result.tenant.as_ref(), "tenant1");

    // Match first page only
    let first_page = make_tokens(1, 1);
    let result = tree.match_prefix_with_counts(&first_page);
    assert_eq!(result.matched_token_count, PAGE_SIZE);
    assert_eq!(result.tenant.as_ref(), "tenant1");

    // Match with extra tokens (truncated to page boundary)
    let mut extended = tokens.clone();
    extended.extend([100, 101, 102, 103, 104]);
    let result = tree.match_prefix_with_counts(&extended);
    assert_eq!(result.matched_token_count, 32);
}

#[test]
fn test_short_sequences_skipped() {
    let tree = TokenTree::new();

    // Sequences shorter than PAGE_SIZE are skipped
    tree.insert_tokens(&[1, 2, 3, 4, 5], "tenant1");

    // Should have no entries (too short)
    let counts = tree.get_tenant_token_counts();
    assert!(counts.is_empty() || counts.get("tenant1").copied().unwrap_or(0) == 0);

    // Lookup also returns 0 for short sequences
    let result = tree.match_prefix_with_counts(&[1, 2, 3, 4, 5]);
    assert_eq!(result.matched_token_count, 0);
    assert_eq!(result.input_token_count, 5);
}

#[test]
fn test_multiple_tenants() {
    let tree = TokenTree::new();

    let tokens = make_tokens(1, 1);
    tree.insert_tokens(&tokens, "tenant1");
    tree.insert_tokens(&tokens, "tenant2");

    let result = tree.match_prefix_with_counts(&tokens);
    assert_eq!(result.matched_token_count, PAGE_SIZE);
    // Either tenant is valid
    assert!(result.tenant.as_ref() == "tenant1" || result.tenant.as_ref() == "tenant2");
}

#[test]
fn test_prefix_split() {
    let tree = TokenTree::new();

    // Insert 3 pages first
    let long_tokens = make_tokens(1, 3);
    tree.insert_tokens(&long_tokens, "tenant1");

    // Insert 1 page (causes split)
    let short_tokens = make_tokens(1, 1);
    tree.insert_tokens(&short_tokens, "tenant2");

    // Short match
    let result = tree.match_prefix_with_counts(&short_tokens);
    assert_eq!(result.matched_token_count, PAGE_SIZE);

    // Long match
    let result = tree.match_prefix_with_counts(&long_tokens);
    assert_eq!(result.matched_token_count, 3 * PAGE_SIZE);
    assert_eq!(result.tenant.as_ref(), "tenant1");
}

#[test]
fn test_empty_input() {
    let tree = TokenTree::new();

    let tokens = make_tokens(1, 1);
    tree.insert_tokens(&tokens, "tenant1");

    let result = tree.match_prefix_with_counts(&[]);
    assert_eq!(result.matched_token_count, 0);
    assert_eq!(result.input_token_count, 0);
}

#[test]
fn test_matched_tenants_all_holders_of_deepest_node() {
    let tree = TokenTree::new();
    let tokens = make_tokens(1, 2);
    tree.insert_tokens(&tokens, "tenant1");
    tree.insert_tokens(&tokens, "tenant2");
    // tenant3 holds only the first page — not the deepest matched node.
    tree.insert_tokens(&make_tokens(1, 1), "tenant3");

    let result = tree.match_prefix_with_counts(&tokens);
    assert_eq!(result.matched_token_count, 32);
    let mut tenants: Vec<&str> = result.matched_tenants.iter().map(AsRef::as_ref).collect();
    tenants.sort_unstable();
    assert_eq!(tenants, ["tenant1", "tenant2"]);
}

#[test]
fn test_matched_tenants_empty_on_no_match() {
    let tree = TokenTree::new();
    tree.insert_tokens(&make_tokens(1, 1), "tenant1");

    let result = tree.match_prefix_with_counts(&make_tokens(1000, 1));
    assert_eq!(result.matched_token_count, 0);
    assert!(result.matched_tenants.is_empty());
}

#[test]
fn test_matched_tenants_capped() {
    let tree = TokenTree::new();
    let tokens = make_tokens(1, 1);
    for i in 0..(MATCHED_TENANTS_CAP + 4) {
        tree.insert_tokens(&tokens, &format!("tenant{i}"));
    }

    let result = tree.match_prefix_with_counts(&tokens);
    assert_eq!(result.matched_token_count, PAGE_SIZE);
    assert_eq!(result.matched_tenants.len(), MATCHED_TENANTS_CAP);
}

#[test]
fn test_match_and_insert_with_populates_matched_tenants() {
    let tree = TokenTree::new();
    let tokens = make_tokens(1, 2);
    tree.insert_tokens(&tokens, "tenant1");
    tree.insert_tokens(&tokens, "tenant2");

    let result = tree.match_and_insert_with(&tokens, |result| {
        let mut tenants: Vec<&str> = result.matched_tenants.iter().map(AsRef::as_ref).collect();
        tenants.sort_unstable();
        assert_eq!(tenants, ["tenant1", "tenant2"]);
        Some("tenant3")
    });
    assert_eq!(result.matched_token_count, 32);

    // The insert made tenant3 a holder of the same path.
    let result = tree.match_prefix_with_counts(&tokens);
    assert!(result
        .matched_tenants
        .iter()
        .any(|tenant| tenant.as_ref() == "tenant3"));
}

#[test]
fn test_no_match() {
    let tree = TokenTree::new();

    let tokens = make_tokens(1, 1);
    tree.insert_tokens(&tokens, "tenant1");

    // Different page key
    let other = make_tokens(1000, 1);
    let result = tree.match_prefix_with_counts(&other);
    assert_eq!(result.matched_token_count, 0);
}

#[test]
fn test_eviction() {
    let tree = TokenTree::new();

    let tokens1 = make_tokens(1, 2);
    let tokens2 = make_tokens(1, 3);
    tree.insert_tokens(&tokens1, "tenant1");
    tree.insert_tokens(&tokens2, "tenant1");

    let counts = tree.get_tenant_token_counts();
    assert!(counts.get("tenant1").unwrap() > &0);

    tree.evict(&TenantId::from("tenant1"), 0);

    // After eviction, counts should be reduced
    let new_counts = tree.get_tenant_token_counts();
    let new_count = new_counts.get("tenant1").copied().unwrap_or(0);
    assert!(new_count < *counts.get("tenant1").unwrap());
}

#[test]
fn test_concurrent_insert_match() {
    let tree = Arc::new(TokenTree::new());
    let mut handles = vec![];

    // Spawn inserters - use page-aligned sequences
    for i in 0..4 {
        let tree = Arc::clone(&tree);
        handles.push(thread::spawn(move || {
            for j in 0..100 {
                let base = (i * 1000000 + j * 1000) as u32;
                let tokens = make_tokens(base, 2);
                tree.insert_tokens(&tokens, &format!("tenant{i}"));
            }
        }));
    }

    // Spawn matchers
    for i in 0..4 {
        let tree = Arc::clone(&tree);
        handles.push(thread::spawn(move || {
            for j in 0..100 {
                let base = (i * 1000000 + j * 1000) as u32;
                let tokens = make_tokens(base, 2);
                let _ = tree.match_prefix_with_counts(&tokens);
            }
        }));
    }

    for handle in handles {
        handle.join().unwrap();
    }
}

#[test]
fn test_prefix_match_with_counts() {
    let tree = TokenTree::new();

    let tokens = make_tokens(1, 2);
    tree.insert_tokens(&tokens, "tenant1");

    // Exact match
    let result = tree.match_prefix_with_counts(&tokens);
    assert_eq!(result.matched_token_count, 2 * PAGE_SIZE);
    assert_eq!(result.input_token_count, 2 * PAGE_SIZE);

    // Match first page
    let first_page = make_tokens(1, 1);
    let result = tree.match_prefix_with_counts(&first_page);
    assert_eq!(result.matched_token_count, PAGE_SIZE);
    assert_eq!(result.input_token_count, PAGE_SIZE);

    // Extended input (aligned)
    let extended = make_tokens(1, 3);
    let result = tree.match_prefix_with_counts(&extended);
    assert_eq!(result.matched_token_count, 2 * PAGE_SIZE);
    assert_eq!(result.input_token_count, 3 * PAGE_SIZE);
}

#[test]
fn test_disjoint_paths() {
    let tree = TokenTree::new();

    let tokens1 = make_tokens(1, 1);
    let tokens2 = make_tokens(1000, 1);
    let tokens3 = make_tokens(2000, 1);

    tree.insert_tokens(&tokens1, "tenant1");
    tree.insert_tokens(&tokens2, "tenant2");
    tree.insert_tokens(&tokens3, "tenant3");

    let result = tree.match_prefix_with_counts(&tokens1);
    assert_eq!(result.matched_token_count, PAGE_SIZE);
    assert_eq!(result.tenant.as_ref(), "tenant1");

    let result = tree.match_prefix_with_counts(&tokens2);
    assert_eq!(result.matched_token_count, PAGE_SIZE);
    assert_eq!(result.tenant.as_ref(), "tenant2");

    let result = tree.match_prefix_with_counts(&tokens3);
    assert_eq!(result.matched_token_count, PAGE_SIZE);
    assert_eq!(result.tenant.as_ref(), "tenant3");
}

#[test]
fn test_branching_paths() {
    let tree = TokenTree::new();

    // Common first page, different second page
    let (tokens1, tokens2, tokens3) = branching_paths();

    tree.insert_tokens(&tokens1, "tenant1");
    tree.insert_tokens(&tokens2, "tenant2");
    tree.insert_tokens(&tokens3, "tenant3");

    let result = tree.match_prefix_with_counts(&tokens1);
    assert_eq!(result.matched_token_count, 2 * PAGE_SIZE);
    assert_eq!(result.tenant.as_ref(), "tenant1");

    let result = tree.match_prefix_with_counts(&tokens2);
    assert_eq!(result.matched_token_count, 2 * PAGE_SIZE);
    assert_eq!(result.tenant.as_ref(), "tenant2");

    // Partial match at branch point
    let first_page = make_tokens(1, 1);
    let result = tree.match_prefix_with_counts(&first_page);
    assert_eq!(result.matched_token_count, PAGE_SIZE);
}

#[test]
fn test_radix_tree_trait() {
    let tree = TokenTree::new();

    let tokens = make_tokens(1, 2);
    RadixTree::insert(&tree, &tokens, "tenant1");

    let tenant = RadixTree::prefix_match(&tree, &tokens);
    assert!(tenant.is_some());
    assert_eq!(tenant.unwrap().as_ref(), "tenant1");

    // Extended input - should match 2 pages (short sequences get 0)
    let extended = make_tokens(1, 3);
    let result = RadixTree::prefix_match_with_counts(&tree, &extended);
    assert_eq!(result.matched_count(), 2 * PAGE_SIZE);
    assert_eq!(result.input_count(), 3 * PAGE_SIZE);

    assert!(RadixTree::tenant_size(&tree, &TenantId::from("tenant1")) > 0);
}

#[test]
fn test_clear() {
    let tree = TokenTree::new();

    let tokens1 = make_tokens(1, 1);
    let tokens2 = make_tokens(1000, 1);
    tree.insert_tokens(&tokens1, "tenant1");
    tree.insert_tokens(&tokens2, "tenant2");

    assert!(!tree.get_tenant_token_counts().is_empty());

    tree.clear();

    assert!(tree.get_tenant_token_counts().is_empty());
    let result = tree.match_prefix_with_counts(&tokens1);
    assert_eq!(result.matched_token_count, 0);
}

#[test]
fn test_tenant_token_count() {
    let tree = TokenTree::new();

    let tokens1 = make_tokens(1, 2);
    let tokens2 = make_tokens(1, 3);
    let tokens3 = make_tokens(1000, 1);
    tree.insert_tokens(&tokens1, "tenant1");
    tree.insert_tokens(&tokens2, "tenant1");
    tree.insert_tokens(&tokens3, "tenant2");

    let tenant1_id: TenantId = Arc::from("tenant1");
    let tenant2_id: TenantId = Arc::from("tenant2");

    assert!(tree.tenant_token_size(&tenant1_id) >= PAGE_SIZE);
    assert!(tree.tenant_token_size(&tenant2_id) >= PAGE_SIZE);

    let counts = tree.get_tenant_token_counts();
    assert!(counts.contains_key("tenant1"));
    assert!(counts.contains_key("tenant2"));
}

#[test]
fn test_cold_start() {
    let tree = TokenTree::new();
    // Short sequences return 0 (no cache benefit)
    let result = tree.match_prefix_with_counts(&[1, 2, 3, 4, 5]);
    assert_eq!(result.matched_token_count, 0);
    assert_eq!(result.input_token_count, 5);

    // Page-sized sequences also return 0 on empty tree
    let tokens = make_tokens(1, 1);
    let result = tree.match_prefix_with_counts(&tokens);
    assert_eq!(result.matched_token_count, 0);
    assert_eq!(result.input_token_count, PAGE_SIZE);
}

#[test]
fn test_exact_match_seq() {
    let tree = TokenTree::new();

    for i in 0..100 {
        let base = (i * 1000) as u32;
        let tokens = make_tokens(base, 2);
        tree.insert_tokens(&tokens, &format!("tenant{i}"));
    }

    for i in 0..100 {
        let base = (i * 1000) as u32;
        let tokens = make_tokens(base, 2);
        let result = tree.match_prefix_with_counts(&tokens);
        assert_eq!(result.matched_token_count, 2 * PAGE_SIZE);
        assert_eq!(result.tenant.as_ref(), &format!("tenant{i}"));
    }
}

#[test]
fn test_exact_match_concurrent() {
    let tree = TokenTree::new();
    let num_threads = 8;
    let entries_per_thread = 100;

    // Insert phase
    on_threads(&tree, num_threads, |tree, t| {
        for i in 0..entries_per_thread {
            let base = (t * 1000000 + i * 1000) as u32;
            let tokens = make_tokens(base, 2);
            tree.insert_tokens(&tokens, &format!("tenant{t}"));
        }
    });

    // Match phase
    on_threads(&tree, num_threads, |tree, t| {
        for i in 0..entries_per_thread {
            let base = (t * 1000000 + i * 1000) as u32;
            let tokens = make_tokens(base, 2);
            let result = tree.match_prefix_with_counts(&tokens);
            assert_eq!(result.matched_token_count, 2 * PAGE_SIZE);
            assert_eq!(result.tenant.as_ref(), &format!("tenant{t}"));
        }
    });
}

#[test]
fn test_partial_match_concurrent() {
    let tree = TokenTree::new();
    let num_threads = 8;
    let entries_per_thread = 100;

    // Insert full sequences (3 pages)
    on_threads(&tree, num_threads, |tree, t| {
        for i in 0..entries_per_thread {
            let base = (t * 1000000 + i * 1000) as u32;
            let tokens = make_tokens(base, 3);
            tree.insert_tokens(&tokens, &format!("tenant{t}"));
        }
    });

    // Match with partial (1 page)
    on_threads(&tree, num_threads, |tree, t| {
        for i in 0..entries_per_thread {
            let base = (t * 1000000 + i * 1000) as u32;
            let partial = make_tokens(base, 1);
            let result = tree.match_prefix_with_counts(&partial);
            assert_eq!(result.matched_token_count, PAGE_SIZE);
        }
    });
}

#[test]
fn test_group_prefix_insert_match_concurrent() {
    let tree = TokenTree::new();
    let num_threads = 8;

    // All threads share the same prefix (1 page)
    let common_prefix = make_tokens(100, 1);

    on_threads(&tree, num_threads, |tree, t| {
        for i in 0..50 {
            let mut tokens = common_prefix.clone();
            let suffix = make_tokens((t * 10000 + i * 100) as u32, 1);
            tokens.extend(suffix);
            tree.insert_tokens(&tokens, &format!("tenant{t}"));
        }
    });

    // Verify prefix matching works
    let result = tree.match_prefix_with_counts(&common_prefix);
    assert_eq!(result.matched_token_count, PAGE_SIZE);
}

#[test]
fn test_mixed_concurrent_insert_match() {
    let tree = Arc::new(TokenTree::new());
    let num_threads = 4;

    // Pre-populate some data
    for i in 0..100 {
        let base = (i * 1000) as u32;
        let tokens = make_tokens(base, 2);
        tree.insert_tokens(&tokens, &format!("initial{i}"));
    }

    let mut handles = vec![];

    // Concurrent inserters
    for t in 0..num_threads {
        let tree = Arc::clone(&tree);
        handles.push(thread::spawn(move || {
            for i in 0..100 {
                let base = (10000000 + t * 100000 + i * 1000) as u32;
                let tokens = make_tokens(base, 2);
                tree.insert_tokens(&tokens, &format!("new_tenant{t}"));
            }
        }));
    }

    // Concurrent matchers (matching existing data)
    for t in 0..num_threads {
        let tree = Arc::clone(&tree);
        handles.push(thread::spawn(move || {
            for _ in 0..100 {
                let base = ((t * 10) * 1000) as u32;
                let tokens = make_tokens(base, 2);
                let result = tree.match_prefix_with_counts(&tokens);
                assert!(result.matched_token_count > 0);
            }
        }));
    }

    for handle in handles {
        handle.join().unwrap();
    }
}

#[test]
fn test_simple_eviction() {
    let tree = TokenTree::new();

    let tokens1 = make_tokens(1, 2);
    let tokens2 = make_tokens(1000, 2);
    tree.insert_tokens(&tokens1, "tenant1");
    tree.insert_tokens(&tokens2, "tenant2");

    let tenant1_id: TenantId = Arc::from("tenant1");
    tree.evict_tenant(&tenant1_id, 0);

    // tenant2 should still work
    let result = tree.match_prefix_with_counts(&tokens2);
    assert_eq!(result.matched_token_count, 2 * PAGE_SIZE);
    assert_eq!(result.tenant.as_ref(), "tenant2");
}

#[test]
fn test_advanced_eviction() {
    let tree = TokenTree::new();

    // Insert multiple paths for tenant1
    let (tokens1, tokens2, tokens3) = branching_paths();

    tree.insert_tokens(&tokens1, "tenant1");
    tree.insert_tokens(&tokens2, "tenant1");
    tree.insert_tokens(&tokens3, "tenant1");

    let tenant1_id: TenantId = Arc::from("tenant1");

    // Partial eviction
    let initial_size = tree.tenant_token_size(&tenant1_id);
    tree.evict_tenant(&tenant1_id, initial_size / 2);
    let after_size = tree.tenant_token_size(&tenant1_id);

    assert!(after_size <= initial_size);
}

#[test]
fn test_concurrent_operations_with_eviction() {
    let tree = Arc::new(TokenTree::new());
    let num_threads = 4;

    // Pre-populate
    for i in 0..100 {
        let base = (i * 1000) as u32;
        let tokens = make_tokens(base, 2);
        tree.insert_tokens(&tokens, &format!("tenant{}", i % 4));
    }

    let mut handles = vec![];

    // Inserters
    for t in 0..num_threads {
        let tree = Arc::clone(&tree);
        handles.push(thread::spawn(move || {
            for i in 0..50 {
                let base = (10000000 + t * 100000 + i * 1000) as u32;
                let tokens = make_tokens(base, 2);
                tree.insert_tokens(&tokens, &format!("tenant{t}"));
            }
        }));
    }

    // Evictors
    for t in 0..num_threads {
        let tree = Arc::clone(&tree);
        handles.push(thread::spawn(move || {
            let tenant_id: TenantId = Arc::from(format!("tenant{t}"));
            for _ in 0..10 {
                tree.evict_tenant(&tenant_id, 50);
                thread::sleep(Duration::from_millis(1));
            }
        }));
    }

    // Matchers
    for _ in 0..num_threads {
        let tree = Arc::clone(&tree);
        handles.push(thread::spawn(move || {
            for i in 0..50 {
                let base = (i * 1000) as u32;
                let tokens = make_tokens(base, 1);
                let _ = tree.match_prefix_with_counts(&tokens);
            }
        }));
    }

    for handle in handles {
        handle.join().unwrap();
    }

    // Tree-wide total stays in sync with per-tenant counts.
    let sum: usize = tree.get_tenant_token_counts().values().sum();
    assert_eq!(tree.total_token_size(), sum);
}

#[test]
fn test_get_used_size_per_tenant() {
    let tree = TokenTree::new();

    let tokens1 = make_tokens(1, 2);
    let tokens2 = make_tokens(1, 3);
    let tokens3 = make_tokens(1000, 1);
    tree.insert_tokens(&tokens1, "tenant1");
    tree.insert_tokens(&tokens2, "tenant1");
    tree.insert_tokens(&tokens3, "tenant2");

    let counts = tree.get_tenant_token_counts();

    // tokens2 shares tokens1's full 2-page prefix: tenant1 owns exactly
    // 3 pages, not 2 + 3.
    assert_eq!(*counts.get("tenant1").unwrap(), 3 * PAGE_SIZE);
    assert_eq!(*counts.get("tenant2").unwrap(), PAGE_SIZE);
}

#[test]
fn repeat_insert_does_not_inflate_tenant_count() {
    let tree = TokenTree::new();
    let tokens = make_tokens(1, 3);

    tree.insert_tokens(&tokens, "tenant1");
    tree.insert_tokens(&tokens, "tenant1");
    tree.insert_tokens(&tokens, "tenant1");

    let counts = tree.get_tenant_token_counts();
    assert_eq!(*counts.get("tenant1").unwrap(), 3 * PAGE_SIZE);
}

#[test]
fn match_and_insert_with_repeat_keeps_count_stable() {
    let tree = TokenTree::new();
    let tokens = make_tokens(1, 3);

    for _ in 0..3 {
        tree.match_and_insert_with(&tokens, |_| Some("tenant1"));
    }

    let counts = tree.get_tenant_token_counts();
    assert_eq!(*counts.get("tenant1").unwrap(), 3 * PAGE_SIZE);
}

#[test]
fn match_and_insert_repeat_keeps_count_stable() {
    let tree = TokenTree::new();
    let tokens = make_tokens(1, 3);

    tree.match_and_insert(&tokens, "tenant1");
    tree.match_and_insert(&tokens, "tenant1");
    tree.match_and_insert(&tokens, "tenant1");

    let counts = tree.get_tenant_token_counts();
    assert_eq!(*counts.get("tenant1").unwrap(), 3 * PAGE_SIZE);
}

#[test]
fn test_prefix_match_tenant() {
    let tree = TokenTree::new();

    let tokens = make_tokens(1, 2);
    tree.insert_tokens(&tokens, "tenant1");
    tree.insert_tokens(&tokens, "tenant2");

    // Both tenants should have access time updated
    let result = tree.match_prefix_with_counts(&tokens);
    assert_eq!(result.matched_token_count, 2 * PAGE_SIZE);
    // tenant should be either tenant1 or tenant2 (last_tenant cache)
    assert!(result.tenant.as_ref() == "tenant1" || result.tenant.as_ref() == "tenant2");
}

#[test]
fn test_complex_tenant_eviction() {
    let tree = TokenTree::new();

    // Create overlapping paths (common first page, different second pages)
    let (tokens1, tokens2, tokens3) = branching_paths();

    tree.insert_tokens(&tokens1, "tenant1");
    tree.insert_tokens(&tokens2, "tenant2");
    tree.insert_tokens(&tokens3, "tenant1");

    let tenant1_id: TenantId = Arc::from("tenant1");
    tree.evict_tenant(&tenant1_id, 0);

    // tenant2's path should still work
    let result = tree.match_prefix_with_counts(&tokens2);
    assert_eq!(result.matched_token_count, 2 * PAGE_SIZE);
    assert_eq!(result.tenant.as_ref(), "tenant2");
}

#[test]
fn test_empty_node_cleanup_after_eviction() {
    // Test that empty nodes are removed from the tree after tenant eviction
    // This prevents memory bloat from orphaned nodes
    let tree = TokenTree::new();

    // Insert a path only owned by tenant1
    let tokens1 = make_tokens(500, 2); // Unique path
    tree.insert_tokens(&tokens1, "tenant1");

    // Verify tree has children before eviction
    assert!(
        !tree.root.children.is_empty(),
        "Tree should have children after insert"
    );

    // Evict tenant1 completely
    let tenant1_id: TenantId = Arc::from("tenant1");
    tree.evict_tenant(&tenant1_id, 0);

    // Verify empty nodes were cleaned up
    assert!(
        tree.root.children.is_empty(),
        "Empty nodes should be removed after tenant eviction"
    );

    // Verify tenant count is zero
    assert_eq!(tree.tenant_token_size(&tenant1_id), 0);
}

#[test]
fn test_partial_cleanup_shared_nodes() {
    // Test that shared nodes are NOT cleaned up when still owned by other tenants
    let tree = TokenTree::new();

    // Both tenants share the same path
    let tokens = make_tokens(100, 2);
    tree.insert_tokens(&tokens, "tenant1");
    tree.insert_tokens(&tokens, "tenant2");

    // Evict tenant1
    let tenant1_id: TenantId = Arc::from("tenant1");
    tree.evict_tenant(&tenant1_id, 0);

    // Tree should still have children (owned by tenant2)
    assert!(
        !tree.root.children.is_empty(),
        "Shared nodes should NOT be removed when other tenants exist"
    );

    // tenant2 should still work
    let result = tree.match_prefix_with_counts(&tokens);
    assert_eq!(result.matched_token_count, 2 * PAGE_SIZE);
    assert_eq!(result.tenant.as_ref(), "tenant2");
}

#[test]
fn test_leaf_first_eviction() {
    // Test that eviction follows leaf-first LRU like SGLang's radix cache
    //
    // Tree structure for tenant1:
    //   root -> [A: page1] -> [B: page2] -> [C: page3]
    //
    // When we evict, C (leaf) should be evicted first, then B, then A.
    // This ensures shared prefixes (like system prompts near root) survive longer.

    let tree = TokenTree::new();

    // Insert a 3-page path: A -> B -> C
    let path_abc = make_tokens(1, 3); // 3 pages
    tree.insert_tokens(&path_abc, "tenant1");

    // Also insert just the first page (shared prefix)
    let path_a = make_tokens(1, 1); // 1 page
    tree.insert_tokens(&path_a, "tenant1");

    // Initial count should be 3 pages (A, B, C share with the single A)
    let initial_count = tree.tenant_token_size(&Arc::from("tenant1"));
    assert_eq!(initial_count, 3 * PAGE_SIZE);

    // Evict to keep only 2 pages - should evict C (the leaf)
    let tenant1_id: TenantId = Arc::from("tenant1");
    tree.evict_tenant(&tenant1_id, 2 * PAGE_SIZE);

    // After evicting C, we should still match A and B
    let result = tree.match_prefix_with_counts(&path_abc);
    // Should match 2 pages (A and B), not 3
    assert!(
        result.matched_token_count <= 2 * PAGE_SIZE,
        "Expected at most 2 pages matched after evicting leaf, got {}",
        result.matched_token_count / PAGE_SIZE
    );

    // The prefix path should still work
    let result = tree.match_prefix_with_counts(&path_a);
    assert_eq!(
        result.matched_token_count, PAGE_SIZE,
        "Shared prefix A should still be cached"
    );

    // Evict more - should evict B (now the new leaf)
    tree.evict_tenant(&tenant1_id, PAGE_SIZE);

    // Now only A should remain
    let result = tree.match_prefix_with_counts(&path_abc);
    assert!(
        result.matched_token_count <= PAGE_SIZE,
        "Expected at most 1 page matched after evicting B"
    );

    // A should still work
    let result = tree.match_prefix_with_counts(&path_a);
    assert_eq!(
        result.matched_token_count, PAGE_SIZE,
        "Root prefix A should survive longest"
    );
}

/// Two leaves of one tenant with one stamp reach the eviction heap in the order
/// of a walk of the children first, in map order, and the heap breaks their tie
/// by that order: an eviction of one page takes the leaf that walk reaches first.
#[test]
fn a_tie_of_stamps_evicts_the_leaf_a_walk_reaches_first() {
    let tree = TokenTree::with_policy(EvictionPolicy::Lru);
    let tenant: TenantId = Arc::from("tenant1");
    tree.insert_tokens(&make_tokens(1, 1), "tenant1");
    tree.insert_tokens(&make_tokens(1000, 1), "tenant1");
    let leaves: Vec<NodeRef> = tree
        .root
        .children
        .iter()
        .map(|child| Arc::clone(child.value()))
        .collect();
    assert_eq!(leaves.len(), 2, "two leaves under the root");
    for leaf in &leaves {
        leaf.tenant_last_access_time.insert(Arc::clone(&tenant), 7);
    }

    tree.evict_tenant(&tenant, PAGE_SIZE);

    let kept: Vec<bool> = leaves
        .iter()
        .map(|leaf| leaf.tenant_last_access_time.contains_key("tenant1"))
        .collect();
    assert_eq!(
        kept,
        [false, true],
        "the first leaf in map order goes first"
    );
}

#[test]
fn test_existing_is_prefix_of_new() {
    let tree = TokenTree::new();

    // Insert shorter first (1 page)
    let short_tokens = make_tokens(1, 1);
    tree.insert_tokens(&short_tokens, "tenant1");

    // Insert longer (3 pages)
    let long_tokens = make_tokens(1, 3);
    tree.insert_tokens(&long_tokens, "tenant2");

    // Short match
    let result = tree.match_prefix_with_counts(&short_tokens);
    assert_eq!(result.matched_token_count, PAGE_SIZE);

    // Long match
    let result = tree.match_prefix_with_counts(&long_tokens);
    assert_eq!(result.matched_token_count, 3 * PAGE_SIZE);
    assert_eq!(result.tenant.as_ref(), "tenant2");
}

#[test]
fn test_prefix_match_with_counts_accuracy() {
    let tree = TokenTree::new();

    // Insert 4 pages
    let tokens = make_tokens(1, 4);
    tree.insert_tokens(&tokens, "tenant1");

    // Exact match
    let result = tree.match_prefix_with_counts(&tokens);
    assert_eq!(result.matched_token_count, 4 * PAGE_SIZE);
    assert_eq!(result.input_token_count, 4 * PAGE_SIZE);

    // Partial match (2 pages)
    let partial = make_tokens(1, 2);
    let result = tree.match_prefix_with_counts(&partial);
    assert_eq!(result.matched_token_count, 2 * PAGE_SIZE);
    assert_eq!(result.input_token_count, 2 * PAGE_SIZE);

    // Extended match (input longer than inserted)
    let extended = make_tokens(1, 6);
    let result = tree.match_prefix_with_counts(&extended);
    assert_eq!(result.matched_token_count, 4 * PAGE_SIZE);
    assert_eq!(result.input_token_count, 6 * PAGE_SIZE);
}

#[test]
fn test_multiple_splits_same_path() {
    let tree = TokenTree::new();

    // Insert 4 pages first
    let tokens4 = make_tokens(1, 4);
    tree.insert_tokens(&tokens4, "tenant1");

    // Insert 3 pages
    let tokens3 = make_tokens(1, 3);
    tree.insert_tokens(&tokens3, "tenant2");

    // Insert 2 pages
    let tokens2 = make_tokens(1, 2);
    tree.insert_tokens(&tokens2, "tenant3");

    // Insert 1 page
    let tokens1 = make_tokens(1, 1);
    tree.insert_tokens(&tokens1, "tenant4");

    // All should match correctly
    let result = tree.match_prefix_with_counts(&tokens1);
    assert_eq!(result.matched_token_count, PAGE_SIZE);

    let result = tree.match_prefix_with_counts(&tokens2);
    assert_eq!(result.matched_token_count, 2 * PAGE_SIZE);

    let result = tree.match_prefix_with_counts(&tokens3);
    assert_eq!(result.matched_token_count, 3 * PAGE_SIZE);

    let result = tree.match_prefix_with_counts(&tokens4);
    assert_eq!(result.matched_token_count, 4 * PAGE_SIZE);
}

#[test]
fn test_high_contention_same_prefix() {
    let tree = TokenTree::new();
    let prefix = make_tokens(100, 1);
    let num_threads = 16;

    on_threads(&tree, num_threads, |tree, t| {
        for i in 0..100 {
            let mut tokens = prefix.clone();
            let suffix = make_tokens((t * 10000 + i * 100) as u32, 1);
            tokens.extend(suffix);
            tree.insert_tokens(&tokens, &format!("tenant{t}"));
        }
    });

    // Verify prefix matching
    let result = tree.match_prefix_with_counts(&prefix);
    assert_eq!(result.matched_token_count, PAGE_SIZE);
}

#[test]
fn test_rapid_insert_remove_cycles() {
    let tree = TokenTree::new();
    let num_threads = 4;

    on_threads(&tree, num_threads, |tree, t| {
        let tenant_id: TenantId = Arc::from(format!("tenant{t}"));
        for cycle in 0..10 {
            // Insert
            for i in 0..20 {
                let base = (t * 10000000 + cycle * 100000 + i * 1000) as u32;
                let tokens = make_tokens(base, 2);
                tree.insert_tokens(&tokens, &format!("tenant{t}"));
            }
            // Evict
            tree.evict_tenant(&tenant_id, 10);
        }
    });
}

#[test]
fn test_eviction_empty_tree() {
    let tree = TokenTree::new();
    let tenant_id: TenantId = Arc::from("nonexistent");

    // Should not panic
    tree.evict_tenant(&tenant_id, 0);
    tree.evict_tenant(&tenant_id, 100);
}

#[test]
fn test_eviction_zero_max_size() {
    let tree = TokenTree::new();

    let tokens1 = make_tokens(1, 2);
    let tokens2 = make_tokens(1000, 2);
    tree.insert_tokens(&tokens1, "tenant1");
    tree.insert_tokens(&tokens2, "tenant1");

    let tenant_id: TenantId = Arc::from("tenant1");
    tree.evict_tenant(&tenant_id, 0);

    // Eviction with max_size=0 should remove entries
    let size = tree.tenant_token_size(&tenant_id);
    assert!(size < 4 * PAGE_SIZE);
}

#[test]
fn test_eviction_single_tenant_all_entries() {
    let tree = TokenTree::new();

    // Insert multiple entries for one tenant
    for i in 0..10 {
        let base = (i * 1000) as u32;
        let tokens = make_tokens(base, 2);
        tree.insert_tokens(&tokens, "tenant1");
    }

    let tenant_id: TenantId = Arc::from("tenant1");
    let initial_size = tree.tenant_token_size(&tenant_id);
    assert!(initial_size > 0);

    tree.evict_tenant(&tenant_id, 0);

    let final_size = tree.tenant_token_size(&tenant_id);
    assert!(final_size < initial_size);
}

#[test]
fn test_last_tenant_cache_update() {
    let tree = TokenTree::new();

    let tokens = make_tokens(1, 1);
    tree.insert_tokens(&tokens, "tenant1");
    tree.insert_tokens(&tokens, "tenant2");

    // First match
    let result1 = tree.match_prefix_with_counts(&tokens);
    let first_tenant = result1.tenant.clone();

    // Match again - should get cached tenant
    let result2 = tree.match_prefix_with_counts(&tokens);
    assert_eq!(result2.tenant, first_tenant);
}

#[test]
fn test_stale_cache_after_tenant_removal() {
    let tree = TokenTree::new();

    let tokens = make_tokens(1, 2);
    tree.insert_tokens(&tokens, "tenant1");
    tree.insert_tokens(&tokens, "tenant2");

    // Match to populate cache
    let _ = tree.match_prefix_with_counts(&tokens);

    // Evict one tenant
    let tenant1_id: TenantId = Arc::from("tenant1");
    tree.evict_tenant(&tenant1_id, 0);

    // Match should still work (tenant2 or cache still valid)
    let result = tree.match_prefix_with_counts(&tokens);
    assert_eq!(result.matched_token_count, 2 * PAGE_SIZE);
}

#[test]
fn test_token_count_consistency_after_operations() {
    let tree = TokenTree::new();

    // Insert
    let tokens1 = make_tokens(1, 3);
    let tokens2 = make_tokens(1, 5);
    tree.insert_tokens(&tokens1, "tenant1");
    tree.insert_tokens(&tokens2, "tenant1");

    let tenant1_id: TenantId = Arc::from("tenant1");
    let count1 = tree.tenant_token_size(&tenant1_id);
    assert!(count1 >= PAGE_SIZE);

    // Partial eviction
    tree.evict_tenant(&tenant1_id, count1 / 2);
    let count2 = tree.tenant_token_size(&tenant1_id);
    assert!(count2 <= count1);

    // Insert more
    let tokens3 = make_tokens(2000, 2);
    tree.insert_tokens(&tokens3, "tenant1");
    let count3 = tree.tenant_token_size(&tenant1_id);
    assert!(count3 >= count2);
}

#[test]
fn test_tree_structure_integrity_after_stress() {
    let tree = TokenTree::new();
    let num_threads = 8;

    // Stress insert
    on_threads(&tree, num_threads, |tree, t| {
        for i in 0..200 {
            let base = (t * 10000000 + i * 1000) as u32;
            let tokens = make_tokens(base, 2);
            tree.insert_tokens(&tokens, &format!("tenant{t}"));
        }
    });

    // Verify structure by matching
    for t in 0..num_threads {
        for i in 0..10 {
            let base = (t * 10000000 + i * 1000) as u32;
            let tokens = make_tokens(base, 2);
            let result = tree.match_prefix_with_counts(&tokens);
            assert_eq!(result.matched_token_count, 2 * PAGE_SIZE);
        }
    }
}

#[test]
fn test_very_long_sequences() {
    let tree = TokenTree::new();

    // Insert a very long sequence (64 pages = 1024 tokens)
    let long_seq = make_tokens(1, 64);
    tree.insert_tokens(&long_seq, "tenant1");

    // Match the full sequence
    let result = tree.match_prefix_with_counts(&long_seq);
    assert_eq!(result.matched_token_count, 64 * PAGE_SIZE);
    assert_eq!(result.tenant.as_ref(), "tenant1");

    // Match a prefix (32 pages)
    let prefix = make_tokens(1, 32);
    let result = tree.match_prefix_with_counts(&prefix);
    assert_eq!(result.matched_token_count, 32 * PAGE_SIZE);
}

#[test]
fn test_many_tenants_same_path() {
    let tree = TokenTree::new();

    let tokens = make_tokens(1, 2);

    for i in 0..100 {
        tree.insert_tokens(&tokens, &format!("tenant{i}"));
    }

    let result = tree.match_prefix_with_counts(&tokens);
    assert_eq!(result.matched_token_count, 2 * PAGE_SIZE);

    // Some tenants should have registered
    let counts = tree.get_tenant_token_counts();
    assert!(!counts.is_empty()); // At least some tenants tracked
}

#[test]
fn test_token_id_edge_values() {
    let tree = TokenTree::new();

    // Test with edge case token IDs in page-aligned sequences
    // Create page starting with 0
    let mut zeros_page: Vec<TokenId> = (0..PAGE_SIZE as u32).collect();
    zeros_page[0] = 0;
    tree.insert_tokens(&zeros_page, "tenant1");

    // Create page starting with u32::MAX
    let mut max_page: Vec<TokenId> = (0..PAGE_SIZE as u32).collect();
    max_page[0] = u32::MAX;
    tree.insert_tokens(&max_page, "tenant2");

    // Create page with mixed edge values
    let mut mixed_page: Vec<TokenId> = (0..PAGE_SIZE as u32).collect();
    mixed_page[0] = 0;
    mixed_page[1] = u32::MAX;
    tree.insert_tokens(&mixed_page, "tenant3");

    let (matched, tenant) = tree.prefix_match_legacy(&zeros_page);
    assert_eq!(matched.len(), PAGE_SIZE);
    assert!(tenant == "tenant1" || tenant == "tenant3");

    let (matched, tenant) = tree.prefix_match_legacy(&max_page);
    assert_eq!(matched.len(), PAGE_SIZE);
    assert_eq!(tenant, "tenant2");
}

#[test]
fn test_hit_ratio_calculation() {
    use crate::MatchResult;

    let tree = TokenTree::new();
    let one_page = make_tokens(1, 1); // 1 page = PAGE_SIZE tokens
    tree.insert_tokens(&one_page, "tenant1");

    // 100% hit ratio - query exactly the inserted sequence
    let result = tree.match_prefix_with_counts(&one_page);
    assert!((result.hit_ratio() - 1.0).abs() < 0.001);

    // 50% hit ratio - query 2 pages, only 1 page cached
    let two_pages = make_tokens(1, 2);
    let result = tree.match_prefix_with_counts(&two_pages);
    assert!((result.hit_ratio() - 0.5).abs() < 0.001);

    // 0% hit ratio - query non-existent tokens (but page-aligned)
    let no_match = make_tokens(1000, 1);
    let result = tree.match_prefix_with_counts(&no_match);
    assert_eq!(result.hit_ratio(), 0.0);
}

#[test]
fn test_reset_via_trait() {
    use crate::RadixTree;

    let tree = TokenTree::new();
    tree.insert_tokens(&make_tokens(1, 1), "tenant1");
    tree.insert_tokens(&make_tokens(100, 1), "tenant2");

    assert!(!tree.get_tenant_token_counts().is_empty());

    RadixTree::reset(&tree);

    assert!(tree.get_tenant_token_counts().is_empty());
}

/// Three one-page paths of `tenant1`, inserted in order: the first is the
/// oldest by creation and by access, the third the newest.
fn three_inserted_pages(tree: &TokenTree) -> [Vec<TokenId>; 3] {
    let pages = [make_tokens(1, 1), make_tokens(100, 1), make_tokens(200, 1)];
    for tokens in &pages {
        tree.insert_tokens(tokens, "tenant1");
    }
    pages
}

#[test]
fn test_eviction_policy_lru() {
    // LRU: Evict oldest by last access time
    let tree = TokenTree::with_policy(EvictionPolicy::Lru);

    // Insert 3 paths, access them in order (oldest first)
    let [tokens1, tokens2, tokens3] = three_inserted_pages(&tree);

    // Access tokens2 to make it newer
    let _ = tree.match_prefix_with_counts(&tokens2);

    // Evict 1 page - should evict tokens1 (oldest by last_access_time)
    tree.evict_tenant(&Arc::from("tenant1"), 2 * PAGE_SIZE);

    // tokens1 should be evicted, tokens2 and tokens3 should remain
    let result = tree.match_prefix_with_counts(&tokens1);
    assert_eq!(
        result.matched_token_count, 0,
        "tokens1 should be evicted (oldest)"
    );

    let result = tree.match_prefix_with_counts(&tokens2);
    assert_eq!(
        result.matched_token_count, PAGE_SIZE,
        "tokens2 should remain"
    );

    let result = tree.match_prefix_with_counts(&tokens3);
    assert_eq!(
        result.matched_token_count, PAGE_SIZE,
        "tokens3 should remain"
    );
}

#[test]
fn test_eviction_policy_mru() {
    // MRU: Evict newest by last access time (opposite of LRU)
    let tree = TokenTree::with_policy(EvictionPolicy::Mru);

    let [tokens1, _, tokens3] = three_inserted_pages(&tree);

    // Evict 1 page - should evict tokens3 (newest by last_access_time)
    tree.evict_tenant(&Arc::from("tenant1"), 2 * PAGE_SIZE);

    // tokens3 should be evicted (newest), tokens1 and tokens2 should remain
    let result = tree.match_prefix_with_counts(&tokens3);
    assert_eq!(
        result.matched_token_count, 0,
        "tokens3 should be evicted (newest)"
    );

    let result = tree.match_prefix_with_counts(&tokens1);
    assert_eq!(
        result.matched_token_count, PAGE_SIZE,
        "tokens1 should remain"
    );
}

#[test]
fn test_eviction_policy_fifo() {
    // FIFO: Evict oldest by creation time (not affected by access)
    let tree = TokenTree::with_policy(EvictionPolicy::Fifo);

    let [tokens1, _, _] = three_inserted_pages(&tree);

    // Access tokens1 multiple times (shouldn't affect FIFO)
    for _ in 0..10 {
        let _ = tree.match_prefix_with_counts(&tokens1);
    }

    // Evict 1 page - should evict tokens1 (oldest by creation_time)
    tree.evict_tenant(&Arc::from("tenant1"), 2 * PAGE_SIZE);

    // tokens1 should be evicted despite being accessed most recently
    let result = tree.match_prefix_with_counts(&tokens1);
    assert_eq!(
        result.matched_token_count, 0,
        "tokens1 should be evicted (oldest creation)"
    );
}

#[test]
fn test_eviction_policy_filo() {
    // FILO: Evict newest by creation time (stack-like)
    let tree = TokenTree::with_policy(EvictionPolicy::Filo);

    let [tokens1, _, tokens3] = three_inserted_pages(&tree);

    // Evict 1 page - should evict tokens3 (newest by creation_time)
    tree.evict_tenant(&Arc::from("tenant1"), 2 * PAGE_SIZE);

    // tokens3 should be evicted (newest creation)
    let result = tree.match_prefix_with_counts(&tokens3);
    assert_eq!(
        result.matched_token_count, 0,
        "tokens3 should be evicted (newest creation)"
    );

    let result = tree.match_prefix_with_counts(&tokens1);
    assert_eq!(
        result.matched_token_count, PAGE_SIZE,
        "tokens1 should remain"
    );
}

#[test]
fn test_eviction_policy_lfu() {
    // LFU: Evict least frequently used (by hit_count)
    let tree = TokenTree::with_policy(EvictionPolicy::Lfu);

    let [tokens1, tokens2, tokens3] = three_inserted_pages(&tree);

    // Access tokens1 many times to increase its hit_count
    for _ in 0..20 {
        let _ = tree.match_prefix_with_counts(&tokens1);
    }

    // Access tokens3 a few times
    for _ in 0..5 {
        let _ = tree.match_prefix_with_counts(&tokens3);
    }

    // tokens2 has the lowest hit_count (only 1 from insert)

    // Evict 1 page - should evict tokens2 (lowest hit_count)
    tree.evict_tenant(&Arc::from("tenant1"), 2 * PAGE_SIZE);

    // tokens2 should be evicted (least frequently used)
    let result = tree.match_prefix_with_counts(&tokens2);
    assert_eq!(
        result.matched_token_count, 0,
        "tokens2 should be evicted (lowest hit count)"
    );

    // tokens1 should remain (highest hit count)
    let result = tree.match_prefix_with_counts(&tokens1);
    assert_eq!(
        result.matched_token_count, PAGE_SIZE,
        "tokens1 should remain (high hit count)"
    );
}

#[test]
fn test_eviction_policy_enum_default() {
    // Default should be LRU
    assert_eq!(EvictionPolicy::default(), EvictionPolicy::Lru);
}

#[test]
fn test_tree_with_policy_getter() {
    let tree_lru = TokenTree::with_policy(EvictionPolicy::Lru);
    assert_eq!(tree_lru.eviction_policy(), EvictionPolicy::Lru);

    let tree_lfu = TokenTree::with_policy(EvictionPolicy::Lfu);
    assert_eq!(tree_lfu.eviction_policy(), EvictionPolicy::Lfu);

    let tree_fifo = TokenTree::with_policy(EvictionPolicy::Fifo);
    assert_eq!(tree_fifo.eviction_policy(), EvictionPolicy::Fifo);
}

#[test]
fn test_tree_with_config() {
    // Test with_config constructor with valid page_size
    let tree = TokenTree::with_config(PAGE_SIZE, EvictionPolicy::Lfu);
    assert_eq!(tree.page_size(), PAGE_SIZE);
    assert_eq!(tree.eviction_policy(), EvictionPolicy::Lfu);

    // Verify defaults: new() should use PAGE_SIZE=16 and LRU
    let tree_default = TokenTree::new();
    assert_eq!(tree_default.page_size(), 16);
    assert_eq!(tree_default.eviction_policy(), EvictionPolicy::Lru);

    // with_policy should use default page_size
    let tree_policy = TokenTree::with_policy(EvictionPolicy::Fifo);
    assert_eq!(tree_policy.page_size(), PAGE_SIZE);
    assert_eq!(tree_policy.eviction_policy(), EvictionPolicy::Fifo);
}

#[test]
#[should_panic(expected = "page_size must be at least 1")]
fn test_tree_with_config_invalid_page_size() {
    let _tree = TokenTree::with_config(0, EvictionPolicy::Lru);
}

#[test]
fn test_iter_entries_empty_tree() {
    let tree = TokenTree::new();
    let entries: Vec<_> = tree.iter_entries().collect();
    assert!(entries.is_empty());
}

#[test]
fn test_iter_entries_single_insert() {
    let tree = TokenTree::new();
    let tokens: Vec<TokenId> = (0..16).collect();
    tree.insert_tokens(&tokens, "worker-1");

    let entries: Vec<(Vec<TokenId>, Vec<String>)> = tree
        .iter_entries()
        .map(|(p, ts)| (p, ts.into_iter().map(|(t, _)| t.to_string()).collect()))
        .collect();
    let leaf = entries
        .iter()
        .find(|(p, _)| p == &tokens)
        .expect("leaf with the inserted tokens");
    assert_eq!(leaf.1, vec!["worker-1".to_string()]);
}

#[test]
fn test_iter_entries_pre_order_lex_sorted() {
    // Two inserts with a shared prefix produce a split node.
    // Children sort by `TokenPageKey` lexicographically, so
    // the smaller-page-key child emits first.
    let tree = TokenTree::new();
    let prefix: Vec<TokenId> = (0..16).collect();
    let mut a: Vec<TokenId> = prefix.clone();
    a.extend(0..16); // child page = [0..16]
    let mut b: Vec<TokenId> = prefix.clone();
    b.extend(100..116); // child page = [100..116]
    tree.insert_tokens(&a, "wa");
    tree.insert_tokens(&b, "wb");

    let paths: Vec<Vec<TokenId>> = tree.iter_entries().map(|(p, _)| p).collect();
    // Order: shared "0..16" parent appears first via wa being
    // present at index 0 of children; the actual leaves come
    // through in lex order.
    assert!(paths.contains(&a));
    assert!(paths.contains(&b));
    let pos_a = paths.iter().position(|p| p == &a).unwrap();
    let pos_b = paths.iter().position(|p| p == &b).unwrap();
    assert!(pos_a < pos_b, "page-key 0..16 < 100..116");
}

#[test]
fn test_iter_entries_reconstructs_full_token_path_after_mid_walk_split() {
    let tree = TokenTree::new();
    let prefix_a: Vec<TokenId> = (0..16).collect();
    let mut prefix_b: Vec<TokenId> = (100..116).collect();
    prefix_b.extend(200..216);
    tree.insert_tokens(&prefix_a, "w0");
    tree.insert_tokens(&prefix_b, "w1");

    let mut iter = tree.iter_entries();
    let mut seen_a = false;
    for (p, _) in iter.by_ref() {
        if p == prefix_a {
            seen_a = true;
            break;
        }
    }
    assert!(seen_a, "must reach prefix_a before splitting prefix_b");

    // Split `prefix_b` into `[100..116]` -> `[200..216]`.
    let mut split_sibling: Vec<TokenId> = (100..116).collect();
    split_sibling.extend(300..316);
    tree.insert_tokens(&split_sibling, "w2");

    let remaining: Vec<(Vec<TokenId>, Vec<String>)> = iter
        .map(|(p, ts)| (p, ts.into_iter().map(|(t, _)| t.to_string()).collect()))
        .collect();
    let suffix_only: Vec<TokenId> = (200..216).collect();
    assert!(
        remaining
            .iter()
            .any(|(p, ts)| p == &prefix_b && ts == &["w1"]),
        "resumed token walk must emit complete prefix_b after split, got: {remaining:?}"
    );
    assert!(
        !remaining.iter().any(|(p, _)| p == &suffix_only),
        "resumed token walk must never emit contracted suffix alone, got: {remaining:?}"
    );
}

#[test]
fn iter_entries_truncates_shared_tokens_across_splits_and_deep_chains() {
    let tree = TokenTree::new();
    let p_prefix = make_tokens(10, 3);
    // Pick child pages whose TokenPageKeys sort deterministically in pre-order.
    let mut leaves: Vec<Vec<TokenId>> = (300u32..320)
        .step_by(20)
        .chain([500u32, 600, 700])
        .map(|b| make_tokens(b, 2))
        .collect();
    leaves.sort_by_key(|t| page_key_of(t, PAGE_SIZE));
    let mut p_c = p_prefix.clone();
    p_c.extend_from_slice(&leaves[0][..PAGE_SIZE]);
    let mut p_d = p_prefix.clone();
    p_d.extend_from_slice(&leaves[1]);
    let mut p_d_split = p_prefix.clone();
    p_d_split.extend_from_slice(&leaves[1][..PAGE_SIZE]);

    // Pick a sibling directly under `make_tokens(10, 1)` that visits after `p_prefix[PAGE_SIZE..]`.
    let sub_key = page_key_of(&p_prefix[PAGE_SIZE..], PAGE_SIZE);
    let later_leaf = (900u32..)
        .map(|b| make_tokens(b, 1))
        .find(|t| page_key_of(t, PAGE_SIZE) > sub_key)
        .expect("find later TokenPageKey");
    let mut p_z = make_tokens(10, 1);
    p_z.extend_from_slice(&later_leaf);

    tree.insert_tokens(&p_prefix, "w0");
    tree.insert_tokens(&p_c, "w1");
    tree.insert_tokens(&p_d, "w2");
    tree.insert_tokens(&p_z, "w3");

    let mut iter = tree.iter_entries();
    let mut saw_c = false;
    for (tokens, _) in iter.by_ref() {
        if tokens == p_c {
            saw_c = true;
            break;
        }
    }
    assert!(saw_c, "iterator must visit p_c before pausing");

    // Split an ancestor edge inside `p_prefix` and the queued sibling `p_d`.
    tree.insert_tokens(&make_tokens(10, 2), "w4");
    tree.insert_tokens(&p_d_split, "w5");

    let remaining: Vec<Vec<TokenId>> = iter.map(|(t, _)| t).collect();
    assert!(
        remaining.iter().any(|t| t == &p_d),
        "resumed walk must rebuild full p_d after split, got: {remaining:?}"
    );
    assert!(
        remaining.iter().any(|t| t == &p_z),
        "resumed walk must truncate tokens before sibling p_z, got: {remaining:?}"
    );
    assert!(
        !remaining.iter().any(|t| t == &later_leaf),
        "resumed walk must never emit contracted sibling suffix alone, got: {remaining:?}"
    );

    // Deep chain keeps a single shared token buffer instead of per-frame clones.
    let deep = TokenTree::new();
    let depth = 120;
    let full = make_tokens(1, depth);
    for pages in (1..=depth).rev() {
        deep.insert_tokens(&full[..pages * PAGE_SIZE], "w0");
    }
    let mut deep_iter = deep.iter_entries();
    let mut count = 0;
    for (tokens, _) in deep_iter.by_ref() {
        count += 1;
        if tokens.len() == full.len() {
            break;
        }
    }
    assert_eq!(count, depth + 1, "expected root plus {depth} depth nodes");
    assert_eq!(deep_iter.stack.len(), depth);
    assert_eq!(deep_iter.path.len(), full.len());
    assert!(
        size_of::<EntryFrame>() <= size_of::<(NodeRef, usize, std::vec::IntoIter<NodeRef>)>(),
        "EntryFrame must store only a prefix length, not an owned Vec"
    );
}

#[test]
fn iter_entries_skips_detached_and_replaced_queued_children() {
    let tree = TokenTree::new();
    let prefix = make_tokens(1, 1);
    let mut suffixes = [make_tokens(100, 1), make_tokens(200, 1)];
    suffixes.sort_by_key(|s| page_key_of(s, PAGE_SIZE));
    let mut left = prefix.clone();
    left.extend_from_slice(&suffixes[0]);
    let mut right = prefix.clone();
    right.extend_from_slice(&suffixes[1]);
    tree.insert_tokens(&left, "w0");
    tree.insert_tokens(&right, "w1");

    let mut iter = tree.iter_entries();
    let mut saw_left = false;
    for (tokens, _) in iter.by_ref() {
        if tokens == left {
            saw_left = true;
            break;
        }
    }
    assert!(saw_left, "iterator must reach `left` first");
    assert!(
        iter.stack
            .last()
            .is_some_and(|frame| frame.remaining_children.len() == 1),
        "`right` must still be queued on the paused parent frame"
    );

    // Replace `right` with a fresh node while leaving the old queued node's
    // tenant map intact so only attachment verification suppresses it.
    let prefix_key = page_key_of(&prefix, PAGE_SIZE);
    let right_key = page_key_of(&suffixes[1], PAGE_SIZE);
    let prefix_node = Arc::clone(tree.root.children.get(&prefix_key).unwrap().value());
    let replacement = Arc::new(Node::new(suffixes[1].clone()));
    replacement.set_parent(&prefix_node, right_key);
    replacement.touch_tenant(&intern_tenant("w2"), 2, false);
    prefix_node.children.insert(right_key, replacement);

    let remaining: Vec<Vec<TokenId>> = iter.map(|(t, _)| t).collect();
    assert!(
        remaining.is_empty(),
        "iterator must skip detached/replaced queued child `right`, got: {remaining:?}"
    );
}

#[test]
fn iter_entries_releases_root_when_exhausted_while_active_iter_outlives_tree() {
    let tree = TokenTree::new();
    tree.insert_tokens(&make_tokens(1, 1), "w0");

    let root_weak = Arc::downgrade(&tree.root);
    let mut active = tree.iter_entries();
    assert!(active.next().is_some());

    let mut exhausted = tree.iter_entries();
    while exhausted.next().is_some() {}
    assert!(exhausted.root.is_none());
    assert!(exhausted.stack.is_empty());

    drop(tree);
    assert!(root_weak.upgrade().is_some());

    drop(active);
    assert!(root_weak.upgrade().is_none());
}

#[test]
fn entries_iter_skips_subtrees_detached_by_clear() {
    let tree = TokenTree::new();
    let alpha = make_tokens(1, 1);
    let beta = make_tokens(100, 1);
    tree.insert_tokens(&alpha, "w1");
    tree.insert_tokens(&beta, "w1");

    let mut iter = tree.iter_entries();
    assert_eq!(iter.next().expect("root").0, Vec::<TokenId>::new());
    assert_eq!(iter.next().expect("alpha").0, alpha);

    tree.clear();
    assert!(
        iter.next().is_none(),
        "paused iterator must skip children detached by clear()"
    );

    // Pause at a deep interior frame (two edges below root) with a sibling
    // leaf still queued and clear.
    let mut deep_leaves = [make_tokens(500, 1), make_tokens(600, 1)];
    deep_leaves.sort_by_key(|s| page_key_of(s, PAGE_SIZE));
    let mut deep_a = make_tokens(1, 2);
    deep_a.extend_from_slice(&deep_leaves[0]);
    let mut deep_b = make_tokens(1, 2);
    deep_b.extend_from_slice(&deep_leaves[1]);
    let mut deep_other = make_tokens(1, 1);
    deep_other.extend(make_tokens(900, 1));
    tree.insert_tokens(&deep_a, "w1");
    tree.insert_tokens(&deep_b, "w1");
    tree.insert_tokens(&deep_other, "w1");

    let mut deep_iter = tree.iter_entries();
    let mut saw_deep_a = false;
    for (tokens, _) in deep_iter.by_ref() {
        if tokens == deep_a {
            saw_deep_a = true;
            break;
        }
    }
    assert!(saw_deep_a);
    assert!(
        deep_iter
            .stack
            .last()
            .is_some_and(|frame| frame.remaining_children.len() == 1),
        "`deep_b` must still be queued on the deep interior frame before clear()"
    );
    tree.clear();
    assert!(
        deep_iter.next().is_none(),
        "paused deep iterator must skip descendants detached by clear()"
    );
}

#[test]
fn clear_advances_epoch_after_wiping_root_so_concurrent_iter_sees_no_stale_root() {
    let tree = TokenTree::new();
    tree.insert_tokens(&make_tokens(1, 1), "w1");
    let mut captured: Option<EntriesIter> = None;
    tree.clear_inner(|| {
        let iter = tree.iter_entries();
        assert!(
            iter.pending.is_some(),
            "iterator created before root tenants are cleared must capture pending root"
        );
        captured = Some(iter);
    });
    let yielded: Vec<_> = captured
        .expect("callback must run during clear_inner")
        .collect();
    assert!(
        yielded.is_empty(),
        "iterator observed after clear() returned must never yield stale entries: {yielded:?}"
    );
}

/// Build the same sequence of operations two ways — `match_prefix_with_counts`
/// + `insert_tokens` (the legacy pair) vs the fused `match_and_insert` — and
/// assert the returned match results and the resulting per-tenant token
/// counts match step for step. Timestamps are intentionally not compared
/// (the fused path may consume a different number of monotonic ticks).
fn assert_fused_matches_pair(ops: &[(Vec<TokenId>, &str)]) {
    let pair = TokenTree::new();
    let fused = TokenTree::new();
    for (tokens, tenant) in ops {
        let r_pair = pair.match_prefix_with_counts(tokens);
        pair.insert_tokens(tokens, tenant);

        let r_fused = fused.match_and_insert(tokens, tenant);

        assert_eq!(
            r_pair.matched_token_count, r_fused.matched_token_count,
            "matched_token_count mismatch for tenant {tenant}"
        );
        assert_eq!(
            r_pair.input_token_count, r_fused.input_token_count,
            "input_token_count mismatch"
        );
        // Tenant is approximate (get_any_tenant), but for these
        // single-tenant-per-path scenarios it is deterministic.
        assert_eq!(
            r_pair.tenant.as_ref(),
            r_fused.tenant.as_ref(),
            "matched tenant mismatch"
        );
        // Compare as sets: tenant-map iteration order is unstable.
        let sorted = |result: &PrefixMatchResult| {
            let mut tenants: Vec<&str> = result.matched_tenants.iter().map(AsRef::as_ref).collect();
            tenants.sort_unstable();
            tenants.into_iter().map(String::from).collect::<Vec<_>>()
        };
        assert_eq!(
            sorted(&r_pair),
            sorted(&r_fused),
            "matched_tenants mismatch for tenant {tenant}"
        );
    }
    assert_eq!(
        pair.get_tenant_token_counts(),
        fused.get_tenant_token_counts(),
        "tenant token counts diverged between pair and fused"
    );
}

#[test]
fn test_match_and_insert_equiv_fresh_and_full_match() {
    let a = make_tokens(1, 3);
    assert_fused_matches_pair(&[
        (a.clone(), "w1"), // fresh insert (single node)
        (a.clone(), "w1"), // exact re-insert (full match continue)
        (a, "w2"),         // same path, different tenant (full match, adds w2)
    ]);
}

#[test]
fn test_match_and_insert_equiv_prefix_of_child_split() {
    let long = make_tokens(1, 3);
    let short = make_tokens(1, 1); // prefix of `long` -> splits the node
    assert_fused_matches_pair(&[(long, "w1"), (short, "w2")]);
}

#[test]
fn test_match_and_insert_equiv_diverge_split() {
    // Shared first page, diverging second page -> partial/diverge split.
    let mut a = make_tokens(1, 1);
    a.extend(make_tokens(100, 1));
    let mut b = make_tokens(1, 1);
    b.extend(make_tokens(200, 1));
    assert_fused_matches_pair(&[(a, "w1"), (b, "w2")]);
}

#[test]
fn test_match_and_insert_equiv_disjoint() {
    let a = make_tokens(1, 2);
    let b = make_tokens(1000, 2);
    assert_fused_matches_pair(&[(a, "w1"), (b, "w2")]);
}

#[test]
fn test_match_and_insert_equiv_short_sequence() {
    // Below PAGE_SIZE: insert is a no-op, match returns 0.
    assert_fused_matches_pair(&[(vec![1, 2, 3], "w1")]);
}

/// The `_with` closure form must behave like match-then-insert when the
/// closure always returns the same tenant (the fixed-tenant entry is this
/// closure form), and must skip the insert (leaving the tree unchanged) when
/// it returns `None`.
#[test]
fn test_match_and_insert_with_select_and_skip() {
    let tokens = make_tokens(1, 3);

    // Always-insert closure == match_prefix_with_counts + insert_tokens.
    let via_with = TokenTree::new();
    let r = via_with.match_and_insert_with(&tokens, |_| Some("w1"));
    let pair = TokenTree::new();
    let r2 = pair.match_prefix_with_counts(&tokens);
    pair.insert_tokens(&tokens, "w1");
    assert_eq!(r.matched_token_count, r2.matched_token_count);
    assert_eq!(
        via_with.get_tenant_token_counts(),
        pair.get_tenant_token_counts()
    );

    // Seed a tree, then a None-returning closure must NOT mutate it.
    let tree = TokenTree::new();
    tree.insert_tokens(&tokens, "w1");
    let before = tree.get_tenant_token_counts();
    let r = tree.match_and_insert_with(&tokens, |_| None);
    assert_eq!(r.matched_token_count, tokens.len()); // full match observed
    assert_eq!(
        tree.get_tenant_token_counts(),
        before,
        "None selection must not insert"
    );
}

/// Concurrency stress test — settles whether the fused
/// `match_and_insert` / `match_and_insert_with` path corrupts
/// `tenant_token_count` or loses routes under concurrent node splits
/// (the review concern).
///
/// Invariant under test (exact, concurrency-independent): a tenant's
/// count equals the tokens it owns — `align_to_page(input_len)` counted
/// once on first attach, never again on repeats — no matter how nodes are
/// split mid-flight or how calls interleave (first-attach is atomic in
/// `touch_tenant`, per-node `advance`s are frozen at match time, and the
/// suffix splice re-walks from the fall-off node). Inflation from repeat
/// traffic or concurrent splits fails the exact-equality assert below.
/// There is no background eviction in a bare `TokenTree`.
///
/// Both variants run concurrently (inline + replay) on overlapping, nested,
/// diverging prefixes chosen to force splits.
#[test]
fn test_concurrent_match_and_insert_count_and_route_integrity() {
    const N_PREFIXES: usize = 8;
    const N_THREADS: usize = 8;
    const ITERS: usize = 3000;

    // Nested shared head [1,2,3,…] (a shorter prefix matching inside a
    // longer node forces a split) + a disjoint divergent tail per tenant.
    let prefixes: Vec<Vec<TokenId>> = (0..N_PREFIXES)
        .map(|j| {
            let mut v = make_tokens(1, j + 1);
            v.extend(make_tokens(10_000 + (j as u32) * 100, 1));
            v
        })
        .collect();
    let tenants: Vec<String> = (0..N_PREFIXES).map(|j| format!("t{j}")).collect();
    let lens: Vec<usize> = prefixes
        .iter()
        .map(|p| align_to_page(p.len(), PAGE_SIZE))
        .collect();

    let tree = Arc::new(TokenTree::new());
    let prefixes = Arc::new(prefixes);
    let tenants = Arc::new(tenants);

    let handles: Vec<_> = (0..N_THREADS)
        .map(|t| {
            let tree = Arc::clone(&tree);
            let prefixes = Arc::clone(&prefixes);
            let tenants = Arc::clone(&tenants);
            thread::spawn(move || {
                let mut local = [0usize; N_PREFIXES];
                for i in 0..ITERS {
                    let j = (t + i) % N_PREFIXES;
                    if t % 2 == 0 {
                        // replay variant (#1: count-drift concern)
                        let tn = tenants[j].as_str();
                        tree.match_and_insert_with(&prefixes[j], |_| Some(tn));
                    } else {
                        // inline variant (#2: touch-order concern)
                        tree.match_and_insert(&prefixes[j], tenants[j].as_str());
                    }
                    local[j] += 1;
                }
                local
            })
        })
        .collect();

    let mut total = [0usize; N_PREFIXES];
    for h in handles {
        let local = h.join().expect("worker panicked (deadlock/corruption)");
        for j in 0..N_PREFIXES {
            total[j] += local[j];
        }
    }

    // DEFINITIVE: exact, concurrency-independent count. Repeat traffic
    // must not inflate ownership: each tenant owns its full path exactly
    // once regardless of iteration count or interleaving (first-attach is
    // atomic in touch_tenant).
    let counts = tree.get_tenant_token_counts();
    for j in 0..N_PREFIXES {
        assert!(total[j] > 0);
        let expected = lens[j];
        let actual = counts.get(&tenants[j]).copied().unwrap_or(0);
        assert_eq!(
            actual, expected,
            "tenant {} token count diverged under concurrency: expected {expected}, got {actual}",
            tenants[j]
        );
    }

    // Route integrity: every prefix is still fully cached at the end.
    for j in 0..N_PREFIXES {
        let r = tree.match_prefix_with_counts(&prefixes[j]);
        assert_eq!(
            r.matched_token_count, lens[j],
            "prefix {j} not fully cached after concurrent stress (route loss)"
        );
    }
}

#[test]
fn test_evict_by_size_shared_budget_lru_tenants() {
    let tree = TokenTree::new();

    // 8 tenants, 2 pages each: every tenant is far below the budget on
    // its own, but the tree-wide total is double the budget.
    for t in 0..8u32 {
        let tokens = make_tokens(t * 100_000 + 1, 2);
        tree.insert_tokens(&tokens, &format!("tenant{t}"));
    }
    assert_eq!(tree.total_token_size(), 8 * 2 * PAGE_SIZE);

    let max_size = 4 * 2 * PAGE_SIZE;
    tree.evict_tenant_by_size(max_size);

    assert!(tree.total_token_size() <= max_size);
    // Least-recently-used tenants are evicted first.
    for t in 0..4u32 {
        let tokens = make_tokens(t * 100_000 + 1, 2);
        let result = tree.match_prefix_with_counts(&tokens);
        assert_eq!(
            result.matched_token_count, 0,
            "tenant{t} (LRU) should be evicted"
        );
        let tenant: TenantId = Arc::from(format!("tenant{t}"));
        assert_eq!(tree.tenant_token_size(&tenant), 0);
    }
    for t in 4..8u32 {
        let tokens = make_tokens(t * 100_000 + 1, 2);
        let result = tree.match_prefix_with_counts(&tokens);
        assert_eq!(
            result.matched_token_count,
            2 * PAGE_SIZE,
            "tenant{t} should survive"
        );
    }
}

/// A size pass that waits below a node holds no shard of the root's child
/// map. The tree is the root, a node `P` and its child `C`, one page each,
/// under one tenant. The test holds the write guard of `P`'s stamp map,
/// which the collection reads before it leaves `P`. A further handle of `C`
/// says the collection has passed the root's children, and the held guard
/// keeps it below the root through the probe: there a writer must find the
/// root's edge to `P` free, as an insert under the root takes that shard. A
/// walk that asks a child under the guard that names it kept the shard for
/// as long as it was below. Once the guard is released the pass queues `C`
/// alone: `P` holds the tenant above a child that holds it too.
#[test]
fn a_collection_that_waits_below_the_root_leaves_its_edges_free() {
    let tree = TokenTree::new();
    let prompt = make_tokens(1, 2);
    tree.insert_tokens(&prompt[..PAGE_SIZE], "tenant1");
    tree.insert_tokens(&prompt, "tenant1");
    let (edge, parent) = {
        let first = tree.root.children.iter().next().unwrap();
        (*first.key(), Arc::clone(first.value()))
    };
    let child = Arc::clone(parent.children.iter().next().unwrap().value());
    let handles = Arc::strong_count(&child);
    let until = Instant::now() + Duration::from_secs(60);

    let (reached, free, leaves) = thread::scope(|scope| {
        let held = parent.tenant_last_access_time.get_mut("tenant1").unwrap();
        let collector = scope.spawn(|| {
            let mut leaves = Vec::new();
            tree.collect_all_tenant_leaves(&tree.root, &mut leaves);
            leaves
        });
        while Arc::strong_count(&child) == handles && Instant::now() < until {
            thread::yield_now();
        }
        let reached = Arc::strong_count(&child) > handles;
        let free = !tree.root.children.try_get_mut(&edge).is_locked();
        drop(held);
        (reached, free, collector.join().unwrap())
    });

    assert!(reached, "the collection never reached the child");
    assert!(
        free,
        "the root's edge stayed locked while the collection waited below it"
    );
    assert_eq!(leaves.len(), 1);
    assert!(Arc::ptr_eq(&leaves[0].0, &child) && leaves[0].1.as_ref() == "tenant1");
}

#[test]
fn test_evict_by_size_under_budget_is_noop() {
    let tree = TokenTree::new();
    for t in 0..4u32 {
        let tokens = make_tokens(t * 100_000 + 1, 2);
        tree.insert_tokens(&tokens, &format!("tenant{t}"));
    }
    let counts_before = tree.get_tenant_token_counts();
    assert_eq!(tree.total_token_size(), 4 * 2 * PAGE_SIZE);

    // At and above the budget: nothing may change.
    tree.evict_tenant_by_size(4 * 2 * PAGE_SIZE);
    tree.evict_tenant_by_size(usize::MAX);

    assert_eq!(tree.get_tenant_token_counts(), counts_before);
    assert_eq!(tree.total_token_size(), 4 * 2 * PAGE_SIZE);
    for t in 0..4u32 {
        let tokens = make_tokens(t * 100_000 + 1, 2);
        assert_eq!(
            tree.match_prefix_with_counts(&tokens).matched_token_count,
            2 * PAGE_SIZE
        );
    }
}

#[test]
fn test_total_count_consistent_with_tenant_sum() {
    fn assert_consistent(tree: &TokenTree) {
        let sum: usize = tree.get_tenant_token_counts().values().sum();
        assert_eq!(
            tree.total_token_size(),
            sum,
            "total must equal per-tenant sum"
        );
    }

    let tree = TokenTree::new();
    assert_consistent(&tree);

    // All insert paths, including a re-insert and a skipped insert.
    for t in 0..6u32 {
        let tokens = make_tokens(t * 100_000 + 1, 3);
        tree.insert_tokens(&tokens, &format!("tenant{t}"));
    }
    tree.insert_tokens(&make_tokens(1, 3), "tenant0");
    tree.match_and_insert(&make_tokens(600_001, 2), "tenant1");
    tree.match_and_insert_with(&make_tokens(700_001, 2), |_| Some("tenant2"));
    tree.match_and_insert_with(&make_tokens(800_001, 2), |_| None);
    assert_consistent(&tree);

    // Per-tenant eviction.
    tree.evict_tenant(&Arc::from("tenant0"), PAGE_SIZE);
    assert_consistent(&tree);

    // Global eviction.
    let total = tree.total_token_size();
    tree.evict_tenant_by_size(total / 2);
    assert_consistent(&tree);
    assert!(tree.total_token_size() <= total / 2);

    // Tenant purge.
    tree.remove_tenant_all(&Arc::from("tenant2"));
    assert_consistent(&tree);

    // No-op eviction and reset.
    tree.evict_tenant_by_size(usize::MAX);
    assert_consistent(&tree);
    tree.clear();
    assert_consistent(&tree);
    assert_eq!(tree.total_token_size(), 0);
}

#[test]
fn test_remove_tenant_all_purges_tenant_and_keeps_others() {
    let tree = TokenTree::new();

    // Shared first page; a distinct second page per tenant.
    let mut tokens1 = make_tokens(1, 1);
    tokens1.extend(make_tokens(100, 1));
    let mut tokens2 = make_tokens(1, 1);
    tokens2.extend(make_tokens(200, 1));
    tree.insert_tokens(&tokens1, "tenant1");
    tree.insert_tokens(&tokens2, "tenant2");

    tree.remove_tenant_all(&Arc::from("tenant1"));

    // Count entry is gone (not merely zero), root entry included.
    assert!(!tree.get_tenant_token_counts().contains_key("tenant1"));
    assert!(!tree.root.tenant_last_access_time.contains_key("tenant1"));

    // tenant1's path only matches the shared page, now owned by tenant2.
    let r = tree.match_prefix_with_counts(&tokens1);
    assert_eq!(r.matched_token_count, PAGE_SIZE);
    assert_eq!(r.tenant.as_ref(), "tenant2");

    // tenant1's sole-owner branch is detached from the shared node.
    assert_eq!(tree.root.children.len(), 1);
    let shared = Arc::clone(tree.root.children.iter().next().unwrap().value());
    assert_eq!(shared.children.len(), 1);

    // tenant2 still matches its full prefix.
    let r = tree.match_prefix_with_counts(&tokens2);
    assert_eq!(r.matched_token_count, 2 * PAGE_SIZE);
    assert_eq!(r.tenant.as_ref(), "tenant2");
}

#[test]
fn test_remove_tenant_all_prunes_unrelated_subtrees() {
    let tree = TokenTree::new();
    let target = make_tokens(1, 2);
    tree.insert_tokens(&target, "target");

    let mut unrelated = make_tokens(10_000, 1);
    for page in 1..=64 {
        unrelated.extend(make_tokens(10_000 + page * 100, 1));
        tree.insert_tokens(&unrelated, "other");
    }

    let tenant = Arc::from("target");
    let mut nodes = Vec::new();
    TokenTree::collect_tenant_nodes_pruned(&tree.root, &tenant, &mut nodes);

    assert_eq!(nodes.len(), 1);

    tree.remove_tenant_all(&tenant);
    assert!(!tree.get_tenant_token_counts().contains_key("target"));
    assert_eq!(
        tree.match_prefix_with_counts(&unrelated)
            .matched_token_count,
        unrelated.len()
    );
}

/// A node the eviction walk still holds can be replaced under the same page
/// key by a concurrent store. Detaching by key alone would delete the
/// replacement and every token beneath it, so the walk must check identity.
#[test]
fn stale_cleanup_keeps_a_replacement_at_the_same_page_key() {
    let tree = TokenTree::new();
    let tokens = make_tokens(700, 2);
    let page_key = page_key_of(&tokens, PAGE_SIZE);
    let victim: TenantId = Arc::from("victim");

    tree.insert_tokens(&tokens, "victim");
    let stale = tree
        .root
        .children
        .get(&page_key)
        .map(|entry| Arc::clone(entry.value()))
        .expect("inserted child");

    // The walk observed this node empty, and the tree moved on without it.
    stale.tenant_last_access_time.clear();
    tree.root.children.remove(&page_key);

    // A concurrent store installs a different node under the same page key.
    tree.insert_tokens(&tokens, "survivor");
    let replacement = tree
        .root
        .children
        .get(&page_key)
        .map(|entry| Arc::clone(entry.value()))
        .expect("replacement child");
    assert!(!Arc::ptr_eq(&stale, &replacement));

    // The walk runs late, still holding the node it collected earlier.
    tree.cleanup_empty_ancestors_with_parent(&stale, &victim);

    let survivor = tree
        .root
        .children
        .get(&page_key)
        .map(|entry| Arc::clone(entry.value()));
    assert!(
        survivor.is_some_and(|node| Arc::ptr_eq(&node, &replacement)),
        "stale cleanup detached the replacement node"
    );
    assert_eq!(
        tree.match_prefix_with_counts(&tokens).matched_token_count,
        tokens.len(),
        "replacement subtree is no longer reachable"
    );
}

#[test]
fn test_remove_tenant_all_sole_owner_detaches_subtree() {
    let tree = TokenTree::new();
    // Chain root -> [page] -> [2 pages], all owned by tenant1 only.
    tree.insert_tokens(&make_tokens(500, 1), "tenant1");
    tree.insert_tokens(&make_tokens(500, 3), "tenant1");
    assert!(!tree.root.children.is_empty());

    tree.remove_tenant_all(&Arc::from("tenant1"));

    assert!(tree.root.children.is_empty());
    assert!(!tree.get_tenant_token_counts().contains_key("tenant1"));
    let r = tree.match_prefix_with_counts(&make_tokens(500, 3));
    assert_eq!(r.matched_token_count, 0);
}

/// One full round at a non-default page size: page alignment, sub-page
/// skip, split at a page boundary, and prefix subsumption across
/// different-length inserts.
fn roundtrip_at_page_size(page: usize) {
    let tree = TokenTree::with_config(page, EvictionPolicy::default());
    let seq: Vec<TokenId> = (0..(3 * page) as u32).collect();

    // Sub-page: uncacheable.
    tree.insert_tokens(&seq[..page - 1], "w1");
    assert_eq!(tree.match_prefix_with_counts(&seq).matched_token_count, 0);

    // Three pages under w1; a two-page prefix must subsume.
    tree.insert_tokens(&seq, "w1");
    let full = tree.match_prefix_with_counts(&seq);
    assert_eq!(full.matched_token_count, 3 * page);
    assert_eq!(full.tenant.as_ref(), "w1");
    assert_eq!(
        tree.match_prefix_with_counts(&seq[..2 * page])
            .matched_token_count,
        2 * page
    );

    // Diverge after page 1 under w2: forces a split at a page boundary.
    let mut fork: Vec<TokenId> = seq[..page].to_vec();
    fork.extend((0..(2 * page) as u32).map(|i| 900_000 + i));
    tree.insert_tokens(&fork, "w2");
    let forked = tree.match_prefix_with_counts(&fork);
    assert_eq!(forked.matched_token_count, 3 * page);
    assert_eq!(forked.tenant.as_ref(), "w2");
    // Shared first page still matches; unaligned tails truncate.
    let mut partial: Vec<TokenId> = seq[..page].to_vec();
    partial.extend([1_000_001, 1_000_002]);
    assert_eq!(
        tree.match_prefix_with_counts(&partial).matched_token_count,
        page
    );
}

#[test]
fn configurable_page_size_roundtrip() {
    for page in [1, 3, 16, 512, 4096] {
        roundtrip_at_page_size(page);
    }
}

#[test]
fn per_tree_page_size_is_independent() {
    let coarse = TokenTree::with_config(512, EvictionPolicy::default());
    let seq: Vec<TokenId> = (0..600).collect();
    coarse.insert_tokens(&seq, "w1");
    // 600 tokens = one 512 page; the 88-token tail is uncacheable.
    assert_eq!(
        coarse.match_prefix_with_counts(&seq).matched_token_count,
        512
    );

    let fine = TokenTree::new();
    fine.insert_tokens(&seq, "w1");
    // Default 16: aligned to 592.
    assert_eq!(fine.match_prefix_with_counts(&seq).matched_token_count, 592);
}

/// The page-wise prefix count is the token-wise count rounded down to the
/// page, for every shape: equal runs, one run a prefix of the other, a
/// difference at every position around a page boundary, and at the default
/// as well as at odd page sizes.
#[test]
fn page_prefix_count_equals_the_rounded_token_wise_count() {
    fn token_wise(a: &[TokenId], b: &[TokenId], page: usize) -> usize {
        let common = a.iter().zip(b).take_while(|(a, b)| a == b).count();
        align_to_page(common, page)
    }
    for page in [1usize, 3, 16, 512] {
        let lens = [
            0,
            1,
            page - 1,
            page,
            page + 1,
            2 * page,
            2 * page + 3,
            5 * page,
        ];
        for &la in &lens {
            for &lb in &lens {
                let a: Vec<TokenId> = (0..la as u32).collect();
                let b: Vec<TokenId> = (0..lb as u32).collect();
                assert_eq!(
                    common_page_prefix(&a, &b, page),
                    token_wise(&a, &b, page),
                    "equal runs of {la} and {lb} tokens, page {page}"
                );
                let shorter = la.min(lb);
                let edges = [
                    0,
                    1,
                    page - 1,
                    page,
                    page + 1,
                    2 * page - 1,
                    2 * page,
                    2 * page + 1,
                ];
                for d in edges.into_iter().chain([shorter.saturating_sub(1)]) {
                    if d >= shorter {
                        continue;
                    }
                    let mut b = b.clone();
                    b[d] = u32::MAX;
                    assert_eq!(
                        common_page_prefix(&a, &b, page),
                        token_wise(&a, &b, page),
                        "runs of {la} and {lb} tokens differing at {d}, page {page}"
                    );
                }
            }
        }
    }
}

/// A run with a partial-page tail: the tail is never cached, a request that
/// diverges inside a page matches the whole pages before it, and a split at
/// the page boundary leaves both sides their pages; the fused path reads the
/// same counts as the match.
#[test]
fn partial_page_tails_match_the_whole_pages_before_them() {
    let tree = TokenTree::new();
    let seq: Vec<TokenId> = (0..(2 * PAGE_SIZE + 5) as u32).collect();
    tree.insert_tokens(&seq, "w1");
    assert_eq!(
        tree.match_prefix_with_counts(&seq).matched_token_count,
        2 * PAGE_SIZE
    );

    // Diverges five tokens into the second page.
    let mut fork = seq.clone();
    fork[PAGE_SIZE + 5] = 9_999;
    assert_eq!(
        tree.match_prefix_with_counts(&fork).matched_token_count,
        PAGE_SIZE
    );

    // Longer than the cached run: the run's whole pages.
    let mut longer = seq.clone();
    longer.extend(1_000..1_040);
    assert_eq!(
        tree.match_prefix_with_counts(&longer).matched_token_count,
        2 * PAGE_SIZE
    );

    // Inserting the fork splits at the page boundary.
    tree.insert_tokens(&fork, "w2");
    let forked = tree.match_prefix_with_counts(&fork);
    assert_eq!(forked.matched_token_count, 2 * PAGE_SIZE);
    assert_eq!(forked.tenant.as_ref(), "w2");
    let original = tree.match_prefix_with_counts(&seq);
    assert_eq!(original.matched_token_count, 2 * PAGE_SIZE);
    assert_eq!(original.tenant.as_ref(), "w1");

    assert_eq!(
        tree.match_and_insert(&fork, "w2").matched_token_count,
        2 * PAGE_SIZE
    );
    assert_eq!(
        tree.match_and_insert(&longer, "w1").matched_token_count,
        2 * PAGE_SIZE
    );
}

/// The nodes a page-aligned sequence descends through, root excluded.
fn path_nodes(tree: &TokenTree, tokens: &[TokenId]) -> Vec<NodeRef> {
    let mut nodes = Vec::new();
    let mut current = Arc::clone(&tree.root);
    let mut remaining = &tokens[..align_to_page(tokens.len(), tree.page_size)];
    while remaining.len() >= tree.page_size {
        let key = page_key_of(remaining, tree.page_size);
        let child = Arc::clone(current.children.get(&key).expect("edge").value());
        let len = child.tokens.read().len();
        remaining = &remaining[len..];
        nodes.push(Arc::clone(&child));
        current = child;
    }
    nodes
}

/// The tokens `tenant` holds on nodes the root still reaches: what an
/// eviction can find and subtract, and what a match can return.
fn reachable_tokens(tree: &TokenTree, tenant: &str) -> usize {
    fn walk(node: &NodeRef, tenant: &str) -> usize {
        node.children
            .iter()
            .map(|child| {
                let child = child.value();
                let owned = if child.tenant_last_access_time.contains_key(tenant) {
                    child.tokens.read().len()
                } else {
                    0
                };
                owned + walk(child, tenant)
            })
            .sum()
    }
    walk(&tree.root, tenant)
}

fn hit_counts(nodes: &[NodeRef]) -> Vec<u64> {
    nodes
        .iter()
        .map(|node| node.hit_count.load(Ordering::Relaxed))
        .collect()
}

/// Under LFU the fused call must count hits exactly like match-then-insert:
/// every full-match node gets one hit from the match and one from the
/// insert replay, whether the request routes to the tenant it matched or
/// to another one.
#[test]
fn test_match_and_insert_with_lfu_hit_counts_match_two_pass() {
    let short = make_tokens(1, 2);
    let long = make_tokens(1, 3); // splits `short` into a 2-page node + 1-page child

    let fused = TokenTree::with_config(PAGE_SIZE, EvictionPolicy::Lfu);
    let two_pass = TokenTree::with_config(PAGE_SIZE, EvictionPolicy::Lfu);
    for tree in [&fused, &two_pass] {
        tree.insert_tokens(&short, "w1");
        tree.insert_tokens(&long, "w1");
    }
    assert_eq!(path_nodes(&fused, &long).len(), 2);

    // Routed back to the matched tenant, then routed elsewhere.
    for route in ["w1", "w2"] {
        fused.match_and_insert_with(&long, |_| Some(route));
        two_pass.match_prefix_with_counts(&long);
        two_pass.insert_tokens(&long, route);
        assert_eq!(
            hit_counts(&path_nodes(&fused, &long)),
            hit_counts(&path_nodes(&two_pass, &long)),
            "route to {route}"
        );
        assert_eq!(
            fused.get_tenant_token_counts(),
            two_pass.get_tenant_token_counts()
        );
    }
    // The 2-page node: 2 inserts + 2 per request; its child: 1 insert + 2
    // per request. One hit from the match and one from the replay each time.
    assert_eq!(hit_counts(&path_nodes(&fused, &long)), vec![6, 5]);
}

/// A tenant removed from the path between the match and the insert replay
/// (an eviction racing the request) is re-attached and credited by the
/// replay, as it was when the insert re-walked the tree. The request routes
/// to whichever tenant the match stamped, which is what makes the replay
/// take its skip branch; routing to the other tenant would exercise the
/// ordinary `touch_tenant` path whatever the guard does.
#[test]
fn test_match_and_insert_with_reattaches_after_eviction_during_select() {
    let tokens = make_tokens(1, 3);
    let tree = TokenTree::new();
    tree.insert_tokens(&tokens, "w1");
    tree.insert_tokens(&tokens, "w2"); // the node outlives either removal
                                       // One node holds the whole sequence, so the match stamps exactly one
                                       // tenant and reports it as `matched.tenant`.
    assert_eq!(path_nodes(&tree, &tokens).len(), 1);

    let mut evicted: Option<&'static str> = None;
    let result = tree.match_and_insert_with(&tokens, |matched| {
        assert_eq!(matched.matched_token_count, tokens.len());
        // Which tenant the match stamped depends on the node's cached
        // `last_tenant` and map order; take whichever it was.
        let stamped: &'static str = match matched.tenant.as_ref() {
            "w1" => "w1",
            "w2" => "w2",
            other => panic!("unexpected tenant {other}"),
        };
        evicted = Some(stamped);
        // Between the match (which stamped this tenant on the path) and
        // the replay: strip it from the whole tree, then route to it.
        tree.remove_tenant_all(&intern_tenant(stamped));
        Some(stamped)
    });
    assert_eq!(result.matched_token_count, tokens.len());
    let evicted = evicted.expect("select ran");
    let other = if evicted == "w1" { "w2" } else { "w1" };

    for node in path_nodes(&tree, &tokens) {
        assert!(
            node.tenant_last_access_time.contains_key(evicted),
            "replay must re-attach the evicted tenant {evicted}"
        );
        assert!(node.tenant_last_access_time.contains_key(other));
    }
    let counts = tree.get_tenant_token_counts();
    assert_eq!(
        counts.get(evicted),
        Some(&tokens.len()),
        "replay must re-credit the path to {evicted}"
    );
    assert_eq!(counts.get(other), Some(&tokens.len()));
}

/// An eviction between the match and the insert replay that empties a
/// path node also detaches it from its parent. The replay must not credit
/// the inserting tenant for that node or splice the suffix under it:
/// afterwards the tenant's token count equals the tokens it holds on
/// nodes the root still reaches (what an eviction can subtract again),
/// and the prompt is cached for it.
#[test]
fn test_match_and_insert_with_detached_path_node_keeps_count_reachable() {
    let tree = TokenTree::new();
    let prefix = make_tokens(1, 2);
    let w1 = intern_tenant("w1");
    tree.insert_tokens(&prefix, "w1"); // one 2-page node; w1 is its only tenant
    assert_eq!(path_nodes(&tree, &prefix).len(), 1);

    // The request matches the node in full and falls off it with one more
    // page, so the node is both a replayed path node and the fall-off
    // node the suffix is spliced under.
    let mut tokens = prefix.clone();
    tokens.extend(make_tokens(9_001, 1));

    let result = tree.match_and_insert_with(&tokens, |matched| {
        assert_eq!(matched.matched_token_count, prefix.len());
        assert_eq!(matched.tenant.as_ref(), "w1");
        // Between the match (which stamped w1 on the node) and the
        // replay: evict everything w1 holds. No other tenant owns the
        // node, so the eviction detaches it from the root.
        tree.evict_tenant(&w1, 0);
        assert!(
            tree.root.children.is_empty(),
            "the eviction detaches the emptied node"
        );
        assert_eq!(tree.tenant_token_size(&w1), 0);
        Some("w1")
    });
    assert_eq!(result.matched_token_count, prefix.len());

    let reachable = reachable_tokens(&tree, "w1");
    assert_eq!(
        tree.tenant_token_size(&w1),
        reachable,
        "w1's count must equal the tokens it holds on reachable nodes"
    );
    assert_eq!(tree.total_token_size(), reachable);
    let cached = tree.match_prefix_with_counts(&tokens);
    assert_eq!(
        cached.matched_token_count,
        tokens.len(),
        "the prompt must be cached for w1"
    );
    assert_eq!(cached.tenant.as_ref(), "w1");
}

/// Seeded traffic with an eviction injected between the match and the
/// insert replay of every request (the `select` seam): per-tenant
/// eviction, tree-wide eviction or a tenant purge, on prompts drawn from a
/// small page alphabet so paths share, split and fall empty often. After
/// every request each tenant's count equals the tokens it holds on nodes
/// the root still reaches, the tree-wide total equals the sum of the
/// counts, and the prompt is cached for the tenant it was routed to.
#[test]
fn test_match_and_insert_with_counts_stay_reachable_under_injected_evictions() {
    // splitmix64: the same sequence on every platform and toolchain.
    fn next(state: &mut u64) -> u64 {
        *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = *state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    const TENANTS: usize = 4;
    const PAGE_ALPHABET: u32 = 6;
    const MAX_PAGES: u64 = 4;
    const REQUESTS: usize = 2_000;

    let names: Vec<String> = (0..TENANTS).map(|i| format!("w{i}")).collect();
    let tree = TokenTree::new();
    let mut rng = 0x5EED_u64;
    for request in 0..REQUESTS {
        let pages = 1 + (next(&mut rng) % MAX_PAGES) as usize;
        let mut prompt = Vec::with_capacity(pages * PAGE_SIZE);
        for _ in 0..pages {
            let page = (next(&mut rng) % u64::from(PAGE_ALPHABET)) as u32;
            prompt.extend(make_tokens(1 + page * 1_000, 1));
        }
        let route = &names[(next(&mut rng) % TENANTS as u64) as usize];
        let victim = intern_tenant(&names[(next(&mut rng) % TENANTS as u64) as usize]);
        let budget = (next(&mut rng) % 5) as usize * PAGE_SIZE;
        let eviction = next(&mut rng) % 4;

        tree.match_and_insert_with(&prompt, |_| {
            match eviction {
                0 => tree.evict_tenant(&victim, budget),
                1 => tree.evict_tenant_by_size(budget * TENANTS),
                2 => tree.remove_tenant_all(&victim),
                _ => {}
            }
            Some(route.as_str())
        });

        for name in &names {
            assert_eq!(
                tree.tenant_token_size(&intern_tenant(name)),
                reachable_tokens(&tree, name),
                "request {request}: {name}'s count vs the tokens it holds on reachable nodes"
            );
        }
        assert_eq!(
            tree.total_token_size(),
            tree.get_tenant_token_counts().values().sum::<usize>(),
            "request {request}: total vs the per-tenant sum"
        );
        assert_eq!(
            tree.match_prefix_with_counts(&prompt).matched_token_count,
            prompt.len(),
            "request {request}: the prompt is cached"
        );
        for node in path_nodes(&tree, &prompt) {
            assert!(
                node.tenant_last_access_time.contains_key(route.as_str()),
                "request {request}: {route} owns the whole prompt"
            );
        }
    }
}

/// `touch_any_tenant` reports only a tenant it stamped in this call. The
/// pick and the stamp share one guard, so an eviction between them cannot
/// make the match name a tenant that no longer owns the node, and a match
/// never re-attaches an evicted tenant.
#[test]
fn test_touch_any_tenant_reports_only_a_stamped_tenant() {
    let node = Node::new(make_tokens(1, 1));
    let (w1, w2) = (intern_tenant("w1"), intern_tenant("w2"));
    node.touch_tenant(&w1, 1, false);
    node.touch_tenant(&w2, 2, false);

    // Cached fast path: the cached tenant still owns the node.
    *node.last_tenant.write() = Some(Arc::clone(&w1));
    let picked = node.touch_any_tenant(10, false).expect("owned node");
    assert!(Arc::ptr_eq(&picked, &w1));
    assert_eq!(*node.tenant_last_access_time.get("w1").expect("w1"), 10);
    assert_eq!(*node.tenant_last_access_time.get("w2").expect("w2"), 2);

    // The cached tenant was evicted: the fallback picks a tenant that
    // owns the node, stamps it, and does not bring the evicted one back.
    node.tenant_last_access_time.remove("w1");
    let picked = node
        .touch_any_tenant(32, false)
        .expect("w2 still owns the node");
    assert!(Arc::ptr_eq(&picked, &w2), "picked {picked}");
    assert_eq!(*node.tenant_last_access_time.get("w2").expect("w2"), 32);
    assert!(
        !node.tenant_last_access_time.contains_key("w1"),
        "a match must not re-attach an evicted tenant"
    );
    // 32 & 0xF == 0: the cache refresh names the tenant actually stamped.
    assert!(node
        .last_tenant
        .read()
        .as_ref()
        .is_some_and(|t| Arc::ptr_eq(t, &w2)));

    // No cache, two owners: evict whichever iterates first; the pick is
    // the other one, stamped.
    node.touch_tenant(&w1, 40, false);
    *node.last_tenant.write() = None;
    let first_in_order = node
        .tenant_last_access_time
        .iter()
        .next()
        .map(|entry| Arc::clone(entry.key()))
        .expect("two owners");
    let other = if first_in_order.as_ref() == "w1" {
        &w2
    } else {
        &w1
    };
    node.tenant_last_access_time.remove(first_in_order.as_ref());
    let picked = node.touch_any_tenant(41, false).expect("one owner left");
    assert!(Arc::ptr_eq(&picked, other), "picked {picked}");
    assert_eq!(
        *node
            .tenant_last_access_time
            .get(other.as_ref())
            .expect("other"),
        41
    );
    assert!(!node
        .tenant_last_access_time
        .contains_key(first_in_order.as_ref()));

    // All evicted: nothing to pick, nothing stamped or attached.
    node.tenant_last_access_time.remove(other.as_ref());
    assert!(node.touch_any_tenant(42, false).is_none());
    assert!(node.tenant_last_access_time.is_empty());
}

/// A miss of the `last_tenant` cache writes it, so the next lookup of the
/// node takes the fast path instead of walking the tenant map's shards again
/// (dashmap's walk allocates once per shard it enters, and a node whose
/// touches never land on a multiple of sixteen never cached before).
#[test]
fn test_any_tenant_lookups_write_the_cache_on_a_miss() {
    let node = Node::new(make_tokens(1, 1));
    let w1 = intern_tenant("w1");
    // ts 1: the one-in-sixteen refresh does not fire; the cache stays empty.
    node.touch_tenant(&w1, 1, false);
    assert!(node.last_tenant.read().is_none());

    let picked = node.get_any_tenant().expect("owned node");
    assert!(Arc::ptr_eq(&picked, &w1));
    assert!(node
        .last_tenant
        .read()
        .as_ref()
        .is_some_and(|t| Arc::ptr_eq(t, &w1)));

    // The cached tenant left the node: the miss replaces it with the tenant
    // the touch stamped (ts 3 is no multiple of sixteen either).
    let w2 = intern_tenant("w2");
    node.touch_tenant(&w2, 2, false);
    node.tenant_last_access_time.remove("w1");
    let picked = node.touch_any_tenant(3, false).expect("w2 owns the node");
    assert!(Arc::ptr_eq(&picked, &w2));
    assert!(node
        .last_tenant
        .read()
        .as_ref()
        .is_some_and(|t| Arc::ptr_eq(t, &w2)));
    assert_eq!(*node.tenant_last_access_time.get("w2").expect("w2"), 3);

    // Nothing owns the node: nothing is picked and nothing attached.
    node.tenant_last_access_time.remove("w2");
    assert!(node.touch_any_tenant(4, false).is_none());
    assert!(node.get_any_tenant().is_none());
    assert!(node.tenant_last_access_time.is_empty());
}

// ---- the path hash a mesh delta names ---------------------------------------------------

/// Every node carrying a path hash, with its root-to-node tokens.
fn hashed_nodes(tree: &TokenTree) -> Vec<(Vec<TokenId>, NodeRef)> {
    fn walk(node: &NodeRef, path: &mut Vec<TokenId>, out: &mut Vec<(Vec<TokenId>, NodeRef)>) {
        for child in &node.children {
            let child = child.value();
            let edge = child.tokens.read().clone();
            path.extend_from_slice(&edge);
            if child.path_hash.load(Ordering::Relaxed) != 0 {
                out.push((path.clone(), Arc::clone(child)));
            }
            walk(child, path, out);
            path.truncate(path.len() - edge.len());
        }
    }
    let mut out = Vec::new();
    walk(&tree.root, &mut Vec::new(), &mut out);
    out
}

/// The lookup's invariant: a node carries a hash iff the map names that node
/// under it. The hash is the caller's (of the sequence before page alignment),
/// so the path check reads the node's aligned tokens as a prefix of a pool
/// sequence instead; `hashed_nodes` gives the walk its texts.
fn assert_hashes_name_live_nodes(tree: &TokenTree) {
    let nodes = hashed_nodes(tree);
    assert_eq!(
        tree.hashed.len(),
        nodes.len(),
        "one entry per hashed node, no stale entry"
    );
    for (_, node) in &nodes {
        let hash = node.path_hash.load(Ordering::Relaxed);
        let named = tree
            .hashed
            .get(&hash)
            .and_then(|entry| entry.value().upgrade())
            .expect("the map names a live node");
        assert!(Arc::ptr_eq(&named, node), "the map names this node");
    }
}

fn tenant(name: &str) -> TenantId {
    Arc::from(name)
}

#[test]
fn a_hashed_insert_resolves_by_hash_and_attaches_along_the_whole_path() {
    let tree = TokenTree::new();
    let path = make_tokens(0, 2);
    let hash = crate::hash_token_path(&path);
    tree.insert_tokens_with_hash(&path, "t1", hash);
    assert_eq!(tree.hashed_paths(), 1);

    assert!(tree.insert_tenant_by_hash(hash, "t2"));
    assert_eq!(tree.tenant_token_size(&tenant("t2")), 2 * PAGE_SIZE);
    let matched = tree.match_prefix_with_counts(&path);
    assert_eq!(matched.matched_token_count, 2 * PAGE_SIZE);
    assert!(matched.matched_tenants.iter().any(|t| &**t == "t2"));

    assert!(!tree.insert_tenant_by_hash(crate::hash_token_path(&make_tokens(1_000, 2)), "t2"));
    assert_eq!(tree.tenant_token_size(&tenant("t2")), 2 * PAGE_SIZE);
    assert_hashes_name_live_nodes(&tree);
}

#[test]
fn the_hash_names_the_aligned_path_and_a_sequence_under_one_page_records_nothing() {
    let tree = TokenTree::new();
    let mut unaligned = make_tokens(0, 2);
    unaligned.extend(32..40);
    let hash = crate::hash_token_path(&unaligned);
    tree.insert_tokens_with_hash(&unaligned, "t1", hash);
    assert_eq!(tree.hashed_paths(), 1);
    assert!(tree.insert_tenant_by_hash(hash, "t2"));
    assert_eq!(tree.tenant_token_size(&tenant("t2")), 2 * PAGE_SIZE);

    let short: Vec<TokenId> = (0..(PAGE_SIZE as u32 - 1)).collect();
    tree.insert_tokens_with_hash(&short, "t1", crate::hash_token_path(&short));
    tree.match_and_insert_with_hash(&short, Some(crate::hash_token_path(&short)), |_| Some("t1"));
    assert_eq!(tree.hashed_paths(), 1);
    assert!(!tree.insert_tenant_by_hash(crate::hash_token_path(&short), "t2"));
    assert_hashes_name_live_nodes(&tree);
}

#[test]
fn two_tails_over_one_aligned_path_leave_one_hash_on_their_node() {
    // `base ++ [a]` and `base ++ [b, c]` both end at the node of `base` (the
    // tree aligns to the page): the node keeps the newer hash, the older
    // entry leaves the map with it, the older tail re-inserted takes the hash
    // back, and eviction takes the one entry that is left.
    let tree = TokenTree::new();
    let base = make_tokens(0, 2);
    let mut first = base.clone();
    first.push(100);
    let mut second = base.clone();
    second.extend([200, 201]);
    let (older, newer) = (
        crate::hash_token_path(&first),
        crate::hash_token_path(&second),
    );
    tree.insert_tokens_with_hash(&first, "t1", older);
    tree.match_and_insert_with_hash(&second, Some(newer), |_| Some("t1"));
    assert_eq!(tree.hashed_paths(), 1);
    assert!(!tree.insert_tenant_by_hash(older, "t2"));
    assert!(tree.insert_tenant_by_hash(newer, "t2"));
    assert_eq!(tree.tenant_token_size(&tenant("t2")), 2 * PAGE_SIZE);
    assert_hashes_name_live_nodes(&tree);

    tree.insert_tokens_with_hash(&first, "t1", older);
    assert_eq!(tree.hashed_paths(), 1);
    assert!(tree.insert_tenant_by_hash(older, "t3"));
    assert!(!tree.insert_tenant_by_hash(newer, "t3"));
    assert_hashes_name_live_nodes(&tree);

    tree.evict_tenant_by_size(0);
    assert_eq!(tree.hashed_paths(), 0);
    assert!(!tree.insert_tenant_by_hash(older, "t4"));
    assert_hashes_name_live_nodes(&tree);
}

#[test]
fn a_repaired_path_leaves_a_requests_hash_in_place_and_names_an_unnamed_node() {
    // A request named `base ++ [a]` at the node of `base`; a repair page
    // brings `base` under its own (aligned) hash: the node keeps the
    // request's hash and still takes the repair's tenant. A node the tree
    // never named itself takes the repair's hash.
    let tree = TokenTree::new();
    let base = make_tokens(0, 2);
    let mut tailed = base.clone();
    tailed.push(100);
    let (request, aligned) = (
        crate::hash_token_path(&tailed),
        crate::hash_token_path(&base),
    );
    tree.insert_tokens_with_hash(&tailed, "t1", request);
    tree.insert_tokens_with_hash_unless_named(&base, "t2", aligned);
    assert_eq!(tree.hashed_paths(), 1);
    assert_eq!(tree.tenant_token_size(&tenant("t2")), 2 * PAGE_SIZE);
    assert!(tree.insert_tenant_by_hash(request, "t3"));
    assert!(!tree.insert_tenant_by_hash(aligned, "t3"));

    let other = make_tokens(1_000, 1);
    tree.insert_tokens(&other, "t1");
    tree.insert_tokens_with_hash_unless_named(&other, "t2", crate::hash_token_path(&other));
    assert_eq!(tree.hashed_paths(), 2);
    assert!(tree.insert_tenant_by_hash(crate::hash_token_path(&other), "t3"));
    assert_hashes_name_live_nodes(&tree);
}

#[test]
fn a_repair_that_loses_the_claim_to_the_same_hash_keeps_the_shared_entry() {
    // The interleaving: a repair reads the node as unnamed; a request names
    // it with the same hash (insert, swap 0 -> h); the repair's claim then
    // loses the exchange to h itself. The entry is the request's as much as
    // the repair's and must stay, or the node is named and unreachable until
    // its eviction. The repair's stale read is played by calling the claim
    // directly after the request's record.
    let tree = TokenTree::new();
    let path = make_tokens(0, 2);
    let hash = crate::hash_token_path(&path);
    tree.insert_tokens_with_hash(&path, "t1", hash);
    let (_, node) = hashed_nodes(&tree)
        .pop()
        .expect("the request named the node");
    tree.claim_unless_named(&node, hash);
    assert_eq!(tree.hashed_paths(), 1);
    assert!(
        tree.insert_tenant_by_hash(hash, "t2"),
        "a peer's delta still finds the node"
    );
    assert_hashes_name_live_nodes(&tree);

    // Lost to a different hash: the repair's entry is the stray one and goes.
    let other = crate::hash_token_path(&make_tokens(5_000, 2));
    tree.claim_unless_named(&node, other);
    assert_eq!(tree.hashed_paths(), 1);
    assert!(!tree.insert_tenant_by_hash(other, "t3"));
    assert!(tree.insert_tenant_by_hash(hash, "t3"));
    assert_hashes_name_live_nodes(&tree);
}

#[test]
fn an_eviction_pass_drops_an_entry_whose_node_is_gone() {
    // A record that crosses its node's detach leaves an entry naming a node
    // that is gone; the next pass that evicts drops it.
    let tree = TokenTree::new();
    let path = make_tokens(0, 1);
    tree.insert_tokens_with_hash(&path, "t1", crate::hash_token_path(&path));
    tree.hashed.insert(7, Weak::new());
    assert_eq!(tree.hashed_paths(), 2);
    tree.evict_tenant_by_size(0);
    assert_eq!(tree.hashed_paths(), 0);
    assert_hashes_name_live_nodes(&tree);
}

#[test]
fn a_plain_insert_records_no_hash() {
    let tree = TokenTree::new();
    let path = make_tokens(0, 2);
    tree.insert_tokens(&path, "t1");
    tree.match_and_insert(&path, "t2");
    tree.match_and_insert_with_hash(&path, None, |_| Some("t3"));
    assert_eq!(tree.hashed_paths(), 0);
    assert!(!tree.insert_tenant_by_hash(crate::hash_token_path(&path), "t4"));
}

#[test]
fn the_fused_walk_records_the_hash_at_the_node_the_path_ends_at() {
    let tree = TokenTree::new();
    let (a, b, c) = branching_paths();
    let shared = a[..PAGE_SIZE].to_vec();
    let hashes = [
        crate::hash_token_path(&a),
        crate::hash_token_path(&b),
        crate::hash_token_path(&c),
        crate::hash_token_path(&shared),
    ];
    // A new leaf; a split with a new branch; another branch; the shared
    // first page (a path ending at the split node); a full match of the
    // first leaf; a walk that asked for no hash.
    tree.match_and_insert_with_hash(&a, Some(hashes[0]), |_| Some("t1"));
    tree.match_and_insert_with_hash(&b, Some(hashes[1]), |_| Some("t1"));
    tree.match_and_insert_with_hash(&c, Some(hashes[2]), |_| Some("t1"));
    tree.match_and_insert_with_hash(&shared, Some(hashes[3]), |_| Some("t1"));
    tree.match_and_insert_with_hash(&a, Some(hashes[0]), |_| Some("t2"));
    tree.match_and_insert_with_hash(&b, None, |_| Some("t2"));
    assert_eq!(tree.hashed_paths(), 4);
    assert_hashes_name_live_nodes(&tree);

    for hash in hashes {
        assert!(tree.insert_tenant_by_hash(hash, "t3"));
    }
    // The shared page plus each path's own remainder.
    assert_eq!(
        tree.tenant_token_size(&tenant("t3")),
        PAGE_SIZE + (a.len() - PAGE_SIZE) + (b.len() - PAGE_SIZE) + (c.len() - PAGE_SIZE)
    );
}

#[test]
fn a_split_leaves_the_hash_on_the_node_that_keeps_the_path() {
    let tree = TokenTree::new();
    let (a, b, _) = branching_paths();
    let hash = crate::hash_token_path(&a);
    tree.insert_tokens_with_hash(&a, "t1", hash);
    // Splits `a` at the shared first page.
    tree.insert_tokens(&b, "t1");
    assert_eq!(tree.hashed_paths(), 1);
    assert!(tree.insert_tenant_by_hash(hash, "t2"));
    assert_eq!(tree.tenant_token_size(&tenant("t2")), a.len());
    assert_hashes_name_live_nodes(&tree);
}

#[test]
fn eviction_forgets_a_hash_with_its_node_oldest_first() {
    let tree = TokenTree::new();
    let (alpha, bravo) = (make_tokens(0, 1), make_tokens(1_000, 1));
    let older = crate::hash_token_path(&alpha);
    let newer = crate::hash_token_path(&bravo);
    tree.insert_tokens_with_hash(&alpha, "t1", older);
    tree.insert_tokens_with_hash(&bravo, "t1", newer);

    // Room for one of the two one-page paths: the older leaf goes.
    tree.evict_tenant_by_size(PAGE_SIZE);
    assert_eq!(tree.hashed_paths(), 1);
    assert!(!tree.insert_tenant_by_hash(older, "t2"));
    assert!(tree.insert_tenant_by_hash(newer, "t2"));
    assert_hashes_name_live_nodes(&tree);

    tree.evict_tenant_by_size(0);
    assert_eq!(tree.hashed_paths(), 0);
    assert!(!tree.insert_tenant_by_hash(newer, "t3"));
}

#[test]
fn a_working_set_within_the_budget_keeps_every_hash() {
    let tree = TokenTree::new();
    let paths: Vec<Vec<TokenId>> = (0..20).map(|i| make_tokens(i * 10_000, 3)).collect();
    for path in &paths {
        tree.insert_tokens_with_hash(path, "t1", crate::hash_token_path(path));
    }
    tree.evict_tenant_by_size(tree.total_token_size());
    assert_eq!(tree.hashed_paths(), 20);
    for path in &paths {
        assert!(tree.insert_tenant_by_hash(crate::hash_token_path(path), "t2"));
    }
    assert_hashes_name_live_nodes(&tree);
}

#[test]
fn re_inserting_a_path_keeps_one_entry() {
    let tree = TokenTree::new();
    let path = make_tokens(0, 2);
    let hash = crate::hash_token_path(&path);
    for who in ["t1", "t2", "t1"] {
        tree.insert_tokens_with_hash(&path, who, hash);
    }
    assert!(tree.insert_tenant_by_hash(hash, "t3"));
    assert!(tree.insert_tenant_by_hash(hash, "t3"));
    assert_eq!(tree.hashed_paths(), 1);
    assert_eq!(tree.tenant_token_size(&tenant("t3")), 2 * PAGE_SIZE);
    assert_hashes_name_live_nodes(&tree);
}

#[test]
fn removing_a_tenant_everywhere_forgets_the_hashes_of_the_nodes_it_empties() {
    let tree = TokenTree::new();
    let (mine, shared) = (make_tokens(0, 1), make_tokens(1_000, 1));
    tree.insert_tokens_with_hash(&mine, "t1", crate::hash_token_path(&mine));
    tree.insert_tokens_with_hash(&shared, "t1", crate::hash_token_path(&shared));
    tree.insert_tokens(&shared, "t2");
    tree.remove_tenant_all(&tenant("t1"));
    assert_eq!(tree.hashed_paths(), 1);
    assert!(!tree.insert_tenant_by_hash(crate::hash_token_path(&mine), "t3"));
    assert!(tree.insert_tenant_by_hash(crate::hash_token_path(&shared), "t3"));
    assert_hashes_name_live_nodes(&tree);
    tree.clear();
    assert_eq!(tree.hashed_paths(), 0);
}

#[test]
fn hashes_name_live_nodes_through_random_inserts_and_evictions() {
    // 20,000 operations over conversation-shaped sequences (pages shared
    // within a conversation, a first page shared across four heads, every
    // sequence also under a short unaligned tail that ends at the same
    // node): hashed and plain inserts, lookups by hash and budget evictions.
    // After every eviction the map names exactly the live hashed nodes, and
    // a hash that resolves names a sequence the tree then matches to its
    // page-aligned length.
    use rand::{rngs::StdRng, RngExt, SeedableRng};
    let mut rng = StdRng::seed_from_u64(1377);
    let mut pool: Vec<Vec<TokenId>> = Vec::new();
    for conversation in 0..60u32 {
        let mut tokens = make_tokens(conversation % 4 * 100_000, 1);
        for turn in 0..5u32 {
            tokens.extend(make_tokens(
                1_000_000 + conversation * 1_000 + turn * 100,
                1,
            ));
            pool.push(tokens.clone());
            let mut tailed = tokens.clone();
            let tail = 1 + conversation % (PAGE_SIZE as u32 - 1);
            tailed.extend(2_000_000 + turn..2_000_000 + turn + tail);
            pool.push(tailed);
        }
    }
    let tenants = ["t1", "t2", "t3", "t4"];
    let tree = TokenTree::new();
    for _ in 0..20_000 {
        let tokens = &pool[rng.random_range(0..pool.len())];
        let who = tenants[rng.random_range(0..tenants.len())];
        match rng.random_range(0..10) {
            0 => {
                tree.evict_tenant_by_size(rng.random_range(0..3_000));
                assert_hashes_name_live_nodes(&tree);
            }
            1 | 2 => {
                if tree.insert_tenant_by_hash(crate::hash_token_path(tokens), who) {
                    assert_eq!(
                        tree.match_prefix_with_counts(tokens).matched_token_count,
                        align_to_page(tokens.len(), PAGE_SIZE)
                    );
                }
            }
            3 => tree.insert_tokens(tokens, who),
            4..=6 => tree.insert_tokens_with_hash(tokens, who, crate::hash_token_path(tokens)),
            _ => {
                tree.match_and_insert_with_hash(
                    tokens,
                    Some(crate::hash_token_path(tokens)),
                    |_| Some(who),
                );
            }
        }
    }
    assert_hashes_name_live_nodes(&tree);
    for who in tenants {
        tree.remove_tenant_all(&tenant(who));
    }
    assert_eq!(tree.hashed_paths(), 0);
    assert_hashes_name_live_nodes(&tree);
}

/// A purge by name beside the writes of its own tenant leaves no prompt
/// standing that the tenant's count lacks. One writer inserts prompt after
/// prompt for the tenant, none a prefix of another. The purge runs each time
/// the tenant holds 500 prompts, so its removals take long enough for whole
/// inserts to fall between its walk and its end, and it is repeated until 50
/// prompts were written beside one purge. A count dropped whole behind the
/// removals erased the count of every such prompt.
#[test]
fn test_remove_tenant_all_beside_inserts_keeps_prompts_counted() {
    let tree = TokenTree::new();
    let purged = tenant("tenant1");
    let written = AtomicUsize::new(0);
    let done = AtomicBool::new(false);
    thread::scope(|scope| {
        scope.spawn(|| {
            for prompt in 0..4_000_000_u32 {
                if done.load(Ordering::Relaxed) {
                    break;
                }
                tree.match_and_insert(&make_tokens(prompt * 1_000, 4), "tenant1");
                written.fetch_add(1, Ordering::Relaxed);
            }
        });
        let until = Instant::now() + Duration::from_secs(60);
        loop {
            if Instant::now() >= until {
                // The writer stops too: `thread::scope` joins it ahead of
                // the panic, and it would write on with no purge.
                done.store(true, Ordering::Relaxed);
                panic!("no purge ran beside 50 inserts");
            }
            if tree.tenant_token_size(&purged) < 500 * 4 * PAGE_SIZE {
                thread::yield_now();
                continue;
            }
            let before = written.load(Ordering::Relaxed);
            tree.remove_tenant_all(&purged);
            if written.load(Ordering::Relaxed) >= before + 50 {
                break;
            }
        }
        done.store(true, Ordering::Relaxed);
    });

    // At rest. The root's own entry is no prompt.
    let standing: usize = tree.iter_entries().map(|(prompt, _)| prompt.len()).sum();
    let counted = tree.tenant_token_size(&purged);
    assert!(
        counted >= standing,
        "{standing} tokens stand in the tree, {counted} are counted"
    );
}

/// A removal beside a split debits what the tenant held on the node when
/// its ownership left. The purge's step for one node runs here by hand: its
/// helper, then the debit. A second tenant's insert splits the node at its
/// page boundary, and a read guard of the test's parks that split ahead of
/// its `tokens` write section. A waiting writer holds every later reader
/// off, so the helper's read of the length runs behind the split. A helper
/// that took the ownership ahead of the guard debited the suffix alone: the
/// split's clone no longer named the tenant, and its prefix stayed counted
/// with no node behind it, past every later purge. Under one guard the
/// helper waits, the new prefix node keeps the tenant with its count, and
/// the tenant's next purge takes both.
#[test]
fn a_removal_beside_a_split_leaves_no_count_without_a_node() {
    let tree = TokenTree::new();
    let (purged, prompt) = (tenant("tenant1"), make_tokens(1, 2));
    tree.insert_tokens(&prompt, "tenant1");
    let node = Arc::clone(tree.root.children.iter().next().unwrap().value());
    let entered = AtomicBool::new(false);
    let until = Instant::now() + Duration::from_secs(60);

    thread::scope(|scope| {
        let held = node.tokens.read();
        scope.spawn(|| tree.insert_tokens(&prompt[..PAGE_SIZE], "tenant2"));
        while node.tokens.try_read().is_some() {
            assert!(Instant::now() < until, "the split never asked to write");
            thread::yield_now();
        }
        scope.spawn(|| {
            entered.store(true, Ordering::Relaxed);
            let taken = tree.remove_tenant_and_cleanup(&node, &purged).0;
            tree.sub_tenant_tokens(&purged, taken);
        });
        // The split is let go once the ownership left, as it does where the
        // helper takes it ahead of the guard, or 50 ms into the helper's wait.
        while !entered.load(Ordering::Relaxed) {
            thread::yield_now();
        }
        let waited = Instant::now() + Duration::from_millis(50);
        while node.tenant_last_access_time.contains_key("tenant1") && Instant::now() < waited {
            thread::yield_now();
        }
        drop(held);
    });

    // The split ran: the node keeps its second page alone.
    assert_eq!(node.tokens.read().len(), PAGE_SIZE);
    tree.remove_tenant_all(&purged);
    assert!(
        !tree.get_tenant_token_counts().contains_key("tenant1"),
        "{} tokens are counted for a tenant no node names",
        tree.tenant_token_size(&purged)
    );
}

/// A purge leaves the purged tenant nothing counted, in the token tree and in
/// the string tree alike, where another tenant's inserts split its nodes
/// meanwhile. `worker-a` holds `GROUPS` heads with `FAN` keys of two more
/// parts under each. While it is purged, a second thread inserts for
/// `worker-b` a key that shares two parts with each of them and differs in
/// the third: every such insert splits one node of `worker-a`. A split
/// between the purge's walk and that node's removal hands `worker-a`'s
/// second part to a new node the walk never saw, under a first part the
/// purge cleared: one walk left it standing, counted, to the tenant's next
/// purge, and the pruned walk does not reach it. The size is the read
/// because no insert for `worker-a` runs beside the purge: every node that
/// still names it is counted.
#[test]
fn a_purge_beside_splits_by_another_tenant_leaves_the_purged_nothing_counted() {
    const GROUPS: u32 = 2_000;
    const FAN: u32 = 10;
    /// A tree by its name: its insert of the key `(group, leaf, third)` for
    /// a tenant, its purge of `worker-a`, and what it then counts for it.
    type Row<'a> = (
        &'a str,
        &'a (dyn Fn(u32, u32, u32, &str) + Sync),
        &'a dyn Fn(),
        &'a dyn Fn() -> usize,
    );
    let purged = tenant("worker-a");
    let (tokens, texts) = (TokenTree::new(), crate::string_tree::Tree::new());
    let prompt = |group: u32, leaf: u32, third: u32| {
        let second = group * 100_000 + (leaf + 1) * 1_000;
        let mut prompt = make_tokens(group * 100_000, 1);
        prompt.extend(make_tokens(second, 1));
        prompt.extend(make_tokens(second + third, 1));
        prompt
    };
    let text = |group: u32, leaf: u32, third: u32| {
        format!("group {group:04} of the head, leaf {leaf:02} of the middle, the tail {third}")
    };
    let rows: [Row<'_>; 2] = [
        (
            "token tree",
            &|group, leaf, third, tenant| tokens.insert_tokens(&prompt(group, leaf, third), tenant),
            &|| tokens.remove_tenant_all(&purged),
            &|| tokens.tenant_token_size(&purged),
        ),
        (
            "string tree",
            &|group, leaf, third, tenant| texts.insert_text(&text(group, leaf, third), tenant),
            &|| texts.remove_tenant_all(&purged),
            &|| texts.tenant_char_size(&purged),
        ),
    ];

    let left = rows.map(|(tree, insert, purge, counted)| {
        for group in 0..GROUPS {
            for leaf in 0..FAN {
                insert(group, leaf, 100, "worker-a");
            }
        }
        let splitting = AtomicBool::new(false);
        thread::scope(|scope| {
            scope.spawn(|| {
                for group in 0..GROUPS {
                    for leaf in 0..FAN {
                        insert(group, leaf, 200, "worker-b");
                        splitting.store(true, Ordering::Relaxed);
                    }
                }
            });
            while !splitting.load(Ordering::Relaxed) {
                thread::yield_now();
            }
            purge();
        });
        (tree, counted())
    });
    assert_eq!(
        left,
        [("token tree", 0), ("string tree", 0)],
        "what each tree still counts for the purged tenant"
    );
}

/// The two root rows of a tenant are ensure-present: a new tenant takes both, and a tenant that
/// holds them writes neither again, by the plain insert and by the fused match and insert.
#[test]
fn test_present_tenant_writes_no_root_row() {
    let written = || crate::common::TENANT_ROW_WRITES.with(|writes| writes.get());
    let tree = TokenTree::new();
    let tokens: Vec<TokenId> = (0..1024).collect();
    let before = written();

    tree.insert_tokens(&tokens, "row-count-tenant-a");
    assert_eq!(
        written() - before,
        2,
        "a new tenant takes its two root rows"
    );
    tree.insert_tokens(&tokens, "row-count-tenant-a");
    assert_eq!(
        written() - before,
        2,
        "the plain insert of a present tenant writes no row"
    );
    tree.match_and_insert(&tokens, "row-count-tenant-a");
    assert_eq!(
        written() - before,
        2,
        "the fused insert of a present tenant writes no row"
    );
    tree.match_and_insert(&tokens, "row-count-tenant-b");
    assert_eq!(
        written() - before,
        4,
        "the fused insert of a new tenant takes its two rows"
    );
    tree.insert_tokens(&tokens, "row-count-tenant-b");
    assert_eq!(
        written() - before,
        4,
        "a tenant the fused insert entered writes no row again"
    );
}

#[test]
fn dropping_the_tree_leaves_a_held_entry_its_children() {
    let tree = TokenTree::new();
    let tokens = make_tokens(1, 3);
    for pages in (1..=3).rev() {
        tree.insert_tokens(&tokens[..pages * PAGE_SIZE], "w0");
    }
    let only_child = |node: &NodeRef| Arc::clone(node.children.iter().next().unwrap().value());
    let middle = only_child(&only_child(&tree.root));
    let leaf = Arc::downgrade(&only_child(&middle));

    drop(tree);
    assert_eq!(middle.children.len(), 1, "a held entry keeps its children");
    assert!(leaf.upgrade().is_some());

    drop(middle);
    assert!(leaf.upgrade().is_none(), "the last owner frees the rest");
}

#[test]
fn entry_by_hash_returns_path_and_tenants_for_live_hash() {
    let tree = TokenTree::new();
    let tokens = make_tokens(1, 2);
    let hash = crate::hash_token_path(&tokens);
    assert!(tree.entry_by_hash(0).is_none());
    assert!(tree.entry_by_hash(hash).is_none());

    tree.insert_tokens_with_hash(&tokens, "http://w1:8000", hash);
    let mut split_sibling = make_tokens(1, 1);
    split_sibling.extend(make_tokens(500, 1));
    tree.insert_tokens(&split_sibling, "http://w2:8000");

    let (found_tokens, tenants) = tree.entry_by_hash(hash).expect("hashed path exists");
    assert_eq!(found_tokens, tokens);
    assert_eq!(tenants.len(), 1);
    assert_eq!(tenants[0].0.as_ref(), "http://w1:8000");
    assert!(tree.entry_by_hash(hash.wrapping_add(1)).is_none());

    // A tentative map entry whose node now carries another hash is rejected.
    let node = tree
        .hashed
        .get(&hash)
        .and_then(|e| e.value().upgrade())
        .expect("live hashed node");
    let tentative = hash.wrapping_add(2);
    tree.hashed.insert(tentative, Arc::downgrade(&node));
    assert!(
        tree.entry_by_hash(tentative).is_none(),
        "entry_by_hash must reject tentative map entries whose node carries a different hash"
    );
    tree.hashed.remove(&tentative);

    // Detached nodes must return None even while an Arc still keeps `node` and
    // its stale `parent` link alive.
    tree.remove_tenant_all(&intern_tenant("http://w1:8000"));
    assert!(tree.entry_by_hash(hash).is_none());
    assert!(tree.path_of(&node).is_none());

    // Clearing the tree invalidates any live hashed lookup too.
    let next_tokens = make_tokens(200, 1);
    tree.insert_tokens_with_hash(&next_tokens, "http://w3:8000", 77);
    assert!(tree.entry_by_hash(77).is_some());
    tree.clear();
    assert!(tree.entry_by_hash(77).is_none());
}

#[test]
fn tenants_for_prefix_returns_all_tenants_read_only_without_cap() {
    let tree = TokenTree::new();
    let shared = make_tokens(1, 2);
    assert!(tree.tenants_for_prefix(&[]).is_empty());
    assert!(tree.tenants_for_prefix(&shared[..1]).is_empty());
    assert!(tree.tenants_for_prefix(&shared).is_empty());

    // Create an unhashed split node at `shared` (2 pages) with 10 tenants (> 8 cap).
    let mut ext_a = shared.clone();
    ext_a.extend(make_tokens(500, 1));
    let mut ext_b = shared.clone();
    ext_b.extend(make_tokens(600, 1));
    for idx in 0..9 {
        tree.insert_tokens(&ext_a, &format!("t{idx:02}"));
    }
    tree.insert_tokens(&ext_b, "t09");

    // Unaligned prefix must return empty.
    let mut unaligned = shared.clone();
    unaligned.push(999);
    assert!(tree.tenants_for_prefix(&unaligned).is_empty());

    let page_key = page_key_of(&shared, tree.page_size);
    let split_node = Arc::clone(tree.root.children.get(&page_key).unwrap().value());
    let before_timestamps = snapshot_tenants(&split_node);

    let found = tree.tenants_for_prefix(&shared);
    let expected_names: Vec<String> = (0..10).map(|idx| format!("t{idx:02}")).collect();
    let found_names: Vec<&str> = found.iter().map(|(t, _)| t.as_ref()).collect();
    assert_eq!(found_names, expected_names);
    assert_eq!(
        snapshot_tenants(&split_node),
        before_timestamps,
        "tenants_for_prefix must not touch or mutate tenant timestamps"
    );

    // Compressed 3-page edge matches its 2-page aligned prefix, not a 4-page extension.
    let comp_full = make_tokens(900, 3);
    tree.insert_tokens(&comp_full, "t_comp");
    let comp_prefix = &comp_full[..2 * tree.page_size];
    let comp_found = tree.tenants_for_prefix(comp_prefix);
    assert_eq!(comp_found.len(), 1);
    assert_eq!(comp_found[0].0.as_ref(), "t_comp");
    let mut comp_longer = comp_full.clone();
    comp_longer.extend(make_tokens(1200, 1));
    assert!(tree.tenants_for_prefix(&comp_longer).is_empty());

    // Removing a tenant removes it cleanly and lookup never restores it.
    tree.remove_tenant_all(&intern_tenant("t09"));
    let after_remove = tree.tenants_for_prefix(&shared);
    assert_eq!(after_remove.len(), 9);
    assert!(!after_remove.iter().any(|(t, _)| t.as_ref() == "t09"));
    assert_eq!(
        tree.tenant_token_count
            .get(&intern_tenant("t09"))
            .map(|v| *v),
        None,
        "read-only lookup must not recreate an evicted tenant"
    );

    tree.clear();
    assert!(tree.tenants_for_prefix(&shared).is_empty());
}

#[test]
fn tenants_for_prefix_keeps_live_owner_across_concurrent_split_and_evict() {
    use std::sync::Barrier;

    let two_pages = make_tokens(1, 2);
    let first_page = two_pages[..16].to_vec();

    for _ in 0..64 {
        let tree = Arc::new(TokenTree::new());
        tree.insert_tokens(&two_pages, "tenant_a");

        let barrier = Arc::new(Barrier::new(2));
        let writer_tree = Arc::clone(&tree);
        let writer_barrier = Arc::clone(&barrier);
        let writer_first = first_page.clone();
        let writer = thread::spawn(move || {
            writer_barrier.wait();
            writer_tree.insert_tokens(&writer_first, "tenant_a");
            writer_tree.evict_tenant_by_size(16);
        });

        barrier.wait();
        let found = tree.tenants_for_prefix(&first_page);
        writer.join().unwrap();

        assert!(
            found.iter().any(|(t, _)| t.as_ref() == "tenant_a"),
            "tenant_a never lost the first page across split+evict: got {found:?}"
        );
    }
}

#[test]
fn match_and_insert_with_hash_for_candidates_probes_before_cap() {
    let tree = TokenTree::new();
    let tokens = make_tokens(10, 2);
    let hash = crate::hash_token_path(&tokens);

    // Populate well over MATCHED_TENANTS_CAP (8) ineligible tenants alongside
    // one eligible tenant on the same node.
    for idx in 0..24 {
        tree.insert_tokens_with_hash(&tokens, &format!("http://p{idx}:8000"), hash);
    }
    tree.insert_tokens_with_hash(&tokens, "http://d0:8000", hash);

    let mut seen_matched = Vec::new();
    let result = tree.match_and_insert_with_hash_for_candidates(
        &tokens,
        Some(hash),
        |cb| {
            for url in ["http://d1:8000", "http://d0:8000", "http://d0:8000"] {
                if !cb(url) {
                    break;
                }
            }
        },
        |matched| {
            seen_matched = matched
                .matched_tenants
                .iter()
                .map(|t| t.to_string())
                .collect();
            Some("http://d0:8000")
        },
    );
    assert_eq!(result.matched_token_count, tokens.len());
    assert_eq!(
        seen_matched,
        vec!["http://d0:8000".to_string()],
        "eligible tenant must be found directly without duplicates or crowding by >8 ineligible holders"
    );

    // A deeper child held only by ineligible tenants (e.g., prefill-only suffix
    // in a decode tree) must fall back to the deepest ancestor with an eligible
    // holder and report that ancestor's matched token count.
    let mut extended = tokens.clone();
    extended.extend(make_tokens(500, 1));
    tree.insert_tokens(&extended, "http://p-only:8000");
    let mut fallback_matched = Vec::new();
    let mut fallback_len = 0;
    tree.match_and_insert_with_hash_for_candidates(
        &extended,
        None,
        |cb| {
            for url in ["http://d1:8000", "http://d0:8000"] {
                if !cb(url) {
                    break;
                }
            }
        },
        |matched| {
            fallback_len = matched.matched_token_count;
            fallback_matched = matched
                .matched_tenants
                .iter()
                .map(|t| t.to_string())
                .collect();
            None
        },
    );
    assert_eq!(fallback_len, tokens.len());
    assert_eq!(fallback_matched, vec!["http://d0:8000".to_string()]);

    // When >MATCHED_TENANTS_CAP eligible tenants hold the node, probing stops at the cap.
    for idx in 1..=12 {
        tree.insert_tokens_with_hash(&tokens, &format!("http://d{idx}:8000"), hash);
    }
    let eligible: Vec<String> = (0..=12).map(|idx| format!("http://d{idx}:8000")).collect();
    let capped = tree.match_and_insert_with_hash_for_candidates(
        &tokens,
        Some(hash),
        |cb| {
            for url in &eligible {
                if !cb(url) {
                    break;
                }
            }
        },
        |_| None,
    );
    assert_eq!(capped.matched_tenants.len(), MATCHED_TENANTS_CAP);
    assert!(capped
        .matched_tenants
        .iter()
        .all(|t| t.starts_with("http://d")));
}

#[test]
fn remote_hash_alias_applies_deltas_without_polluting_exact_lookup_and_tracks_eviction() {
    let tree = TokenTree::with_config(32, EvictionPolicy::Lru);
    let tokens_48: Vec<TokenId> = (1..=48).collect();
    let aligned_32 = &tokens_48[..32];
    let hash_32 = crate::hash_token_path(aligned_32);
    let hash_48 = crate::hash_token_path(&tokens_48);

    tree.insert_tokens_with_hash_unless_named_and_alias(
        aligned_32,
        "w0",
        hash_32,
        Some((hash_48, tokens_48.len())),
        true,
    );

    // Exact-path lookup stays strictly keyed by the locally aligned 32-token hash.
    assert!(
        tree.entry_by_hash(hash_48).is_none(),
        "alias hash must not answer exact-path entry_by_hash with truncated 32-token prefix"
    );
    let (exact_tokens, exact_tenants) = tree
        .entry_by_hash(hash_32)
        .expect("canonical 32-token hash");
    assert_eq!(exact_tokens, aligned_32);
    assert_eq!(exact_tenants.len(), 1);
    assert_eq!(exact_tenants[0].0.as_ref(), "w0");

    // Subsequent deltas carrying the 48-token hash hit the alias map and report
    // `Alias { remote_len: 48 }` without overwriting the canonical 32-token hash.
    assert_eq!(
        tree.insert_tenant_by_hash_outcome(hash_48, "w1"),
        HashInsertOutcome::Alias { remote_len: 48 }
    );
    assert_eq!(
        tree.insert_tenant_by_hash_outcome(hash_32, "w2"),
        HashInsertOutcome::Exact { path_len: 32 }
    );
    assert!(tree.entry_by_hash(hash_48).is_none());
    let (_, updated_tenants) = tree
        .entry_by_hash(hash_32)
        .expect("canonical hash preserved");
    let names: Vec<&str> = updated_tenants.iter().map(|(t, _)| t.as_ref()).collect();
    assert_eq!(names, vec!["w0", "w1", "w2"]);

    // Evicting the node immediately sweeps the alias map before any lookup runs.
    tree.evict_tenant_by_size(0);
    assert!(tree.remote_hashed.is_empty());
    assert_eq!(
        tree.insert_tenant_by_hash_outcome(hash_48, "w3"),
        HashInsertOutcome::Miss
    );

    // `remove_tenant_all` and `clear` also immediately clear aliases before any lookup.
    tree.insert_tokens_with_hash_unless_named_and_alias(
        aligned_32,
        "w0",
        hash_32,
        Some((hash_48, tokens_48.len())),
        true,
    );
    assert!(tree.insert_tenant_by_hash(hash_48, "w0"));
    tree.remove_tenant_all(&intern_tenant("w0"));
    assert!(tree.remote_hashed.is_empty());
    assert!(!tree.insert_tenant_by_hash(hash_48, "w1"));

    tree.insert_tokens_with_hash_unless_named_and_alias(
        aligned_32,
        "w0",
        hash_32,
        Some((hash_48, tokens_48.len())),
        true,
    );
    tree.clear();
    assert!(tree.remote_hashed.is_empty());
    assert!(!tree.insert_tenant_by_hash(hash_48, "w1"));
}

#[test]
fn remote_hash_aliases_stay_bounded_per_node_and_preserve_distinct_nodes_and_purge_cycles() {
    let tree = TokenTree::with_config(32, EvictionPolicy::Lru);
    let shared_prefix: Vec<TokenId> = (1..=32).collect();
    let hash_32 = crate::hash_token_path(&shared_prefix);

    // 1. Many distinct suffixes sharing ONE 32-token node stay strictly capped
    // at `MAX_REMOTE_HASH_ALIASES_PER_NODE` while the tree stays at 32 tokens.
    let total_suffixes = MAX_REMOTE_HASH_ALIASES_PER_NODE + 32;
    let mut alias_hashes = Vec::with_capacity(total_suffixes);
    for suffix_idx in 0..total_suffixes {
        let mut tokens_48 = shared_prefix.clone();
        let base = 100_000 + (suffix_idx as u32) * 16;
        tokens_48.extend(base..base + 16);
        let hash_48 = crate::hash_token_path(&tokens_48);
        alias_hashes.push(hash_48);
        tree.insert_tokens_with_hash_unless_named_and_alias(
            &shared_prefix,
            "w0",
            hash_32,
            Some((hash_48, tokens_48.len())),
            true,
        );
    }

    assert_eq!(tree.total_token_size(), 32);
    assert_eq!(tree.remote_hashed.len(), MAX_REMOTE_HASH_ALIASES_PER_NODE);
    assert_eq!(
        tree.insert_tenant_by_hash_outcome(alias_hashes[0], "w1"),
        HashInsertOutcome::Miss
    );
    assert_eq!(
        tree.insert_tenant_by_hash_outcome(*alias_hashes.last().unwrap(), "w1"),
        HashInsertOutcome::Alias { remote_len: 48 }
    );
    assert_eq!(
        tree.insert_tenant_by_hash_outcome(hash_32, "w2"),
        HashInsertOutcome::Exact { path_len: 32 }
    );

    // Targeted refresh of two alternating hot aliases survives subsequent
    // bulk replays (`evict_alias_on_full = false`) of all >256 suffixes.
    for &hot in &[alias_hashes[0], alias_hashes[1]] {
        tree.insert_tokens_with_hash_unless_named_and_alias(
            &shared_prefix,
            "w0",
            hash_32,
            Some((hot, 48)),
            true,
        );
    }
    for &h in &alias_hashes {
        tree.insert_tokens_with_hash_unless_named_and_alias(
            &shared_prefix,
            "w0",
            hash_32,
            Some((h, 48)),
            false,
        );
    }
    assert_eq!(tree.remote_hashed.len(), MAX_REMOTE_HASH_ALIASES_PER_NODE);
    assert_eq!(
        tree.insert_tenant_by_hash_outcome(alias_hashes[0], "w1"),
        HashInsertOutcome::Alias { remote_len: 48 }
    );
    assert_eq!(
        tree.insert_tenant_by_hash_outcome(alias_hashes[1], "w1"),
        HashInsertOutcome::Alias { remote_len: 48 }
    );

    // 2. Distinct live aligned nodes each retain their own alias without
    // evicting one another even past the per-node cap.
    let distinct_tree = TokenTree::with_config(32, EvictionPolicy::Lru);
    let distinct_count = MAX_REMOTE_HASH_ALIASES_PER_NODE + 32;
    let mut distinct_aliases = Vec::with_capacity(distinct_count);
    for idx in 0..distinct_count {
        let base = 500_000 + (idx as u32) * 64;
        let tokens_48: Vec<TokenId> = (base..base + 48).collect();
        let aligned = &tokens_48[..32];
        let h32 = crate::hash_token_path(aligned);
        let h48 = crate::hash_token_path(&tokens_48);
        distinct_aliases.push(h48);
        distinct_tree.insert_tokens_with_hash_unless_named_and_alias(
            aligned,
            "w0",
            h32,
            Some((h48, 48)),
            false,
        );
    }
    assert_eq!(distinct_tree.remote_hashed.len(), distinct_count);
    for &h48 in &distinct_aliases {
        assert_eq!(
            distinct_tree.insert_tenant_by_hash_outcome(h48, "w1"),
            HashInsertOutcome::Alias { remote_len: 48 }
        );
    }

    // 3. Repeated purge-and-repair of one prefix while an unrelated alias stays
    // live never accumulates duplicate queue entries.
    let cycle_tree = TokenTree::with_config(32, EvictionPolicy::Lru);
    let keep_tokens: Vec<TokenId> = (1..=48).collect();
    let keep_h32 = crate::hash_token_path(&keep_tokens[..32]);
    let keep_h48 = crate::hash_token_path(&keep_tokens);
    cycle_tree.insert_tokens_with_hash_unless_named_and_alias(
        &keep_tokens[..32],
        "keep",
        keep_h32,
        Some((keep_h48, 48)),
        true,
    );

    let churn_tokens: Vec<TokenId> = (10_001..=10_048).collect();
    let churn_h32 = crate::hash_token_path(&churn_tokens[..32]);
    let churn_h48 = crate::hash_token_path(&churn_tokens);
    for _ in 0..200 {
        cycle_tree.insert_tokens_with_hash_unless_named_and_alias(
            &churn_tokens[..32],
            "churn",
            churn_h32,
            Some((churn_h48, 48)),
            true,
        );
        cycle_tree.remove_tenant_all(&intern_tenant("churn"));
        assert_eq!(cycle_tree.remote_hashed.len(), 1);
    }
    cycle_tree.insert_tokens_with_hash_unless_named_and_alias(
        &churn_tokens[..32],
        "churn",
        churn_h32,
        Some((churn_h48, 48)),
        true,
    );
    assert_eq!(cycle_tree.remote_hashed.len(), 2);
    let churn_node = cycle_tree
        .hashed
        .get(&churn_h32)
        .and_then(|e| e.value().upgrade())
        .expect("live churn node");
    assert_eq!(churn_node.remote_aliases.lock().len(), 1);
}

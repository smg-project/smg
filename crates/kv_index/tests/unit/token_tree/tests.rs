use std::{
    cell::Cell,
    sync::{atomic::AtomicBool, mpsc, Arc},
    thread,
    time::{Duration, Instant},
};

use super::*;

#[path = "internal_invariants.rs"]
mod internal_invariants;

type TestHook = std::cell::RefCell<Option<Box<dyn FnMut()>>>;

thread_local! {
    static AFTER_SNAPSHOT_HOOK: TestHook = const { std::cell::RefCell::new(None) };
    static ON_SNAPSHOT_RETRY_HOOK: TestHook = const { std::cell::RefCell::new(None) };
}

impl Node {
    fn tokens_slice(&self) -> &[TokenId] {
        self.slice_acquired()
    }
}

fn run_hook(slot: &'static thread::LocalKey<TestHook>) {
    let hook = slot.with(|cell| cell.borrow_mut().take());
    if let Some(mut f) = hook {
        f();
        slot.with(|cell| *cell.borrow_mut() = Some(f));
    }
}

fn with_hook<T>(
    slot: &'static thread::LocalKey<TestHook>,
    hook: impl FnMut() + 'static,
    f: impl FnOnce() -> T,
) -> T {
    struct Reset(&'static thread::LocalKey<TestHook>);
    impl Drop for Reset {
        fn drop(&mut self) {
            self.0.with(|cell| *cell.borrow_mut() = None);
        }
    }
    slot.with(|cell| *cell.borrow_mut() = Some(Box::new(hook)));
    let _reset = Reset(slot);
    f()
}

pub(super) fn after_snapshot_hook() {
    run_hook(&AFTER_SNAPSHOT_HOOK);
}

pub(super) fn on_snapshot_retry_hook() {
    run_hook(&ON_SNAPSHOT_RETRY_HOOK);
}

fn with_after_snapshot_hook<T>(hook: impl FnMut() + 'static, f: impl FnOnce() -> T) -> T {
    with_hook(&AFTER_SNAPSHOT_HOOK, hook, f)
}

fn with_on_snapshot_retry_hook<T>(hook: impl FnMut() + 'static, f: impl FnOnce() -> T) -> T {
    with_hook(&ON_SNAPSHOT_RETRY_HOOK, hook, f)
}

fn on_threads(tree: &TokenTree, num_threads: usize, body: impl Fn(&TokenTree, usize) + Sync) {
    let body = &body;
    thread::scope(|scope| {
        for t in 0..num_threads {
            scope.spawn(move || body(tree, t));
        }
    });
}

fn make_tokens(base: u32, pages: usize) -> Vec<TokenId> {
    (0..(pages * PAGE_SIZE)).map(|i| base + i as u32).collect()
}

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

    let tokens = make_tokens(1, 2);
    tree.insert_tokens(&tokens, "tenant1");

    let result = tree.match_prefix_with_counts(&tokens);
    assert_eq!(result.matched_token_count, 32);
    assert_eq!(result.tenant.as_ref(), "tenant1");

    let first_page = make_tokens(1, 1);
    let result = tree.match_prefix_with_counts(&first_page);
    assert_eq!(result.matched_token_count, PAGE_SIZE);
    assert_eq!(result.tenant.as_ref(), "tenant1");

    let mut extended = tokens.clone();
    extended.extend([100, 101, 102, 103, 104]);
    let result = tree.match_prefix_with_counts(&extended);
    assert_eq!(result.matched_token_count, 32);
}

#[test]
fn test_short_sequences_skipped() {
    let tree = TokenTree::new();

    tree.insert_tokens(&[1, 2, 3, 4, 5], "tenant1");

    let counts = tree.get_tenant_token_counts();
    assert!(counts.is_empty() || counts.get("tenant1").copied().unwrap_or(0) == 0);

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
    assert!(result.tenant.as_ref() == "tenant1" || result.tenant.as_ref() == "tenant2");
}

#[test]
fn test_prefix_split() {
    let tree = TokenTree::new();

    let long_tokens = make_tokens(1, 3);
    tree.insert_tokens(&long_tokens, "tenant1");

    let short_tokens = make_tokens(1, 1);
    tree.insert_tokens(&short_tokens, "tenant2");

    let result = tree.match_prefix_with_counts(&short_tokens);
    assert_eq!(result.matched_token_count, PAGE_SIZE);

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

    let new_counts = tree.get_tenant_token_counts();
    let new_count = new_counts.get("tenant1").copied().unwrap_or(0);
    assert!(new_count < *counts.get("tenant1").unwrap());
}

#[test]
fn test_concurrent_insert_match() {
    let tree = Arc::new(TokenTree::new());
    let mut handles = vec![];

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

    let result = tree.match_prefix_with_counts(&tokens);
    assert_eq!(result.matched_token_count, 2 * PAGE_SIZE);
    assert_eq!(result.input_token_count, 2 * PAGE_SIZE);

    let first_page = make_tokens(1, 1);
    let result = tree.match_prefix_with_counts(&first_page);
    assert_eq!(result.matched_token_count, PAGE_SIZE);
    assert_eq!(result.input_token_count, PAGE_SIZE);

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
    let result = tree.match_prefix_with_counts(&[1, 2, 3, 4, 5]);
    assert_eq!(result.matched_token_count, 0);
    assert_eq!(result.input_token_count, 5);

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

    on_threads(&tree, num_threads, |tree, t| {
        for i in 0..entries_per_thread {
            let base = (t * 1000000 + i * 1000) as u32;
            let tokens = make_tokens(base, 2);
            tree.insert_tokens(&tokens, &format!("tenant{t}"));
        }
    });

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

    on_threads(&tree, num_threads, |tree, t| {
        for i in 0..entries_per_thread {
            let base = (t * 1000000 + i * 1000) as u32;
            let tokens = make_tokens(base, 3);
            tree.insert_tokens(&tokens, &format!("tenant{t}"));
        }
    });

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

    let common_prefix = make_tokens(100, 1);

    on_threads(&tree, num_threads, |tree, t| {
        for i in 0..50 {
            let mut tokens = common_prefix.clone();
            let suffix = make_tokens((t * 10000 + i * 100) as u32, 1);
            tokens.extend(suffix);
            tree.insert_tokens(&tokens, &format!("tenant{t}"));
        }
    });

    let result = tree.match_prefix_with_counts(&common_prefix);
    assert_eq!(result.matched_token_count, PAGE_SIZE);
}

#[test]
fn test_mixed_concurrent_insert_match() {
    let tree = Arc::new(TokenTree::new());
    let num_threads = 4;

    for i in 0..100 {
        let base = (i * 1000) as u32;
        let tokens = make_tokens(base, 2);
        tree.insert_tokens(&tokens, &format!("initial{i}"));
    }

    let mut handles = vec![];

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

    let result = tree.match_prefix_with_counts(&tokens2);
    assert_eq!(result.matched_token_count, 2 * PAGE_SIZE);
    assert_eq!(result.tenant.as_ref(), "tenant2");
}

#[test]
fn test_advanced_eviction() {
    let tree = TokenTree::new();

    let (tokens1, tokens2, tokens3) = branching_paths();

    tree.insert_tokens(&tokens1, "tenant1");
    tree.insert_tokens(&tokens2, "tenant1");
    tree.insert_tokens(&tokens3, "tenant1");

    let tenant1_id: TenantId = Arc::from("tenant1");

    let initial_size = tree.tenant_token_size(&tenant1_id);
    tree.evict_tenant(&tenant1_id, initial_size / 2);
    let after_size = tree.tenant_token_size(&tenant1_id);

    assert!(after_size <= initial_size);
}

#[test]
fn test_concurrent_operations_with_eviction() {
    let tree = Arc::new(TokenTree::new());
    let num_threads = 4;

    for i in 0..100 {
        let base = (i * 1000) as u32;
        let tokens = make_tokens(base, 2);
        tree.insert_tokens(&tokens, &format!("tenant{}", i % 4));
    }

    let mut handles = vec![];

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

    let result = tree.match_prefix_with_counts(&tokens);
    assert_eq!(result.matched_token_count, 2 * PAGE_SIZE);
    assert!(result.tenant.as_ref() == "tenant1" || result.tenant.as_ref() == "tenant2");
}

#[test]
fn test_complex_tenant_eviction() {
    let tree = TokenTree::new();

    let (tokens1, tokens2, tokens3) = branching_paths();

    tree.insert_tokens(&tokens1, "tenant1");
    tree.insert_tokens(&tokens2, "tenant2");
    tree.insert_tokens(&tokens3, "tenant1");

    let tenant1_id: TenantId = Arc::from("tenant1");
    tree.evict_tenant(&tenant1_id, 0);

    let result = tree.match_prefix_with_counts(&tokens2);
    assert_eq!(result.matched_token_count, 2 * PAGE_SIZE);
    assert_eq!(result.tenant.as_ref(), "tenant2");
}

#[test]
fn test_empty_node_cleanup_after_eviction() {
    let tree = TokenTree::new();

    let tokens1 = make_tokens(500, 2); // Unique path
    tree.insert_tokens(&tokens1, "tenant1");

    assert!(
        !tree.root.children.is_empty(),
        "Tree should have children after insert"
    );

    let tenant1_id: TenantId = Arc::from("tenant1");
    tree.evict_tenant(&tenant1_id, 0);

    assert!(
        tree.root.children.is_empty(),
        "Empty nodes should be removed after tenant eviction"
    );

    assert_eq!(tree.tenant_token_size(&tenant1_id), 0);
}

#[test]
fn test_partial_cleanup_shared_nodes() {
    let tree = TokenTree::new();

    let tokens = make_tokens(100, 2);
    tree.insert_tokens(&tokens, "tenant1");
    tree.insert_tokens(&tokens, "tenant2");

    let tenant1_id: TenantId = Arc::from("tenant1");
    tree.evict_tenant(&tenant1_id, 0);

    assert!(
        !tree.root.children.is_empty(),
        "Shared nodes should NOT be removed when other tenants exist"
    );

    let result = tree.match_prefix_with_counts(&tokens);
    assert_eq!(result.matched_token_count, 2 * PAGE_SIZE);
    assert_eq!(result.tenant.as_ref(), "tenant2");
}

#[test]
fn test_leaf_first_eviction() {
    let tree = TokenTree::new();

    let path_abc = make_tokens(1, 3); // 3 pages
    tree.insert_tokens(&path_abc, "tenant1");

    let path_a = make_tokens(1, 1); // 1 page
    tree.insert_tokens(&path_a, "tenant1");

    let initial_count = tree.tenant_token_size(&Arc::from("tenant1"));
    assert_eq!(initial_count, 3 * PAGE_SIZE);

    let tenant1_id: TenantId = Arc::from("tenant1");
    tree.evict_tenant(&tenant1_id, 2 * PAGE_SIZE);

    let result = tree.match_prefix_with_counts(&path_abc);
    assert!(
        result.matched_token_count <= 2 * PAGE_SIZE,
        "Expected at most 2 pages matched after evicting leaf, got {}",
        result.matched_token_count / PAGE_SIZE
    );

    let result = tree.match_prefix_with_counts(&path_a);
    assert_eq!(
        result.matched_token_count, PAGE_SIZE,
        "Shared prefix A should still be cached"
    );

    tree.evict_tenant(&tenant1_id, PAGE_SIZE);

    let result = tree.match_prefix_with_counts(&path_abc);
    assert!(
        result.matched_token_count <= PAGE_SIZE,
        "Expected at most 1 page matched after evicting B"
    );

    let result = tree.match_prefix_with_counts(&path_a);
    assert_eq!(
        result.matched_token_count, PAGE_SIZE,
        "Root prefix A should survive longest"
    );
}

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
        leaf.tenant_last_access_time
            .insert(intern_tenant("tenant1"), 7);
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

    let short_tokens = make_tokens(1, 1);
    tree.insert_tokens(&short_tokens, "tenant1");

    let long_tokens = make_tokens(1, 3);
    tree.insert_tokens(&long_tokens, "tenant2");

    let result = tree.match_prefix_with_counts(&short_tokens);
    assert_eq!(result.matched_token_count, PAGE_SIZE);

    let result = tree.match_prefix_with_counts(&long_tokens);
    assert_eq!(result.matched_token_count, 3 * PAGE_SIZE);
    assert_eq!(result.tenant.as_ref(), "tenant2");
}

#[test]
fn test_prefix_match_with_counts_accuracy() {
    let tree = TokenTree::new();

    let tokens = make_tokens(1, 4);
    tree.insert_tokens(&tokens, "tenant1");

    let result = tree.match_prefix_with_counts(&tokens);
    assert_eq!(result.matched_token_count, 4 * PAGE_SIZE);
    assert_eq!(result.input_token_count, 4 * PAGE_SIZE);

    let partial = make_tokens(1, 2);
    let result = tree.match_prefix_with_counts(&partial);
    assert_eq!(result.matched_token_count, 2 * PAGE_SIZE);
    assert_eq!(result.input_token_count, 2 * PAGE_SIZE);

    let extended = make_tokens(1, 6);
    let result = tree.match_prefix_with_counts(&extended);
    assert_eq!(result.matched_token_count, 4 * PAGE_SIZE);
    assert_eq!(result.input_token_count, 6 * PAGE_SIZE);
}

#[test]
fn test_multiple_splits_same_path() {
    let tree = TokenTree::new();

    let tokens4 = make_tokens(1, 4);
    tree.insert_tokens(&tokens4, "tenant1");

    let tokens3 = make_tokens(1, 3);
    tree.insert_tokens(&tokens3, "tenant2");

    let tokens2 = make_tokens(1, 2);
    tree.insert_tokens(&tokens2, "tenant3");

    let tokens1 = make_tokens(1, 1);
    tree.insert_tokens(&tokens1, "tenant4");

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
            for i in 0..20 {
                let base = (t * 10000000 + cycle * 100000 + i * 1000) as u32;
                let tokens = make_tokens(base, 2);
                tree.insert_tokens(&tokens, &format!("tenant{t}"));
            }
            tree.evict_tenant(&tenant_id, 10);
        }
    });
}

#[test]
fn test_eviction_empty_tree() {
    let tree = TokenTree::new();
    let tenant_id: TenantId = Arc::from("nonexistent");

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

    let size = tree.tenant_token_size(&tenant_id);
    assert!(size < 4 * PAGE_SIZE);
}

#[test]
fn test_eviction_single_tenant_all_entries() {
    let tree = TokenTree::new();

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

    let result1 = tree.match_prefix_with_counts(&tokens);
    let first_tenant = result1.tenant.clone();

    let result2 = tree.match_prefix_with_counts(&tokens);
    assert_eq!(result2.tenant, first_tenant);
}

#[test]
fn test_stale_cache_after_tenant_removal() {
    let tree = TokenTree::new();

    let tokens = make_tokens(1, 2);
    tree.insert_tokens(&tokens, "tenant1");
    tree.insert_tokens(&tokens, "tenant2");

    let _ = tree.match_prefix_with_counts(&tokens);

    let tenant1_id: TenantId = Arc::from("tenant1");
    tree.evict_tenant(&tenant1_id, 0);

    let result = tree.match_prefix_with_counts(&tokens);
    assert_eq!(result.matched_token_count, 2 * PAGE_SIZE);
}

#[test]
fn test_token_count_consistency_after_operations() {
    let tree = TokenTree::new();

    let tokens1 = make_tokens(1, 3);
    let tokens2 = make_tokens(1, 5);
    tree.insert_tokens(&tokens1, "tenant1");
    tree.insert_tokens(&tokens2, "tenant1");

    let tenant1_id: TenantId = Arc::from("tenant1");
    let count1 = tree.tenant_token_size(&tenant1_id);
    assert!(count1 >= PAGE_SIZE);

    tree.evict_tenant(&tenant1_id, count1 / 2);
    let count2 = tree.tenant_token_size(&tenant1_id);
    assert!(count2 <= count1);

    let tokens3 = make_tokens(2000, 2);
    tree.insert_tokens(&tokens3, "tenant1");
    let count3 = tree.tenant_token_size(&tenant1_id);
    assert!(count3 >= count2);
}

#[test]
fn test_tree_structure_integrity_after_stress() {
    let tree = TokenTree::new();
    let num_threads = 8;

    on_threads(&tree, num_threads, |tree, t| {
        for i in 0..200 {
            let base = (t * 10000000 + i * 1000) as u32;
            let tokens = make_tokens(base, 2);
            tree.insert_tokens(&tokens, &format!("tenant{t}"));
        }
    });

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

    let long_seq = make_tokens(1, 64);
    tree.insert_tokens(&long_seq, "tenant1");

    let result = tree.match_prefix_with_counts(&long_seq);
    assert_eq!(result.matched_token_count, 64 * PAGE_SIZE);
    assert_eq!(result.tenant.as_ref(), "tenant1");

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

    let counts = tree.get_tenant_token_counts();
    assert!(!counts.is_empty()); // At least some tenants tracked
}

#[test]
fn test_token_id_edge_values() {
    let tree = TokenTree::new();

    let mut zeros_page: Vec<TokenId> = (0..PAGE_SIZE as u32).collect();
    zeros_page[0] = 0;
    tree.insert_tokens(&zeros_page, "tenant1");

    let mut max_page: Vec<TokenId> = (0..PAGE_SIZE as u32).collect();
    max_page[0] = u32::MAX;
    tree.insert_tokens(&max_page, "tenant2");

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

    let result = tree.match_prefix_with_counts(&one_page);
    assert!((result.hit_ratio() - 1.0).abs() < 0.001);

    let two_pages = make_tokens(1, 2);
    let result = tree.match_prefix_with_counts(&two_pages);
    assert!((result.hit_ratio() - 0.5).abs() < 0.001);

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

fn three_inserted_pages(tree: &TokenTree) -> [Vec<TokenId>; 3] {
    let pages = [make_tokens(1, 1), make_tokens(100, 1), make_tokens(200, 1)];
    for tokens in &pages {
        tree.insert_tokens(tokens, "tenant1");
    }
    pages
}

#[test]
fn test_eviction_policy_lru() {
    let tree = TokenTree::with_policy(EvictionPolicy::Lru);

    let [tokens1, tokens2, tokens3] = three_inserted_pages(&tree);

    let _ = tree.match_prefix_with_counts(&tokens2);

    tree.evict_tenant(&Arc::from("tenant1"), 2 * PAGE_SIZE);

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
    let tree = TokenTree::with_policy(EvictionPolicy::Mru);

    let [tokens1, _, tokens3] = three_inserted_pages(&tree);

    tree.evict_tenant(&Arc::from("tenant1"), 2 * PAGE_SIZE);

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
    let tree = TokenTree::with_policy(EvictionPolicy::Fifo);

    let [tokens1, _, _] = three_inserted_pages(&tree);

    for _ in 0..10 {
        let _ = tree.match_prefix_with_counts(&tokens1);
    }

    tree.evict_tenant(&Arc::from("tenant1"), 2 * PAGE_SIZE);

    let result = tree.match_prefix_with_counts(&tokens1);
    assert_eq!(
        result.matched_token_count, 0,
        "tokens1 should be evicted (oldest creation)"
    );
}

#[test]
fn test_eviction_policy_filo() {
    let tree = TokenTree::with_policy(EvictionPolicy::Filo);

    let [tokens1, _, tokens3] = three_inserted_pages(&tree);

    tree.evict_tenant(&Arc::from("tenant1"), 2 * PAGE_SIZE);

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
    let tree = TokenTree::with_policy(EvictionPolicy::Lfu);

    let [tokens1, tokens2, tokens3] = three_inserted_pages(&tree);

    for _ in 0..20 {
        let _ = tree.match_prefix_with_counts(&tokens1);
    }

    for _ in 0..5 {
        let _ = tree.match_prefix_with_counts(&tokens3);
    }

    tree.evict_tenant(&Arc::from("tenant1"), 2 * PAGE_SIZE);

    let result = tree.match_prefix_with_counts(&tokens2);
    assert_eq!(
        result.matched_token_count, 0,
        "tokens2 should be evicted (lowest hit count)"
    );

    let result = tree.match_prefix_with_counts(&tokens1);
    assert_eq!(
        result.matched_token_count, PAGE_SIZE,
        "tokens1 should remain (high hit count)"
    );
}

#[test]
fn test_eviction_policy_enum_default() {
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
    let tree = TokenTree::with_config(PAGE_SIZE, EvictionPolicy::Lfu);
    assert_eq!(tree.page_size(), PAGE_SIZE);
    assert_eq!(tree.eviction_policy(), EvictionPolicy::Lfu);

    let tree_default = TokenTree::new();
    assert_eq!(tree_default.page_size(), 16);
    assert_eq!(tree_default.eviction_policy(), EvictionPolicy::Lru);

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
    let tree = TokenTree::new();
    let prefix: Vec<TokenId> = (0..16).collect();
    let mut a: Vec<TokenId> = prefix.clone();
    a.extend(0..16); // child page = [0..16]
    let mut b: Vec<TokenId> = prefix.clone();
    b.extend(100..116); // child page = [100..116]
    tree.insert_tokens(&a, "wa");
    tree.insert_tokens(&b, "wb");

    let paths: Vec<Vec<TokenId>> = tree.iter_entries().map(|(p, _)| p).collect();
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

    let prefix_key = page_key_of(&prefix, PAGE_SIZE);
    let right_key = page_key_of(&suffixes[1], PAGE_SIZE);
    let prefix_node = Arc::clone(tree.root.children.get(&prefix_key).unwrap().value());
    let replacement = Arc::new(Node::new(&suffixes[1]));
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
        assert_eq!(
            r_pair.tenant.as_ref(),
            r_fused.tenant.as_ref(),
            "matched tenant mismatch"
        );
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
    assert_fused_matches_pair(&[(vec![1, 2, 3], "w1")]);
}

#[test]
fn test_match_and_insert_with_select_and_skip() {
    let tokens = make_tokens(1, 3);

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

#[test]
fn test_concurrent_match_and_insert_count_and_route_integrity() {
    const N_PREFIXES: usize = 8;
    const N_THREADS: usize = 8;
    const ITERS: usize = 3000;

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
                        let tn = tenants[j].as_str();
                        tree.match_and_insert_with(&prefixes[j], |_| Some(tn));
                    } else {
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

    for t in 0..8u32 {
        let tokens = make_tokens(t * 100_000 + 1, 2);
        tree.insert_tokens(&tokens, &format!("tenant{t}"));
    }
    assert_eq!(tree.total_token_size(), 8 * 2 * PAGE_SIZE);

    let max_size = 4 * 2 * PAGE_SIZE;
    tree.evict_tenant_by_size(max_size);

    assert!(tree.total_token_size() <= max_size);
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
            let mut witnesses = HashMap::with_hasher(FxBuildHasher);
            let mut pins = Vec::new();
            tree.collect_all_tenant_leaves(&tree.root, &mut leaves, &mut witnesses, &mut pins);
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

    for t in 0..6u32 {
        let tokens = make_tokens(t * 100_000 + 1, 3);
        tree.insert_tokens(&tokens, &format!("tenant{t}"));
    }
    tree.insert_tokens(&make_tokens(1, 3), "tenant0");
    tree.match_and_insert(&make_tokens(600_001, 2), "tenant1");
    tree.match_and_insert_with(&make_tokens(700_001, 2), |_| Some("tenant2"));
    tree.match_and_insert_with(&make_tokens(800_001, 2), |_| None);
    assert_consistent(&tree);

    tree.evict_tenant(&Arc::from("tenant0"), PAGE_SIZE);
    assert_consistent(&tree);

    let total = tree.total_token_size();
    tree.evict_tenant_by_size(total / 2);
    assert_consistent(&tree);
    assert!(tree.total_token_size() <= total / 2);

    tree.remove_tenant_all(&Arc::from("tenant2"));
    assert_consistent(&tree);

    tree.evict_tenant_by_size(usize::MAX);
    assert_consistent(&tree);
    tree.clear();
    assert_consistent(&tree);
    assert_eq!(tree.total_token_size(), 0);
}

#[test]
fn test_remove_tenant_all_purges_tenant_and_keeps_others() {
    let tree = TokenTree::new();

    let mut tokens1 = make_tokens(1, 1);
    tokens1.extend(make_tokens(100, 1));
    let mut tokens2 = make_tokens(1, 1);
    tokens2.extend(make_tokens(200, 1));
    tree.insert_tokens(&tokens1, "tenant1");
    tree.insert_tokens(&tokens2, "tenant2");

    tree.remove_tenant_all(&Arc::from("tenant1"));

    assert!(!tree.get_tenant_token_counts().contains_key("tenant1"));
    assert!(!tree.root.tenant_last_access_time.contains_key("tenant1"));

    let r = tree.match_prefix_with_counts(&tokens1);
    assert_eq!(r.matched_token_count, PAGE_SIZE);
    assert_eq!(r.tenant.as_ref(), "tenant2");

    assert_eq!(tree.root.children.len(), 1);
    let shared = Arc::clone(tree.root.children.iter().next().unwrap().value());
    assert_eq!(shared.children.len(), 1);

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

    stale.tenant_last_access_time.clear();
    tree.root.children.remove(&page_key);

    tree.insert_tokens(&tokens, "survivor");
    let replacement = tree
        .root
        .children
        .get(&page_key)
        .map(|entry| Arc::clone(entry.value()))
        .expect("replacement child");
    assert!(!Arc::ptr_eq(&stale, &replacement));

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
    tree.insert_tokens(&make_tokens(500, 1), "tenant1");
    tree.insert_tokens(&make_tokens(500, 3), "tenant1");
    assert!(!tree.root.children.is_empty());

    tree.remove_tenant_all(&Arc::from("tenant1"));

    assert!(tree.root.children.is_empty());
    assert!(!tree.get_tenant_token_counts().contains_key("tenant1"));
    let r = tree.match_prefix_with_counts(&make_tokens(500, 3));
    assert_eq!(r.matched_token_count, 0);
}

fn roundtrip_at_page_size(page: usize) {
    let tree = TokenTree::with_config(page, EvictionPolicy::default());
    let seq: Vec<TokenId> = (0..(3 * page) as u32).collect();

    tree.insert_tokens(&seq[..page - 1], "w1");
    assert_eq!(tree.match_prefix_with_counts(&seq).matched_token_count, 0);

    tree.insert_tokens(&seq, "w1");
    let full = tree.match_prefix_with_counts(&seq);
    assert_eq!(full.matched_token_count, 3 * page);
    assert_eq!(full.tenant.as_ref(), "w1");
    assert_eq!(
        tree.match_prefix_with_counts(&seq[..2 * page])
            .matched_token_count,
        2 * page
    );

    let mut fork: Vec<TokenId> = seq[..page].to_vec();
    fork.extend((0..(2 * page) as u32).map(|i| 900_000 + i));
    tree.insert_tokens(&fork, "w2");
    let forked = tree.match_prefix_with_counts(&fork);
    assert_eq!(forked.matched_token_count, 3 * page);
    assert_eq!(forked.tenant.as_ref(), "w2");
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
    assert_eq!(fine.match_prefix_with_counts(&seq).matched_token_count, 592);
}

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

#[test]
fn partial_page_tails_match_the_whole_pages_before_them() {
    let tree = TokenTree::new();
    let seq: Vec<TokenId> = (0..(2 * PAGE_SIZE + 5) as u32).collect();
    tree.insert_tokens(&seq, "w1");
    assert_eq!(
        tree.match_prefix_with_counts(&seq).matched_token_count,
        2 * PAGE_SIZE
    );

    let mut fork = seq.clone();
    fork[PAGE_SIZE + 5] = 9_999;
    assert_eq!(
        tree.match_prefix_with_counts(&fork).matched_token_count,
        PAGE_SIZE
    );

    let mut longer = seq.clone();
    longer.extend(1_000..1_040);
    assert_eq!(
        tree.match_prefix_with_counts(&longer).matched_token_count,
        2 * PAGE_SIZE
    );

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

fn path_nodes(tree: &TokenTree, tokens: &[TokenId]) -> Vec<NodeRef> {
    let mut nodes = Vec::new();
    let mut current = Arc::clone(&tree.root);
    let mut remaining = &tokens[..align_to_page(tokens.len(), tree.page_size)];
    while remaining.len() >= tree.page_size {
        let key = page_key_of(remaining, tree.page_size);
        let child = Arc::clone(current.children.get(&key).expect("edge").value());
        let len = child.token_len();
        assert!(len > 0);
        remaining = &remaining[len..];
        nodes.push(Arc::clone(&child));
        current = child;
    }
    nodes
}

fn reachable_tokens(tree: &TokenTree, tenant: &str) -> usize {
    fn walk(node: &NodeRef, tenant: &str) -> usize {
        node.children
            .iter()
            .map(|child| {
                let child = child.value();
                let owned = if child.tenant_last_access_time.contains_key(tenant) {
                    child.token_len()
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

#[test]
fn test_match_and_insert_with_reattaches_after_eviction_during_select() {
    let tokens = make_tokens(1, 3);
    let tree = TokenTree::new();
    tree.insert_tokens(&tokens, "w1");
    tree.insert_tokens(&tokens, "w2");
    assert_eq!(path_nodes(&tree, &tokens).len(), 1);

    let mut evicted: Option<&'static str> = None;
    let result = tree.match_and_insert_with(&tokens, |matched| {
        assert_eq!(matched.matched_token_count, tokens.len());
        let stamped: &'static str = match matched.tenant.as_ref() {
            "w1" => "w1",
            "w2" => "w2",
            other => panic!("unexpected tenant {other}"),
        };
        evicted = Some(stamped);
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

#[test]
fn test_match_and_insert_with_detached_path_node_keeps_count_reachable() {
    let tree = TokenTree::new();
    let prefix = make_tokens(1, 2);
    let w1 = intern_tenant("w1");
    tree.insert_tokens(&prefix, "w1"); // one 2-page node; w1 is its only tenant
    assert_eq!(path_nodes(&tree, &prefix).len(), 1);

    let mut tokens = prefix.clone();
    tokens.extend(make_tokens(9_001, 1));

    let result = tree.match_and_insert_with(&tokens, |matched| {
        assert_eq!(matched.matched_token_count, prefix.len());
        assert_eq!(matched.tenant.as_ref(), "w1");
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

#[test]
fn test_touch_any_tenant_reports_only_a_stamped_tenant() {
    let node = Node::new(make_tokens(1, 1));
    let (w1, w2) = (intern_tenant("w1"), intern_tenant("w2"));
    node.touch_tenant(&w1, 1, false);
    node.touch_tenant(&w2, 2, false);

    *node.last_tenant.write() = Some(w1.clone());
    let picked = node.touch_any_tenant(10, false).expect("owned node");
    assert!(Arc::ptr_eq(&picked, &w1));
    assert_eq!(*node.tenant_last_access_time.get("w1").expect("w1"), 10);
    assert_eq!(*node.tenant_last_access_time.get("w2").expect("w2"), 2);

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

    node.tenant_last_access_time.remove(other.as_ref());
    assert!(node.touch_any_tenant(42, false).is_none());
    assert!(node.tenant_last_access_time.is_empty());
}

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

    node.tenant_last_access_time.remove("w2");
    assert!(node.touch_any_tenant(4, false).is_none());
    assert!(node.get_any_tenant().is_none());
    assert!(node.tenant_last_access_time.is_empty());
}

#[test]
fn a_tenant_maps_key_is_one_word() {
    assert_eq!(size_of_val(&intern_tenant("w1")), size_of::<usize>());
}

#[test]
fn a_tenant_maps_key_owns_no_count() {
    fn needs_drop_of<T>(_: &T) -> bool {
        std::mem::needs_drop::<T>()
    }
    assert!(!needs_drop_of(&intern_tenant("w1")));
}

fn hashed_nodes(tree: &TokenTree) -> Vec<(Vec<TokenId>, NodeRef)> {
    fn walk(node: &NodeRef, path: &mut Vec<TokenId>, out: &mut Vec<(Vec<TokenId>, NodeRef)>) {
        for child in &node.children {
            let child = child.value();
            let edge = child.token_span();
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
    // The repair's stale read is simulated by calling the claim directly after the request's
    // record.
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

    let other = crate::hash_token_path(&make_tokens(5_000, 2));
    tree.claim_unless_named(&node, other);
    assert_eq!(tree.hashed_paths(), 1);
    assert!(!tree.insert_tenant_by_hash(other, "t3"));
    assert!(tree.insert_tenant_by_hash(hash, "t3"));
    assert_hashes_name_live_nodes(&tree);
}

#[test]
fn an_eviction_pass_drops_an_entry_whose_node_is_gone() {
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

    let standing: usize = tree.iter_entries().map(|(prompt, _)| prompt.len()).sum();
    let counted = tree.tenant_token_size(&purged);
    assert!(
        counted >= standing,
        "{standing} tokens stand in the tree, {counted} are counted"
    );
}

#[test]
fn a_removal_beside_a_split_leaves_no_count_without_a_node() {
    let tree = TokenTree::new();
    let (purged, prompt) = (tenant("tenant1"), make_tokens(1, 2));
    tree.insert_tokens(&prompt, "tenant1");
    let node = Arc::clone(tree.root.children.iter().next().unwrap().value());
    let entered = AtomicBool::new(false);
    let until = Instant::now() + Duration::from_secs(5);

    let key = page_key_of(&prompt, PAGE_SIZE);
    thread::scope(|scope| {
        let held = node.write_lock.lock();
        scope.spawn(|| tree.insert_tokens(&prompt[..PAGE_SIZE], "tenant2"));
        while !matches!(
            tree.root.children.try_get(&key),
            dashmap::try_result::TryResult::Locked
        ) {
            assert!(Instant::now() < until, "the split never asked to write");
            thread::yield_now();
        }
        scope.spawn(|| {
            entered.store(true, Ordering::Relaxed);
            let _ = tree.remove_tenant_and_cleanup(&node, &purged);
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

    assert_eq!(node.token_len(), PAGE_SIZE);
    tree.remove_tenant_all(&purged);
    assert!(
        !tree.get_tenant_token_counts().contains_key("tenant1"),
        "{} tokens are counted for a tenant no node names",
        tree.tenant_token_size(&purged)
    );
}

#[test]
fn a_purge_beside_splits_by_another_tenant_leaves_the_purged_nothing_counted() {
    const GROUPS: u32 = 2_000;
    const FAN: u32 = 10;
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

    tree.remove_tenant_all(&intern_tenant("http://w1:8000"));
    assert!(tree.entry_by_hash(hash).is_none());
    assert!(tree.path_of(&node).is_none());

    let next_tokens = make_tokens(200, 1);
    tree.insert_tokens_with_hash(&next_tokens, "http://w3:8000", 77);
    assert!(tree.entry_by_hash(77).is_some());
    tree.clear();
    assert!(tree.entry_by_hash(77).is_none());
}

#[test]
fn match_and_insert_replay_refreshes_co_owner_timestamp() {
    let tree = TokenTree::new();
    let tokens = make_tokens(1, 2);
    tree.insert_tokens(&tokens, "w1");
    tree.insert_tokens(&tokens, "w2");

    let node = Arc::clone(tree.root.children.iter().next().unwrap().value());
    let w1 = intern_tenant("w1");
    let w2 = intern_tenant("w2");
    *node.last_tenant.write() = Some(w1.clone());
    node.tenant_last_access_time.insert(w1.clone(), 1);
    node.tenant_last_access_time.insert(w2.clone(), 1);

    let matched = tree.match_and_insert_with(&tokens, |_| Some("w2"));
    assert_eq!(matched.tenant.as_ref(), "w1");
    let ts_w1 = *node.tenant_last_access_time.get(&w1).unwrap();
    let ts_w2 = *node.tenant_last_access_time.get(&w2).unwrap();
    assert!(ts_w1 > 1);
    assert_eq!(
        ts_w2, ts_w1,
        "replay must refresh a co-owning tenant that match did not stamp"
    );
    assert_eq!(tree.tenant_token_size(&tenant("w2")), tokens.len());

    *node.last_tenant.write() = Some(w1.clone());
    node.tenant_last_access_time.insert(w1.clone(), 1);
    node.tenant_last_access_time.insert(w2.clone(), 1);
    let same = tree.match_and_insert_with(&tokens, |_| Some("w1"));
    assert_eq!(same.tenant.as_ref(), "w1");
    assert!(*node.tenant_last_access_time.get(&w1).unwrap() > 1);
    assert_eq!(*node.tenant_last_access_time.get(&w2).unwrap(), 1);
}

#[test]
fn root_bitset_handles_overflow_removal_eviction_and_clear() {
    let tree = TokenTree::new();
    let names: Vec<String> = (0..70)
        .map(|i| format!("http://tok-root-bitset-{i}:8000"))
        .collect();
    let mut overflow_idx = None;
    for (i, name) in names.iter().enumerate() {
        let tokens = make_tokens((i as u32 + 1) * 100, 1);
        tree.insert_tokens(&tokens, name);
        let key = intern_tenant(name);
        assert!(tree.root_tenants.contains(key.slot()));
        if key.slot() >= 64 {
            overflow_idx = Some(i);
        }
    }
    let idx = overflow_idx.expect("at least one tenant with slot >= 64");
    let target_name = &names[idx];
    let target_key = intern_tenant(target_name);
    let target_id: TenantId = target_key.clone().into();
    let tokens = make_tokens((idx as u32 + 1) * 100, 1);

    tree.remove_tenant_all(&target_id);
    assert!(!tree.root_tenants.contains(target_key.slot()));
    assert!(!tree.root.tenant_last_access_time.contains_key(&target_key));
    assert!(!tree.tenant_token_count.contains_key(&target_key));

    tree.match_and_insert(&tokens, target_name);
    assert!(tree.root_tenants.contains(target_key.slot()));
    assert!(tree.root.tenant_last_access_time.contains_key(&target_key));
    assert!(tree.tenant_token_count.contains_key(&target_key));

    let newer_tokens = make_tokens(99_000, 1);
    tree.insert_tokens(&newer_tokens, "http://tok-root-bitset-newer:8000");
    tree.evict_tenant_by_size(0);
    assert!(!tree.root.tenant_last_access_time.contains_key(&target_key));
    assert!(!tree.root_tenants.contains(target_key.slot()));

    tree.match_and_insert(&tokens, target_name);
    assert!(tree.root_tenants.contains(target_key.slot()));
    assert!(tree.root.tenant_last_access_time.contains_key(&target_key));

    tree.drop_count_at_zero(&target_id);
    assert!(tree.root_tenants.contains(target_key.slot()));
    assert!(tree.tenant_token_count.contains_key(&target_key));

    tree.evict_tenant(&target_id, 0);
    tree.drop_count_at_zero(&target_id);
    assert!(!tree.root_tenants.contains(target_key.slot()));
    assert!(!tree.tenant_token_count.contains_key(&target_key));

    tree.insert_tokens(&tokens, target_name);
    assert!(tree.root_tenants.contains(target_key.slot()));
    tree.clear();
    assert!(!tree.root_tenants.contains(target_key.slot()));
    tree.insert_tokens(&tokens, target_name);
    assert!(tree.root_tenants.contains(target_key.slot()));
    assert!(tree.root.tenant_last_access_time.contains_key(&target_key));
    assert!(tree.tenant_token_count.contains_key(&target_key));
}

#[test]
fn node_parent_is_and_stale_parent_ptr_retries_probe() {
    let make_split_case = |fused: bool| {
        let tree = TokenTree::new();
        let mut full = make_tokens(1, 1);
        let suffix = make_tokens(500, 1);
        full.extend_from_slice(&suffix);
        tree.insert_tokens(&full, "stale-w");

        let p1_key = page_key_of(&full[..PAGE_SIZE], PAGE_SIZE);
        let p2_key = page_key_of(&suffix, PAGE_SIZE);
        let child = Arc::clone(tree.root.children.get(&p1_key).unwrap().value());
        assert!(node_parent_is(&child, &tree.root));
        assert!(!node_parent_is(&child, &child));

        let intermediate = Arc::new(Node::new(&full[..PAGE_SIZE]));
        intermediate.set_parent(&tree.root, p1_key);
        let stale_key = intern_tenant("stale-w");
        intermediate
            .tenant_last_access_time
            .insert(stale_key.clone(), 1);
        *intermediate.last_tenant.write() = Some(stale_key);

        let result = thread::scope(|scope| {
            let _write_guard = child.write_lock.lock();
            child.version.fetch_add(1, Ordering::Relaxed);
            fence(Ordering::Release);
            let full_ref = &full;
            let reader = scope.spawn(|| {
                if fused {
                    tree.match_and_insert_with(full_ref, |_| Some("stale-w"))
                } else {
                    tree.match_prefix_with_counts(full_ref)
                }
            });
            while Arc::strong_count(&child) < 3 {
                thread::yield_now();
            }
            intermediate.children.insert(p2_key, Arc::clone(&child));
            child.base.store(PAGE_SIZE as u32, Ordering::Release);
            child.set_parent(&intermediate, p2_key);
            child.version.fetch_add(1, Ordering::Release);
            tree.root.children.insert(p1_key, Arc::clone(&intermediate));
            drop(_write_guard);
            reader.join().unwrap()
        });
        assert_eq!(result.matched_token_count, full.len());
        assert_eq!(result.tenant.as_ref(), "stale-w");
        assert!(node_parent_is(&intermediate, &tree.root));
        assert!(node_parent_is(&child, &intermediate));
        assert!(!node_parent_is(&child, &tree.root));
    };

    make_split_case(false);
    make_split_case(true);
}

fn root_child_for(tree: &TokenTree, tokens: &[TokenId]) -> (TokenPageKey, NodeRef) {
    let key = page_key_of(tokens, PAGE_SIZE);
    let node = Arc::clone(
        tree.root
            .children
            .get(&key)
            .expect("inserted root child")
            .value(),
    );
    (key, node)
}

fn wait_until_detached(tree: &TokenTree, key: TokenPageKey, done: &AtomicBool) -> bool {
    let deadline = Instant::now() + Duration::from_secs(60);
    while !done.load(Ordering::Acquire) && Instant::now() < deadline {
        if !tree.root.children.contains_key(&key) {
            return true;
        }
        thread::yield_now();
    }
    !tree.root.children.contains_key(&key)
}

#[test]
fn evict_by_size_converges_after_concurrent_cold_inserts_mid_pass() {
    let tree = TokenTree::new();
    let initial: Vec<Vec<TokenId>> = (0..4u32).map(|i| make_tokens(1_000 + i * 100, 1)).collect();
    for tokens in &initial {
        tree.insert_tokens(tokens, "t0");
    }
    let (first_key, _) = root_child_for(&tree, &initial[0]);
    let (_, second_node) = root_child_for(&tree, &initial[1]);
    let max_size = 2 * PAGE_SIZE;
    let done = AtomicBool::new(false);

    let wave: Vec<Vec<TokenId>> = (0..10u32)
        .map(|i| make_tokens(10_000 + i * 100, 1))
        .collect();

    thread::scope(|scope| {
        let guard = second_node.write_lock.lock();
        let evictor = scope.spawn(|| {
            tree.evict_tenant_by_size(max_size);
            done.store(true, Ordering::Release);
        });
        assert!(
            wait_until_detached(&tree, first_key, &done),
            "evictor never evicted the oldest leaf"
        );
        for tokens in &wave {
            tree.insert_tokens(tokens, "t1");
        }
        drop(guard);
        evictor.join().unwrap();
    });

    assert!(
        tree.total_token_size() <= max_size,
        "total {} still exceeds max_size {max_size} after mid-pass cold inserts",
        tree.total_token_size()
    );
    let sum: usize = tree.get_tenant_token_counts().values().sum();
    assert_eq!(tree.total_token_size(), sum);
    assert_eq!(tree.tenant_token_size(&tenant("t0")), 0);
    for tokens in &wave[..8] {
        assert_eq!(tree.match_prefix_with_counts(tokens).matched_token_count, 0);
    }
    for tokens in &wave[8..] {
        assert_eq!(
            tree.match_prefix_with_counts(tokens).matched_token_count,
            PAGE_SIZE
        );
    }
}

#[test]
fn evict_by_size_converges_after_concurrent_leaf_extensions_mid_pass() {
    let tree = TokenTree::new();
    let initial: Vec<Vec<TokenId>> = (0..4u32).map(|i| make_tokens(2_000 + i * 100, 1)).collect();
    for tokens in &initial {
        tree.insert_tokens(tokens, "t0");
    }
    let (first_key, _) = root_child_for(&tree, &initial[0]);
    let (_, second_node) = root_child_for(&tree, &initial[1]);
    let max_size = PAGE_SIZE;
    let done = AtomicBool::new(false);

    thread::scope(|scope| {
        let guard = second_node.write_lock.lock();
        let evictor = scope.spawn(|| {
            tree.evict_tenant_by_size(max_size);
            done.store(true, Ordering::Release);
        });
        assert!(
            wait_until_detached(&tree, first_key, &done),
            "evictor never evicted the oldest leaf"
        );
        for (i, base) in initial[2..].iter().enumerate() {
            let mut extended = base.clone();
            extended.extend(make_tokens(50_000 + i as u32 * 100, 1));
            tree.insert_tokens(&extended, "t0");
        }
        drop(guard);
        evictor.join().unwrap();
    });

    assert!(
        tree.total_token_size() <= max_size,
        "total {} still exceeds max_size {max_size} after mid-pass leaf extensions",
        tree.total_token_size()
    );
    let sum: usize = tree.get_tenant_token_counts().values().sum();
    assert_eq!(tree.total_token_size(), sum);
}

#[test]
fn evict_by_size_promotes_shared_parent_when_sibling_tenant_remains() {
    let tree = TokenTree::new();
    let mut px1 = make_tokens(1, 1);
    px1.extend(make_tokens(100, 1));
    let mut px2 = make_tokens(1, 1);
    px2.extend(make_tokens(150, 1));
    let mut py = make_tokens(1, 1);
    py.extend(make_tokens(200, 1));
    let q = make_tokens(300, 1);

    tree.insert_tokens(&px2, "t1");
    tree.insert_tokens(&px1, "t1");
    tree.insert_tokens(&px1, "t2");
    tree.insert_tokens(&py, "t3");
    tree.insert_tokens(&q, "t4");
    assert_eq!(tree.total_token_size(), 8 * PAGE_SIZE);

    tree.evict_tenant_by_size(5 * PAGE_SIZE);
    assert_eq!(tree.total_token_size(), 5 * PAGE_SIZE);
    assert_eq!(
        tree.tenant_token_size(&tenant("t1")),
        0,
        "t1's shared parent should be promoted after both of its children evict"
    );
    assert_eq!(tree.tenant_token_size(&tenant("t2")), 2 * PAGE_SIZE);
    assert_eq!(tree.tenant_token_size(&tenant("t3")), 2 * PAGE_SIZE);
    assert_eq!(tree.tenant_token_size(&tenant("t4")), PAGE_SIZE);

    tree.evict_tenant_by_size(0);
    assert_eq!(tree.total_token_size(), 0);
    assert!(tree.root.children.is_empty());
}

#[test]
fn evict_by_size_converges_across_multiple_concurrent_insert_waves() {
    let tree = TokenTree::new();
    let wave0: Vec<Vec<TokenId>> = (0..4u32).map(|i| make_tokens(3_000 + i * 100, 1)).collect();
    let wave1: Vec<Vec<TokenId>> = (0..6u32)
        .map(|i| make_tokens(20_000 + i * 100, 1))
        .collect();
    let wave2: Vec<Vec<TokenId>> = (0..6u32)
        .map(|i| make_tokens(30_000 + i * 100, 1))
        .collect();
    for tokens in &wave0 {
        tree.insert_tokens(tokens, "t0");
    }
    let (w0_first_key, _) = root_child_for(&tree, &wave0[0]);
    let (_, w0_second_node) = root_child_for(&tree, &wave0[1]);
    let max_size = 2 * PAGE_SIZE;
    let done = AtomicBool::new(false);

    thread::scope(|scope| {
        let w0_guard = w0_second_node.write_lock.lock();
        let evictor = scope.spawn(|| {
            tree.evict_tenant_by_size(max_size);
            done.store(true, Ordering::Release);
        });
        assert!(wait_until_detached(&tree, w0_first_key, &done));
        for tokens in &wave1 {
            tree.insert_tokens(tokens, "t1");
        }
        let (w1_first_key, _) = root_child_for(&tree, &wave1[0]);
        let (_, w1_second_node) = root_child_for(&tree, &wave1[1]);
        let w1_guard = w1_second_node.write_lock.lock();
        drop(w0_guard);

        let reached_wave1 = wait_until_detached(&tree, w1_first_key, &done);
        if reached_wave1 {
            for tokens in &wave2 {
                tree.insert_tokens(tokens, "t2");
            }
        }
        drop(w1_guard);
        evictor.join().unwrap();
        assert!(
            reached_wave1,
            "evictor exited after wave 0 without re-scanning wave 1"
        );
    });

    assert!(
        tree.total_token_size() <= max_size,
        "total {} still exceeds max_size {max_size} after two concurrent insert waves",
        tree.total_token_size()
    );
    let sum: usize = tree.get_tenant_token_counts().values().sum();
    assert_eq!(tree.total_token_size(), sum);
}

#[test]
fn evict_by_size_terminates_and_keeps_consistent_counts_under_concurrent_inserts() {
    let tree = TokenTree::new();
    let max_size = 32 * PAGE_SIZE;

    thread::scope(|scope| {
        let mut writers = Vec::new();
        let tree_ref = &tree;
        for writer_id in 0..4u32 {
            writers.push(scope.spawn(move || {
                for seq in 0..500u32 {
                    let base = (writer_id + 1) * 10_000_000 + seq * 200;
                    let tokens = make_tokens(base, 4);
                    let tenant_name = format!("worker-{}", (writer_id * 16 + seq % 16));
                    tree_ref.insert_tokens(&tokens, &tenant_name);
                    if seq % 8 == 0 {
                        thread::yield_now();
                    }
                }
            }));
        }
        let mut sweeps = 0usize;
        while writers.iter().any(|handle| !handle.is_finished()) {
            if tree.total_token_size() > max_size {
                tree.evict_tenant_by_size(if sweeps == 2 { 0 } else { max_size });
                sweeps += 1;
            } else {
                thread::yield_now();
            }
        }
        for handle in writers {
            handle.join().unwrap();
        }
    });

    let sum_before: usize = tree.get_tenant_token_counts().values().sum();
    assert_eq!(tree.total_token_size(), sum_before);

    tree.evict_tenant_by_size(max_size);
    assert!(tree.total_token_size() <= max_size);
    let sum_after: usize = tree.get_tenant_token_counts().values().sum();
    assert_eq!(tree.total_token_size(), sum_after);
}

#[test]
fn evict_by_size_zero_count_cleanup_restores_root_on_delayed_credit() {
    let tree = TokenTree::new();
    let leaf1 = make_tokens(1_000, 1);
    let leaf2 = make_tokens(2_000, 1);
    tree.insert_tokens(&leaf1, "t0");

    let t0 = intern_tenant("t0");
    ensure_root_rows(
        &tree.root_tenants,
        &tree.root.tenant_last_access_time,
        &tree.tenant_token_count,
        &t0,
    );
    let (added, _) = TokenTree::insert_from(
        ExtendGuard::unlocked(Arc::clone(&tree.root)),
        &leaf2,
        t0.clone(),
        next_timestamp(),
        false,
        PAGE_SIZE,
        |_| {},
    );
    assert_eq!(added, PAGE_SIZE);

    tree.evict_tenant_by_size(0);
    assert!(!tree.root.tenant_last_access_time.contains_key(&t0));
    assert!(!tree.root_tenants.contains(t0.slot()));

    tree.add_tenant_tokens(t0.clone(), added);
    assert_eq!(tree.tenant_token_size(&tenant("t0")), PAGE_SIZE);
    assert_eq!(
        tree.match_prefix_with_counts(&leaf2).matched_token_count,
        PAGE_SIZE
    );
    assert_eq!(
        tree.match_prefix_with_counts(&[1, 2, 3]).tenant.as_ref(),
        "t0",
        "sub-page match must see tenant after zero-to-positive credit"
    );
    assert!(tree.root.tenant_last_access_time.contains_key(&t0));
    assert!(tree.root_tenants.contains(t0.slot()));

    tree.evict_tenant_by_size(0);
    tree.drop_count_at_zero(&tenant("t0"));
    assert!(!tree.tenant_token_count.contains_key(&t0));
    let (added, _) = TokenTree::insert_from(
        ExtendGuard::unlocked(Arc::clone(&tree.root)),
        &leaf2,
        t0.clone(),
        next_timestamp(),
        false,
        PAGE_SIZE,
        |_| {},
    );
    tree.add_tenant_tokens(t0.clone(), added);
    assert_eq!(
        tree.match_prefix_with_counts(&[1, 2, 3]).tenant.as_ref(),
        "t0",
        "sub-page match must see tenant after vacant-to-positive credit"
    );
    assert!(tree.root_tenants.contains(t0.slot()));
}

#[test]
fn evict_by_size_overlapping_removal_promotes_lru_parent_over_newer_leaf() {
    for shared_y in [false, true] {
        let tree = TokenTree::new();
        let p = make_tokens(1, 1);
        let mut px = p.clone();
        px.extend(make_tokens(100, 1));
        let mut py = p.clone();
        py.extend(make_tokens(200, 1));
        let q = make_tokens(300, 1);

        tree.insert_tokens(&px, "t1");
        tree.insert_tokens(&py, "t1");
        tree.insert_tokens(&q, "t1");
        if shared_y {
            tree.insert_tokens(&py, "t2");
        }

        let (_, p_node) = root_child_for(&tree, &p);
        let x_key = page_key_of(&px[PAGE_SIZE..], PAGE_SIZE);
        let y_key = page_key_of(&py[PAGE_SIZE..], PAGE_SIZE);
        let y_node = Arc::clone(p_node.children.get(&y_key).expect("child Y").value());
        let budget = if shared_y { 3 * PAGE_SIZE } else { PAGE_SIZE };
        let done = AtomicBool::new(false);

        thread::scope(|scope| {
            let guard = y_node.write_lock.lock();
            let evictor = scope.spawn(|| {
                tree.evict_tenant_by_size(budget);
                done.store(true, Ordering::Release);
            });
            let deadline = Instant::now() + Duration::from_secs(60);
            while !done.load(Ordering::Acquire) && Instant::now() < deadline {
                if !p_node.children.contains_key(&x_key) {
                    break;
                }
                thread::yield_now();
            }
            assert!(
                !p_node.children.contains_key(&x_key),
                "evictor never evicted X"
            );

            y_node.tenant_last_access_time.remove("t1");
            if !shared_y {
                tree.detach_empty_ancestors(&y_node);
            }
            tree.sub_tenant_tokens(&tenant("t1"), PAGE_SIZE);
            drop(guard);
            evictor.join().unwrap();
        });

        assert_eq!(tree.total_token_size(), budget);
        assert_eq!(
            tree.match_prefix_with_counts(&q).matched_token_count,
            PAGE_SIZE,
            "shared_y={shared_y}: newer leaf Q must survive when older parent P became a leaf"
        );
        assert_eq!(
            tree.tenant_token_size(&tenant("t1")),
            PAGE_SIZE,
            "shared_y={shared_y}: older parent P must be evicted for t1"
        );
        if shared_y {
            assert_eq!(tree.tenant_token_size(&tenant("t2")), 2 * PAGE_SIZE);
        } else {
            assert_eq!(tree.match_prefix_with_counts(&p).matched_token_count, 0);
        }
    }
}

#[test]
fn evict_by_size_does_not_rescan_after_reaching_budget() {
    let tree = TokenTree::new();
    let initial: Vec<Vec<TokenId>> = (0..4u32).map(|i| make_tokens(4_000 + i * 100, 1)).collect();
    for tokens in &initial {
        tree.insert_tokens(tokens, "t0");
    }
    let late = make_tokens(9_000, 1);
    let mut passes = 0usize;

    tree.evict_tenant_by_size_inner(2 * PAGE_SIZE, || {
        passes += 1;
        if passes == 1 {
            tree.insert_tokens(&late, "t1");
        }
    });

    assert_eq!(
        passes, 1,
        "a pass that already reached max_size must not re-scan for post-loop inserts"
    );
    assert_eq!(
        tree.match_prefix_with_counts(&initial[2])
            .matched_token_count,
        PAGE_SIZE
    );
    assert_eq!(
        tree.match_prefix_with_counts(&late).matched_token_count,
        PAGE_SIZE
    );
}

#[test]
fn evict_tenant_promotes_shared_parent_when_sibling_tenant_remains() {
    let tree = TokenTree::new();
    let p = make_tokens(1, 1);
    let mut px = p.clone();
    px.extend(make_tokens(100, 1));
    let mut py = p.clone();
    py.extend(make_tokens(200, 1));

    tree.insert_tokens(&py, "t1");
    tree.insert_tokens(&px, "t1");
    tree.insert_tokens(&px, "t2");
    assert_eq!(tree.tenant_token_size(&tenant("t1")), 3 * PAGE_SIZE);
    assert_eq!(tree.tenant_token_size(&tenant("t2")), 2 * PAGE_SIZE);

    tree.evict_tenant(&tenant("t1"), 0);
    assert_eq!(
        tree.tenant_token_size(&tenant("t1")),
        0,
        "evict_tenant must promote t1's shared parent after removing t1 from shared child X"
    );
    assert_eq!(tree.tenant_token_size(&tenant("t2")), 2 * PAGE_SIZE);
    assert_eq!(
        tree.match_prefix_with_counts(&px).matched_token_count,
        2 * PAGE_SIZE
    );
}

#[test]
fn remove_tenant_all_clears_root_row_restored_by_delayed_credit() {
    let tree = TokenTree::new();
    let leaf1 = make_tokens(60_000, 1);
    let leaf2 = make_tokens(61_000, 1);
    tree.insert_tokens(&leaf1, "t0");

    let t0 = intern_tenant("t0");
    let (added, _) = TokenTree::insert_from(
        ExtendGuard::unlocked(Arc::clone(&tree.root)),
        &leaf2,
        t0.clone(),
        next_timestamp(),
        false,
        PAGE_SIZE,
        |_| {},
    );
    assert_eq!(added, PAGE_SIZE);
    let (_, leaf2_node) = root_child_for(&tree, &leaf2);
    let done = AtomicBool::new(false);

    thread::scope(|scope| {
        let guard = leaf2_node.write_lock.lock();
        let purger = scope.spawn(|| {
            tree.remove_tenant_all(&tenant("t0"));
            done.store(true, Ordering::Release);
        });
        let deadline = Instant::now() + Duration::from_secs(2);
        while !done.load(Ordering::Acquire) && Instant::now() < deadline {
            if !tree.root.tenant_last_access_time.contains_key(&t0) {
                break;
            }
            thread::yield_now();
        }
        assert!(
            !tree.root.tenant_last_access_time.contains_key(&t0),
            "purge never cleared the initial root row"
        );

        tree.sub_tenant_tokens(&tenant("t0"), PAGE_SIZE);
        tree.add_tenant_tokens(t0.clone(), added);
        assert!(tree.root.tenant_last_access_time.contains_key(&t0));

        drop(guard);
        purger.join().unwrap();
    });

    assert_eq!(tree.tenant_token_size(&tenant("t0")), 0);
    assert!(
        !tree.root.tenant_last_access_time.contains_key(&t0),
        "purged tenant must not keep a restored root row after drop_count_at_zero"
    );
    assert!(!tree.root_tenants.contains(t0.slot()));
    assert_eq!(
        tree.match_prefix_with_counts(&[1, 2, 3]).tenant.as_ref(),
        "empty",
        "sub-page match must not return a purged tenant"
    );
}

#[test]
fn evict_by_size_does_not_exit_early_on_in_flight_credit_under_size_guard() {
    let tree = TokenTree::new();
    let t1 = intern_tenant("credit_t1");
    let t2_name = {
        let _hold = tree
            .tenant_token_count
            .entry(SizeKey::from(t1.clone()))
            .or_insert(0);
        (0..64)
            .map(|i| format!("credit_t2_{i}"))
            .find(|name| {
                matches!(
                    tree.tenant_token_count.try_get(name.as_str()),
                    dashmap::try_result::TryResult::Absent
                )
            })
            .expect("distinct size shard")
    };
    tree.tenant_token_count.remove(&t1);

    let p = make_tokens(70_000, 1);
    let mut q1 = p.clone();
    q1.extend(make_tokens(70_100, 1));
    let mut q2 = p.clone();
    q2.extend(make_tokens(70_200, 1));
    let mut q3 = p.clone();
    q3.extend(make_tokens(70_300, 1));
    let x = make_tokens(70_400, 1);
    tree.insert_tokens(&q1, &t2_name);
    tree.insert_tokens(&q2, &t2_name);
    tree.insert_tokens(&q3, &t2_name);

    let (added, _) = TokenTree::insert_from(
        ExtendGuard::unlocked(Arc::clone(&tree.root)),
        &x,
        t1.clone(),
        next_timestamp(),
        false,
        PAGE_SIZE,
        |_| {},
    );
    assert_eq!(added, PAGE_SIZE);

    let max_size = 3 * PAGE_SIZE;
    let writer_done = AtomicBool::new(false);
    thread::scope(|scope| {
        let root_guard = tree.root.tenant_last_access_time.entry(t1.clone());
        let writer = scope.spawn(|| {
            tree.add_tenant_tokens(t1.clone(), added);
            writer_done.store(true, Ordering::Release);
        });
        let deadline = Instant::now() + Duration::from_secs(2);
        while !writer_done.load(Ordering::Acquire) && Instant::now() < deadline {
            if tree.total_token_size() == 5 * PAGE_SIZE {
                break;
            }
            thread::yield_now();
        }
        assert_eq!(
            tree.total_token_size(),
            5 * PAGE_SIZE,
            "writer never published global credit under the size guard"
        );
        assert!(
            matches!(
                tree.tenant_token_count.try_get(&t1),
                dashmap::try_result::TryResult::Locked
            ),
            "writer released size guard before restore_root_row unblocked"
        );

        let evictor = scope.spawn(|| tree.evict_tenant_by_size(max_size));
        evictor.join().unwrap();

        drop(root_guard);
        writer.join().unwrap();
    });

    assert!(
        tree.total_token_size() <= max_size,
        "total {} exceeds max_size {max_size} after in-flight credit completed",
        tree.total_token_size()
    );
    assert_eq!(
        tree.match_prefix_with_counts(&x).matched_token_count,
        PAGE_SIZE
    );
}

#[test]
fn evict_by_size_promotes_parent_when_shared_child_loses_tenant_mid_collection() {
    let tree = TokenTree::new();
    let p = make_tokens(80_000, 1);
    let mut px = p.clone();
    px.extend(make_tokens(80_100, 1));
    let mut py = p.clone();
    py.extend(make_tokens(80_200, 1));
    let q = make_tokens(80_300, 1);

    tree.insert_tokens(&py, "t1");
    tree.insert_tokens(&px, "t1");
    tree.insert_tokens(&q, "t1");
    tree.insert_tokens(&px, "t2");

    let (_, p_node) = root_child_for(&tree, &p);
    let x_key = page_key_of(&px[PAGE_SIZE..], PAGE_SIZE);
    let x_node = Arc::clone(p_node.children.get(&x_key).expect("child X").value());
    let budget = 3 * PAGE_SIZE;
    let done = AtomicBool::new(false);

    thread::scope(|scope| {
        let x_children_guard = x_node.children.entry(0);
        let evictor = scope.spawn(|| {
            tree.evict_tenant_by_size(budget);
            done.store(true, Ordering::Release);
        });
        let deadline = Instant::now() + Duration::from_secs(2);
        while !done.load(Ordering::Acquire) && Instant::now() < deadline {
            if Arc::strong_count(&p_node) == 2 && Arc::strong_count(&x_node) == 3 {
                break;
            }
            thread::yield_now();
        }
        assert!(
            Arc::strong_count(&p_node) == 2 && Arc::strong_count(&x_node) == 3,
            "collector never paused between counting P's children and visiting X"
        );

        x_node.tenant_last_access_time.remove("t1");
        tree.sub_tenant_tokens(&tenant("t1"), PAGE_SIZE);
        drop(x_children_guard);
        evictor.join().unwrap();
    });

    assert_eq!(tree.total_token_size(), budget);
    assert_eq!(
        tree.match_prefix_with_counts(&q).matched_token_count,
        PAGE_SIZE,
        "newer leaf Q must survive when shared child X lost t1 mid-collection"
    );
    assert_eq!(tree.tenant_token_size(&tenant("t1")), PAGE_SIZE);
    assert_eq!(tree.tenant_token_size(&tenant("t2")), 2 * PAGE_SIZE);
}

#[test]
fn match_and_evict_do_not_resurrect_or_promote_detached_ancestor() {
    let tree = TokenTree::new();
    let sentinel = make_tokens(90_000, 1);
    let p = make_tokens(90_100, 1);
    let mut px = p.clone();
    px.extend(make_tokens(90_200, 1));
    let q1 = make_tokens(90_300, 1);
    let q2 = make_tokens(90_400, 1);

    tree.insert_tokens(&sentinel, "t0");
    tree.insert_tokens(&p, "t1");
    tree.insert_tokens(&px, "t1");
    let (sentinel_key, _) = root_child_for(&tree, &sentinel);
    let (_, p_node) = root_child_for(&tree, &p);
    let x_key = page_key_of(&px[PAGE_SIZE..], PAGE_SIZE);
    let x_node = Arc::clone(p_node.children.get(&x_key).expect("child X").value());
    let t1 = intern_tenant("t1");
    let done = AtomicBool::new(false);

    thread::scope(|scope| {
        let p_hold = Arc::clone(&p_node);
        let x_guard = x_node.write_lock.lock();
        let evictor = scope.spawn(|| {
            tree.evict_tenant_by_size(PAGE_SIZE);
            done.store(true, Ordering::Release);
        });
        assert!(
            wait_until_detached(&tree, sentinel_key, &done),
            "evictor never evicted sentinel before blocking on X"
        );

        x_node.tenant_last_access_time.remove("t1");
        tree.detach_empty_ancestors(&x_node);
        p_hold.tenant_last_access_time.remove("t1");
        tree.detach_empty_ancestors(&p_hold);

        p_hold.touch_tenant(&t1, next_timestamp(), false);
        tree.insert_tokens(&q1, "t1");
        tree.insert_tokens(&q2, "t1");
        tree.sub_tenant_tokens(&tenant("t1"), 2 * PAGE_SIZE);

        drop(x_guard);
        evictor.join().unwrap();
    });

    assert_eq!(
        tree.tenant_token_size(&tenant("t1")),
        reachable_tokens(&tree, "t1"),
        "eviction must not debit live tokens by promoting a detached ancestor"
    );
    assert_eq!(tree.total_token_size(), PAGE_SIZE);

    tree.evict_tenant_by_size(0);
    assert_eq!(tree.total_token_size(), 0);
    let detached = make_tokens(90_500, 1);
    tree.insert_tokens(&detached, "t1");
    let (_, detached_node) = root_child_for(&tree, &detached);
    tree.evict_tenant_by_size(0);
    assert!(detached_node
        .touch_any_tenant(next_timestamp(), false)
        .is_none());
    assert!(detached_node.tenant_last_access_time.is_empty());
}

#[test]
fn evict_by_size_drains_remaining_candidates_when_detached_hits_pass_cap() {
    let tree = TokenTree::new();
    let count = TokenTree::MAX_EVICTION_PASSES;
    let mut sentinels = Vec::with_capacity(count);
    let mut parents: Vec<Option<NodeRef>> = Vec::with_capacity(count);
    let mut children: Vec<NodeRef> = Vec::with_capacity(count);

    for i in 0..count {
        let base = 100_000 + (i as u32) * 1_000;
        let sentinel = make_tokens(base, 1);
        let p = make_tokens(base + 100, 1);
        let mut px = p.clone();
        px.extend(make_tokens(base + 200, 1));
        tree.insert_tokens(&sentinel, "t1");
        tree.insert_tokens(&p, "t1");
        tree.insert_tokens(&px, "t1");

        let (sentinel_key, _) = root_child_for(&tree, &sentinel);
        let (_, p_node) = root_child_for(&tree, &p);
        let x_key = page_key_of(&px[PAGE_SIZE..], PAGE_SIZE);
        let x_node = Arc::clone(p_node.children.get(&x_key).expect("child X").value());
        sentinels.push(sentinel_key);
        parents.push(Some(p_node));
        children.push(x_node);
    }
    let q = make_tokens(200_000, 1);
    tree.insert_tokens(&q, "t1");
    let done = AtomicBool::new(false);

    thread::scope(|scope| {
        let mut guard = Some(children[0].write_lock.lock());
        let evictor = scope.spawn(|| {
            tree.evict_tenant_by_size(0);
            done.store(true, Ordering::Release);
        });
        for i in 0..count {
            assert!(
                wait_until_detached(&tree, sentinels[i], &done),
                "evictor did not reach pass {i}"
            );
            let next_guard = (i + 1 < count).then(|| children[i + 1].write_lock.lock());
            let p_node = parents[i].take().expect("parent node");
            let x_node = &children[i];
            x_node.tenant_last_access_time.remove("t1");
            tree.detach_empty_ancestors(x_node);
            p_node.tenant_last_access_time.remove("t1");
            tree.detach_empty_ancestors(&p_node);
            tree.sub_tenant_tokens(&tenant("t1"), 2 * PAGE_SIZE);
            drop(p_node);
            assert!(
                x_node.parent.read().upgrade().is_none(),
                "parent P_{i} must be freed before unblocking X_{i}"
            );
            drop(guard);
            guard = next_guard;
        }
        evictor.join().unwrap();
    });

    assert_eq!(
        tree.total_token_size(),
        0,
        "final pass must drain remaining live candidates instead of leaving Q live"
    );
    assert_eq!(tree.match_prefix_with_counts(&q).matched_token_count, 0);
}

#[test]
fn evict_by_size_rescans_on_detached_when_pass_shrank_after_non_shrinking_streak() {
    let tree = TokenTree::new();
    let s1 = make_tokens(300_000, 1);
    let a1 = make_tokens(300_100, 1);
    let b1 = make_tokens(300_200, 1);
    tree.insert_tokens(&s1, "t0");
    tree.insert_tokens(&a1, "t0");
    tree.insert_tokens(&b1, "t0");
    let (s1_key, _) = root_child_for(&tree, &s1);
    let (_, a1_node) = root_child_for(&tree, &a1);

    let s2 = make_tokens(301_000, 1);
    let a2 = make_tokens(301_100, 1);
    let b2 = make_tokens(301_200, 1);
    let s3 = make_tokens(302_000, 1);
    let g = make_tokens(302_100, 1);
    let mut gp = g.clone();
    gp.extend(make_tokens(302_200, 1));
    let mut gpx = gp.clone();
    gpx.extend(make_tokens(302_300, 1));
    let q = make_tokens(302_400, 1);
    let done = AtomicBool::new(false);

    thread::scope(|scope| {
        let a1_guard = a1_node.write_lock.lock();
        let evictor = scope.spawn(|| {
            tree.evict_tenant_by_size(PAGE_SIZE);
            done.store(true, Ordering::Release);
        });
        assert!(
            wait_until_detached(&tree, s1_key, &done),
            "evictor did not reach pass 1"
        );
        tree.insert_tokens(&s2, "t0");
        tree.insert_tokens(&a2, "t0");
        tree.insert_tokens(&b2, "t0");
        let (s2_key, _) = root_child_for(&tree, &s2);
        let (_, a2_node) = root_child_for(&tree, &a2);
        let a2_guard = a2_node.write_lock.lock();
        drop(a1_guard);

        assert!(
            wait_until_detached(&tree, s2_key, &done),
            "evictor did not reach pass 2"
        );
        tree.insert_tokens(&s3, "t0");
        tree.insert_tokens(&g, "t1");
        tree.insert_tokens(&gp, "t1");
        tree.insert_tokens(&gpx, "t1");
        tree.insert_tokens(&q, "t1");
        let (s3_key, _) = root_child_for(&tree, &s3);
        let (_, g_node) = root_child_for(&tree, &g);
        let p_key = page_key_of(&gp[PAGE_SIZE..], PAGE_SIZE);
        let p_node = Arc::clone(g_node.children.get(&p_key).expect("child P").value());
        let x_key = page_key_of(&gpx[2 * PAGE_SIZE..], PAGE_SIZE);
        let x_node = Arc::clone(p_node.children.get(&x_key).expect("child X").value());
        let x_guard = x_node.write_lock.lock();
        drop(a2_guard);

        assert!(
            wait_until_detached(&tree, s3_key, &done),
            "evictor did not reach pass 3"
        );
        x_node.tenant_last_access_time.remove("t1");
        tree.detach_empty_ancestors(&x_node);
        p_node.tenant_last_access_time.remove("t1");
        tree.detach_empty_ancestors(&p_node);
        tree.sub_tenant_tokens(&tenant("t1"), 2 * PAGE_SIZE);
        drop(p_node);
        assert!(
            x_node.parent.read().upgrade().is_none(),
            "parent P must be freed before unblocking X"
        );
        drop(x_guard);
        evictor.join().unwrap();
    });

    assert_eq!(tree.total_token_size(), PAGE_SIZE);
    assert_eq!(
        tree.match_prefix_with_counts(&q).matched_token_count,
        PAGE_SIZE,
        "newer leaf Q must survive when shrinking pass rescans on detached ancestor"
    );
    assert_eq!(
        tree.match_prefix_with_counts(&g).matched_token_count,
        0,
        "older ancestor G must be evicted ahead of newer leaf Q"
    );
}

#[test]
fn evict_by_size_detached_rescan_keeps_retry_across_post_break_insert() {
    let tree = TokenTree::new();
    let s1 = make_tokens(310_000, 1);
    let a1 = make_tokens(310_100, 1);
    let b1 = make_tokens(310_200, 1);
    tree.insert_tokens(&s1, "t0");
    tree.insert_tokens(&a1, "t0");
    tree.insert_tokens(&b1, "t0");
    let (s1_key, _) = root_child_for(&tree, &s1);
    let (_, a1_node) = root_child_for(&tree, &a1);

    let s2 = make_tokens(311_000, 1);
    let a2 = make_tokens(311_100, 1);
    let b2 = make_tokens(311_200, 1);
    let s3 = make_tokens(312_000, 1);
    let p = make_tokens(312_100, 1);
    let mut px = p.clone();
    px.extend(make_tokens(312_200, 1));
    let q = make_tokens(312_300, 1);
    let r1 = make_tokens(313_000, 1);
    let r2 = make_tokens(313_100, 1);
    let r3 = make_tokens(313_200, 1);
    let done = AtomicBool::new(false);

    thread::scope(|scope| {
        let a1_guard = a1_node.write_lock.lock();
        let evictor = scope.spawn(|| {
            let mut pass = 0usize;
            tree.evict_tenant_by_size_inner(0, || {
                pass += 1;
                if pass == 3 {
                    tree.insert_tokens(&r1, "t2");
                    tree.insert_tokens(&r2, "t2");
                    tree.insert_tokens(&r3, "t2");
                }
            });
            done.store(true, Ordering::Release);
        });
        assert!(
            wait_until_detached(&tree, s1_key, &done),
            "evictor did not reach pass 1"
        );
        tree.insert_tokens(&s2, "t0");
        tree.insert_tokens(&a2, "t0");
        tree.insert_tokens(&b2, "t0");
        let (s2_key, _) = root_child_for(&tree, &s2);
        let (_, a2_node) = root_child_for(&tree, &a2);
        let a2_guard = a2_node.write_lock.lock();
        drop(a1_guard);

        assert!(
            wait_until_detached(&tree, s2_key, &done),
            "evictor did not reach pass 2"
        );
        tree.insert_tokens(&s3, "t0");
        tree.insert_tokens(&p, "t1");
        tree.insert_tokens(&px, "t1");
        tree.insert_tokens(&q, "t1");
        let (s3_key, _) = root_child_for(&tree, &s3);
        let (_, p_node) = root_child_for(&tree, &p);
        let x_key = page_key_of(&px[PAGE_SIZE..], PAGE_SIZE);
        let x_node = Arc::clone(p_node.children.get(&x_key).expect("child X").value());
        let x_guard = x_node.write_lock.lock();
        drop(a2_guard);

        assert!(
            wait_until_detached(&tree, s3_key, &done),
            "evictor did not reach pass 3"
        );
        x_node.tenant_last_access_time.remove("t1");
        tree.detach_empty_ancestors(&x_node);
        p_node.tenant_last_access_time.remove("t1");
        tree.detach_empty_ancestors(&p_node);
        tree.sub_tenant_tokens(&tenant("t1"), 2 * PAGE_SIZE);
        drop(p_node);
        assert!(
            x_node.parent.read().upgrade().is_none(),
            "parent P must be freed before unblocking X"
        );
        drop(x_guard);
        evictor.join().unwrap();
    });

    assert_eq!(
        tree.total_token_size(),
        0,
        "detached retry must run after pass 3 shrank despite post-break inserts"
    );
    assert_eq!(tree.match_prefix_with_counts(&q).matched_token_count, 0);
}

#[test]
fn evict_by_size_does_not_promote_unpublished_split_prefix() {
    let tree = TokenTree::new();
    let sentinel = make_tokens(320_000, 1);
    let p = make_tokens(320_100, 1);
    let mut px = p.clone();
    px.extend(make_tokens(320_200, 1));
    let y = make_tokens(320_300, 1);
    let mut py = p.clone();
    py.extend(&y);

    tree.insert_tokens(&sentinel, "t0");
    tree.insert_tokens(&px, "t1");
    tree.insert_tokens(&px, "t2");

    let (sentinel_key, sentinel_node) = root_child_for(&tree, &sentinel);
    let (p_key, px_node) = root_child_for(&tree, &px);
    {
        // The evictor detaches the sentinel while this test holds root's entry for `p_key`.
        let _p_entry = tree.root.children.entry(p_key);
        assert!(
            !matches!(
                tree.root.children.try_get_mut(&sentinel_key),
                dashmap::try_result::TryResult::Locked
            ),
            "sentinel and PX must sit in different root shards"
        );
    }
    let t1 = intern_tenant("t1");
    let budget = 2 * PAGE_SIZE;
    let done = AtomicBool::new(false);
    let mut newly_attached = true;

    thread::scope(|scope| {
        let sentinel_guard = tree.tenant_token_count.get_mut("t0").expect("t0 size row");
        let evictor = scope.spawn(|| {
            tree.evict_tenant_by_size(budget);
            done.store(true, Ordering::Release);
        });
        let deadline = Instant::now() + Duration::from_secs(2);
        while !done.load(Ordering::Acquire) && Instant::now() < deadline {
            if sentinel_node.leaf_state.load(Ordering::Acquire) & LEAF_EVICTING != 0 {
                break;
            }
            thread::yield_now();
        }
        assert!(
            sentinel_node.leaf_state.load(Ordering::Acquire) & LEAF_EVICTING != 0,
            "evictor never locked sentinel before pausing on t0 size row"
        );

        let mut root_entry = match tree.root.children.entry(p_key) {
            Entry::Occupied(entry) => entry,
            Entry::Vacant(_) => panic!("PX missing from root"),
        };
        let p_node = TokenTree::split_child(&tree.root, &px_node, p_key, PAGE_SIZE, PAGE_SIZE);
        drop(sentinel_guard);

        let deadline = Instant::now() + Duration::from_secs(2);
        while !done.load(Ordering::Acquire) && Instant::now() < deadline {
            if !px_node.tenant_last_access_time.contains_key("t1")
                && tree.tenant_token_size(&tenant("t1")) <= PAGE_SIZE
            {
                break;
            }
            thread::yield_now();
        }
        assert!(
            !px_node.tenant_last_access_time.contains_key("t1")
                && tree.tenant_token_size(&tenant("t1")) <= PAGE_SIZE,
            "evictor never evicted PX:t1 before publication"
        );
        let waited = Instant::now() + Duration::from_millis(50);
        while p_node.tenant_last_access_time.contains_key("t1") && Instant::now() < waited {
            thread::yield_now();
        }

        let y_node = Arc::new(Node::new(&y));
        let y_key = page_key_of(&y, PAGE_SIZE);
        y_node.set_parent(&p_node, y_key);
        y_node.touch_tenant(&t1, next_timestamp(), false);
        p_node.children.insert(y_key, y_node);
        newly_attached = p_node.touch_tenant(&t1, next_timestamp(), false);
        tree.add_tenant_tokens(
            t1.clone(),
            PAGE_SIZE + if newly_attached { PAGE_SIZE } else { 0 },
        );
        root_entry.insert(Arc::clone(&p_node));
        drop(root_entry);
        drop(p_node);
        evictor.join().unwrap();
    });

    assert!(
        !newly_attached,
        "eviction must not promote or strip an unpublished split prefix before publication"
    );
    assert_eq!(tree.total_token_size(), budget);
    assert_eq!(tree.tenant_token_size(&tenant("t2")), 0);
    assert_eq!(
        tree.match_prefix_with_counts(&py).matched_token_count,
        2 * PAGE_SIZE
    );
}

#[test]
fn evict_by_size_pins_witness_parents_against_address_reuse() {
    let tree = TokenTree::new();
    let roots = [
        make_tokens(330_000, 1),
        make_tokens(331_000, 1),
        make_tokens(332_000, 1),
    ];
    for r in &roots {
        tree.insert_tokens(r, "u");
    }
    let ordered: Vec<(TokenPageKey, NodeRef)> = tree
        .root
        .children
        .iter()
        .map(|entry| (*entry.key(), Arc::clone(entry.value())))
        .collect();
    assert_eq!(ordered.len(), 3);
    let root_tokens_for = |key: TokenPageKey| {
        roots
            .iter()
            .find(|r| page_key_of(r, PAGE_SIZE) == key)
            .expect("matching root tokens")
            .clone()
    };
    let mut ordered = ordered.into_iter();
    let (b_key, b_node) = ordered.next().expect("child B");
    let (m_key, m_node) = ordered.next().expect("child M");
    let (a_key, a_node) = ordered.next().expect("child A");
    let a_tok = root_tokens_for(a_key);
    let b_tok = root_tokens_for(b_key);
    let m_tok = root_tokens_for(m_key);

    let mut ax = a_tok.clone();
    ax.extend(make_tokens(333_000, 1));
    tree.insert_tokens(&ax, "t");
    a_node.tenant_last_access_time.remove("u");
    tree.sub_tenant_tokens(&tenant("u"), PAGE_SIZE);

    let mut mm1 = m_tok.clone();
    mm1.extend(make_tokens(333_500, 1));
    tree.insert_tokens(&mm1, "u");
    let m1_key = page_key_of(&mm1[PAGE_SIZE..], PAGE_SIZE);
    let m1_node = Arc::clone(m_node.children.get(&m1_key).expect("child M1").value());

    let c_tok = make_tokens(334_000, 1);
    let mut bcy = b_tok.clone();
    bcy.extend(&c_tok);
    bcy.extend(make_tokens(335_000, 1));
    tree.insert_tokens(&bcy, "u");
    let mut bc = b_tok.clone();
    bc.extend(&c_tok);

    let x_key = page_key_of(&ax[PAGE_SIZE..], PAGE_SIZE);
    let x_node = Arc::clone(a_node.children.get(&x_key).expect("child X").value());
    let a_ptr = Arc::as_ptr(&a_node) as usize;
    let a_weak = Arc::downgrade(&a_node);
    let done = AtomicBool::new(false);
    let mut pinned_weak_count = 0usize;
    let mut c_ptr = 0usize;

    thread::scope(|scope| {
        let m1_guard = m1_node.children.entry(0);
        let x_guard = x_node.children.entry(0);
        let evictor = scope.spawn(|| {
            tree.evict_tenant_by_size(PAGE_SIZE);
            done.store(true, Ordering::Release);
        });
        let deadline = Instant::now() + Duration::from_secs(2);
        while !done.load(Ordering::Acquire) && Instant::now() < deadline {
            if Arc::strong_count(&x_node) == 3 {
                break;
            }
            thread::yield_now();
        }
        while !done.load(Ordering::Acquire) && Instant::now() < deadline {
            if Arc::strong_count(&a_node) == 2 {
                break;
            }
            thread::yield_now();
        }
        assert!(
            Arc::strong_count(&x_node) == 3 && Arc::strong_count(&a_node) == 2,
            "collector never paused after recording A's witness and popping X"
        );

        x_node.tenant_last_access_time.remove("t");
        a_node.children.remove(&x_key);
        a_node.tenant_last_access_time.remove("t");
        tree.root.children.remove(&a_key);
        tree.sub_tenant_tokens(&tenant("t"), 2 * PAGE_SIZE);
        drop(x_guard);
        drop(x_node);

        let deadline = Instant::now() + Duration::from_secs(2);
        while !done.load(Ordering::Acquire) && Instant::now() < deadline {
            if Arc::strong_count(&m1_node) == 3 && Arc::strong_count(&a_node) == 1 {
                break;
            }
            thread::yield_now();
        }
        assert_eq!(
            Arc::strong_count(&m1_node),
            3,
            "collector never reached M1 after dropping X"
        );
        assert_eq!(Arc::strong_count(&a_node), 1);

        pinned_weak_count = a_weak.weak_count();
        drop(a_weak);
        drop(a_node);

        tree.insert_tokens(&bc, "t");
        let c_key = page_key_of(&c_tok, PAGE_SIZE);
        let c_node = Arc::clone(b_node.children.get(&c_key).expect("split child C").value());
        c_ptr = Arc::as_ptr(&c_node) as usize;
        let y_key = page_key_of(&bcy[2 * PAGE_SIZE..], PAGE_SIZE);
        let y_node = Arc::clone(c_node.children.get(&y_key).expect("child Y").value());
        y_node.tenant_last_access_time.remove("u");
        c_node.tenant_last_access_time.remove("u");
        b_node.tenant_last_access_time.remove("u");
        m1_node.tenant_last_access_time.remove("u");
        m_node.children.remove(&m1_key);
        m_node.tenant_last_access_time.remove("u");
        tree.root.children.remove(&m_key);
        tree.sub_tenant_tokens(&tenant("u"), 5 * PAGE_SIZE);
        drop((y_node, c_node));
        drop(m1_guard);
        evictor.join().unwrap();
    });

    assert!(
        pinned_weak_count >= 2,
        "collector must retain a Weak<Node> for each keyed parent (weak_count={pinned_weak_count})"
    );
    assert_ne!(
        c_ptr, a_ptr,
        "split node C must not reuse a keyed parent address mid-collection"
    );
    assert_eq!(
        tree.total_token_size(),
        PAGE_SIZE,
        "recycled parent address must not suppress live leaf C:t"
    );
}

fn assert_prefix_ownership(tree: &TokenTree) {
    let mut stack = vec![Arc::clone(&tree.root)];
    while let Some(node) = stack.pop() {
        let is_root = Arc::ptr_eq(&node, &tree.root);
        let mut any_live_child = false;
        for child_entry in &node.children {
            let child = Arc::clone(child_entry.value());
            if !child.tenant_last_access_time.is_empty() {
                any_live_child = true;
            }
            if !is_root {
                for tenant_entry in &child.tenant_last_access_time {
                    let key = tenant_entry.key();
                    assert!(
                        node.tenant_last_access_time.contains_key(key),
                        "prefix node lost tenant {key} above live child"
                    );
                }
            }
            stack.push(child);
        }
        if !is_root && any_live_child {
            assert!(
                !node.tenant_last_access_time.is_empty(),
                "ownerless internal prefix node left above live child"
            );
        }
    }

    let counts = tree.get_tenant_token_counts();
    let sum: usize = counts.values().sum();
    assert_eq!(
        tree.total_token_size(),
        sum,
        "total_token_size != sum of per-tenant counts"
    );
    for (path, owners) in tree.iter_entries() {
        if path.is_empty() || owners.is_empty() {
            continue;
        }
        let matched = tree.match_prefix_with_counts(&path);
        assert_eq!(
            matched.matched_token_count,
            path.len(),
            "live path of {} tokens matched only {}",
            path.len(),
            matched.matched_token_count
        );
    }
}

fn assert_prefix_ownership_and_counts(tree: &TokenTree, tenants: &[&str]) {
    assert_prefix_ownership(tree);
    let counts = tree.get_tenant_token_counts();
    for &name in tenants {
        let expected = reachable_tokens(tree, name);
        let counted = tree.tenant_token_size(&tenant(name));
        assert_eq!(
            counted, expected,
            "tenant {name}: counted {counted} != reachable {expected}"
        );
    }
    for (name, &counted) in &counts {
        let expected = reachable_tokens(tree, name);
        assert_eq!(
            counted, expected,
            "tenant {name}: counted {counted} != reachable {expected}"
        );
    }
}

struct ReleaseFlag<'a>(&'a AtomicBool);

impl Drop for ReleaseFlag<'_> {
    fn drop(&mut self) {
        self.0.store(true, Ordering::Release);
    }
}

#[test]
fn evict_by_size_concurrent_extension_keeps_prefix_owned() {
    for shared_prefix in [false, true] {
        let tree = TokenTree::new();
        let base = if shared_prefix { 341_000 } else { 340_000 };
        let sentinel = make_tokens(base, 1);
        let p = make_tokens(base + 100, 1);
        let x = make_tokens(base + 200, 1);
        let mut px = p.clone();
        px.extend(&x);
        let keeper = make_tokens(base + 300, 1);
        let keeper2 = make_tokens(base + 400, 1);

        tree.insert_tokens(&sentinel, "t0");
        tree.insert_tokens(&p, "t1");
        let (_, p_node) = root_child_for(&tree, &p);
        let x_key = page_key_of(&x, PAGE_SIZE);
        let in_select = AtomicBool::new(false);
        let release_insert = AtomicBool::new(false);
        let budget = if shared_prefix {
            3 * PAGE_SIZE
        } else {
            2 * PAGE_SIZE
        };

        thread::scope(|scope| {
            let release = ReleaseFlag(&release_insert);
            let inserter = scope.spawn(|| {
                tree.match_and_insert_with(&px, |_| {
                    in_select.store(true, Ordering::Release);
                    while !release_insert.load(Ordering::Acquire) {
                        thread::yield_now();
                    }
                    Some("t1")
                });
            });
            let deadline = Instant::now() + Duration::from_secs(2);
            while !in_select.load(Ordering::Acquire) && Instant::now() < deadline {
                thread::yield_now();
            }
            assert!(
                in_select.load(Ordering::Acquire),
                "inserter never reached select"
            );

            if shared_prefix {
                tree.insert_tokens(&p, "t2");
            }
            tree.insert_tokens(&keeper, "t3");
            tree.insert_tokens(&keeper2, "t3");

            let p_tokens_guard = p_node.write_lock.lock();
            let evictor = scope.spawn(|| tree.evict_tenant_by_size(budget));
            let deadline = Instant::now() + Duration::from_secs(2);
            while p_node.leaf_state.load(Ordering::Acquire) & LEAF_EVICTING == 0
                && Instant::now() < deadline
            {
                thread::yield_now();
            }
            assert_ne!(
                p_node.leaf_state.load(Ordering::Acquire) & LEAF_EVICTING,
                0,
                "evictor never entered leaf eviction on P"
            );

            drop(release);
            let waited = Instant::now() + Duration::from_millis(50);
            while !p_node.children.contains_key(&x_key) && Instant::now() < waited {
                thread::yield_now();
            }

            drop(p_tokens_guard);
            evictor.join().unwrap();
            inserter.join().unwrap();
        });

        assert_prefix_ownership_and_counts(&tree, &["t0", "t1", "t2", "t3"]);
        let matched = tree.match_prefix_with_counts(&px);
        assert_eq!(
            matched.matched_token_count,
            2 * PAGE_SIZE,
            "shared_prefix={shared_prefix}: extended suffix must remain fully matchable"
        );
        if shared_prefix {
            tree.evict_tenant(&tenant("t2"), 0);
            assert_prefix_ownership_and_counts(&tree, &["t0", "t1", "t2", "t3"]);
            assert_eq!(
                tree.match_prefix_with_counts(&px).matched_token_count,
                2 * PAGE_SIZE
            );
        }
    }
}

#[test]
fn evict_tenant_concurrent_leaf_extension_keeps_prefix_owned() {
    let tree = TokenTree::new();
    let s1 = make_tokens(342_000, 1);
    let s2 = make_tokens(342_100, 1);
    let p = make_tokens(342_200, 1);
    let mut px = p.clone();
    px.extend(make_tokens(342_300, 1));

    tree.insert_tokens(&s1, "t1");
    tree.insert_tokens(&s2, "t1");
    tree.insert_tokens(&p, "t1");
    let (s1_key, _) = root_child_for(&tree, &s1);
    let (_, s2_node) = root_child_for(&tree, &s2);
    let done = AtomicBool::new(false);

    thread::scope(|scope| {
        let s2_guard = s2_node.write_lock.lock();
        let evictor = scope.spawn(|| {
            tree.evict_tenant(&tenant("t1"), 0);
            done.store(true, Ordering::Release);
        });
        assert!(
            wait_until_detached(&tree, s1_key, &done),
            "evictor never evicted s1 before pausing on s2"
        );

        tree.insert_tokens(&px, "t1");
        drop(s2_guard);
        evictor.join().unwrap();
    });

    assert_prefix_ownership_and_counts(&tree, &["t1"]);
    assert_eq!(tree.tenant_token_size(&tenant("t1")), 2 * PAGE_SIZE);
    let matched = tree.match_prefix_with_counts(&px);
    assert_eq!(matched.matched_token_count, 2 * PAGE_SIZE);
    assert_eq!(matched.tenant.as_ref(), "t1");
}

#[test]
fn match_and_insert_replay_concurrent_eviction_keeps_prefix_owned() {
    use dashmap::try_result::TryResult;

    let tree = TokenTree::new();
    let p = make_tokens(343_000, 1);
    let c = make_tokens(343_100, 1);
    let mut pc = p.clone();
    pc.extend(&c);

    tree.insert_tokens(&p, "t1");
    tree.insert_tokens(&pc, "t2");
    let (_, p_node) = root_child_for(&tree, &p);
    let c_key = page_key_of(&c, PAGE_SIZE);
    let c_node = Arc::clone(p_node.children.get(&c_key).expect("child C").value());
    let in_select = AtomicBool::new(false);
    let release_insert = AtomicBool::new(false);

    thread::scope(|scope| {
        let release = ReleaseFlag(&release_insert);
        let inserter = scope.spawn(|| {
            tree.match_and_insert_with(&pc, |_| {
                in_select.store(true, Ordering::Release);
                while !release_insert.load(Ordering::Acquire) {
                    thread::yield_now();
                }
                Some("t1")
            });
        });
        let deadline = Instant::now() + Duration::from_secs(2);
        while !in_select.load(Ordering::Acquire) && Instant::now() < deadline {
            thread::yield_now();
        }
        assert!(
            in_select.load(Ordering::Acquire),
            "inserter never reached select"
        );

        let c_tokens_guard = EvictGuard::lock(&c_node);
        drop(release);
        let deadline = Instant::now() + Duration::from_secs(2);
        while !matches!(p_node.children.try_get_mut(&c_key), TryResult::Locked)
            && Instant::now() < deadline
        {
            thread::yield_now();
        }
        assert!(
            matches!(p_node.children.try_get_mut(&c_key), TryResult::Locked),
            "replay never parked on C under P's child edge"
        );

        let evictor = scope.spawn(|| tree.evict_tenant(&tenant("t1"), 0));
        let waiting = |s: u32| s & LEAF_EVICTING != 0 && s & !LEAF_EVICTING != 0;
        let deadline = Instant::now() + Duration::from_secs(2);
        while !waiting(p_node.leaf_state.load(Ordering::Acquire)) && Instant::now() < deadline {
            thread::yield_now();
        }
        assert!(
            waiting(p_node.leaf_state.load(Ordering::Acquire)),
            "evictor never blocked on P's active replay extender"
        );

        drop(c_tokens_guard);
        evictor.join().unwrap();
        inserter.join().unwrap();
    });

    assert_prefix_ownership_and_counts(&tree, &["t1", "t2"]);
    tree.evict_tenant(&tenant("t2"), 0);
    assert_prefix_ownership_and_counts(&tree, &["t1", "t2"]);
    assert_eq!(tree.tenant_token_size(&tenant("t1")), 2 * PAGE_SIZE);
    assert_eq!(
        tree.match_prefix_with_counts(&pc).matched_token_count,
        2 * PAGE_SIZE
    );
}

#[test]
fn evict_by_size_waits_for_in_flight_insert_tokens_extension() {
    let tree = TokenTree::new();
    let sentinel = make_tokens(344_000, 1);
    let p = make_tokens(344_100, 1);
    let x = make_tokens(344_200, 1);
    let mut px = p.clone();
    px.extend(&x);
    let keeper = make_tokens(344_300, 1);
    let keeper2 = make_tokens(344_400, 1);

    tree.insert_tokens(&sentinel, "t0");
    tree.insert_tokens(&p, "t1");
    tree.insert_tokens(&keeper, "t2");
    tree.insert_tokens(&keeper2, "t2");
    let (_, sentinel_node) = root_child_for(&tree, &sentinel);
    let (_, p_node) = root_child_for(&tree, &p);
    let x_key = page_key_of(&x, PAGE_SIZE);
    let ts_before = *p_node.tenant_last_access_time.get("t1").expect("t1 on P");
    let done = AtomicBool::new(false);

    thread::scope(|scope| {
        let sentinel_guard = tree.tenant_token_count.get_mut("t0").expect("t0 size row");
        let evictor = scope.spawn(|| {
            tree.evict_tenant_by_size(2 * PAGE_SIZE);
            done.store(true, Ordering::Release);
        });
        let deadline = Instant::now() + Duration::from_secs(2);
        while !done.load(Ordering::Acquire) && Instant::now() < deadline {
            if sentinel_node.leaf_state.load(Ordering::Acquire) & LEAF_EVICTING != 0 {
                break;
            }
            thread::yield_now();
        }
        assert!(
            sentinel_node.leaf_state.load(Ordering::Acquire) & LEAF_EVICTING != 0,
            "evictor never locked sentinel before pausing on t0 size row"
        );

        let x_slot = p_node.children.entry(x_key);
        let inserter = scope.spawn(|| tree.insert_tokens(&px, "t1"));
        let deadline = Instant::now() + Duration::from_secs(2);
        while p_node
            .tenant_last_access_time
            .get("t1")
            .is_some_and(|ts| *ts == ts_before)
            && Instant::now() < deadline
        {
            thread::yield_now();
        }
        assert!(
            p_node
                .tenant_last_access_time
                .get("t1")
                .is_some_and(|ts| *ts > ts_before),
            "inserter never touched P before parking on X"
        );

        drop(sentinel_guard);
        let waiting = |s: u32| s & LEAF_EVICTING != 0 && s & !LEAF_EVICTING != 0;
        let deadline = Instant::now() + Duration::from_secs(2);
        while !waiting(p_node.leaf_state.load(Ordering::Acquire)) && Instant::now() < deadline {
            thread::yield_now();
        }
        assert!(
            waiting(p_node.leaf_state.load(Ordering::Acquire)),
            "evictor never waited on P's in-flight extension guard"
        );
        drop(x_slot);
        inserter.join().unwrap();
        evictor.join().unwrap();
    });

    assert_prefix_ownership_and_counts(&tree, &["t0", "t1", "t2"]);
    assert_eq!(tree.tenant_token_size(&tenant("t1")), 2 * PAGE_SIZE);
    assert_eq!(
        tree.match_prefix_with_counts(&px).matched_token_count,
        2 * PAGE_SIZE
    );
}

#[test]
fn concurrent_leaf_extensions_and_evictions_preserve_tree_invariants() {
    use std::sync::Barrier;

    let tenants = ["t0", "t1", "t2"];
    let barrier = Barrier::new(4);

    for round in 0..40u32 {
        let tree = TokenTree::new();
        let base = 350_000 + round * 1_000;
        let p = make_tokens(base, 1);
        let mut px = p.clone();
        px.extend(make_tokens(base + 100, 1));
        let mut pyz = p.clone();
        pyz.extend(make_tokens(base + 200, 2));
        let mut py = p.clone();
        py.extend(make_tokens(base + 200, 1));
        let mut pyw = py.clone();
        pyw.extend(make_tokens(base + 400, 1));

        tree.insert_tokens(&p, "t0");
        tree.insert_tokens(&p, "t1");
        tree.insert_tokens(&pyz, "t2");
        let anchor_pages = 4;
        for (idx, name) in tenants.iter().enumerate() {
            let anchor = make_tokens(base + 600 + (idx as u32) * 100, anchor_pages);
            tree.insert_tokens(&anchor, name);
        }

        let floor = anchor_pages * PAGE_SIZE;
        thread::scope(|scope| {
            scope.spawn(|| {
                barrier.wait();
                tree.insert_tokens(&px, "t0");
                tree.insert_tokens(&py, "t1");
            });
            scope.spawn(|| {
                barrier.wait();
                tree.match_and_insert(&pyw, "t1");
                tree.insert_tokens(&pyz, "t0");
            });
            scope.spawn(|| {
                barrier.wait();
                tree.evict_tenant_by_size(3 * floor + PAGE_SIZE);
                tree.evict_tenant(&tenant("t0"), floor);
            });
            scope.spawn(|| {
                barrier.wait();
                tree.evict_tenant(&tenant("t1"), floor);
                tree.evict_tenant_by_size(3 * floor);
            });
        });

        assert_prefix_ownership_and_counts(&tree, &tenants);

        if round % 4 == 0 {
            thread::scope(|scope| {
                scope.spawn(|| {
                    tree.insert_tokens(&px, "t2");
                    tree.insert_tokens(&pyw, "t2");
                });
                scope.spawn(|| tree.remove_tenant_all(&tenant("t2")));
            });
            assert_prefix_ownership(&tree);
        }
    }
}

#[test]
fn remove_tenant_all_queues_parent_snapshot_across_concurrent_splits() {
    let full = make_tokens(345_000, 7);

    let tree = TokenTree::new();
    tree.insert_tokens(&full, "t1");
    tree.insert_tokens(&full, "t2");

    let pass_state = Cell::new(1usize);

    tree.remove_tenant_all_inner(
        &tenant("t1"),
        |pass| {
            pass_state.set(pass);
            let split_page = match pass {
                1 => Some(5),
                2 => Some(3),
                3 => Some(1),
                _ => None,
            };
            if let Some(pages) = split_page {
                tree.insert_tokens(&full[..pages * PAGE_SIZE], "t2");
            }
        },
        || {
            let split_page = match pass_state.get() {
                1 => Some(6),
                2 => Some(4),
                3 => Some(2),
                _ => None,
            };
            if let Some(pages) = split_page {
                tree.insert_tokens(&full[..pages * PAGE_SIZE], "t2");
            }
        },
        |_| {},
    );

    assert_eq!(
        tree.tenant_token_size(&tenant("t1")),
        0,
        "t1 retained ancestor tokens after splits between removal and parent lookup"
    );
    assert_eq!(reachable_tokens(&tree, "t1"), 0);
    assert_prefix_ownership_and_counts(&tree, &["t1", "t2"]);
}

#[test]
fn remove_tenant_all_waits_for_guarded_credit_on_split_prefix() {
    let full = make_tokens(345_000, 2);
    let tree = TokenTree::new();

    tree.insert_tokens(&full, "t1");
    tree.insert_tokens(&full, "t2");

    let in_collect = AtomicBool::new(false);
    let resume_purge = AtomicBool::new(false);
    let in_credit = AtomicBool::new(false);
    let release_credit = AtomicBool::new(false);

    thread::scope(|scope| {
        let _resume_guard = ReleaseFlag(&resume_purge);
        let _release_guard = ReleaseFlag(&release_credit);
        let purger = scope.spawn(|| {
            tree.remove_tenant_all_inner(
                &tenant("t1"),
                |pass| {
                    if pass == 1 {
                        in_collect.store(true, Ordering::Release);
                        while !resume_purge.load(Ordering::Acquire) {
                            thread::yield_now();
                        }
                    }
                },
                || {},
                |_| {},
            );
        });

        let deadline = Instant::now() + Duration::from_secs(2);
        while !in_collect.load(Ordering::Acquire) && Instant::now() < deadline {
            thread::yield_now();
        }
        assert!(
            in_collect.load(Ordering::Acquire),
            "purge never paused after pass-1 collection"
        );

        tree.evict_tenant(&tenant("t1"), 0);

        let inserter = scope.spawn(|| {
            let t1 = intern_tenant("t1");
            let (added, _) = TokenTree::insert_from(
                ExtendGuard::unlocked(Arc::clone(&tree.root)),
                &full[..PAGE_SIZE],
                t1.clone(),
                next_timestamp(),
                false,
                PAGE_SIZE,
                |added| {
                    in_credit.store(true, Ordering::Release);
                    while !release_credit.load(Ordering::Acquire) {
                        thread::yield_now();
                    }
                    tree.add_tenant_tokens(t1.clone(), added);
                },
            );
            assert_eq!(added, PAGE_SIZE);
        });

        let deadline = Instant::now() + Duration::from_secs(2);
        while !in_credit.load(Ordering::Acquire) && Instant::now() < deadline {
            thread::yield_now();
        }
        assert!(
            in_credit.load(Ordering::Acquire),
            "inserter never paused inside guarded credit"
        );

        let (_, prefix_node) = root_child_for(&tree, &full[..PAGE_SIZE]);
        resume_purge.store(true, Ordering::Release);

        let deadline = Instant::now() + Duration::from_secs(2);
        while Instant::now() < deadline {
            let state = prefix_node.leaf_state.load(Ordering::Acquire);
            if state & LEAF_EVICTING != 0 && (state & !LEAF_EVICTING) > 0 {
                break;
            }
            thread::yield_now();
        }
        let state = prefix_node.leaf_state.load(Ordering::Acquire);
        assert!(
            state & LEAF_EVICTING != 0 && (state & !LEAF_EVICTING) > 0,
            "purge never serialized behind split prefix leaf guard (state={state:#x})"
        );

        release_credit.store(true, Ordering::Release);
        inserter.join().unwrap();
        purger.join().unwrap();
    });

    assert_eq!(tree.tenant_token_size(&tenant("t1")), 0);
    assert_eq!(reachable_tokens(&tree, "t1"), 0);
    assert_prefix_ownership_and_counts(&tree, &["t1", "t2"]);
}

#[test]
fn remove_tenant_all_queues_parent_of_stripped_node_and_waits_for_its_credit() {
    let small = make_tokens(350_000, 2);
    let big = make_tokens(351_000, 3);
    let tree = TokenTree::new();
    tree.insert_tokens(&small, "t1");
    tree.insert_tokens(&small, "t2");
    tree.insert_tokens(&big, "t1");
    tree.insert_tokens(&big, "t2");
    tree.insert_tokens(&small, "t1");

    let in_collect = AtomicBool::new(false);
    let resume_purge = AtomicBool::new(false);
    let in_credit = AtomicBool::new(false);
    let release_credit = AtomicBool::new(false);

    thread::scope(|scope| {
        let _resume_guard = ReleaseFlag(&resume_purge);
        let _release_guard = ReleaseFlag(&release_credit);
        let purger = scope.spawn(|| {
            tree.remove_tenant_all_inner(
                &tenant("t1"),
                |pass| {
                    if pass == 1 {
                        in_collect.store(true, Ordering::Release);
                        while !resume_purge.load(Ordering::Acquire) {
                            thread::yield_now();
                        }
                    }
                },
                || {},
                |_| {},
            );
        });

        let deadline = Instant::now() + Duration::from_secs(2);
        while !in_collect.load(Ordering::Acquire) && Instant::now() < deadline {
            thread::yield_now();
        }
        assert!(
            in_collect.load(Ordering::Acquire),
            "purge never paused after pass-1 collection"
        );

        tree.evict_tenant(&tenant("t1"), 2 * PAGE_SIZE);

        let inserter = scope.spawn(|| {
            let t1 = intern_tenant("t1");
            let (added, _) = TokenTree::insert_from(
                ExtendGuard::unlocked(Arc::clone(&tree.root)),
                &big[..2 * PAGE_SIZE],
                t1.clone(),
                next_timestamp(),
                false,
                PAGE_SIZE,
                |added| {
                    in_credit.store(true, Ordering::Release);
                    while !release_credit.load(Ordering::Acquire) {
                        thread::yield_now();
                    }
                    tree.add_tenant_tokens(t1.clone(), added);
                },
            );
            assert_eq!(added, 2 * PAGE_SIZE);
        });

        let deadline = Instant::now() + Duration::from_secs(2);
        while !in_credit.load(Ordering::Acquire) && Instant::now() < deadline {
            thread::yield_now();
        }
        assert!(
            in_credit.load(Ordering::Acquire),
            "inserter never paused inside guarded credit"
        );

        tree.insert_tokens(&small[..PAGE_SIZE], "t2");
        let (_, prefix_node) = root_child_for(&tree, &big[..2 * PAGE_SIZE]);
        resume_purge.store(true, Ordering::Release);

        let deadline = Instant::now() + Duration::from_secs(2);
        while Instant::now() < deadline {
            let state = prefix_node.leaf_state.load(Ordering::Acquire);
            if state & LEAF_EVICTING != 0 && (state & !LEAF_EVICTING) > 0 {
                break;
            }
            thread::yield_now();
        }
        let state = prefix_node.leaf_state.load(Ordering::Acquire);
        assert!(
            state & LEAF_EVICTING != 0 && (state & !LEAF_EVICTING) > 0,
            "purge never serialized behind big prefix leaf guard (state={state:#x})"
        );

        release_credit.store(true, Ordering::Release);
        inserter.join().unwrap();
        purger.join().unwrap();
    });

    assert_eq!(tree.tenant_token_size(&tenant("t1")), 0);
    assert_eq!(reachable_tokens(&tree, "t1"), 0);
    assert_prefix_ownership_and_counts(&tree, &["t1", "t2"]);
}

#[test]
fn remove_tenant_all_purges_ancestors_across_concurrent_splits() {
    let full = make_tokens(345_000, 7);

    let tree = TokenTree::new();
    for pages in [1, 3, 5, 7] {
        tree.insert_tokens(&full[..pages * PAGE_SIZE], "t1");
    }
    let mut passes = 0usize;
    tree.remove_tenant_all_inner(
        &tenant("t1"),
        |pass| {
            passes = pass;
            if let Some(&split_pages) = [6usize, 4, 2].get(pass - 1) {
                tree.insert_tokens(&full[..split_pages * PAGE_SIZE], "t2");
            }
        },
        || {},
        |_| {},
    );
    assert_eq!(
        tree.tenant_token_size(&tenant("t1")),
        0,
        "t1 retained ancestor tokens after splits across passes (passes={passes})"
    );
    assert_eq!(reachable_tokens(&tree, "t1"), 0);
    assert_prefix_ownership_and_counts(&tree, &["t1", "t2"]);

    let tree = TokenTree::new();
    for pages in [1, 3, 5, 7] {
        tree.insert_tokens(&full[..pages * PAGE_SIZE], "t1");
    }
    let mut passes = 0usize;
    tree.remove_tenant_all_inner(
        &tenant("t1"),
        |pass| {
            passes = pass;
            if pass == 1 {
                for split_pages in [6, 4, 2] {
                    tree.insert_tokens(&full[..split_pages * PAGE_SIZE], "t2");
                }
            }
        },
        || {},
        |_| {},
    );
    assert_eq!(
        passes, 1,
        "queued parents should purge the whole chain in one pass"
    );
    assert_eq!(tree.tenant_token_size(&tenant("t1")), 0);
    assert_eq!(reachable_tokens(&tree, "t1"), 0);
    assert_prefix_ownership_and_counts(&tree, &["t1", "t2"]);
}

#[test]
fn remove_tenant_all_full_walk_checks_parent_once_in_linear_time() {
    let tree = TokenTree::new();
    let parent = make_tokens(346_000, 1);
    let children = 256usize;
    for i in 0..children {
        let mut seq = parent.clone();
        seq.extend(make_tokens(347_000 + (i as u32) * 32, 1));
        tree.insert_tokens(&seq, "t1");
        tree.insert_tokens(&seq, "t2");
    }
    tree.add_tenant_tokens(intern_tenant("t1"), PAGE_SIZE);

    CHILD_TENANT_CHECKS.with(|n| n.set(0));
    tree.remove_tenant_all(&tenant("t1"));
    let checks = CHILD_TENANT_CHECKS.with(|n| n.get());

    assert_eq!(
        reachable_tokens(&tree, "t1"),
        0,
        "t1 must be removed from parent and all children"
    );
    assert_eq!(
        tree.tenant_token_size(&tenant("t2")),
        (children + 1) * PAGE_SIZE
    );
    assert!(
        checks <= children,
        "full-walk purge performed {checks} child tenant checks for {children} children (expected <= {children})"
    );
    assert_prefix_ownership(&tree);

    let tree = TokenTree::new();
    let parent = make_tokens(356_000, 1);
    let split_children = 64usize;
    let mut split_prefixes = Vec::with_capacity(split_children);
    for i in 0..split_children {
        let mut seq = parent.clone();
        seq.extend(make_tokens(357_000 + (i as u32) * 64, 2));
        tree.insert_tokens(&seq, "t1");
        split_prefixes.push(seq[..2 * PAGE_SIZE].to_vec());
    }
    CHILD_TENANT_CHECKS.with(|n| n.set(0));
    tree.remove_tenant_all_inner(
        &tenant("t1"),
        |pass| {
            if pass == 1 {
                for prefix in &split_prefixes {
                    tree.insert_tokens(prefix, "t2");
                }
            }
        },
        || {},
        |_| {},
    );
    let split_checks = CHILD_TENANT_CHECKS.with(|n| n.get());
    assert_eq!(tree.tenant_token_size(&tenant("t1")), 0);
    assert_eq!(reachable_tokens(&tree, "t1"), 0);
    assert!(
        split_checks <= 2 * split_children + 1,
        "split-parent purge performed {split_checks} child tenant checks for {split_children} split children (expected <= {})",
        2 * split_children + 1
    );
    assert_prefix_ownership_and_counts(&tree, &["t1", "t2"]);
}

#[test]
fn remove_tenant_all_deduplicates_unowned_ancestor_hops_in_linear_time() {
    let tree = TokenTree::new();
    let depth = 64usize;
    let split_children = 64usize;
    let common_prefix = make_tokens(366_000, depth);
    for d in 1..=depth {
        tree.insert_tokens(&common_prefix[..d * PAGE_SIZE], "t1");
    }
    let mut split_prefixes = Vec::with_capacity(split_children);
    for i in 0..split_children {
        let mut seq = common_prefix.clone();
        seq.extend(make_tokens(370_000 + (i as u32) * 64, 2));
        tree.insert_tokens(&seq, "t1");
        split_prefixes.push(seq[..(depth + 1) * PAGE_SIZE].to_vec());
    }

    PURGE_ANCESTOR_HOPS.with(|n| n.set(0));
    let removed_leaves = Cell::new(0usize);
    tree.remove_tenant_all_inner(
        &tenant("t1"),
        |pass| {
            if pass == 1 {
                for prefix in &split_prefixes {
                    tree.insert_tokens(prefix, "t2");
                }
            }
        },
        || {
            let count = removed_leaves.get() + 1;
            removed_leaves.set(count);
            if count == split_children {
                tree.evict_tenant(&tenant("t1"), 0);
            }
        },
        |_| {},
    );
    let hops = PURGE_ANCESTOR_HOPS.with(|n| n.get());

    assert_eq!(tree.tenant_token_size(&tenant("t1")), 0);
    assert_eq!(reachable_tokens(&tree, "t1"), 0);
    assert!(
        hops <= 4 * (split_children + depth),
        "purge performed {hops} ancestor hops for {split_children} siblings under {depth} unowned ancestors (expected <= {})",
        4 * (split_children + depth)
    );
    assert_prefix_ownership_and_counts(&tree, &["t1", "t2"]);
}

#[test]
fn remove_tenant_all_queues_detached_grandparent_after_concurrent_eviction() {
    let full = make_tokens(348_000, 1)[..7].to_vec();
    let tree = TokenTree::with_config(1, EvictionPolicy::Lru);
    tree.insert_tokens(&full, "t1");

    let pass_state = Cell::new(1usize);
    let evicted_pass = Cell::new(0usize);
    let parent_node: std::cell::RefCell<Option<NodeRef>> = std::cell::RefCell::new(None);

    tree.remove_tenant_all_inner(
        &tenant("t1"),
        |pass| {
            pass_state.set(pass);
            let n = match pass {
                1 => 7,
                2 => 5,
                3 => 3,
                _ => return,
            };
            tree.insert_tokens(&full[..n - 1], "t2");
            tree.insert_tokens(&full[..n - 2], "t2");
            tree.evict_tenant(&tenant("t2"), 0);
            let gp = Arc::clone(
                tree.root
                    .children
                    .get(&page_key_of(&full[..1], 1))
                    .expect("grandparent node")
                    .value(),
            );
            let parent = Arc::clone(
                gp.children
                    .get(&page_key_of(&full[n - 2..n - 1], 1))
                    .expect("parent node")
                    .value(),
            );
            assert!(parent.tenant_last_access_time.contains_key("t1"));
            parent_node.replace(Some(parent));
        },
        || {
            let pass = pass_state.get();
            if evicted_pass.get() == pass {
                return;
            }
            evicted_pass.set(pass);
            let n = match pass {
                1 => 7,
                2 => 5,
                3 => 3,
                _ => return,
            };
            tree.evict_tenant(&tenant("t1"), n - 2);
            assert_eq!(
                tree.tenant_token_size(&tenant("t1")),
                n - 2,
                "concurrent eviction must strip parent before cleanup"
            );
            let parent = parent_node.borrow().clone().expect("tracked parent node");
            assert!(
                !parent.tenant_last_access_time.contains_key("t1"),
                "parent must lose t1 ownership before cleanup resumes"
            );
        },
        |_| {},
    );

    assert!(evicted_pass.get() >= 1);

    assert_eq!(
        tree.tenant_token_size(&tenant("t1")),
        0,
        "t1 retained grandparent token after cleanup detached parent"
    );
    assert_eq!(reachable_tokens(&tree, "t1"), 0);
    assert_prefix_ownership_and_counts(&tree, &["t1", "t2"]);
}

#[test]
fn remove_tenant_all_does_not_abandon_leaf_when_concurrent_insert_credit_is_delayed() {
    let seq_a = make_tokens(349_000, 1);
    let seq_b = (350_000u32..350_200)
        .map(|seed| make_tokens(seed, 2))
        .find(|cand| {
            let probe = TokenTree::new();
            probe.insert_tokens(&seq_a, "t1");
            probe.insert_tokens(cand, "t1");
            let mut nodes = Vec::new();
            TokenTree::collect_tenant_nodes(&probe.root, &tenant("t1"), &mut nodes);
            nodes.last().is_some_and(|n| n.token_len() == 2 * PAGE_SIZE)
        })
        .expect("find B popped before A");

    let tree = TokenTree::new();
    tree.insert_tokens(&seq_a, "t1");
    let in_credit = AtomicBool::new(false);
    let release_credit = AtomicBool::new(false);

    thread::scope(|scope| {
        let _release_guard = ReleaseFlag(&release_credit);
        let inserter = scope.spawn(|| {
            let t1 = intern_tenant("t1");
            let (added, _) = TokenTree::insert_from(
                ExtendGuard::unlocked(Arc::clone(&tree.root)),
                &seq_b,
                t1.clone(),
                next_timestamp(),
                false,
                PAGE_SIZE,
                |added| {
                    in_credit.store(true, Ordering::Release);
                    while !release_credit.load(Ordering::Acquire) {
                        thread::yield_now();
                    }
                    tree.add_tenant_tokens(t1.clone(), added);
                },
            );
            assert_eq!(added, 2 * PAGE_SIZE);
        });

        let deadline = Instant::now() + Duration::from_secs(2);
        while !in_credit.load(Ordering::Acquire) && Instant::now() < deadline {
            thread::yield_now();
        }
        assert!(
            in_credit.load(Ordering::Acquire),
            "inserter never reached credit under leaf guard"
        );

        let (_, b_node) = root_child_for(&tree, &seq_b);
        let purger = scope.spawn(|| tree.remove_tenant_all(&tenant("t1")));

        let deadline = Instant::now() + Duration::from_secs(2);
        while Instant::now() < deadline {
            let state = b_node.leaf_state.load(Ordering::Acquire);
            if state & LEAF_EVICTING != 0 && (state & !LEAF_EVICTING) > 0 {
                break;
            }
            thread::yield_now();
        }
        let state = b_node.leaf_state.load(Ordering::Acquire);
        assert!(
            state & LEAF_EVICTING != 0 && (state & !LEAF_EVICTING) > 0,
            "purge never serialized behind B's leaf guard (state={state:#x})"
        );

        release_credit.store(true, Ordering::Release);
        inserter.join().unwrap();
        purger.join().unwrap();
    });

    assert_eq!(tree.tenant_token_size(&tenant("t1")), 0);
    assert_eq!(reachable_tokens(&tree, "t1"), 0);
    assert_eq!(
        tree.match_prefix_with_counts(&seq_a).matched_token_count,
        0,
        "originally collected leaf A must not survive purge"
    );
    assert_prefix_ownership_and_counts(&tree, &["t1"]);
}

#[test]
fn remove_tenant_all_queues_parent_snapshot_after_zero_token_removal() {
    let full = make_tokens(361_000, 1)[..4].to_vec();
    let tree = TokenTree::with_config(1, EvictionPolicy::Lru);
    tree.insert_tokens(&full, "t1");
    tree.insert_tokens(&full, "t2");

    tree.remove_tenant_all_inner(
        &tenant("t1"),
        |pass| {
            if let Some(&n) = [3usize, 2, 1].get(pass - 1) {
                tree.insert_tokens(&full[..n], "t2");
                tree.evict_tenant(&tenant("t1"), n);
            }
        },
        || {},
        |_| {},
    );

    assert_eq!(
        tree.tenant_token_size(&tenant("t1")),
        0,
        "t1 retained prefix tokens after zero-token suffix removals"
    );
    assert_eq!(reachable_tokens(&tree, "t1"), 0);
    assert_prefix_ownership_and_counts(&tree, &["t1", "t2"]);

    let full7 = make_tokens(362_000, 1)[..7].to_vec();
    let tree = TokenTree::with_config(1, EvictionPolicy::Lru);
    tree.insert_tokens(&full7, "t1");
    tree.insert_tokens(&full7, "t2");

    tree.remove_tenant_all_inner(
        &tenant("t1"),
        |pass| {
            if let Some(&n) = [7usize, 5, 3].get(pass - 1) {
                tree.insert_tokens(&full7[..n - 1], "t2");
                tree.insert_tokens(&full7[..n - 2], "t2");
                tree.evict_tenant(&tenant("t1"), n - 2);
            }
        },
        || {},
        |_| {},
    );

    assert_eq!(
        tree.tenant_token_size(&tenant("t1")),
        0,
        "t1 retained grandparent token after multi-level concurrent strip"
    );
    assert_eq!(reachable_tokens(&tree, "t1"), 0);
    assert_prefix_ownership_and_counts(&tree, &["t1", "t2"]);
}

#[test]
fn match_and_insert_with_hash_retains_leaf_guard_through_record_hash() {
    for (label, preinsert_t1, select_tenant) in [
        ("empty_tree_insert_from", false, "t1"),
        ("replay_fast_path", true, "t1"),
        ("replay_slow_path", true, "t2"),
    ] {
        let path = make_tokens(360_000, 1);
        let hash = crate::hash_token_path(&path);
        let tree = TokenTree::new();
        if preinsert_t1 {
            tree.insert_tokens(&path, "t1");
        }

        let in_before_record = AtomicBool::new(false);
        let release_record = AtomicBool::new(false);
        let evictor_done = AtomicBool::new(false);
        let mut serialized = false;

        thread::scope(|scope| {
            let _release_guard = ReleaseFlag(&release_record);
            let inserter = scope.spawn(|| {
                tree.match_and_insert_inner(
                    &path,
                    Some(hash),
                    &mut |_| Some(select_tenant),
                    || {
                        in_before_record.store(true, Ordering::Release);
                        while !release_record.load(Ordering::Acquire) {
                            thread::yield_now();
                        }
                    },
                );
            });

            let deadline = Instant::now() + Duration::from_secs(2);
            while !in_before_record.load(Ordering::Acquire) && Instant::now() < deadline {
                thread::yield_now();
            }
            assert!(
                in_before_record.load(Ordering::Acquire),
                "{label}: inserter never paused before record_hash"
            );

            let (_, original_leaf) = root_child_for(&tree, &path);
            let evictor = scope.spawn(|| {
                tree.evict_tenant_by_size(0);
                tree.insert_tokens_with_hash(&path, "t3", hash);
                evictor_done.store(true, Ordering::Release);
            });

            let deadline = Instant::now() + Duration::from_secs(2);
            while Instant::now() < deadline {
                let state = original_leaf.leaf_state.load(Ordering::Acquire);
                if (state & LEAF_EVICTING != 0 && (state & !LEAF_EVICTING) > 0)
                    || evictor_done.load(Ordering::Acquire)
                {
                    break;
                }
                thread::yield_now();
            }
            let state = original_leaf.leaf_state.load(Ordering::Acquire);
            serialized = state & LEAF_EVICTING != 0 && (state & !LEAF_EVICTING) > 0;

            release_record.store(true, Ordering::Release);
            inserter.join().unwrap();
            evictor.join().unwrap();
        });

        tree.insert_tokens_with_hash(&path, "t3", hash);
        let entry = tree.entry_by_hash(hash);
        assert!(
            entry.is_some(),
            "{label}: live replacement hash mapping was overwritten by detached leaf"
        );
        let (recorded_path, tenants) = entry.unwrap();
        assert_eq!(recorded_path, path);
        assert!(tenants.iter().any(|(t, _)| t.as_ref() == "t3"));
        assert!(
            tree.insert_tenant_by_hash(hash, "t4"),
            "{label}: insert_tenant_by_hash must resolve live replacement"
        );
        assert_hashes_name_live_nodes(&tree);
        assert_prefix_ownership_and_counts(&tree, &["t1", "t2", "t3", "t4"]);
        assert!(
            serialized,
            "{label}: eviction did not serialize behind terminal leaf guard before record_hash"
        );
    }

    let path = make_tokens(363_000, 1);
    let tree = TokenTree::new();
    tree.insert_tokens(&path, "t1");
    let (_, end) = TokenTree::insert_from(
        ExtendGuard::unlocked(Arc::clone(&tree.root)),
        &path,
        intern_tenant("t1"),
        next_timestamp(),
        false,
        PAGE_SIZE,
        |_| {},
    );
    let end = end.expect("terminal node returned for existing path");
    assert_eq!(
        end.leaf_state.load(Ordering::Acquire),
        1,
        "insert_from must return locked terminal Continue guard for hash registration"
    );
    let node_ref = Arc::clone(&end);
    drop(end);
    assert_eq!(node_ref.leaf_state.load(Ordering::Acquire), 0);
}

#[test]
fn remove_tenant_all_retries_collection_after_broken_parent_link() {
    let full = make_tokens(364_000, 1)[..10].to_vec();
    let tree = TokenTree::with_config(1, EvictionPolicy::Lru);
    tree.insert_tokens(&full, "t1");

    let mut passes = 0usize;
    tree.remove_tenant_all_inner(
        &tenant("t1"),
        |pass| {
            passes = pass;
            if let Some(&n) = [10usize, 7, 4].get(pass - 1) {
                tree.insert_tokens(&full[..n - 1], "t2");
                tree.insert_tokens(&full[..n - 2], "t2");
                tree.insert_tokens(&full[..n - 3], "t2");
                tree.evict_tenant(&tenant("t1"), n - 3);
            }
        },
        || {
            tree.evict_tenant(&tenant("t2"), 0);
        },
        |_| {},
    );

    assert_eq!(
        tree.tenant_token_size(&tenant("t1")),
        0,
        "t1 retained tokens after broken parent link across passes (passes={passes})"
    );
    assert_eq!(reachable_tokens(&tree, "t1"), 0);
    assert_prefix_ownership_and_counts(&tree, &["t1", "t2"]);

    let full10 = make_tokens(365_000, 1)[..10].to_vec();
    let tree = TokenTree::with_config(1, EvictionPolicy::Lru);
    tree.insert_tokens(&full10, "t1");

    tree.remove_tenant_all_inner(
        &tenant("t1"),
        |pass| {
            if let Some(&n) = [10usize, 7, 4].get(pass - 1) {
                tree.insert_tokens(&full10[..n - 1], "t2");
                tree.insert_tokens(&full10[..n - 2], "t2");
                tree.insert_tokens(&full10[..n - 3], "t2");
                tree.evict_tenant(&tenant("t1"), n - 3);
                tree.evict_tenant(&tenant("t2"), 0);
            }
        },
        || {},
        |_| {},
    );

    assert_eq!(
        tree.tenant_token_size(&tenant("t1")),
        0,
        "t1 retained tokens when parent link expired before removal snapshot"
    );
    assert_eq!(reachable_tokens(&tree, "t1"), 0);
    assert_prefix_ownership_and_counts(&tree, &["t1", "t2"]);
}

#[test]
fn remove_tenant_all_walks_parent_of_detached_pending_node() {
    let full = make_tokens(380_000, 1)[..8].to_vec();
    let other = make_tokens(381_000, 1)[..1].to_vec();
    let tree = TokenTree::with_config(1, EvictionPolicy::Lru);
    tree.insert_tokens(&full[..1], "t1");
    tree.insert_tokens(&full, "t1");
    tree.insert_tokens(&other, "t1");

    let mut passes = 0usize;
    let removals = Cell::new(0usize);
    tree.remove_tenant_all_inner(
        &tenant("t1"),
        |pass| {
            passes = pass;
            if pass == 1 {
                tree.insert_tokens(&full[..7], "t2");
                tree.insert_tokens(&full[..6], "t2");
                tree.evict_tenant(&tenant("t2"), 0);
            }
        },
        || {
            let count = removals.get() + 1;
            removals.set(count);
            if count == 2 {
                let remaining = tree.tenant_token_size(&tenant("t1"));
                tree.evict_tenant(&tenant("t1"), remaining - 1);
            }
        },
        |_| {},
    );

    assert_eq!(
        passes, 1,
        "detached pending node must still walk its parent in pass 1"
    );
    assert_eq!(tree.tenant_token_size(&tenant("t1")), 0);
    assert_eq!(reachable_tokens(&tree, "t1"), 0);
    assert_prefix_ownership_and_counts(&tree, &["t1", "t2"]);

    let full2 = make_tokens(382_000, 1)[..9].to_vec();
    let other2 = make_tokens(383_000, 1)[..1].to_vec();
    let tree = TokenTree::with_config(1, EvictionPolicy::Lru);
    tree.insert_tokens(&full2[..1], "t1");
    tree.insert_tokens(&full2, "t1");
    tree.insert_tokens(&other2, "t1");

    let mut passes = 0usize;
    let removals = Cell::new(0usize);
    tree.remove_tenant_all_inner(
        &tenant("t1"),
        |pass| {
            passes = pass;
            if pass == 1 {
                tree.insert_tokens(&full2[..8], "t2");
                tree.insert_tokens(&full2[..7], "t2");
                tree.insert_tokens(&full2[..6], "t2");
                tree.evict_tenant(&tenant("t2"), 0);
            }
        },
        || {
            let count = removals.get() + 1;
            removals.set(count);
            if count == 2 {
                let remaining = tree.tenant_token_size(&tenant("t1"));
                tree.evict_tenant(&tenant("t1"), remaining - 2);
            }
        },
        |_| {},
    );

    assert_eq!(passes, 2);
    assert_eq!(tree.tenant_token_size(&tenant("t1")), 0);
    assert_eq!(reachable_tokens(&tree, "t1"), 0);
    assert_prefix_ownership_and_counts(&tree, &["t1", "t2"]);
}

#[test]
fn remove_tenant_all_recognizes_shrinking_reachable_ownership_with_deferred_eviction_debit() {
    let full = make_tokens(384_000, 1)[..7].to_vec();
    let tree = TokenTree::with_config(1, EvictionPolicy::Lru);
    tree.insert_tokens(&full, "t1");
    tree.insert_tokens(&full, "t2");

    let mut other = Vec::with_capacity(128);
    for i in 0..128u32 {
        other.push(410_000 + i);
        tree.insert_tokens(&other, "other");
    }

    let paused = AtomicUsize::new(0);
    let allow = AtomicUsize::new(0);
    let abort = AtomicBool::new(false);
    let mut passes = 0usize;
    let mut reachable_before_debit = usize::MAX;
    let mut counted_before_debit = 0usize;

    let wait_for_pause = |target: usize| {
        let deadline = Instant::now() + Duration::from_secs(2);
        while paused.load(Ordering::Acquire) < target && Instant::now() < deadline {
            thread::yield_now();
        }
        assert_eq!(
            paused.load(Ordering::Acquire),
            target,
            "evictor never reached pause {target}"
        );
    };

    PURGE_COLLECT_VISITS.with(|n| n.set(0));
    thread::scope(|scope| {
        let _abort_guard = ReleaseFlag(&abort);
        let evictor = scope.spawn(|| {
            tree.evict_tenant_inner(
                &tenant("t1"),
                1,
                || {
                    let step_num = paused.fetch_add(1, Ordering::AcqRel) + 1;
                    while allow.load(Ordering::Acquire) < step_num && !abort.load(Ordering::Acquire)
                    {
                        thread::yield_now();
                    }
                },
                || {},
            );
        });

        wait_for_pause(1);

        tree.remove_tenant_all_inner(
            &tenant("t1"),
            |pass| {
                passes = pass;
                let Some(&n) = [7usize, 5, 3].get(pass - 1) else {
                    return;
                };
                tree.insert_tokens(&full[..n - 2], "t2");
                allow.store(pass, Ordering::Release);
                wait_for_pause(pass + 1);
                tree.insert_tokens(&full[..n - 1], "t2");
                tree.evict_tenant(&tenant("t2"), n - 2);
            },
            || {},
            |_| {},
        );

        reachable_before_debit = reachable_tokens(&tree, "t1");
        counted_before_debit = tree.tenant_token_size(&tenant("t1"));
        allow.store(usize::MAX, Ordering::Release);
        evictor.join().unwrap();
    });
    assert_eq!(paused.load(Ordering::Acquire), 4);
    let visits = PURGE_COLLECT_VISITS.with(|n| n.get());

    assert_eq!(
        reachable_before_debit, 0,
        "t1 retained reachable tokens when eviction debit was deferred (passes={passes}, counted_before_debit={counted_before_debit})"
    );
    assert_eq!(tree.tenant_token_size(&tenant("t1")), 0);
    assert_eq!(reachable_tokens(&tree, "t1"), 0);
    assert!(
        visits < 200,
        "deferred-debit broken-link retries walked unrelated subtrees too many times ({visits} visits)"
    );
    assert_prefix_ownership_and_counts(&tree, &["t1", "t2", "other"]);
}

#[test]
fn remove_tenant_all_broken_link_retries_prune_unrelated_subtrees() {
    let k = 5usize;
    let total = 3 * k + 1;
    let full: Vec<TokenId> = (385_000..385_000 + total as u32).collect();
    let tree = TokenTree::with_config(1, EvictionPolicy::Lru);
    tree.insert_tokens(&full, "t1");

    let mut other = Vec::with_capacity(256);
    for i in 0..256u32 {
        other.push(420_000 + i);
        tree.insert_tokens(&other, "other");
    }

    PURGE_COLLECT_VISITS.with(|n| n.set(0));
    let mut passes = 0usize;
    tree.remove_tenant_all_inner(
        &tenant("t1"),
        |pass| {
            passes = pass;
            if pass <= k {
                let n = total - 3 * (pass - 1);
                tree.insert_tokens(&full[..n - 1], "t2");
                tree.insert_tokens(&full[..n - 2], "t2");
                tree.insert_tokens(&full[..n - 3], "t2");
                tree.evict_tenant(&tenant("t1"), n - 3);
            }
        },
        || {
            tree.evict_tenant(&tenant("t2"), 0);
        },
        |_| {},
    );
    let visits = PURGE_COLLECT_VISITS.with(|n| n.get());

    assert_eq!(passes, k + 1);
    assert_eq!(tree.tenant_token_size(&tenant("t1")), 0);
    assert_eq!(reachable_tokens(&tree, "t1"), 0);
    assert!(
        visits <= 4 * (k + 1),
        "broken-link progress retries walked unrelated subtrees: {visits} visits across {passes} passes"
    );
    assert_eq!(tree.tenant_token_size(&tenant("other")), 256);
    assert_prefix_ownership_and_counts(&tree, &["t1", "t2", "other"]);

    // Independent one-page `other` roots must not be re-probed on every broken-link progress retry.
    let k_wide = 8usize;
    let n_roots = 256usize;
    let total_wide = 3 * k_wide + 1;
    let full_wide: Vec<TokenId> = (385_500..385_500 + total_wide as u32).collect();
    let tree = TokenTree::with_config(1, EvictionPolicy::Lru);
    tree.insert_tokens(&full_wide, "t1");
    for i in 0..n_roots as u32 {
        tree.insert_tokens(&[420_500 + i], "other");
    }

    PURGE_COLLECT_VISITS.with(|n| n.set(0));
    PURGE_COLLECT_CHILDREN.with(|n| n.set(0));
    let mut wide_passes = 0usize;
    tree.remove_tenant_all_inner(
        &tenant("t1"),
        |pass| {
            wide_passes = pass;
            if pass <= k_wide {
                let n = total_wide - 3 * (pass - 1);
                tree.insert_tokens(&full_wide[..n - 1], "t2");
                tree.insert_tokens(&full_wide[..n - 2], "t2");
                tree.insert_tokens(&full_wide[..n - 3], "t2");
                tree.evict_tenant(&tenant("t1"), n - 3);
            }
        },
        || {
            tree.evict_tenant(&tenant("t2"), 0);
        },
        |_| {},
    );
    let wide_visits = PURGE_COLLECT_VISITS.with(|n| n.get());
    let wide_children = PURGE_COLLECT_CHILDREN.with(|n| n.get());

    assert_eq!(wide_passes, k_wide + 1);
    assert_eq!(tree.tenant_token_size(&tenant("t1")), 0);
    assert_eq!(reachable_tokens(&tree, "t1"), 0);
    assert!(
        wide_visits <= 4 * (k_wide + 1),
        "broken-link retries visited too many nodes: {wide_visits} visits"
    );
    assert!(
        wide_children <= n_roots + 6 * (k_wide + 1),
        "broken-link progress retries re-probed unrelated root children: {wide_children} checks for N={n_roots}, k={k_wide} (expected <= {})",
        n_roots + 6 * (k_wide + 1)
    );
    assert_eq!(tree.tenant_token_size(&tenant("other")), n_roots);
    assert_prefix_ownership_and_counts(&tree, &["t1", "t2", "other"]);
}

#[test]
fn remove_tenant_all_revalidates_cached_unowned_ancestor_after_skipped_leaf() {
    let a_tok: TokenId = 386_000;
    let chain: Vec<TokenId> = vec![a_tok, 386_001, 386_002, 386_003, 386_004];
    let l2_tok = (386_100u32..386_400)
        .find(|&cand| {
            let probe = TokenTree::with_config(1, EvictionPolicy::Lru);
            probe.insert_tokens(&chain[..1], "t1");
            probe.insert_tokens(&chain[..3], "t1");
            probe.insert_tokens(&chain, "t1");
            probe.insert_tokens(&[a_tok, cand], "t1");
            let mut nodes = Vec::new();
            TokenTree::collect_tenant_nodes_pruned(&probe.root, &tenant("t1"), &mut nodes);
            nodes.len() == 4
                && nodes[0].tokens_slice() == &chain[..1]
                && nodes[1].tokens_slice() == &chain[1..3]
                && nodes[2].tokens_slice() == [cand]
                && nodes[3].tokens_slice() == &chain[3..5]
        })
        .expect("find sibling leaf popped between L1 and X");

    let tree = TokenTree::with_config(1, EvictionPolicy::Lru);
    tree.insert_tokens(&chain[..1], "t1");
    tree.insert_tokens(&chain[..3], "t1");
    tree.insert_tokens(&chain, "t1");
    tree.insert_tokens(&[a_tok, l2_tok], "t1");
    tree.insert_tokens(&chain, "t2");

    let mut passes = 0usize;
    let removals = Cell::new(0usize);
    tree.remove_tenant_all_inner(
        &tenant("t1"),
        |pass| {
            passes = pass;
            if pass == 1 {
                tree.insert_tokens(&chain[..2], "t2");
                tree.insert_tokens(&chain[..4], "t2");
                tree.insert_tokens(&[a_tok, 386_999], "t1");
            }
        },
        || {
            let count = removals.get() + 1;
            removals.set(count);
            if count == 2 {
                let current = tree.tenant_token_size(&tenant("t1"));
                tree.evict_tenant(&tenant("t1"), current - 3);
                assert_eq!(reachable_tokens(&tree, "t1"), 2);
            } else if count == 4 {
                let current = tree.tenant_token_size(&tenant("t1"));
                tree.evict_tenant(&tenant("t1"), current - 1);
                assert_eq!(reachable_tokens(&tree, "t1"), 1);
            }
        },
        |_| {},
    );

    assert_eq!(
        passes, 1,
        "pending P must revalidate cached unowned hop U and requeue skipped ancestor A in pass 1"
    );
    assert_eq!(tree.tenant_token_size(&tenant("t1")), 0);
    assert_eq!(reachable_tokens(&tree, "t1"), 0);
    assert_prefix_ownership_and_counts(&tree, &["t1", "t2"]);

    let chain2: Vec<TokenId> = vec![387_000, 387_001, 387_002, 387_003, 387_004, 387_005];
    let l2_tok2 = (387_100u32..387_400)
        .find(|&cand| {
            let probe = TokenTree::with_config(1, EvictionPolicy::Lru);
            probe.insert_tokens(&chain2[..2], "t1");
            probe.insert_tokens(&chain2[..4], "t1");
            probe.insert_tokens(&chain2, "t1");
            probe.insert_tokens(&[chain2[0], chain2[1], cand], "t1");
            let mut nodes = Vec::new();
            TokenTree::collect_tenant_nodes_pruned(&probe.root, &tenant("t1"), &mut nodes);
            nodes.len() == 4
                && nodes[0].tokens_slice() == &chain2[..2]
                && nodes[1].tokens_slice() == &chain2[2..4]
                && nodes[2].tokens_slice() == [cand]
                && nodes[3].tokens_slice() == &chain2[4..6]
        })
        .expect("find sibling leaf for multi-level skipped ancestor");

    let tree = TokenTree::with_config(1, EvictionPolicy::Lru);
    tree.insert_tokens(&chain2[..2], "t1");
    tree.insert_tokens(&chain2[..4], "t1");
    tree.insert_tokens(&chain2, "t1");
    tree.insert_tokens(&[chain2[0], chain2[1], l2_tok2], "t1");
    tree.insert_tokens(&chain2, "t2");

    let mut passes = 0usize;
    let removals = Cell::new(0usize);
    tree.remove_tenant_all_inner(
        &tenant("t1"),
        |pass| {
            passes = pass;
            if pass == 1 {
                tree.insert_tokens(&chain2[..1], "t2");
                tree.insert_tokens(&chain2[..3], "t2");
                tree.insert_tokens(&chain2[..5], "t2");
                tree.insert_tokens(&[chain2[0], chain2[1], 387_999], "t1");
            }
        },
        || {
            let count = removals.get() + 1;
            removals.set(count);
            if count == 2 {
                let current = tree.tenant_token_size(&tenant("t1"));
                tree.evict_tenant(&tenant("t1"), current - 3);
                assert_eq!(reachable_tokens(&tree, "t1"), 3);
            } else if count == 4 {
                let current = tree.tenant_token_size(&tenant("t1"));
                tree.evict_tenant(&tenant("t1"), current - 2);
                assert_eq!(reachable_tokens(&tree, "t1"), 1);
            }
        },
        |_| {},
    );

    assert_eq!(
        passes, 1,
        "pending P must walk past stripped skipped ancestor A and requeue live grandparent G in pass 1"
    );
    assert_eq!(tree.tenant_token_size(&tenant("t1")), 0);
    assert_eq!(reachable_tokens(&tree, "t1"), 0);
    assert_prefix_ownership_and_counts(&tree, &["t1", "t2"]);
}

#[test]
fn remove_tenant_all_captures_edge_lengths_during_collection_across_concurrent_splits() {
    let full: Vec<TokenId> = (388_000..388_010).collect();
    let tree = TokenTree::with_config(1, EvictionPolicy::Lru);
    tree.insert_tokens(&full, "t1");
    tree.insert_tokens(&full, "t2");

    let paused = AtomicUsize::new(0);
    let allow = AtomicUsize::new(0);
    let abort = AtomicBool::new(false);
    let mut passes = 0usize;
    let mut reachable_before_debit = usize::MAX;
    let mut counted_before_debit = 0usize;

    let wait_for_pause = |target: usize| {
        let deadline = Instant::now() + Duration::from_secs(2);
        while paused.load(Ordering::Acquire) < target && Instant::now() < deadline {
            thread::yield_now();
        }
        assert_eq!(
            paused.load(Ordering::Acquire),
            target,
            "evictor never reached pause {target}"
        );
    };

    thread::scope(|scope| {
        let _abort_guard = ReleaseFlag(&abort);
        let evictor = scope.spawn(|| {
            tree.evict_tenant_inner(
                &tenant("t1"),
                2,
                || {
                    let step_num = paused.fetch_add(1, Ordering::AcqRel) + 1;
                    while allow.load(Ordering::Acquire) < step_num && !abort.load(Ordering::Acquire)
                    {
                        thread::yield_now();
                    }
                },
                || {},
            );
        });

        wait_for_pause(1);

        tree.remove_tenant_all_inner(
            &tenant("t1"),
            |pass| {
                passes = pass;
                let Some(&n) = [10usize, 8, 6, 4].get(pass - 1) else {
                    return;
                };
                if pass != 2 {
                    tree.insert_tokens(&full[..n - 2], "t2");
                }
                allow.store(pass, Ordering::Release);
                wait_for_pause(pass + 1);
                tree.insert_tokens(&full[..n - 1], "t2");
                tree.evict_tenant(&tenant("t2"), n - 2);
            },
            || {},
            |recollect_pass| {
                if recollect_pass == 2 {
                    tree.insert_tokens(&full[..6], "t2");
                }
            },
        );

        reachable_before_debit = reachable_tokens(&tree, "t1");
        counted_before_debit = tree.tenant_token_size(&tenant("t1"));
        allow.store(usize::MAX, Ordering::Release);
        evictor.join().unwrap();
    });

    assert_eq!(
        paused.load(Ordering::Acquire),
        5,
        "evictor must hit exactly 4 pop callbacks + 1 pre-debit callback"
    );
    assert_eq!(
        reachable_before_debit, 0,
        "t1 retained reachable tokens after post-collection split (passes={passes}, counted_before_debit={counted_before_debit})"
    );
    assert_eq!(passes, 5);
    assert_eq!(tree.tenant_token_size(&tenant("t1")), 0);
    assert_eq!(reachable_tokens(&tree, "t1"), 0);
    assert_prefix_ownership_and_counts(&tree, &["t1", "t2"]);

    use dashmap::try_result::TryResult;

    let assert_collector_captures_before_split =
        |label: &str, collect: fn(&NodeRef, &TenantId, &mut Vec<NodeRef>) -> usize| {
            let probe = TokenTree::with_config(1, EvictionPolicy::Lru);
            probe.insert_tokens(&full[..8], "t1");
            probe.insert_tokens(&full[..9], "t1");
            let p_key = page_key_of(&full[..8], 1);
            let p_node = Arc::clone(probe.root.children.get(&p_key).expect("parent P").value());
            let c_key = page_key_of(&full[8..9], 1);
            let c_node = Arc::clone(p_node.children.get(&c_key).expect("child C").value());
            assert_eq!(p_node.token_len(), 8);
            assert_eq!(c_node.token_len(), 1);

            let (len, nodes) = thread::scope(|scope| {
                let c_tenant_guard = c_node
                    .tenant_last_access_time
                    .get_mut("t1")
                    .expect("t1 on child C");
                let collector = scope.spawn(|| {
                    let mut nodes = Vec::new();
                    let len = collect(&probe.root, &tenant("t1"), &mut nodes);
                    (len, nodes)
                });

                let deadline = Instant::now() + Duration::from_secs(2);
                while !matches!(p_node.children.try_get_mut(&c_key), TryResult::Locked)
                    && Instant::now() < deadline
                {
                    thread::yield_now();
                }
                assert!(
                    matches!(p_node.children.try_get_mut(&c_key), TryResult::Locked),
                    "{label}: collector never paused at child C under P's child guard"
                );

                probe.insert_tokens(&full[..6], "t2");
                assert_eq!(p_node.token_len(), 2);

                drop(c_tenant_guard);
                collector.join().unwrap()
            });

            assert_eq!(
                len, 9,
                "{label}: collector must sum P's pre-split 8 tokens + C's 1 token"
            );
            assert_eq!(nodes.len(), 2);
            assert_eq!(p_node.token_len(), 2);
        };

    assert_collector_captures_before_split(
        "collect_tenant_nodes_pruned",
        TokenTree::collect_tenant_nodes_pruned,
    );
    assert_collector_captures_before_split("collect_tenant_nodes", TokenTree::collect_tenant_nodes);
}

#[test]
fn remove_tenant_all_bounds_passes_under_shrinking_concurrent_sibling_inserts() {
    const K: usize = 10;
    const N: usize = 256;
    let prefix: TokenId = 389_000;
    let make_sibling = |len: usize| -> Vec<TokenId> {
        let mut seq = Vec::with_capacity(1 + len);
        seq.push(prefix);
        seq.push(389_100 + len as TokenId);
        for i in 1..len {
            seq.push(389_200 + i as TokenId);
        }
        seq
    };

    let tree = TokenTree::with_config(1, EvictionPolicy::Lru);
    for i in 0..N as TokenId {
        tree.insert_tokens(&[prefix, 390_000 + i], "t2");
    }
    tree.insert_tokens(&make_sibling(K), "t1");

    PURGE_COLLECT_VISITS.with(|n| n.set(0));
    let mut passes = 0usize;
    tree.remove_tenant_all_inner(
        &tenant("t1"),
        |pass| {
            passes = pass;
            if pass < K {
                tree.insert_tokens(&make_sibling(K - pass), "t1");
            }
        },
        || {},
        |_| {},
    );
    let visits = PURGE_COLLECT_VISITS.with(|n| n.get());

    assert_eq!(
        passes,
        TokenTree::PURGE_PASSES,
        "ordinary shrinking concurrent inserts bypassed PURGE_PASSES ({passes} passes, {visits} visits)"
    );
    assert!(
        visits <= 3 * TokenTree::PURGE_PASSES,
        "collector visits exceeded PURGE_PASSES bound ({visits} visits across {passes} passes)"
    );
    let expected_t1 = 1 + (K - TokenTree::PURGE_PASSES);
    assert_eq!(tree.tenant_token_size(&tenant("t1")), expected_t1);
    assert_eq!(reachable_tokens(&tree, "t1"), expected_t1);
    assert_eq!(tree.tenant_token_size(&tenant("t2")), 1 + N);
    assert_prefix_ownership_and_counts(&tree, &["t1", "t2"]);
}

#[test]
fn remove_tenant_all_tracks_broken_branch_progress_independently_of_unrelated_growth() {
    let a: Vec<TokenId> = (391_000..391_008).collect();
    let b: Vec<TokenId> = (392_000..392_006).collect();
    let tree = TokenTree::with_config(1, EvictionPolicy::Lru);
    tree.insert_tokens(&a[..1], "t1");
    tree.insert_tokens(&a, "t1");

    let mut passes = 0usize;
    tree.remove_tenant_all_inner(
        &tenant("t1"),
        |pass| {
            passes = pass;
            let Some(&(n, b_len)) = [(8usize, 2usize), (6, 4), (4, 6)].get(pass - 1) else {
                return;
            };
            tree.insert_tokens(&a[..n - 1], "t2");
            tree.insert_tokens(&a[..n - 2], "t2");
            tree.evict_tenant(&tenant("t1"), 6);
            tree.evict_tenant(&tenant("t2"), 0);
            tree.insert_tokens(&b[..b_len], "t1");
        },
        || {},
        |_| {},
    );

    let matched = tree.match_prefix_with_counts(&a[..2]);
    assert_eq!(
        matched.matched_token_count, 0,
        "A[..2] must not remain matchable after purge despite unrelated B growth (passes={passes}, tenant={})",
        matched.tenant
    );
    assert_eq!(matched.tenant.as_ref(), "empty");
    assert_eq!(passes, 5);
    assert_eq!(tree.tenant_token_size(&tenant("t1")), 0);
    assert_eq!(reachable_tokens(&tree, "t1"), 0);
    assert_prefix_ownership_and_counts(&tree, &["t1", "t2"]);

    // Even when unrelated sibling growth under A[..1] outpaces A's shrinkage so total balance
    // strictly increases every pass, A[..2] must still be purged.
    let a2: Vec<TokenId> = (393_000..393_008).collect();
    let mut sibling_b: Vec<TokenId> = vec![a2[0]];
    sibling_b.extend(393_100..393_112);
    let tree = TokenTree::with_config(1, EvictionPolicy::Lru);
    tree.insert_tokens(&a2[..1], "t1");
    tree.insert_tokens(&a2, "t1");

    let mut sibling_passes = 0usize;
    tree.remove_tenant_all_inner(
        &tenant("t1"),
        |pass| {
            sibling_passes = pass;
            let Some(&(n, b_len)) = [(8usize, 4usize), (6, 8), (4, 12)].get(pass - 1) else {
                return;
            };
            tree.insert_tokens(&a2[..n - 1], "t2");
            tree.insert_tokens(&a2[..n - 2], "t2");
            let cur = tree.tenant_token_size(&tenant("t1"));
            tree.evict_tenant(&tenant("t1"), cur - 2);
            tree.evict_tenant(&tenant("t2"), 0);
            tree.insert_tokens(&sibling_b[..1 + b_len], "t1");
        },
        || {},
        |_| {},
    );

    let matched = tree.match_prefix_with_counts(&a2[..2]);
    assert_eq!(
        matched.matched_token_count, 0,
        "A[..2] must not remain matchable when sibling growth outpaces broken-branch shrinkage (passes={sibling_passes})"
    );
    assert_eq!(sibling_passes, 4);
    assert_eq!(tree.tenant_token_size(&tenant("t1")), 0);
    assert_eq!(reachable_tokens(&tree, "t1"), 0);
    assert_prefix_ownership_and_counts(&tree, &["t1", "t2"]);

    // Newly inserted broken branches created during later passes must not extend retries forever.
    // Share one root key across churned branches so root-key scoping still collects each new
    // branch and triggers a broken link on every pass.
    let root_tok: TokenId = 393_500;
    let make_branch = |idx: usize| -> Vec<TokenId> {
        let base = 393_501 + (idx as TokenId) * 16;
        vec![root_tok, base, base + 1, base + 2]
    };
    let tree = TokenTree::with_config(1, EvictionPolicy::Lru);
    let c0 = make_branch(0);
    tree.insert_tokens(&c0[..1], "t1");
    tree.insert_tokens(&c0[..3], "t1");

    let mut churn_passes = 0usize;
    tree.remove_tenant_all_inner(
        &tenant("t1"),
        |pass| {
            churn_passes = pass;
            if pass > 10 {
                return;
            }
            let prev = make_branch(pass - 1);
            if pass == 1 {
                tree.insert_tokens(&prev[..2], "t2");
                tree.evict_tenant(&tenant("t1"), 1);
            } else {
                tree.insert_tokens(&prev[..3], "t2");
                tree.insert_tokens(&prev[..2], "t2");
                tree.evict_tenant(&tenant("t1"), 2);
            }
            tree.evict_tenant(&tenant("t2"), 0);
            let next = make_branch(pass);
            tree.insert_tokens(&next[..1], "t1");
            tree.insert_tokens(&next, "t1");
        },
        || {},
        |_| {},
    );

    assert!(
        churn_passes <= TokenTree::PURGE_PASSES + 1,
        "continuous new broken branches must terminate in bounded passes (ran {churn_passes}, expected <= {})",
        TokenTree::PURGE_PASSES + 1
    );
    assert_prefix_ownership_and_counts(&tree, &["t1", "t2"]);
}

#[test]
fn remove_tenant_all_defers_blocked_parent_until_pending_split_children_drain() {
    const N: usize = 256;
    const K: usize = 24;
    let p_tok: TokenId = 394_000;
    let tree = TokenTree::with_config(1, EvictionPolicy::Lru);
    tree.insert_tokens(&[p_tok], "t1");
    tree.insert_tokens(&[p_tok], "t2");
    let p_node = Arc::clone(
        tree.root
            .children
            .get(&page_key_of(&[p_tok], 1))
            .expect("parent P")
            .value(),
    );

    let probe: DashMap<TokenPageKey, TokenId, TokenPageHasherBuilder> =
        DashMap::with_hasher_and_shard_amount(TokenPageHasherBuilder::default(), NODE_SHARD_COUNT);
    for tok in 395_000u32..395_000 + (3 * (N + K)) as u32 {
        probe.insert(page_key_of(&[tok], 1), tok);
    }
    let ordered: Vec<TokenId> = probe.iter().map(|entry| *entry.value()).collect();
    let shard0_tokens: Vec<TokenId> = ordered[..N].to_vec();
    let shard1_tokens: Vec<TokenId> = ordered[ordered.len() - K..].to_vec();

    for &tok in &shard0_tokens {
        tree.insert_tokens(&[p_tok, tok], "t2");
    }

    let mut edges: Vec<Vec<TokenId>> = Vec::with_capacity(K);
    for (idx, &first_tok) in shard1_tokens.iter().enumerate() {
        let splits = idx + 1;
        let mut seq = Vec::with_capacity(2 + splits);
        seq.push(p_tok);
        seq.push(first_tok);
        let tail_base = 398_000 + (idx as TokenId) * 64;
        for step in 0..splits {
            seq.push(tail_base + step as TokenId);
        }
        tree.insert_tokens(&seq, "t1");
        edges.push(seq);
    }

    let leading_t2_only = p_node
        .children
        .iter()
        .take(N)
        .filter(|entry| !entry.value().tenant_last_access_time.contains_key("t1"))
        .count();
    assert_eq!(
        leading_t2_only, N,
        "all N t2-only siblings must precede K t1 edges in iteration order"
    );

    CHILD_TENANT_CHECKS.with(|n| n.set(0));
    let mut passes = 0usize;
    tree.remove_tenant_all_inner(
        &tenant("t1"),
        |pass| {
            passes = pass;
            if pass == 1 {
                for (idx, seq) in edges.iter().enumerate() {
                    for depth in 1..=(idx + 1) {
                        tree.insert_tokens(&seq[..1 + depth], "t2");
                    }
                }
            }
        },
        || {},
        |_| {},
    );
    let checks = CHILD_TENANT_CHECKS.with(|n| n.get());

    assert_eq!(
        passes, 1,
        "staggered split chains must still purge in one pass"
    );
    assert_eq!(tree.tenant_token_size(&tenant("t1")), 0);
    assert_eq!(reachable_tokens(&tree, "t1"), 0);
    assert!(
        checks <= 2 * (N + K) + K * K,
        "purge performed {checks} child tenant checks for N={N} t2-only siblings and K={K} staggered split chains (expected <= {})",
        2 * (N + K) + K * K
    );
    assert_prefix_ownership_and_counts(&tree, &["t1", "t2"]);
}

#[test]
fn remove_tenant_all_bounds_compressed_tracker_steps_and_token_work() {
    let k = 32usize;
    let total = 3 * k + 1;
    let full: Vec<TokenId> = (401_000..401_000 + total as u32).collect();
    let tree = TokenTree::with_config(1, EvictionPolicy::Lru);
    tree.insert_tokens(&full, "t1");

    PURGE_TRACKER_STEPS.with(|n| n.set(0));
    TOKEN_SPAN_COPIED_TOKENS.with(|n| n.set(0));
    PURGE_TRACKER_COMPARED_TOKENS.with(|n| n.set(0));
    let mut passes = 0usize;
    let mut hook_copied = 0usize;
    tree.remove_tenant_all_inner(
        &tenant("t1"),
        |pass| {
            let before = TOKEN_SPAN_COPIED_TOKENS.with(|n| n.get());
            passes = pass;
            if pass <= k {
                let n = total - 3 * (pass - 1);
                tree.insert_tokens(&full[..n - 1], "t2");
                tree.insert_tokens(&full[..n - 2], "t2");
                tree.insert_tokens(&full[..n - 3], "t2");
                tree.evict_tenant(&tenant("t1"), n - 3);
            }
            hook_copied += TOKEN_SPAN_COPIED_TOKENS.with(|n| n.get()) - before;
        },
        || {
            tree.evict_tenant(&tenant("t2"), 0);
        },
        |_| {},
    );
    let scalar_steps = PURGE_TRACKER_STEPS.with(|n| n.get());
    let scalar_copied = TOKEN_SPAN_COPIED_TOKENS.with(|n| n.get()) - hook_copied;
    let scalar_compared = PURGE_TRACKER_COMPARED_TOKENS.with(|n| n.get());

    assert_eq!(passes, k + 1);
    assert!(
        scalar_steps <= 3 * (k + 1),
        "compressed scalar-progress retries must stay linear (ran {scalar_steps} steps for k={k}, expected <= {})",
        3 * (k + 1)
    );
    assert_eq!(
        scalar_copied, 0,
        "purge snapshots must not copy owned token spans (copied {scalar_copied} tokens)"
    );
    assert!(
        scalar_compared <= 3 * total,
        "tracker comparisons must stay linear on scalar-progress retries (compared {scalar_compared} tokens for total={total}, expected <= {})",
        3 * total
    );
    assert_eq!(tree.tenant_token_size(&tenant("t1")), 0);
    assert_eq!(reachable_tokens(&tree, "t1"), 0);
    assert_prefix_ownership_and_counts(&tree, &["t1", "t2"]);

    // When unrelated growth keeps total balance constant, compressed prefix spans keep tracker
    // steps, token copies, and token comparisons linear rather than quadratic in pages.
    let a: Vec<TokenId> = (402_000..402_000 + total as u32).collect();
    let b: Vec<TokenId> = (403_000..403_000 + (3 * k) as u32).collect();
    let tree = TokenTree::with_config(1, EvictionPolicy::Lru);
    tree.insert_tokens(&a[..1], "t1");
    tree.insert_tokens(&a, "t1");

    PURGE_TRACKER_STEPS.with(|n| n.set(0));
    TOKEN_SPAN_COPIED_TOKENS.with(|n| n.set(0));
    PURGE_TRACKER_COMPARED_TOKENS.with(|n| n.set(0));
    let mut growth_passes = 0usize;
    let mut growth_hook_copied = 0usize;
    tree.remove_tenant_all_inner(
        &tenant("t1"),
        |pass| {
            let before = TOKEN_SPAN_COPIED_TOKENS.with(|n| n.get());
            growth_passes = pass;
            if pass <= k {
                let n = total - 3 * (pass - 1);
                tree.insert_tokens(&a[..n - 1], "t2");
                tree.insert_tokens(&a[..n - 2], "t2");
                tree.insert_tokens(&a[..n - 3], "t2");
                tree.evict_tenant(&tenant("t1"), total - 3);
                tree.evict_tenant(&tenant("t2"), 0);
                tree.insert_tokens(&b[..3 * pass], "t1");
            }
            growth_hook_copied += TOKEN_SPAN_COPIED_TOKENS.with(|n| n.get()) - before;
        },
        || {},
        |_| {},
    );
    let growth_steps = PURGE_TRACKER_STEPS.with(|n| n.get());
    let growth_copied = TOKEN_SPAN_COPIED_TOKENS.with(|n| n.get()) - growth_hook_copied;
    let growth_compared = PURGE_TRACKER_COMPARED_TOKENS.with(|n| n.get());

    assert_eq!(growth_passes, k + 1);
    assert_eq!(
        tree.match_prefix_with_counts(&a[..1]).matched_token_count,
        0
    );
    assert_eq!(tree.tenant_token_size(&tenant("t1")), 0);
    assert_eq!(reachable_tokens(&tree, "t1"), 0);
    assert!(
        growth_compared <= 4 * total,
        "tracker token comparisons must stay linear across shrinking spans (compared {growth_compared} tokens, copied {growth_copied} tokens for k={k}, total={total}, expected compared <= {})",
        4 * total
    );
    assert_eq!(
        growth_copied, 0,
        "tracker snapshots must not copy owned token spans (copied {growth_copied} tokens)"
    );
    assert!(
        growth_hook_copied <= 4 * total,
        "compacted splits must copy linear tokens across all retries (copied {growth_hook_copied} tokens for total={total}, expected <= {})",
        4 * total
    );
    assert!(
        growth_steps <= 5 * (k + 1),
        "compressed-span tracking must stay linear in retries (ran {growth_steps} steps for k={k}, expected <= {})",
        5 * (k + 1)
    );
    assert_prefix_ownership_and_counts(&tree, &["t1", "t2"]);
}

#[test]
fn remove_tenant_all_restricts_retry_baseline_to_initial_collection() {
    let k = 5usize;
    let a: [TokenId; 1] = [404_000];
    let b: Vec<TokenId> = (404_100..404_100 + (2 * k + 1) as u32).collect();
    let tree = TokenTree::with_config(1, EvictionPolicy::Lru);
    tree.insert_tokens(&a, "t1");

    let mut passes = 0usize;
    tree.remove_tenant_all_inner(
        &tenant("t1"),
        |pass| {
            passes = pass;
            if pass == 1 {
                tree.insert_tokens(&b, "t1");
                return;
            }
            let n = b.len().saturating_sub(2 * (pass - 2));
            if n >= 3 {
                tree.insert_tokens(&b[..n - 1], "t2");
                tree.insert_tokens(&b[..n - 2], "t2");
                tree.evict_tenant(&tenant("t1"), n - 2);
                tree.evict_tenant(&tenant("t2"), 0);
            }
        },
        || {},
        |_| {},
    );

    assert_eq!(
        passes,
        TokenTree::PURGE_PASSES,
        "post-start branch B must not earn free broken-link retries after original A is gone (ran {passes} passes)"
    );
    assert_eq!(tree.match_prefix_with_counts(&a).matched_token_count, 0);
    assert_prefix_ownership_and_counts(&tree, &["t1", "t2"]);

    // Same rule when post-start branch B extends original prefix A without shrinking A.
    let mut shared_b: Vec<TokenId> = vec![404_500];
    shared_b.extend(404_600..404_600 + (2 * k) as u32);
    let tree = TokenTree::with_config(1, EvictionPolicy::Lru);
    tree.insert_tokens(&shared_b[..1], "t1");

    let mut shared_passes = 0usize;
    tree.remove_tenant_all_inner(
        &tenant("t1"),
        |pass| {
            shared_passes = pass;
            if pass == 1 {
                tree.insert_tokens(&shared_b, "t1");
                return;
            }
            let n = shared_b.len().saturating_sub(2 * (pass - 2));
            if n >= 3 {
                tree.insert_tokens(&shared_b[..n - 1], "t2");
                tree.insert_tokens(&shared_b[..n - 2], "t2");
                tree.evict_tenant(&tenant("t1"), n - 2);
                tree.evict_tenant(&tenant("t2"), 0);
            }
        },
        || {},
        |_| {},
    );

    assert_eq!(
        shared_passes,
        TokenTree::PURGE_PASSES,
        "post-start suffix B under original A must not earn free retries while A does not shrink (ran {shared_passes} passes)"
    );
    assert_prefix_ownership_and_counts(&tree, &["t1", "t2"]);
}

#[test]
fn remove_tenant_all_tracks_blocking_page_keys_across_reparented_splits() {
    const N: usize = 256;
    const K: usize = 24;
    let p_tok: TokenId = 405_000;
    let tree = TokenTree::with_config(1, EvictionPolicy::Lru);
    tree.insert_tokens(&[p_tok], "t1");
    tree.insert_tokens(&[p_tok], "t2");
    let p_node = Arc::clone(
        tree.root
            .children
            .get(&page_key_of(&[p_tok], 1))
            .expect("parent P")
            .value(),
    );

    let probe: DashMap<TokenPageKey, TokenId, TokenPageHasherBuilder> =
        DashMap::with_hasher_and_shard_amount(TokenPageHasherBuilder::default(), NODE_SHARD_COUNT);
    for tok in 406_000u32..406_000 + (3 * (N + K)) as u32 {
        probe.insert(page_key_of(&[tok], 1), tok);
    }
    let ordered: Vec<TokenId> = probe.iter().map(|entry| *entry.value()).collect();
    let leading_t1_tokens: Vec<TokenId> = ordered[..K].to_vec();
    let trailing_t2_tokens: Vec<TokenId> = ordered[ordered.len() - N..].to_vec();

    let mut edges: Vec<Vec<TokenId>> = Vec::with_capacity(K);
    for (idx, &first_tok) in leading_t1_tokens.iter().enumerate() {
        let mut seq = Vec::with_capacity(2 + 2 * K);
        seq.push(p_tok);
        seq.push(first_tok);
        let tail_base = 409_000 + (idx as TokenId) * 64;
        for step in 0..(2 * K) as TokenId {
            seq.push(tail_base + step);
        }
        tree.insert_tokens(&seq, "t1");
        edges.push(seq);
    }
    for &tok in &trailing_t2_tokens {
        tree.insert_tokens(&[p_tok, tok], "t2");
    }

    let leading_t1 = p_node
        .children
        .iter()
        .take(K)
        .filter(|entry| entry.value().tenant_last_access_time.contains_key("t1"))
        .count();
    let trailing_t2_only = p_node
        .children
        .iter()
        .skip(K)
        .filter(|entry| !entry.value().tenant_last_access_time.contains_key("t1"))
        .count();
    assert_eq!(
        leading_t1, K,
        "all K t1 edges must precede N t2-only siblings"
    );
    assert_eq!(
        trailing_t2_only, N,
        "all N t2-only siblings must follow K t1 edges in iteration order"
    );

    let edge_by_key: HashMap<TokenPageKey, usize, FxBuildHasher> = edges
        .iter()
        .enumerate()
        .map(|(idx, seq)| (page_key_of(&seq[1..2], 1), idx))
        .collect();
    let mut fifo: Vec<usize> = p_node
        .children
        .iter()
        .filter_map(|entry| edge_by_key.get(entry.key()).copied())
        .collect();
    fifo.reverse();
    assert_eq!(fifo.len(), K);

    let cur_len: Vec<Cell<usize>> = edges.iter().map(|seq| Cell::new(seq.len())).collect();
    let mut removals = 0usize;
    let mut lo = 0usize;
    let mut hi = K - 1;
    let mut next_trigger = K + 1;
    let mut passes = 0usize;

    CHILD_TENANT_CHECKS.with(|n| n.set(0));
    tree.remove_tenant_all_inner(
        &tenant("t1"),
        |pass| {
            passes = pass;
            if pass == 1 {
                for (idx, seq) in edges.iter().enumerate() {
                    let next = cur_len[idx].get() - 1;
                    cur_len[idx].set(next);
                    tree.insert_tokens(&seq[..next], "t2");
                }
            }
        },
        || {
            removals += 1;
            if removals == next_trigger && lo + 2 <= hi {
                for &idx in &fifo[lo + 1..hi] {
                    let l1 = cur_len[idx].get() - 1;
                    cur_len[idx].set(l1);
                    tree.insert_tokens(&edges[idx][..l1], "t2");
                    let l2 = l1 - 1;
                    cur_len[idx].set(l2);
                    tree.insert_tokens(&edges[idx][..l2], "t2");
                }
                let m = hi - lo - 1;
                lo += 1;
                hi -= 1;
                next_trigger += 2 * m + 2;
            }
        },
        |_| {},
    );
    let checks = CHILD_TENANT_CHECKS.with(|n| n.get());

    assert_eq!(passes, 1, "reparented blocker waves must purge in one pass");
    assert_eq!(tree.tenant_token_size(&tenant("t1")), 0);
    assert_eq!(reachable_tokens(&tree, "t1"), 0);
    assert!(
        checks <= 2 * (N + K) + K * K,
        "reparented blockers triggered repeated sibling scans: {checks} checks for K={K} leading blockers and N={N} trailing siblings (expected <= {})",
        2 * (N + K) + K * K
    );
    assert_prefix_ownership_and_counts(&tree, &["t1", "t2"]);
}

#[test]
fn collect_tenant_nodes_pruned_with_tracks_after_releasing_guards() {
    use dashmap::try_result::TryResult;

    let seq: Vec<TokenId> = (412_000..412_008).collect();
    let tree = TokenTree::with_config(1, EvictionPolicy::Lru);
    tree.insert_tokens(&seq, "t1");
    let key = page_key_of(&seq, 1);
    let child = Arc::clone(tree.root.children.get(&key).expect("root child").value());

    let mut tracked = 0usize;
    let mut nodes = Vec::new();
    let collected = TokenTree::collect_tenant_nodes_walk(
        &tree.root,
        &tenant("t1"),
        &mut nodes,
        true,
        None,
        None,
        Some(0usize),
        &mut (),
        |(), _, _| true,
        |(), _, tokens| {
            tracked += tokens.len();
            assert!(
                matches!(tree.root.children.try_get_mut(&key), TryResult::Present(_)),
                "track must not run while parent children shard read guard is held"
            );
            assert!(
                child.write_lock.try_lock().is_some(),
                "track must not run while child tokens read lock is held"
            );
            assert!(
                Arc::ptr_eq(&tokens.buf, &child.buf),
                "track must receive a shared TokenSpan handle rather than a copied buffer"
            );
            Some(1)
        },
    );

    assert_eq!(collected, seq.len());
    assert_eq!(tracked, seq.len());
    assert_eq!(nodes.len(), 1);
}

#[test]
fn evict_tenant_promotes_parent_snapshot_across_concurrent_split() {
    let tree = TokenTree::with_config(1, EvictionPolicy::Lru);
    tree.insert_tokens(&[413_001], "t1");
    tree.insert_tokens(&[413_001, 413_002, 413_003], "t1");
    tree.insert_tokens(&[413_001], "t2");
    tree.insert_tokens(&[413_001, 413_002, 413_003], "t2");

    let mut split_done = false;
    tree.evict_tenant_inner(
        &tenant("t1"),
        0,
        || {},
        || {
            if !split_done {
                split_done = true;
                tree.insert_tokens(&[413_001, 413_002], "t2");
            }
        },
    );

    assert!(split_done);
    assert_eq!(
        tree.tenant_token_size(&tenant("t1")),
        0,
        "evict_tenant left parent owned above max_tokens=0 after concurrent split"
    );
    assert_eq!(reachable_tokens(&tree, "t1"), 0);
    assert_eq!(tree.tenant_token_size(&tenant("t2")), 3);
    assert_prefix_ownership_and_counts(&tree, &["t1", "t2"]);
}

#[test]
fn evict_tenant_overlapping_zero_target_promotes_parent_on_zero_token_removal() {
    use std::sync::mpsc;

    let tree = TokenTree::with_config(1, EvictionPolicy::Lru);
    tree.insert_tokens(&[414_001], "t1");
    tree.insert_tokens(&[414_001, 414_002], "t1");
    tree.insert_tokens(&[414_001, 414_002, 414_003, 414_004], "t1");
    tree.insert_tokens(&[414_001, 414_002, 414_003, 414_004], "t2");
    tree.insert_tokens(&[414_009], "t1");

    let timeout = Duration::from_secs(2);
    let tree_ref = &tree;
    thread::scope(|scope| {
        let (start_zero_tx, start_zero_rx) = mpsc::channel();
        let (collected_tx, collected_rx) = mpsc::channel();
        let (resume_zero_tx, resume_zero_rx) = mpsc::channel();

        let zero_evict = scope.spawn(move || {
            if start_zero_rx.recv_timeout(timeout).is_err() {
                return;
            }
            let mut paused = false;
            tree_ref.evict_tenant_inner(
                &tenant("t1"),
                0,
                || {
                    if !paused {
                        paused = true;
                        let _ = collected_tx.send(());
                        let _ = resume_zero_rx.recv_timeout(timeout);
                    }
                },
                || {},
            );
        });

        let mut split_done = false;
        tree.evict_tenant_inner(
            &tenant("t1"),
            2,
            || {},
            || {
                if !split_done {
                    split_done = true;
                    tree.insert_tokens(&[414_001, 414_002, 414_003], "t2");
                    start_zero_tx
                        .send(())
                        .expect("trigger zero-target eviction");
                    collected_rx
                        .recv_timeout(timeout)
                        .expect("wait for zero-target collection");
                }
            },
        );
        assert!(split_done);
        resume_zero_tx
            .send(())
            .expect("release zero-target eviction");
        zero_evict.join().unwrap();
    });

    assert_eq!(
        tree.tenant_token_size(&tenant("t1")),
        0,
        "overlapping zero-target eviction left ancestor [1] owned after zero-token removal"
    );
    assert_eq!(reachable_tokens(&tree, "t1"), 0);
    assert_eq!(tree.tenant_token_size(&tenant("t2")), 4);
    assert_prefix_ownership_and_counts(&tree, &["t1", "t2"]);

    // Also cover multi-hop ancestor promotion with no split when the first eviction strips
    // both [2] and [1] above [0] after the zero-target eviction collected [2] and [9].
    let tree = TokenTree::with_config(1, EvictionPolicy::Lru);
    tree.insert_tokens(&[414_100], "t1");
    tree.insert_tokens(&[414_100, 414_101], "t1");
    tree.insert_tokens(&[414_100, 414_101, 414_102], "t1");
    tree.insert_tokens(&[414_100, 414_101, 414_102, 414_103], "t1");
    tree.insert_tokens(&[414_100, 414_101, 414_102, 414_103], "t2");
    tree.insert_tokens(&[414_109], "t1");

    let tree_ref = &tree;
    thread::scope(|scope| {
        let (start_zero_tx, start_zero_rx) = mpsc::channel();
        let (collected_tx, collected_rx) = mpsc::channel();
        let (resume_zero_tx, resume_zero_rx) = mpsc::channel();

        let zero_evict = scope.spawn(move || {
            if start_zero_rx.recv_timeout(timeout).is_err() {
                return;
            }
            let mut paused = false;
            tree_ref.evict_tenant_inner(
                &tenant("t1"),
                0,
                || {
                    if !paused {
                        paused = true;
                        let _ = collected_tx.send(());
                        let _ = resume_zero_rx.recv_timeout(timeout);
                    }
                },
                || {},
            );
        });

        let mut synced = false;
        tree.evict_tenant_inner(
            &tenant("t1"),
            2,
            || {},
            || {
                if !synced {
                    synced = true;
                    start_zero_tx
                        .send(())
                        .expect("trigger zero-target eviction");
                    collected_rx
                        .recv_timeout(timeout)
                        .expect("wait for zero-target collection");
                }
            },
        );
        assert!(synced);
        resume_zero_tx
            .send(())
            .expect("release zero-target eviction");
        zero_evict.join().unwrap();
    });

    assert_eq!(
        tree.tenant_token_size(&tenant("t1")),
        0,
        "overlapping zero-target eviction left multi-hop ancestor [0] owned"
    );
    assert_eq!(reachable_tokens(&tree, "t1"), 0);
    assert_eq!(tree.tenant_token_size(&tenant("t2")), 4);
    assert_prefix_ownership_and_counts(&tree, &["t1", "t2"]);
}

#[test]
fn remove_tenant_all_intersects_tracker_spans_on_scalar_progress_retries() {
    let a: Vec<TokenId> = (415_000..415_011).collect();
    let tree = TokenTree::with_config(1, EvictionPolicy::Lru);
    tree.insert_tokens(&a, "t1");

    let mut passes = 0usize;
    tree.remove_tenant_all_inner(
        &tenant("t1"),
        |pass| {
            passes = pass;
            if pass == 1 {
                tree.insert_tokens(&a[..2], "t2");
                tree.insert_tokens(&a[..1], "t2");
                tree.evict_tenant(&tenant("t1"), 1);
                tree.evict_tenant(&tenant("t2"), 0);
                return;
            }
            if pass == 2 {
                tree.insert_tokens(&a, "t1");
                return;
            }
            let n = a.len().saturating_sub(2 * (pass - 3));
            if n >= 3 {
                tree.insert_tokens(&a[..n - 1], "t2");
                tree.insert_tokens(&a[..n - 2], "t2");
                tree.evict_tenant(&tenant("t1"), n - 2);
                tree.evict_tenant(&tenant("t2"), 0);
            }
        },
        || {},
        |_| {},
    );

    assert_eq!(
        passes, 4,
        "reinserted suffix after scalar-progress pass must not earn free retries (ran {passes} passes)"
    );
    assert_prefix_ownership_and_counts(&tree, &["t1", "t2"]);
}

#[test]
fn remove_tenant_all_single_pass_avoids_copying_token_payloads() {
    let tree = TokenTree::with_config(PAGE_SIZE, EvictionPolicy::Lru);
    TOKEN_SPAN_COPIED_TOKENS.with(|n| n.set(0));
    for idx in 0..64u32 {
        let edge: Vec<TokenId> = (416_000 + idx * 512..416_000 + idx * 512 + 256).collect();
        tree.insert_tokens(&edge, "t1");
    }
    assert_eq!(TOKEN_SPAN_COPIED_TOKENS.with(|n| n.get()), 64 * 256);

    TOKEN_SPAN_COPIED_TOKENS.with(|n| n.set(0));
    PURGE_TRACKER_STEPS.with(|n| n.set(0));
    PURGE_TRACKER_COMPARED_TOKENS.with(|n| n.set(0));
    tree.remove_tenant_all(&tenant("t1"));
    let copied = TOKEN_SPAN_COPIED_TOKENS.with(|n| n.get());
    let steps = PURGE_TRACKER_STEPS.with(|n| n.get());
    let compared = PURGE_TRACKER_COMPARED_TOKENS.with(|n| n.get());

    assert_eq!(
        copied, 0,
        "single-pass remove_tenant_all must not copy owned token payloads (copied {copied} tokens)"
    );
    assert_eq!(steps, 0);
    assert_eq!(compared, 0);
    assert_eq!(tree.tenant_token_size(&tenant("t1")), 0);
    assert_eq!(reachable_tokens(&tree, "t1"), 0);

    // Splitting off a small prefix compacts it so evicting a large suffix frees the original buffer.
    let large: Vec<TokenId> = (416_500..416_500 + 1024).collect();
    tree.insert_tokens(&large, "t1");
    let root_key = page_key_of(&large, PAGE_SIZE);
    let orig_buf = Arc::downgrade(
        &tree
            .root
            .children
            .get(&root_key)
            .expect("large edge")
            .value()
            .buf,
    );
    tree.insert_tokens(&large[..PAGE_SIZE], "t2");
    let prefix_buf_len = tree
        .root
        .children
        .get(&root_key)
        .expect("split prefix")
        .value()
        .buf
        .len();
    assert!(prefix_buf_len <= 2 * PAGE_SIZE);
    tree.remove_tenant_all(&tenant("t1"));
    assert!(
        orig_buf.upgrade().is_none(),
        "evicting a split suffix must release the original backing token buffer"
    );
    assert_eq!(tree.tenant_token_size(&tenant("t2")), PAGE_SIZE);
}

#[test]
fn remove_tenant_all_retires_dead_tracker_nodes_and_bounds_token_work() {
    let k = 32usize;
    let n_dead = 256usize;
    let total = 3 * k + 1;
    let a: Vec<TokenId> = (417_000..417_000 + total as u32).collect();
    let b: Vec<TokenId> = (418_000..418_000 + (3 * k) as u32).collect();

    let tree = TokenTree::with_config(1, EvictionPolicy::Lru);
    let dead_parent: TokenId = 419_000;
    tree.insert_tokens(&[dead_parent], "t1");
    for i in 0..n_dead as u32 {
        tree.insert_tokens(&[dead_parent, 419_001 + i], "t1");
    }
    tree.insert_tokens(&a[..1], "t1");
    tree.insert_tokens(&a, "t1");

    PURGE_TRACKER_STEPS.with(|n| n.set(0));
    TOKEN_SPAN_COPIED_TOKENS.with(|n| n.set(0));
    PURGE_TRACKER_COMPARED_TOKENS.with(|n| n.set(0));
    let mut passes = 0usize;
    let mut hook_copied = 0usize;
    tree.remove_tenant_all_inner(
        &tenant("t1"),
        |pass| {
            let before = TOKEN_SPAN_COPIED_TOKENS.with(|n| n.get());
            passes = pass;
            if pass <= k {
                let n = total - 3 * (pass - 1);
                tree.insert_tokens(&a[..n - 1], "t2");
                tree.insert_tokens(&a[..n - 2], "t2");
                tree.insert_tokens(&a[..n - 3], "t2");
                tree.evict_tenant(&tenant("t1"), total - 3);
                tree.evict_tenant(&tenant("t2"), 0);
                tree.insert_tokens(&b[..3 * pass], "t1");
            }
            hook_copied += TOKEN_SPAN_COPIED_TOKENS.with(|n| n.get()) - before;
        },
        || {},
        |_| {},
    );
    let steps = PURGE_TRACKER_STEPS.with(|n| n.get());
    let copied = TOKEN_SPAN_COPIED_TOKENS.with(|n| n.get()) - hook_copied;
    let compared = PURGE_TRACKER_COMPARED_TOKENS.with(|n| n.get());

    assert_eq!(passes, k + 1);
    assert_eq!(tree.tenant_token_size(&tenant("t1")), 0);
    assert_eq!(reachable_tokens(&tree, "t1"), 0);
    assert!(
        steps <= 2 * (n_dead + 1) + 6 * (k + 1),
        "dead initial nodes must be retired rather than rescanned every retry (ran {steps} steps for N={n_dead}, k={k}, expected <= {})",
        2 * (n_dead + 1) + 6 * (k + 1)
    );
    assert_eq!(
        copied, 0,
        "tracker snapshots must share token buffers instead of copying spans (copied {copied} tokens)"
    );
    assert!(
        compared <= 2 * (n_dead + 1) + 4 * total,
        "tracker token comparisons must stay linear across shrinking spans (compared {compared} tokens for N={n_dead}, total={total}, expected <= {})",
        2 * (n_dead + 1) + 4 * total
    );
    assert_prefix_ownership_and_counts(&tree, &["t1", "t2"]);
}

#[test]
fn evict_tenant_skips_stale_promotion_when_budget_already_met() {
    use std::sync::mpsc;

    let k = 16usize;
    let prefix: Vec<TokenId> = (421_000..421_000 + k as u32).collect();
    let mut full = prefix.clone();
    full.push(421_999);
    let timeout = Duration::from_secs(2);

    let tree = TokenTree::with_config(1, EvictionPolicy::Lru);
    tree.insert_tokens(&prefix, "t1");
    tree.insert_tokens(&full, "t1");

    let tree_ref = &tree;
    thread::scope(|scope| {
        let (paused_tx, paused_rx) = mpsc::channel();
        let (resume_tx, resume_rx) = mpsc::channel();
        let second = scope.spawn(move || {
            let mut paused = false;
            tree_ref.evict_tenant_inner(
                &tenant("t1"),
                k,
                || {
                    if !paused {
                        paused = true;
                        let _ = paused_tx.send(());
                        let _ = resume_rx.recv_timeout(timeout);
                    }
                },
                || {},
            );
        });
        paused_rx
            .recv_timeout(timeout)
            .expect("second eviction collected child");
        tree.evict_tenant(&tenant("t1"), k);
        assert_eq!(tree.tenant_token_size(&tenant("t1")), k);
        resume_tx.send(()).expect("resume second eviction");
        second.join().unwrap();
    });

    assert_eq!(
        tree.tenant_token_size(&tenant("t1")),
        k,
        "stale promotion evicted K-token prefix after another eviction met the budget"
    );
    assert_eq!(reachable_tokens(&tree, "t1"), k);
    assert_prefix_ownership_and_counts(&tree, &["t1"]);

    // Also cover the race where Call 1 stripped the child before Call 2 popped it, leaving the
    // tenant over budget via an unrelated leaf that is evicted while Call 2 revalidates the parent.
    let sibling: [TokenId; 1] = [421_888];
    let tree = TokenTree::with_config(1, EvictionPolicy::Lru);
    tree.insert_tokens(&prefix, "t1");
    tree.insert_tokens(&full, "t1");
    tree.insert_tokens(&sibling, "t1");
    // Touch prefix newest so LRU order is child < sibling < prefix.
    tree.insert_tokens(&prefix, "t1");

    let tree_ref = &tree;
    thread::scope(|scope| {
        let (c2_collected_tx, c2_collected_rx) = mpsc::channel();
        let (c2_go_tx, c2_go_rx) = mpsc::channel();

        let second = scope.spawn(move || {
            let mut paused = false;
            let mut checked_parent = false;
            tree_ref.evict_tenant_with_hooks(
                &tenant("t1"),
                k,
                || {
                    if !paused {
                        paused = true;
                        let _ = c2_collected_tx.send(());
                        let _ = c2_go_rx.recv_timeout(timeout);
                    }
                },
                || {},
                |_| {
                    if !checked_parent {
                        checked_parent = true;
                        tree_ref.evict_tenant(&tenant("t1"), k);
                    }
                },
            );
            checked_parent
        });

        c2_collected_rx
            .recv_timeout(timeout)
            .expect("second eviction collected child");
        tree.evict_tenant(&tenant("t1"), k + 1);
        assert_eq!(tree.tenant_token_size(&tenant("t1")), k + 1);
        c2_go_tx.send(()).expect("release second eviction");
        let reached_revalidation = second.join().unwrap();
        assert!(
            reached_revalidation,
            "second eviction never reached parent revalidation"
        );
    });

    assert_eq!(
        tree.tenant_token_size(&tenant("t1")),
        k,
        "stale promotion pushed K-token prefix after budget was met during parent revalidation"
    );
    assert_eq!(reachable_tokens(&tree, "t1"), k);
    assert_prefix_ownership_and_counts(&tree, &["t1"]);
}

#[test]
fn evict_tenant_rechecks_live_balance_after_per_edge_credit() {
    use std::sync::mpsc;

    let tree = TokenTree::with_config(1, EvictionPolicy::Lru);
    tree.insert_tokens(&[422_001], "t2");
    let timeout = Duration::from_secs(2);
    let waiting = |s: u32| s & LEAF_EVICTING != 0 && s & !LEAF_EVICTING != 0;

    let tree_ref = &tree;
    thread::scope(|scope| {
        let (published_tx, published_rx) = mpsc::channel();
        let inserter = scope.spawn(move || {
            let mut credits = 0usize;
            let (added, end_guard) = TokenTree::insert_from(
                ExtendGuard::unlocked(Arc::clone(&tree_ref.root)),
                &[422_001, 422_002],
                intern_tenant("t1"),
                next_timestamp(),
                false,
                1,
                |n| {
                    credits += 1;
                    if credits == 2 {
                        let _ = published_tx.send(());
                        let p_key = page_key_of(&[422_001], 1);
                        let p_node = Arc::clone(
                            tree_ref
                                .root
                                .children
                                .get(&p_key)
                                .expect("prefix [1]")
                                .value(),
                        );
                        let c_key = page_key_of(&[422_002], 1);
                        let c_node =
                            Arc::clone(p_node.children.get(&c_key).expect("suffix [2]").value());
                        let deadline = Instant::now() + timeout;
                        while !waiting(c_node.leaf_state.load(Ordering::Acquire))
                            && Instant::now() < deadline
                        {
                            thread::yield_now();
                        }
                        assert!(
                            waiting(c_node.leaf_state.load(Ordering::Acquire)),
                            "evictor never waited on suffix [2]'s ExtendGuard"
                        );
                    }
                    tree_ref.add_tenant_tokens(intern_tenant("t1"), n);
                },
            );
            drop(end_guard);
            assert_eq!(added, 2);
            assert_eq!(credits, 2);
        });

        published_rx
            .recv_timeout(timeout)
            .expect("inserter credited [1] and published [2]");
        assert_eq!(tree.tenant_token_size(&tenant("t1")), 1);
        tree.evict_tenant(&tenant("t1"), 0);
        inserter.join().unwrap();
    });

    assert_eq!(
        tree.tenant_token_size(&tenant("t1")),
        0,
        "evict_tenant(t1, 0) left prefix [1] owned after per-edge credit landed for [2]"
    );
    assert_eq!(reachable_tokens(&tree, "t1"), 0);
    assert_eq!(tree.tenant_token_size(&tenant("t2")), 1);
    assert_prefix_ownership_and_counts(&tree, &["t1", "t2"]);
}

#[test]
fn evict_tenant_recollects_after_expired_parent_link() {
    use std::sync::mpsc;

    let tree = TokenTree::with_config(1, EvictionPolicy::Lru);
    tree.insert_tokens(&[423_001], "t1");
    tree.insert_tokens(&[423_001, 423_002], "t1");
    tree.insert_tokens(&[423_001, 423_002, 423_003], "t1");
    tree.insert_tokens(&[423_001, 423_002, 423_003, 423_004], "t1");

    let n1 = Arc::clone(
        tree.root
            .children
            .get(&page_key_of(&[423_001], 1))
            .expect("edge 1")
            .value(),
    );
    let n2 = Arc::clone(
        n1.children
            .get(&page_key_of(&[423_002], 1))
            .expect("edge 2")
            .value(),
    );
    let n3 = Arc::clone(
        n2.children
            .get(&page_key_of(&[423_003], 1))
            .expect("edge 3")
            .value(),
    );
    drop(n2);
    drop(n1);

    let timeout = Duration::from_secs(2);
    let tree_ref = &tree;
    let mut parent_expired = false;
    thread::scope(|scope| {
        let (b_collected_tx, b_collected_rx) = mpsc::channel();
        let (b_run_tx, b_run_rx) = mpsc::channel();
        let (b_done_tx, b_done_rx) = mpsc::channel();

        let other = scope.spawn(move || {
            let mut paused = false;
            tree_ref.evict_tenant_inner(
                &tenant("t1"),
                1,
                || {
                    if !paused {
                        paused = true;
                        let _ = b_collected_tx.send(());
                        let _ = b_run_rx.recv_timeout(timeout);
                    }
                },
                || {},
            );
            let _ = b_done_tx.send(());
        });

        b_collected_rx
            .recv_timeout(timeout)
            .expect("1-target eviction collected edge 4");
        let mut steps = 0usize;
        tree.evict_tenant_inner(
            &tenant("t1"),
            0,
            || {
                steps += 1;
                if steps == 2 {
                    b_run_tx.send(()).expect("release 1-target eviction");
                    b_done_rx
                        .recv_timeout(timeout)
                        .expect("wait for 1-target eviction to finish");
                    parent_expired = n3.parent.read().upgrade().is_none();
                }
            },
            || {},
        );
        other.join().unwrap();
    });

    assert!(parent_expired, "edge 3's weak parent link never expired");
    assert_eq!(
        tree.tenant_token_size(&tenant("t1")),
        0,
        "expired parent link stranded live edge 1 during eviction to zero"
    );
    assert_eq!(reachable_tokens(&tree, "t1"), 0);
    assert_prefix_ownership_and_counts(&tree, &["t1"]);
}

#[test]
fn evict_tenant_continues_ascending_when_ancestor_loses_ownership() {
    use std::sync::mpsc;

    let tree = TokenTree::with_config(1, EvictionPolicy::Lru);
    tree.insert_tokens(&[424_001], "t1");
    tree.insert_tokens(&[424_001, 424_002], "t1");
    tree.insert_tokens(&[424_001, 424_002, 424_003, 424_004], "t1");
    tree.insert_tokens(&[424_001, 424_002, 424_003, 424_004], "t2");

    let timeout = Duration::from_secs(2);
    let tree_ref = &tree;
    let mut raced = false;
    thread::scope(|scope| {
        let (b_collected_tx, b_collected_rx) = mpsc::channel();
        let (b_run_tx, b_run_rx) = mpsc::channel();
        let (b_done_tx, b_done_rx) = mpsc::channel();

        let other = scope.spawn(move || {
            let mut paused = false;
            tree_ref.evict_tenant_inner(
                &tenant("t1"),
                1,
                || {
                    if !paused {
                        paused = true;
                        let _ = b_collected_tx.send(());
                        let _ = b_run_rx.recv_timeout(timeout);
                    }
                },
                || {},
            );
            let _ = b_done_tx.send(());
        });

        b_collected_rx
            .recv_timeout(timeout)
            .expect("1-target eviction collected [3,4]");
        let mut split_done = false;
        tree.evict_tenant_with_hooks(
            &tenant("t1"),
            0,
            || {},
            || {
                if !split_done {
                    split_done = true;
                    tree.insert_tokens(&[424_001, 424_002, 424_003], "t2");
                }
            },
            |node| {
                if !raced && node.tokens_slice() == [424_002] {
                    raced = true;
                    b_run_tx.send(()).expect("release 1-target eviction");
                    b_done_rx
                        .recv_timeout(timeout)
                        .expect("wait for 1-target eviction to strip [2]");
                    assert!(
                        !node.tenant_last_access_time.contains_key("t1"),
                        "1-target eviction did not strip [2]"
                    );
                }
            },
        );
        other.join().unwrap();
    });

    assert!(
        raced,
        "never paused between contains_key and leaf check on [2]"
    );
    assert_eq!(
        tree.tenant_token_size(&tenant("t1")),
        0,
        "losing ownership on [2] before leaf revalidation stranded [1]"
    );
    assert_eq!(reachable_tokens(&tree, "t1"), 0);
    assert_eq!(tree.tenant_token_size(&tenant("t2")), 4);
    assert_prefix_ownership_and_counts(&tree, &["t1", "t2"]);
}

#[test]
fn remove_tenant_all_rebinds_compacted_segments_across_interior_split() {
    let k = 32usize;
    let total = 3 * k + 1;
    for &(split_at, base, expected_passes, label) in &[
        (32usize, 425_000u32, 22usize, "compacted prefix split"),
        (49usize, 425_500u32, 16usize, "compacted suffix split"),
    ] {
        let full: Vec<TokenId> = (base..base + total as u32).collect();
        let tree = TokenTree::with_config(1, EvictionPolicy::Lru);
        tree.insert_tokens(&full, "t1");

        PURGE_TRACKER_STEPS.with(|n| n.set(0));
        TOKEN_SPAN_COPIED_TOKENS.with(|n| n.set(0));
        PURGE_TRACKER_COMPARED_TOKENS.with(|n| n.set(0));
        let mut passes = 0usize;
        let mut hook_copied = 0usize;
        tree.remove_tenant_all_inner(
            &tenant("t1"),
            |pass| {
                let before = TOKEN_SPAN_COPIED_TOKENS.with(|n| n.get());
                passes = pass;
                if pass == 1 {
                    tree.insert_tokens(&full[..split_at], "t2");
                }
                if pass <= k {
                    let n = total - 3 * (pass - 1);
                    tree.insert_tokens(&full[..n - 1], "t2");
                    tree.insert_tokens(&full[..n - 2], "t2");
                    tree.insert_tokens(&full[..n - 3], "t2");
                    tree.evict_tenant(&tenant("t1"), n - 3);
                }
                hook_copied += TOKEN_SPAN_COPIED_TOKENS.with(|n| n.get()) - before;
            },
            || {
                tree.evict_tenant(&tenant("t2"), 0);
            },
            |_| {},
        );
        let steps = PURGE_TRACKER_STEPS.with(|n| n.get());
        let copied = TOKEN_SPAN_COPIED_TOKENS.with(|n| n.get()) - hook_copied;
        let compared = PURGE_TRACKER_COMPARED_TOKENS.with(|n| n.get());

        assert_eq!(passes, expected_passes, "{label}: unexpected pass count");
        assert_eq!(copied, 0, "{label}: purge must not copy token payloads");
        assert!(
            compared <= 3 * total,
            "{label}: tracker comparisons must stay linear across interior splits (compared {compared} tokens for total={total}, expected <= {})",
            3 * total
        );
        assert!(
            steps <= 5 * (k + 1),
            "{label}: tracker steps must stay linear (ran {steps} steps for k={k}, expected <= {})",
            5 * (k + 1)
        );
        assert_eq!(tree.tenant_token_size(&tenant("t1")), 0);
        assert_eq!(reachable_tokens(&tree, "t1"), 0);
        assert_prefix_ownership_and_counts(&tree, &["t1", "t2"]);
    }
}

#[test]
fn evict_tenant_skips_queued_and_blocked_parent_rescans() {
    use std::sync::mpsc;

    const N: usize = 256;
    let timeout = Duration::from_secs(2);
    let tree = TokenTree::with_config(1, EvictionPolicy::Lru);
    let p_tok: TokenId = 426_000;
    tree.insert_tokens(&[p_tok], "t1");
    for i in 0..N as u32 {
        tree.insert_tokens(&[p_tok, 426_001 + i], "t1");
        tree.insert_tokens(&[p_tok, 426_001 + i], "t2");
    }
    // Touch P last so P is LRU-newest and stays pending in the heap until all N stale children pop.
    tree.insert_tokens(&[p_tok], "t1");

    let tree_ref = &tree;
    let checks = thread::scope(|scope| {
        let (paused_tx, paused_rx) = mpsc::channel();
        let (resume_tx, resume_rx) = mpsc::channel();
        let worker = scope.spawn(move || {
            let mut paused = false;
            tree_ref.evict_tenant_inner(
                &tenant("t1"),
                0,
                || {
                    if !paused {
                        paused = true;
                        let _ = paused_tx.send(());
                        let _ = resume_rx.recv_timeout(timeout);
                        CHILD_TENANT_CHECKS.with(|n| n.set(0));
                    }
                },
                || {},
            );
            CHILD_TENANT_CHECKS.with(|n| n.get())
        });
        paused_rx
            .recv_timeout(timeout)
            .expect("eviction collected all N children");
        tree.evict_tenant(&tenant("t1"), 1);
        assert_eq!(tree.tenant_token_size(&tenant("t1")), 1);
        resume_tx.send(()).expect("resume zero-target eviction");
        worker.join().unwrap()
    });

    assert_eq!(tree.tenant_token_size(&tenant("t1")), 0);
    assert_eq!(reachable_tokens(&tree, "t1"), 0);
    assert_eq!(tree.tenant_token_size(&tenant("t2")), 1 + N);
    assert!(
        checks <= 3 * N,
        "stale child pops rescanned already-queued parent's children ({checks} checks for N={N}, expected <= {})",
        3 * N
    );
    assert_prefix_ownership_and_counts(&tree, &["t1", "t2"]);

    // Also cover a blocked parent with M t2-only siblings and K shared children where another
    // sweep strips K - 1 children: cached blockers avoid scanning all M siblings per stale pop.
    const M: usize = 256;
    const K: usize = 32;
    let tree = TokenTree::with_config(1, EvictionPolicy::Lru);
    let p2: TokenId = 427_000;
    tree.insert_tokens(&[p2], "t1");
    for i in 0..M as u32 {
        tree.insert_tokens(&[p2, 427_001 + i], "t2");
    }
    for i in 0..K as u32 {
        tree.insert_tokens(&[p2, 427_500 + i], "t1");
        tree.insert_tokens(&[p2, 427_500 + i], "t2");
    }
    tree.insert_tokens(&[p2], "t1");

    let tree_ref = &tree;
    let blocked_checks = thread::scope(|scope| {
        let (paused_tx, paused_rx) = mpsc::channel();
        let (resume_tx, resume_rx) = mpsc::channel();
        let worker = scope.spawn(move || {
            let mut paused = false;
            tree_ref.evict_tenant_inner(
                &tenant("t1"),
                0,
                || {
                    if !paused {
                        paused = true;
                        let _ = paused_tx.send(());
                        let _ = resume_rx.recv_timeout(timeout);
                        CHILD_TENANT_CHECKS.with(|n| n.set(0));
                    }
                },
                || {},
            );
            CHILD_TENANT_CHECKS.with(|n| n.get())
        });
        paused_rx
            .recv_timeout(timeout)
            .expect("eviction collected K children");
        tree.evict_tenant(&tenant("t1"), 2);
        assert_eq!(tree.tenant_token_size(&tenant("t1")), 2);
        resume_tx.send(()).expect("resume zero-target eviction");
        worker.join().unwrap()
    });

    assert_eq!(tree.tenant_token_size(&tenant("t1")), 0);
    assert_eq!(reachable_tokens(&tree, "t1"), 0);
    assert!(
        blocked_checks <= 4 * (M + K),
        "stale child pops rescanned blocked parent's t2-only siblings ({blocked_checks} checks for M={M}, K={K}, expected <= {})",
        4 * (M + K)
    );
    assert_prefix_ownership_and_counts(&tree, &["t1", "t2"]);
}

#[test]
fn evict_tenant_publishes_debits_per_guarded_removal_across_overlapping_sweeps() {
    use std::sync::mpsc;

    let timeout = Duration::from_secs(2);
    let root_b: Vec<TokenId> = (428_000..428_016).collect();
    let b_len = root_b.len();
    let root_a: [TokenId; 1] = [428_100];
    let root_a_ext: [TokenId; 2] = [428_100, 428_101];

    let tree = TokenTree::with_config(1, EvictionPolicy::Mru);
    tree.insert_tokens(&root_b, "t1");
    tree.insert_tokens(&root_a, "t1");

    let tree_ref = &tree;
    thread::scope(|scope| {
        let (s1_collected_tx, s1_collected_rx) = mpsc::channel();
        let (s1_go_tx, s1_go_rx) = mpsc::channel();
        let (s2_removed_tx, s2_removed_rx) = mpsc::channel();
        let (s2_finish_tx, s2_finish_rx) = mpsc::channel();

        let sweep1 = scope.spawn(move || {
            let mut paused = false;
            tree_ref.evict_tenant_inner(
                &tenant("t1"),
                b_len,
                || {
                    if !paused {
                        paused = true;
                        let _ = s1_collected_tx.send(());
                        let _ = s1_go_rx.recv_timeout(timeout);
                    }
                },
                || {},
            );
        });

        s1_collected_rx
            .recv_timeout(timeout)
            .expect("sweep 1 collected B and A");
        tree.insert_tokens(&root_a_ext, "t1");
        assert_eq!(tree.tenant_token_size(&tenant("t1")), b_len + 2);

        let sweep2 = scope.spawn(move || {
            let mut steps = 0usize;
            tree_ref.evict_tenant_inner(
                &tenant("t1"),
                b_len + 1,
                || {
                    steps += 1;
                    if steps == 2 {
                        let _ = s2_removed_tx.send(());
                        let _ = s2_finish_rx.recv_timeout(timeout);
                    }
                },
                || {},
            );
        });

        s2_removed_rx
            .recv_timeout(timeout)
            .expect("sweep 2 removed A's child and paused before exit");
        s1_go_tx.send(()).expect("resume sweep 1");
        sweep1.join().unwrap();
        s2_finish_tx.send(()).expect("finish sweep 2");
        sweep2.join().unwrap();
    });

    assert_eq!(
        tree.tenant_token_size(&tenant("t1")),
        root_b.len(),
        "overlapping sweep evicted unrelated root B while another sweep had already removed A's child"
    );
    assert_eq!(reachable_tokens(&tree, "t1"), root_b.len());
    assert_eq!(
        tree.match_prefix_with_counts(&root_b).matched_token_count,
        root_b.len()
    );
    assert_prefix_ownership_and_counts(&tree, &["t1"]);
}

#[test]
fn evict_tenant_removes_popped_ancestors_from_seen_across_overlapping_sweeps() {
    let g: TokenId = 429_000;
    let p: TokenId = 429_001;
    let a: TokenId = 429_002;
    let b: TokenId = 429_003;
    let s: TokenId = 429_004;

    let tree = TokenTree::with_config(1, EvictionPolicy::Lru);
    tree.insert_tokens(&[g], "t1");
    tree.insert_tokens(&[g, p], "t1");
    tree.insert_tokens(&[g, p, a], "t1");
    tree.insert_tokens(&[g, p, b], "t1");
    // Stamp G -> P -> B with strictly increasing timestamps so LRU order is A < P < B.
    let matched = tree.match_prefix_with_counts(&[g, p, b]);
    assert_eq!(matched.matched_token_count, 3);

    let mut steps = 0usize;
    tree.evict_tenant_inner(
        &tenant("t1"),
        0,
        || {
            steps += 1;
            if steps == 1 {
                // Attach S under G (not in zero-target's heap) and strip A and B via another sweep.
                tree.insert_tokens(&[g, s], "t1");
                tree.evict_tenant(&tenant("t1"), 3);
                assert_eq!(tree.tenant_token_size(&tenant("t1")), 3);
            } else if steps == 3 {
                // Stale A promoted P ahead of B and step 2 removed P while S blocked G; now strip S.
                assert_eq!(reachable_tokens(&tree, "t1"), 2);
                let cur = tree.tenant_token_size(&tenant("t1"));
                tree.evict_tenant(&tenant("t1"), cur - 1);
                assert_eq!(reachable_tokens(&tree, "t1"), 1);
            }
        },
        || {},
    );

    assert_eq!(
        tree.tenant_token_size(&tenant("t1")),
        0,
        "popped ancestor P remained in seen and stranded live prefix G during eviction to zero"
    );
    assert_eq!(reachable_tokens(&tree, "t1"), 0);
    assert_prefix_ownership_and_counts(&tree, &["t1"]);
}

#[test]
fn remove_tenant_all_clears_root_filter_after_full_fallback_discovers_root() {
    use std::sync::mpsc;

    use dashmap::try_result::TryResult;

    let timeout = Duration::from_secs(2);
    let probe: DashMap<TokenPageKey, TokenId, TokenPageHasherBuilder> =
        DashMap::with_hasher_and_shard_amount(TokenPageHasherBuilder::default(), ROOT_SHARD_COUNT);
    for tok in 430_000u32..430_256 {
        probe.insert(page_key_of(&[tok], 1), tok);
    }
    let ordered: Vec<TokenId> = probe.iter().map(|entry| *entry.value()).collect();
    let a_tok = ordered[0];
    let c_tok = *ordered.last().expect("distinct trailing shard token");
    {
        let _a_guard = probe.get_mut(&page_key_of(&[a_tok], 1));
        assert!(matches!(
            probe.try_get_mut(&page_key_of(&[c_tok], 1)),
            TryResult::Present(_)
        ));
    }

    let d1: Vec<TokenId> = (430_500..430_506).collect();
    let d2: Vec<TokenId> = (430_510..430_516).collect();
    let a: [TokenId; 1] = [a_tok];
    let c: [TokenId; 4] = [c_tok, 430_601, 430_602, 430_603];
    let b: [TokenId; 4] = [430_700, 430_701, 430_702, 430_703];

    let tree = TokenTree::with_config(1, EvictionPolicy::Mru);
    tree.insert_tokens(&d1, "t1");

    let tree_ref = &tree;
    let passes = thread::scope(|scope| {
        let (p2_ready_tx, p2_ready_rx) = mpsc::channel();
        let (p2_go_tx, p2_go_rx) = mpsc::channel();
        let (ev_ready_tx, ev_ready_rx) = mpsc::channel();
        let (ev_go_tx, ev_go_rx) = mpsc::channel();
        let (ev_done_tx, ev_done_rx) = mpsc::channel();

        let purge = scope.spawn(move || {
            let mut passes = 0usize;
            tree_ref.remove_tenant_all_inner(
                &tenant("t1"),
                |pass| {
                    passes = pass;
                    if pass == 1 {
                        tree_ref.insert_tokens(&d2, "t1");
                    } else if pass == 2 {
                        tree_ref.insert_tokens(&a, "t1");
                        tree_ref.insert_tokens(&c, "t1");
                        let _ = p2_ready_tx.send(());
                        p2_go_rx
                            .recv_timeout(timeout)
                            .expect("main thread released pass 2");
                    } else if pass == 3 {
                        tree_ref.insert_tokens(&b[..3], "t2");
                        tree_ref.insert_tokens(&b[..2], "t2");
                        tree_ref.evict_tenant(&tenant("t1"), 3);
                        tree_ref.evict_tenant(&tenant("t2"), 0);
                    }
                },
                || {},
                |recollect_pass| {
                    if recollect_pass == 3 {
                        tree_ref.insert_tokens(&b, "t1");
                    }
                },
            );
            passes
        });

        p2_ready_rx
            .recv_timeout(timeout)
            .expect("pass 2 inserted A and C");
        let a_key = page_key_of(&a, 1);
        let a_node = Arc::clone(tree.root.children.get(&a_key).expect("root A").value());

        let evictor = scope.spawn(move || {
            let mut paused = false;
            tree_ref.evict_tenant_inner(
                &tenant("t1"),
                1,
                || {
                    if !paused {
                        paused = true;
                        let _ = ev_ready_tx.send(());
                        ev_go_rx
                            .recv_timeout(timeout)
                            .expect("main thread released evictor");
                    }
                },
                || {},
            );
            let _ = ev_done_tx.send(());
        });

        ev_ready_rx
            .recv_timeout(timeout)
            .expect("evictor collected C before A");
        let a_tenant_guard = a_node
            .tenant_last_access_time
            .get_mut("t1")
            .expect("t1 on root A");
        p2_go_tx.send(()).expect("release pass 2");

        let deadline = Instant::now() + timeout;
        while !matches!(tree.root.children.try_get_mut(&a_key), TryResult::Locked)
            && Instant::now() < deadline
        {
            thread::yield_now();
        }
        let paused_on_a = matches!(tree.root.children.try_get_mut(&a_key), TryResult::Locked);
        if !paused_on_a {
            drop(a_tenant_guard);
            let _ = ev_go_tx.send(());
            let _ = evictor.join();
            let _ = purge.join();
            panic!("pass 3 recollection never paused on root A after reading remaining=5");
        }

        ev_go_tx.send(()).expect("evict C while pass 3 pauses on A");
        let evictor_done = ev_done_rx.recv_timeout(timeout);
        drop(a_tenant_guard);
        let evictor_res = evictor.join();
        let purge_res = purge.join();
        evictor_done.expect("evictor finished removing C before timeout");
        evictor_res.unwrap();
        purge_res.unwrap()
    });

    assert_eq!(
        tree.match_prefix_with_counts(&b[..2]).matched_token_count,
        0,
        "filtered retry missed root B discovered by full fallback scan (passes={passes})"
    );
    assert_eq!(tree.tenant_token_size(&tenant("t1")), 0);
    assert_eq!(reachable_tokens(&tree, "t1"), 0);
    assert_prefix_ownership_and_counts(&tree, &["t1", "t2"]);
}

#[test]
fn remove_tenant_all_ignores_scoped_count_progress_for_post_start_branches() {
    let k = 5usize;
    let l = 2 * k + 1;
    let a: Vec<TokenId> = (431_000..431_000 + l as u32).collect();
    let b: Vec<TokenId> = (431_100..431_100 + l as u32).collect();
    let c: Vec<TokenId> = (431_200..431_200 + (2 * k) as u32).collect();
    let tree = TokenTree::with_config(1, EvictionPolicy::Lru);
    tree.insert_tokens(&a, "t1");

    let mut passes = 0usize;
    tree.remove_tenant_all_inner(
        &tenant("t1"),
        |pass| {
            passes = pass;
            if pass == 1 {
                tree.insert_tokens(&b, "t1");
                return;
            }
            let n = b.len().saturating_sub(2 * (pass - 2));
            if n >= 3 {
                tree.insert_tokens(&b[..n - 1], "t2");
                tree.insert_tokens(&b[..n - 2], "t2");
                tree.evict_tenant(&tenant("t1"), l - 2);
                tree.evict_tenant(&tenant("t2"), 0);
                tree.insert_tokens(&c[..2 * (pass - 1)], "t1");
            }
        },
        || {},
        |_| {},
    );

    assert_eq!(
        passes,
        TokenTree::PURGE_PASSES,
        "scoped count of post-start branch B must not grant free retries once initial tracker is exhausted (ran {passes} passes)"
    );
    assert_eq!(tree.match_prefix_with_counts(&a).matched_token_count, 0);
    assert_prefix_ownership_and_counts(&tree, &["t1", "t2"]);

    // Same rule when an untouched initial root A0 keeps the tracker active while post-start B
    // shrinks and disjoint C grows at constant total balance.
    let a0: [TokenId; 1] = [431_500];
    let a1: Vec<TokenId> = (431_600..431_600 + l as u32).collect();
    let b2: Vec<TokenId> = (431_700..431_700 + l as u32).collect();
    let c2: Vec<TokenId> = (431_800..431_800 + (2 * k) as u32).collect();
    let tree = TokenTree::with_config(1, EvictionPolicy::Lru);
    tree.insert_tokens(&a0, "t1");
    tree.insert_tokens(&a1, "t1");

    let mut active_passes = 0usize;
    tree.remove_tenant_all_inner(
        &tenant("t1"),
        |pass| {
            active_passes = pass;
            // Attach a fresh uncollected child under A0 each pass so A0 stays blocked and the
            // tracker stays active at alive_tokens == 1 without shrinking.
            let fresh_child = [a0[0], 431_500 + pass as u32];
            if pass == 1 {
                tree.insert_tokens(&b2, "t1");
                tree.insert_tokens(&fresh_child, "t1");
                return;
            }
            let n = b2.len().saturating_sub(2 * (pass - 2));
            if n >= 3 {
                tree.insert_tokens(&b2[..n - 1], "t2");
                tree.insert_tokens(&b2[..n - 2], "t2");
                // Touch the previous child newest so LRU strips B2's suffix rather than A0's child.
                let prev_child = [a0[0], 431_500 + (pass - 1) as u32];
                tree.insert_tokens(&prev_child, "t1");
                tree.evict_tenant(&tenant("t1"), l);
                tree.evict_tenant(&tenant("t2"), 0);
                tree.insert_tokens(&c2[..2 * (pass - 1)], "t1");
                tree.insert_tokens(&fresh_child, "t1");
            }
        },
        || {},
        |_| {},
    );

    assert_eq!(
        active_passes,
        TokenTree::PURGE_PASSES,
        "scoped count of post-start B must not grant free retries while initial A0 does not shrink (ran {active_passes} passes)"
    );
    assert_prefix_ownership_and_counts(&tree, &["t1", "t2"]);
}

#[test]
fn remove_tenant_all_coalesces_fragmented_tracker_segments_after_reinsert() {
    let k = 32usize;
    let total = 3 * k + 1;
    let full: Vec<TokenId> = (432_000..432_000 + total as u32).collect();
    let tree = TokenTree::with_config(1, EvictionPolicy::Lru);
    tree.insert_tokens(&full, "t1");

    PURGE_TRACKER_STEPS.with(|n| n.set(0));
    TOKEN_SPAN_COPIED_TOKENS.with(|n| n.set(0));
    PURGE_TRACKER_COMPARED_TOKENS.with(|n| n.set(0));
    let mut passes = 0usize;
    let mut hook_copied = 0usize;
    tree.remove_tenant_all_inner(
        &tenant("t1"),
        |pass| {
            let before = TOKEN_SPAN_COPIED_TOKENS.with(|n| n.get());
            passes = pass;
            if pass == 1 {
                for split_at in 1..=k {
                    tree.insert_tokens(&full[..split_at], "t2");
                }
            } else if pass == 2 {
                // Replace the K+1 fragmented edges with one compressed edge before pass 2 shrinks.
                tree.evict_tenant(&tenant("t1"), 0);
                tree.insert_tokens(&full[..total - 3], "t1");
            }
            if pass <= k {
                let n = total - 3 * (pass - 1);
                tree.insert_tokens(&full[..n - 1], "t2");
                tree.insert_tokens(&full[..n - 2], "t2");
                tree.insert_tokens(&full[..n - 3], "t2");
                tree.evict_tenant(&tenant("t1"), n - 3);
            }
            hook_copied += TOKEN_SPAN_COPIED_TOKENS.with(|n| n.get()) - before;
        },
        || {
            tree.evict_tenant(&tenant("t2"), 0);
        },
        |_| {},
    );
    let steps = PURGE_TRACKER_STEPS.with(|n| n.get());
    let copied = TOKEN_SPAN_COPIED_TOKENS.with(|n| n.get()) - hook_copied;
    let compared = PURGE_TRACKER_COMPARED_TOKENS.with(|n| n.get());

    assert_eq!(passes, k + 1);
    assert_eq!(copied, 0, "purge must not copy token payloads");
    assert!(
        compared <= 5 * total,
        "obsolete tracker boundaries must coalesce after reinsert (compared {compared} tokens for total={total}, expected <= {})",
        5 * total
    );
    assert!(
        steps <= 7 * (k + 1),
        "tracker steps must stay linear after coalescing (ran {steps} steps for k={k}, expected <= {})",
        7 * (k + 1)
    );
    assert_eq!(tree.tenant_token_size(&tenant("t1")), 0);
    assert_eq!(reachable_tokens(&tree, "t1"), 0);
    assert_prefix_ownership_and_counts(&tree, &["t1", "t2"]);

    // When an intermediate boundary has a contiguous continuation AND a second surviving child,
    // coalescing must merge runs around the branch point without dropping either branch.
    let branch_at = (total - 3) / 2;
    let trunk: Vec<TokenId> = (433_000..433_000 + total as u32).collect();
    let side_tail_len = 12usize;
    let mut side = trunk[..branch_at].to_vec();
    side.extend(433_500..433_500 + side_tail_len as u32);
    let tree = TokenTree::with_config(1, EvictionPolicy::Lru);
    tree.insert_tokens(&trunk, "t1");
    tree.insert_tokens(&side, "t1");

    PURGE_TRACKER_STEPS.with(|n| n.set(0));
    PURGE_TRACKER_COMPARED_TOKENS.with(|n| n.set(0));
    let mut branch_passes = 0usize;
    let mut checked_coalesce_pass = false;
    tree.remove_tenant_all_inner(
        &tenant("t1"),
        |pass| {
            branch_passes = pass;
            if pass == 1 {
                for split_at in 1..=(branch_at + 12) {
                    tree.insert_tokens(&trunk[..split_at], "t2");
                }
                let mut side_guard = side.clone();
                side_guard.push(433_901);
                tree.insert_tokens(&side_guard, "t1");
                tree.insert_tokens(&trunk[..total - 1], "t2");
                tree.insert_tokens(&trunk[..total - 2], "t2");
                tree.insert_tokens(&trunk[..total - 3], "t2");
                tree.insert_tokens(&side_guard, "t1");
                let cur = tree.tenant_token_size(&tenant("t1"));
                tree.evict_tenant(&tenant("t1"), cur - 3);
            } else if pass == 2 {
                // Reinsert trunk[..total-3] as one buffer and split 50/50 at branch_at so prefix
                // and trunk continuation stay contiguous while side remains a second live child.
                tree.evict_tenant(&tenant("t1"), 0);
                tree.insert_tokens(&trunk[..total - 3], "t1");
                tree.insert_tokens(&side, "t1");
                let prefix_node = Arc::clone(
                    tree.root
                        .children
                        .get(&page_key_of(&trunk[..1], 1))
                        .expect("branch prefix")
                        .value(),
                );
                let cont_node = Arc::clone(
                    prefix_node
                        .children
                        .get(&page_key_of(&trunk[branch_at..branch_at + 1], 1))
                        .expect("contiguous continuation")
                        .value(),
                );
                assert!(
                    prefix_node
                        .token_span()
                        .is_contiguous_with(&cont_node.token_span()),
                    "50/50 split must keep prefix and trunk continuation on one backing buffer"
                );
                let mut trunk_guard = trunk[..total - 3].to_vec();
                trunk_guard.push(433_990);
                tree.insert_tokens(&trunk_guard, "t1");
                let s_len = side.len();
                let mut side_guard = side[..s_len - 2].to_vec();
                side_guard.push(433_902);
                tree.insert_tokens(&side_guard, "t1");
                tree.insert_tokens(&side[..s_len - 1], "t2");
                tree.insert_tokens(&side[..s_len - 2], "t2");
                tree.insert_tokens(&trunk_guard, "t1");
                tree.insert_tokens(&side_guard, "t1");
                let cur = tree.tenant_token_size(&tenant("t1"));
                tree.evict_tenant(&tenant("t1"), cur - 2);
                tree.evict_tenant(&tenant("t2"), 0);
            } else if (3..=6).contains(&pass) {
                // Shrink only the surviving side branch at constant total balance to prove it
                // remained tracked after pass-3 coalescing.
                let s_len = side.len() - 2 * (pass - 2);
                let mut prev_trunk_guard = trunk[..total - 3].to_vec();
                prev_trunk_guard.push(if pass == 3 {
                    433_990
                } else {
                    433_990 + (pass - 1) as u32
                });
                let mut trunk_guard = trunk[..total - 3].to_vec();
                trunk_guard.push(433_990 + pass as u32);
                tree.insert_tokens(&trunk_guard, "t1");
                let mut side_guard = side[..s_len - 2].to_vec();
                side_guard.push(433_900 + pass as u32);
                tree.insert_tokens(&side_guard, "t1");
                tree.insert_tokens(&side[..s_len - 1], "t2");
                tree.insert_tokens(&side[..s_len - 2], "t2");
                // Keep total balance >= min_balance so only tracker_shrank on `side` grants retries.
                let pad_len = 2 * (pass - 2);
                let pad: Vec<TokenId> = (434_900..434_900 + pad_len as u32).collect();
                tree.insert_tokens(&pad, "t1");
                // Touch every other leaf newest so LRU evicts prev side_guard -> side[s_len-1] -> side[s_len-2].
                tree.insert_tokens(&prev_trunk_guard, "t1");
                tree.insert_tokens(&trunk_guard, "t1");
                tree.insert_tokens(&side_guard, "t1");
                let cur = tree.tenant_token_size(&tenant("t1"));
                tree.evict_tenant(&tenant("t1"), cur - 3);
                tree.evict_tenant(&tenant("t2"), 0);
            }
        },
        || {
            tree.evict_tenant(&tenant("t2"), 0);
        },
        |recollect_pass| {
            if recollect_pass == 2 {
                assert_eq!(
                    tree.match_prefix_with_counts(&side).matched_token_count,
                    side.len(),
                    "side branch must survive pass 1 into the tracker"
                );
            } else if recollect_pass == 3 {
                assert_eq!(
                    tree.match_prefix_with_counts(&side[..side.len() - 2])
                        .matched_token_count,
                    side.len() - 2,
                    "side branch must survive pass 2 into coalescing"
                );
                checked_coalesce_pass = true;
            }
        },
    );
    let branch_compared = PURGE_TRACKER_COMPARED_TOKENS.with(|n| n.get());

    assert!(checked_coalesce_pass);
    assert!(
        branch_passes >= 7,
        "surviving side branch must remain tracked after coalescing to grant broken-link retries (ran {branch_passes} passes)"
    );
    assert!(
        branch_compared <= 6 * total,
        "coalescing around a live branch point must stay linear (compared {branch_compared} tokens for total={total}, expected <= {})",
        6 * total
    );
    assert_eq!(tree.tenant_token_size(&tenant("t1")), 0);
    assert_eq!(reachable_tokens(&tree, "t1"), 0);
    assert_prefix_ownership_and_counts(&tree, &["t1", "t2"]);

    // Direct BranchTracker check: contiguous continuation + surviving side child both stay reachable.
    let mut edges = Vec::new();
    let mut parent_edge = 0usize;
    for &tok in &trunk[..branch_at + 12] {
        edges.push((parent_edge, TokenSpan::from_slice(&[tok])));
        parent_edge = edges.len();
    }
    let side_span = TokenSpan::from_slice(&side[branch_at..]);
    edges.push((branch_at, side_span.clone()));
    let mut bt = BranchTracker::from_edges(edges, 1);
    let unified = TokenSpan::from_slice(&trunk[..branch_at + 12]);
    let prefix_span = unified.subspan(0, branch_at);
    let cont_span = unified.subspan(branch_at, 12);
    assert!(prefix_span.is_contiguous_with(&cont_span));
    let at_branch = bt
        .mark_edge((0, 0), prefix_span.clone(), 1)
        .expect("mark prefix");
    assert!(bt.mark_edge(at_branch, cont_span.clone(), 1).is_some());
    assert!(bt.mark_edge(at_branch, side_span.clone(), 1).is_some());
    assert!(!bt.finish_mark(1));

    let head = *bt.nodes[0]
        .children
        .get(&page_key_of(&trunk[..1], 1))
        .expect("coalesced prefix head");
    assert_eq!(bt.nodes[head].tokens.len(), branch_at);
    assert_eq!(bt.nodes[head].children.len(), 2);
    assert_eq!(bt.active.len(), 3);
    let at_branch = bt
        .mark_edge((0, 0), prefix_span, 1)
        .expect("re-mark coalesced prefix");
    assert!(bt.might_match(at_branch, &cont_span, 1));
    assert!(bt.might_match(at_branch, &side_span, 1));
    assert!(bt.mark_edge(at_branch, cont_span, 1).is_some());
    assert!(bt
        .mark_edge(at_branch, side_span.subspan(0, side_tail_len - 1), 1)
        .is_some());
    assert!(
        bt.finish_mark(1),
        "shrinking side branch after coalescing must register progress"
    );
}

#[test]
fn evict_by_size_revalidates_live_budget_after_size_guard_wait() {
    use dashmap::try_result::TryResult;

    let tree = TokenTree::with_config(1, EvictionPolicy::Lru);
    let b: Vec<TokenId> = (434_000..434_016).collect();
    let a: [TokenId; 1] = [434_100];

    let t1 = "t1";
    tree.insert_tokens(&b, t1);
    let t2 = {
        let _t1_guard = tree.tenant_token_count.get_mut(t1).expect("t1 size row");
        (2u32..256)
            .map(|i| format!("t{i}"))
            .find(|cand| {
                !matches!(
                    tree.tenant_token_count.try_get_mut(cand.as_str()),
                    TryResult::Locked
                )
            })
            .expect("find tenant on a distinct size-row shard")
    };
    tree.insert_tokens(&a, &t2);
    assert_eq!(tree.total_token_size(), 17);

    let b_node = Arc::clone(
        tree.root
            .children
            .get(&page_key_of(&b, 1))
            .expect("root B")
            .value(),
    );
    let timeout = Duration::from_secs(2);
    let done = AtomicBool::new(false);

    thread::scope(|scope| {
        let t1_reader = tree.tenant_token_count.get(t1).expect("t1 size reader");
        let evictor = scope.spawn(|| {
            tree.evict_tenant_by_size(16);
            done.store(true, Ordering::Release);
        });

        let deadline = Instant::now() + timeout;
        let mut parked = false;
        while !done.load(Ordering::Acquire) && Instant::now() < deadline {
            if b_node.leaf_state.load(Ordering::Acquire) & LEAF_EVICTING != 0
                && b_node.write_lock.try_lock().is_none()
            {
                parked = true;
                break;
            }
            thread::yield_now();
        }
        if !parked {
            drop(t1_reader);
            evictor.join().unwrap();
            panic!("evictor never blocked on t1 size row while holding B's guards");
        }

        tree.remove_tenant_all(&tenant(&t2));
        assert_eq!(tree.total_token_size(), 16);

        // Refresh B via the unguarded exact hit path while EvictGuard is held on B.
        let hit = tree.match_and_insert_with(&b, |_| Some(t1));
        assert_eq!(hit.matched_token_count, 16);

        drop(t1_reader);
        evictor.join().unwrap();
    });

    assert_eq!(
        tree.total_token_size(),
        16,
        "size sweep must not discard refreshed root B after live total already reached max_size"
    );
    assert_eq!(tree.tenant_token_size(&tenant(t1)), 16);
    assert_eq!(reachable_tokens(&tree, t1), 16);
    assert_eq!(tree.match_prefix_with_counts(&b).matched_token_count, 16);
    assert_prefix_ownership_and_counts(&tree, &[t1, &t2]);

    // Same live-limit revalidation for per-tenant eviction after waiting on a leaf guard.
    let tree = TokenTree::with_config(1, EvictionPolicy::Lru);
    tree.insert_tokens(&b, t1);
    tree.insert_tokens(&a, t1);
    assert_eq!(tree.tenant_token_size(&tenant(t1)), 17);

    let b_node = Arc::clone(
        tree.root
            .children
            .get(&page_key_of(&b, 1))
            .expect("root B")
            .value(),
    );
    let done = AtomicBool::new(false);

    thread::scope(|scope| {
        let mut b_extend = ExtendGuard::unlocked(Arc::clone(&b_node));
        b_extend.acquire();
        let evictor = scope.spawn(|| {
            tree.evict_tenant(&tenant(t1), 16);
            done.store(true, Ordering::Release);
        });

        let deadline = Instant::now() + timeout;
        let mut parked = false;
        while !done.load(Ordering::Acquire) && Instant::now() < deadline {
            if b_node.leaf_state.load(Ordering::Acquire) & LEAF_EVICTING != 0 {
                parked = true;
                break;
            }
            thread::yield_now();
        }
        if !parked {
            drop(b_extend);
            evictor.join().unwrap();
            panic!("per-tenant evictor never waited on B's ExtendGuard");
        }

        // Refresh B so A is now older under LRU, then evict A down to 16 tokens.
        let hit = tree.match_and_insert_with(&b, |_| Some(t1));
        assert_eq!(hit.matched_token_count, 16);
        tree.evict_tenant(&tenant(t1), 16);
        assert_eq!(tree.tenant_token_size(&tenant(t1)), 16);

        drop(b_extend);
        evictor.join().unwrap();
    });

    assert_eq!(
        tree.tenant_token_size(&tenant(t1)),
        16,
        "per-tenant eviction must not strip B after live tenant count already reached max_tokens"
    );
    assert_eq!(reachable_tokens(&tree, t1), 16);
    assert_eq!(tree.match_prefix_with_counts(&b).matched_token_count, 16);
    assert_prefix_ownership_and_counts(&tree, &[t1]);
}

#[test]
fn evict_tenant_caches_unowned_ancestors_and_revalidates_nearest_owner() {
    let depth = 64usize;
    let children = 64usize;
    let prefix: Vec<TokenId> = (435_000..435_000 + depth as u32).collect();
    let unrelated: [TokenId; 1] = [435_500];

    let tree = TokenTree::with_config(1, EvictionPolicy::Fifo);
    tree.insert_tokens(&prefix, "t1");
    for split_at in 1..depth {
        tree.insert_tokens(&prefix[..split_at], "t2");
    }
    tree.evict_tenant(&tenant("t2"), 0);
    for i in 0..children {
        let mut child = prefix.clone();
        child.push(435_100 + i as u32);
        tree.insert_tokens(&child, "t1");
    }
    tree.insert_tokens(&unrelated, "t1");

    EVICT_ANCESTOR_HOPS.with(|n| n.set(0));
    let mut inner_hops = 0usize;
    let mut stripped = false;
    tree.evict_tenant_inner(
        &tenant("t1"),
        0,
        || {
            if !stripped {
                stripped = true;
                let before = EVICT_ANCESTOR_HOPS.with(|n| n.get());
                tree.evict_tenant(&tenant("t1"), depth + 1);
                inner_hops += EVICT_ANCESTOR_HOPS.with(|n| n.get()) - before;
            }
        },
        || {},
    );
    let hops = EVICT_ANCESTOR_HOPS.with(|n| n.get()) - inner_hops;

    assert_eq!(tree.tenant_token_size(&tenant("t1")), 0);
    assert_eq!(reachable_tokens(&tree, "t1"), 0);
    assert!(
        hops <= 4 * (children + depth),
        "evict_tenant performed {hops} ancestor hops for {children} stale siblings under {depth} unowned ancestors (expected <= {})",
        4 * (children + depth)
    );
    assert_prefix_ownership_and_counts(&tree, &["t1", "t2"]);

    // Caching unowned hops must still revalidate the nearest owned ancestor once its blocker clears.
    let g_prefix: Vec<TokenId> = (436_000..436_000 + (depth + 1) as u32).collect();
    let s_path: [TokenId; 2] = [g_prefix[0], 436_999];
    let tree = TokenTree::with_config(1, EvictionPolicy::Fifo);
    tree.insert_tokens(&g_prefix, "t1");
    tree.insert_tokens(&g_prefix, "t2");
    for split_at in 1..=depth {
        tree.insert_tokens(&g_prefix[..split_at], "t2");
    }
    for i in 0..children {
        let mut child = g_prefix.clone();
        child.push(436_100 + i as u32);
        tree.insert_tokens(&child, "t1");
    }

    let g_node = Arc::clone(
        tree.root
            .children
            .get(&page_key_of(&g_prefix[..1], 1))
            .expect("root G")
            .value(),
    );
    let first_chain_child = Arc::clone(
        g_node
            .children
            .get(&page_key_of(&g_prefix[1..2], 1))
            .expect("chain child under G")
            .value(),
    );

    EVICT_ANCESTOR_HOPS.with(|n| n.set(0));
    let mut inner_hops = 0usize;
    let mut steps = 0usize;
    let mut s_node: Option<NodeRef> = None;
    tree.evict_tenant_inner(
        &tenant("t1"),
        0,
        || {
            steps += 1;
            if steps == 1 {
                // Insert S after outer collection so no stale heap entry for S can promote G.
                tree.insert_tokens(&s_path, "t1");
                let inserted_s = Arc::clone(
                    g_node
                        .children
                        .get(&page_key_of(&s_path[1..], 1))
                        .expect("sibling S")
                        .value(),
                );
                let before = EVICT_ANCESTOR_HOPS.with(|n| n.get());
                tree.evict_tenant(&tenant("t1"), 2);
                inner_hops += EVICT_ANCESTOR_HOPS.with(|n| n.get()) - before;
                assert_eq!(tree.tenant_token_size(&tenant("t1")), 2);
                assert!(g_node.tenant_last_access_time.contains_key("t1"));
                assert!(inserted_s.tenant_last_access_time.contains_key("t1"));
                assert!(!first_chain_child.tenant_last_access_time.contains_key("t1"));
                s_node = Some(inserted_s);
            } else if steps == children / 2 {
                let before = EVICT_ANCESTOR_HOPS.with(|n| n.get());
                let _ = tree.remove_tenant_and_cleanup(
                    s_node.as_ref().expect("S inserted on step 1"),
                    &tenant("t1"),
                );
                inner_hops += EVICT_ANCESTOR_HOPS.with(|n| n.get()) - before;
            }
        },
        || {},
    );
    let hops = EVICT_ANCESTOR_HOPS.with(|n| n.get()) - inner_hops;

    assert_eq!(
        tree.tenant_token_size(&tenant("t1")),
        0,
        "cached unowned chain must revalidate nearest owner G once sibling S clears"
    );
    assert_eq!(reachable_tokens(&tree, "t1"), 0);
    assert!(
        hops <= 4 * (children + depth),
        "evict_tenant performed {hops} ancestor hops across blocked-then-eligible owner G (expected <= {})",
        4 * (children + depth)
    );
    assert_prefix_ownership_and_counts(&tree, &["t1", "t2"]);
}

#[test]
fn branch_tracker_coalesces_from_chain_heads_without_repeated_child_reparenting() {
    let dead_count = 288usize;
    let chain_len = 32usize;
    let fanout = 256usize;
    let chain: Vec<TokenId> = (437_500..437_500 + chain_len as u32).collect();

    let mut edges = Vec::with_capacity(dead_count + chain_len + fanout);
    for i in 0..dead_count {
        edges.push((0usize, TokenSpan::from_slice(&[437_000 + i as u32])));
    }
    let mut parent_edge = 0usize;
    for &tok in &chain {
        edges.push((parent_edge, TokenSpan::from_slice(&[tok])));
        parent_edge = edges.len();
    }
    let chain_tail_edge = parent_edge;
    let child_spans: Vec<TokenSpan> = (0..fanout)
        .map(|i| TokenSpan::from_slice(&[438_000 + i as u32]))
        .collect();
    for span in &child_spans {
        edges.push((chain_tail_edge, span.clone()));
    }

    let mut tracker = BranchTracker::from_edges(edges, 1);
    assert_eq!(tracker.active.len(), dead_count + chain_len + fanout);

    PURGE_TRACKER_REPARENTS.with(|n| n.set(0));
    let contiguous_chain = TokenSpan::from_slice(&chain);
    let cursor = tracker
        .mark_edge((0, 0), contiguous_chain.clone(), 1)
        .expect("mark contiguous chain");
    for span in &child_spans {
        assert!(tracker.mark_edge(cursor, span.clone(), 1).is_some());
    }
    assert!(tracker.finish_mark(1));

    let reparents = PURGE_TRACKER_REPARENTS.with(|n| n.get());
    assert!(
        reparents <= fanout,
        "coalescing rewrote {reparents} child parent links for {chain_len}-node chain with {fanout} children (expected <= {fanout})"
    );
    assert_eq!(tracker.active.len(), 1 + fanout);

    let head = *tracker.nodes[0]
        .children
        .get(&page_key_of(&chain, 1))
        .expect("coalesced chain head");
    assert_eq!(tracker.nodes[head].tokens.len(), chain_len);
    assert_eq!(tracker.nodes[head].children.len(), fanout);
    for &child_id in tracker.nodes[head].children.values() {
        assert_eq!(tracker.nodes[child_id].parent, head);
    }

    let cursor = tracker
        .mark_edge((0, 0), contiguous_chain, 1)
        .expect("re-mark coalesced chain");
    for span in &child_spans {
        assert!(tracker.might_match(cursor, span, 1));
        assert!(tracker.mark_edge(cursor, span.clone(), 1).is_some());
    }
    assert!(!tracker.finish_mark(1));
    assert_eq!(tracker.alive_tokens, chain_len + fanout);
}

#[test]
fn remove_tenant_all_recycles_merged_tracker_node_slots() {
    let k = 16usize;
    let cycles = 2 * k;
    let total = cycles + k + 4;
    let full: Vec<TokenId> = (439_000..439_000 + total as u32).collect();
    let tree = TokenTree::with_config(1, EvictionPolicy::Lru);
    tree.insert_tokens(&full, "t1");

    PURGE_TRACKER_PEAK_NODES.with(|n| n.set(0));
    let mut passes = 0usize;
    tree.remove_tenant_all_inner(
        &tenant("t1"),
        |pass| {
            passes = pass;
            if pass > cycles {
                return;
            }
            let n = total - (pass - 1);
            tree.insert_tokens(&full[..n - 1], "t2");
            tree.evict_tenant(&tenant("t1"), 0);
            tree.evict_tenant(&tenant("t2"), 0);
            if pass % 2 == 1 {
                for split_at in 1..=k {
                    tree.insert_tokens(&full[..split_at], "t1");
                }
            }
            tree.insert_tokens(&full[..n - 1], "t1");
        },
        || {},
        |_| {},
    );

    let peak_nodes = PURGE_TRACKER_PEAK_NODES.with(|n| n.get());
    assert_eq!(passes, cycles + 1);
    assert!(
        peak_nodes <= k + 4,
        "repeated split/merge cycles accumulated {peak_nodes} tracker node slots for k={k} across {cycles} retries (expected <= {})",
        k + 4
    );
    assert_eq!(tree.tenant_token_size(&tenant("t1")), 0);
    assert_eq!(reachable_tokens(&tree, "t1"), 0);
    assert_prefix_ownership_and_counts(&tree, &["t1", "t2"]);
}

#[test]
fn evict_tenant_revalidates_cached_unowned_ancestors_after_reattachment() {
    // Direct reattachment onto a node cached as Root: stale [1,2] caches [1] -> Root, then
    // reinserting [1,3] for t1 before its pop must still promote and evict [1].
    let tree = TokenTree::with_config(1, EvictionPolicy::Fifo);
    let p12 = [440_001, 440_002];
    let p13 = [440_001, 440_003];
    let p9 = [440_009];
    tree.insert_tokens(&p12, "t1");
    tree.insert_tokens(&p12, "t2");
    tree.insert_tokens(&p13, "t1");
    tree.insert_tokens(&p13, "t2");
    tree.insert_tokens(&p9, "t1");

    let root_1 = Arc::clone(
        tree.root
            .children
            .get(&page_key_of(&p12[..1], 1))
            .expect("root [1]")
            .value(),
    );

    let mut steps = 0usize;
    tree.evict_tenant_inner(
        &tenant("t1"),
        0,
        || {
            steps += 1;
            if steps == 1 {
                tree.evict_tenant(&tenant("t1"), 1);
                assert_eq!(tree.tenant_token_size(&tenant("t1")), 1);
                assert!(!root_1.tenant_last_access_time.contains_key("t1"));
            } else if steps == 2 {
                tree.insert_tokens(&p13, "t1");
                assert!(root_1.tenant_last_access_time.contains_key("t1"));
                assert_eq!(tree.tenant_token_size(&tenant("t1")), 3);
            }
        },
        || {},
    );
    assert_eq!(
        tree.tenant_token_size(&tenant("t1")),
        0,
        "reattached ancestor [1] must be promoted and evicted after cached Root shortcut invalidation"
    );
    assert_eq!(reachable_tokens(&tree, "t1"), 0);
    assert_eq!(tree.tenant_token_size(&tenant("t2")), 3);
    assert_prefix_ownership_and_counts(&tree, &["t1", "t2"]);

    // Mid-chain reattachment below a cached Root chain: [3] stays unowned while [1,2] reattach.
    let tree = TokenTree::with_config(1, EvictionPolicy::Fifo);
    let p1234 = [441_001, 441_002, 441_003, 441_004];
    let p1235 = [441_001, 441_002, 441_003, 441_005];
    let p9 = [441_009];
    tree.insert_tokens(&p1234, "t1");
    tree.insert_tokens(&p1234, "t2");
    tree.insert_tokens(&p1234[..1], "t2");
    tree.insert_tokens(&p1234[..2], "t2");
    tree.insert_tokens(&p1235, "t1");
    tree.insert_tokens(&p1235, "t2");
    tree.insert_tokens(&p9, "t1");

    let mut steps = 0usize;
    tree.evict_tenant_inner(
        &tenant("t1"),
        0,
        || {
            steps += 1;
            if steps == 1 {
                tree.evict_tenant(&tenant("t1"), 1);
                assert_eq!(tree.tenant_token_size(&tenant("t1")), 1);
            } else if steps == 2 {
                tree.insert_tokens(&p1234[..2], "t1");
                assert_eq!(tree.tenant_token_size(&tenant("t1")), 3);
            }
        },
        || {},
    );
    assert_eq!(
        tree.tenant_token_size(&tenant("t1")),
        0,
        "mid-chain reattachment under cached Root chain must promote [2] and [1]"
    );
    assert_eq!(reachable_tokens(&tree, "t1"), 0);
    assert_prefix_ownership_and_counts(&tree, &["t1", "t2"]);

    // Mid-chain reattachment below a cached Owner(G): [3] stays unowned while [2] reattaches and
    // takes over blocking G once S clears.
    let tree = TokenTree::with_config(1, EvictionPolicy::Fifo);
    let p1234 = [442_001, 442_002, 442_003, 442_004];
    let p1235 = [442_001, 442_002, 442_003, 442_005];
    let s_path = [442_001, 442_008];
    let p9 = [442_009];
    tree.insert_tokens(&p1234, "t1");
    tree.insert_tokens(&p1234, "t2");
    tree.insert_tokens(&p1234[..1], "t2");
    tree.insert_tokens(&p1234[..2], "t2");
    tree.insert_tokens(&p1235, "t1");
    tree.insert_tokens(&p1235, "t2");
    tree.insert_tokens(&p9, "t1");

    let g_node = Arc::clone(
        tree.root
            .children
            .get(&page_key_of(&p1234[..1], 1))
            .expect("root G")
            .value(),
    );
    let mid_2 = Arc::clone(
        g_node
            .children
            .get(&page_key_of(&p1234[1..2], 1))
            .expect("mid [2]")
            .value(),
    );
    let mid_3 = Arc::clone(
        mid_2
            .children
            .get(&page_key_of(&p1234[2..3], 1))
            .expect("mid [3]")
            .value(),
    );
    let mut s_node: Option<NodeRef> = None;
    let mut steps = 0usize;
    tree.evict_tenant_inner(
        &tenant("t1"),
        0,
        || {
            steps += 1;
            if steps == 1 {
                tree.insert_tokens(&s_path, "t1");
                let inserted_s = Arc::clone(
                    g_node
                        .children
                        .get(&page_key_of(&s_path[1..], 1))
                        .expect("blocker S")
                        .value(),
                );
                tree.evict_tenant(&tenant("t1"), 3);
                assert_eq!(tree.tenant_token_size(&tenant("t1")), 3);
                assert!(g_node.tenant_last_access_time.contains_key("t1"));
                assert!(inserted_s.tenant_last_access_time.contains_key("t1"));
                assert!(!mid_2.tenant_last_access_time.contains_key("t1"));
                assert!(!mid_3.tenant_last_access_time.contains_key("t1"));
                s_node = Some(inserted_s);
            } else if steps == 2 {
                tree.insert_tokens(&p1234[..2], "t1");
                let _ = tree.remove_tenant_and_cleanup(
                    s_node.as_ref().expect("S inserted on step 1"),
                    &tenant("t1"),
                );
                assert_eq!(tree.tenant_token_size(&tenant("t1")), 3);
                assert!(mid_2.tenant_last_access_time.contains_key("t1"));
                assert!(!mid_3.tenant_last_access_time.contains_key("t1"));
            }
        },
        || {},
    );
    assert_eq!(
        tree.tenant_token_size(&tenant("t1")),
        0,
        "mid-chain reattachment below cached Owner G must promote [2] and G"
    );
    assert_eq!(reachable_tokens(&tree, "t1"), 0);
    assert_prefix_ownership_and_counts(&tree, &["t1", "t2"]);

    // Concurrent split of a cached Root-top node followed by reattachment onto the new prefix.
    let tree = TokenTree::with_config(1, EvictionPolicy::Fifo);
    let p123 = [443_001, 443_002, 443_003];
    let p124 = [443_001, 443_002, 443_004];
    let p9 = [443_009];
    tree.insert_tokens(&p123, "t1");
    tree.insert_tokens(&p123, "t2");
    tree.insert_tokens(&p124, "t1");
    tree.insert_tokens(&p124, "t2");
    tree.insert_tokens(&p9, "t1");

    let mut steps = 0usize;
    tree.evict_tenant_inner(
        &tenant("t1"),
        0,
        || {
            steps += 1;
            if steps == 1 {
                tree.evict_tenant(&tenant("t1"), 1);
                assert_eq!(tree.tenant_token_size(&tenant("t1")), 1);
            } else if steps == 2 {
                tree.insert_tokens(&p123[..1], "t2");
                tree.insert_tokens(&p123[..1], "t1");
                assert_eq!(tree.tenant_token_size(&tenant("t1")), 2);
            }
        },
        || {},
    );
    assert_eq!(
        tree.tenant_token_size(&tenant("t1")),
        0,
        "split of cached Root-top node must invalidate shortcut and evict reattached prefix"
    );
    assert_eq!(reachable_tokens(&tree, "t1"), 0);
    assert_prefix_ownership_and_counts(&tree, &["t1", "t2"]);

    // Split of a cached Owner(G)'s `below` hop: a t1 insert ending inside B's edge puts a new
    // prefix X between G and B with t1 attached, so the shortcut must stop trusting B -> G.
    let tree = TokenTree::with_config(1, EvictionPolicy::Fifo);
    let p1234 = [444_001, 444_002, 444_003, 444_004];
    let p1235 = [444_001, 444_002, 444_003, 444_005];
    let s_path = [444_001, 444_008];
    let p9 = [444_009];
    tree.insert_tokens(&p1234, "t1");
    tree.insert_tokens(&p1234, "t2");
    tree.insert_tokens(&p1234[..1], "t2");
    tree.insert_tokens(&p1235, "t1");
    tree.insert_tokens(&p1235, "t2");
    tree.insert_tokens(&p9, "t1");

    let g_node = Arc::clone(
        tree.root
            .children
            .get(&page_key_of(&p1234[..1], 1))
            .expect("root G")
            .value(),
    );
    let b_node = Arc::clone(
        g_node
            .children
            .get(&page_key_of(&p1234[1..2], 1))
            .expect("two-token B under G")
            .value(),
    );
    assert_eq!(b_node.token_len(), 2);
    assert!(node_parent_is(&b_node, &g_node));
    let mut s_node: Option<NodeRef> = None;
    let mut steps = 0usize;
    tree.evict_tenant_inner(
        &tenant("t1"),
        0,
        || {
            steps += 1;
            if steps == 1 {
                tree.insert_tokens(&s_path, "t1");
                s_node = Some(Arc::clone(
                    g_node
                        .children
                        .get(&page_key_of(&s_path[1..], 1))
                        .expect("blocker S")
                        .value(),
                ));
                tree.evict_tenant(&tenant("t1"), 3);
                assert_eq!(tree.tenant_token_size(&tenant("t1")), 3);
                assert!(g_node.tenant_last_access_time.contains_key("t1"));
                assert!(!b_node.tenant_last_access_time.contains_key("t1"));
            } else if steps == 2 {
                tree.insert_tokens(&p1234[..2], "t1");
                let x_node = Arc::clone(
                    g_node
                        .children
                        .get(&page_key_of(&p1234[1..2], 1))
                        .expect("split prefix X")
                        .value(),
                );
                assert!(!node_parent_is(&b_node, &g_node));
                assert!(node_parent_is(&b_node, &x_node));
                assert!(x_node.tenant_last_access_time.contains_key("t1"));
                assert!(!b_node.tenant_last_access_time.contains_key("t1"));
                let _ = tree.remove_tenant_and_cleanup(
                    s_node.as_ref().expect("S inserted on step 1"),
                    &tenant("t1"),
                );
                assert_eq!(tree.tenant_token_size(&tenant("t1")), 3);
            }
        },
        || {},
    );
    assert_eq!(
        tree.tenant_token_size(&tenant("t1")),
        0,
        "split above cached below B must invalidate Owner(G) shortcut and evict new prefix X"
    );
    assert_eq!(reachable_tokens(&tree, "t1"), 0);
    assert_prefix_ownership_and_counts(&tree, &["t1", "t2"]);
}

#[test]
fn replay_attach_step_rejects_unowned_parent_without_leaking_guards() {
    let tree = TokenTree::new();
    let p = make_tokens(399_000, 1);
    let c = make_tokens(399_100, 1);
    let mut pc = p.clone();
    pc.extend(&c);

    tree.insert_tokens(&p, "t2");
    tree.insert_tokens(&pc, "t2");
    let (_, p_node) = root_child_for(&tree, &p);
    let c_key = page_key_of(&c, PAGE_SIZE);
    let c_node = Arc::clone(p_node.children.get(&c_key).expect("child C").value());
    let t1 = intern_tenant("t1");

    assert!(
        !tree.replay_attach_step(
            Some(&p_node),
            &c_node,
            c_key,
            &t1,
            next_timestamp(),
            false,
            None,
        ),
        "cold attach must fail when parent lost tenant ownership"
    );
    let mut locked = false;
    assert!(
        !tree.replay_attach_step(
            Some(&p_node),
            &c_node,
            c_key,
            &t1,
            next_timestamp(),
            false,
            Some(&mut locked),
        ),
        "terminal cold attach must fail when parent lost tenant ownership"
    );
    assert!(!locked);
    assert!(!c_node.tenant_last_access_time.contains_key("t1"));
    assert_eq!(p_node.leaf_state.load(Ordering::Acquire), 0);
    assert_eq!(c_node.leaf_state.load(Ordering::Acquire), 0);
    assert_prefix_ownership_and_counts(&tree, &["t1", "t2"]);
}

#[test]
fn match_and_insert_ownership_loss_retry_preserves_lru_refresh() {
    struct ClearEvicting<'a>(&'a AtomicU32);
    impl Drop for ClearEvicting<'_> {
        fn drop(&mut self) {
            self.0.fetch_and(!LEAF_EVICTING, Ordering::Release);
        }
    }

    let tree = TokenTree::with_config(1, EvictionPolicy::Lru);
    tree.insert_tokens(&[1], "A");
    tree.insert_tokens(&[1, 2], "A");
    tree.insert_tokens(&[1, 2, 3], "B");
    let nodes = path_nodes(&tree, &[1, 2, 3]);
    assert_eq!(nodes.len(), 3);
    let (n1, n2, n3) = (&nodes[0], &nodes[1], &nodes[2]);
    let b_key = intern_tenant("B");
    *n1.last_tenant.write() = Some(TenantKey::clone(&b_key));
    *n2.last_tenant.write() = Some(TenantKey::clone(&b_key));
    let n2_ts_before = *n2.tenant_last_access_time.get("A").expect("A owns [1,2]");
    let hash = crate::hash_token_path(&[1, 2, 3]);
    let mut refreshed_ts = 0u64;

    thread::scope(|scope| {
        n3.leaf_state.store(LEAF_EVICTING, Ordering::Release);
        let n3_guard = ClearEvicting(&n3.leaf_state);
        let inserter = scope.spawn(|| {
            tree.match_and_insert_with_hash(&[1, 2, 3], Some(hash), |_| Some("A"));
        });

        let deadline = Instant::now() + Duration::from_secs(2);
        while *n2.tenant_last_access_time.get("A").expect("A owns [1,2]") == n2_ts_before
            && Instant::now() < deadline
        {
            thread::yield_now();
        }
        assert!(
            *n2.tenant_last_access_time.get("A").expect("A owns [1,2]") > n2_ts_before,
            "replay never processed [1,2]"
        );

        tree.evict_tenant(&tenant("A"), 1);
        assert!(
            !n2.tenant_last_access_time.contains_key("A"),
            "evict_tenant(A, 1) must strip [1,2] so replay_attach_step triggers retry"
        );
        tree.insert_tokens(&[9], "A");
        tree.insert_tokens(&[1], "A");
        refreshed_ts = *n1.tenant_last_access_time.get("A").expect("A owns [1]");

        drop(n3_guard);
        inserter.join().unwrap();
    });

    let n9 = path_nodes(&tree, &[9]).pop().expect("[9]");
    let ts_n1 = *n1.tenant_last_access_time.get("A").expect("A owns [1]");
    let ts_n9 = *n9.tenant_last_access_time.get("A").expect("A owns [9]");
    assert_eq!(
        ts_n1, refreshed_ts,
        "ownership-loss retry must not overwrite newer LRU stamp on already-replayed [1]"
    );
    assert!(ts_n1 > ts_n9, "refreshed [1] must stay newer than [9]");
    assert_eq!(tree.tenant_token_size(&tenant("A")), 4);
    assert_eq!(reachable_tokens(&tree, "A"), 4);

    tree.evict_tenant(&tenant("A"), 1);
    assert!(
        n1.tenant_last_access_time.contains_key("A"),
        "next eviction to one token must keep [1] instead of older [9]"
    );
    assert_eq!(
        tree.match_prefix_with_counts(&[9]).matched_token_count,
        0,
        "older [9] must be evicted before refreshed [1]"
    );
    assert_eq!(tree.tenant_token_size(&tenant("A")), 1);
    assert_prefix_ownership_and_counts(&tree, &["A", "B"]);
}

#[test]
fn match_and_insert_ownership_loss_retry_preserves_lfu_hits() {
    struct ClearEvicting<'a>(&'a AtomicU32);
    impl Drop for ClearEvicting<'_> {
        fn drop(&mut self) {
            self.0.fetch_and(!LEAF_EVICTING, Ordering::Release);
        }
    }

    let tree = TokenTree::with_config(1, EvictionPolicy::Lfu);
    tree.insert_tokens(&[1], "A");
    tree.insert_tokens(&[1, 2], "A");
    tree.insert_tokens(&[1, 2, 3], "B");
    let nodes = path_nodes(&tree, &[1, 2, 3]);
    assert_eq!(hit_counts(&nodes), vec![3, 2, 1]);
    let (n2, n3) = (&nodes[1], &nodes[2]);
    let hash = crate::hash_token_path(&[1, 2, 3]);

    thread::scope(|scope| {
        n3.leaf_state.store(LEAF_EVICTING, Ordering::Release);
        let n3_guard = ClearEvicting(&n3.leaf_state);
        let inserter = scope.spawn(|| {
            tree.match_and_insert_with_hash(&[1, 2, 3], Some(hash), |_| Some("A"));
        });

        let deadline = Instant::now() + Duration::from_secs(2);
        while n2.hit_count.load(Ordering::Acquire) < 4 && Instant::now() < deadline {
            thread::yield_now();
        }
        assert_eq!(
            n2.hit_count.load(Ordering::Acquire),
            4,
            "replay never processed [1,2] under LFU"
        );

        tree.evict_tenant(&tenant("A"), 1);
        assert!(!n2.tenant_last_access_time.contains_key("A"));
        tree.insert_tokens(&[9], "A");
        tree.insert_tokens(&[1], "A");

        drop(n3_guard);
        inserter.join().unwrap();
    });

    assert_eq!(
        hit_counts(&path_nodes(&tree, &[1, 2, 3])),
        vec![6, 4, 3],
        "ownership-loss retry must not repeat LFU hits on already-replayed [1] and [1,2]"
    );
    assert_eq!(tree.tenant_token_size(&tenant("A")), 4);
    assert_prefix_ownership_and_counts(&tree, &["A", "B"]);
}

#[test]
fn match_and_insert_co_owner_split_during_select_retries_lfu_hits() {
    // Sub-case 1: terminal co-owner node split during select.
    {
        let tree = TokenTree::with_config(1, EvictionPolicy::Lfu);
        tree.insert_tokens(&[1, 2], "A");
        tree.insert_tokens(&[1, 2], "B");
        assert_eq!(path_nodes(&tree, &[1, 2]).len(), 1);

        tree.match_and_insert_with(&[1, 2], |matched| {
            tree.insert_tokens(&[1], "C");
            Some(if matched.tenant.as_ref() == "A" {
                "B"
            } else {
                "A"
            })
        });

        assert_eq!(
            hit_counts(&path_nodes(&tree, &[1, 2])),
            vec![5, 4],
            "reparented terminal co-owner must retry and add the fifth LFU hit to [1]"
        );
        assert_prefix_ownership_and_counts(&tree, &["A", "B", "C"]);
    }

    // Sub-case 2: non-terminal co-owner node split during select.
    {
        let tree = TokenTree::with_config(1, EvictionPolicy::Lfu);
        tree.insert_tokens(&[1, 2], "A");
        tree.insert_tokens(&[1, 2], "B");
        tree.insert_tokens(&[1, 2, 3], "A");
        tree.insert_tokens(&[1, 2, 3], "B");
        let nodes = path_nodes(&tree, &[1, 2, 3]);
        assert_eq!(nodes.len(), 2);
        let a_key = intern_tenant("A");
        for node in &nodes {
            *node.last_tenant.write() = Some(TenantKey::clone(&a_key));
        }

        tree.match_and_insert_with(&[1, 2, 3], |_| {
            tree.insert_tokens(&[1], "C");
            Some("B")
        });

        assert_eq!(
            hit_counts(&path_nodes(&tree, &[1, 2, 3])),
            vec![7, 6, 4],
            "reparented non-terminal co-owner must retry and increment split prefix [1]"
        );
        assert_prefix_ownership_and_counts(&tree, &["A", "B", "C"]);
    }

    // Sub-case 3: already-replayed ancestor [0] before a reparented co-owner suffix [1,2].
    {
        let tree = TokenTree::with_config(1, EvictionPolicy::Lfu);
        tree.insert_tokens(&[0], "A");
        tree.insert_tokens(&[0, 1, 2], "A");
        tree.insert_tokens(&[0, 1, 2], "B");
        let nodes = path_nodes(&tree, &[0, 1, 2]);
        assert_eq!(nodes.len(), 2);
        let a_key = intern_tenant("A");
        for node in &nodes {
            *node.last_tenant.write() = Some(TenantKey::clone(&a_key));
        }

        tree.match_and_insert_with(&[0, 1, 2], |_| {
            tree.insert_tokens(&[0, 1], "C");
            Some("B")
        });

        assert_eq!(
            hit_counts(&path_nodes(&tree, &[0, 1, 2])),
            vec![6, 5, 4],
            "retry on reparented [1,2] must credit [1] without double-hitting already-replayed [0]"
        );
        assert_prefix_ownership_and_counts(&tree, &["A", "B", "C"]);
    }
}

#[test]
fn match_and_insert_older_recreated_tenant_row_refreshed_on_retry() {
    struct ClearEvicting<'a>(&'a AtomicU32);
    impl Drop for ClearEvicting<'_> {
        fn drop(&mut self) {
            self.0.fetch_and(!LEAF_EVICTING, Ordering::Release);
        }
    }

    // Retry path when a paused older request recreates A on [1] before a newer [1,2] retries.
    {
        let tree = TokenTree::with_config(1, EvictionPolicy::Lru);
        tree.insert_tokens(&[1], "A");
        tree.insert_tokens(&[1, 2], "A");
        let n1 = path_nodes(&tree, &[1]).pop().expect("[1]");

        let ts_b9 = thread::scope(|scope| {
            let (paused_tx, paused_rx) = mpsc::channel();
            let (resume_tx, resume_rx) = mpsc::channel();
            let (done_tx, done_rx) = mpsc::channel();
            let tree_ref = &tree;
            let older = scope.spawn(move || {
                tree_ref.match_and_insert_with(&[1], |_| {
                    paused_tx.send(()).unwrap();
                    match resume_rx.recv_timeout(Duration::from_secs(2)) {
                        Ok(()) => Some("A"),
                        Err(mpsc::RecvTimeoutError::Disconnected) => None,
                        Err(mpsc::RecvTimeoutError::Timeout) => {
                            panic!("older request timed out waiting for resume")
                        }
                    }
                });
                let _ = done_tx.send(());
            });
            paused_rx
                .recv_timeout(Duration::from_secs(2))
                .expect("older request entered select");

            tree.insert_tokens(&[9], "B");
            let n9 = path_nodes(&tree, &[9]).pop().expect("[9]");
            let ts_b9 = *n9.tenant_last_access_time.get("B").expect("B owns [9]");

            tree.match_and_insert_with(&[1, 2], |_| {
                tree.insert_tokens(&[1], "B");
                tree.evict_tenant(&tenant("A"), 0);
                resume_tx.send(()).unwrap();
                done_rx
                    .recv_timeout(Duration::from_secs(2))
                    .expect("older request finished");
                let recreated = *n1
                    .tenant_last_access_time
                    .get("A")
                    .expect("older request recreated A on [1]");
                assert!(
                    recreated < ts_b9,
                    "recreated stamp must start older than B's [9]"
                );
                Some("A")
            });
            older.join().unwrap();
            ts_b9
        });

        let ts_a1 = *n1.tenant_last_access_time.get("A").expect("A owns [1]");
        assert!(
            ts_a1 > ts_b9,
            "retry must advance A's recreated [1] stamp past B's [9] ({ts_a1} <= {ts_b9})"
        );
        tree.evict_tenant(&tenant("A"), 1);
        tree.evict_tenant_by_size(2);
        assert!(
            n1.tenant_last_access_time.contains_key("A"),
            "evicting tree to 2 must keep newer A on [1]"
        );
        assert_eq!(
            tree.match_prefix_with_counts(&[9]).matched_token_count,
            0,
            "older B's [9] must evict before newer A's [1]"
        );
        assert_prefix_ownership_and_counts(&tree, &["A", "B"]);
    }

    // Retry-only path: older request recreates A on [1] after replay step 0 already finished,
    // so only `insert_from_inner::<true>` touches [1].
    {
        let tree = TokenTree::with_config(1, EvictionPolicy::Lru);
        tree.insert_tokens(&[1], "A");
        tree.insert_tokens(&[1], "C");
        tree.insert_tokens(&[1, 2], "B");
        let nodes = path_nodes(&tree, &[1, 2]);
        let (n1, n2) = (&nodes[0], &nodes[1]);
        *n1.last_tenant.write() = Some(intern_tenant("A"));

        let hash = crate::hash_token_path(&[1, 2]);

        let ts_c9 = thread::scope(|scope| {
            let (paused_tx, paused_rx) = mpsc::channel();
            let (resume_tx, resume_rx) = mpsc::channel();
            let (done_tx, done_rx) = mpsc::channel();
            let (in_select_tx, in_select_rx) = mpsc::channel();
            let (allow_replay_tx, allow_replay_rx) = mpsc::channel();
            let tree_ref = &tree;
            let older = scope.spawn(move || {
                tree_ref.match_and_insert_with(&[1], |_| {
                    paused_tx.send(()).unwrap();
                    match resume_rx.recv_timeout(Duration::from_secs(2)) {
                        Ok(()) => Some("A"),
                        Err(mpsc::RecvTimeoutError::Disconnected) => None,
                        Err(mpsc::RecvTimeoutError::Timeout) => {
                            panic!("older request timed out waiting for resume")
                        }
                    }
                });
                let _ = done_tx.send(());
            });
            paused_rx
                .recv_timeout(Duration::from_secs(2))
                .expect("older request entered select");

            tree.insert_tokens(&[9], "C");
            let n9 = path_nodes(&tree, &[9]).pop().expect("[9]");
            let ts_c9 = *n9.tenant_last_access_time.get("C").expect("C owns [9]");
            *n1.last_tenant.write() = Some(intern_tenant("C"));

            let newer = scope.spawn(move || {
                tree_ref.match_and_insert_with_hash(&[1, 2], Some(hash), |_| {
                    in_select_tx.send(()).unwrap();
                    match allow_replay_rx.recv_timeout(Duration::from_secs(2)) {
                        Ok(()) => Some("A"),
                        Err(mpsc::RecvTimeoutError::Disconnected) => None,
                        Err(mpsc::RecvTimeoutError::Timeout) => {
                            panic!("newer request timed out waiting for replay release")
                        }
                    }
                });
            });
            in_select_rx
                .recv_timeout(Duration::from_secs(2))
                .expect("newer request entered select");
            tree.evict_tenant(&tenant("B"), 0);
            n2.leaf_state.store(LEAF_EVICTING, Ordering::Release);
            let n2_guard = ClearEvicting(&n2.leaf_state);
            allow_replay_tx.send(()).unwrap();

            let deadline = Instant::now() + Duration::from_secs(2);
            while n1
                .tenant_last_access_time
                .get("A")
                .is_none_or(|ts| *ts <= ts_c9)
                && Instant::now() < deadline
            {
                thread::yield_now();
            }
            assert!(
                *n1.tenant_last_access_time.get("A").expect("A owns [1]") > ts_c9,
                "newer replay never completed step 0 on [1]"
            );

            tree.evict_tenant(&tenant("A"), 0);
            resume_tx.send(()).unwrap();
            done_rx
                .recv_timeout(Duration::from_secs(2))
                .expect("older request finished");
            let recreated = *n1
                .tenant_last_access_time
                .get("A")
                .expect("older request recreated A on [1]");
            assert!(recreated < ts_c9);

            drop(n2_guard);
            newer.join().unwrap();
            older.join().unwrap();
            ts_c9
        });

        let ts_a1 = *n1.tenant_last_access_time.get("A").expect("A owns [1]");
        assert!(
            ts_a1 > ts_c9,
            "retry on already-replayed [1] must merge newer stamp ({ts_a1} <= {ts_c9})"
        );
        tree.evict_tenant(&tenant("A"), 1);
        tree.evict_tenant_by_size(2);
        assert!(n1.tenant_last_access_time.contains_key("A"));
        assert_eq!(tree.match_prefix_with_counts(&[9]).matched_token_count, 0);
        assert_prefix_ownership_and_counts(&tree, &["A", "B", "C"]);
    }
}

#[test]
fn match_and_insert_older_recreated_tenant_row_refreshed_on_owned_replay() {
    // Non-retry terminal stamped-owner branch.
    {
        let tree = TokenTree::with_config(1, EvictionPolicy::Lru);
        tree.insert_tokens(&[1], "A");
        let n1 = path_nodes(&tree, &[1]).pop().expect("[1]");

        let ts_b9 = thread::scope(|scope| {
            let (paused_tx, paused_rx) = mpsc::channel();
            let (resume_tx, resume_rx) = mpsc::channel();
            let (done_tx, done_rx) = mpsc::channel();
            let tree_ref = &tree;
            let older = scope.spawn(move || {
                tree_ref.match_and_insert_with(&[1], |_| {
                    paused_tx.send(()).unwrap();
                    match resume_rx.recv_timeout(Duration::from_secs(2)) {
                        Ok(()) => Some("A"),
                        Err(mpsc::RecvTimeoutError::Disconnected) => None,
                        Err(mpsc::RecvTimeoutError::Timeout) => {
                            panic!("older request timed out waiting for resume")
                        }
                    }
                });
                let _ = done_tx.send(());
            });
            paused_rx
                .recv_timeout(Duration::from_secs(2))
                .expect("older request entered select");

            tree.insert_tokens(&[9], "B");
            let n9 = path_nodes(&tree, &[9]).pop().expect("[9]");
            let ts_b9 = *n9.tenant_last_access_time.get("B").expect("B owns [9]");

            tree.match_and_insert_with(&[1], |_| {
                tree.insert_tokens(&[1], "B");
                tree.evict_tenant(&tenant("A"), 0);
                resume_tx.send(()).unwrap();
                done_rx
                    .recv_timeout(Duration::from_secs(2))
                    .expect("older request finished");
                let recreated = *n1
                    .tenant_last_access_time
                    .get("A")
                    .expect("older request recreated A on [1]");
                assert!(recreated < ts_b9);
                Some("A")
            });
            older.join().unwrap();
            ts_b9
        });

        let ts_a1 = *n1.tenant_last_access_time.get("A").expect("A owns [1]");
        assert!(
            ts_a1 > ts_b9,
            "terminal owned replay must advance stale recreated stamp ({ts_a1} <= {ts_b9})"
        );
        tree.evict_tenant_by_size(2);
        assert!(
            n1.tenant_last_access_time.contains_key("A"),
            "evicting tree to 2 must keep newer A on [1]"
        );
        assert_eq!(tree.match_prefix_with_counts(&[9]).matched_token_count, 0);
        assert_prefix_ownership_and_counts(&tree, &["A", "B"]);
    }

    // Non-retry non-terminal stamped-owner branch.
    {
        let tree = TokenTree::with_config(1, EvictionPolicy::Lru);
        tree.insert_tokens(&[1], "A");
        tree.insert_tokens(&[1, 2], "A");
        tree.insert_tokens(&[1, 2], "B");
        let nodes = path_nodes(&tree, &[1, 2]);
        let (n1, n2) = (&nodes[0], &nodes[1]);
        let a_key = intern_tenant("A");
        *n1.last_tenant.write() = Some(TenantKey::clone(&a_key));
        *n2.last_tenant.write() = Some(TenantKey::clone(&a_key));

        let ts_b9 = thread::scope(|scope| {
            let (paused_tx, paused_rx) = mpsc::channel();
            let (resume_tx, resume_rx) = mpsc::channel();
            let (done_tx, done_rx) = mpsc::channel();
            let tree_ref = &tree;
            let older = scope.spawn(move || {
                tree_ref.match_and_insert_with(&[1], |_| {
                    paused_tx.send(()).unwrap();
                    match resume_rx.recv_timeout(Duration::from_secs(2)) {
                        Ok(()) => Some("A"),
                        Err(mpsc::RecvTimeoutError::Disconnected) => None,
                        Err(mpsc::RecvTimeoutError::Timeout) => {
                            panic!("older request timed out waiting for resume")
                        }
                    }
                });
                let _ = done_tx.send(());
            });
            paused_rx
                .recv_timeout(Duration::from_secs(2))
                .expect("older request entered select");

            tree.insert_tokens(&[9], "B");
            let n9 = path_nodes(&tree, &[9]).pop().expect("[9]");
            let ts_b9 = *n9.tenant_last_access_time.get("B").expect("B owns [9]");
            *n1.last_tenant.write() = Some(TenantKey::clone(&a_key));
            *n2.last_tenant.write() = Some(TenantKey::clone(&a_key));

            tree.match_and_insert_with(&[1, 2], |_| {
                tree.evict_tenant(&tenant("A"), 0);
                tree.insert_tokens(&[1, 2], "B");
                resume_tx.send(()).unwrap();
                done_rx
                    .recv_timeout(Duration::from_secs(2))
                    .expect("older request finished");
                let recreated = *n1
                    .tenant_last_access_time
                    .get("A")
                    .expect("older request recreated A on [1]");
                assert!(recreated < ts_b9);
                Some("A")
            });
            older.join().unwrap();
            ts_b9
        });

        let ts_a1 = *n1.tenant_last_access_time.get("A").expect("A owns [1]");
        assert!(
            ts_a1 > ts_b9,
            "non-terminal owned replay must advance stale recreated stamp ({ts_a1} <= {ts_b9})"
        );
        tree.evict_tenant(&tenant("A"), 1);
        tree.evict_tenant_by_size(3);
        assert!(n1.tenant_last_access_time.contains_key("A"));
        assert_eq!(tree.match_prefix_with_counts(&[9]).matched_token_count, 0);
        assert_prefix_ownership_and_counts(&tree, &["A", "B"]);
    }
}

#[test]
fn match_and_insert_lfu_replay_serializes_with_concurrent_split() {
    struct ClearReplayHook;
    impl Drop for ClearReplayHook {
        fn drop(&mut self) {
            REPLAY_AFTER_PARENT_CHECK.with(|h| *h.borrow_mut() = None);
        }
    }

    fn run_split_race(
        tree: &TokenTree,
        n12: &NodeRef,
        path: &[TokenId],
        selected: &str,
        splitter: &str,
        evict_child_for: Option<&str>,
    ) {
        let splitter_key = intern_tenant(splitter);
        ensure_root_rows(
            &tree.root_tenants,
            &tree.root.tenant_last_access_time,
            &tree.tenant_token_count,
            &splitter_key,
        );

        thread::scope(|scope| {
            let (at_window_tx, at_window_rx) = mpsc::channel();
            let (go_tx, go_rx) = mpsc::channel();
            let target = Arc::clone(n12);
            let inserter = scope.spawn(move || {
                let _clear_hook = ClearReplayHook;
                let mut go_rx = Some(go_rx);
                REPLAY_AFTER_PARENT_CHECK.with(|h| {
                    *h.borrow_mut() = Some(Box::new(move |node: &NodeRef| {
                        if !Arc::ptr_eq(node, &target) {
                            return;
                        }
                        let Some(rx) = go_rx.take() else {
                            return;
                        };
                        at_window_tx.send(()).unwrap();
                        match rx.recv_timeout(Duration::from_secs(2)) {
                            Ok(()) | Err(mpsc::RecvTimeoutError::Disconnected) => {}
                            Err(mpsc::RecvTimeoutError::Timeout) => {
                                panic!("inserter timed out between parent check and LFU update")
                            }
                        }
                    }));
                });
                tree.match_and_insert_with(path, |_| {
                    if let Some(evict_t) = evict_child_for {
                        tree.evict_tenant(&tenant(evict_t), 2);
                    }
                    Some(selected)
                });
            });

            at_window_rx
                .recv_timeout(Duration::from_secs(2))
                .expect("inserter must pause between parent validation and LFU increment");
            assert!(
                n12.write_lock.try_lock().is_none(),
                "replay must hold write_lock between parent validation and LFU increment"
            );

            let prefix_key = page_key_of(&[1], 1);
            let suffix_key = page_key_of(&[2], 1);
            let Entry::Occupied(mut root_entry) = tree.root.children.entry(prefix_key) else {
                panic!("root must hold [1,2]");
            };
            go_tx.send(()).unwrap();
            let write_guard = n12.write_lock.lock();
            let copied_hits = n12.hit_count.load(Ordering::Acquire);

            let tenant_map = n12.tenant_last_access_time.clone();
            let last_tenant = n12.last_tenant.read().clone();
            let prefix_span = TokenSpan::from_slice(&[1]);
            let intermediate = Arc::new(Node {
                buf: prefix_span.buf,
                version: AtomicU32::new(0),
                base: AtomicU32::new(prefix_span.start),
                end: prefix_span.len,
                write_lock: ParkingLotMutex::new(()),
                children: new_children_map(),
                tenant_last_access_time: tenant_map,
                last_tenant: ParkingLotRwLock::new(last_tenant),
                parent: ParkingLotRwLock::new(Arc::downgrade(&tree.root)),
                parent_ptr: AtomicUsize::new(Arc::as_ptr(&tree.root) as usize),
                page_key: ParkingLotRwLock::new(Some(prefix_key)),
                hit_count: AtomicU64::new(copied_hits),
                creation_time: n12.creation_time,
                priority: AtomicI32::new(n12.priority.load(Ordering::Relaxed)),
                leaf_state: AtomicU32::new(0),
                path_hash: AtomicU64::new(0),
            });
            intermediate.children.insert(suffix_key, Arc::clone(n12));
            n12.version.fetch_add(1, Ordering::Relaxed);
            fence(Ordering::Release);
            n12.base.store(1, Ordering::Release);
            n12.set_parent(&intermediate, suffix_key);
            n12.version.fetch_add(1, Ordering::Release);
            let newly_attached = intermediate.touch_tenant(&splitter_key, next_timestamp(), true);
            root_entry.insert(intermediate);
            drop(write_guard);
            drop(root_entry);
            if newly_attached {
                tree.add_tenant_tokens_ref(&splitter_key, 1);
            }

            inserter.join().unwrap();
        });
    }

    // Non-terminal stamped owner without eviction.
    {
        let tree = TokenTree::with_config(1, EvictionPolicy::Lfu);
        tree.insert_tokens(&[1, 2], "A");
        tree.insert_tokens(&[1, 2, 3], "A");
        let n12 = path_nodes(&tree, &[1, 2, 3]).remove(0);
        run_split_race(&tree, &n12, &[1, 2, 3], "A", "B", None);
        assert_eq!(hit_counts(&path_nodes(&tree, &[1, 2, 3])), vec![5, 4, 3]);
        assert_prefix_ownership_and_counts(&tree, &["A", "B"]);
    }

    // Non-terminal stamped owner with detached child forcing retry.
    {
        let tree = TokenTree::with_config(1, EvictionPolicy::Lfu);
        tree.insert_tokens(&[1, 2], "A");
        tree.insert_tokens(&[1, 2, 3], "A");
        let n12 = path_nodes(&tree, &[1, 2, 3]).remove(0);
        run_split_race(&tree, &n12, &[1, 2, 3], "A", "B", Some("A"));
        assert_eq!(hit_counts(&path_nodes(&tree, &[1, 2, 3])), vec![5, 4, 1]);
        assert_prefix_ownership_and_counts(&tree, &["A", "B"]);
    }

    // Terminal stamped owner.
    {
        let tree = TokenTree::with_config(1, EvictionPolicy::Lfu);
        tree.insert_tokens(&[1, 2], "A");
        let n12 = path_nodes(&tree, &[1, 2]).remove(0);
        run_split_race(&tree, &n12, &[1, 2], "A", "B", None);
        assert_eq!(hit_counts(&path_nodes(&tree, &[1, 2])), vec![4, 3]);
        assert_prefix_ownership_and_counts(&tree, &["A", "B"]);
    }

    // Terminal co-owner.
    {
        let tree = TokenTree::with_config(1, EvictionPolicy::Lfu);
        tree.insert_tokens(&[1, 2], "A");
        tree.insert_tokens(&[1, 2], "B");
        let n12 = path_nodes(&tree, &[1, 2]).remove(0);
        *n12.last_tenant.write() = Some(intern_tenant("A"));
        run_split_race(&tree, &n12, &[1, 2], "B", "C", None);
        assert_eq!(hit_counts(&path_nodes(&tree, &[1, 2])), vec![5, 4]);
        assert_prefix_ownership_and_counts(&tree, &["A", "B", "C"]);
    }

    // Non-terminal co-owner.
    {
        let tree = TokenTree::with_config(1, EvictionPolicy::Lfu);
        tree.insert_tokens(&[1, 2], "A");
        tree.insert_tokens(&[1, 2], "B");
        tree.insert_tokens(&[1, 2, 3], "A");
        tree.insert_tokens(&[1, 2, 3], "B");
        let nodes = path_nodes(&tree, &[1, 2, 3]);
        let a_key = intern_tenant("A");
        for node in &nodes {
            *node.last_tenant.write() = Some(TenantKey::clone(&a_key));
        }
        run_split_race(&tree, &nodes[0], &[1, 2, 3], "B", "C", None);
        assert_eq!(hit_counts(&path_nodes(&tree, &[1, 2, 3])), vec![7, 6, 4]);
        assert_prefix_ownership_and_counts(&tree, &["A", "B", "C"]);
    }
}

#[test]
fn match_and_insert_retry_preserves_lfu_split_lineage_after_intermediate_eviction() {
    struct ClearEvicting<'a>(&'a AtomicU32);
    impl Drop for ClearEvicting<'_> {
        fn drop(&mut self) {
            self.0.fetch_and(!LEAF_EVICTING, Ordering::Release);
        }
    }

    let tree = TokenTree::with_config(1, EvictionPolicy::Lfu);
    tree.insert_tokens(&[1, 2, 3], "A");
    tree.insert_tokens(&[1, 2, 3, 4], "A");
    tree.insert_tokens(&[1, 2, 3, 4, 5], "B");
    let nodes = path_nodes(&tree, &[1, 2, 3, 4, 5]);
    assert_eq!(hit_counts(&nodes), vec![3, 2, 1]);
    let (n123, n4, n5) = (&nodes[0], &nodes[1], &nodes[2]);
    let hash = crate::hash_token_path(&[1, 2, 3, 4, 5]);

    thread::scope(|scope| {
        let (in_select_tx, in_select_rx) = mpsc::channel();
        let (allow_replay_tx, allow_replay_rx) = mpsc::channel();
        let tree_ref = &tree;
        let inserter = scope.spawn(move || {
            tree_ref.match_and_insert_with_hash(&[1, 2, 3, 4, 5], Some(hash), |_| {
                in_select_tx.send(()).unwrap();
                match allow_replay_rx.recv_timeout(Duration::from_secs(2)) {
                    Ok(()) => Some("A"),
                    Err(mpsc::RecvTimeoutError::Disconnected) => None,
                    Err(mpsc::RecvTimeoutError::Timeout) => {
                        panic!("inserter timed out waiting for replay release")
                    }
                }
            });
        });

        in_select_rx
            .recv_timeout(Duration::from_secs(2))
            .expect("inserter entered select");
        tree.evict_tenant(&tenant("B"), 0);
        n5.leaf_state.store(LEAF_EVICTING, Ordering::Release);
        let n5_guard = ClearEvicting(&n5.leaf_state);
        allow_replay_tx.send(()).unwrap();

        let deadline = Instant::now() + Duration::from_secs(2);
        while n4.hit_count.load(Ordering::Acquire) < 4 && Instant::now() < deadline {
            thread::yield_now();
        }
        assert_eq!(n123.hit_count.load(Ordering::Acquire), 5);
        assert_eq!(n4.hit_count.load(Ordering::Acquire), 4);

        tree.insert_tokens(&[1], "A");
        tree.insert_tokens(&[1, 2], "A");
        let weak_n2 = Arc::downgrade(&path_nodes(&tree, &[1, 2])[1]);
        tree.evict_tenant(&tenant("A"), 1);
        assert!(
            weak_n2.upgrade().is_none(),
            "intermediate [1,2] must be freed so weak parent upgrade fails"
        );

        drop(n5_guard);
        inserter.join().unwrap();
    });

    assert_eq!(
        hit_counts(&path_nodes(&tree, &[1, 2, 3, 4, 5])),
        vec![7, 1],
        "retry must recognize [1] as a split ancestor even after intermediate [2] expired"
    );
    assert_eq!(tree.tenant_token_size(&tenant("A")), 5);
    assert_prefix_ownership_and_counts(&tree, &["A", "B"]);
}

#[test]
fn match_and_insert_retry_k_split_bypasses_non_lfu_and_stays_linear_for_lfu() {
    struct ClearEvicting<'a>(&'a AtomicU32);
    impl Drop for ClearEvicting<'_> {
        fn drop(&mut self) {
            self.0.fetch_and(!LEAF_EVICTING, Ordering::Release);
        }
    }

    const K: usize = 64;
    let prefix: Vec<TokenId> = (1..=(K + 1) as TokenId).collect();
    let mut extended = prefix.clone();
    extended.push((K + 2) as TokenId);

    // Non-LFU (LRU): ancestry checks must be bypassed completely.
    {
        let tree = TokenTree::with_config(1, EvictionPolicy::Lru);
        tree.insert_tokens(&prefix, "A");
        tree.insert_tokens(&extended, "A");

        RETRY_ANCESTRY_CHECKS.with(|n| n.set(0));
        tree.match_and_insert_with(&extended, |_| {
            tree.evict_tenant(&tenant("A"), K + 1);
            for len in (1..=K).rev() {
                tree.insert_tokens(&prefix[..len], "B");
            }
            Some("A")
        });
        let checks = RETRY_ANCESTRY_CHECKS.with(|n| n.get());
        assert_eq!(
            checks, 0,
            "non-LFU retry must bypass split-ancestry checks completely"
        );
        assert_eq!(path_nodes(&tree, &extended).len(), K + 2);
        assert_prefix_ownership_and_counts(&tree, &["A", "B"]);
    }

    // LFU: constant-time split lineage stays O(k) instead of k(k+1)/2 parent walks.
    {
        let tree = TokenTree::with_config(1, EvictionPolicy::Lfu);
        tree.insert_tokens(&prefix, "A");
        tree.insert_tokens(&extended, "B");
        let nodes = path_nodes(&tree, &extended);
        assert_eq!(nodes.len(), 2);
        let (n_prefix, n_ext) = (&nodes[0], &nodes[1]);
        let hash = crate::hash_token_path(&extended);

        let checks = thread::scope(|scope| {
            let (in_select_tx, in_select_rx) = mpsc::channel();
            let (allow_replay_tx, allow_replay_rx) = mpsc::channel();
            let (done_tx, done_rx) = mpsc::channel();
            let tree_ref = &tree;
            let extended_ref = &extended;
            let inserter = scope.spawn(move || {
                RETRY_ANCESTRY_CHECKS.with(|n| n.set(0));
                tree_ref.match_and_insert_with_hash(extended_ref, Some(hash), |_| {
                    in_select_tx.send(()).unwrap();
                    match allow_replay_rx.recv_timeout(Duration::from_secs(2)) {
                        Ok(()) => Some("A"),
                        Err(mpsc::RecvTimeoutError::Disconnected) => None,
                        Err(mpsc::RecvTimeoutError::Timeout) => {
                            panic!("inserter timed out waiting for replay release")
                        }
                    }
                });
                let _ = done_tx.send(RETRY_ANCESTRY_CHECKS.with(|n| n.get()));
            });

            in_select_rx
                .recv_timeout(Duration::from_secs(2))
                .expect("inserter entered select");
            tree.evict_tenant(&tenant("B"), 0);
            n_ext.leaf_state.store(LEAF_EVICTING, Ordering::Release);
            let n_ext_guard = ClearEvicting(&n_ext.leaf_state);
            allow_replay_tx.send(()).unwrap();

            let deadline = Instant::now() + Duration::from_secs(2);
            while n_prefix.hit_count.load(Ordering::Acquire) < 4 && Instant::now() < deadline {
                thread::yield_now();
            }
            assert_eq!(n_prefix.hit_count.load(Ordering::Acquire), 4);

            for len in (1..=K).rev() {
                tree.insert_tokens(&prefix[..len], "B");
            }

            let suffix_parent_guard = n_prefix.parent.write();
            drop(n_ext_guard);
            let checks = done_rx.recv_timeout(Duration::from_secs(2));
            drop(suffix_parent_guard);
            let checks = checks.expect(
                "LFU retry across k split ancestors must finish without walking suffix parent links",
            );
            inserter.join().unwrap();
            checks
        });

        assert_eq!(
            checks, K,
            "LFU retry across k split ancestors must do O(k) constant-time lineage checks"
        );
        let mut expected: Vec<u64> = (0..=K).rev().map(|i| 4 + i as u64).collect();
        expected.push(1);
        assert_eq!(hit_counts(&path_nodes(&tree, &extended)), expected);
        assert_prefix_ownership_and_counts(&tree, &["A", "B"]);
    }
}

#[test]
fn match_and_insert_retry_skips_policy_updates_on_prefix_split_after_replay() {
    struct ClearEvicting<'a>(&'a AtomicU32);
    impl Drop for ClearEvicting<'_> {
        fn drop(&mut self) {
            self.0.fetch_and(!LEAF_EVICTING, Ordering::Release);
        }
    }

    let tree = TokenTree::with_config(1, EvictionPolicy::Lfu);
    tree.insert_tokens(&[1], "A");
    tree.insert_tokens(&[1, 2, 3], "A");
    tree.insert_tokens(&[1, 2, 3, 4], "B");
    let nodes = path_nodes(&tree, &[1, 2, 3, 4]);
    assert_eq!(hit_counts(&nodes), vec![3, 2, 1]);
    let (n23, n4) = (&nodes[1], &nodes[2]);
    let hash = crate::hash_token_path(&[1, 2, 3, 4]);

    thread::scope(|scope| {
        n4.leaf_state.store(LEAF_EVICTING, Ordering::Release);
        let n4_guard = ClearEvicting(&n4.leaf_state);
        let inserter = scope.spawn(|| {
            tree.match_and_insert_with_hash(&[1, 2, 3, 4], Some(hash), |_| Some("A"));
        });

        let deadline = Instant::now() + Duration::from_secs(2);
        while n23.hit_count.load(Ordering::Acquire) < 4 && Instant::now() < deadline {
            thread::yield_now();
        }
        assert_eq!(
            n23.hit_count.load(Ordering::Acquire),
            4,
            "replay never processed [2,3]"
        );

        tree.insert_tokens(&[1, 2], "C");
        tree.evict_tenant(&tenant("A"), 2);
        assert!(!n23.tenant_last_access_time.contains_key("A"));

        drop(n4_guard);
        inserter.join().unwrap();
    });

    assert_eq!(
        hit_counts(&path_nodes(&tree, &[1, 2, 3, 4])),
        vec![6, 5, 4, 3],
        "retry must not repeat LFU hits on the split prefix or the replayed suffix"
    );
    assert_eq!(tree.tenant_token_size(&tenant("A")), 4);
    assert_prefix_ownership_and_counts(&tree, &["A", "B", "C"]);
}

#[test]
fn match_and_insert_stamped_owner_split_during_select_retries_lfu_hits() {
    // Terminal stamped owner split during select.
    {
        let tree = TokenTree::with_config(1, EvictionPolicy::Lfu);
        tree.insert_tokens(&[1, 2], "A");
        tree.match_and_insert_with(&[1, 2], |matched| {
            assert_eq!(matched.tenant.as_ref(), "A");
            tree.insert_tokens(&[1], "C");
            Some("A")
        });
        assert_eq!(hit_counts(&path_nodes(&tree, &[1, 2])), vec![4, 3]);
        assert_prefix_ownership_and_counts(&tree, &["A", "C"]);
    }

    // Non-terminal stamped owner split during select.
    {
        let tree = TokenTree::with_config(1, EvictionPolicy::Lfu);
        tree.insert_tokens(&[1, 2], "A");
        tree.insert_tokens(&[1, 2, 3], "A");
        tree.match_and_insert_with(&[1, 2, 3], |matched| {
            assert_eq!(matched.tenant.as_ref(), "A");
            tree.insert_tokens(&[1], "C");
            Some("A")
        });
        assert_eq!(hit_counts(&path_nodes(&tree, &[1, 2, 3])), vec![5, 4, 3]);
        assert_prefix_ownership_and_counts(&tree, &["A", "C"]);
    }
}

#[test]
fn match_and_insert_co_owner_replay_keeps_newer_lru_stamp() {
    let tree = TokenTree::with_config(1, EvictionPolicy::Lru);
    tree.insert_tokens(&[1, 2], "A");
    tree.insert_tokens(&[1, 2], "B");
    let node = path_nodes(&tree, &[1, 2]).pop().expect("[1,2]");
    *node.last_tenant.write() = Some(intern_tenant("B"));
    let mut newer = 0;
    tree.match_and_insert_with(&[1, 2], |_| {
        tree.insert_tokens(&[1, 2], "A");
        newer = *node.tenant_last_access_time.get("A").expect("A owns [1,2]");
        Some("A")
    });
    assert_eq!(
        *node.tenant_last_access_time.get("A").expect("A owns [1,2]"),
        newer,
        "the co-owner replay's older request stamp must not replace a newer one"
    );
}

#[test]
fn seqlock_odd_version_retries_until_split_completes() {
    struct FinishOnDrop<'a>(&'a Node, bool);
    impl Drop for FinishOnDrop<'_> {
        fn drop(&mut self) {
            if self.1 {
                self.0.version.fetch_add(1, Ordering::Release);
            }
        }
    }
    let full = make_tokens(1, 2);
    let root = Arc::new(Node::new_root());
    let child = Arc::new(Node::new(&full));
    let key = page_key_of(&full, PAGE_SIZE);
    child.set_parent(&root, key);
    let root_ptr = Arc::as_ptr(&root) as usize;
    let initial = child.snapshot_span();
    assert_eq!(
        (initial.base, initial.parent_ptr, initial.version),
        (0, root_ptr, 0)
    );
    assert_eq!(child.token_len(), 2 * PAGE_SIZE);
    assert_eq!(child.tokens_slice(), &full[..]);

    let intermediate = Arc::new(Node::new(&full[..PAGE_SIZE]));
    let inter_ptr = Arc::as_ptr(&intermediate) as usize;
    let retries = Arc::new(AtomicUsize::new(0));
    let finished = AtomicBool::new(false);

    child.version.fetch_add(1, Ordering::Relaxed);
    fence(Ordering::Release);
    child.base.store(PAGE_SIZE as u32, Ordering::Release);
    child.parent_ptr.store(0, Ordering::Release);

    let snap = thread::scope(|scope| {
        let mut release = FinishOnDrop(&child, true);
        let retries_reader = Arc::clone(&retries);
        let (retry_tx, retry_rx) = mpsc::channel();
        let (child_ref, finished_ref) = (&child, &finished);
        let reader = scope.spawn(move || {
            with_on_snapshot_retry_hook(
                move || {
                    if retries_reader.fetch_add(1, Ordering::Release) + 1 == 65 {
                        let _ = retry_tx.send(());
                    }
                },
                || {
                    let res = child_ref.snapshot_span();
                    finished_ref.store(true, Ordering::Release);
                    res
                },
            )
        });
        assert!(
            retry_rx.recv().is_ok(),
            "snapshot reader exited before 65 retries"
        );
        assert!(!finished.load(Ordering::Acquire));
        child.set_parent(&intermediate, page_key_of(&full[PAGE_SIZE..], PAGE_SIZE));
        child.version.fetch_add(1, Ordering::Release);
        release.1 = false;
        reader.join().unwrap()
    });

    assert!(retries.load(Ordering::Acquire) >= 65);
    assert_eq!(
        (snap.base, snap.parent_ptr, snap.version),
        (PAGE_SIZE, inter_ptr, 2)
    );
    assert_eq!(child.version.load(Ordering::Acquire), 2);
    let after = child.snapshot_span();
    assert_eq!(
        (after.base, after.parent_ptr, after.version),
        (PAGE_SIZE, inter_ptr, 2)
    );
    assert_eq!(child.token_len(), PAGE_SIZE);
    assert_eq!(child.tokens_slice(), &full[PAGE_SIZE..]);
}

#[test]
fn repeated_splits_advance_base_and_preserve_slices_and_counts() {
    let tree = TokenTree::new();
    let full = make_tokens(1, 4);
    let full_hash = crate::hash_token_path(&full);
    tree.insert_tokens_with_hash(&full, "t1", full_hash);
    let leaf = Arc::clone(
        tree.root
            .children
            .get(&page_key_of(&full, PAGE_SIZE))
            .unwrap()
            .value(),
    );
    assert_eq!(leaf.token_len(), 4 * PAGE_SIZE);
    assert_eq!(leaf.version.load(Ordering::Relaxed), 0);

    for (pages, name) in [(1usize, "t2"), (2, "t3"), (3, "t4")] {
        tree.insert_tokens(&full[..pages * PAGE_SIZE], name);
    }

    assert_eq!(leaf.base.load(Ordering::Acquire), (3 * PAGE_SIZE) as u32);
    assert_eq!(leaf.token_len(), PAGE_SIZE);
    assert_eq!(leaf.version.load(Ordering::Acquire), 6);
    assert_eq!(leaf.tokens_slice(), &full[3 * PAGE_SIZE..]);

    let mut collected_nodes = Vec::new();
    let collected =
        TokenTree::collect_tenant_nodes_pruned(&tree.root, &tenant("t1"), &mut collected_nodes);
    assert_eq!(collected, 4 * PAGE_SIZE);
    assert_eq!(collected_nodes.len(), 4);

    let (rebuilt, tenants) = tree.entry_by_hash(full_hash).expect("hashed leaf live");
    assert_eq!(rebuilt, full);
    assert_eq!(tenants.len(), 1);
    assert_eq!(tenants[0].0.as_ref(), "t1");

    for pages in 1..=4 {
        let m = tree.match_prefix_with_counts(&full[..pages * PAGE_SIZE]);
        assert_eq!(m.matched_token_count, pages * PAGE_SIZE);
        let f = tree.match_and_insert_with(&full[..pages * PAGE_SIZE], |_| Some("t1"));
        assert_eq!(f.matched_token_count, pages * PAGE_SIZE);
    }

    let entries: Vec<Vec<TokenId>> = tree.iter_entries().map(|(p, _)| p).collect();
    assert_eq!(entries.len(), 5);
    assert!(entries.contains(&full));
    for (pages, name) in [(4usize, "t1"), (1, "t2"), (2, "t3"), (3, "t4")] {
        let tid = tenant(name);
        assert_eq!(tree.tenant_token_size(&tid), pages * PAGE_SIZE);
        assert_eq!(reachable_tokens(&tree, name), pages * PAGE_SIZE);
    }
    for name in ["t1", "t2", "t3", "t4"] {
        tree.remove_tenant_all(&tenant(name));
    }
    assert_eq!(tree.total_token_size(), 0);
    assert!(tree.root.children.is_empty());
}

#[test]
fn concurrent_seqlock_reads_beside_splits_and_removals() {
    struct SetOnDrop<'a>(&'a AtomicBool);
    impl Drop for SetOnDrop<'_> {
        fn drop(&mut self) {
            self.0.store(true, Ordering::Release);
        }
    }
    let tree = Arc::new(TokenTree::new());
    let prompts: Vec<Vec<TokenId>> = (0..16u32).map(|g| make_tokens(g * 1000 + 1, 4)).collect();
    let hashes: Vec<u64> = prompts.iter().map(|p| crate::hash_token_path(p)).collect();
    let tenants: Vec<String> = (0..4).map(|i| format!("seq-w{i}")).collect();

    let done = AtomicBool::new(false);
    let barrier = std::sync::Barrier::new(9);
    thread::scope(|scope| {
        let _stop = SetOnDrop(&done);
        for r in 0..8usize {
            let (tree, prompts, hashes, tenants, done, barrier) =
                (&tree, &prompts, &hashes, &tenants, &done, &barrier);
            scope.spawn(move || {
                barrier.wait();
                let mut i = r;
                while !done.load(Ordering::Acquire) {
                    let p = &prompts[i % prompts.len()];
                    let m = tree.match_prefix_with_counts(p);
                    assert_eq!(m.matched_token_count % PAGE_SIZE, 0);
                    assert!(m.matched_token_count <= p.len());
                    let t_name = &tenants[(i + r) % tenants.len()];
                    let f = tree.match_and_insert_with(p, |_| Some(t_name.as_str()));
                    assert_eq!(f.matched_token_count % PAGE_SIZE, 0);
                    assert!(f.matched_token_count <= p.len());
                    if i % 8 == 0 {
                        if let Some((path, _)) = tree.entry_by_hash(hashes[i % hashes.len()]) {
                            assert_eq!(path, *p);
                        }
                    }
                    if i % 32 == 0 {
                        for (path, _) in tree.iter_entries() {
                            assert_eq!(path.len() % PAGE_SIZE, 0);
                        }
                    }
                    i += 1;
                }
            });
        }
        barrier.wait();
        for round in 0..16usize {
            for (g, p) in prompts.iter().enumerate() {
                let t0 = &tenants[round % tenants.len()];
                let t1 = &tenants[(round + 1) % tenants.len()];
                tree.insert_tokens_with_hash(p, t0, hashes[g]);
                for pages in [3, 2, 1] {
                    tree.insert_tokens(&p[..pages * PAGE_SIZE], t1);
                }
            }
        }
    });

    let tree2 = Arc::new(TokenTree::new());
    let p2_prompts: Vec<Vec<TokenId>> = (0..32u32)
        .map(|g| make_tokens(50_000 + g * 1000, 4))
        .collect();
    let p2_hashes: Vec<u64> = p2_prompts
        .iter()
        .map(|p| crate::hash_token_path(p))
        .collect();
    let s_owners: Vec<String> = (0..4).map(|k| format!("p2-suffix-{k}")).collect();
    for (g, p) in p2_prompts.iter().enumerate() {
        tree2.insert_tokens_with_hash(p, &s_owners[g % s_owners.len()], p2_hashes[g]);
        let root_child = tree2.root.children.get(&page_key_of(p, PAGE_SIZE)).unwrap();
        assert_eq!(root_child.value().token_len(), 4 * PAGE_SIZE);
    }

    let done2 = AtomicBool::new(false);
    let barrier2 = std::sync::Barrier::new(9);
    thread::scope(|scope| {
        let _stop = SetOnDrop(&done2);
        for r in 0..8usize {
            let (tree2, p2_prompts, p2_hashes, done2, barrier2) =
                (&tree2, &p2_prompts, &p2_hashes, &done2, &barrier2);
            scope.spawn(move || {
                barrier2.wait();
                let mut i = r;
                while !done2.load(Ordering::Acquire) {
                    let g = i % p2_prompts.len();
                    let p = &p2_prompts[g];
                    let prefix = &p[..2 * PAGE_SIZE];
                    let mp = tree2.match_prefix_with_counts(prefix);
                    assert_eq!(mp.matched_token_count, 2 * PAGE_SIZE);
                    let mf = tree2.match_and_insert_with(prefix, |_| None);
                    assert_eq!(mf.matched_token_count, 2 * PAGE_SIZE);
                    let fm = tree2.match_prefix_with_counts(p);
                    assert!(fm.matched_token_count >= 2 * PAGE_SIZE);
                    assert!(fm.matched_token_count <= p.len());
                    assert_eq!(fm.matched_token_count % PAGE_SIZE, 0);
                    let ff = tree2.match_and_insert_with(p, |_| None);
                    assert!(ff.matched_token_count >= 2 * PAGE_SIZE);
                    assert!(ff.matched_token_count <= p.len());
                    assert_eq!(ff.matched_token_count % PAGE_SIZE, 0);
                    if i % 8 == 0 {
                        if let Some((path, _)) = tree2.entry_by_hash(p2_hashes[g]) {
                            assert_eq!(path, *p);
                        }
                    }
                    if i % 32 == 0 {
                        for (path, _) in tree2.iter_entries() {
                            assert_eq!(path.len() % PAGE_SIZE, 0);
                        }
                    }
                    i += 1;
                }
            });
        }
        barrier2.wait();
        for (k, owner) in s_owners.iter().enumerate() {
            for (g, p) in p2_prompts.iter().enumerate() {
                if g % s_owners.len() != k {
                    continue;
                }
                tree2.insert_tokens(&p[..2 * PAGE_SIZE], "p2-keep");
                tree2.insert_tokens(&p[..PAGE_SIZE], "p2-keep");
            }
            let purge = tenant(owner);
            if k % 2 == 0 {
                tree2.remove_tenant_all(&purge);
            } else {
                tree2.evict_tenant(&purge, 8 * 2 * PAGE_SIZE);
                tree2.remove_tenant_all(&purge);
            }
        }
    });

    for p in &p2_prompts {
        assert_eq!(
            tree2.match_prefix_with_counts(p).matched_token_count,
            2 * PAGE_SIZE
        );
        assert_eq!(
            tree2.match_and_insert_with(p, |_| None).matched_token_count,
            2 * PAGE_SIZE
        );
        let nodes = path_nodes(&tree2, &p[..2 * PAGE_SIZE]);
        assert_eq!(nodes.len(), 2);
        assert!(nodes[1].children.is_empty());
    }
    for owner in &s_owners {
        assert_eq!(tree2.tenant_token_size(&tenant(owner)), 0);
        assert_eq!(reachable_tokens(&tree2, owner), 0);
    }
    let expected_keep = p2_prompts.len() * 2 * PAGE_SIZE;
    assert_eq!(tree2.tenant_token_size(&tenant("p2-keep")), expected_keep);
    assert_eq!(reachable_tokens(&tree2, "p2-keep"), expected_keep);
    assert_eq!(tree2.total_token_size(), expected_keep);
    tree2.remove_tenant_all(&tenant("p2-keep"));
    assert_eq!(tree2.total_token_size(), 0);
    assert!(tree2.root.children.is_empty());

    let mut sum = 0;
    for name in &tenants {
        let tid = tenant(name);
        let counted = tree.tenant_token_size(&tid);
        assert_eq!(counted, reachable_tokens(&tree, name));
        sum += counted;
    }
    assert_eq!(tree.total_token_size(), sum);
    for name in &tenants {
        tree.remove_tenant_all(&tenant(name));
    }
    assert_eq!(tree.total_token_size(), 0);
    assert!(tree.root.children.is_empty());
}

#[test]
fn prefix_lookup_after_split_and_suffix_eviction_retries_without_resurrecting() {
    let full = make_tokens(88_000, 2);
    let prefix = &full[..PAGE_SIZE];
    let p1_key = page_key_of(&full, PAGE_SIZE);
    let p2_key = page_key_of(&full[PAGE_SIZE..], PAGE_SIZE);

    {
        let tree = TokenTree::new();
        let tail = make_tokens(99_000, 1);
        let mut extended = full.clone();
        extended.extend_from_slice(&tail);
        tree.insert_tokens(&full, "t1");
        tree.insert_tokens(&extended, "t1");
        let mut diverged = prefix.to_vec();
        diverged.extend_from_slice(&tail);
        assert_eq!(
            tree.match_prefix_with_counts(&diverged).matched_token_count,
            PAGE_SIZE
        );
        assert_eq!(
            tree.match_and_insert_with(&diverged, |_| None)
                .matched_token_count,
            PAGE_SIZE
        );
    }

    for fused in [false, true] {
        let tree = Arc::new(TokenTree::new());
        let a = intern_tenant(if fused {
            "no-resurrect-fused-a"
        } else {
            "no-resurrect-a"
        });
        let b = intern_tenant(if fused {
            "no-resurrect-fused-b"
        } else {
            "no-resurrect-b"
        });
        tree.insert_tokens(&full, a.as_ref());
        tree.insert_tokens(&full, b.as_ref());
        let child = Arc::clone(tree.root.children.get(&p1_key).unwrap().value());
        *child.last_tenant.write() = Some(TenantKey::clone(&a));

        let fired = Arc::new(AtomicUsize::new(0));
        let hook_fired = Arc::clone(&fired);
        let hook_child = Arc::clone(&child);
        let hook_a = TenantKey::clone(&a);
        let result = with_after_snapshot_hook(
            move || {
                if hook_fired.fetch_add(1, Ordering::AcqRel) == 0 {
                    hook_child.tenant_last_access_time.remove(&hook_a);
                }
            },
            || {
                if fused {
                    tree.match_and_insert_with(&full, |_| None)
                } else {
                    tree.match_prefix_with_counts(&full)
                }
            },
        );
        assert_eq!(fired.load(Ordering::Acquire), 1);
        assert_eq!(result.matched_token_count, 2 * PAGE_SIZE);
        assert_eq!(result.tenant.as_ref(), b.as_ref());
        assert!(!child.tenant_last_access_time.contains_key(&a));
    }

    for (idx, (fused, query)) in [
        (false, prefix),
        (false, full.as_slice()),
        (true, prefix),
        (true, full.as_slice()),
    ]
    .into_iter()
    .enumerate()
    {
        let tree = Arc::new(TokenTree::new());
        let a = intern_tenant(&format!("split-evict-retry-{idx}"));
        tree.insert_tokens(&full, a.as_ref());
        let child = Arc::clone(tree.root.children.get(&p1_key).unwrap().value());
        *child.last_tenant.write() = Some(TenantKey::clone(&a));

        let intermediate = Arc::new(Node::new(prefix));
        intermediate.set_parent(&tree.root, p1_key);
        intermediate.touch_tenant(&a, 20, false);

        let fired = Arc::new(AtomicUsize::new(0));
        let hook_fired = Arc::clone(&fired);
        let hook_tree = Arc::clone(&tree);
        let hook_child = Arc::clone(&child);
        let hook_inter = Arc::clone(&intermediate);
        let hook_a = TenantKey::clone(&a);
        let result = with_after_snapshot_hook(
            move || {
                if hook_fired.fetch_add(1, Ordering::AcqRel) == 0 {
                    hook_child.version.fetch_add(1, Ordering::Relaxed);
                    fence(Ordering::Release);
                    hook_child.base.store(PAGE_SIZE as u32, Ordering::Release);
                    hook_child.set_parent(&hook_inter, p2_key);
                    hook_child.version.fetch_add(1, Ordering::Release);
                    hook_tree
                        .root
                        .children
                        .insert(p1_key, Arc::clone(&hook_inter));
                    hook_child.tenant_last_access_time.remove(&hook_a);
                }
            },
            || {
                if fused {
                    tree.match_and_insert_with(query, |_| None)
                } else {
                    tree.match_prefix_with_counts(query)
                }
            },
        );
        assert_eq!(fired.load(Ordering::Acquire), 2);
        assert_eq!(result.matched_token_count, PAGE_SIZE);
        assert_eq!(result.tenant.as_ref(), a.as_ref());
        assert!(child.tenant_last_access_time.is_empty());
    }
}

#[test]
fn partial_hit_revalidates_parent_after_sampling_tenant_and_holders() {
    let p = make_tokens(91_000, 1);
    let q = make_tokens(92_000, 1);
    let r = make_tokens(93_000, 1);
    let s = make_tokens(94_000, 1);
    let mut pq = p.clone();
    pq.extend_from_slice(&q);
    let mut pr = p.clone();
    pr.extend_from_slice(&r);
    let mut ps = p.clone();
    ps.extend_from_slice(&s);

    for fused in [false, true] {
        let tree = Arc::new(TokenTree::new());
        tree.insert_tokens(&pq, "a");
        let fired = Arc::new(AtomicUsize::new(0));
        let hook_tree = Arc::clone(&tree);
        let hook_fired = Arc::clone(&fired);
        let pq_hook = pq.clone();
        let pr_hook = pr.clone();
        let res = with_after_snapshot_hook(
            move || {
                if hook_fired.fetch_add(1, Ordering::AcqRel) == 0 {
                    hook_tree.insert_tokens(&pr_hook, "b");
                    hook_tree.insert_tokens(&pq_hook, "c");
                    hook_tree.remove_tenant_all(&tenant("a"));
                }
            },
            || {
                if fused {
                    tree.match_and_insert_with(&pr, |_| None)
                } else {
                    tree.match_prefix_with_counts(&pr)
                }
            },
        );
        assert!(fired.load(Ordering::Acquire) >= 2);
        assert_eq!(res.matched_token_count, 2 * PAGE_SIZE);
        assert_eq!(res.tenant.as_ref(), "b");
        assert_eq!(res.matched_tenants, vec![tenant("b")]);
    }

    for fused in [false, true] {
        let tree = Arc::new(TokenTree::new());
        tree.insert_tokens(&pq, "a");
        let fired = Arc::new(AtomicUsize::new(0));
        let hook_tree = Arc::clone(&tree);
        let hook_fired = Arc::clone(&fired);
        let pr_hook = pr.clone();
        let res = with_after_snapshot_hook(
            move || {
                if hook_fired.fetch_add(1, Ordering::AcqRel) == 0 {
                    hook_tree.insert_tokens(&pr_hook, "b");
                }
            },
            || {
                if fused {
                    tree.match_and_insert_with(&ps, |_| None)
                } else {
                    tree.match_prefix_with_counts(&ps)
                }
            },
        );
        assert!(fired.load(Ordering::Acquire) >= 2);
        assert_eq!(res.matched_token_count, PAGE_SIZE);
        assert!(res.matched_tenants.contains(&tenant("a")));
        assert!(res.matched_tenants.contains(&tenant("b")));
    }

    let mut pqr = pq.clone();
    pqr.extend_from_slice(&r);
    for fused in [false, true] {
        let tree = Arc::new(TokenTree::with_policy(EvictionPolicy::Lfu));
        tree.insert_tokens(&pqr, "a");
        let leaf = root_child_for(&tree, &p).1;
        let hits_before = leaf.hit_count.load(Ordering::Relaxed);
        let fired = Arc::new(AtomicUsize::new(0));
        let hook_tree = Arc::clone(&tree);
        let hook_fired = Arc::clone(&fired);
        let p_hook = p.clone();
        let res = with_after_snapshot_hook(
            move || {
                if hook_fired.fetch_add(1, Ordering::AcqRel) == 0 {
                    hook_tree.insert_tokens(&p_hook, "b");
                }
            },
            || {
                if fused {
                    tree.match_and_insert_with(&pq, |_| None)
                } else {
                    tree.match_prefix_with_counts(&pq)
                }
            },
        );
        assert!(fired.load(Ordering::Acquire) >= 2);
        assert_eq!(res.matched_token_count, 2 * PAGE_SIZE);
        assert_eq!(
            leaf.hit_count.load(Ordering::Relaxed),
            hits_before + 1,
            "rejected partial probe must not double-count LFU hits on split suffix"
        );
    }

    for fused in [false, true] {
        let tree = Arc::new(TokenTree::with_policy(EvictionPolicy::Lfu));
        tree.insert_tokens(&pqr, "a");
        let leaf = root_child_for(&tree, &p).1;
        let hits_before = leaf.hit_count.load(Ordering::Relaxed);
        let fired = Arc::new(AtomicUsize::new(0));
        let hook_tree = Arc::clone(&tree);
        let hook_fired = Arc::clone(&fired);
        let pq_hook = pq.clone();
        let res = with_after_snapshot_hook(
            move || {
                if hook_fired.fetch_add(1, Ordering::AcqRel) == 0 {
                    hook_tree.insert_tokens(&pq_hook, "b");
                }
            },
            || {
                if fused {
                    tree.match_and_insert_with(&pq, |_| None)
                } else {
                    tree.match_prefix_with_counts(&pq)
                }
            },
        );
        assert!(fired.load(Ordering::Acquire) >= 2);
        assert_eq!(res.matched_token_count, 2 * PAGE_SIZE);
        assert_eq!(
            leaf.hit_count.load(Ordering::Relaxed),
            hits_before,
            "rejected partial probe must not bump LFU hits on unmatched split suffix"
        );
    }

    for fused in [false, true] {
        let tree = Arc::new(TokenTree::with_policy(EvictionPolicy::Lfu));
        tree.insert_tokens(&pq, "a");
        let fired = Arc::new(AtomicUsize::new(0));
        let hook_tree = Arc::clone(&tree);
        let hook_fired = Arc::clone(&fired);
        let p_hook = p.clone();
        let res = with_after_snapshot_hook(
            move || {
                if hook_fired.fetch_add(1, Ordering::AcqRel) == 0 {
                    hook_tree.insert_tokens(&p_hook, "a");
                }
            },
            || {
                if fused {
                    tree.match_and_insert_with(&pq, |_| None)
                } else {
                    tree.match_prefix_with_counts(&pq)
                }
            },
        );
        assert!(fired.load(Ordering::Acquire) >= 3);
        assert_eq!(res.matched_token_count, 2 * PAGE_SIZE);
        assert_eq!(res.tenant.as_ref(), "a");
        assert_eq!(hit_counts(&path_nodes(&tree, &pq)), vec![3, 2]);
    }
}

#[test]
fn full_mru_hit_stamps_split_prefix_before_eviction() {
    let p = make_tokens(76_000, 1);
    let q = make_tokens(76_100, 1);
    let r = make_tokens(76_200, 1);
    let mut pq = p.clone();
    pq.extend_from_slice(&q);

    for fused in [false, true] {
        let tree = Arc::new(TokenTree::with_policy(EvictionPolicy::Mru));
        tree.insert_tokens(&pq, "a");
        tree.insert_tokens(&r, "a");
        let fired = Arc::new(AtomicUsize::new(0));
        let hook_tree = Arc::clone(&tree);
        let hook_fired = Arc::clone(&fired);
        let p_hook = p.clone();
        let res = with_after_snapshot_hook(
            move || {
                if hook_fired.fetch_add(1, Ordering::AcqRel) == 0 {
                    hook_tree.insert_tokens(&p_hook, "b");
                    hook_tree.remove_tenant_all(&tenant("b"));
                }
            },
            || {
                if fused {
                    tree.match_and_insert_with(&pq, |_| None)
                } else {
                    tree.match_prefix_with_counts(&pq)
                }
            },
        );
        assert!(fired.load(Ordering::Acquire) >= 3);
        assert_eq!(res.matched_token_count, 2 * PAGE_SIZE);
        tree.evict_tenant(&tenant("a"), PAGE_SIZE);
        assert_eq!(tree.tenant_token_size(&tenant("a")), PAGE_SIZE);
        assert_eq!(tree.match_prefix_with_counts(&p).matched_token_count, 0);
        assert_eq!(
            tree.match_prefix_with_counts(&r).matched_token_count,
            PAGE_SIZE
        );
    }
}

#[test]
fn full_lru_hit_stamps_split_prefix_before_eviction() {
    for fused in [false, true] {
        let tree = Arc::new(TokenTree::with_config(1, EvictionPolicy::Lru));
        tree.insert_tokens(&[1, 2], "a");
        tree.insert_tokens(&[3], "b");

        let fired = Arc::new(AtomicUsize::new(0));
        let hook_tree = Arc::clone(&tree);
        let hook_fired = Arc::clone(&fired);
        let res = with_after_snapshot_hook(
            move || {
                if hook_fired.fetch_add(1, Ordering::AcqRel) == 0 {
                    hook_tree.insert_tokens(&[1], "c");
                    hook_tree.remove_tenant_all(&tenant("c"));
                }
            },
            || {
                if fused {
                    tree.match_and_insert_with(&[1, 2], |_| None)
                } else {
                    tree.match_prefix_with_counts(&[1, 2])
                }
            },
        );
        assert!(fired.load(Ordering::Acquire) >= 3);
        assert_eq!(res.matched_token_count, 2);
        assert_eq!(hit_counts(&path_nodes(&tree, &[1, 2])), vec![0, 0]);

        tree.evict_tenant(&tenant("a"), 1);
        tree.evict_tenant_by_size(1);
        assert_eq!(
            tree.match_prefix_with_counts(&[1]).matched_token_count,
            1,
            "fused={fused}: split prefix [1] must keep fresh LRU timestamp over [3]"
        );
        assert_eq!(
            tree.match_prefix_with_counts(&[3]).matched_token_count,
            0,
            "fused={fused}: older [3] must evict before refreshed [1]"
        );
    }
}

#[test]
fn stale_partial_hit_retry_preserves_replacement_lru_timestamp() {
    for clear_last_tenant in [false, true] {
        let tree = Arc::new(TokenTree::with_config(1, EvictionPolicy::Lru));
        tree.insert_tokens(&[1, 2], "A");

        let fired = Arc::new(AtomicUsize::new(0));
        let hook_tree = Arc::clone(&tree);
        let hook_fired = Arc::clone(&fired);
        let res = with_after_snapshot_hook(
            move || {
                if hook_fired.fetch_add(1, Ordering::AcqRel) == 0 {
                    hook_tree.remove_tenant_all(&tenant("A"));
                    hook_tree.insert_tokens(&[9], "B");
                    hook_tree.insert_tokens(&[1; 8], "B");
                    let key = page_key_of(&[1], 1);
                    let node = Arc::clone(
                        hook_tree
                            .root
                            .children
                            .get(&key)
                            .expect("replacement node")
                            .value(),
                    );
                    *node.last_tenant.write() = if clear_last_tenant {
                        None
                    } else {
                        Some(intern_tenant("B"))
                    };
                }
            },
            || tree.match_and_insert(&[1; 8], "B"),
        );
        assert!(fired.load(Ordering::Acquire) >= 2);
        assert_eq!(res.matched_token_count, 8);

        tree.evict_tenant_by_size(8);
        assert_eq!(
            tree.match_prefix_with_counts(&[1; 8]).matched_token_count,
            8,
            "clear_last_tenant={clear_last_tenant}: retry must not backdate replacement [1; 8]"
        );
        assert_eq!(
            tree.match_prefix_with_counts(&[9]).matched_token_count,
            0,
            "clear_last_tenant={clear_last_tenant}: older [9] must evict before [1; 8]"
        );
    }
}

#[test]
fn split_descending_prefixes_bounds_retained_token_buffers() {
    fn unique_buf_capacity(root: &NodeRef) -> (usize, usize) {
        let mut seen: HashMap<*const TokenId, usize> = HashMap::new();
        let mut stack = vec![Arc::clone(root)];
        while let Some(node) = stack.pop() {
            for entry in &node.children {
                let child = Arc::clone(entry.value());
                seen.insert(child.buf.as_ptr(), child.buf.len());
                stack.push(child);
            }
        }
        (seen.len(), seen.values().sum())
    }

    let pages = 64usize;
    let full = make_tokens(1, pages);
    let full_hash = crate::hash_token_path(&full);
    let tree = TokenTree::new();
    tree.insert_tokens_with_hash(&full, "t1", full_hash);
    for p in (1..pages).rev() {
        tree.insert_tokens(&full[..p * PAGE_SIZE], "t2");
    }

    let (unique_bufs, retained_cap) = unique_buf_capacity(&tree.root);
    assert!(
        unique_bufs < pages,
        "expected shared buffers, got {unique_bufs}"
    );
    assert!(
        retained_cap < 2 * full.len(),
        "retained capacity {retained_cap} should stay below 2x {}",
        full.len()
    );
    let (rebuilt, _) = tree.entry_by_hash(full_hash).expect("hashed leaf live");
    assert_eq!(rebuilt, full);
    for p in 1..=pages {
        let prefix = &full[..p * PAGE_SIZE];
        assert_eq!(
            tree.match_prefix_with_counts(prefix).matched_token_count,
            prefix.len()
        );
        assert_eq!(
            tree.match_and_insert_with(prefix, |_| None)
                .matched_token_count,
            prefix.len()
        );
    }
    assert_eq!(tree.tenant_token_size(&tenant("t1")), full.len());
    assert_eq!(
        tree.tenant_token_size(&tenant("t2")),
        (pages - 1) * PAGE_SIZE
    );
    assert_eq!(reachable_tokens(&tree, "t1"), full.len());
    assert_eq!(reachable_tokens(&tree, "t2"), (pages - 1) * PAGE_SIZE);

    let six = make_tokens(15_000, 6);
    let tree_share = TokenTree::new();
    tree_share.insert_tokens(&six, "t1");
    let leaf_share = Arc::clone(
        tree_share
            .root
            .children
            .get(&page_key_of(&six, PAGE_SIZE))
            .unwrap()
            .value(),
    );
    let orig_share_buf = Arc::clone(&leaf_share.buf);
    tree_share.insert_tokens(&six[..4 * PAGE_SIZE], "t2");
    let prefix_share = Arc::clone(
        tree_share
            .root
            .children
            .get(&page_key_of(&six, PAGE_SIZE))
            .unwrap()
            .value(),
    );
    assert!(Arc::ptr_eq(&prefix_share.buf, &orig_share_buf));
    assert_eq!(prefix_share.base.load(Ordering::Acquire), 0);
    assert_eq!(prefix_share.end, (4 * PAGE_SIZE) as u32);
    assert_eq!(prefix_share.token_len(), 4 * PAGE_SIZE);
    assert_eq!(prefix_share.tokens_slice(), &six[..4 * PAGE_SIZE]);
    assert_eq!(
        leaf_share.base.load(Ordering::Acquire),
        (4 * PAGE_SIZE) as u32
    );
    assert_eq!(leaf_share.end, (6 * PAGE_SIZE) as u32);

    let tree_half = TokenTree::new();
    tree_half.insert_tokens(&six, "t1");
    tree_half.insert_tokens(&six[..3 * PAGE_SIZE], "t2");
    {
        let prefix = tree_half
            .root
            .children
            .get(&page_key_of(&six, PAGE_SIZE))
            .unwrap();
        let leaf = prefix
            .value()
            .children
            .get(&page_key_of(&six[3 * PAGE_SIZE..], PAGE_SIZE))
            .unwrap();
        assert!(Arc::ptr_eq(&prefix.value().buf, &leaf.value().buf));
        assert_eq!(prefix.value().base.load(Ordering::Acquire), 0);
        assert_eq!(prefix.value().end, (3 * PAGE_SIZE) as u32);
        assert_eq!(prefix.value().tokens_slice(), &six[..3 * PAGE_SIZE]);
        assert_eq!(
            leaf.value().base.load(Ordering::Acquire),
            (3 * PAGE_SIZE) as u32
        );
        assert_eq!(leaf.value().end, (6 * PAGE_SIZE) as u32);
    }

    let five = make_tokens(20_000, 5);
    let tree_below_half = TokenTree::new();
    tree_below_half.insert_tokens(&five, "t1");
    let orig_below_weak = {
        let leaf = tree_below_half
            .root
            .children
            .get(&page_key_of(&five, PAGE_SIZE))
            .unwrap();
        Arc::downgrade(&leaf.value().buf)
    };
    tree_below_half.insert_tokens(&five[..2 * PAGE_SIZE], "t2");
    {
        let prefix = tree_below_half
            .root
            .children
            .get(&page_key_of(&five, PAGE_SIZE))
            .unwrap();
        let leaf = prefix
            .value()
            .children
            .get(&page_key_of(&five[2 * PAGE_SIZE..], PAGE_SIZE))
            .unwrap();
        assert!(!Arc::ptr_eq(&prefix.value().buf, &leaf.value().buf));
        assert_eq!(prefix.value().buf.len(), 2 * PAGE_SIZE);
        assert_eq!(prefix.value().end, (2 * PAGE_SIZE) as u32);
        assert_eq!(prefix.value().tokens_slice(), &five[..2 * PAGE_SIZE]);
    }
    tree_below_half.remove_tenant_all(&tenant("t1"));
    assert_eq!(orig_below_weak.strong_count(), 0);
    assert_eq!(
        unique_buf_capacity(&tree_below_half.root),
        (1, 2 * PAGE_SIZE)
    );

    let tree_purge = TokenTree::new();
    tree_purge.insert_tokens(&six, "t1");
    let orig_purge_weak = Arc::downgrade(
        &tree_purge
            .root
            .children
            .get(&page_key_of(&six, PAGE_SIZE))
            .unwrap()
            .value()
            .buf,
    );
    tree_purge.insert_tokens(&six[..2 * PAGE_SIZE], "t2");
    tree_purge.insert_tokens(&six[..3 * PAGE_SIZE], "t2");
    tree_purge.remove_tenant_all(&tenant("t1"));
    assert_eq!(orig_purge_weak.strong_count(), 1);
    let (purge_bufs, purge_cap) = unique_buf_capacity(&tree_purge.root);
    assert_eq!((purge_bufs, purge_cap), (2, 8 * PAGE_SIZE));
    assert_eq!(tree_purge.total_token_size(), 3 * PAGE_SIZE);
    assert!(purge_cap < 4 * tree_purge.total_token_size());
    assert_eq!(
        tree_purge
            .match_prefix_with_counts(&six)
            .matched_token_count,
        3 * PAGE_SIZE
    );

    let sixteen = make_tokens(30_000, 16);
    let tree_nested16 = TokenTree::new();
    tree_nested16.insert_tokens(&sixteen, "t1");
    for p in [7usize, 14, 3, 6, 10, 13] {
        tree_nested16.insert_tokens(&sixteen[..p * PAGE_SIZE], "t1");
    }
    let (n16_bufs, n16_cap) = unique_buf_capacity(&tree_nested16.root);
    assert_eq!((n16_bufs, n16_cap), (3, 26 * PAGE_SIZE));
    assert!(n16_cap < 2 * sixteen.len());

    let seven = make_tokens(40_000, 7);
    let tree_nested7 = TokenTree::new();
    for p in [7usize, 3, 6, 1, 2, 4, 5] {
        tree_nested7.insert_tokens(&seven[..p * PAGE_SIZE], "t1");
    }
    let (n7_bufs, n7_cap) = unique_buf_capacity(&tree_nested7.root);
    assert_eq!((n7_bufs, n7_cap), (3, 11 * PAGE_SIZE));
    assert!(n7_cap < 2 * seven.len());
}

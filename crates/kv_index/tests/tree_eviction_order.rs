use std::{
    collections::BTreeSet,
    sync::{
        atomic::{AtomicBool, AtomicUsize, Ordering},
        mpsc, Arc, Mutex, MutexGuard,
    },
    thread,
};

use kv_index::{
    hash_node_path, hash_token_path,
    snapshot::{SnapshotNode, TreeSnapshot},
    MatchResult, RadixTree, TenantId, TokenTree, Tree,
};

// Both trees draw LRU epochs from process-wide atomic counters; serializing each
// tree family's tests keeps consecutive epoch steps predictable without sleeps.
static TOKEN_EPOCH_LOCK: Mutex<()> = Mutex::new(());
static STRING_EPOCH_LOCK: Mutex<()> = Mutex::new(());

// `Tree::match_prefix_with_counts` refreshes the leaf epoch when `epoch & 0x7 == 0`.
const STRING_MATCH_SAMPLE_PERIOD: usize = 8;
const STRING_NODE_WEIGHT: usize = 1024;

fn tenant(name: &str) -> TenantId {
    Arc::from(name)
}

fn lock_unpoisoned(lock: &'static Mutex<()>) -> MutexGuard<'static, ()> {
    lock.lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
}

fn token_page(start: u32, page_size: usize) -> Vec<u32> {
    (start..start + page_size as u32).collect()
}

fn live_token_paths(tree: &TokenTree, tenant: &str) -> Vec<Vec<u32>> {
    tree.iter_entries()
        .filter(|(path, tenants)| {
            !path.is_empty() && tenants.iter().any(|(id, _)| id.as_ref() == tenant)
        })
        .map(|(path, _)| path)
        .collect()
}

fn live_string_paths(tree: &Tree, tenant: &str) -> Vec<String> {
    tree.iter_entries()
        .filter(|(path, tenants)| {
            !path.is_empty() && tenants.iter().any(|(id, _)| id.as_ref() == tenant)
        })
        .map(|(path, _)| path)
        .collect()
}

#[test]
fn token_tree_size_eviction_drops_older_disjoint_leaf_first() {
    let _guard = lock_unpoisoned(&TOKEN_EPOCH_LOCK);
    let tree = TokenTree::new();
    let page = tree.page_size();
    let tenant: TenantId = Arc::from("tenant1");
    let older = token_page(100, page);
    let newer = token_page(200, page);

    tree.insert_tokens(&older, "tenant1");
    tree.insert_tokens(&newer, "tenant1");
    assert_eq!(tree.total_token_size(), 2 * page);
    assert_eq!(tree.tenant_token_size(&tenant), 2 * page);

    tree.evict_tenant_by_size(page);

    assert_eq!(tree.total_token_size(), page);
    assert_eq!(tree.tenant_token_size(&tenant), page);
    assert_eq!(tree.match_prefix_with_counts(&older).matched_token_count, 0);
    let kept = tree.match_prefix_with_counts(&newer);
    assert_eq!(kept.matched_token_count, page);
    assert_eq!(kept.tenant.as_ref(), "tenant1");
}

#[test]
fn token_tree_size_eviction_drops_older_branching_leaf_first() {
    let _guard = lock_unpoisoned(&TOKEN_EPOCH_LOCK);
    let tree = TokenTree::new();
    let page = tree.page_size();
    let tenant: TenantId = Arc::from("tenant1");
    let shared = token_page(100, page);
    let mut older = shared.clone();
    older.extend(token_page(200, page));
    let mut newer = shared;
    newer.extend(token_page(300, page));

    tree.insert_tokens(&older, "tenant1");
    tree.insert_tokens(&newer, "tenant1");
    assert_eq!(tree.total_token_size(), 3 * page);
    assert_eq!(tree.tenant_token_size(&tenant), 3 * page);

    tree.evict_tenant_by_size(2 * page);

    assert_eq!(tree.total_token_size(), 2 * page);
    assert_eq!(tree.tenant_token_size(&tenant), 2 * page);
    assert_eq!(
        tree.match_prefix_with_counts(&older).matched_token_count,
        page
    );
    let kept = tree.match_prefix_with_counts(&newer);
    assert_eq!(kept.matched_token_count, 2 * page);
    assert_eq!(kept.tenant.as_ref(), "tenant1");
}

#[test]
fn token_tree_match_prefix_with_counts_promotes_older_leaf_past_eviction() {
    let _guard = lock_unpoisoned(&TOKEN_EPOCH_LOCK);
    let tree = TokenTree::new();
    let page = tree.page_size();
    let tenant: TenantId = Arc::from("tenant1");
    let first = token_page(100, page);
    let second = token_page(200, page);

    tree.insert_tokens(&first, "tenant1");
    tree.insert_tokens(&second, "tenant1");

    let hit = tree.match_prefix_with_counts(&first);
    assert_eq!(hit.matched_token_count, page);
    assert_eq!(hit.tenant.as_ref(), "tenant1");

    tree.evict_tenant_by_size(page);

    assert_eq!(tree.total_token_size(), page);
    assert_eq!(tree.tenant_token_size(&tenant), page);
    assert_eq!(
        tree.match_prefix_with_counts(&second).matched_token_count,
        0
    );
    let kept = tree.match_prefix_with_counts(&first);
    assert_eq!(kept.matched_token_count, page);
    assert_eq!(kept.tenant.as_ref(), "tenant1");
}

#[test]
fn token_tree_match_and_insert_with_promotes_older_leaf_on_cold_and_warm_cache() {
    let _guard = lock_unpoisoned(&TOKEN_EPOCH_LOCK);
    let tenant: TenantId = Arc::from("tenant1");

    // Two consecutive runs step the global counter by 6 (not a multiple of 16),
    // so at least one leaf starts with an unpopulated `last_tenant` cache.
    for _ in 0..2 {
        let tree = TokenTree::new();
        let page = tree.page_size();
        let first = token_page(100, page);
        let second = token_page(200, page);

        tree.insert_tokens(&first, "tenant1");
        tree.insert_tokens(&second, "tenant1");

        let hit = tree.match_and_insert_with(&first, |_| None);
        assert_eq!(hit.matched_token_count, page);
        assert_eq!(hit.tenant.as_ref(), "tenant1");

        tree.evict_tenant_by_size(page);

        assert_eq!(tree.total_token_size(), page);
        assert_eq!(tree.tenant_token_size(&tenant), page);
        assert_eq!(
            tree.match_prefix_with_counts(&second).matched_token_count,
            0
        );
        assert_eq!(
            tree.match_prefix_with_counts(&first).matched_token_count,
            page
        );
    }

    // Warm `last_tenant` cache path: populate `first`'s cache, insert a newer
    // leaf `third`, then promote `first` via `match_and_insert_with`.
    let tree = TokenTree::new();
    let page = tree.page_size();
    let first = token_page(100, page);
    let second = token_page(200, page);
    let third = token_page(300, page);

    tree.insert_tokens(&first, "tenant1");
    tree.insert_tokens(&second, "tenant1");
    assert_eq!(
        tree.match_prefix_with_counts(&first).matched_token_count,
        page
    );
    tree.insert_tokens(&third, "tenant1");

    let hit = tree.match_and_insert_with(&first, |_| None);
    assert_eq!(hit.matched_token_count, page);
    assert_eq!(hit.tenant.as_ref(), "tenant1");

    tree.evict_tenant_by_size(page);

    assert_eq!(tree.total_token_size(), page);
    assert_eq!(tree.tenant_token_size(&tenant), page);
    assert_eq!(
        tree.match_prefix_with_counts(&second).matched_token_count,
        0
    );
    assert_eq!(tree.match_prefix_with_counts(&third).matched_token_count, 0);
    assert_eq!(
        tree.match_prefix_with_counts(&first).matched_token_count,
        page
    );

    // Partial match inside a multi-page leaf also refreshes its LRU stamp.
    let tree = TokenTree::new();
    let mut first_long = token_page(400, page);
    first_long.extend(token_page(450, page));
    let mut second_long = token_page(500, page);
    second_long.extend(token_page(550, page));

    tree.insert_tokens(&first_long, "tenant1");
    tree.insert_tokens(&second_long, "tenant1");

    let partial = tree.match_and_insert_with(&first_long[..page], |_| None);
    assert_eq!(partial.matched_token_count, page);
    assert_eq!(partial.tenant.as_ref(), "tenant1");

    tree.evict_tenant_by_size(2 * page);

    assert_eq!(tree.total_token_size(), 2 * page);
    assert_eq!(tree.tenant_token_size(&tenant), 2 * page);
    assert_eq!(
        tree.match_prefix_with_counts(&second_long)
            .matched_token_count,
        0
    );
    assert_eq!(
        tree.match_prefix_with_counts(&first_long)
            .matched_token_count,
        2 * page
    );
}

#[test]
fn token_tree_match_and_insert_promotes_older_leaf_past_eviction() {
    let _guard = lock_unpoisoned(&TOKEN_EPOCH_LOCK);
    let tenant: TenantId = Arc::from("tenant1");

    for _ in 0..2 {
        let tree = TokenTree::new();
        let page = tree.page_size();
        let first = token_page(100, page);
        let second = token_page(200, page);

        tree.insert_tokens(&first, "tenant1");
        tree.insert_tokens(&second, "tenant1");

        let hit = tree.match_and_insert(&first, "tenant1");
        assert_eq!(hit.matched_token_count, page);
        assert_eq!(hit.tenant.as_ref(), "tenant1");

        tree.evict_tenant_by_size(page);

        assert_eq!(tree.total_token_size(), page);
        assert_eq!(tree.tenant_token_size(&tenant), page);
        assert_eq!(
            tree.match_prefix_with_counts(&second).matched_token_count,
            0
        );
        assert_eq!(
            tree.match_prefix_with_counts(&first).matched_token_count,
            page
        );
    }
}

#[test]
fn token_tree_radix_trait_and_legacy_match_promote_older_leaf_past_eviction() {
    let _guard = lock_unpoisoned(&TOKEN_EPOCH_LOCK);
    let tenant: TenantId = Arc::from("tenant1");

    let tree = TokenTree::new();
    let page = tree.page_size();
    let first = token_page(100, page);
    let second = token_page(200, page);
    tree.insert_tokens(&first, "tenant1");
    tree.insert_tokens(&second, "tenant1");
    assert_eq!(
        RadixTree::prefix_match(&tree, &first).as_deref(),
        Some("tenant1")
    );
    tree.evict_tenant_by_size(page);
    assert_eq!(tree.tenant_token_size(&tenant), page);
    assert_eq!(
        tree.match_prefix_with_counts(&second).matched_token_count,
        0
    );
    assert_eq!(
        tree.match_prefix_with_counts(&first).matched_token_count,
        page
    );

    let tree = TokenTree::new();
    tree.insert_tokens(&first, "tenant1");
    tree.insert_tokens(&second, "tenant1");
    let (matched, matched_tenant) = tree.prefix_match_legacy(&first);
    assert_eq!(matched, first);
    assert_eq!(matched_tenant, "tenant1");
    tree.evict_tenant_by_size(page);
    assert_eq!(tree.tenant_token_size(&tenant), page);
    assert_eq!(
        tree.match_prefix_with_counts(&second).matched_token_count,
        0
    );
    assert_eq!(
        tree.match_prefix_with_counts(&first).matched_token_count,
        page
    );
}

#[test]
fn token_tree_per_tenant_eviction_respects_insert_and_read_order() {
    let _guard = lock_unpoisoned(&TOKEN_EPOCH_LOCK);
    let tenant: TenantId = Arc::from("tenant1");

    let tree = TokenTree::new();
    let page = tree.page_size();
    let first = token_page(100, page);
    let second = token_page(200, page);
    tree.insert_tokens(&first, "tenant1");
    tree.insert_tokens(&second, "tenant1");
    tree.evict_tenant(&tenant, page);
    assert_eq!(tree.tenant_token_size(&tenant), page);
    assert_eq!(tree.match_prefix_with_counts(&first).matched_token_count, 0);
    assert_eq!(
        tree.match_prefix_with_counts(&second).matched_token_count,
        page
    );

    let tree = TokenTree::new();
    tree.insert_tokens(&first, "tenant1");
    tree.insert_tokens(&second, "tenant1");
    assert_eq!(
        tree.match_prefix_with_counts(&first).matched_token_count,
        page
    );
    tree.evict_tenant(&tenant, page);
    assert_eq!(tree.tenant_token_size(&tenant), page);
    assert_eq!(
        tree.match_prefix_with_counts(&second).matched_token_count,
        0
    );
    assert_eq!(
        tree.match_prefix_with_counts(&first).matched_token_count,
        page
    );
}

#[test]
fn token_tree_three_leaf_partial_eviction_evicts_untouched_leaves_in_lru_order() {
    let _guard = lock_unpoisoned(&TOKEN_EPOCH_LOCK);
    let tree = TokenTree::new();
    let page = tree.page_size();
    let tenant: TenantId = Arc::from("tenant1");
    let leaf_a = token_page(100, page);
    let leaf_b = token_page(200, page);
    let leaf_c = token_page(300, page);

    tree.insert_tokens(&leaf_a, "tenant1");
    tree.insert_tokens(&leaf_b, "tenant1");
    tree.insert_tokens(&leaf_c, "tenant1");
    assert_eq!(
        tree.match_prefix_with_counts(&leaf_a).matched_token_count,
        page
    );

    // First eviction removes `leaf_b`; inspect survivors read-only so the
    // relative LRU order between `leaf_c` and `leaf_a` stays untouched.
    tree.evict_tenant_by_size(2 * page);
    assert_eq!(tree.total_token_size(), 2 * page);
    assert_eq!(tree.tenant_token_size(&tenant), 2 * page);
    assert_eq!(
        tree.match_prefix_with_counts(&leaf_b).matched_token_count,
        0
    );
    let remaining = live_token_paths(&tree, "tenant1");
    assert_eq!(remaining.len(), 2);
    assert!(remaining.contains(&leaf_a));
    assert!(remaining.contains(&leaf_c));
    assert!(!remaining.contains(&leaf_b));

    tree.evict_tenant_by_size(page);
    assert_eq!(tree.total_token_size(), page);
    assert_eq!(tree.tenant_token_size(&tenant), page);
    assert_eq!(
        tree.match_prefix_with_counts(&leaf_b).matched_token_count,
        0
    );
    assert_eq!(
        tree.match_prefix_with_counts(&leaf_c).matched_token_count,
        0
    );
    let kept = tree.match_prefix_with_counts(&leaf_a);
    assert_eq!(kept.matched_token_count, page);
    assert_eq!(kept.tenant.as_ref(), "tenant1");

    // Reinserting `leaf_b` gives an unread leaf a newer stamp than read `leaf_a`,
    // distinguishing LRU recency from LFU or sticky read preference.
    tree.insert_tokens(&leaf_b, "tenant1");
    tree.evict_tenant_by_size(page);
    assert_eq!(tree.total_token_size(), page);
    assert_eq!(tree.tenant_token_size(&tenant), page);
    assert_eq!(
        tree.match_prefix_with_counts(&leaf_a).matched_token_count,
        0
    );
    let kept = tree.match_prefix_with_counts(&leaf_b);
    assert_eq!(kept.matched_token_count, page);
    assert_eq!(kept.tenant.as_ref(), "tenant1");
}

#[test]
fn string_tree_size_eviction_drops_older_disjoint_leaf_first() {
    let _guard = lock_unpoisoned(&STRING_EPOCH_LOCK);
    let tree = Tree::new();
    let tenant: TenantId = Arc::from("tenant1");

    tree.insert_text("alpha_leaf", "tenant1");
    let one_leaf = tree.total_char_size();
    tree.insert_text("bravo_leaf", "tenant1");
    assert_eq!(tree.total_char_size(), 2 * one_leaf);
    assert_eq!(tree.tenant_char_size(&tenant), 2 * one_leaf);

    tree.evict_tenant_by_size(one_leaf);

    assert_eq!(tree.total_char_size(), one_leaf);
    assert_eq!(tree.tenant_char_size(&tenant), one_leaf);
    assert_eq!(
        tree.match_prefix_with_counts("alpha_leaf")
            .matched_char_count,
        0
    );
    assert_eq!(tree.prefix_match_tenant("alpha_leaf", "tenant1"), "");
    let kept = tree.match_prefix_with_counts("bravo_leaf");
    assert_eq!(kept.matched_char_count, "bravo_leaf".chars().count());
    assert_eq!(kept.tenant.as_ref(), "tenant1");
    assert_eq!(
        tree.prefix_match_tenant("bravo_leaf", "tenant1"),
        "bravo_leaf"
    );
}

#[test]
fn string_tree_size_eviction_drops_older_branching_leaf_first() {
    let _guard = lock_unpoisoned(&STRING_EPOCH_LOCK);
    let tree = Tree::new();
    let tenant: TenantId = Arc::from("tenant1");

    tree.insert_text("shared/alpha", "tenant1");
    let first_total = tree.total_char_size();
    let node_weight = first_total - "shared/alpha".chars().count();

    tree.insert_text("shared/bravo", "tenant1");
    let both_total = tree.total_char_size();
    let leaf_size = "alpha".chars().count() + node_weight;
    let expected_after = both_total - leaf_size;

    tree.evict_tenant_by_size(expected_after);

    assert_eq!(tree.total_char_size(), expected_after);
    assert_eq!(tree.tenant_char_size(&tenant), expected_after);
    assert_eq!(
        tree.match_prefix_with_counts("shared/alpha")
            .matched_char_count,
        "shared/".chars().count()
    );
    assert_eq!(
        tree.prefix_match_tenant("shared/alpha", "tenant1"),
        "shared/"
    );
    let kept = tree.match_prefix_with_counts("shared/bravo");
    assert_eq!(kept.matched_char_count, "shared/bravo".chars().count());
    assert_eq!(kept.tenant.as_ref(), "tenant1");
    assert_eq!(
        tree.prefix_match_tenant("shared/bravo", "tenant1"),
        "shared/bravo"
    );
}

#[test]
fn string_tree_prefix_match_tenant_promotes_older_leaf_past_eviction() {
    let _guard = lock_unpoisoned(&STRING_EPOCH_LOCK);
    let tree = Tree::new();
    let tenant: TenantId = Arc::from("tenant1");

    tree.insert_text("alpha_leaf", "tenant1");
    let one_leaf = tree.total_char_size();
    tree.insert_text("bravo_leaf", "tenant1");

    assert_eq!(
        tree.prefix_match_tenant("alpha_leaf", "tenant1"),
        "alpha_leaf"
    );

    tree.evict_tenant_by_size(one_leaf);

    assert_eq!(tree.total_char_size(), one_leaf);
    assert_eq!(tree.tenant_char_size(&tenant), one_leaf);
    assert_eq!(
        tree.match_prefix_with_counts("bravo_leaf")
            .matched_char_count,
        0
    );
    assert_eq!(tree.prefix_match_tenant("bravo_leaf", "tenant1"), "");
    let kept = tree.match_prefix_with_counts("alpha_leaf");
    assert_eq!(kept.matched_char_count, "alpha_leaf".chars().count());
    assert_eq!(kept.tenant.as_ref(), "tenant1");
}

#[test]
fn string_tree_match_prefix_with_counts_promotes_older_leaf_past_eviction() {
    let _guard = lock_unpoisoned(&STRING_EPOCH_LOCK);
    let tree = Tree::new();
    let tenant: TenantId = Arc::from("tenant1");

    tree.insert_text("alpha_leaf", "tenant1");
    let one_leaf = tree.total_char_size();
    tree.insert_text("bravo_leaf", "tenant1");

    for _ in 0..STRING_MATCH_SAMPLE_PERIOD {
        let hit = tree.match_prefix_with_counts("alpha_leaf");
        assert_eq!(hit.matched_char_count, "alpha_leaf".chars().count());
        assert_eq!(hit.tenant.as_ref(), "tenant1");
    }

    tree.evict_tenant_by_size(one_leaf);

    assert_eq!(tree.total_char_size(), one_leaf);
    assert_eq!(tree.tenant_char_size(&tenant), one_leaf);
    assert_eq!(
        tree.match_prefix_with_counts("bravo_leaf")
            .matched_char_count,
        0
    );
    let kept = tree.match_prefix_with_counts("alpha_leaf");
    assert_eq!(kept.matched_char_count, "alpha_leaf".chars().count());
    assert_eq!(kept.tenant.as_ref(), "tenant1");
}

#[test]
fn string_tree_radix_trait_and_legacy_match_promote_older_leaf_past_eviction() {
    let _guard = lock_unpoisoned(&STRING_EPOCH_LOCK);
    let tenant: TenantId = Arc::from("tenant1");

    let tree = Tree::new();
    tree.insert_text("alpha_leaf", "tenant1");
    let one_leaf = tree.total_char_size();
    tree.insert_text("bravo_leaf", "tenant1");
    for _ in 0..STRING_MATCH_SAMPLE_PERIOD {
        assert_eq!(
            RadixTree::prefix_match(&tree, "alpha_leaf").as_deref(),
            Some("tenant1")
        );
    }
    tree.evict_tenant_by_size(one_leaf);
    assert_eq!(tree.tenant_char_size(&tenant), one_leaf);
    assert_eq!(
        tree.match_prefix_with_counts("bravo_leaf")
            .matched_char_count,
        0
    );
    assert_eq!(
        tree.match_prefix_with_counts("alpha_leaf")
            .matched_char_count,
        "alpha_leaf".chars().count()
    );

    let tree = Tree::new();
    tree.insert_text("alpha_leaf", "tenant1");
    tree.insert_text("bravo_leaf", "tenant1");
    for _ in 0..STRING_MATCH_SAMPLE_PERIOD {
        let (matched, matched_tenant) = tree.prefix_match_legacy("alpha_leaf");
        assert_eq!(matched, "alpha_leaf");
        assert_eq!(matched_tenant, "tenant1");
    }
    tree.evict_tenant_by_size(one_leaf);
    assert_eq!(tree.tenant_char_size(&tenant), one_leaf);
    assert_eq!(
        tree.match_prefix_with_counts("bravo_leaf")
            .matched_char_count,
        0
    );
    assert_eq!(
        tree.match_prefix_with_counts("alpha_leaf")
            .matched_char_count,
        "alpha_leaf".chars().count()
    );
}

#[test]
fn string_tree_match_and_insert_apis_promote_older_leaf_past_eviction() {
    let _guard = lock_unpoisoned(&STRING_EPOCH_LOCK);
    let tenant: TenantId = Arc::from("tenant1");

    // match_and_insert_with returning None delegates stamping to `finish_match`.
    let tree = Tree::new();
    tree.insert_text("alpha_leaf", "tenant1");
    let one_leaf = tree.total_char_size();
    tree.insert_text("bravo_leaf", "tenant1");
    for _ in 0..STRING_MATCH_SAMPLE_PERIOD {
        let hit = tree.match_and_insert_with("alpha_leaf", |_| None);
        assert_eq!(hit.matched_char_count, "alpha_leaf".chars().count());
        assert_eq!(hit.tenant.as_ref(), "tenant1");
    }
    tree.evict_tenant_by_size(one_leaf);
    assert_eq!(tree.total_char_size(), one_leaf);
    assert_eq!(tree.tenant_char_size(&tenant), one_leaf);
    assert_eq!(
        tree.match_prefix_with_counts("bravo_leaf")
            .matched_char_count,
        0
    );
    assert_eq!(
        tree.match_prefix_with_counts("alpha_leaf")
            .matched_char_count,
        "alpha_leaf".chars().count()
    );

    // match_and_insert unconditionally stamps the leaf on an exact hit.
    for _ in 0..2 {
        let tree = Tree::new();
        tree.insert_text("alpha_leaf", "tenant1");
        tree.insert_text("bravo_leaf", "tenant1");
        let hit = tree.match_and_insert("alpha_leaf", "tenant1");
        assert_eq!(hit.matched_char_count, "alpha_leaf".chars().count());
        assert_eq!(hit.tenant.as_ref(), "tenant1");

        tree.evict_tenant_by_size(one_leaf);
        assert_eq!(tree.total_char_size(), one_leaf);
        assert_eq!(tree.tenant_char_size(&tenant), one_leaf);
        assert_eq!(
            tree.match_prefix_with_counts("bravo_leaf")
                .matched_char_count,
            0
        );
        assert_eq!(
            tree.match_prefix_with_counts("alpha_leaf")
                .matched_char_count,
            "alpha_leaf".chars().count()
        );
    }
}

#[test]
fn string_tree_three_leaf_partial_eviction_evicts_untouched_leaves_in_lru_order() {
    let _guard = lock_unpoisoned(&STRING_EPOCH_LOCK);
    let tree = Tree::new();
    let tenant: TenantId = Arc::from("tenant1");

    tree.insert_text("alpha_leaf", "tenant1");
    let one_leaf = tree.total_char_size();
    tree.insert_text("bravo_leaf", "tenant1");
    tree.insert_text("charlie_lf", "tenant1");
    assert_eq!(tree.total_char_size(), 3 * one_leaf);

    assert_eq!(
        tree.prefix_match_tenant("alpha_leaf", "tenant1"),
        "alpha_leaf"
    );

    // First eviction removes `bravo_leaf`; inspect survivors read-only so the
    // relative LRU order between `charlie_lf` and `alpha_leaf` stays untouched.
    tree.evict_tenant_by_size(2 * one_leaf);
    assert_eq!(tree.total_char_size(), 2 * one_leaf);
    assert_eq!(tree.tenant_char_size(&tenant), 2 * one_leaf);
    assert_eq!(
        tree.match_prefix_with_counts("bravo_leaf")
            .matched_char_count,
        0
    );
    assert_eq!(
        live_string_paths(&tree, "tenant1"),
        vec!["alpha_leaf".to_string(), "charlie_lf".to_string()]
    );

    tree.evict_tenant_by_size(one_leaf);
    assert_eq!(tree.total_char_size(), one_leaf);
    assert_eq!(tree.tenant_char_size(&tenant), one_leaf);
    assert_eq!(
        tree.match_prefix_with_counts("bravo_leaf")
            .matched_char_count,
        0
    );
    assert_eq!(
        tree.match_prefix_with_counts("charlie_lf")
            .matched_char_count,
        0
    );
    let kept = tree.match_prefix_with_counts("alpha_leaf");
    assert_eq!(kept.matched_char_count, "alpha_leaf".chars().count());
    assert_eq!(kept.tenant.as_ref(), "tenant1");

    // Reinserting `bravo_leaf` gives an unread leaf a newer epoch than read
    // `alpha_leaf`, distinguishing LRU recency from sticky read preference.
    tree.insert_text("bravo_leaf", "tenant1");
    tree.evict_tenant_by_size(one_leaf);
    assert_eq!(tree.total_char_size(), one_leaf);
    assert_eq!(tree.tenant_char_size(&tenant), one_leaf);
    assert_eq!(
        tree.match_prefix_with_counts("alpha_leaf")
            .matched_char_count,
        0
    );
    assert_eq!(tree.prefix_match_tenant("alpha_leaf", "tenant1"), "");
    let kept = tree.match_prefix_with_counts("bravo_leaf");
    assert_eq!(kept.matched_char_count, "bravo_leaf".chars().count());
    assert_eq!(kept.tenant.as_ref(), "tenant1");
}

struct AbortOnPanic<'a>(&'a AtomicBool);

impl Drop for AbortOnPanic<'_> {
    fn drop(&mut self) {
        if thread::panicking() {
            self.0.store(true, Ordering::Release);
        }
    }
}

struct Rendezvous {
    threads: usize,
    ready: AtomicUsize,
    aborted: AtomicBool,
}

impl Rendezvous {
    fn new(threads: usize) -> Self {
        Self {
            threads,
            ready: AtomicUsize::new(0),
            aborted: AtomicBool::new(false),
        }
    }

    fn abort_guard(&self) -> AbortOnPanic<'_> {
        AbortOnPanic(&self.aborted)
    }

    fn is_aborted(&self) -> bool {
        self.aborted.load(Ordering::Acquire)
    }

    fn wait(&self, round: usize) -> bool {
        let target = (round + 1) * self.threads;
        self.ready.fetch_add(1, Ordering::AcqRel);
        let mut spins = 0_u8;
        while self.ready.load(Ordering::Acquire) < target {
            if self.is_aborted() {
                return false;
            }
            if cfg!(miri) || spins >= 64 {
                thread::yield_now();
            } else {
                spins += 1;
                std::hint::spin_loop();
            }
        }
        !self.is_aborted()
    }
}

fn join_all<'scope>(handles: Vec<thread::ScopedJoinHandle<'scope, ()>>) {
    let mut first_panic = None;
    for handle in handles {
        if let Err(payload) = handle.join() {
            first_panic.get_or_insert(payload);
        }
    }
    if let Some(payload) = first_panic {
        std::panic::resume_unwind(payload);
    }
}

fn seed_branching_tree() -> (TokenTree, usize, Vec<u32>, Vec<u32>, Vec<u32>) {
    let tree = TokenTree::new();
    let page = tree.page_size();
    let shared = token_page(100, page);
    let leaf_a = [shared.as_slice(), &token_page(200, page)].concat();
    let leaf_b = [shared.as_slice(), &token_page(300, page)].concat();

    tree.insert_tokens(&leaf_a, "worker-a");
    tree.insert_tokens(&leaf_b, "worker-a");
    // Refresh `leaf_b` top-down so timestamps satisfy `leaf_a < shared < leaf_b`.
    assert_eq!(
        tree.match_prefix_with_counts(&leaf_b).matched_token_count,
        2 * page
    );

    (tree, page, shared, leaf_a, leaf_b)
}

#[test]
fn token_tree_aligned_len_rounds_down_to_whole_pages() {
    let _guard = lock_unpoisoned(&TOKEN_EPOCH_LOCK);
    let tree = TokenTree::new();
    let page = tree.page_size();
    assert_eq!(tree.aligned_len(0), 0);
    assert_eq!(tree.aligned_len(1), 0);
    assert_eq!(tree.aligned_len(page - 1), 0);
    assert_eq!(tree.aligned_len(page), page);
    assert_eq!(tree.aligned_len(page + 1), page);
    assert_eq!(tree.aligned_len(2 * page + 3), 2 * page);

    let small = TokenTree::with_config(4, tree.eviction_policy());
    assert_eq!(small.aligned_len(0), 0);
    assert_eq!(small.aligned_len(1), 0);
    assert_eq!(small.aligned_len(3), 0);
    assert_eq!(small.aligned_len(4), 4);
    assert_eq!(small.aligned_len(5), 4);
    assert_eq!(small.aligned_len(11), 8);
}

#[test]
fn token_tree_radix_tree_trait_reports_misses_matched_tenant_and_exact_sizes() {
    let _guard = lock_unpoisoned(&TOKEN_EPOCH_LOCK);
    let tree = TokenTree::new();
    let page = tree.page_size();
    let tenant: TenantId = Arc::from("worker-a");
    let prompt = [token_page(100, page), token_page(200, page)].concat();
    let disjoint = token_page(300, page);

    assert_eq!(RadixTree::tenant_size(&tree, &tenant), 0);
    assert_eq!(RadixTree::prefix_match(&tree, &prompt), None);
    assert_eq!(RadixTree::prefix_match(&tree, &[]), None);

    RadixTree::insert(&tree, &prompt, "worker-a");
    assert_eq!(RadixTree::tenant_size(&tree, &tenant), 2 * page);
    assert_eq!(RadixTree::prefix_match(&tree, &disjoint), None);
    assert_eq!(RadixTree::prefix_match(&tree, &prompt[..page - 1]), None);
    assert_eq!(
        RadixTree::prefix_match(&tree, &prompt).as_deref(),
        Some("worker-a")
    );

    let matched = RadixTree::prefix_match_with_counts(&tree, &prompt);
    assert_eq!(MatchResult::tenant(&matched).as_ref(), "worker-a");
    assert_eq!(MatchResult::matched_count(&matched), 2 * page);
    assert_eq!(MatchResult::input_count(&matched), 2 * page);

    RadixTree::evict(&tree, &tenant, 0);
    assert_eq!(RadixTree::tenant_size(&tree, &tenant), 0);
    assert_eq!(RadixTree::prefix_match(&tree, &prompt), None);

    RadixTree::insert(&tree, &prompt, "worker-a");
    assert_eq!(RadixTree::tenant_size(&tree, &tenant), 2 * page);
    RadixTree::reset(&tree);
    assert_eq!(RadixTree::tenant_size(&tree, &tenant), 0);
}

#[test]
fn token_tree_evict_tenant_keeps_older_parent_until_newer_child_leaf_evicts() {
    let _guard = lock_unpoisoned(&TOKEN_EPOCH_LOCK);
    let tree = TokenTree::new();
    let page = tree.page_size();
    let tenant: TenantId = Arc::from("worker-a");
    let prefix = token_page(100, page);
    let full = [prefix.as_slice(), &token_page(200, page)].concat();

    tree.insert_tokens(&prefix, "worker-a");
    tree.insert_tokens(&full, "worker-a");
    // Top-down matching stamps `prefix` before `full`, so the parent is strictly older.
    assert_eq!(
        tree.match_prefix_with_counts(&full).matched_token_count,
        2 * page
    );

    tree.evict_tenant(&tenant, page);
    assert_eq!(tree.tenant_token_size(&tenant), page);
    assert_eq!(
        tree.match_prefix_with_counts(&prefix).matched_token_count,
        page
    );
    assert_eq!(
        tree.match_prefix_with_counts(&full).matched_token_count,
        page
    );
}

#[test]
fn token_tree_branching_eviction_keeps_shared_parent_while_sibling_leaf_lives() {
    let _guard = lock_unpoisoned(&TOKEN_EPOCH_LOCK);
    let tenant: TenantId = Arc::from("worker-a");

    let (tree, page, shared, leaf_a, leaf_b) = seed_branching_tree();
    tree.evict_tenant(&tenant, page);
    assert_eq!(tree.tenant_token_size(&tenant), page);
    assert_eq!(
        tree.match_prefix_with_counts(&shared).matched_token_count,
        page
    );
    assert_eq!(
        tree.match_prefix_with_counts(&leaf_a).matched_token_count,
        page
    );
    assert_eq!(
        tree.match_prefix_with_counts(&leaf_b).matched_token_count,
        page
    );

    let (tree, page, shared, leaf_a, leaf_b) = seed_branching_tree();
    tree.evict_tenant_by_size(page);
    assert_eq!(tree.tenant_token_size(&tenant), page);
    assert_eq!(
        tree.match_prefix_with_counts(&shared).matched_token_count,
        page
    );
    assert_eq!(
        tree.match_prefix_with_counts(&leaf_a).matched_token_count,
        page
    );
    assert_eq!(
        tree.match_prefix_with_counts(&leaf_b).matched_token_count,
        page
    );
}

#[test]
fn token_tree_concurrent_same_hash_inserts_retain_every_hashed_entry() {
    let _guard = lock_unpoisoned(&TOKEN_EPOCH_LOCK);
    const ROUNDS: usize = if cfg!(miri) { 8 } else { 512 };

    let tree = TokenTree::new();
    let page = tree.page_size();
    let prompts: Vec<(Vec<u32>, u64)> = (0..ROUNDS)
        .map(|round| {
            let tokens = token_page((100 + round as u32) * page as u32, page);
            let hash = hash_token_path(&tokens);
            (tokens, hash)
        })
        .collect();
    for (tokens, _) in &prompts {
        tree.insert_tokens(tokens, "worker-a");
    }

    let gate = Rendezvous::new(2);
    thread::scope(|scope| {
        let _scope_abort = gate.abort_guard();
        let handles: Vec<_> = (0..2)
            .map(|_| {
                let tree = &tree;
                let prompts = &prompts;
                let gate = &gate;
                scope.spawn(move || {
                    let _abort = gate.abort_guard();
                    for (round, (tokens, hash)) in prompts.iter().enumerate() {
                        if !gate.wait(round) {
                            break;
                        }
                        tree.insert_tokens_with_hash(tokens, "worker-a", *hash);
                    }
                })
            })
            .collect();
        join_all(handles);
    });

    assert_eq!(tree.hashed_paths(), prompts.len());
    let expected: BTreeSet<Vec<u32>> = prompts.iter().map(|(tokens, _)| tokens.clone()).collect();
    for (tokens, hash) in &prompts {
        let entry = tree.entry_by_hash(*hash);
        assert!(
            entry.as_ref().is_some_and(|(path, tenants)| path == tokens
                && tenants.iter().any(|(t, _)| t.as_ref() == "worker-a")),
            "missing live hashed entry for hash {hash}"
        );
    }
    let listed: BTreeSet<Vec<u32>> = tree
        .iter_entries()
        .filter_map(|(path, _)| (!path.is_empty()).then_some(path))
        .collect();
    assert_eq!(listed, expected);
}

#[test]
fn token_tree_concurrent_repeating_page_splits_keep_entry_by_hash_reachable() {
    let _guard = lock_unpoisoned(&TOKEN_EPOCH_LOCK);
    const ROUNDS: usize = if cfg!(miri) { 8 } else { 512 };

    let tree = TokenTree::new();
    let page = tree.page_size();
    let items: Vec<(Vec<u32>, Vec<u32>, u64)> = (0..ROUNDS)
        .map(|round| {
            let prefix = token_page((10_000 + round as u32) * page as u32, page);
            let prompt = [prefix.as_slice(), prefix.as_slice()].concat();
            let hash = hash_token_path(&prompt);
            (prefix, prompt, hash)
        })
        .collect();
    for (_, prompt, hash) in &items {
        tree.insert_tokens_with_hash(prompt, "worker-a", *hash);
    }

    let gate = Rendezvous::new(2);
    let split_completed = AtomicUsize::new(0);
    thread::scope(|scope| {
        let _scope_abort = gate.abort_guard();
        let splitter = {
            let tree = &tree;
            let items = &items;
            let gate = &gate;
            let split_completed = &split_completed;
            scope.spawn(move || {
                let _abort = gate.abort_guard();
                for (round, (prefix, _, _)) in items.iter().enumerate() {
                    if !gate.wait(round) {
                        break;
                    }
                    tree.insert_tokens(prefix, "worker-b");
                    split_completed.store(round + 1, Ordering::Release);
                }
            })
        };
        let reader = {
            let tree = &tree;
            let items = &items;
            let gate = &gate;
            let split_completed = &split_completed;
            scope.spawn(move || {
                let _abort = gate.abort_guard();
                for (round, (_, prompt, hash)) in items.iter().enumerate() {
                    if !gate.wait(round) {
                        break;
                    }
                    loop {
                        let entry = tree.entry_by_hash(*hash);
                        assert!(
                            entry.as_ref().is_some_and(|(path, _)| path == prompt),
                            "round {round}: repeating-page split hid live entry for hash {hash}"
                        );
                        if split_completed.load(Ordering::Acquire) > round || gate.is_aborted() {
                            break;
                        }
                    }
                }
            })
        };
        join_all(vec![splitter, reader]);
    });

    let expected_prefixes: BTreeSet<Vec<u32>> =
        items.iter().map(|(prefix, _, _)| prefix.clone()).collect();
    let split_prefixes: BTreeSet<Vec<u32>> =
        live_token_paths(&tree, "worker-b").into_iter().collect();
    assert_eq!(split_prefixes, expected_prefixes);

    for (_, prompt, hash) in &items {
        let entry = tree.entry_by_hash(*hash);
        assert!(
            entry.as_ref().is_some_and(|(path, _)| path == prompt),
            "post-split lookup missed live entry for hash {hash}"
        );
    }
}

fn assert_match_result<R: MatchResult>(
    result: &R,
    expected_tenant: &str,
    expected_matched: usize,
    expected_input: usize,
) {
    assert_eq!(result.tenant().as_ref(), expected_tenant);
    assert_eq!(result.matched_count(), expected_matched);
    assert_eq!(result.input_count(), expected_input);
    let expected_ratio = if expected_input == 0 {
        0.0
    } else {
        expected_matched as f64 / expected_input as f64
    };
    assert!(
        (result.hit_ratio() - expected_ratio).abs() < f64::EPSILON,
        "hit_ratio {} != expected {expected_ratio}",
        result.hit_ratio(),
    );
}

fn snap_node(edge: &str, tenants: &[(&str, u64)], child_count: u32) -> SnapshotNode {
    SnapshotNode {
        edge: edge.to_string(),
        tenants: tenants.iter().map(|&(t, ts)| (t.to_string(), ts)).collect(),
        child_count,
    }
}

#[test]
fn string_tree_match_result_reports_tenant_counts_and_hit_ratio_across_match_kinds() {
    let _guard = lock_unpoisoned(&STRING_EPOCH_LOCK);
    let tree = Tree::new();

    let empty_input = <Tree as RadixTree>::prefix_match_with_counts(&tree, "");
    assert_match_result(&empty_input, "empty", 0, 0);
    assert!(empty_input.matched_tenants.is_empty());

    let empty_tree_miss = <Tree as RadixTree>::prefix_match_with_counts(&tree, "miss");
    assert_match_result(&empty_tree_miss, "empty", 0, 4);
    assert!(empty_tree_miss.matched_tenants.is_empty());

    tree.insert_text("hello", "w1");

    let populated_empty = <Tree as RadixTree>::prefix_match_with_counts(&tree, "");
    assert_match_result(&populated_empty, "w1", 0, 0);
    assert!(populated_empty.matched_tenants.is_empty());

    let populated_miss = <Tree as RadixTree>::prefix_match_with_counts(&tree, "xyz");
    assert_match_result(&populated_miss, "w1", 0, 3);
    assert!(populated_miss.matched_tenants.is_empty());

    let partial = <Tree as RadixTree>::prefix_match_with_counts(&tree, "hello world");
    assert_match_result(&partial, "w1", 5, 11);
    assert_eq!(partial.matched_tenants.len(), 1);
    assert_eq!(partial.matched_tenants[0].as_ref(), "w1");

    let partial_edge = <Tree as RadixTree>::prefix_match_with_counts(&tree, "help me");
    assert_match_result(&partial_edge, "w1", 3, 7);

    let short_prefix = <Tree as RadixTree>::prefix_match_with_counts(&tree, "hel");
    assert_match_result(&short_prefix, "w1", 3, 3);

    let full = <Tree as RadixTree>::prefix_match_with_counts(&tree, "hello");
    assert_match_result(&full, "w1", 5, 5);
    assert_eq!(full.matched_tenants.len(), 1);
    assert_eq!(full.matched_tenants[0].as_ref(), "w1");

    tree.insert_text("café ", "w2");

    let utf8_partial = <Tree as RadixTree>::prefix_match_with_counts(&tree, "café résumé");
    assert_match_result(&utf8_partial, "w2", 5, 11);

    let utf8_full = <Tree as RadixTree>::prefix_match_with_counts(&tree, "café ");
    assert_match_result(&utf8_full, "w2", 5, 5);
}

#[test]
fn string_tree_prefix_match_tenant_returns_exact_partial_edge_prefix_for_ascii_and_utf8() {
    let _guard = lock_unpoisoned(&STRING_EPOCH_LOCK);
    let tree = Tree::new();
    tree.insert_text("hello", "t1");
    tree.insert_text("hello world", "t1");

    assert_eq!(tree.prefix_match_tenant("hello wo", "t1"), "hello wo");
    assert_eq!(tree.prefix_match_tenant("hello work", "t1"), "hello wor");
    assert_eq!(
        tree.prefix_match_tenant("hello world!", "t1"),
        "hello world"
    );
    assert_eq!(tree.prefix_match_tenant("hel", "t1"), "hel");
    assert_eq!(tree.prefix_match_tenant("help", "t1"), "hel");

    tree.insert_text("αβγ", "t1");
    tree.insert_text("αβγδεζ", "t1");
    assert_eq!(tree.prefix_match_tenant("αβ!", "t1"), "αβ");
    assert_eq!(tree.prefix_match_tenant("αβζ", "t1"), "αβ");
    assert_eq!(tree.prefix_match_tenant("αβγδε!", "t1"), "αβγδε");
    assert_eq!(tree.prefix_match_tenant("αβγδεη", "t1"), "αβγδε");

    tree.insert_text("🦀🚀", "t1");
    tree.insert_text("🦀🚀✨🔥", "t1");
    assert_eq!(tree.prefix_match_tenant("🦀?", "t1"), "🦀");
    assert_eq!(tree.prefix_match_tenant("🦀🔥", "t1"), "🦀");
    assert_eq!(tree.prefix_match_tenant("🦀🚀✨!", "t1"), "🦀🚀✨");
    assert_eq!(tree.prefix_match_tenant("🦀🚀✨💧", "t1"), "🦀🚀✨");

    tree.insert_text("hello world", "t2");
    tree.insert_text("hello universe", "t2");
    assert_eq!(tree.prefix_match_tenant("hello uni", "t2"), "hello uni");
    assert_eq!(tree.prefix_match_tenant("hello uni", "t1"), "hello ");
}

#[test]
fn string_tree_evict_by_tenant_retains_entries_within_partial_budget() {
    let _guard = lock_unpoisoned(&STRING_EPOCH_LOCK);
    let tree = Tree::new();
    tree.insert_text("aaaa", "t1");
    tree.insert_text("bbbb", "t1");
    tree.insert_text("cccc", "t1");

    let t1: TenantId = Arc::from("t1");
    let full = tree.tenant_char_size(&t1);
    assert!(full > 0 && full.is_multiple_of(3));
    let one = full / 3;

    tree.evict_by_tenant(&t1, one);
    assert_eq!(tree.tenant_char_size(&t1), one);
    assert_eq!(tree.total_char_size(), one);
    assert_eq!(
        tree.get_used_size_per_tenant().get("t1").copied(),
        Some(one)
    );
    assert_eq!(tree.prefix_match_tenant("aaaa", "t1"), "");
    assert_eq!(tree.prefix_match_tenant("bbbb", "t1"), "");
    assert_eq!(tree.prefix_match_tenant("cccc", "t1"), "cccc");

    <Tree as RadixTree>::evict(&tree, &t1, one);
    assert_eq!(tree.tenant_char_size(&t1), one);
    assert_eq!(tree.prefix_match_tenant("cccc", "t1"), "cccc");

    let two_tenant_tree = Tree::new();
    two_tenant_tree.insert_text("zzzz", "t1");
    two_tenant_tree.insert_text("cccc", "t2");
    two_tenant_tree.insert_text("dddd", "t2");
    two_tenant_tree.insert_text("eeee", "t2");

    let t2: TenantId = Arc::from("t2");
    let total = two_tenant_tree.tenant_char_size(&t2);
    assert!(total > 0 && total.is_multiple_of(3));
    let unit = total / 3;
    assert_eq!(two_tenant_tree.tenant_size(&t1), unit);

    <Tree as RadixTree>::evict(&two_tenant_tree, &t2, 2 * unit);
    assert_eq!(two_tenant_tree.tenant_size(&t1), unit);
    assert_eq!(two_tenant_tree.tenant_char_size(&t2), 2 * unit);
    assert_eq!(two_tenant_tree.total_char_size(), 3 * unit);
    assert_eq!(
        two_tenant_tree
            .get_used_size_per_tenant()
            .get("t1")
            .copied(),
        Some(unit),
    );
    assert_eq!(
        two_tenant_tree
            .get_used_size_per_tenant()
            .get("t2")
            .copied(),
        Some(2 * unit),
    );
    assert_eq!(two_tenant_tree.prefix_match_tenant("zzzz", "t1"), "zzzz");
    assert_eq!(two_tenant_tree.prefix_match_tenant("cccc", "t2"), "");
    assert_eq!(two_tenant_tree.prefix_match_tenant("dddd", "t2"), "dddd");
    assert_eq!(two_tenant_tree.prefix_match_tenant("eeee", "t2"), "eeee");
}

#[test]
fn string_tree_concurrent_same_hash_inserts_preserve_all_hash_entries() {
    let _guard = lock_unpoisoned(&STRING_EPOCH_LOCK);
    const THREADS: usize = 4;
    const COUNT: usize = if cfg!(miri) { 8 } else { 1_000 };
    let tree = Tree::new();
    let entries: Vec<(String, u64)> = (0..COUNT)
        .map(|i| {
            let lead = char::from_u32(0x0100 + i as u32)
                .expect("offset range stays within valid Unicode scalars");
            let prompt = format!("{lead}{i}");
            let hash = hash_node_path(&prompt);
            (prompt, hash)
        })
        .collect();

    // Pre-insert unnamed leaves so worker threads race to assign the initial path hash.
    for (prompt, _) in &entries {
        tree.insert_text(prompt, "w1");
    }

    let gate = Rendezvous::new(THREADS);
    thread::scope(|scope| {
        let _scope_abort = gate.abort_guard();
        let handles: Vec<_> = (0..THREADS)
            .map(|_| {
                let tree = &tree;
                let entries = &entries;
                let gate = &gate;
                scope.spawn(move || {
                    let _abort = gate.abort_guard();
                    for (round, (prompt, hash)) in entries.iter().enumerate() {
                        if !gate.wait(round) {
                            break;
                        }
                        tree.insert_text_with_hash(prompt, "w1", *hash);
                    }
                })
            })
            .collect();
        join_all(handles);
    });

    assert_eq!(tree.hashed_paths(), COUNT);
    for (prompt, hash) in &entries {
        let (path, tenants) = tree
            .entry_by_hash(*hash)
            .expect("hash entry must survive concurrent same-hash inserts");
        assert_eq!(path, *prompt);
        assert_eq!(tenants.len(), 1);
        assert_eq!(tenants[0].0.as_ref(), "w1");
    }

    let (first_prompt, old_hash) = &entries[0];
    let replacement_hash = old_hash ^ 1;
    let replacement_hash = if replacement_hash == 0 {
        2
    } else {
        replacement_hash
    };
    tree.insert_text_with_hash(first_prompt, "w1", replacement_hash);
    assert!(tree.entry_by_hash(*old_hash).is_none());
    let (path, _) = tree
        .entry_by_hash(replacement_hash)
        .expect("replacement hash must be registered");
    assert_eq!(path, *first_prompt);
    assert_eq!(tree.hashed_paths(), COUNT);
}

#[test]
fn string_tree_from_snapshot_skips_empty_edge_leaf_and_keeps_following_siblings() {
    let _guard = lock_unpoisoned(&STRING_EPOCH_LOCK);
    let snapshot = TreeSnapshot {
        nodes: vec![
            snap_node("", &[("w1", 1), ("w2", 1)], 3),
            snap_node("", &[("ghost", 1)], 0),
            snap_node("hello", &[("w1", 10)], 0),
            snap_node("world", &[("w2", 20)], 0),
        ],
    };
    let clean_snapshot = TreeSnapshot {
        nodes: vec![
            snap_node("", &[("w1", 1), ("w2", 1)], 2),
            snap_node("hello", &[("w1", 10)], 0),
            snap_node("world", &[("w2", 20)], 0),
        ],
    };

    let restored = Tree::from_snapshot(&snapshot);
    let clean = Tree::from_snapshot(&clean_snapshot);

    let hello = restored.match_prefix_with_counts("hello");
    assert_match_result(&hello, "w1", 5, 5);
    let world = restored.match_prefix_with_counts("world");
    assert_match_result(&world, "w2", 5, 5);
    assert_eq!(restored.prefix_match_tenant("hello", "w1"), "hello");
    assert_eq!(restored.prefix_match_tenant("world", "w2"), "world");

    let ghost: TenantId = Arc::from("ghost");
    let w1: TenantId = Arc::from("w1");
    let w2: TenantId = Arc::from("w2");
    assert_eq!(restored.tenant_char_size(&ghost), 0);
    assert!(!restored.get_tenant_char_count().contains_key("ghost"));
    assert!(!restored.get_used_size_per_tenant().contains_key("ghost"));
    assert_eq!(restored.tenant_char_size(&w1), clean.tenant_char_size(&w1));
    assert_eq!(restored.tenant_char_size(&w2), clean.tenant_char_size(&w2));
    assert_eq!(restored.total_char_size(), clean.total_char_size());
    assert_eq!(
        restored.get_tenant_char_count(),
        restored.get_used_size_per_tenant(),
    );
}

#[test]
fn string_tree_from_snapshot_skips_empty_edge_subtree_and_its_descendants() {
    let _guard = lock_unpoisoned(&STRING_EPOCH_LOCK);
    let snapshot = TreeSnapshot {
        nodes: vec![
            snap_node("", &[("w1", 1), ("w2", 1)], 3),
            snap_node("pre-", &[("w1", 2)], 2),
            snap_node("", &[("ghost", 3)], 1),
            snap_node("dropped", &[("ghost", 4)], 0),
            snap_node("kept", &[("w1", 5)], 0),
            snap_node("", &[("ghost", 6)], 2),
            snap_node("skip-a", &[("ghost", 7)], 1),
            snap_node("deep", &[("ghost", 8)], 0),
            snap_node("skip-b", &[("ghost", 9)], 0),
            snap_node("after", &[("w2", 10)], 0),
        ],
    };
    let clean_snapshot = TreeSnapshot {
        nodes: vec![
            snap_node("", &[("w1", 1), ("w2", 1)], 2),
            snap_node("pre-", &[("w1", 2)], 1),
            snap_node("kept", &[("w1", 5)], 0),
            snap_node("after", &[("w2", 10)], 0),
        ],
    };

    let restored = Tree::from_snapshot(&snapshot);
    let clean = Tree::from_snapshot(&clean_snapshot);

    let kept = restored.match_prefix_with_counts("pre-kept");
    assert_match_result(&kept, "w1", 8, 8);
    let after = restored.match_prefix_with_counts("after");
    assert_match_result(&after, "w2", 5, 5);

    let dropped_prefix = restored.match_prefix_with_counts("pre-dropped");
    assert_match_result(&dropped_prefix, "w1", 4, 11);
    assert_eq!(
        restored
            .match_prefix_with_counts("skip-a")
            .matched_char_count,
        0
    );
    assert_eq!(
        restored
            .match_prefix_with_counts("skip-adeep")
            .matched_char_count,
        0,
    );
    assert_eq!(
        restored
            .match_prefix_with_counts("skip-b")
            .matched_char_count,
        0
    );

    let ghost: TenantId = Arc::from("ghost");
    let w1: TenantId = Arc::from("w1");
    let w2: TenantId = Arc::from("w2");
    assert_eq!(restored.tenant_char_size(&ghost), 0);
    assert!(!restored.get_tenant_char_count().contains_key("ghost"));
    assert!(!restored.get_used_size_per_tenant().contains_key("ghost"));
    assert_eq!(restored.tenant_char_size(&w1), clean.tenant_char_size(&w1));
    assert_eq!(restored.tenant_char_size(&w2), clean.tenant_char_size(&w2));
    assert_eq!(restored.total_char_size(), clean.total_char_size());
    assert_eq!(
        restored.get_tenant_char_count(),
        restored.get_used_size_per_tenant(),
    );
}

#[test]
fn string_tree_merge_tree_advances_local_lru_epoch_when_remote_is_newer() {
    let _guard = lock_unpoisoned(&STRING_EPOCH_LOCK);
    let local = Tree::new();
    let remote = Tree::new();

    local.insert_text("alpha", "t1");
    local.insert_text("beta!", "t1");
    remote.insert_text("alpha", "t1");

    local.merge_tree(&remote);

    let before = local.total_char_size();
    let one_leaf = 5 + STRING_NODE_WEIGHT;
    assert_eq!(before, 2 * one_leaf);
    local.evict_tenant_by_size(one_leaf);

    let alpha = local.match_prefix_with_counts("alpha");
    let beta = local.match_prefix_with_counts("beta!");
    assert_eq!(alpha.matched_char_count, 5);
    assert_eq!(alpha.tenant.as_ref(), "t1");
    assert_eq!(beta.matched_char_count, 0);
    assert_eq!(local.total_char_size(), one_leaf);
}

#[test]
fn string_tree_merge_tree_preserves_local_lru_epoch_when_remote_is_older() {
    let _guard = lock_unpoisoned(&STRING_EPOCH_LOCK);
    let local = Tree::new();
    let remote = Tree::new();

    remote.insert_text("alpha", "t1");
    local.insert_text("beta!", "t1");
    local.insert_text("alpha", "t1");

    local.merge_tree(&remote);

    let before = local.total_char_size();
    let one_leaf = 5 + STRING_NODE_WEIGHT;
    assert_eq!(before, 2 * one_leaf);
    local.evict_tenant_by_size(one_leaf);

    let alpha = local.match_prefix_with_counts("alpha");
    let beta = local.match_prefix_with_counts("beta!");
    assert_eq!(alpha.matched_char_count, 5);
    assert_eq!(alpha.tenant.as_ref(), "t1");
    assert_eq!(beta.matched_char_count, 0);
    assert_eq!(local.total_char_size(), one_leaf);
}

#[test]
fn string_tree_merge_tree_preserves_remote_lru_epoch_without_stamping_fresh() {
    let _guard = lock_unpoisoned(&STRING_EPOCH_LOCK);
    let local = Tree::new();
    let remote = Tree::new();

    local.insert_text("alpha", "t1");
    remote.insert_text("alpha", "t1");
    local.insert_text("beta!", "t1");

    local.merge_tree(&remote);

    let before = local.total_char_size();
    let one_leaf = 5 + STRING_NODE_WEIGHT;
    assert_eq!(before, 2 * one_leaf);
    local.evict_tenant_by_size(one_leaf);

    let alpha = local.match_prefix_with_counts("alpha");
    let beta = local.match_prefix_with_counts("beta!");
    assert_eq!(alpha.matched_char_count, 0);
    assert_eq!(beta.matched_char_count, 5);
    assert_eq!(beta.tenant.as_ref(), "t1");
    assert_eq!(local.total_char_size(), one_leaf);
}

#[test]
fn string_tree_merge_snapshot_respects_newer_epoch_in_both_directions() {
    let _guard = lock_unpoisoned(&STRING_EPOCH_LOCK);
    let local_older = Tree::new();
    let remote_newer = Tree::new();
    local_older.insert_text("prefix/alpha", "t1");
    local_older.insert_text("prefix/bravo", "t1");
    remote_newer.insert_text("prefix/alpha", "t1");

    local_older.merge_snapshot(&remote_newer.snapshot());
    local_older.evict_tenant_by_size(local_older.total_char_size() - 1);

    assert_eq!(
        local_older
            .match_prefix_with_counts("prefix/alpha")
            .matched_char_count,
        12
    );
    assert_eq!(
        local_older
            .match_prefix_with_counts("prefix/bravo")
            .matched_char_count,
        7
    );

    let remote_older = Tree::new();
    let local_newer = Tree::new();
    remote_older.insert_text("prefix/alpha", "t1");
    local_newer.insert_text("prefix/bravo", "t1");
    local_newer.insert_text("prefix/alpha", "t1");

    local_newer.merge_snapshot(&remote_older.snapshot());
    local_newer.evict_tenant_by_size(local_newer.total_char_size() - 1);

    assert_eq!(
        local_newer
            .match_prefix_with_counts("prefix/alpha")
            .matched_char_count,
        12
    );
    assert_eq!(
        local_newer
            .match_prefix_with_counts("prefix/bravo")
            .matched_char_count,
        7
    );
}

#[test]
fn string_tree_radix_tree_insert_populates_prefix_match_and_tenant_size() {
    let _guard = lock_unpoisoned(&STRING_EPOCH_LOCK);
    let tree = Tree::new();
    let t1 = tenant("tenant-a");

    <Tree as RadixTree>::insert(&tree, "hello world", "tenant-a");

    assert_eq!(
        <Tree as RadixTree>::prefix_match(&tree, "hello world"),
        Some(Arc::clone(&t1))
    );
    assert_eq!(
        <Tree as RadixTree>::prefix_match(&tree, "hello there"),
        Some(Arc::clone(&t1))
    );

    let counts = <Tree as RadixTree>::prefix_match_with_counts(&tree, "hello there");
    assert_match_result(&counts, "tenant-a", 6, 11);
    assert_eq!(
        <Tree as RadixTree>::tenant_size(&tree, &t1),
        11 + STRING_NODE_WEIGHT
    );
}

#[test]
fn string_tree_radix_tree_prefix_match_returns_none_on_zero_char_miss() {
    let _guard = lock_unpoisoned(&STRING_EPOCH_LOCK);
    let tree = Tree::new();
    assert_eq!(<Tree as RadixTree>::prefix_match(&tree, "anything"), None);
    assert_eq!(<Tree as RadixTree>::prefix_match(&tree, ""), None);

    <Tree as RadixTree>::insert(&tree, "alpha", "tenant-a");
    <Tree as RadixTree>::insert(&tree, "beta", "tenant-b");

    assert_eq!(<Tree as RadixTree>::prefix_match(&tree, "zebra"), None);
    assert_eq!(<Tree as RadixTree>::prefix_match(&tree, ""), None);
    assert_eq!(
        <Tree as RadixTree>::prefix_match(&tree, "albatross"),
        Some(tenant("tenant-a"))
    );
    assert_eq!(
        <Tree as RadixTree>::prefix_match(&tree, "bet"),
        Some(tenant("tenant-b"))
    );
}

#[test]
fn string_tree_radix_tree_tenant_size_reports_exact_counts_and_zero_for_unknown() {
    let _guard = lock_unpoisoned(&STRING_EPOCH_LOCK);
    let tree = Tree::new();
    let t1 = tenant("tenant-a");
    let t2 = tenant("tenant-b");
    let unknown = tenant("tenant-unknown");

    assert_eq!(<Tree as RadixTree>::tenant_size(&tree, &unknown), 0);

    <Tree as RadixTree>::insert(&tree, "alpha", "tenant-a");
    assert_eq!(
        <Tree as RadixTree>::tenant_size(&tree, &t1),
        5 + STRING_NODE_WEIGHT
    );

    <Tree as RadixTree>::insert(&tree, "bravo!", "tenant-a");
    <Tree as RadixTree>::insert(&tree, "charlie", "tenant-b");

    let expected_t1 = 5 + 6 + 2 * STRING_NODE_WEIGHT;
    let expected_t2 = 7 + STRING_NODE_WEIGHT;
    assert_eq!(<Tree as RadixTree>::tenant_size(&tree, &t1), expected_t1);
    assert_eq!(<Tree as RadixTree>::tenant_size(&tree, &t2), expected_t2);
    assert_eq!(<Tree as RadixTree>::tenant_size(&tree, &unknown), 0);
    assert_eq!(tree.tenant_char_size(&t1), expected_t1);
    assert_eq!(tree.tenant_char_size(&t2), expected_t2);
    assert_eq!(tree.total_char_size(), expected_t1 + expected_t2);

    <Tree as RadixTree>::evict(&tree, &t1, 6 + STRING_NODE_WEIGHT);
    assert_eq!(
        <Tree as RadixTree>::tenant_size(&tree, &t1),
        6 + STRING_NODE_WEIGHT
    );
    assert_eq!(<Tree as RadixTree>::tenant_size(&tree, &t2), expected_t2);
    assert!(tree.prefix_match_tenant("alpha", "tenant-a").is_empty());
    assert_eq!(tree.prefix_match_tenant("bravo!", "tenant-a"), "bravo!");
    assert_eq!(
        <Tree as RadixTree>::prefix_match(&tree, "bravo!"),
        Some(Arc::clone(&t1))
    );
}

#[test]
fn string_tree_radix_tree_reset_clears_all_entries_and_tenant_sizes() {
    let _guard = lock_unpoisoned(&STRING_EPOCH_LOCK);
    let tree = Tree::new();
    let t1 = tenant("tenant-a");
    let t2 = tenant("tenant-b");

    <Tree as RadixTree>::insert(&tree, "alpha", "tenant-a");
    <Tree as RadixTree>::insert(&tree, "beta", "tenant-b");
    assert_eq!(
        <Tree as RadixTree>::tenant_size(&tree, &t1),
        5 + STRING_NODE_WEIGHT
    );
    assert_eq!(
        <Tree as RadixTree>::tenant_size(&tree, &t2),
        4 + STRING_NODE_WEIGHT
    );

    <Tree as RadixTree>::reset(&tree);

    assert!(tree.iter_entries().next().is_none());
    assert!(tree.get_tenant_char_count().is_empty());
    assert_eq!(<Tree as RadixTree>::prefix_match(&tree, "alpha"), None);
    assert_eq!(<Tree as RadixTree>::prefix_match(&tree, "beta"), None);
    assert_eq!(<Tree as RadixTree>::tenant_size(&tree, &t1), 0);
    assert_eq!(<Tree as RadixTree>::tenant_size(&tree, &t2), 0);
    assert_eq!(tree.total_char_size(), 0);

    <Tree as RadixTree>::insert(&tree, "gamma", "tenant-a");
    assert_eq!(
        <Tree as RadixTree>::prefix_match(&tree, "gamma"),
        Some(Arc::clone(&t1))
    );
    assert_eq!(
        <Tree as RadixTree>::tenant_size(&tree, &t1),
        5 + STRING_NODE_WEIGHT
    );
}

#[test]
fn string_tree_match_prefix_with_counts_samples_every_eighth_epoch() {
    let _guard = lock_unpoisoned(&STRING_EPOCH_LOCK);
    let tree = Tree::new();
    tree.insert_text("stamp-rate-probe", "rate-tenant");
    let ts_of = || {
        tree.iter_entries()
            .find(|(path, _)| path == "stamp-rate-probe")
            .and_then(|(_, tenants)| {
                tenants
                    .into_iter()
                    .find(|(t, _)| t.as_ref() == "rate-tenant")
            })
            .expect("rate-tenant entry")
            .1
    };
    let init_ts = ts_of();
    let mut prev = init_ts;
    for step in 0..(8 * STRING_MATCH_SAMPLE_PERIOD) {
        let drawn = init_ts + 1 + step as u64;
        let _ = tree.match_prefix_with_counts("stamp-rate-probe");
        let now = ts_of();
        if drawn & 0x7 == 0 {
            assert_eq!(
                now, drawn,
                "sampled touch did not store drawn multiple-of-8 epoch {drawn}"
            );
            prev = now;
        } else {
            assert_eq!(now, prev, "unsampled touch modified stamp on epoch {drawn}");
        }
    }

    // A sampled lookup must also lower a far-future imported timestamp.
    let snapshot = TreeSnapshot {
        nodes: vec![
            snap_node("", &[("t1", 1)], 2),
            snap_node("alpha", &[("t1", u64::MAX)], 0),
            snap_node("bravo", &[("t1", u64::MAX - 1)], 0),
        ],
    };
    let restored = Tree::from_snapshot(&snapshot);
    let alpha_ts = || restored.snapshot().nodes[1].tenants[0].1;
    let imported = alpha_ts();
    for _ in 0..STRING_MATCH_SAMPLE_PERIOD {
        let _ = restored.match_prefix_with_counts("alpha");
    }
    let stamp = alpha_ts();
    assert!(
        stamp != imported && stamp < u64::MAX - 1,
        "sampled lookup left the imported stamp {imported} at {stamp}"
    );
}

#[test]
fn string_tree_from_snapshot_lookups_update_lru_order_past_imported_and_max_epochs() {
    let _guard = lock_unpoisoned(&STRING_EPOCH_LOCK);
    let probe = Tree::new();
    probe.insert_text("probe", "t1");
    let cur = probe
        .iter_entries()
        .find(|(p, _)| p == "probe")
        .expect("probe")
        .1[0]
        .1;

    for (a_epoch, b_epoch) in [(cur + 100, cur + 99), (u64::MAX, u64::MAX - 1)] {
        let snapshot = TreeSnapshot {
            nodes: vec![
                snap_node("", &[("t1", 1)], 2),
                snap_node("alpha", &[("t1", a_epoch)], 0),
                snap_node("bravo", &[("t1", b_epoch)], 0),
            ],
        };
        let tree = Tree::from_snapshot(&snapshot);
        assert_eq!(tree.prefix_match_tenant("alpha", "t1"), "alpha");
        assert_eq!(tree.prefix_match_tenant("bravo", "t1"), "bravo");

        let one_leaf = 5 + STRING_NODE_WEIGHT;
        assert_eq!(tree.total_char_size(), 2 * one_leaf);
        tree.evict_tenant_by_size(one_leaf);

        assert_eq!(tree.prefix_match_tenant("alpha", "t1"), "");
        assert_eq!(tree.prefix_match_tenant("bravo", "t1"), "bravo");
    }
}

#[test]
fn string_tree_merge_snapshot_with_extreme_root_epoch_preserves_ordinary_lru() {
    let _guard = lock_unpoisoned(&STRING_EPOCH_LOCK);
    let local_snap = TreeSnapshot {
        nodes: vec![
            snap_node("", &[("t1", 1)], 2),
            snap_node("alpha", &[("t1", 10)], 0),
            snap_node("bravo", &[("t1", 11)], 0),
        ],
    };
    let tree = Tree::from_snapshot(&local_snap);

    let remote_snap = TreeSnapshot {
        nodes: vec![
            snap_node("", &[("t1", u64::MAX)], 1),
            snap_node("alpha", &[("t1", 1)], 0),
        ],
    };
    tree.merge_snapshot(&remote_snap);

    let one_leaf = 5 + STRING_NODE_WEIGHT;
    assert_eq!(tree.total_char_size(), 2 * one_leaf);
    tree.evict_tenant_by_size(one_leaf);

    assert_eq!(tree.prefix_match_tenant("alpha", "t1"), "");
    assert_eq!(tree.prefix_match_tenant("bravo", "t1"), "bravo");
}

#[test]
fn string_tree_merge_snapshot_compares_epochs_ahead_of_the_clock_by_timestamp() {
    let _guard = lock_unpoisoned(&STRING_EPOCH_LOCK);
    let one_leaf = 1 + STRING_NODE_WEIGHT;
    let ahead = 1 << 40;

    let local_snap = TreeSnapshot {
        nodes: vec![
            snap_node("", &[("t1", 1)], 2),
            snap_node("a", &[("t1", ahead)], 0),
            snap_node("b", &[("t1", ahead - 1)], 0),
        ],
    };
    let tree = Tree::from_snapshot(&local_snap);
    let older_remote = TreeSnapshot {
        nodes: vec![
            snap_node("", &[("t1", 1)], 1),
            snap_node("b", &[("t1", ahead - 2)], 0),
        ],
    };
    tree.merge_snapshot(&older_remote);
    assert_eq!(tree.snapshot(), local_snap);
    tree.evict_tenant_by_size(one_leaf);
    assert_eq!(tree.prefix_match_tenant("a", "t1"), "a");
    assert_eq!(tree.prefix_match_tenant("b", "t1"), "");

    let promote_local = Tree::from_snapshot(&TreeSnapshot {
        nodes: vec![
            snap_node("", &[("t1", 1)], 2),
            snap_node("a", &[("t1", ahead - 1)], 0),
            snap_node("b", &[("t1", ahead - 2)], 0),
        ],
    });
    promote_local.merge_snapshot(&TreeSnapshot {
        nodes: vec![
            snap_node("", &[("t1", 1)], 1),
            snap_node("b", &[("t1", ahead)], 0),
        ],
    });
    promote_local.evict_tenant_by_size(one_leaf);
    assert_eq!(promote_local.prefix_match_tenant("a", "t1"), "");
    assert_eq!(promote_local.prefix_match_tenant("b", "t1"), "b");
}

/// The epoch that the next touch draws; asking draws the one before it.
fn string_clock() -> u64 {
    let probe = Tree::new();
    probe.insert_text("probe", "t1");
    probe.snapshot().nodes[1].tenants[0].1 + 1
}

/// The epoch that the next touch draws after a restore whose newest epoch is `newest`: the clock
/// moves in steps of 8 until it is past it.
fn clock_past(newest: u64, mut clock: u64) -> u64 {
    while clock <= newest {
        clock += 8;
    }
    clock
}

#[test]
fn string_tree_restore_moves_the_clock_just_past_the_epochs_it_keeps() {
    let _guard = lock_unpoisoned(&STRING_EPOCH_LOCK);
    let before = string_clock();
    let (near, far) = (before + 1_003, before + 1_000_000);
    let restored = Tree::from_snapshot(&TreeSnapshot {
        nodes: vec![
            snap_node("", &[("t1", u64::MAX)], 5),
            snap_node("0", &[("t1", near)], 0),
            snap_node("alpha", &[("t1", 3)], 1),
            snap_node("-leaf", &[("t1", far)], 0),
            snap_node("ap", &[("t1", 4)], 0),
            snap_node("b", &[("t1", far - 8), ("t1", 5)], 0),
            snap_node("c", &[("t1", u64::MAX)], 0),
        ],
    });
    let kept = [("", 0), ("0", near), ("ap", 4), ("b", 5), ("c", 0)];
    let kept = kept.map(|(path, epoch)| (path.to_string(), vec![(tenant("t1"), epoch)]));
    assert_eq!(restored.iter_entries().collect::<Vec<_>>(), kept);
    assert_eq!(string_clock() - 1, clock_past(near, before));

    for ahead in 0..=16 {
        let before = string_clock();
        let restored = Tree::from_snapshot(&TreeSnapshot {
            nodes: vec![
                snap_node("", &[("t1", 1)], 2),
                snap_node("alpha", &[("t1", 3)], 0),
                snap_node("bravo", &[("t1", before + ahead)], 0),
            ],
        });
        assert_eq!(restored.prefix_match_tenant("alpha", "t1"), "alpha");
        let hit = &restored.snapshot().nodes[1];
        let expected = clock_past(before + ahead, before);
        assert_eq!((hit.edge.as_str(), hit.tenants[0].1), ("alpha", expected));
    }
}

#[test]
fn string_tree_restore_ignores_each_replaced_or_corrupt_epoch_alone() {
    let _guard = lock_unpoisoned(&STRING_EPOCH_LOCK);
    let far = string_clock() + (1 << 40);
    // One snapshot a case: any replaced entry makes the restore read the maximum again, which would
    // hide a fault in the other cases.
    let cases = [
        (
            "listed twice",
            vec![snap_node("a", &[("t1", far), ("t1", 0)], 0)],
        ),
        (
            "replaced subtree",
            vec![
                snap_node("ab", &[("t1", far)], 0),
                snap_node("ac", &[("t1", 0)], 0),
            ],
        ),
        ("corrupt", vec![snap_node("a", &[("t1", u64::MAX)], 0)]),
    ];
    for (case, leaves) in cases {
        // The epoch that stays comes first, so a restore that drops it with the other one shows. It
        // is whole periods ahead, so one that stops at it shows too.
        let before = string_clock();
        let near = before + 104;
        let mut nodes = vec![
            snap_node("", &[("t1", 0)], leaves.len() as u32 + 1),
            snap_node("0-near", &[("t1", near)], 0),
        ];
        nodes.extend(leaves);
        let restored = Tree::from_snapshot(&TreeSnapshot { nodes });
        assert_eq!(string_clock() - 1, clock_past(near, before), "{case}");
        assert_eq!(restored.snapshot().nodes[2].tenants[0].1, 0, "{case}");
    }
}

/// Restores a snapshot of a bare root whose epoch is `newest`.
fn restore_root(tree: &Tree, newest: u64) {
    tree.merge_snapshot(&TreeSnapshot {
        nodes: vec![snap_node("", &[("t1", newest)], 0)],
    });
}

#[test]
fn string_tree_matches_refresh_a_leaf_with_a_restore_of_another_thread_before_each() {
    let _guard = lock_unpoisoned(&STRING_EPOCH_LOCK);
    // A clock that steps to just past each restored epoch skips every match for 7 residues of 8.
    for residue in 0..8 {
        let tree = Tree::new();
        tree.insert_text("a-hot", "t1");
        tree.insert_text("b-cold", "t1");
        let first = (string_clock() / 8 + 1) * 8 + residue;
        let (restore, orders) = mpsc::channel();
        let (restored, restores) = mpsc::channel();
        thread::scope(|scope| {
            let tree = &tree;
            scope.spawn(move || {
                for newest in orders {
                    restore_root(tree, newest);
                    restored.send(()).expect("matcher is gone");
                }
            });
            for round in 0..8 {
                restore.send(first + round * 24).expect("restorer is gone");
                restores.recv().expect("no restore");
                assert_eq!(tree.match_prefix_with_counts("a-hot").matched_char_count, 5);
            }
            drop(restore);
        });
        assert!(
            string_clock() > first + 7 * 24,
            "the restores moved no clock"
        );
        tree.evict_tenant_by_size(tree.total_char_size() - 1);
        let hot = tree.prefix_match_tenant("a-hot", "t1");
        assert_eq!(hot, "a-hot", "{residue}");
        assert_eq!(tree.prefix_match_tenant("b-cold", "t1"), "", "{residue}");
    }
}

#[test]
fn string_tree_restores_racing_matches_keep_the_sample() {
    const RESTORES: u64 = 400;
    let _guard = lock_unpoisoned(&STRING_EPOCH_LOCK);
    // Shifts add up, so one round in 8 could hide them.
    for round in 0..8 {
        let start = string_clock();
        let matched = AtomicUsize::new(0);
        let (one, two) = (mpsc::sync_channel(0), mpsc::sync_channel(0));
        thread::scope(|scope| {
            let restorer = Arc::new(scope.spawn(move || {
                let tree = Tree::new();
                for nth in 1..=RESTORES {
                    restore_root(&tree, start + nth * 1_000_003);
                    if nth % 100 == 1 {
                        // The second report of each matcher is of a draw made during this stop.
                        for drew in [&one.1, &two.1, &one.1, &two.1] {
                            drew.recv().expect("matcher is gone");
                        }
                    }
                }
            }));
            for drew in [one.0, two.0] {
                let (restorer, matched) = (Arc::clone(&restorer), &matched);
                scope.spawn(move || {
                    let empty = Tree::new();
                    while !restorer.is_finished() {
                        empty.match_prefix_with_counts("each match draws one epoch");
                        matched.fetch_add(1, Ordering::Relaxed);
                        let _ = drew.try_send(());
                    }
                });
            }
        });
        let (moved, matched) = (string_clock() - 1 - start, matched.into_inner() as u64);
        assert!(moved > RESTORES * 1_000_003, "{round}: moved by {moved}");
        assert_eq!(moved % 8, matched % 8, "{round}: the sample shifted");
    }
}

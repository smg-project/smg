use std::{
    sync::{atomic::AtomicBool, mpsc, Barrier},
    thread,
    time::{Duration, Instant},
};

use rand::{
    distr::{Alphanumeric, SampleString},
    rng as thread_rng, RngExt,
};
use tracing_test::traced_test;

use super::*;

/// Helper to convert tenant_char_count to HashMap<String, usize> for comparison
fn get_maintained_counts(tree: &Tree) -> HashMap<String, usize> {
    tree.tenant_char_count
        .iter()
        .map(|entry| (entry.key().to_string(), *entry.value()))
        .collect()
}

#[test]
fn test_matched_tenants_all_holders_of_deepest_node() {
    let tree = Tree::new();
    tree.insert_text("hello world", "tenant1");
    tree.insert_text("hello world", "tenant2");
    // tenant3 holds only a shallower prefix.
    tree.insert_text("hello", "tenant3");

    let result = tree.match_prefix_with_counts("hello world");
    assert_eq!(result.matched_char_count, 11);
    let mut tenants: Vec<&str> = result.matched_tenants.iter().map(AsRef::as_ref).collect();
    tenants.sort_unstable();
    assert_eq!(tenants, ["tenant1", "tenant2"]);
}

#[test]
fn test_matched_tenants_empty_on_no_match() {
    let tree = Tree::new();
    tree.insert_text("hello", "tenant1");

    let result = tree.match_prefix_with_counts("zzz");
    assert_eq!(result.matched_char_count, 0);
    assert!(result.matched_tenants.is_empty());
}

#[test]
fn test_matched_tenants_capped() {
    let tree = Tree::new();
    for i in 0..(MATCHED_TENANTS_CAP + 4) {
        tree.insert_text("hello world", &format!("tenant{i}"));
    }

    let result = tree.match_prefix_with_counts("hello world");
    assert_eq!(result.matched_char_count, 11);
    assert_eq!(result.matched_tenants.len(), MATCHED_TENANTS_CAP);
}

#[test]
fn test_match_and_insert_with_populates_matched_tenants() {
    let tree = Tree::new();
    tree.insert_text("hello world", "tenant1");
    tree.insert_text("hello world", "tenant2");

    let result = tree.match_and_insert_with("hello world", |result| {
        let mut tenants: Vec<&str> = result.matched_tenants.iter().map(AsRef::as_ref).collect();
        tenants.sort_unstable();
        assert_eq!(tenants, ["tenant1", "tenant2"]);
        Some("tenant3")
    });
    assert_eq!(result.matched_char_count, 11);

    let result = tree.match_prefix_with_counts("hello world");
    assert!(result
        .matched_tenants
        .iter()
        .any(|tenant| tenant.as_ref() == "tenant3"));
}

#[test]
fn test_tenant_char_count() {
    let tree = Tree::new();

    tree.insert_text("apple", "tenant1");
    tree.insert_text("apricot", "tenant1");
    tree.insert_text("banana", "tenant1");
    tree.insert_text("amplify", "tenant2");
    tree.insert_text("application", "tenant2");

    let computed_sizes = tree.get_used_size_per_tenant();
    let maintained_counts = get_maintained_counts(&tree);

    println!("Phase 1 - Maintained vs Computed counts:");
    println!("Maintained: {maintained_counts:?}\nComputed: {computed_sizes:?}");
    assert_eq!(
        maintained_counts, computed_sizes,
        "Phase 1: Initial insertions"
    );

    tree.insert_text("apartment", "tenant1");
    tree.insert_text("appetite", "tenant2");
    tree.insert_text("ball", "tenant1");
    tree.insert_text("box", "tenant2");

    let computed_sizes = tree.get_used_size_per_tenant();
    let maintained_counts = get_maintained_counts(&tree);

    println!("Phase 2 - Maintained vs Computed counts:");
    println!("Maintained: {maintained_counts:?}\nComputed: {computed_sizes:?}");
    assert_eq!(
        maintained_counts, computed_sizes,
        "Phase 2: Additional insertions"
    );

    tree.insert_text("zebra", "tenant1");
    tree.insert_text("zebra", "tenant2");
    tree.insert_text("zero", "tenant1");
    tree.insert_text("zero", "tenant2");

    let computed_sizes = tree.get_used_size_per_tenant();
    let maintained_counts = get_maintained_counts(&tree);

    println!("Phase 3 - Maintained vs Computed counts:");
    println!("Maintained: {maintained_counts:?}\nComputed: {computed_sizes:?}");
    assert_eq!(
        maintained_counts, computed_sizes,
        "Phase 3: Overlapping insertions"
    );

    tree.evict_tenant_by_size(10);

    let computed_sizes = tree.get_used_size_per_tenant();
    let maintained_counts = get_maintained_counts(&tree);

    println!("Phase 4 - Maintained vs Computed counts:");
    println!("Maintained: {maintained_counts:?}\nComputed: {computed_sizes:?}");
    assert_eq!(maintained_counts, computed_sizes, "Phase 4: After eviction");
}

fn random_string(len: usize) -> String {
    Alphanumeric.sample_string(&mut thread_rng(), len)
}

#[test]
fn test_cold_start() {
    let tree = Tree::new();

    let (matched_text, tenant) = tree.prefix_match_legacy("hello");

    assert_eq!(matched_text, "");
    assert_eq!(tenant, "empty");
}

#[test]
fn test_exact_match_seq() {
    let tree = Tree::new();
    tree.insert_text("hello", "tenant1");
    tree.pretty_print();
    tree.insert_text("apple", "tenant2");
    tree.pretty_print();
    tree.insert_text("banana", "tenant3");
    tree.pretty_print();

    let (matched_text, tenant) = tree.prefix_match_legacy("hello");
    assert_eq!(matched_text, "hello");
    assert_eq!(tenant, "tenant1");

    let (matched_text, tenant) = tree.prefix_match_legacy("apple");
    assert_eq!(matched_text, "apple");
    assert_eq!(tenant, "tenant2");

    let (matched_text, tenant) = tree.prefix_match_legacy("banana");
    assert_eq!(matched_text, "banana");
    assert_eq!(tenant, "tenant3");
}

#[test]
fn test_exact_match_concurrent() {
    let tree = Arc::new(Tree::new());

    // spawn 3 threads for insert
    let tree_clone = Arc::clone(&tree);

    let texts = ["hello", "apple", "banana"];
    let tenants = ["tenant1", "tenant2", "tenant3"];

    let mut handles = vec![];

    for i in 0..3 {
        let tree_clone = Arc::clone(&tree_clone);
        let text = texts[i];
        let tenant = tenants[i];

        let handle = thread::spawn(move || {
            tree_clone.insert_text(text, tenant);
        });

        handles.push(handle);
    }

    // wait
    for handle in handles {
        handle.join().unwrap();
    }

    // spawn 3 threads for match
    let mut handles = vec![];

    let tree_clone = Arc::clone(&tree);

    for i in 0..3 {
        let tree_clone = Arc::clone(&tree_clone);
        let text = texts[i];
        let tenant = tenants[i];

        let handle = thread::spawn(move || {
            let (matched_text, matched_tenant) = tree_clone.prefix_match_legacy(text);
            assert_eq!(matched_text, text);
            assert_eq!(matched_tenant, tenant);
        });

        handles.push(handle);
    }

    // wait
    for handle in handles {
        handle.join().unwrap();
    }
}

#[test]
fn test_partial_match_concurrent() {
    let tree = Arc::new(Tree::new());

    // spawn 3 threads for insert
    let tree_clone = Arc::clone(&tree);

    static TEXTS: [&str; 3] = ["apple", "apabc", "acbdeds"];

    let mut handles = vec![];

    for text in &TEXTS {
        let tree_clone = Arc::clone(&tree_clone);
        let tenant = "tenant0";

        let handle = thread::spawn(move || {
            tree_clone.insert_text(text, tenant);
        });

        handles.push(handle);
    }

    // wait
    for handle in handles {
        handle.join().unwrap();
    }

    // spawn 3 threads for match
    let mut handles = vec![];

    let tree_clone = Arc::clone(&tree);

    for text in &TEXTS {
        let tree_clone = Arc::clone(&tree_clone);
        let tenant = "tenant0";

        let handle = thread::spawn(move || {
            let (matched_text, matched_tenant) = tree_clone.prefix_match_legacy(text);
            assert_eq!(matched_text, *text);
            assert_eq!(matched_tenant, tenant);
        });

        handles.push(handle);
    }

    // wait
    for handle in handles {
        handle.join().unwrap();
    }
}

/// Four lyric prefixes, each continued by two suffixes: eight texts over
/// four tenants, the fixture of the two concurrent insert-and-match tests.
static LYRIC_PREFIXES: [&str; 4] = [
    "Clock strikes midnight, I'm still wide awake",
    "Got dreams bigger than these city lights",
    "Time waits for no one, gotta make my move",
    "Started from the bottom, that's no metaphor",
];
static LYRIC_SUFFIXES: [&str; 2] = [
    "Got too much to prove, ain't got time to lose",
    "History in the making, yeah, you can't erase this",
];

/// Inserts the eight lyric texts from one thread each (tenant `i` for
/// prefix `i`) and returns the handles: the caller joins them, or mixes
/// its own readers in first.
fn spawn_lyric_inserts(tree: &Arc<Tree>) -> Vec<thread::JoinHandle<()>> {
    let mut handles = vec![];
    for (i, prefix) in LYRIC_PREFIXES.iter().enumerate() {
        for suffix in &LYRIC_SUFFIXES {
            let tree_clone = Arc::clone(tree);
            let text = format!("{prefix} {suffix}");
            let tenant = format!("tenant{i}");
            handles.push(thread::spawn(move || {
                tree_clone.insert_text(&text, &tenant);
            }));
        }
    }
    handles
}

#[test]
fn test_group_prefix_insert_match_concurrent() {
    let tree = Arc::new(Tree::new());

    // wait
    for handle in spawn_lyric_inserts(&tree) {
        handle.join().unwrap();
    }

    tree.pretty_print();

    // check matching using multi threads
    let mut handles = vec![];

    for (i, prefix) in LYRIC_PREFIXES.iter().enumerate() {
        let tree_clone = Arc::clone(&tree);

        let handle = thread::spawn(move || {
            let (matched_text, matched_tenant) = tree_clone.prefix_match_legacy(prefix);
            let tenant = format!("tenant{i}");
            assert_eq!(matched_text, *prefix);
            assert_eq!(matched_tenant, tenant);
        });

        handles.push(handle);
    }

    // wait
    for handle in handles {
        handle.join().unwrap();
    }
}

#[test]
fn test_mixed_concurrent_insert_match() {
    // ensure it does not deadlock instead of doing correctness check

    let tree = Arc::new(Tree::new());
    let mut handles = spawn_lyric_inserts(&tree);

    // check matching using multi threads
    for prefix in &LYRIC_PREFIXES {
        let tree_clone = Arc::clone(&tree);

        let handle = thread::spawn(move || {
            let (_matched_text, _matched_tenant) = tree_clone.prefix_match_legacy(prefix);
        });

        handles.push(handle);
    }

    // wait
    for handle in handles {
        handle.join().unwrap();
    }
}

#[test]
fn test_utf8_split_seq() {
    // The string should be indexed and split by a utf-8 value basis instead of byte basis
    // use .chars() to get the iterator of the utf-8 value
    let tree = Arc::new(Tree::new());

    static TEST_PAIRS: [(&str, &str); 3] = [
        ("你好嗎", "tenant1"),
        ("你好喔", "tenant2"),
        ("你心情好嗎", "tenant3"),
    ];

    // Insert sequentially
    for (text, tenant) in &TEST_PAIRS {
        tree.insert_text(text, tenant);
    }

    tree.pretty_print();

    for (text, tenant) in &TEST_PAIRS {
        let (matched_text, matched_tenant) = tree.prefix_match_legacy(text);
        assert_eq!(matched_text, *text);
        assert_eq!(matched_tenant, *tenant);
    }
}

#[test]
fn test_utf8_split_concurrent() {
    let tree = Arc::new(Tree::new());

    static TEST_PAIRS: [(&str, &str); 3] = [
        ("你好嗎", "tenant1"),
        ("你好喔", "tenant2"),
        ("你心情好嗎", "tenant3"),
    ];

    // Create multiple threads for insertion
    let mut handles = vec![];

    for (text, tenant) in &TEST_PAIRS {
        let tree_clone = Arc::clone(&tree);

        let handle = thread::spawn(move || {
            tree_clone.insert_text(text, tenant);
        });

        handles.push(handle);
    }

    // Wait for all insertions to complete
    for handle in handles {
        handle.join().unwrap();
    }

    tree.pretty_print();

    // Create multiple threads for matching
    let mut handles = vec![];

    for (text, tenant) in &TEST_PAIRS {
        let tree_clone = Arc::clone(&tree);

        let handle = thread::spawn(move || {
            let (matched_text, matched_tenant) = tree_clone.prefix_match_legacy(text);
            assert_eq!(matched_text, *text);
            assert_eq!(matched_tenant, *tenant);
        });

        handles.push(handle);
    }

    // Wait for all matches to complete
    for handle in handles {
        handle.join().unwrap();
    }
}

#[test]
fn test_simple_eviction() {
    let tree = Tree::new();
    // Room for one node of five chars.
    let max_size = 5 + NODE_WEIGHT;

    // Insert strings for both tenants
    tree.insert_text("hello", "tenant1"); // size 5

    tree.insert_text("hello", "tenant2"); // size 5
    thread::sleep(Duration::from_millis(10));
    tree.insert_text("world", "tenant2"); // size 5, total for tenant2 = 10

    tree.pretty_print();

    let sizes_before = tree.get_used_size_per_tenant();
    assert_eq!(sizes_before.get("tenant1").unwrap(), &(5 + NODE_WEIGHT)); // "hello" = 5
    assert_eq!(
        sizes_before.get("tenant2").unwrap(),
        &(10 + 2 * NODE_WEIGHT) // "hello" + "world" = 10, a node each
    );

    // Evict: the tree-wide total (15 chars on three nodes) exceeds max_size,
    // so LRU leaves go first - tenant1's "hello" (oldest), then tenant2's "hello"
    tree.evict_tenant_by_size(max_size);

    tree.pretty_print();

    let sizes_after = tree.get_used_size_per_tenant();
    assert_eq!(*sizes_after.get("tenant1").unwrap_or(&0), 0); // Oldest, evicted
    assert_eq!(sizes_after.get("tenant2").unwrap(), &(5 + NODE_WEIGHT)); // Only "world" remains

    let (matched, tenant) = tree.prefix_match_legacy("world");
    assert_eq!(matched, "world");
    assert_eq!(tenant, "tenant2");
}

#[test]
fn test_advanced_eviction() {
    let tree = Tree::new();

    // Tree-wide budget
    let max_size: usize = 100;

    // Define prefixes
    let prefixes = ["aqwefcisdf", "iajsdfkmade", "kjnzxcvewqe", "iejksduqasd"];

    // Insert strings with shared prefixes
    for _i in 0..100 {
        for (j, prefix) in prefixes.iter().enumerate() {
            let random_suffix = random_string(10);
            let text = format!("{prefix}{random_suffix}");
            let tenant = format!("tenant{}", j + 1);
            tree.insert_text(&text, &tenant);
        }
    }

    // Perform eviction
    tree.evict_tenant_by_size(max_size);

    // Check sizes after eviction: the tree-wide total obeys the budget
    let sizes_after = tree.get_used_size_per_tenant();
    let total_after: usize = sizes_after.values().sum();
    assert!(
        total_after <= max_size,
        "Tree total exceeds budget. Total: {total_after}, Limit: {max_size}"
    );
}

#[test]
fn test_concurrent_operations_with_eviction() {
    // Ensure eviction works fine with concurrent insert and match operations for a given period

    let tree = Arc::new(Tree::new());
    let mut handles = vec![];
    let test_duration = Duration::from_secs(10);
    let start_time = Instant::now();
    let max_size = 100; // Tree-wide budget

    // Spawn eviction thread
    {
        let tree = Arc::clone(&tree);
        let handle = thread::spawn(move || {
            while start_time.elapsed() < test_duration {
                // Run eviction
                tree.evict_tenant_by_size(max_size);

                // Sleep for 5 seconds
                thread::sleep(Duration::from_secs(5));
            }
        });
        handles.push(handle);
    }

    // Spawn 4 worker threads
    for thread_id in 0..4 {
        let tree = Arc::clone(&tree);
        let handle = thread::spawn(move || {
            let mut rng = rand::rng();
            let tenant = format!("tenant{}", thread_id + 1);
            let prefix = format!("prefix{thread_id}");

            while start_time.elapsed() < test_duration {
                // Random decision: match or insert (70% match, 30% insert)
                if rng.random_bool(0.7) {
                    // Perform match operation
                    let random_len = rng.random_range(3..10);
                    let search_str = format!("{prefix}{}", random_string(random_len));
                    let (_matched, _) = tree.prefix_match_legacy(&search_str);
                } else {
                    // Perform insert operation
                    let random_len = rng.random_range(5..15);
                    let insert_str = format!("{prefix}{}", random_string(random_len));
                    tree.insert_text(&insert_str, &tenant);
                    // println!("Thread {} inserted: {}", thread_id, insert_str);
                }

                // Small random sleep to vary timing
                thread::sleep(Duration::from_millis(rng.random_range(10..100)));
            }
        });
        handles.push(handle);
    }

    // Wait for all threads to complete
    for handle in handles {
        handle.join().unwrap();
    }

    // final eviction
    tree.evict_tenant_by_size(max_size);

    // Final size check: the tree-wide total obeys the budget
    let final_sizes = tree.get_used_size_per_tenant();
    println!("Final sizes after test completion: {final_sizes:?}");

    let final_total: usize = final_sizes.values().sum();
    assert!(
        final_total <= max_size,
        "Tree total exceeds budget. Final total: {final_total}, Limit: {max_size}"
    );
}

#[test]
fn test_leaf_of() {
    let tree = Tree::new();

    // Helper to convert leaves to strings for easier assertion
    let leaves_as_strings =
        |leaves: &[TenantId]| -> Vec<String> { leaves.iter().map(|t| t.to_string()).collect() };

    // Single node
    tree.insert_text("hello", "tenant1");
    let leaves = Tree::leaf_of(&tree.root.children.get(&'h').unwrap());
    assert_eq!(leaves_as_strings(&leaves), vec!["tenant1"]);

    // Node with multiple tenants
    tree.insert_text("hello", "tenant2");
    let leaves = Tree::leaf_of(&tree.root.children.get(&'h').unwrap());
    let leaves_str = leaves_as_strings(&leaves);
    assert_eq!(leaves_str.len(), 2);
    assert!(leaves_str.contains(&"tenant1".to_string()));
    assert!(leaves_str.contains(&"tenant2".to_string()));

    // Non-leaf node
    tree.insert_text("hi", "tenant1");
    let leaves = Tree::leaf_of(&tree.root.children.get(&'h').unwrap());
    assert!(leaves.is_empty());
}

#[test]
fn test_get_used_size_per_tenant() {
    let tree = Tree::new();

    // Single tenant
    tree.insert_text("hello", "tenant1");
    tree.insert_text("world", "tenant1");
    let sizes = tree.get_used_size_per_tenant();

    tree.pretty_print();
    println!("{sizes:?}");
    assert_eq!(sizes.get("tenant1").unwrap(), &(10 + 2 * NODE_WEIGHT)); // "hello" + "world"

    // Multiple tenants sharing nodes
    tree.insert_text("hello", "tenant2");
    tree.insert_text("help", "tenant2");
    let sizes = tree.get_used_size_per_tenant();

    tree.pretty_print();
    println!("{sizes:?}");
    // "help" split "hello": both tenants stand on "hel" and "lo".
    assert_eq!(sizes.get("tenant1").unwrap(), &(10 + 3 * NODE_WEIGHT));
    assert_eq!(sizes.get("tenant2").unwrap(), &(6 + 3 * NODE_WEIGHT)); // "hello" + "p"

    // UTF-8 characters
    tree.insert_text("你好", "tenant3");
    let sizes = tree.get_used_size_per_tenant();
    tree.pretty_print();
    println!("{sizes:?}");
    assert_eq!(sizes.get("tenant3").unwrap(), &(2 + NODE_WEIGHT)); // 2 Chinese characters

    tree.pretty_print();
}

#[test]
fn test_prefix_match_tenant() {
    let tree = Tree::new();

    // Insert overlapping prefixes for different tenants
    tree.insert_text("hello", "tenant1"); // tenant1: hello
    tree.insert_text("hello", "tenant2"); // tenant2: hello
    tree.insert_text("hello world", "tenant2"); // tenant2: hello -> world
    tree.insert_text("help", "tenant1"); // tenant1: hel -> p
    tree.insert_text("helicopter", "tenant2"); // tenant2: hel -> icopter

    assert_eq!(tree.prefix_match_tenant("hello", "tenant1"), "hello"); // Full match for tenant1
    assert_eq!(tree.prefix_match_tenant("help", "tenant1"), "help"); // Exclusive to tenant1
    assert_eq!(tree.prefix_match_tenant("hel", "tenant1"), "hel"); // Shared prefix
    assert_eq!(tree.prefix_match_tenant("hello world", "tenant1"), "hello"); // Should stop at tenant1's boundary
    assert_eq!(tree.prefix_match_tenant("helicopter", "tenant1"), "hel"); // Should stop at tenant1's boundary

    assert_eq!(tree.prefix_match_tenant("hello", "tenant2"), "hello"); // Full match for tenant2
    assert_eq!(
        tree.prefix_match_tenant("hello world", "tenant2"),
        "hello world"
    ); // Exclusive to tenant2
    assert_eq!(
        tree.prefix_match_tenant("helicopter", "tenant2"),
        "helicopter"
    ); // Exclusive to tenant2
    assert_eq!(tree.prefix_match_tenant("hel", "tenant2"), "hel"); // Shared prefix
    assert_eq!(tree.prefix_match_tenant("help", "tenant2"), "hel"); // Should stop at tenant2's boundary

    assert_eq!(tree.prefix_match_tenant("hello", "tenant3"), ""); // Non-existent tenant
    assert_eq!(tree.prefix_match_tenant("help", "tenant3"), ""); // Non-existent tenant
}

// NOTE: test_simple_tenant_eviction and test_complex_tenant_eviction removed
// because remove_tenant was removed (inefficient O(n) implementation).
// TODO: Re-add these tests when efficient remove_tenant is implemented.

// ==================== Edge Case Tests ====================

#[test]
fn test_empty_string_input() {
    let tree = Tree::new();

    // Insert empty string
    tree.insert_text("", "tenant1");

    // Match empty string
    let (matched, tenant) = tree.prefix_match_legacy("");
    assert_eq!(matched, "");
    assert_eq!(tenant, "tenant1");

    // Insert non-empty, then match empty
    tree.insert_text("hello", "tenant2");
    let (matched, tenant) = tree.prefix_match_legacy("");
    assert_eq!(matched, "");
    assert_eq!(tenant, "tenant1");
}

#[test]
fn test_single_character_operations() {
    let tree = Tree::new();

    // Insert single characters
    tree.insert_text("a", "tenant1");
    tree.insert_text("b", "tenant2");
    tree.insert_text("c", "tenant1");

    let (matched, tenant) = tree.prefix_match_legacy("a");
    assert_eq!(matched, "a");
    assert_eq!(tenant, "tenant1");

    let (matched, tenant) = tree.prefix_match_legacy("b");
    assert_eq!(matched, "b");
    assert_eq!(tenant, "tenant2");

    // Match with longer string starting with single char
    let (matched, tenant) = tree.prefix_match_legacy("abc");
    assert_eq!(matched, "a");
    assert_eq!(tenant, "tenant1");
}

#[test]
fn test_prefix_is_subset_of_existing() {
    let tree = Tree::new();

    // Insert longer string first
    tree.insert_text("application", "tenant1");

    // Now insert prefix of existing
    tree.insert_text("app", "tenant2");

    // Match the prefix - both tenants own "app" node
    let (matched, tenant) = tree.prefix_match_legacy("app");
    assert_eq!(matched, "app");
    assert!(tenant == "tenant1" || tenant == "tenant2");

    // Match longer string
    let (matched, tenant) = tree.prefix_match_legacy("application");
    assert_eq!(matched, "application");
    assert_eq!(tenant, "tenant1");

    // Match "apple" - matches "app" + "l" from the child node = "appl"
    // Then 'e' doesn't match 'i' in the remaining suffix, so stops at 4 chars
    let (matched, _tenant) = tree.prefix_match_legacy("apple");
    assert_eq!(matched, "appl");
}

#[test]
fn test_existing_is_prefix_of_new() {
    let tree = Tree::new();

    // Insert shorter string first
    tree.insert_text("app", "tenant1");

    // Now insert longer string with same prefix
    tree.insert_text("application", "tenant2");

    let (matched, tenant) = tree.prefix_match_legacy("app");
    assert_eq!(matched, "app");
    assert!(tenant == "tenant1" || tenant == "tenant2");

    let (matched, tenant) = tree.prefix_match_legacy("application");
    assert_eq!(matched, "application");
    assert_eq!(tenant, "tenant2");

    // "applesauce" matches "app" + "l" from the child node = "appl"
    // Then 'e' in "esauce" doesn't match 'i' in the suffix, so matching stops
    let (matched, _tenant) = tree.prefix_match_legacy("applesauce");
    assert_eq!(matched, "appl");
}

// ==================== prefix_match_with_counts Tests ====================

#[test]
fn test_prefix_match_with_counts_accuracy() {
    let tree = Tree::new();

    tree.insert_text("hello world", "tenant1");

    // Exact match
    let result = tree.match_prefix_with_counts("hello world");
    assert_eq!(result.matched_char_count, 11);
    assert_eq!(result.input_char_count, 11);
    assert_eq!(&*result.tenant, "tenant1");

    // Partial match
    let result = tree.match_prefix_with_counts("hello");
    assert_eq!(result.matched_char_count, 5);
    assert_eq!(result.input_char_count, 5);

    // Extended match
    let result = tree.match_prefix_with_counts("hello world and more");
    assert_eq!(result.matched_char_count, 11);
    assert_eq!(result.input_char_count, 20);

    // No match
    let result = tree.match_prefix_with_counts("goodbye");
    assert_eq!(result.matched_char_count, 0);
    assert_eq!(result.input_char_count, 7);
}

#[test]
fn test_prefix_match_with_counts_utf8() {
    let tree = Tree::new();

    // UTF-8 string: 5 characters, more bytes
    tree.insert_text("你好世界呀", "tenant1");

    let result = tree.match_prefix_with_counts("你好世界呀");
    assert_eq!(result.matched_char_count, 5);
    assert_eq!(result.input_char_count, 5);

    let result = tree.match_prefix_with_counts("你好");
    assert_eq!(result.matched_char_count, 2);
    assert_eq!(result.input_char_count, 2);

    // Mixed ASCII and UTF-8
    tree.insert_text("hello你好", "tenant2");
    let result = tree.match_prefix_with_counts("hello你好世界");
    assert_eq!(result.matched_char_count, 7); // "hello你好" = 7 chars
    assert_eq!(result.input_char_count, 9); // "hello你好世界" = 9 chars
}

// ==================== Node Splitting Edge Cases ====================

#[test]
fn test_split_at_first_character() {
    let tree = Tree::new();

    // Insert "abc"
    tree.insert_text("abc", "tenant1");

    // Insert "aXX" - should split at first char
    tree.insert_text("aXX", "tenant2");

    let (matched, tenant) = tree.prefix_match_legacy("abc");
    assert_eq!(matched, "abc");
    assert_eq!(tenant, "tenant1");

    let (matched, tenant) = tree.prefix_match_legacy("aXX");
    assert_eq!(matched, "aXX");
    assert_eq!(tenant, "tenant2");

    let (matched, _) = tree.prefix_match_legacy("a");
    assert_eq!(matched, "a");
}

#[test]
fn test_split_at_last_character() {
    let tree = Tree::new();

    // Insert "abcd"
    tree.insert_text("abcd", "tenant1");

    // Insert "abcX" - should split at last char of shared prefix
    tree.insert_text("abcX", "tenant2");

    let (matched, tenant) = tree.prefix_match_legacy("abcd");
    assert_eq!(matched, "abcd");
    assert_eq!(tenant, "tenant1");

    let (matched, tenant) = tree.prefix_match_legacy("abcX");
    assert_eq!(matched, "abcX");
    assert_eq!(tenant, "tenant2");

    let (matched, _) = tree.prefix_match_legacy("abc");
    assert_eq!(matched, "abc");
}

#[test]
fn test_multiple_splits_same_path() {
    let tree = Tree::new();

    // Create a chain of splits
    tree.insert_text("abcdefgh", "tenant1");
    tree.insert_text("abcdef", "tenant2");
    tree.insert_text("abcd", "tenant3");
    tree.insert_text("ab", "tenant4");

    // Verify all paths work
    assert_eq!(tree.prefix_match_legacy("abcdefgh").0, "abcdefgh");
    assert_eq!(tree.prefix_match_legacy("abcdef").0, "abcdef");
    assert_eq!(tree.prefix_match_legacy("abcd").0, "abcd");
    assert_eq!(tree.prefix_match_legacy("ab").0, "ab");
    assert_eq!(tree.prefix_match_legacy("a").0, "a");
}

// ==================== High Contention Stress Tests ====================

#[test]
fn test_high_contention_same_prefix() {
    let tree = Arc::new(Tree::new());
    let num_threads = 16;
    let ops_per_thread = 100;
    let mut handles = vec![];

    // All threads operate on strings with same prefix
    for thread_id in 0..num_threads {
        let tree = Arc::clone(&tree);
        let handle = thread::spawn(move || {
            let tenant = format!("tenant{thread_id}");
            for i in 0..ops_per_thread {
                let text = format!("shared_prefix_{i}");
                tree.insert_text(&text, &tenant);

                // Immediately try to match
                let (matched, _) = tree.prefix_match_legacy(&text);
                assert!(
                    matched.starts_with("shared_prefix_"),
                    "Match should start with shared_prefix_"
                );
            }
        });
        handles.push(handle);
    }

    for handle in handles {
        handle.join().expect("Thread panicked");
    }

    // Verify tree is still consistent
    let sizes = tree.get_used_size_per_tenant();
    assert!(!sizes.is_empty(), "Tree should have entries");
}

// NOTE: test_rapid_insert_remove_cycles removed because remove_tenant was removed.
// TODO: Re-add this test when efficient remove_tenant is implemented.

// ==================== ASCII/UTF-8 Consistency Tests ====================

#[test]
fn test_ascii_utf8_consistency() {
    let tree = Tree::new();

    // Insert ASCII
    tree.insert_text("hello", "tenant1");

    // Insert UTF-8 with same logical prefix (none)
    tree.insert_text("你好", "tenant2");

    // Insert mixed
    tree.insert_text("hello你好", "tenant3");

    // All should be retrievable
    assert_eq!(tree.prefix_match_legacy("hello").0, "hello");
    assert_eq!(tree.prefix_match_legacy("你好").0, "你好");
    assert_eq!(tree.prefix_match_legacy("hello你好").0, "hello你好");

    // Counts should be correct
    let result = tree.match_prefix_with_counts("hello");
    assert_eq!(result.matched_char_count, 5);
    assert_eq!(result.input_char_count, 5);

    let result = tree.match_prefix_with_counts("你好");
    assert_eq!(result.matched_char_count, 2);
    assert_eq!(result.input_char_count, 2);

    let result = tree.match_prefix_with_counts("hello你好");
    assert_eq!(result.matched_char_count, 7);
    assert_eq!(result.input_char_count, 7);
}

#[test]
fn test_emoji_handling() {
    let tree = Tree::new();

    // Emoji are multi-byte UTF-8
    tree.insert_text("hello 👋", "tenant1");
    tree.insert_text("hello 👋🌍", "tenant2");

    let (matched, tenant) = tree.prefix_match_legacy("hello 👋");
    assert_eq!(matched, "hello 👋");
    assert_eq!(tenant, "tenant1");

    let (matched, tenant) = tree.prefix_match_legacy("hello 👋🌍");
    assert_eq!(matched, "hello 👋🌍");
    assert_eq!(tenant, "tenant2");

    // Verify char count (not byte count)
    let result = tree.match_prefix_with_counts("hello 👋");
    assert_eq!(result.matched_char_count, 7);
    assert_eq!(result.input_char_count, 7); // h-e-l-l-o-space-emoji
}

// ==================== Eviction Edge Cases ====================

#[test]
fn test_eviction_empty_tree() {
    let tree = Tree::new();

    // Should not panic on empty tree
    tree.evict_tenant_by_size(100);

    let sizes = tree.get_used_size_per_tenant();
    assert!(sizes.is_empty());
}

#[test]
fn test_eviction_zero_max_size() {
    let tree = Tree::new();

    tree.insert_text("hello", "tenant1");
    tree.insert_text("world", "tenant1");

    // Evict with max_size = 0 should remove everything
    tree.evict_tenant_by_size(0);

    let sizes = tree.get_used_size_per_tenant();
    assert!(
        sizes.is_empty() || sizes.values().all(|&v| v == 0),
        "All tenants should be evicted or have zero size"
    );
}

#[test]
fn test_eviction_single_tenant_all_entries() {
    let tree = Tree::new();

    // Insert many entries for single tenant
    for i in 0..100 {
        let text = format!("entry{i:03}");
        tree.insert_text(&text, "tenant1");
    }

    let initial_size = *tree.get_used_size_per_tenant().get("tenant1").unwrap();
    assert!(initial_size > 50, "Should have significant size");

    // Evict to small size
    tree.evict_tenant_by_size(50);

    let final_size = *tree.get_used_size_per_tenant().get("tenant1").unwrap_or(&0);
    assert!(
        final_size <= 50,
        "Size {final_size} should be <= 50 after eviction"
    );
}

/// The size pass writes no tenant key into its debug events.
#[test]
#[traced_test]
fn test_evict_by_size_events_name_no_tenant() {
    let tree = Tree::new();
    tree.insert_text("hello", "tenant-alpha");
    tree.insert_text("world", "tenant-beta");

    tree.evict_tenant_by_size(5);

    assert!(tree.total_char_size() <= 5, "the pass ran");
    assert!(!logs_contain("tenant-alpha") && !logs_contain("tenant-beta"));
}

// ==================== Last Tenant Cache Tests ====================

#[test]
fn test_last_tenant_cache_update() {
    let tree = Tree::new();

    // Insert for tenant1
    tree.insert_text("hello", "tenant1");

    // First match should return tenant1
    let (_, tenant) = tree.prefix_match_legacy("hello");
    assert_eq!(tenant, "tenant1");

    // Insert for tenant2 on same path
    tree.insert_text("hello", "tenant2");

    // Match again - should still work (cache or iteration)
    let (matched, _) = tree.prefix_match_legacy("hello");
    assert_eq!(matched, "hello");
}

// NOTE: test_stale_cache_after_tenant_removal removed because remove_tenant was removed.
// TODO: Re-add this test when efficient remove_tenant is implemented.

// ==================== Consistency Verification Tests ====================

#[test]
fn test_char_count_consistency_after_operations() {
    let tree = Tree::new();

    // Helper to verify consistency
    let verify_consistency = |tree: &Tree| {
        let maintained = get_maintained_counts(tree);
        let computed = tree.get_used_size_per_tenant();
        assert_eq!(
            maintained, computed,
            "Maintained counts should match computed counts"
        );
    };

    // Insert phase
    for i in 0..50 {
        tree.insert_text(&format!("prefix{i}"), "tenant1");
        tree.insert_text(&format!("other{i}"), "tenant2");
    }
    verify_consistency(&tree);

    // Overlapping inserts
    for i in 0..25 {
        tree.insert_text(&format!("prefix{i}"), "tenant2");
    }
    verify_consistency(&tree);

    // Eviction
    tree.evict_tenant_by_size(100);
    verify_consistency(&tree);

    // NOTE: Tenant removal test removed because remove_tenant was removed.
    // TODO: Re-add when efficient remove_tenant is implemented.
}

#[test]
fn test_tree_structure_integrity_after_stress() {
    let tree = Arc::new(Tree::new());
    let num_threads = 8;
    let mut handles = vec![];

    for thread_id in 0..num_threads {
        let tree = Arc::clone(&tree);
        let handle = thread::spawn(move || {
            let mut rng = rand::rng();
            let tenant = format!("tenant{thread_id}");

            for _ in 0..200 {
                let op: u8 = rng.random_range(0..10);
                let key = format!("key{}", rng.random_range(0..50));

                match op {
                    0..=6 => {
                        // Insert (70%)
                        tree.insert_text(&key, &tenant);
                    }
                    7..=8 => {
                        // Match (20%)
                        let _ = tree.prefix_match_legacy(&key);
                    }
                    _ => {
                        // Match with counts (10%)
                        let _ = tree.match_prefix_with_counts(&key);
                    }
                }
            }
        });
        handles.push(handle);
    }

    for handle in handles {
        handle.join().expect("Thread panicked during stress test");
    }

    // Verify tree is still functional
    let sizes = tree.get_used_size_per_tenant();
    for (tenant, size) in &sizes {
        assert!(*size > 0, "Tenant {tenant} should have positive size");
    }

    // Verify char count consistency
    let maintained = get_maintained_counts(&tree);
    let computed = tree.get_used_size_per_tenant();
    assert_eq!(
        maintained, computed,
        "Counts should be consistent after stress test"
    );
}

// ==================== Boundary Condition Tests ====================

#[test]
fn test_very_long_strings() {
    let tree = Tree::new();

    // Create a very long string (10KB)
    let long_string: String = (0..10000)
        .map(|i| ((i % 26) as u8 + b'a') as char)
        .collect();

    tree.insert_text(&long_string, "tenant1");

    let (matched, tenant) = tree.prefix_match_legacy(&long_string);
    assert_eq!(matched.len(), long_string.len());
    assert_eq!(tenant, "tenant1");

    // Partial match of long string
    let partial = &long_string[..5000];
    let (matched, _) = tree.prefix_match_legacy(partial);
    assert_eq!(matched, partial);
}

#[test]
fn test_many_tenants_same_path() {
    let tree = Tree::new();

    // 100 tenants all insert same string
    for i in 0..100 {
        tree.insert_text("shared_path", &format!("tenant{i}"));
    }

    // Match should return one of them
    let (matched, _) = tree.prefix_match_legacy("shared_path");
    assert_eq!(matched, "shared_path");

    // Verify all tenants are tracked
    let sizes = tree.get_used_size_per_tenant();
    assert_eq!(sizes.len(), 100, "Should have 100 tenants");
}

#[test]
fn test_special_characters() {
    let tree = Tree::new();

    // Various special characters
    let test_cases = vec![
        ("hello\nworld", "tenant1"),      // newline
        ("hello\tworld", "tenant2"),      // tab
        ("hello\0world", "tenant3"),      // null byte
        ("hello\u{A0}world", "tenant4"),  // non-breaking space
        ("path/to/file", "tenant5"),      // slashes
        ("query?param=value", "tenant6"), // URL-like
    ];

    for (text, tenant) in &test_cases {
        tree.insert_text(text, tenant);
    }

    for (text, tenant) in &test_cases {
        let (matched, matched_tenant) = tree.prefix_match_legacy(text);
        assert_eq!(matched, *text, "Failed for: {text:?}");
        assert_eq!(matched_tenant, *tenant);
    }
}

// ── Snapshot tests ──────────────────────────────────────────────

#[test]
fn test_snapshot_empty_tree() {
    let tree = Tree::new();
    let snap = tree.snapshot();
    // Root node always present
    assert_eq!(snap.node_count(), 1);
}

/// A snapshot that lists one tenant twice on one node restores one
/// membership, so the kept count credits the node once: the count
/// `evict_tenant_by_size` reads equals what a walk of the nodes finds.
#[test]
fn a_restore_credits_a_tenant_listed_twice_on_a_node_once() {
    let node = |edge: &str, tenants: Vec<(String, u64)>, child_count| SnapshotNode {
        edge: edge.to_string(),
        tenants,
        child_count,
    };
    let listed_twice = vec![("worker-1".to_string(), 1), ("worker-1".to_string(), 2)];
    let snap = TreeSnapshot {
        nodes: vec![node("", Vec::new(), 1), node("hello", listed_twice, 0)],
    };

    let restored = Tree::from_snapshot(&snap);

    assert_eq!(
        restored.get_tenant_char_count(),
        restored.get_used_size_per_tenant(),
        "the kept count equals the walk of the nodes"
    );
}

/// A snapshot that lists two children under one first character keeps the
/// later child, as before, and the replaced child gives its credit back
/// with everything below it: no tenant keeps a count for a subtree the
/// tree does not hold.
#[test]
fn a_restore_credits_nothing_for_a_child_that_a_later_child_replaces() {
    let node = |edge: &str, tenant: &str, child_count| SnapshotNode {
        edge: edge.to_string(),
        tenants: vec![(tenant.to_string(), 1)],
        child_count,
    };
    for (replaced, kept) in [("worker-1", "worker-1"), ("worker-1", "worker-2")] {
        let snap = TreeSnapshot {
            nodes: vec![
                SnapshotNode {
                    edge: String::new(),
                    tenants: Vec::new(),
                    child_count: 2,
                },
                node("hello", replaced, 1),
                node(" world", replaced, 0),
                node("help", kept, 0),
            ],
        };

        let restored = Tree::from_snapshot(&snap);

        assert_eq!(
            restored.get_tenant_char_count(),
            restored.get_used_size_per_tenant(),
            "the kept count equals the walk of the nodes ({replaced}, {kept})"
        );
        assert_eq!(
            restored.snapshot().node_count(),
            2,
            "the later child alone stands"
        );
    }
}

#[test]
fn test_snapshot_round_trip_single_entry() {
    let tree = Tree::new();
    tree.insert_text("Hello world", "worker-1");

    let snap = tree.snapshot();
    assert!(snap.node_count() > 0);

    let restored = Tree::from_snapshot(&snap);
    let result = restored.match_prefix_with_counts("Hello world");
    assert_eq!(result.matched_char_count, 11);
    assert_eq!(result.tenant.as_ref(), "worker-1");
}

#[test]
fn test_snapshot_round_trip_shared_prefixes() {
    let tree = Tree::new();
    tree.insert_text("Hello world", "worker-1");
    tree.insert_text("Hello there", "worker-2");
    tree.insert_text("Goodbye", "worker-3");

    let snap = tree.snapshot();

    let restored = Tree::from_snapshot(&snap);

    // "Hello " is shared prefix — both "world" and "there" branch from it
    let r1 = restored.match_prefix_with_counts("Hello world");
    assert_eq!(r1.matched_char_count, 11);
    assert_eq!(r1.tenant.as_ref(), "worker-1");

    let r2 = restored.match_prefix_with_counts("Hello there");
    assert_eq!(r2.matched_char_count, 11);
    assert_eq!(r2.tenant.as_ref(), "worker-2");

    let r3 = restored.match_prefix_with_counts("Goodbye");
    assert_eq!(r3.matched_char_count, 7);
    assert_eq!(r3.tenant.as_ref(), "worker-3");

    // A restored tree counts what its source counts.
    assert_eq!(
        restored.get_tenant_char_count(),
        tree.get_tenant_char_count()
    );
}

#[test]
fn test_snapshot_size_vs_flat_ops() {
    let tree = Tree::new();
    // Insert 100 entries sharing a long prefix
    let prefix = "A".repeat(10000);
    for i in 0..100 {
        let text = format!("{prefix}_{i}");
        tree.insert_text(&text, &format!("worker-{i}"));
    }

    let snap = tree.snapshot();
    let snap_bytes = snap.to_bytes().unwrap();

    // Flat ops would be 100 × 10000 chars = ~1 MB
    // Snapshot should be much smaller (shared prefix stored once)
    let flat_size: usize = (0..100).map(|i| format!("{prefix}_{i}").len()).sum();

    assert!(
        snap_bytes.len() < flat_size / 2,
        "Snapshot ({} bytes) should be at least 2x smaller than flat ops ({} bytes)",
        snap_bytes.len(),
        flat_size
    );
}

#[test]
fn test_snapshot_bincode_round_trip() {
    let tree = Tree::new();
    tree.insert_text("Hello world", "worker-1");
    tree.insert_text("Hello there", "worker-2");

    let snap = tree.snapshot();
    let bytes = snap.to_bytes().unwrap();
    let restored_snap = TreeSnapshot::from_bytes(&bytes).unwrap();

    let restored = Tree::from_snapshot(&restored_snap);
    let r = restored.match_prefix_with_counts("Hello world");
    assert_eq!(r.matched_char_count, 11);
}

#[test]
fn test_merge_disjoint_trees() {
    let tree1 = Tree::new();
    tree1.insert_text("Hello", "worker-1");

    let tree2 = Tree::new();
    tree2.insert_text("Goodbye", "worker-2");

    let snap2 = tree2.snapshot();
    tree1.merge_snapshot(&snap2);

    // tree1 should now have both entries
    let r1 = tree1.match_prefix_with_counts("Hello");
    assert_eq!(r1.matched_char_count, 5);

    let r2 = tree1.match_prefix_with_counts("Goodbye");
    assert_eq!(r2.matched_char_count, 7);
    assert_eq!(r2.tenant.as_ref(), "worker-2");
}

/// A remote edge that continues below a local child's edge and shares only
/// its first char with that child's own child is merged against it edge by
/// edge (here: a diverging split), never as the same path.
#[test]
fn merge_keeps_a_remote_edge_that_shares_only_its_first_char_with_a_local_child() {
    let local = Tree::new();
    local.insert_text("Hello world", "w1");
    local.insert_text("Hello there", "w1");
    let remote = Tree::new();
    remote.insert_text("Hello wonder", "w2");

    local.merge_tree(&remote);

    let wonder = local.match_prefix_with_counts("Hello wonder");
    assert_eq!(wonder.matched_char_count, 12);
    assert_eq!(wonder.tenant.as_ref(), "w2");
    let world = local.match_prefix_with_counts("Hello world");
    assert_eq!(world.matched_char_count, 11);
    assert_eq!(world.tenant.as_ref(), "w1");
    let counts = local.get_tenant_char_count();
    assert_eq!(
        counts["w2"],
        12 + 3 * NODE_WEIGHT,
        "w2 owns `Hello ` + `wo` + `nder`"
    );
    assert_eq!(
        counts["w1"],
        16 + 4 * NODE_WEIGHT,
        "w1 owns `Hello ` + `wo` + `rld` + `there`"
    );
}

/// A remote edge that ends at the split point of a longer local edge (the
/// remote edge is a prefix of the local one) keeps its children under the
/// split entry, at the top level and below a local child.
#[test]
fn merge_keeps_the_children_of_a_remote_edge_that_is_a_prefix_of_a_local_edge() {
    let local = Tree::new();
    local.insert_text("Hello world", "w1");
    let remote = Tree::new();
    remote.insert_text("Hello world", "w2");
    remote.insert_text("Hello there", "w2");

    local.merge_tree(&remote);

    let there = local.match_prefix_with_counts("Hello there");
    assert_eq!(there.matched_char_count, 11);
    assert_eq!(there.tenant.as_ref(), "w2");
    let world = local.match_prefix_with_counts("Hello world");
    assert_eq!(world.matched_char_count, 11);
    let counts = local.get_tenant_char_count();
    assert_eq!(
        counts["w2"],
        16 + 3 * NODE_WEIGHT,
        "w2 owns `Hello ` + `world` + `there`"
    );
    assert_eq!(
        counts["w1"],
        11 + 2 * NODE_WEIGHT,
        "w1 owns `Hello ` + `world`"
    );

    let local = Tree::new();
    local.insert_text("Hello world", "w1");
    local.insert_text("Hello there", "w1");
    let remote = Tree::new();
    remote.insert_text("Hello wonder", "w2");
    remote.insert_text("Hello wombat", "w2");

    local.merge_tree(&remote);

    for text in ["Hello wonder", "Hello wombat"] {
        let r = local.match_prefix_with_counts(text);
        assert_eq!(r.matched_char_count, 12, "{text} is kept below `wo`");
        assert_eq!(r.tenant.as_ref(), "w2");
    }
    let counts = local.get_tenant_char_count();
    assert_eq!(
        counts["w2"],
        16 + 4 * NODE_WEIGHT,
        "w2 owns `Hello ` + `wo` + `nder` + `mbat`"
    );
    assert_eq!(
        counts["w1"],
        16 + 4 * NODE_WEIGHT,
        "w1 owns `Hello ` + `wo` + `rld` + `there`"
    );
}

/// Below a local child, a remote remainder with no local counterpart is
/// grafted whole, and one that matches a local grandchild exactly merges
/// into it without counting a char twice.
#[test]
fn merge_grafts_or_joins_a_remote_remainder_below_a_local_child() {
    let local = Tree::new();
    local.insert_text("Hello there", "w1");
    local.insert_text("Hello you", "w1");
    let remote = Tree::new();
    remote.insert_text("Hello world", "w2");

    local.merge_tree(&remote);

    let world = local.match_prefix_with_counts("Hello world");
    assert_eq!(world.matched_char_count, 11);
    assert_eq!(world.tenant.as_ref(), "w2");
    assert_eq!(
        local.get_tenant_char_count()["w2"],
        11 + 2 * NODE_WEIGHT,
        "w2 owns `Hello ` + `world`"
    );

    // The remote holds `Hello world` as one edge: the local `Hello ` is a
    // prefix of it and the remainder `world` meets the local `world` exactly,
    // below the local child.
    let local = Tree::new();
    local.insert_text("Hello world", "w1");
    local.insert_text("Hello there", "w1");
    let remote = Tree::new();
    remote.insert_text("Hello world", "w2");

    local.merge_tree(&remote);

    let world = local.match_prefix_with_counts("Hello world");
    assert_eq!(world.matched_char_count, 11);
    assert!(
        world.matched_tenants.iter().any(|t| t.as_ref() == "w2"),
        "w2 is on `world`"
    );
    let counts = local.get_tenant_char_count();
    assert_eq!(
        counts["w2"],
        11 + 2 * NODE_WEIGHT,
        "w2 owns `Hello ` + `world`, each once"
    );
    assert_eq!(counts["w1"], 16 + 3 * NODE_WEIGHT);
}

#[test]
fn test_merge_overlapping_trees() {
    let tree1 = Tree::new();
    tree1.insert_text("Hello world", "worker-1");

    let tree2 = Tree::new();
    tree2.insert_text("Hello there", "worker-2");

    let snap2 = tree2.snapshot();
    tree1.merge_snapshot(&snap2);

    // tree1 should have both branches under "Hello "
    let r1 = tree1.match_prefix_with_counts("Hello world");
    assert_eq!(r1.matched_char_count, 11);

    let r2 = tree1.match_prefix_with_counts("Hello there");
    assert_eq!(r2.matched_char_count, 11);
    assert_eq!(r2.tenant.as_ref(), "worker-2");
}

#[test]
fn test_iter_entries_empty_tree() {
    let tree = Tree::new();
    let entries: Vec<_> = tree.iter_entries().collect();
    assert!(entries.is_empty());
}

#[test]
fn test_iter_entries_single_insert() {
    let tree = Tree::new();
    tree.insert_text("hello", "worker-1");
    let entries: Vec<_> = tree
        .iter_entries()
        .map(|(p, ts)| (p, ts.into_iter().map(|(t, _)| t).collect::<Vec<_>>()))
        .collect();
    // Worker registration would also tag root with the tenant,
    // but we only call insert_text. Root has no tenants here;
    // the leaf "hello" carries `worker-1`.
    let leaf = entries
        .iter()
        .find(|(p, _)| p == "hello")
        .expect("leaf with tenants");
    assert_eq!(leaf.1.len(), 1);
    assert_eq!(leaf.1[0].as_ref(), "worker-1");
}

#[test]
fn test_iter_entries_pre_order_and_split_nodes() {
    // Two inserts that share a prefix produce a split node.
    // The radix tree registers tenants at root and copies the
    // tenant map to intermediate split nodes, so every level
    // along the shared path emits an entry. Pre-order means
    // "" before "Hello " before its leaves; deterministic
    // char order gives "Hello there" before "Hello world"
    // (t < w).
    let tree = Tree::new();
    tree.insert_text("Hello world", "w1");
    tree.insert_text("Hello there", "w2");

    let paths: Vec<String> = tree.iter_entries().map(|(p, _)| p).collect();
    assert_eq!(paths, vec!["", "Hello ", "Hello there", "Hello world"],);
}

#[test]
fn test_iter_entries_round_trips_via_snapshot() {
    // The walker yields the same `(path, tenants)` set that
    // building a tree from a snapshot would round-trip.
    let tree = Tree::new();
    tree.insert_text("alpha", "w1");
    tree.insert_text("alpha-beta", "w2");
    tree.insert_text("zulu", "w3");

    let mut from_iter: Vec<(String, Vec<String>)> = tree
        .iter_entries()
        .map(|(p, ts)| (p, ts.into_iter().map(|(t, _)| t.to_string()).collect()))
        .collect();
    from_iter.sort();

    let restored = Tree::from_snapshot(&tree.snapshot());
    let mut from_restored: Vec<(String, Vec<String>)> = restored
        .iter_entries()
        .map(|(p, ts)| (p, ts.into_iter().map(|(t, _)| t.to_string()).collect()))
        .collect();
    from_restored.sort();

    assert_eq!(from_iter, from_restored);
}

#[test]
fn test_iter_entries_preserves_utf8_paths() {
    // Multi-byte chars must not produce torn paths when the
    // walker pops a frame. Path is truncated by byte length
    // — safe because each descent pushes a complete `&str`,
    // so popping the same byte count always lands on a UTF-8
    // char boundary (`String::truncate` would panic if not).
    // Also exercises the split-node case where the shared
    // "你好" prefix node emits with a clean multi-byte path.
    let tree = Tree::new();
    tree.insert_text("你好世界", "w1");
    tree.insert_text("你好朋友", "w2");

    let mut paths: Vec<String> = tree.iter_entries().map(|(p, _)| p).collect();
    paths.sort();
    assert_eq!(paths, vec!["", "你好", "你好世界", "你好朋友"]);
}

#[test]
fn test_iter_entries_reconstructs_full_path_after_mid_walk_split() {
    let tree = Tree::new();
    tree.insert_text("alpha", "w0");
    tree.insert_text("hello", "w1");

    let mut iter = tree.iter_entries();
    let first = iter.next().expect("root entry");
    assert_eq!(first.0, "");
    let second = iter.next().expect("alpha entry");
    assert_eq!(second.0, "alpha");

    // Split `hello` (`hel` -> `lo`) while queued on the root frame.
    tree.insert_text("help", "w2");

    let remaining: Vec<(String, Vec<String>)> = iter
        .map(|(p, ts)| (p, ts.into_iter().map(|(t, _)| t.to_string()).collect()))
        .collect();
    assert!(
        remaining
            .iter()
            .any(|(p, ts)| p == "hello" && ts == &["w1"]),
        "resumed walk must emit full 'hello' path after split, got: {remaining:?}"
    );
    assert!(
        !remaining.iter().any(|(p, _)| p == "lo"),
        "resumed walk must never emit contracted edge suffix 'lo', got: {remaining:?}"
    );
}

#[test]
fn iter_entries_truncates_shared_path_across_splits_and_deep_chains() {
    let tree = Tree::new();
    tree.insert_text("aaabbb", "w0");
    tree.insert_text("aaabbbccc", "w1");
    tree.insert_text("aaabbbddd", "w2");
    tree.insert_text("aaazzz", "w3");

    let mut iter = tree.iter_entries();
    for (path, _) in iter.by_ref() {
        if path == "aaabbbccc" {
            break;
        }
    }

    // Split both an ancestor frame and the queued sibling.
    tree.insert_text("aa", "w4");
    tree.insert_text("aaabbbdde", "w5");

    let remaining: Vec<String> = iter.map(|(p, _)| p).collect();
    assert!(
        remaining.iter().any(|p| p == "aaabbbddd"),
        "resumed walk must rebuild full 'aaabbbddd' path after split, got: {remaining:?}"
    );
    assert!(
        remaining.iter().any(|p| p == "aaazzz"),
        "resumed walk must truncate path back to 'aaa' before sibling 'zzz', got: {remaining:?}"
    );
    assert!(
        !remaining.iter().any(|p| p == "d" || p == "zzz"),
        "resumed walk must never emit contracted edge suffixes, got: {remaining:?}"
    );

    // A deep chain retains only one shared path buffer (`O(path_len)`), not
    // per-frame prefix copies.
    let deep = Tree::new();
    let depth = 200;
    let full = "ab".repeat(depth);
    for step in (1..=depth).rev() {
        deep.insert_text(&full[..step * 2], "w0");
    }
    let mut deep_iter = deep.iter_entries();
    let mut count = 0;
    for (path, _) in deep_iter.by_ref() {
        count += 1;
        if path.len() == full.len() {
            break;
        }
    }
    assert_eq!(count, depth + 1, "expected root plus {depth} depth nodes");
    assert_eq!(
        deep_iter.stack.len(),
        depth,
        "all {depth} parent frames should still be stacked at the leaf"
    );
    assert_eq!(
        deep_iter.path.len(),
        full.len(),
        "single shared buffer should hold only the leaf path length"
    );
    assert!(
        size_of::<EntryFrame>() <= size_of::<(NodeRef, usize, u64, std::vec::IntoIter<NodeRef>)>(),
        "EntryFrame must store only scalars, not an owned String"
    );
}

#[test]
fn iter_entries_skips_detached_and_replaced_queued_children() {
    let tree = Tree::new();
    tree.insert_text("hello", "w0");
    tree.insert_text("help", "w1");

    let mut iter = tree.iter_entries();
    let mut saw_hello = false;
    for (path, _) in iter.by_ref() {
        if path == "hello" {
            saw_hello = true;
            break;
        }
    }
    assert!(saw_hello, "iterator must reach 'hello' first");
    assert!(
        iter.stack
            .last()
            .is_some_and(|frame| frame.remaining_children.len() == 1),
        "'p' must still be queued on the paused 'hel' frame"
    );

    // Replace `'p'` with a fresh node while leaving the old queued node's
    // tenant map intact so only attachment verification suppresses it.
    let hel = Arc::clone(tree.root.children.get(&'h').unwrap().value());
    let replacement = Arc::new(Node {
        children: new_children_map(),
        text: RwLock::new(NodeText::new("p".to_string())),
        tenant_last_access_time: new_tenant_map(),
        parent: RwLock::new(Some(Arc::downgrade(&hel))),
        last_tenant: RwLock::new(Some(intern_tenant("w2"))),
        path_hash: AtomicU64::new(0),
    });
    replacement
        .tenant_last_access_time
        .insert(intern_tenant("w2"), 2);
    hel.children.insert('p', replacement);

    let remaining: Vec<(String, Vec<String>)> = iter
        .map(|(p, ts)| (p, ts.into_iter().map(|(t, _)| t.to_string()).collect()))
        .collect();
    assert!(
        remaining.is_empty(),
        "iterator must skip detached/replaced queued child 'p', got: {remaining:?}"
    );
}

#[test]
fn iter_entries_releases_root_when_exhausted_while_active_iter_outlives_tree() {
    let tree = Tree::new();
    tree.insert_text("alpha", "w0");

    let root_weak = Arc::downgrade(&tree.root);
    let mut active = tree.iter_entries();
    assert!(active.next().is_some(), "yield root entry while active");

    let mut exhausted = tree.iter_entries();
    while exhausted.next().is_some() {}
    assert!(exhausted.root.is_none());
    assert!(exhausted.stack.is_empty());

    drop(tree);
    assert!(
        root_weak.upgrade().is_some(),
        "active iterator must keep tree root alive until exhausted"
    );

    drop(active);
    assert!(
        root_weak.upgrade().is_none(),
        "once active iterators are dropped or exhausted, tree root must drop"
    );
}

#[test]
fn entries_iter_skips_subtrees_detached_by_clear() {
    let tree = Tree::new();
    tree.insert_text("alpha", "w1");
    tree.insert_text("beta", "w1");
    let mut iter = tree.iter_entries();
    assert_eq!(iter.next().expect("root entry").0, "");
    assert_eq!(iter.next().expect("first child").0, "alpha");

    tree.clear();
    assert!(
        iter.next().is_none(),
        "paused iterator must skip children detached by clear()"
    );

    // Pause on a deep interior frame (`gamma/` -> `gamma/left/`) and clear.
    tree.insert_text("gamma/left/a", "w1");
    tree.insert_text("gamma/left/b", "w1");
    tree.insert_text("gamma/right", "w1");
    let mut deep_iter = tree.iter_entries();
    assert_eq!(deep_iter.next().expect("root").0, "");
    assert_eq!(deep_iter.next().expect("prefix 1").0, "gamma/");
    assert_eq!(deep_iter.next().expect("prefix 2").0, "gamma/left/");
    assert_eq!(deep_iter.next().expect("first deep leaf").0, "gamma/left/a");
    tree.clear();
    assert!(
        deep_iter.next().is_none(),
        "paused deep iterator must skip descendants detached by clear()"
    );
}

#[test]
fn clear_advances_epoch_after_wiping_root_so_concurrent_iter_sees_no_stale_root() {
    let tree = Tree::new();
    tree.insert_text("alpha", "w1");
    let mut captured: Option<EntriesIter> = None;
    // Capture `iter` deterministically after `root.children.clear()` and before
    // `root.tenant_last_access_time.clear()`; advancing `clear_epoch` at the
    // end of `clear_inner` must suppress the staged root entry.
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

#[test]
fn entries_iter_skips_branch_replaced_by_concurrent_merge_and_guards_utf8_prefix() {
    let tree = Tree::new();
    tree.insert_text("hello", "w0");
    tree.insert_text("help", "w1");

    let mut iter = tree.iter_entries();
    let mut saw_hello = false;
    for (path, _) in iter.by_ref() {
        if path == "hello" {
            saw_hello = true;
            break;
        }
    }
    assert!(saw_hello);

    // A completed unrelated merge revalidates the live parked frame once and
    // advances its `verified_merge_epoch` so subsequent descendants reuse the
    // fast path instead of rebuilding from the root on every step.
    let live_tree = Tree::new();
    live_tree.insert_text("aaabbb", "w0");
    live_tree.insert_text("aaabbbccc", "w1");
    live_tree.insert_text("aaabbbddd", "w2");
    let mut live_iter = live_tree.iter_entries();
    for (path, _) in live_iter.by_ref() {
        if path == "aaabbbccc" {
            break;
        }
    }
    live_tree.merge_tree(&Tree::new());
    let epoch_after = live_tree.merge_epoch.load(Ordering::Acquire);
    let next_entry = live_iter.next().expect("surviving sibling");
    assert_eq!(next_entry.0, "aaabbbddd");
    assert_eq!(
        live_iter
            .stack
            .last()
            .expect("parked frame")
            .verified_merge_epoch,
        epoch_after,
        "revalidated frame must record the completed merge epoch for fast-path reuse"
    );

    // Replace root's `'h'` branch directly while simulating a concurrent
    // `merge_tree` (which bumps `merge_epoch`) so the parked `hel` frame still
    // owns its old `'p'` child with a live tenant.
    let remote = Tree::new();
    remote.insert_text("zzz", "w2");
    tree.root.children.remove(&'h');
    tree.merge_tree(&remote);

    let remaining: Vec<String> = iter.map(|(p, _)| p).collect();
    assert!(
        remaining.is_empty(),
        "iterator must skip descendants of a branch replaced during merge_tree, got: {remaining:?}"
    );

    // Shorter `self.path` must rebuild from root instead of panicking inside
    // `String::truncate`.
    let utf8_tree = Tree::new();
    utf8_tree.insert_text("你好世界", "w0");
    utf8_tree.insert_text("你好朋友", "w1");
    let mut utf8_iter = utf8_tree.iter_entries();
    for (path, _) in utf8_iter.by_ref() {
        if path == "你好世界" {
            break;
        }
    }
    utf8_iter.path = "你".to_string();
    let rest: Vec<String> = utf8_iter.map(|(p, _)| p).collect();
    assert_eq!(rest, vec!["你好朋友"]);

    // Longer `self.path` whose parked `prefix_len` (6 bytes for "你好") lands
    // inside a multi-byte character must also rebuild instead of panicking.
    let mut utf8_boundary_iter = utf8_tree.iter_entries();
    for (path, _) in utf8_boundary_iter.by_ref() {
        if path == "你好世界" {
            break;
        }
    }
    utf8_boundary_iter.path = "a你你好".to_string();
    assert!(utf8_boundary_iter.path.len() > 6 && !utf8_boundary_iter.path.is_char_boundary(6));
    let boundary_rest: Vec<String> = utf8_boundary_iter.map(|(p, _)| p).collect();
    assert_eq!(boundary_rest, vec!["你好朋友"]);
}

/// Run the same op sequence two ways — `match_prefix_with_counts` +
/// `insert_text` (legacy pair) vs the fused `match_and_insert` — and assert
/// the match counts and resulting per-tenant char counts agree. Timestamps
/// and the probabilistic tenant cache are not compared.
fn assert_fused_matches_pair(ops: &[(&str, &str)]) {
    let pair = Tree::new();
    let fused = Tree::new();
    for (text, tenant) in ops {
        let r_pair = pair.match_prefix_with_counts(text);
        pair.insert_text(text, tenant);

        let r_fused = fused.match_and_insert(text, tenant);

        assert_eq!(
            r_pair.matched_char_count, r_fused.matched_char_count,
            "matched_char_count mismatch for tenant {tenant}"
        );
        assert_eq!(
            r_pair.input_char_count, r_fused.input_char_count,
            "input_char_count mismatch"
        );
        assert_eq!(
            r_pair.tenant.as_ref(),
            r_fused.tenant.as_ref(),
            "matched tenant mismatch for input {text:?}"
        );
    }
    assert_eq!(
        pair.get_tenant_char_count(),
        fused.get_tenant_char_count(),
        "tenant char counts diverged between pair and fused"
    );
}

#[test]
fn test_string_match_and_insert_equiv_basic() {
    // Note: every query here either misses on an empty tree (resolves to the
    // synthetic "empty") or falls off on a node whose `last_tenant` is
    // single-valued, so the (otherwise approximate) tenant pick is
    // deterministic and comparable between the two construction paths.
    assert_fused_matches_pair(&[
        ("hello world", "w1"), // fresh leaf
        ("hello world", "w1"), // exact re-insert (full match, loop-end)
        ("hello there", "w2"), // shared "hello " prefix -> split
        ("hello", "w3"),       // prefix of "hello " split node
    ]);
}

#[test]
fn test_string_match_and_insert_equiv_deep_chain() {
    // Build a multi-node chain ("abc" -> {"def","xyz"}), then a query that
    // FULL-matches several nodes before falling off — exercising the fused
    // path's ancestor re-attach (`path`) plus a deep `insert_from` splice.
    assert_fused_matches_pair(&[
        ("abcdef", "w1"),    // leaf "abcdef"
        ("abcxyz", "w2"),    // split -> "abc" + "def"/"xyz"
        ("abcdefghi", "w1"), // full-match "abc"+"def", then append "ghi"
        ("abcdefghi", "w3"), // full-match whole chain for a new tenant
    ]);
}

#[test]
fn test_string_match_and_insert_equiv_empty_and_unicode() {
    assert_fused_matches_pair(&[
        ("", "w1"),         // empty text -> tenant attached at root
        ("你好世界", "w1"), // multi-byte fresh
        ("你好朋友", "w2"), // multi-byte shared-prefix split
    ]);
}

/// The `_with` closure form must behave like match-then-insert when the
/// closure always returns the same tenant (the fixed-tenant entry is this
/// closure form), and must skip the insert when it returns `None`.
#[test]
fn test_string_match_and_insert_with_select_and_skip() {
    let text = "the quick brown fox";

    // Always-insert closure == match_prefix_with_counts + insert_text.
    let via_with = Tree::new();
    let r = via_with.match_and_insert_with(text, |_| Some("w1"));
    let pair = Tree::new();
    let r2 = pair.match_prefix_with_counts(text);
    pair.insert_text(text, "w1");
    assert_eq!(r.matched_char_count, r2.matched_char_count);
    assert_eq!(
        via_with.get_tenant_char_count(),
        pair.get_tenant_char_count()
    );

    // None selection must leave the tree untouched.
    let tree = Tree::new();
    tree.insert_text(text, "w1");
    let before = tree.get_tenant_char_count();
    let r = tree.match_and_insert_with(text, |_| None);
    assert_eq!(r.matched_char_count, text.chars().count());
    assert_eq!(
        tree.get_tenant_char_count(),
        before,
        "None selection must not insert"
    );
}

#[test]
fn test_evict_by_size_shared_budget_lru_tenants() {
    let tree = Tree::new();

    // 8 tenants, one node of 10 chars each: every tenant is under the
    // budget on its own, but the tree-wide total is double the budget.
    let leaf = 10 + NODE_WEIGHT;
    for t in 0..8 {
        tree.insert_text(&format!("{t}aaaaaaaaa"), &format!("tenant{t}"));
    }
    assert_eq!(tree.total_char_size(), 8 * leaf);

    tree.evict_tenant_by_size(4 * leaf);

    assert!(tree.total_char_size() <= 4 * leaf);
    // Least-recently-used tenants are evicted first.
    let sizes = tree.get_used_size_per_tenant();
    for t in 0..4 {
        assert_eq!(
            *sizes.get(&format!("tenant{t}")).unwrap_or(&0),
            0,
            "tenant{t} (LRU) should be evicted"
        );
    }
    for t in 4..8 {
        assert_eq!(
            *sizes.get(&format!("tenant{t}")).unwrap(),
            leaf,
            "tenant{t} should survive"
        );
    }
}

#[test]
fn test_evict_by_size_under_budget_is_noop() {
    let tree = Tree::new();
    for t in 0..4 {
        tree.insert_text(&format!("{t}aaaaaaaaa"), &format!("tenant{t}"));
    }
    let counts_before = tree.get_tenant_char_count();
    let total = 4 * (10 + NODE_WEIGHT);
    assert_eq!(tree.total_char_size(), total);

    // At and above the budget: nothing may change.
    tree.evict_tenant_by_size(total);
    tree.evict_tenant_by_size(usize::MAX);

    assert_eq!(tree.get_tenant_char_count(), counts_before);
    assert_eq!(tree.total_char_size(), total);
    assert_eq!(tree.get_used_size_per_tenant(), counts_before);
    for t in 0..4 {
        let text = format!("{t}aaaaaaaaa");
        let (matched, tenant) = tree.prefix_match_legacy(&text);
        assert_eq!(matched, text);
        assert_eq!(tenant, format!("tenant{t}"));
    }
}

#[test]
fn test_total_count_consistent_with_tenant_sum() {
    fn assert_consistent(tree: &Tree) {
        let sum: usize = tree.get_tenant_char_count().values().sum();
        assert_eq!(
            tree.total_char_size(),
            sum,
            "total must equal per-tenant sum"
        );
    }

    let tree = Tree::new();
    assert_consistent(&tree);

    // All insert paths, including a re-insert and a skipped insert.
    tree.insert_text("apple", "tenant1");
    tree.insert_text("application", "tenant2");
    tree.insert_text("apple", "tenant1");
    tree.match_and_insert("banana", "tenant3");
    tree.match_and_insert_with("bandana", |_| Some("tenant1"));
    tree.match_and_insert_with("cucumber", |_| None);
    assert_consistent(&tree);

    // Per-tenant eviction.
    tree.evict_by_tenant(&Arc::from("tenant1"), 3);
    assert_consistent(&tree);

    // Global eviction.
    tree.evict_tenant_by_size(8);
    assert_consistent(&tree);
    assert!(tree.total_char_size() <= 8);

    // Tenant purge.
    tree.remove_tenant_all(&Arc::from("tenant2"));
    assert_consistent(&tree);

    // Snapshot restore and merge maintain the invariant too.
    let restored = Tree::from_snapshot(&tree.snapshot());
    assert_consistent(&restored);

    let other = Tree::new();
    other.insert_text("delta", "tenant9");
    tree.merge_tree(&other);
    assert_consistent(&tree);

    // No-op eviction and reset.
    tree.evict_tenant_by_size(usize::MAX);
    assert_consistent(&tree);
    tree.clear();
    assert_consistent(&tree);
    assert_eq!(tree.total_char_size(), 0);
}

#[test]
fn test_concurrent_match_and_insert_count_and_route_integrity() {
    const N_PREFIXES: usize = 8;
    const N_THREADS: usize = 8;
    const ITERS: usize = 3000;
    const HEAD_STEP: usize = 8;
    const TAIL_LEN: usize = 5;

    // Nested shared head "aaa…" (a shorter prefix matching inside a longer
    // node forces a split) + a disjoint divergent tail per tenant.
    let prefixes: Vec<String> = (0..N_PREFIXES)
        .map(|j| {
            let mut s = "a".repeat(HEAD_STEP * (j + 1));
            let tail = char::from(b'b' + j as u8);
            s.extend(std::iter::repeat_n(tail, TAIL_LEN));
            s
        })
        .collect();
    let tenants: Vec<String> = (0..N_PREFIXES).map(|j| format!("t{j}")).collect();
    let lens: Vec<usize> = prefixes.iter().map(|p| p.chars().count()).collect();

    let tree = Arc::new(Tree::new());
    let prefixes = Arc::new(prefixes);
    let tenants = Arc::new(tenants);

    let handles: Vec<_> = (0..N_THREADS)
        .map(|t| {
            let tree = Arc::clone(&tree);
            let prefixes = Arc::clone(&prefixes);
            let tenants = Arc::clone(&tenants);
            thread::spawn(move || {
                for i in 0..ITERS {
                    let j = (t + i) % N_PREFIXES;
                    if t % 2 == 0 {
                        let tn = tenants[j].as_str();
                        tree.match_and_insert_with(&prefixes[j], |_| Some(tn));
                    } else {
                        tree.match_and_insert(&prefixes[j], tenants[j].as_str());
                    }
                }
            })
        })
        .collect();
    for h in handles {
        h.join().expect("worker panicked (deadlock/corruption)");
    }

    // Exact, concurrency-independent count: each tenant owns its full path
    // exactly once regardless of iteration count or interleaving
    // (first-attach is atomic, split-vs-replay ordered by the text lock).
    // Its nodes: one for each step of its head and one for its tail; the
    // longest prefix keeps its last step and its tail in one node.
    let counts = tree.get_tenant_char_count();
    for j in 0..N_PREFIXES {
        let expected = lens[j] + (j + 2).min(N_PREFIXES) * NODE_WEIGHT;
        let actual = counts.get(&tenants[j]).copied().unwrap_or(0);
        assert_eq!(
            actual, expected,
            "tenant {} count diverged under concurrency: expected {expected}, got {actual}",
            tenants[j]
        );
    }

    // Route integrity: every prefix is still fully cached at the end.
    for j in 0..N_PREFIXES {
        let r = tree.match_prefix_with_counts(&prefixes[j]);
        assert_eq!(
            r.matched_char_count, lens[j],
            "prefix {j} not fully cached after concurrent stress (route loss)"
        );
    }
}

#[test]
fn test_remove_tenant_all_purges_tenant_and_keeps_others() {
    let tree = Tree::new();
    tree.insert_text("hello world", "tenant1");
    tree.insert_text("hello there", "tenant2");

    tree.remove_tenant_all(&Arc::from("tenant1"));

    // Count entry is gone (not merely zero), root entry included.
    assert!(!tree.get_tenant_char_count().contains_key("tenant1"));
    assert!(!tree.root.tenant_last_access_time.contains_key("tenant1"));

    // tenant1's sole-owner branch ("world") is detached from the split node.
    assert_eq!(tree.root.children.len(), 1);
    let split = Arc::clone(tree.root.children.iter().next().unwrap().value());
    assert_eq!(split.text.read().as_str(), "hello ");
    assert_eq!(split.children.len(), 1);

    // tenant2 still matches its full prefix.
    let r = tree.match_prefix_with_counts("hello there");
    assert_eq!(r.matched_char_count, "hello there".chars().count());
    assert_eq!(r.tenant.as_ref(), "tenant2");
}

#[test]
fn test_remove_tenant_all_prunes_unrelated_subtrees() {
    let tree = Tree::new();
    tree.insert_text("a-target", "target");
    for depth in 1..=64 {
        tree.insert_text(&format!("z{}", "x".repeat(depth)), "other");
    }

    let tenant = Arc::from("target");
    let mut nodes = Vec::new();
    Tree::collect_tenant_nodes_pruned(&tree.root, &tenant, &mut nodes);

    assert_eq!(nodes.len(), 1);

    tree.remove_tenant_all(&tenant);
    assert!(!tree.get_tenant_char_count().contains_key("target"));
    assert_eq!(
        tree.match_prefix_with_counts(&format!("z{}", "x".repeat(64)))
            .matched_char_count,
        65
    );
}

#[test]
fn test_remove_tenant_all_falls_back_after_non_prefix_closed_eviction() {
    let tree = Tree::new();
    tree.insert_text("apple", "tenant1");
    tree.insert_text("application", "tenant2");

    // Targeted string eviction can remove an older ancestor before a
    // newer descendant. The optimized purge must detect that shape and
    // fall back to a complete walk.
    tree.evict_by_tenant(&Arc::from("tenant1"), 3 + NODE_WEIGHT);
    tree.remove_tenant_all(&Arc::from("tenant1"));

    assert!(!tree.get_tenant_char_count().contains_key("tenant1"));
    assert!(!tree.get_used_size_per_tenant().contains_key("tenant1"));
    assert_eq!(
        tree.match_prefix_with_counts("application")
            .matched_char_count,
        "application".chars().count()
    );
}

#[test]
fn test_remove_tenant_all_sole_owner_detaches_subtree() {
    let tree = Tree::new();
    // Chain root -> "solo" -> " prefix chain", owned by tenant1 only.
    tree.insert_text("solo", "tenant1");
    tree.insert_text("solo prefix chain", "tenant1");
    assert!(!tree.root.children.is_empty());

    tree.remove_tenant_all(&Arc::from("tenant1"));

    assert!(tree.root.children.is_empty());
    assert!(!tree.get_tenant_char_count().contains_key("tenant1"));
    let r = tree.match_prefix_with_counts("solo prefix chain");
    assert_eq!(r.matched_char_count, 0);
}

/// The size `tenant` holds on nodes the root still reaches (their chars
/// and `NODE_WEIGHT` each): what an eviction can find and subtract.
fn reachable_chars(tree: &Tree, tenant: &str) -> usize {
    fn walk(node: &NodeRef, tenant: &str) -> usize {
        node.children
            .iter()
            .map(|child| {
                let child = child.value();
                let owned = if child.tenant_last_access_time.contains_key(tenant) {
                    child.text.read().char_count() + NODE_WEIGHT
                } else {
                    0
                };
                owned + walk(child, tenant)
            })
            .sum()
    }
    walk(&tree.root, tenant)
}

/// The nodes `text` descends through on node boundaries, root excluded.
fn path_nodes(tree: &Tree, text: &str) -> Vec<NodeRef> {
    let mut nodes = Vec::new();
    let mut current = Arc::clone(&tree.root);
    let mut remaining = text;
    while let Some(first_char) = remaining.chars().next() {
        let child = Arc::clone(current.children.get(&first_char).expect("edge").value());
        let node_text = child.text.read().as_str().to_string();
        assert!(
            remaining.starts_with(&node_text),
            "node {node_text:?} must cover the start of {remaining:?}"
        );
        remaining = &remaining[node_text.len()..];
        nodes.push(Arc::clone(&child));
        current = child;
    }
    nodes
}

/// An eviction between the match and the insert replay that empties a
/// path node also detaches it from its parent. The replay must not credit
/// the inserting tenant for that node or splice the suffix under it:
/// afterwards the tenant's char count equals the chars it holds on nodes
/// the root still reaches (what an eviction can subtract again), and the
/// prompt is cached for it.
#[test]
fn test_match_and_insert_with_detached_path_node_keeps_count_reachable() {
    let tree = Tree::new();
    let prefix = "shared system prompt";
    let w1 = intern_tenant("w1");
    tree.insert_text(prefix, "w1"); // one node; w1 is its only tenant
    assert_eq!(path_nodes(&tree, prefix).len(), 1);

    // The request matches the node in full and falls off it with more
    // text, so the node is both a replayed path node and the fall-off
    // node the suffix is spliced under.
    let text = format!("{prefix}, then a user turn");

    let result = tree.match_and_insert_with(&text, |matched| {
        assert_eq!(matched.matched_char_count, prefix.chars().count());
        assert_eq!(matched.tenant.as_ref(), "w1");
        // Between the match and the replay: evict the whole tree down to
        // nothing. No other tenant owns the node, so the eviction
        // detaches it from the root.
        tree.evict_tenant_by_size(0);
        assert!(
            tree.root.children.is_empty(),
            "the eviction detaches the emptied node"
        );
        assert_eq!(tree.tenant_char_size(&w1), 0);
        Some("w1")
    });
    assert_eq!(result.matched_char_count, prefix.chars().count());

    let reachable = reachable_chars(&tree, "w1");
    assert_eq!(
        tree.tenant_char_size(&w1),
        reachable,
        "w1's count must equal the chars it holds on reachable nodes"
    );
    assert_eq!(tree.total_char_size(), reachable);
    let cached = tree.match_prefix_with_counts(&text);
    assert_eq!(
        cached.matched_char_count,
        text.chars().count(),
        "the prompt must be cached for w1"
    );
    assert_eq!(cached.tenant.as_ref(), "w1");
}

/// The replay passes a path node the tenant already stands on with no look
/// at its edge, and the suffix is spliced below the last of them. An
/// eviction that empties that node between the two steps detaches it, and
/// a suffix spliced under a detached node is counted for the tenant on a
/// node the root does not reach. One thread cannot part the two steps, so
/// what the splice then meets is laid by hand inside `select`: the eviction
/// detaches the node, and the tenant is put back on it as the replay read
/// it. The splice must leave the detached node alone and insert the whole
/// text from the root.
#[test]
fn test_match_and_insert_with_splices_no_suffix_under_a_detached_node() {
    let tree = Tree::new();
    let prefix = "shared system prompt";
    let w1 = intern_tenant("w1");
    tree.insert_text(prefix, "w1");
    let node = path_nodes(&tree, prefix).pop().expect("one node");
    let text = format!("{prefix}, then a user turn");

    tree.match_and_insert_with(&text, |_| {
        tree.evict_tenant_by_size(0);
        assert!(
            tree.root.children.is_empty(),
            "the eviction detaches the emptied node"
        );
        node.tenant_last_access_time.insert(Arc::clone(&w1), 0);
        Some("w1")
    });

    assert!(
        node.children.is_empty(),
        "the suffix hangs under the detached node"
    );
    assert_eq!(
        tree.tenant_char_size(&w1),
        reachable_chars(&tree, "w1"),
        "w1's count must equal the chars it holds on reachable nodes"
    );
    let cached = tree.match_prefix_with_counts(&text);
    assert_eq!(
        cached.matched_char_count,
        text.chars().count(),
        "the prompt must be cached for w1"
    );
}

/// Seeded traffic with an eviction injected between the match and the
/// insert replay of every request (the `select` seam): per-tenant
/// eviction, tree-wide eviction or a tenant purge, on prompts drawn from a
/// small word alphabet so paths share, split and fall empty often. After
/// every request each tenant's count equals the chars it holds on nodes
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
    const WORDS: [&str; 6] = ["aa", "ab", "ac", "ba", "bb", "ca"];
    const WORD_CHARS: usize = 2;
    const MAX_WORDS: u64 = 4;
    const REQUESTS: usize = 2_000;

    let names: Vec<String> = (0..TENANTS).map(|i| format!("w{i}")).collect();
    let tree = Tree::new();
    let mut rng = 0x5EED_u64;
    for request in 0..REQUESTS {
        let words = 1 + (next(&mut rng) % MAX_WORDS) as usize;
        let mut prompt = String::with_capacity(words * WORD_CHARS);
        for _ in 0..words {
            prompt.push_str(WORDS[(next(&mut rng) % WORDS.len() as u64) as usize]);
        }
        let route = &names[(next(&mut rng) % TENANTS as u64) as usize];
        let victim = intern_tenant(&names[(next(&mut rng) % TENANTS as u64) as usize]);
        // Room for none to four nodes of one word.
        let budget = (next(&mut rng) % 5) as usize * (WORD_CHARS + NODE_WEIGHT);
        let eviction = next(&mut rng) % 4;

        tree.match_and_insert_with(&prompt, |_| {
            match eviction {
                0 => tree.evict_by_tenant(&victim, budget),
                1 => tree.evict_tenant_by_size(budget * TENANTS),
                2 => tree.remove_tenant_all(&victim),
                _ => {}
            }
            Some(route.as_str())
        });

        for name in &names {
            assert_eq!(
                tree.tenant_char_size(&intern_tenant(name)),
                reachable_chars(&tree, name),
                "request {request}: {name}'s count vs the chars it holds on reachable nodes"
            );
        }
        assert_eq!(
            tree.total_char_size(),
            tree.get_tenant_char_count().values().sum::<usize>(),
            "request {request}: total vs the per-tenant sum"
        );
        assert_eq!(
            tree.match_prefix_with_counts(&prompt).matched_char_count,
            prompt.chars().count(),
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

// ---- the path hash a mesh delta names ---------------------------------------------------

/// Every node carrying a path hash, with its root-to-node text.
fn hashed_nodes(tree: &Tree) -> Vec<(String, NodeRef)> {
    fn walk(node: &NodeRef, path: &mut String, out: &mut Vec<(String, NodeRef)>) {
        for child in &node.children {
            let child = child.value();
            let edge = child.text.read().as_str().to_string();
            path.push_str(&edge);
            if child.path_hash.load(Ordering::Relaxed) != 0 {
                out.push((path.clone(), Arc::clone(child)));
            }
            walk(child, path, out);
            path.truncate(path.len() - edge.len());
        }
    }
    let mut out = Vec::new();
    if tree.root.path_hash.load(Ordering::Relaxed) != 0 {
        out.push((String::new(), Arc::clone(&tree.root)));
    }
    walk(&tree.root, &mut String::new(), &mut out);
    out
}

/// The lookup's invariant: a node carries a hash iff the map names that node
/// under it, and the hash is the hash of the node's own path.
fn assert_hashes_name_live_nodes(tree: &Tree) {
    let nodes = hashed_nodes(tree);
    assert_eq!(
        tree.hashed.len(),
        nodes.len(),
        "one entry per hashed node, no stale entry"
    );
    for (path, node) in &nodes {
        let hash = node.path_hash.load(Ordering::Relaxed);
        assert_eq!(
            hash,
            crate::hash_node_path(path),
            "the hash is the path's own"
        );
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
    let tree = Tree::new();
    let hash = crate::hash_node_path("hello world");
    tree.insert_text_with_hash("hello world", "t1", hash);
    assert_eq!(tree.hashed_paths(), 1);

    assert!(tree.insert_tenant_by_hash(hash, "t2"));
    assert_eq!(tree.tenant_char_size(&tenant("t2")), 11 + NODE_WEIGHT);
    let matched = tree.match_prefix_with_counts("hello world");
    assert_eq!(matched.matched_char_count, 11);
    assert!(matched.matched_tenants.iter().any(|t| &**t == "t2"));

    assert!(!tree.insert_tenant_by_hash(crate::hash_node_path("hello there"), "t2"));
    assert_eq!(tree.tenant_char_size(&tenant("t2")), 11 + NODE_WEIGHT);
    assert_hashes_name_live_nodes(&tree);
}

#[test]
fn a_plain_insert_records_no_hash() {
    let tree = Tree::new();
    tree.insert_text("hello world", "t1");
    tree.match_and_insert("hello world", "t2");
    tree.match_and_insert_with_hash("hello world", None, |_| Some("t3"));
    assert_eq!(tree.hashed_paths(), 0);
    assert!(!tree.insert_tenant_by_hash(crate::hash_node_path("hello world"), "t4"));
}

#[test]
fn the_fused_walk_records_the_hash_at_the_node_the_path_ends_at() {
    let tree = Tree::new();
    let (a, b, c) = ("hello world", "hello there", "hello");
    let (ha, hb, hc) = (
        crate::hash_node_path(a),
        crate::hash_node_path(b),
        crate::hash_node_path(c),
    );
    // A new leaf; a split with a new branch; a path ending at the split
    // node; a full match of the first leaf; a walk that asked for no hash.
    tree.match_and_insert_with_hash(a, Some(ha), |_| Some("t1"));
    tree.match_and_insert_with_hash(b, Some(hb), |_| Some("t1"));
    tree.match_and_insert_with_hash(c, Some(hc), |_| Some("t1"));
    tree.match_and_insert_with_hash(a, Some(ha), |_| Some("t2"));
    tree.match_and_insert_with_hash(b, None, |_| Some("t2"));
    assert_eq!(tree.hashed_paths(), 3);
    assert_hashes_name_live_nodes(&tree);

    for hash in [ha, hb, hc] {
        assert!(tree.insert_tenant_by_hash(hash, "t3"));
    }
    // "hello" + " " + "world" + "there": the first split lands after the space,
    // the second (for `c`) before it.
    assert_eq!(tree.tenant_char_size(&tenant("t3")), 16 + 4 * NODE_WEIGHT);
}

#[test]
fn a_split_leaves_the_hash_on_the_node_that_keeps_the_path() {
    let tree = Tree::new();
    let hash = crate::hash_node_path("hello world");
    tree.insert_text_with_hash("hello world", "t1", hash);
    // Splits "hello world" into "hello" + " world".
    tree.insert_text("hello there", "t1");
    assert_eq!(tree.hashed_paths(), 1);
    assert!(tree.insert_tenant_by_hash(hash, "t2"));
    assert_eq!(tree.tenant_char_size(&tenant("t2")), 11 + 2 * NODE_WEIGHT);
    assert_hashes_name_live_nodes(&tree);
}

#[test]
fn eviction_forgets_a_hash_with_its_node_oldest_first() {
    let tree = Tree::new();
    let older = crate::hash_node_path("alpha path");
    let newer = crate::hash_node_path("bravo path");
    tree.insert_text_with_hash("alpha path", "t1", older);
    tree.insert_text_with_hash("bravo path", "t1", newer);

    // Room for one of the two ten-char paths: the older leaf goes.
    tree.evict_tenant_by_size(10 + NODE_WEIGHT);
    assert_eq!(tree.hashed_paths(), 1);
    assert!(!tree.insert_tenant_by_hash(older, "t2"));
    assert!(tree.insert_tenant_by_hash(newer, "t2"));
    assert_hashes_name_live_nodes(&tree);

    tree.evict_tenant_by_size(0);
    assert_eq!(tree.hashed_paths(), 0);
    assert!(!tree.insert_tenant_by_hash(newer, "t3"));
}

#[test]
fn a_node_handed_a_second_hash_keeps_the_newer_one_only() {
    // One text ends at one node, so a second hash on a node is the caller's
    // doing here; the rule is the token tree's (two sequences that differ
    // only inside their last page end at one node), kept in the twin.
    let tree = Tree::new();
    let older = crate::hash_node_path("hello world");
    let newer = crate::hash_node_path("hello world?");
    tree.insert_text_with_hash("hello world", "t1", older);
    tree.insert_text_with_hash("hello world", "t1", newer);
    assert_eq!(tree.hashed_paths(), 1);
    assert!(!tree.insert_tenant_by_hash(older, "t2"));
    assert!(tree.insert_tenant_by_hash(newer, "t2"));
    tree.evict_tenant_by_size(0);
    assert_eq!(tree.hashed_paths(), 0);
}

#[test]
fn a_repaired_path_leaves_a_requests_hash_in_place_and_names_an_unnamed_node() {
    // The token tree's rule, kept in the twin: a repair never displaces the
    // hash a request recorded at the node, and names a node that has none.
    let tree = Tree::new();
    let request = crate::hash_node_path("hello world?");
    let repair = crate::hash_node_path("hello world");
    tree.insert_text_with_hash("hello world", "t1", request);
    tree.insert_text_with_hash_unless_named("hello world", "t2", repair);
    assert_eq!(tree.hashed_paths(), 1);
    assert_eq!(tree.tenant_char_size(&tenant("t2")), 11 + NODE_WEIGHT);
    assert!(tree.insert_tenant_by_hash(request, "t3"));
    assert!(!tree.insert_tenant_by_hash(repair, "t3"));

    tree.insert_text("other text", "t1");
    tree.insert_text_with_hash_unless_named(
        "other text",
        "t2",
        crate::hash_node_path("other text"),
    );
    assert_eq!(tree.hashed_paths(), 2);
    assert!(tree.insert_tenant_by_hash(crate::hash_node_path("other text"), "t3"));
}

#[test]
fn a_repair_that_loses_the_claim_to_the_same_hash_keeps_the_shared_entry() {
    // The token tree's interleaving, kept in the twin: the request names the
    // node (insert, swap 0 -> h), then the repair's claim loses the exchange
    // to h itself; the shared entry stays. Lost to a different hash, the
    // repair's entry goes.
    let tree = Tree::new();
    let hash = crate::hash_node_path("hello world");
    tree.insert_text_with_hash("hello world", "t1", hash);
    let (_, node) = hashed_nodes(&tree)
        .pop()
        .expect("the request named the node");
    tree.claim_unless_named(&node, hash);
    assert_eq!(tree.hashed_paths(), 1);
    assert!(tree.insert_tenant_by_hash(hash, "t2"));
    assert_hashes_name_live_nodes(&tree);

    let other = crate::hash_node_path("other text");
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
    let tree = Tree::new();
    tree.insert_text_with_hash("hello", "t1", crate::hash_node_path("hello"));
    tree.hashed.insert(7, Weak::new());
    assert_eq!(tree.hashed_paths(), 2);
    tree.evict_tenant_by_size(0);
    assert_eq!(tree.hashed_paths(), 0);
    assert_hashes_name_live_nodes(&tree);
}

#[test]
fn a_working_set_within_the_budget_keeps_every_hash() {
    let tree = Tree::new();
    let paths: Vec<String> = (0..20)
        .map(|i| format!("conversation {i}: {}", "x".repeat(50)))
        .collect();
    for path in &paths {
        tree.insert_text_with_hash(path, "t1", crate::hash_node_path(path));
    }
    tree.evict_tenant_by_size(tree.total_char_size());
    assert_eq!(tree.hashed_paths(), 20);
    for path in &paths {
        assert!(tree.insert_tenant_by_hash(crate::hash_node_path(path), "t2"));
    }
    assert_hashes_name_live_nodes(&tree);
}

#[test]
fn re_inserting_a_path_keeps_one_entry() {
    let tree = Tree::new();
    let hash = crate::hash_node_path("same text");
    for who in ["t1", "t2", "t1"] {
        tree.insert_text_with_hash("same text", who, hash);
    }
    assert!(tree.insert_tenant_by_hash(hash, "t3"));
    assert!(tree.insert_tenant_by_hash(hash, "t3"));
    assert_eq!(tree.hashed_paths(), 1);
    assert_eq!(tree.tenant_char_size(&tenant("t3")), 9 + NODE_WEIGHT);
    assert_hashes_name_live_nodes(&tree);
}

#[test]
fn a_multi_byte_path_reads_back_as_its_own_text() {
    let tree = Tree::new();
    let (a, b) = ("héllo wörld ✓", "héllo wörms ✗");
    tree.insert_text_with_hash(a, "t1", crate::hash_node_path(a));
    // The split lands inside multi-byte text.
    tree.insert_text_with_hash(b, "t1", crate::hash_node_path(b));
    assert!(tree.insert_tenant_by_hash(crate::hash_node_path(a), "t2"));
    // The split left `a` on two nodes.
    assert_eq!(
        tree.tenant_char_size(&tenant("t2")),
        a.chars().count() + 2 * NODE_WEIGHT
    );
    let matched = tree.match_prefix_with_counts(a);
    assert_eq!(matched.matched_char_count, a.chars().count());
    assert!(matched.matched_tenants.iter().any(|t| &**t == "t2"));
    assert_hashes_name_live_nodes(&tree);
}

#[test]
fn removing_a_tenant_everywhere_forgets_the_hashes_of_the_nodes_it_empties() {
    let tree = Tree::new();
    tree.insert_text_with_hash("only mine", "t1", crate::hash_node_path("only mine"));
    tree.insert_text_with_hash("shared text", "t1", crate::hash_node_path("shared text"));
    tree.insert_text("shared text", "t2");
    tree.remove_tenant_all(&tenant("t1"));
    assert_eq!(tree.hashed_paths(), 1);
    assert!(!tree.insert_tenant_by_hash(crate::hash_node_path("only mine"), "t3"));
    assert!(tree.insert_tenant_by_hash(crate::hash_node_path("shared text"), "t3"));
    assert_hashes_name_live_nodes(&tree);
    tree.clear();
    assert_eq!(tree.hashed_paths(), 0);
}

#[test]
fn hashes_name_live_nodes_through_random_inserts_and_evictions() {
    // 20,000 operations over conversation-shaped texts (prefixes shared
    // within a conversation, heads shared across): hashed and plain inserts,
    // lookups by hash and budget evictions. After every eviction the map
    // names exactly the live hashed nodes, and a hash that resolves names a
    // text the tree then matches in full.
    use rand::{rngs::StdRng, RngExt, SeedableRng};
    let mut rng = StdRng::seed_from_u64(1377);
    let heads = ["alpha", "beta", "gamma", "delta"];
    let mut pool: Vec<String> = Vec::new();
    for conversation in 0..60 {
        let mut text = String::new();
        for turn in 0..5 {
            let words = "w".repeat(1 + (conversation * 7 + turn) % 40);
            text.push_str(&format!(
                "{} turn {turn} of {conversation}: {words} ",
                heads[conversation % 4]
            ));
            pool.push(text.clone());
        }
    }
    let tenants = ["t1", "t2", "t3", "t4"];
    let tree = Tree::new();
    for _ in 0..20_000 {
        let text = &pool[rng.random_range(0..pool.len())];
        let who = tenants[rng.random_range(0..tenants.len())];
        match rng.random_range(0..10) {
            0 => {
                tree.evict_tenant_by_size(rng.random_range(0..4_000));
                assert_hashes_name_live_nodes(&tree);
            }
            1 | 2 => {
                if tree.insert_tenant_by_hash(crate::hash_node_path(text), who) {
                    assert_eq!(
                        tree.match_prefix_with_counts(text).matched_char_count,
                        text.chars().count()
                    );
                }
            }
            3 => tree.insert_text(text, who),
            4..=6 => tree.insert_text_with_hash(text, who, crate::hash_node_path(text)),
            _ => {
                tree.match_and_insert_with_hash(text, Some(crate::hash_node_path(text)), |_| {
                    Some(who)
                });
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
fn the_empty_text_names_nothing() {
    // The empty text ends at the root, which every tenant holds: a request
    // that hashes it and a repair page's root entry record nothing, and the
    // hash resolves to no node. The token tree's rule for a sequence under
    // one page, kept in the twin.
    let tree = Tree::new();
    let empty = crate::hash_node_path("");
    tree.insert_text_with_hash("", "t1", empty);
    tree.insert_text_with_hash_unless_named("", "t1", empty);
    tree.match_and_insert_with_hash("", Some(empty), |_| Some("t1"));
    assert_eq!(tree.hashed_paths(), 0);
    assert!(!tree.insert_tenant_by_hash(empty, "t2"));

    let named = crate::hash_node_path("hello world");
    tree.insert_text_with_hash("hello world", "t1", named);
    assert_eq!(tree.hashed_paths(), 1);
    assert!(tree.insert_tenant_by_hash(named, "t2"));
    assert_hashes_name_live_nodes(&tree);
}

/// The byte-wise scan the block scan replaced: the oracle of the two tests
/// below.
fn byte_wise_prefix(a: &[u8], b: &[u8]) -> usize {
    a.iter()
        .zip(b)
        .position(|(x, y)| x != y)
        .unwrap_or_else(|| a.len().min(b.len()))
}

#[test]
fn the_block_scan_counts_the_bytes_the_byte_wise_scan_counted() {
    // Every pair of lengths up to five words, equal and one a prefix of the
    // other, and a difference at every byte of every such pair: the difference
    // falls on each side of every word edge and inside the tail under one word.
    let text: Vec<u8> = (0..40u8).map(|i| b'a' + i % 26).collect();
    assert_scan_is_byte_wise(&text, 0..=text.len());
}

/// Every pair of the lengths, equal and one a prefix of the other, counts as
/// the byte-wise scan counts, and a difference written at every byte of every
/// such pair is found there, in both orders.
fn assert_scan_is_byte_wise(text: &[u8], lengths: impl Iterator<Item = usize> + Clone) {
    for len_a in lengths.clone() {
        for len_b in lengths.clone() {
            let (a, b) = (&text[..len_a], &text[..len_b]);
            assert_eq!(
                common_byte_prefix(a, b),
                byte_wise_prefix(a, b),
                "{len_a} {len_b}"
            );
            for at in 0..len_a.min(len_b) {
                let mut b = b.to_vec();
                b[at] = b'#';
                assert_eq!(common_byte_prefix(a, &b), at, "{len_a} {len_b} {at}");
                assert_eq!(common_byte_prefix(&b, a), at, "{len_a} {len_b} {at}");
            }
        }
    }
}

#[test]
fn the_scans_count_whole_characters_around_the_word_edges() {
    // Two-, three- and four-byte characters after a lead of up to a word of
    // ASCII, so one of them straddles each eight-byte edge; the other text
    // differs at every character, by a character that shares its first bytes
    // (the difference inside a character), by one of another width, or by
    // ending there (a prefix). The character count and the byte offset are the
    // character-wise walk's, in both argument orders.
    // The near character differs in the last byte (the three first cases),
    // in the second byte of a three- and a four-byte character, and in the
    // third byte of a four-byte character: every byte position of a
    // character where the scan can stop.
    let cases: [(char, char, char); 6] = [
        ('é', 'è', 'z'),
        ('中', '丮', 'é'),
        ('😀', '😁', '中'),
        ('中', '乐', 'é'),
        ('😀', '𐀀', '中'),
        ('😀', '🙀', '中'),
    ];
    for (wide, near, other) in cases {
        for lead in 0..=8 {
            for count in 0..=12 {
                let a: Vec<char> = std::iter::repeat_n('a', lead)
                    .chain(std::iter::repeat_n(wide, count))
                    .collect();
                for at in 0..=a.len() {
                    for replacement in [Some(near), Some(other), None] {
                        let mut b = a.clone();
                        match replacement {
                            Some(c) if at < b.len() => b[at] = c,
                            Some(_) => {}
                            None => b.truncate(at),
                        }
                        let (a, b): (String, String) = (a.iter().collect(), b.iter().collect());
                        let chars = a.chars().zip(b.chars()).take_while(|(x, y)| x == y).count();
                        let bytes: usize = a.chars().take(chars).map(char::len_utf8).sum();
                        let case =
                            format!("{wide:?} lead {lead} count {count} at {at} {replacement:?}");
                        assert_eq!(shared_prefix_count(&a, &b), chars, "{case}");
                        assert_eq!(shared_prefix_count(&b, &a), chars, "{case}");
                        assert_eq!(shared_prefix_len(&a, &b), (chars, bytes), "{case}");
                        assert_eq!(shared_prefix_len(&b, &a), (chars, bytes), "{case}");
                    }
                }
            }
        }
    }
}

#[test]
fn the_match_counts_the_input_on_every_way_a_walk_stops() {
    // The input's character count is what the walk advanced past plus the
    // remainder, on every way a match stops: a hit through several nodes
    // (the remainder empty), a stop inside a node's text, an input that runs
    // past a leaf, a miss at the root and a miss below a full match, the
    // empty input; in one-, two-, three- and four-byte characters. The
    // oracle is the input's own count and, for the matched count, the longest
    // common prefix with any inserted text.
    let tree = Tree::new();
    let texts = [
        "hello world",
        "hello there",
        "help me",
        "héllo wörld",
        "héllo wörlds",
        "你好世界呀",
        "你好世界吗",
        "😀😀😁 face",
        "😀😀😂 face",
    ];
    for (i, text) in texts.iter().enumerate() {
        tree.insert_text(text, &format!("tenant-{i}"));
    }
    let probes = [
        "hello world",
        "hello",
        "hel",
        "hello worlds and more",
        "goodbye",
        "hello worse",
        "héllo wörld",
        "héllo wö",
        "héllo wörldly",
        "héllo w0rld",
        "h",
        "",
        "你好世界呀",
        "你好",
        "你好世界呀呀",
        "你好世",
        "你不好",
        "😀😀😁 face",
        "😀😀",
        "😀😀😁 faces",
        "😀😀🙂",
        "😀",
    ];
    for probe in probes {
        let result = tree.match_prefix_with_counts(probe);
        let longest_common_prefix = texts
            .iter()
            .map(|text| {
                text.chars()
                    .zip(probe.chars())
                    .take_while(|(a, b)| a == b)
                    .count()
            })
            .max()
            .unwrap();
        assert_eq!(result.input_char_count, probe.chars().count(), "{probe:?}");
        assert_eq!(
            result.matched_char_count, longest_common_prefix,
            "{probe:?}"
        );
    }
}

#[test]
fn the_walks_advance_to_the_character_boundary_the_scan_found() {
    // Entries that end on two-, three- and four-byte characters after a lead
    // of up to a word of ASCII, so the advance past an entry lands on a
    // boundary at and across the eight-byte edges; a second entry splits
    // after the wide run and a third inside it. The insert descent, the
    // routing match and the per-tenant match advance by the byte offset the
    // scan found: the matched counts, the tenants and the entries' texts read
    // back as the character-wise advance gave them, and a re-insert of the
    // first entry under a new tenant descends through full matches only.
    for (wide, near) in [('é', 'è'), ('中', '丮'), ('😀', '😁')] {
        for lead in 0..=8 {
            for count in 1..=10 {
                let tree = Tree::new();
                let head: String = std::iter::repeat_n('a', lead)
                    .chain(std::iter::repeat_n(wide, count))
                    .collect();
                let first = format!("{head}-first");
                let second = format!("{head}-second");
                let mut inside: Vec<char> = head.chars().collect();
                *inside.last_mut().unwrap() = near;
                let inside: String = inside.into_iter().collect();
                tree.insert_text(&first, "t1");
                tree.insert_text(&second, "t2");
                tree.insert_text(&inside, "t3");
                let head_chars = lead + count;
                let case = format!("{wide:?} lead {lead} count {count}");

                let result = tree.match_prefix_with_counts(&first);
                assert_eq!(result.matched_char_count, head_chars + 6, "{case}");
                assert_eq!(result.input_char_count, head_chars + 6, "{case}");
                assert_eq!(result.tenant.as_ref(), "t1", "{case}");
                let result = tree.match_prefix_with_counts(&format!("{head}-sec"));
                assert_eq!(result.matched_char_count, head_chars + 4, "{case}");
                assert_eq!(result.input_char_count, head_chars + 4, "{case}");
                let result = tree.match_prefix_with_counts(&inside);
                assert_eq!(result.matched_char_count, head_chars, "{case}");
                assert_eq!(result.tenant.as_ref(), "t3", "{case}");
                let result = tree.match_prefix_with_counts(&head);
                assert_eq!(result.matched_char_count, head_chars, "{case}");
                assert_eq!(result.input_char_count, head_chars, "{case}");

                assert_eq!(tree.prefix_match_tenant(&second, "t2"), second, "{case}");
                assert_eq!(tree.prefix_match_tenant(&first, "t1"), first, "{case}");
                assert_eq!(tree.prefix_match_tenant(&inside, "t3"), inside, "{case}");

                // A re-insert descends through full matches only: the common
                // prefix (when the head has more than one character), the last
                // wide character with the dash, and the leaf.
                tree.insert_text(&first, "t4");
                assert_eq!(tree.prefix_match_tenant(&first, "t4"), first, "{case}");

                let mut paths: Vec<String> = tree.iter_entries().map(|(path, _)| path).collect();
                paths.sort();
                let common: String = head.chars().take(head_chars - 1).collect();
                let shared = format!("{head}-");
                let mut expected: Vec<String> =
                    vec![String::new(), common, shared, first, second, inside];
                expected.sort();
                expected.dedup();
                assert_eq!(paths, expected, "{case}");
            }
        }
    }
}

#[test]
fn the_block_scan_skips_whole_chunks_and_finds_the_byte_after_them() {
    // Lengths at and beyond the 32- and 64-byte edges (both operands, equal and
    // one a prefix of the other) and a difference at every byte of every such
    // pair: the difference falls inside the first chunk, exactly on a chunk
    // edge, after whole chunks, and in the words and the tail after the last
    // chunk. The count is the byte-wise scan's, in both orders.
    let text: Vec<u8> = (0..200u8).map(|i| b'a' + i % 26).collect();
    let lengths = [
        0, 1, 7, 8, 9, 31, 32, 33, 40, 63, 64, 65, 72, 95, 96, 97, 127, 128, 129, 136, 191, 192,
        193, 200,
    ];
    assert_scan_is_byte_wise(&text, lengths.into_iter());
}

/// A purge by name beside the writes of its own tenant leaves no text
/// standing that the tenant's count lacks. One writer inserts text after
/// text for the tenant, each under a first char of its own. The purge runs
/// each time the tenant holds 500 texts, so its removals take long enough
/// for whole inserts to fall between its walk and its end, and it is
/// repeated until 50 texts were written beside one purge. A count dropped
/// whole behind the removals erased the count of every such text.
#[test]
fn test_remove_tenant_all_beside_inserts_keeps_texts_counted() {
    let tree = Tree::new();
    let purged = tenant("tenant1");
    let written = AtomicUsize::new(0);
    let done = AtomicBool::new(false);
    let tail = "x".repeat(63);
    thread::scope(|scope| {
        scope.spawn(|| {
            // The supplementary planes: a million chars, none a surrogate.
            for first in (0x1_0000..0x10_0000).filter_map(char::from_u32) {
                if done.load(Ordering::Relaxed) {
                    break;
                }
                tree.match_and_insert(&format!("{first}{tail}"), "tenant1");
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
            if tree.tenant_char_size(&purged) < 500 * (64 + NODE_WEIGHT) {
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

    // At rest. The root's own entry is no text and counts no weight; every
    // other entry is one text on a node of its own.
    let standing: usize = tree
        .iter_entries()
        .filter(|(text, _)| !text.is_empty())
        .map(|(text, _)| text.chars().count() + NODE_WEIGHT)
        .sum();
    let counted = tree.tenant_char_size(&purged);
    assert!(
        counted >= standing,
        "{standing} stand in the tree, {counted} are counted"
    );
}

/// A removal beside a split debits what the tenant held on the node when
/// its ownership left. The purge's step for one node runs here by hand: its
/// helper, then the debit. A second tenant's insert splits the node, and a
/// read guard of the test's parks that split ahead of its `text` write
/// section. A waiting writer holds every later reader off, so the helper's
/// read of the length runs behind the split. A helper that took the
/// ownership ahead of the guard debited the suffix alone: the split's clone
/// no longer named the tenant, and its prefix stayed counted with no node
/// behind it, past every later purge. Under one guard the helper waits, the
/// new prefix node keeps the tenant with its count, and the tenant's next
/// purge takes both.
#[test]
fn a_removal_beside_a_split_leaves_no_count_without_a_node() {
    let tree = Tree::new();
    let purged = tenant("tenant1");
    tree.insert_text("aaaaaaaabbbbbbbb", "tenant1");
    let node = Arc::clone(tree.root.children.iter().next().unwrap().value());
    let entered = AtomicBool::new(false);
    let until = Instant::now() + Duration::from_secs(60);

    thread::scope(|scope| {
        let held = node.text.read();
        scope.spawn(|| tree.insert_text("aaaaaaaa", "tenant2"));
        while node.text.try_read().is_some() {
            assert!(Instant::now() < until, "the split never asked to write");
            thread::yield_now();
        }
        scope.spawn(|| {
            entered.store(true, Ordering::Relaxed);
            let taken = tree.remove_tenant_from_node(&node, &purged);
            tree.sub_tenant_chars(&purged, taken);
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

    // The split ran: the node keeps its second half alone.
    assert_eq!(node.text.read().char_count(), 8);
    tree.remove_tenant_all(&purged);
    assert!(
        !tree.tenant_char_count.contains_key("tenant1"),
        "{} chars are counted for a tenant no node names",
        tree.tenant_char_size(&purged)
    );
}

/// An insert that diverges inside an edge splits it at the byte index its
/// compare found: the edge is not walked a second time, char by char, under
/// the parent's entry guard. Both texts read back whole behind the split, in
/// one-byte and in three-byte characters.
#[test]
fn an_insert_splits_an_edge_without_walking_it() {
    for unit in ["a", "\u{4e2d}"] {
        let tree = Tree::new();
        let long = unit.repeat(4096);
        tree.insert_text(&long, "tenant1");
        let mut fork = unit.repeat(2048);
        fork.push('b');

        SPLIT_WALK_CHARS.set(0);
        let found = tree.match_and_insert(&fork, "tenant2");
        assert_eq!(found.matched_char_count, 2048, "unit {unit:?}");
        assert_eq!(
            SPLIT_WALK_CHARS.get(),
            0,
            "the split of a {unit:?} edge walked its chars to find the cut"
        );

        assert_eq!(
            tree.match_prefix_with_counts(&long).matched_char_count,
            4096
        );
        assert_eq!(
            tree.match_prefix_with_counts(&fork).matched_char_count,
            2049
        );
    }
}

/// The two root rows of a tenant are ensure-present: a new tenant takes both, and a tenant that
/// holds them writes neither again, by the plain insert and by the fused match and insert.
#[test]
fn test_present_tenant_writes_no_root_row() {
    let written = || crate::common::TENANT_ROW_WRITES.with(|writes| writes.get());
    let tree = Tree::new();
    let text = "one text long enough to stand as a path of the tree";
    let before = written();

    tree.insert_text(text, "row-count-tenant-a");
    assert_eq!(
        written() - before,
        2,
        "a new tenant takes its two root rows"
    );
    tree.insert_text(text, "row-count-tenant-a");
    assert_eq!(
        written() - before,
        2,
        "the plain insert of a present tenant writes no row"
    );
    tree.match_and_insert(text, "row-count-tenant-a");
    assert_eq!(
        written() - before,
        2,
        "the fused insert of a present tenant writes no row"
    );
    tree.match_and_insert(text, "row-count-tenant-b");
    assert_eq!(
        written() - before,
        4,
        "the fused insert of a new tenant takes its two rows"
    );
    tree.insert_text(text, "row-count-tenant-b");
    assert_eq!(
        written() - before,
        4,
        "a tenant the fused insert entered writes no row again"
    );
}

#[test]
fn dropping_the_tree_leaves_a_held_entry_its_children() {
    let tree = Tree::new();
    for text in ["aaa", "aa", "a"] {
        tree.insert_text(text, "w0");
    }
    let first = Arc::clone(tree.root.children.get(&'a').unwrap().value());
    let middle = Arc::clone(first.children.get(&'a').unwrap().value());
    drop(first);
    let leaf = Arc::downgrade(middle.children.get(&'a').unwrap().value());

    drop(tree);
    assert_eq!(middle.children.len(), 1, "a held entry keeps its children");
    assert!(leaf.upgrade().is_some());

    drop(middle);
    assert!(leaf.upgrade().is_none(), "the last owner frees the rest");
}

#[test]
fn entry_by_hash_returns_path_and_tenants_for_live_hash() {
    let tree = Tree::new();
    let text = "hello prefix path";
    let hash = crate::hash_node_path(text);
    assert!(tree.entry_by_hash(0).is_none());
    assert!(tree.entry_by_hash(hash).is_none());

    tree.insert_text_with_hash(text, "http://w1:8000", hash);
    // Split the hashed leaf; read-path reconstruction still resolves `"hello prefix path"`.
    tree.insert_text("hello other path", "http://w2:8000");

    let (found_text, tenants) = tree.entry_by_hash(hash).expect("hashed path exists");
    assert_eq!(found_text, text);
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
    tree.insert_text_with_hash("cleared path", "http://w3:8000", 77);
    assert!(tree.entry_by_hash(77).is_some());
    tree.clear();
    assert!(tree.entry_by_hash(77).is_none());
}

#[test]
fn path_from_root_status_distinguishes_live_detached_replaced_and_retry_exhausted() {
    let tree = Tree::new();
    tree.insert_text("alpha", "t1");
    let leaf = Arc::clone(tree.root.children.get(&'a').unwrap().value());
    assert_eq!(
        path_from_root_status(&tree.root, &leaf, &tree.active_merges, &tree.merge_epoch),
        PathLookup::Found("alpha".to_string())
    );

    // Concurrent split keeps `leaf` reachable through its new split parent.
    tree.insert_text("alps", "t2");
    assert_eq!(
        path_from_root_status(&tree.root, &leaf, &tree.active_merges, &tree.merge_epoch),
        PathLookup::Found("alpha".to_string())
    );

    // Replacing the root slot detaches the previous child with `same_link == true`.
    let old_split = Arc::clone(tree.root.children.get(&'a').unwrap().value());
    let replacement = Arc::new(Node {
        children: new_children_map(),
        text: RwLock::new(NodeText::new("apex".to_string())),
        tenant_last_access_time: new_tenant_map(),
        parent: RwLock::new(Some(Arc::downgrade(&tree.root))),
        last_tenant: RwLock::new(None),
        path_hash: AtomicU64::new(0),
    });
    tree.root.children.insert('a', replacement);
    assert_eq!(
        path_from_root_status(
            &tree.root,
            &old_split,
            &tree.active_merges,
            &tree.merge_epoch
        ),
        PathLookup::Detached
    );
    assert_eq!(
        path_from_root_status(&tree.root, &leaf, &tree.active_merges, &tree.merge_epoch),
        PathLookup::Detached
    );

    // Retry exhaustion during parked frame revalidation must keep the frame
    // intact and validate queued siblings individually instead of popping them.
    let iter_tree = Tree::new();
    iter_tree.insert_text("alpha/first", "t1");
    iter_tree.insert_text("alpha/second", "t2");
    let mut iter = iter_tree.iter_entries();
    for (path, _) in iter.by_ref() {
        if path == "alpha/first" {
            break;
        }
    }
    iter_tree.merge_tree(&Tree::new());
    PATH_LOOKUP_RETRY_OVERRIDE.with(|cell| cell.set(Some(0)));
    let remaining: Vec<String> = iter.map(|(p, _)| p).collect();
    assert_eq!(
        remaining,
        vec!["alpha/second"],
        "retry exhaustion on parked frame revalidation must not discard queued live siblings"
    );
}

#[test]
fn path_from_root_status_does_not_confirm_detach_while_merge_is_active() {
    let tree = Tree::new();
    tree.insert_text("alpha", "t1");
    let leaf = Arc::clone(tree.root.children.get(&'a').unwrap().value());
    // Simulate a merge Case 3 split between reparenting `leaf` to `split_node`
    // and inserting `leaf` into `split_node.children`: `same_link` is true
    // while `active_merges > 0`, so lookup must report `RetryExhausted` rather
    // than falsely confirming `Detached`.
    let split_node = Arc::new(Node {
        children: new_children_map(),
        text: RwLock::new(NodeText::new("al".to_string())),
        tenant_last_access_time: new_tenant_map(),
        parent: RwLock::new(Some(Arc::downgrade(&tree.root))),
        last_tenant: RwLock::new(None),
        path_hash: AtomicU64::new(0),
    });
    *leaf.parent.write() = Some(Arc::downgrade(&split_node));
    *leaf.text.write() = NodeText::new("pha".to_string());

    tree.active_merges.fetch_add(1, Ordering::AcqRel);
    PATH_LOOKUP_RETRY_OVERRIDE.with(|cell| cell.set(Some(1)));
    assert_eq!(
        path_from_root_status(&tree.root, &leaf, &tree.active_merges, &tree.merge_epoch),
        PathLookup::RetryExhausted,
        "a half-linked merge split must not be confirmed detached while a merge is active"
    );
    tree.active_merges.fetch_sub(1, Ordering::AcqRel);
    assert_eq!(
        path_from_root_status(&tree.root, &leaf, &tree.active_merges, &tree.merge_epoch),
        PathLookup::Detached
    );
}

fn assert_reciprocal_merge_result(a: &Tree, b: &Tree) {
    assert_eq!(a.match_prefix_with_counts("ab").matched_char_count, 2);
    assert_eq!(b.match_prefix_with_counts("ab").matched_char_count, 2);
    let a_counts = a.get_tenant_char_count();
    let b_counts = b.get_tenant_char_count();
    assert_eq!(a_counts, a.get_used_size_per_tenant());
    assert_eq!(b_counts, b.get_used_size_per_tenant());
    for i in 0..8 {
        assert_eq!(
            a_counts.get(&format!("ta-{i}")),
            Some(&(3 + 3 * NODE_WEIGHT))
        );
        assert_eq!(
            a_counts.get(&format!("tb-{i}")),
            Some(&(2 + 2 * NODE_WEIGHT))
        );
        assert_eq!(
            b_counts.get(&format!("ta-{i}")),
            Some(&(3 + 3 * NODE_WEIGHT))
        );
        assert_eq!(
            b_counts.get(&format!("tb-{i}")),
            Some(&(2 + 2 * NODE_WEIGHT))
        );
    }
    for (name, tree, counts) in [("a", a, &a_counts), ("b", b, &b_counts)] {
        let mut snap = tree.snapshot();
        assert!(
            snap.nodes.iter().skip(1).all(|n| !n.edge.is_empty()),
            "tree `{name}` has an empty non-root edge: {:?}",
            snap.nodes
        );
        let restored = Tree::from_snapshot(&snap);
        let mut round_tripped = restored.snapshot();
        for node in &mut snap.nodes {
            node.tenants.sort();
        }
        for node in &mut round_tripped.nodes {
            node.tenants.sort();
        }
        assert_eq!(round_tripped, snap);
        assert_eq!(restored.get_tenant_char_count(), *counts);
        assert_eq!(restored.total_char_size(), tree.total_char_size());
    }
}

fn wait_until(cond: impl Fn() -> bool) -> bool {
    let deadline = Instant::now() + Duration::from_secs(10);
    while !cond() {
        if Instant::now() >= deadline {
            return false;
        }
        thread::yield_now();
    }
    true
}

#[test]
fn merge_tree_reciprocal_concurrent_merges_do_not_deadlock() {
    let build_pair = || {
        let a = Arc::new(Tree::new());
        let b = Arc::new(Tree::new());
        for i in 0..8 {
            let ta = format!("ta-{i}");
            let tb = format!("tb-{i}");
            a.insert_text("ab", &ta);
            a.insert_text("ax", &ta);
            b.insert_text("ab", &tb);
        }
        (a, b)
    };
    let wait_both = |rx: &mpsc::Receiver<&'static str>| {
        let deadline = Instant::now() + Duration::from_secs(10);
        for _ in 0..2 {
            let remaining = deadline.saturating_duration_since(Instant::now());
            rx.recv_timeout(remaining)
                .expect("reciprocal merge timed out (possible deadlock)");
        }
    };

    {
        let (a, b) = build_pair();
        let b_ab = Arc::clone(b.root.children.get(&'a').unwrap().value());
        let (tx, rx) = mpsc::channel();
        let hold_b_ab = b_ab.text.write();

        let h2 = {
            let (a, b, tx) = (Arc::clone(&a), Arc::clone(&b), tx.clone());
            thread::spawn(move || {
                b.merge_tree(&a);
                let _ = tx.send("b->a");
            })
        };
        if !wait_until(|| b.root.children.try_get(&'a').is_locked()) {
            drop(hold_b_ab);
            panic!("b.merge_tree(&a) never parked on Case 3 split entry");
        }

        let h1 = {
            let (a, b) = (Arc::clone(&a), Arc::clone(&b));
            thread::spawn(move || {
                a.merge_tree(&b);
                let _ = tx.send("a->b");
            })
        };

        drop(hold_b_ab);
        wait_both(&rx);
        h1.join().expect("a.merge_tree(&b) panicked");
        h2.join().expect("b.merge_tree(&a) panicked");
        assert_reciprocal_merge_result(&a, &b);
    }

    {
        let (a, b) = build_pair();
        let a_a = Arc::clone(a.root.children.get(&'a').unwrap().value());
        let a_b = Arc::clone(a_a.children.get(&'b').unwrap().value());
        let (tx, rx) = mpsc::channel();
        let hold_a_b = a_b.text.write();

        let h1 = {
            let (a, b, tx) = (Arc::clone(&a), Arc::clone(&b), tx.clone());
            thread::spawn(move || {
                a.merge_tree(&b);
                let _ = tx.send("a->b");
            })
        };
        if !wait_until(|| {
            a_a.tenant_last_access_time.contains_key("tb-0")
                && a_a.children.try_get(&'b').is_locked()
        }) {
            drop(hold_a_b);
            panic!("a.merge_tree(&b) never parked on Case 2 remainder");
        }

        let h2 = {
            let (a, b) = (Arc::clone(&a), Arc::clone(&b));
            thread::spawn(move || {
                b.merge_tree(&a);
                let _ = tx.send("b->a");
            })
        };

        drop(hold_a_b);
        wait_both(&rx);
        h1.join().expect("a.merge_tree(&b) panicked");
        h2.join().expect("b.merge_tree(&a) panicked");
        assert_reciprocal_merge_result(&a, &b);
    }

    for _ in 0..64 {
        let (a, b) = build_pair();
        let start = Arc::new(Barrier::new(2));
        let (tx, rx) = mpsc::channel();
        let h1 = {
            let (a, b, start, tx) = (
                Arc::clone(&a),
                Arc::clone(&b),
                Arc::clone(&start),
                tx.clone(),
            );
            thread::spawn(move || {
                start.wait();
                a.merge_tree(&b);
                let _ = tx.send("a->b");
            })
        };
        let h2 = {
            let (a, b, start) = (Arc::clone(&a), Arc::clone(&b), Arc::clone(&start));
            thread::spawn(move || {
                start.wait();
                b.merge_tree(&a);
                let _ = tx.send("b->a");
            })
        };

        wait_both(&rx);
        h1.join().expect("a.merge_tree(&b) panicked");
        h2.join().expect("b.merge_tree(&a) panicked");
        assert_reciprocal_merge_result(&a, &b);
    }
}

#[test]
fn merge_tree_case2_remainder_uses_consistent_tenant_snapshot() {
    // Disjoint graft below a Case 2 prefix: a concurrent insert on `remote`
    // after prefix `a` merges must not leak `t2` onto `b` or grafted `c`.
    {
        let local = Tree::new();
        local.insert_text("ab", "t0");
        local.insert_text("ax", "t0");
        local.insert_text("aby", "t0");

        let remote = Tree::new();
        remote.insert_text("abc", "t1");

        let local_a = Arc::clone(local.root.children.get(&'a').unwrap().value());
        let local_b = Arc::clone(local_a.children.get(&'b').unwrap().value());

        thread::scope(|scope| {
            let held = local_b.text.write();
            scope.spawn(|| local.merge_tree(&remote));

            let until = Instant::now() + Duration::from_secs(10);
            while !local_a.tenant_last_access_time.contains_key("t1") {
                if Instant::now() >= until {
                    drop(held);
                    panic!("merge never reached prefix node `a`");
                }
                thread::yield_now();
            }

            remote.insert_text("abc", "t2");
            drop(held);
        });

        let local_c = Arc::clone(local_b.children.get(&'c').unwrap().value());
        for (name, node) in [("a", &local_a), ("b", &local_b), ("c", &local_c)] {
            assert!(
                node.tenant_last_access_time.contains_key("t1"),
                "fragment `{name}` must contain snapped tenant t1"
            );
            assert!(
                !node.tenant_last_access_time.contains_key("t2"),
                "fragment `{name}` must not observe post-snapshot tenant t2"
            );
        }
        assert_eq!(local_c.last_tenant.read().as_deref(), Some("t1"));
        assert_eq!(
            local.get_tenant_char_count(),
            local.get_used_size_per_tenant()
        );
    }

    // Case 3 split below a Case 2 prefix: both the split node `c` and the
    // cloned remainder `d` must use the same tenant snapshot as `a` and `b`.
    {
        let local = Tree::new();
        local.insert_text("abcx", "t0");
        local.insert_text("ax", "t0");
        local.insert_text("aby", "t0");

        let remote = Tree::new();
        remote.insert_text("abcd", "t1");

        let local_a = Arc::clone(local.root.children.get(&'a').unwrap().value());
        let local_b = Arc::clone(local_a.children.get(&'b').unwrap().value());

        thread::scope(|scope| {
            let held = local_b.text.write();
            scope.spawn(|| local.merge_tree(&remote));

            let until = Instant::now() + Duration::from_secs(10);
            while !local_a.tenant_last_access_time.contains_key("t1") {
                if Instant::now() >= until {
                    drop(held);
                    panic!("merge never reached prefix node `a`");
                }
                thread::yield_now();
            }

            remote.insert_text("abcd", "t2");
            drop(held);
        });

        let local_c = Arc::clone(local_b.children.get(&'c').unwrap().value());
        let local_d = Arc::clone(local_c.children.get(&'d').unwrap().value());
        for (name, node) in [
            ("a", &local_a),
            ("b", &local_b),
            ("c", &local_c),
            ("d", &local_d),
        ] {
            assert!(
                node.tenant_last_access_time.contains_key("t1"),
                "fragment `{name}` must contain snapped tenant t1"
            );
            assert!(
                !node.tenant_last_access_time.contains_key("t2"),
                "fragment `{name}` must not observe post-snapshot tenant t2"
            );
        }
        assert_eq!(local_d.last_tenant.read().as_deref(), Some("t1"));
        assert_eq!(
            local.get_tenant_char_count(),
            local.get_used_size_per_tenant()
        );
    }
}

#[test]
fn merge_tree_does_not_orphan_concurrently_inserted_descendant_tenants() {
    // Case 1: local has `a:L, x:T`, remote has `a:R`, concurrent `remote.insert_text("ab", "T")`
    // after `a` was snapshotted must not leave `T` orphaned on child `b` without `a`.
    {
        let local = Arc::new(Tree::new());
        local.insert_text("a", "L");
        local.insert_text("x", "T");

        let remote = Arc::new(Tree::new());
        remote.insert_text("a", "R");

        let local_a = Arc::clone(local.root.children.get(&'a').unwrap().value());
        let (tx, rx) = mpsc::channel();
        let held = local_a.text.write();
        let handle = {
            let (local, remote) = (Arc::clone(&local), Arc::clone(&remote));
            thread::spawn(move || {
                local.merge_tree(&remote);
                let _ = tx.send(());
            })
        };

        let deadline = Instant::now() + Duration::from_secs(10);
        while !local.root.children.try_get(&'a').is_locked() {
            if Instant::now() >= deadline {
                drop(held);
                panic!("merge never reached Case 1 lock on `a`");
            }
            thread::yield_now();
        }

        remote.insert_text("ab", "T");
        drop(held);
        rx.recv_timeout(Duration::from_secs(10))
            .expect("Case 1 merge timed out");
        handle.join().expect("Case 1 merge panicked");

        assert!(local_a.tenant_last_access_time.contains_key("R"));
        assert!(!local_a.tenant_last_access_time.contains_key("T"));
        assert!(
            local_a.children.get(&'b').is_none(),
            "child `b` for unsnapped tenant T must not be orphaned under `a`"
        );
        assert_eq!(local.prefix_match_tenant("ab", "T"), "");
        assert_eq!(local.prefix_match_tenant("x", "T"), "x");
        assert_eq!(local.tenant_char_size(&Arc::from("T")), 1 + NODE_WEIGHT);
        assert_eq!(
            local.get_tenant_char_count(),
            local.get_used_size_per_tenant()
        );
    }

    // Case 1 with existing child `b:R` + concurrent `remote.insert_text("abc", "T")`:
    // `b` keeps `R` without `T`, and `c` (only `T`) is absent after the merge.
    {
        let local = Arc::new(Tree::new());
        local.insert_text("a", "L");
        local.insert_text("x", "T");

        let remote = Arc::new(Tree::new());
        remote.insert_text("a", "R");
        remote.insert_text("ab", "R");

        let local_a = Arc::clone(local.root.children.get(&'a').unwrap().value());
        let (tx, rx) = mpsc::channel();
        let held = local_a.text.write();
        let handle = {
            let (local, remote) = (Arc::clone(&local), Arc::clone(&remote));
            thread::spawn(move || {
                local.merge_tree(&remote);
                let _ = tx.send(());
            })
        };

        let deadline = Instant::now() + Duration::from_secs(10);
        while !local.root.children.try_get(&'a').is_locked() {
            if Instant::now() >= deadline {
                drop(held);
                panic!("merge never reached Case 1 lock on `a`");
            }
            thread::yield_now();
        }

        remote.insert_text("abc", "T");
        drop(held);
        rx.recv_timeout(Duration::from_secs(10))
            .expect("Case 1 existing-child merge timed out");
        handle.join().expect("Case 1 existing-child merge panicked");

        assert!(!local_a.tenant_last_access_time.contains_key("T"));
        let local_b = Arc::clone(local_a.children.get(&'b').unwrap().value());
        assert!(local_b.tenant_last_access_time.contains_key("R"));
        assert!(!local_b.tenant_last_access_time.contains_key("T"));
        assert!(local_b.children.get(&'c').is_none());
        assert_eq!(local.prefix_match_tenant("ab", "R"), "ab");
        assert_eq!(local.prefix_match_tenant("abc", "T"), "");
        assert_eq!(local.tenant_char_size(&Arc::from("T")), 1 + NODE_WEIGHT);
        assert_eq!(
            local.get_tenant_char_count(),
            local.get_used_size_per_tenant()
        );
    }

    // Case 2 child: concurrent `remote.insert_text("abcd", "t2")` after prefix `a` merges
    // must not graft child `d` with unsnapped `t2` under cloned remainder `c`.
    {
        let local = Arc::new(Tree::new());
        local.insert_text("ab", "t0");
        local.insert_text("ax", "t0");
        local.insert_text("aby", "t0");

        let remote = Arc::new(Tree::new());
        remote.insert_text("abc", "t1");

        let local_a = Arc::clone(local.root.children.get(&'a').unwrap().value());
        let local_b = Arc::clone(local_a.children.get(&'b').unwrap().value());
        let (tx, rx) = mpsc::channel();
        let held = local_b.text.write();
        let handle = {
            let (local, remote) = (Arc::clone(&local), Arc::clone(&remote));
            thread::spawn(move || {
                local.merge_tree(&remote);
                let _ = tx.send(());
            })
        };

        let deadline = Instant::now() + Duration::from_secs(10);
        while !local_a.tenant_last_access_time.contains_key("t1") {
            if Instant::now() >= deadline {
                drop(held);
                panic!("merge never reached Case 2 prefix node `a`");
            }
            thread::yield_now();
        }

        remote.insert_text("abcd", "t2");
        drop(held);
        rx.recv_timeout(Duration::from_secs(10))
            .expect("Case 2 child merge timed out");
        handle.join().expect("Case 2 child merge panicked");

        let local_c = Arc::clone(local_b.children.get(&'c').unwrap().value());
        assert!(local_c.tenant_last_access_time.contains_key("t1"));
        assert!(!local_c.tenant_last_access_time.contains_key("t2"));
        assert!(
            local_c.children.get(&'d').is_none(),
            "child `d` for unsnapped tenant t2 must not be orphaned under `c`"
        );
        assert_eq!(local.prefix_match_tenant("abcd", "t2"), "");
        assert_eq!(local.tenant_char_size(&Arc::from("t2")), 0);
        assert_eq!(
            local.get_tenant_char_count(),
            local.get_used_size_per_tenant()
        );
    }

    // Static non-prefix-closed snapshot (parent lacks `t1`) must still preserve `b:t1`.
    {
        let snap = TreeSnapshot {
            nodes: vec![
                SnapshotNode {
                    edge: String::new(),
                    tenants: Vec::new(),
                    child_count: 1,
                },
                SnapshotNode {
                    edge: "a".to_string(),
                    tenants: Vec::new(),
                    child_count: 1,
                },
                SnapshotNode {
                    edge: "b".to_string(),
                    tenants: vec![("t1".to_string(), 5)],
                    child_count: 0,
                },
            ],
        };
        let remote = Tree::from_snapshot(&snap);

        let local_graft = Tree::new();
        local_graft.merge_tree(&remote);
        let ga = Arc::clone(local_graft.root.children.get(&'a').unwrap().value());
        let gb = Arc::clone(ga.children.get(&'b').unwrap().value());
        assert!(gb.tenant_last_access_time.contains_key("t1"));
        assert_eq!(
            local_graft.get_tenant_char_count(),
            local_graft.get_used_size_per_tenant()
        );

        let local_case1 = Tree::new();
        local_case1.insert_text("a", "t0");
        local_case1.merge_tree(&remote);
        let ca = Arc::clone(local_case1.root.children.get(&'a').unwrap().value());
        let cb = Arc::clone(ca.children.get(&'b').unwrap().value());
        assert!(cb.tenant_last_access_time.contains_key("t1"));
        assert_eq!(
            local_case1.get_tenant_char_count(),
            local_case1.get_used_size_per_tenant()
        );
    }
}

#[test]
fn merge_tree_graft_preserves_valid_last_tenant_cache() {
    // Remote restored from snapshot has `last_tenant == None`: graft root must stay `None`.
    {
        let snap = TreeSnapshot {
            nodes: vec![
                SnapshotNode {
                    edge: String::new(),
                    tenants: vec![("t1".to_string(), 1), ("t2".to_string(), 2)],
                    child_count: 1,
                },
                SnapshotNode {
                    edge: "ab".to_string(),
                    tenants: vec![("t1".to_string(), 10), ("t2".to_string(), 20)],
                    child_count: 0,
                },
            ],
        };
        let remote = Tree::from_snapshot(&snap);
        let local = Tree::new();
        local.merge_tree(&remote);
        let grafted = Arc::clone(local.root.children.get(&'a').unwrap().value());
        assert_eq!(grafted.last_tenant.read().as_deref(), None);
    }

    // Valid non-max-epoch `last_tenant` is preserved on both graft root and descendant.
    {
        let remote = Tree::new();
        remote.insert_text("ab", "t1");
        remote.insert_text("ab", "t2");
        remote.insert_text("abc", "t1");
        remote.insert_text("abc", "t2");

        let local = Tree::new();
        local.merge_tree(&remote);
        let grafted_ab = Arc::clone(local.root.children.get(&'a').unwrap().value());
        let grafted_c = Arc::clone(grafted_ab.children.get(&'c').unwrap().value());
        assert_eq!(grafted_ab.last_tenant.read().as_deref(), Some("t1"));
        assert_eq!(grafted_c.last_tenant.read().as_deref(), Some("t1"));
    }

    // Stale `last_tenant` absent from the node's tenant map is cleared on graft.
    {
        let remote = Tree::new();
        remote.insert_text("ab", "t1");
        let remote_ab = Arc::clone(remote.root.children.get(&'a').unwrap().value());
        *remote_ab.last_tenant.write() = Some(Arc::from("evicted"));

        let local = Tree::new();
        local.merge_tree(&remote);
        let grafted_ab = Arc::clone(local.root.children.get(&'a').unwrap().value());
        assert_eq!(grafted_ab.last_tenant.read().as_deref(), None);
    }
}

#[test]
fn merge_tree_pulls_up_parent_tenants_for_mid_clone_descendant_insert() {
    let local = Arc::new(Tree::new());
    local.insert_text("a", "L");
    local.insert_text("x", "T");

    let remote = Arc::new(Tree::new());
    remote.insert_text("0", "R");
    remote.insert_text("0z", "R");
    remote.insert_text("a", "R");

    let remote_0 = Arc::clone(remote.root.children.get(&'0').unwrap().value());
    let remote_z = Arc::clone(remote_0.children.get(&'z').unwrap().value());

    let (tx, rx) = mpsc::channel();
    let hold_z = remote_z.text.write();
    let handle = {
        let (local, remote) = (Arc::clone(&local), Arc::clone(&remote));
        thread::spawn(move || {
            local.merge_tree(&remote);
            let _ = tx.send(());
        })
    };

    if !wait_until(|| remote_0.children.try_get_mut(&'z').is_locked()) {
        drop(hold_z);
        panic!("clone never parked on sibling gate `z`");
    }

    remote.insert_text("ab", "T");
    drop(hold_z);
    rx.recv_timeout(Duration::from_secs(10))
        .expect("merge timed out");
    handle.join().expect("merge panicked");

    let local_a = Arc::clone(local.root.children.get(&'a').unwrap().value());
    let local_b = Arc::clone(local_a.children.get(&'b').unwrap().value());
    assert!(local.root.tenant_last_access_time.contains_key("T"));
    assert!(local_a.tenant_last_access_time.contains_key("T"));
    assert!(local_b.tenant_last_access_time.contains_key("T"));
    assert_eq!(local.prefix_match_tenant("ab", "T"), "ab");
    assert_eq!(
        local.get_tenant_char_count(),
        local.get_used_size_per_tenant()
    );
}

#[test]
fn merge_tree_preserves_child_tenant_on_concurrent_parent_reattach() {
    let local = Arc::new(Tree::new());
    local.insert_text("a", "T");

    let snap = TreeSnapshot {
        nodes: vec![
            SnapshotNode {
                edge: String::new(),
                tenants: vec![("R".to_string(), 1)],
                child_count: 2,
            },
            SnapshotNode {
                edge: "0".to_string(),
                tenants: vec![("R".to_string(), 2)],
                child_count: 1,
            },
            SnapshotNode {
                edge: "z".to_string(),
                tenants: vec![("R".to_string(), 3)],
                child_count: 0,
            },
            SnapshotNode {
                edge: "a".to_string(),
                tenants: vec![("R".to_string(), 4)],
                child_count: 1,
            },
            SnapshotNode {
                edge: "b".to_string(),
                tenants: vec![("R".to_string(), 5), ("T".to_string(), 6)],
                child_count: 0,
            },
        ],
    };
    let remote = Arc::new(Tree::from_snapshot(&snap));
    let remote_0 = Arc::clone(remote.root.children.get(&'0').unwrap().value());
    let remote_z = Arc::clone(remote_0.children.get(&'z').unwrap().value());

    let (tx, rx) = mpsc::channel();
    let hold_z = remote_z.text.write();
    let handle = {
        let (local, remote) = (Arc::clone(&local), Arc::clone(&remote));
        thread::spawn(move || {
            local.merge_tree(&remote);
            let _ = tx.send(());
        })
    };

    if !wait_until(|| remote_0.children.try_get_mut(&'z').is_locked()) {
        drop(hold_z);
        panic!("clone never parked on sibling gate `z`");
    }

    remote.insert_text("a", "T");
    drop(hold_z);
    rx.recv_timeout(Duration::from_secs(10))
        .expect("merge timed out");
    handle.join().expect("merge panicked");

    let local_a = Arc::clone(local.root.children.get(&'a').unwrap().value());
    let local_b = Arc::clone(local_a.children.get(&'b').unwrap().value());
    assert!(local_b.tenant_last_access_time.contains_key("R"));
    assert!(local_b.tenant_last_access_time.contains_key("T"));
    assert_eq!(local.prefix_match_tenant("ab", "T"), "ab");
    assert_eq!(
        local.get_tenant_char_count(),
        local.get_used_size_per_tenant()
    );
}

#[test]
fn merge_tree_preserves_descendants_when_intermediate_node_empties() {
    {
        let local = Arc::new(Tree::new());
        local.insert_text("pa", "R");

        let snap = TreeSnapshot {
            nodes: vec![
                SnapshotNode {
                    edge: String::new(),
                    tenants: vec![("R".to_string(), 1)],
                    child_count: 2,
                },
                SnapshotNode {
                    edge: "0".to_string(),
                    tenants: vec![("R".to_string(), 2)],
                    child_count: 1,
                },
                SnapshotNode {
                    edge: "z".to_string(),
                    tenants: vec![("R".to_string(), 3)],
                    child_count: 0,
                },
                SnapshotNode {
                    edge: "p".to_string(),
                    tenants: vec![("R".to_string(), 4)],
                    child_count: 1,
                },
                SnapshotNode {
                    edge: "a".to_string(),
                    tenants: Vec::new(),
                    child_count: 1,
                },
                SnapshotNode {
                    edge: "b".to_string(),
                    tenants: vec![("R".to_string(), 5)],
                    child_count: 0,
                },
            ],
        };
        let remote = Arc::new(Tree::from_snapshot(&snap));
        let remote_0 = Arc::clone(remote.root.children.get(&'0').unwrap().value());
        let remote_z = Arc::clone(remote_0.children.get(&'z').unwrap().value());

        let (tx, rx) = mpsc::channel();
        let hold_z = remote_z.text.write();
        let handle = {
            let (local, remote) = (Arc::clone(&local), Arc::clone(&remote));
            thread::spawn(move || {
                local.merge_tree(&remote);
                let _ = tx.send(());
            })
        };

        if !wait_until(|| remote_0.children.try_get_mut(&'z').is_locked()) {
            drop(hold_z);
            panic!("clone never parked on sibling gate `z`");
        }

        remote.insert_text("pa", "T");
        drop(hold_z);
        rx.recv_timeout(Duration::from_secs(10))
            .expect("merge timed out");
        handle.join().expect("merge panicked");

        assert_eq!(local.prefix_match_tenant("pab", "R"), "pab");
        assert_eq!(
            local.get_tenant_char_count(),
            local.get_used_size_per_tenant()
        );
    }

    {
        let local = Arc::new(Tree::new());
        local.insert_text("pa", "R");

        let snap = TreeSnapshot {
            nodes: vec![
                SnapshotNode {
                    edge: String::new(),
                    tenants: vec![("R".to_string(), 1)],
                    child_count: 3,
                },
                SnapshotNode {
                    edge: "0".to_string(),
                    tenants: vec![("R".to_string(), 2)],
                    child_count: 1,
                },
                SnapshotNode {
                    edge: "z".to_string(),
                    tenants: vec![("R".to_string(), 3)],
                    child_count: 0,
                },
                SnapshotNode {
                    edge: "p".to_string(),
                    tenants: vec![("R".to_string(), 4)],
                    child_count: 1,
                },
                SnapshotNode {
                    edge: "a".to_string(),
                    tenants: Vec::new(),
                    child_count: 1,
                },
                SnapshotNode {
                    edge: "b".to_string(),
                    tenants: vec![("R".to_string(), 5)],
                    child_count: 0,
                },
                SnapshotNode {
                    edge: "q".to_string(),
                    tenants: vec![("R".to_string(), 6)],
                    child_count: 1,
                },
                SnapshotNode {
                    edge: "w".to_string(),
                    tenants: vec![("R".to_string(), 7)],
                    child_count: 0,
                },
            ],
        };
        let remote = Arc::new(Tree::from_snapshot(&snap));
        let remote_0 = Arc::clone(remote.root.children.get(&'0').unwrap().value());
        let remote_z = Arc::clone(remote_0.children.get(&'z').unwrap().value());
        let remote_q = Arc::clone(remote.root.children.get(&'q').unwrap().value());
        let remote_w = Arc::clone(remote_q.children.get(&'w').unwrap().value());

        let (tx, rx) = mpsc::channel();
        let hold_z = remote_z.text.write();
        let hold_w = remote_w.text.write();
        let handle = {
            let (local, remote) = (Arc::clone(&local), Arc::clone(&remote));
            thread::spawn(move || {
                local.merge_tree(&remote);
                let _ = tx.send(());
            })
        };

        if !wait_until(|| remote_0.children.try_get_mut(&'z').is_locked()) {
            drop(hold_z);
            drop(hold_w);
            panic!("clone never parked on gate `z`");
        }
        remote.insert_text("pa", "T");
        drop(hold_z);

        if !wait_until(|| remote_q.children.try_get_mut(&'w').is_locked()) {
            drop(hold_w);
            panic!("clone never parked on gate `w`");
        }
        remote.remove_tenant_all(&Arc::from("T"));
        drop(hold_w);

        rx.recv_timeout(Duration::from_secs(10))
            .expect("merge timed out");
        handle.join().expect("merge panicked");

        let local_p = Arc::clone(local.root.children.get(&'p').unwrap().value());
        let local_a = Arc::clone(local_p.children.get(&'a').unwrap().value());
        let local_b = Arc::clone(local_a.children.get(&'b').unwrap().value());
        assert!(!local_a.tenant_last_access_time.contains_key("T"));
        assert!(local_b.tenant_last_access_time.contains_key("R"));
        assert_eq!(local.prefix_match_tenant("pab", "R"), "pab");
        assert_eq!(
            local.get_tenant_char_count(),
            local.get_used_size_per_tenant()
        );
    }
}

#[test]
fn merge_tree_drops_evicted_mid_clone_descendants_without_orphans() {
    let local = Arc::new(Tree::new());
    local.insert_text("a", "L");
    local.insert_text("x", "T");

    let snap = TreeSnapshot {
        nodes: vec![
            SnapshotNode {
                edge: String::new(),
                tenants: vec![("R".to_string(), 1)],
                child_count: 3,
            },
            SnapshotNode {
                edge: "0".to_string(),
                tenants: vec![("R".to_string(), 2)],
                child_count: 1,
            },
            SnapshotNode {
                edge: "z".to_string(),
                tenants: vec![("R".to_string(), 3)],
                child_count: 0,
            },
            SnapshotNode {
                edge: "a".to_string(),
                tenants: vec![("R".to_string(), 4)],
                child_count: 0,
            },
            SnapshotNode {
                edge: "q".to_string(),
                tenants: vec![("R".to_string(), 5)],
                child_count: 1,
            },
            SnapshotNode {
                edge: "w".to_string(),
                tenants: vec![("R".to_string(), 6)],
                child_count: 1,
            },
            SnapshotNode {
                edge: "u".to_string(),
                tenants: vec![("R".to_string(), 7)],
                child_count: 1,
            },
            SnapshotNode {
                edge: "v".to_string(),
                tenants: Vec::new(),
                child_count: 0,
            },
        ],
    };
    let remote = Arc::new(Tree::from_snapshot(&snap));
    let remote_0 = Arc::clone(remote.root.children.get(&'0').unwrap().value());
    let remote_z = Arc::clone(remote_0.children.get(&'z').unwrap().value());
    let remote_q = Arc::clone(remote.root.children.get(&'q').unwrap().value());
    let remote_w = Arc::clone(remote_q.children.get(&'w').unwrap().value());
    let remote_u = Arc::clone(remote_w.children.get(&'u').unwrap().value());
    let remote_v = Arc::clone(remote_u.children.get(&'v').unwrap().value());

    let (tx, rx) = mpsc::channel();
    let hold_z = remote_z.text.write();
    let hold_v = remote_v.text.write();
    let handle = {
        let (local, remote) = (Arc::clone(&local), Arc::clone(&remote));
        thread::spawn(move || {
            local.merge_tree(&remote);
            let _ = tx.send(());
        })
    };

    if !wait_until(|| remote_0.children.try_get_mut(&'z').is_locked()) {
        drop(hold_z);
        drop(hold_v);
        panic!("clone never parked on gate `z`");
    }
    remote.insert_text("ab", "T");
    remote.insert_text("abc", "T");
    drop(hold_z);

    if !wait_until(|| remote_u.children.try_get_mut(&'v').is_locked()) {
        drop(hold_v);
        panic!("clone never parked on gate `v`");
    }
    remote.evict_tenant_by_size(0);
    drop(hold_v);

    rx.recv_timeout(Duration::from_secs(10))
        .expect("merge timed out");
    handle.join().expect("merge panicked");

    let local_a = Arc::clone(local.root.children.get(&'a').unwrap().value());
    assert!(local_a.tenant_last_access_time.contains_key("R"));
    assert!(!local_a.tenant_last_access_time.contains_key("T"));
    assert!(local_a.children.get(&'b').is_none());
    assert_eq!(local.prefix_match_tenant("abc", "T"), "");
    assert_eq!(local.prefix_match_tenant("x", "T"), "x");
    assert_eq!(local.tenant_char_size(&Arc::from("T")), 1 + NODE_WEIGHT);
    assert_eq!(
        local.get_tenant_char_count(),
        local.get_used_size_per_tenant()
    );

    let local2 = Arc::new(Tree::new());
    local2.insert_text("a", "L");
    local2.insert_text("x", "T");
    let remote2 = Arc::new(Tree::from_snapshot(&snap));
    let r2_0 = Arc::clone(remote2.root.children.get(&'0').unwrap().value());
    let r2_z = Arc::clone(r2_0.children.get(&'z').unwrap().value());
    let r2_a = Arc::clone(remote2.root.children.get(&'a').unwrap().value());
    let r2_q = Arc::clone(remote2.root.children.get(&'q').unwrap().value());
    let r2_w = Arc::clone(r2_q.children.get(&'w').unwrap().value());
    let r2_u = Arc::clone(r2_w.children.get(&'u').unwrap().value());
    let r2_v = Arc::clone(r2_u.children.get(&'v').unwrap().value());

    let (tx2, rx2) = mpsc::channel();
    let hold_z2 = r2_z.text.write();
    let hold_v2 = r2_v.text.write();
    let h2 = {
        let (local2, remote2) = (Arc::clone(&local2), Arc::clone(&remote2));
        thread::spawn(move || {
            local2.merge_tree(&remote2);
            let _ = tx2.send(());
        })
    };

    if !wait_until(|| r2_0.children.try_get_mut(&'z').is_locked()) {
        drop(hold_z2);
        drop(hold_v2);
        panic!("clone never parked on gate `z`");
    }
    remote2.insert_text("ab", "T");
    remote2.insert_text("abc", "T");
    let r2_b = Arc::clone(r2_a.children.get(&'b').unwrap().value());
    drop(hold_z2);

    if !wait_until(|| r2_u.children.try_get_mut(&'v').is_locked()) {
        drop(hold_v2);
        panic!("clone never parked on gate `v`");
    }
    r2_a.tenant_last_access_time.remove("T");
    r2_b.tenant_last_access_time.remove("T");
    drop(hold_v2);

    rx2.recv_timeout(Duration::from_secs(10))
        .expect("cascade merge timed out");
    h2.join().expect("cascade merge panicked");

    let local2_a = Arc::clone(local2.root.children.get(&'a').unwrap().value());
    assert!(!local2_a.tenant_last_access_time.contains_key("T"));
    assert!(local2_a.children.get(&'b').is_none());
    assert_eq!(local2.prefix_match_tenant("abc", "T"), "");
    assert_eq!(
        local2.get_tenant_char_count(),
        local2.get_used_size_per_tenant()
    );

    let local3 = Arc::new(Tree::new());
    local3.insert_text("a", "L");
    local3.insert_text("x", "T");
    let remote3 = Arc::new(Tree::from_snapshot(&snap));
    let r3_0 = Arc::clone(remote3.root.children.get(&'0').unwrap().value());
    let r3_z = Arc::clone(r3_0.children.get(&'z').unwrap().value());
    let r3_q = Arc::clone(remote3.root.children.get(&'q').unwrap().value());
    let r3_w = Arc::clone(r3_q.children.get(&'w').unwrap().value());
    let r3_u = Arc::clone(r3_w.children.get(&'u').unwrap().value());
    let r3_v = Arc::clone(r3_u.children.get(&'v').unwrap().value());

    let (tx3, rx3) = mpsc::channel();
    let hold_z3 = r3_z.text.write();
    let hold_v3 = r3_v.text.write();
    let h3 = {
        let (local3, remote3) = (Arc::clone(&local3), Arc::clone(&remote3));
        thread::spawn(move || {
            local3.merge_tree(&remote3);
            let _ = tx3.send(());
        })
    };

    if !wait_until(|| r3_0.children.try_get_mut(&'z').is_locked()) {
        drop(hold_z3);
        drop(hold_v3);
        panic!("clone never parked on gate `z`");
    }
    remote3.insert_text("ab", "T");
    drop(hold_z3);

    if !wait_until(|| r3_u.children.try_get_mut(&'v').is_locked()) {
        drop(hold_v3);
        panic!("clone never parked on gate `v`");
    }
    remote3.root.tenant_last_access_time.remove("T");
    drop(hold_v3);

    rx3.recv_timeout(Duration::from_secs(10))
        .expect("partial-purge merge timed out");
    h3.join().expect("partial-purge merge panicked");

    let local3_a = Arc::clone(local3.root.children.get(&'a').unwrap().value());
    assert!(!local3_a.tenant_last_access_time.contains_key("T"));
    assert!(local3_a.children.get(&'b').is_none());
    assert_eq!(local3.prefix_match_tenant("ab", "T"), "");
    assert_eq!(
        local3.get_tenant_char_count(),
        local3.get_used_size_per_tenant()
    );
}

use std::{
    sync::atomic::AtomicBool,
    thread,
    time::{Duration, Instant},
};

use rand::{
    distr::{Alphanumeric, SampleString},
    rng as thread_rng, RngExt,
};
use tracing_test::traced_test;

use super::*;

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

    for handle in handles {
        handle.join().unwrap();
    }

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

    for handle in handles {
        handle.join().unwrap();
    }
}

#[test]
fn test_partial_match_concurrent() {
    let tree = Arc::new(Tree::new());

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

    for handle in handles {
        handle.join().unwrap();
    }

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

    for handle in handles {
        handle.join().unwrap();
    }
}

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

    for handle in spawn_lyric_inserts(&tree) {
        handle.join().unwrap();
    }

    tree.pretty_print();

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

    for handle in handles {
        handle.join().unwrap();
    }
}

#[test]
fn test_mixed_concurrent_insert_match() {
    let tree = Arc::new(Tree::new());
    let mut handles = spawn_lyric_inserts(&tree);

    for prefix in &LYRIC_PREFIXES {
        let tree_clone = Arc::clone(&tree);

        let handle = thread::spawn(move || {
            let (_matched_text, _matched_tenant) = tree_clone.prefix_match_legacy(prefix);
        });

        handles.push(handle);
    }

    for handle in handles {
        handle.join().unwrap();
    }
}

#[test]
fn test_utf8_split_seq() {
    let tree = Arc::new(Tree::new());

    static TEST_PAIRS: [(&str, &str); 3] = [
        ("你好嗎", "tenant1"),
        ("你好喔", "tenant2"),
        ("你心情好嗎", "tenant3"),
    ];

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

    let mut handles = vec![];

    for (text, tenant) in &TEST_PAIRS {
        let tree_clone = Arc::clone(&tree);

        let handle = thread::spawn(move || {
            tree_clone.insert_text(text, tenant);
        });

        handles.push(handle);
    }

    for handle in handles {
        handle.join().unwrap();
    }

    tree.pretty_print();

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

    for handle in handles {
        handle.join().unwrap();
    }
}

#[test]
fn test_simple_eviction() {
    let tree = Tree::new();
    let max_size = 5 + NODE_WEIGHT;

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

    let max_size: usize = 100;

    let prefixes = ["aqwefcisdf", "iajsdfkmade", "kjnzxcvewqe", "iejksduqasd"];

    for _i in 0..100 {
        for (j, prefix) in prefixes.iter().enumerate() {
            let random_suffix = random_string(10);
            let text = format!("{prefix}{random_suffix}");
            let tenant = format!("tenant{}", j + 1);
            tree.insert_text(&text, &tenant);
        }
    }

    tree.evict_tenant_by_size(max_size);

    let sizes_after = tree.get_used_size_per_tenant();
    let total_after: usize = sizes_after.values().sum();
    assert!(
        total_after <= max_size,
        "Tree total exceeds budget. Total: {total_after}, Limit: {max_size}"
    );
}

#[test]
fn test_concurrent_operations_with_eviction() {
    let tree = Arc::new(Tree::new());
    let mut handles = vec![];
    let test_duration = Duration::from_secs(10);
    let start_time = Instant::now();
    let max_size = 100; // Tree-wide budget

    {
        let tree = Arc::clone(&tree);
        let handle = thread::spawn(move || {
            while start_time.elapsed() < test_duration {
                tree.evict_tenant_by_size(max_size);

                thread::sleep(Duration::from_secs(5));
            }
        });
        handles.push(handle);
    }

    for thread_id in 0..4 {
        let tree = Arc::clone(&tree);
        let handle = thread::spawn(move || {
            let mut rng = rand::rng();
            let tenant = format!("tenant{}", thread_id + 1);
            let prefix = format!("prefix{thread_id}");

            while start_time.elapsed() < test_duration {
                if rng.random_bool(0.7) {
                    let random_len = rng.random_range(3..10);
                    let search_str = format!("{prefix}{}", random_string(random_len));
                    let (_matched, _) = tree.prefix_match_legacy(&search_str);
                } else {
                    let random_len = rng.random_range(5..15);
                    let insert_str = format!("{prefix}{}", random_string(random_len));
                    tree.insert_text(&insert_str, &tenant);
                }

                thread::sleep(Duration::from_millis(rng.random_range(10..100)));
            }
        });
        handles.push(handle);
    }

    for handle in handles {
        handle.join().unwrap();
    }

    tree.evict_tenant_by_size(max_size);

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

    let leaves_as_strings =
        |leaves: &[TenantId]| -> Vec<String> { leaves.iter().map(|t| t.to_string()).collect() };

    tree.insert_text("hello", "tenant1");
    let leaves = Tree::leaf_of(&tree.root.children.get(&'h').unwrap());
    assert_eq!(leaves_as_strings(&leaves), vec!["tenant1"]);

    tree.insert_text("hello", "tenant2");
    let leaves = Tree::leaf_of(&tree.root.children.get(&'h').unwrap());
    let leaves_str = leaves_as_strings(&leaves);
    assert_eq!(leaves_str.len(), 2);
    assert!(leaves_str.contains(&"tenant1".to_string()));
    assert!(leaves_str.contains(&"tenant2".to_string()));

    tree.insert_text("hi", "tenant1");
    let leaves = Tree::leaf_of(&tree.root.children.get(&'h').unwrap());
    assert!(leaves.is_empty());
}

#[test]
fn test_get_used_size_per_tenant() {
    let tree = Tree::new();

    tree.insert_text("hello", "tenant1");
    tree.insert_text("world", "tenant1");
    let sizes = tree.get_used_size_per_tenant();

    tree.pretty_print();
    println!("{sizes:?}");
    assert_eq!(sizes.get("tenant1").unwrap(), &(10 + 2 * NODE_WEIGHT)); // "hello" + "world"

    tree.insert_text("hello", "tenant2");
    tree.insert_text("help", "tenant2");
    let sizes = tree.get_used_size_per_tenant();

    tree.pretty_print();
    println!("{sizes:?}");
    assert_eq!(sizes.get("tenant1").unwrap(), &(10 + 3 * NODE_WEIGHT));
    assert_eq!(sizes.get("tenant2").unwrap(), &(6 + 3 * NODE_WEIGHT)); // "hello" + "p"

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

#[test]
fn test_empty_string_input() {
    let tree = Tree::new();

    tree.insert_text("", "tenant1");

    let (matched, tenant) = tree.prefix_match_legacy("");
    assert_eq!(matched, "");
    assert_eq!(tenant, "tenant1");

    tree.insert_text("hello", "tenant2");
    let (matched, tenant) = tree.prefix_match_legacy("");
    assert_eq!(matched, "");
    assert_eq!(tenant, "tenant1");
}

#[test]
fn test_single_character_operations() {
    let tree = Tree::new();

    tree.insert_text("a", "tenant1");
    tree.insert_text("b", "tenant2");
    tree.insert_text("c", "tenant1");

    let (matched, tenant) = tree.prefix_match_legacy("a");
    assert_eq!(matched, "a");
    assert_eq!(tenant, "tenant1");

    let (matched, tenant) = tree.prefix_match_legacy("b");
    assert_eq!(matched, "b");
    assert_eq!(tenant, "tenant2");

    let (matched, tenant) = tree.prefix_match_legacy("abc");
    assert_eq!(matched, "a");
    assert_eq!(tenant, "tenant1");
}

#[test]
fn test_prefix_is_subset_of_existing() {
    let tree = Tree::new();

    tree.insert_text("application", "tenant1");

    tree.insert_text("app", "tenant2");

    let (matched, tenant) = tree.prefix_match_legacy("app");
    assert_eq!(matched, "app");
    assert!(tenant == "tenant1" || tenant == "tenant2");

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

    tree.insert_text("app", "tenant1");

    tree.insert_text("application", "tenant2");

    let (matched, tenant) = tree.prefix_match_legacy("app");
    assert_eq!(matched, "app");
    assert!(tenant == "tenant1" || tenant == "tenant2");

    let (matched, tenant) = tree.prefix_match_legacy("application");
    assert_eq!(matched, "application");
    assert_eq!(tenant, "tenant2");

    let (matched, _tenant) = tree.prefix_match_legacy("applesauce");
    assert_eq!(matched, "appl");
}

#[test]
fn test_prefix_match_with_counts_accuracy() {
    let tree = Tree::new();

    tree.insert_text("hello world", "tenant1");

    let result = tree.match_prefix_with_counts("hello world");
    assert_eq!(result.matched_char_count, 11);
    assert_eq!(result.input_char_count, 11);
    assert_eq!(&*result.tenant, "tenant1");

    let result = tree.match_prefix_with_counts("hello");
    assert_eq!(result.matched_char_count, 5);
    assert_eq!(result.input_char_count, 5);

    let result = tree.match_prefix_with_counts("hello world and more");
    assert_eq!(result.matched_char_count, 11);
    assert_eq!(result.input_char_count, 20);

    let result = tree.match_prefix_with_counts("goodbye");
    assert_eq!(result.matched_char_count, 0);
    assert_eq!(result.input_char_count, 7);
}

#[test]
fn test_prefix_match_with_counts_utf8() {
    let tree = Tree::new();

    tree.insert_text("你好世界呀", "tenant1");

    let result = tree.match_prefix_with_counts("你好世界呀");
    assert_eq!(result.matched_char_count, 5);
    assert_eq!(result.input_char_count, 5);

    let result = tree.match_prefix_with_counts("你好");
    assert_eq!(result.matched_char_count, 2);
    assert_eq!(result.input_char_count, 2);

    tree.insert_text("hello你好", "tenant2");
    let result = tree.match_prefix_with_counts("hello你好世界");
    assert_eq!(result.matched_char_count, 7); // "hello你好" = 7 chars
    assert_eq!(result.input_char_count, 9); // "hello你好世界" = 9 chars
}

#[test]
fn test_split_at_first_character() {
    let tree = Tree::new();

    tree.insert_text("abc", "tenant1");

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

    tree.insert_text("abcd", "tenant1");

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

    tree.insert_text("abcdefgh", "tenant1");
    tree.insert_text("abcdef", "tenant2");
    tree.insert_text("abcd", "tenant3");
    tree.insert_text("ab", "tenant4");

    assert_eq!(tree.prefix_match_legacy("abcdefgh").0, "abcdefgh");
    assert_eq!(tree.prefix_match_legacy("abcdef").0, "abcdef");
    assert_eq!(tree.prefix_match_legacy("abcd").0, "abcd");
    assert_eq!(tree.prefix_match_legacy("ab").0, "ab");
    assert_eq!(tree.prefix_match_legacy("a").0, "a");
}

#[test]
fn test_high_contention_same_prefix() {
    let tree = Arc::new(Tree::new());
    let num_threads = 16;
    let ops_per_thread = 100;
    let mut handles = vec![];

    for thread_id in 0..num_threads {
        let tree = Arc::clone(&tree);
        let handle = thread::spawn(move || {
            let tenant = format!("tenant{thread_id}");
            for i in 0..ops_per_thread {
                let text = format!("shared_prefix_{i}");
                tree.insert_text(&text, &tenant);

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

    let sizes = tree.get_used_size_per_tenant();
    assert!(!sizes.is_empty(), "Tree should have entries");
}

#[test]
fn test_ascii_utf8_consistency() {
    let tree = Tree::new();

    tree.insert_text("hello", "tenant1");

    tree.insert_text("你好", "tenant2");

    tree.insert_text("hello你好", "tenant3");

    assert_eq!(tree.prefix_match_legacy("hello").0, "hello");
    assert_eq!(tree.prefix_match_legacy("你好").0, "你好");
    assert_eq!(tree.prefix_match_legacy("hello你好").0, "hello你好");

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

    tree.insert_text("hello 👋", "tenant1");
    tree.insert_text("hello 👋🌍", "tenant2");

    let (matched, tenant) = tree.prefix_match_legacy("hello 👋");
    assert_eq!(matched, "hello 👋");
    assert_eq!(tenant, "tenant1");

    let (matched, tenant) = tree.prefix_match_legacy("hello 👋🌍");
    assert_eq!(matched, "hello 👋🌍");
    assert_eq!(tenant, "tenant2");

    let result = tree.match_prefix_with_counts("hello 👋");
    assert_eq!(result.matched_char_count, 7);
    assert_eq!(result.input_char_count, 7); // h-e-l-l-o-space-emoji
}

#[test]
fn test_eviction_empty_tree() {
    let tree = Tree::new();

    tree.evict_tenant_by_size(100);

    let sizes = tree.get_used_size_per_tenant();
    assert!(sizes.is_empty());
}

#[test]
fn test_eviction_zero_max_size() {
    let tree = Tree::new();

    tree.insert_text("hello", "tenant1");
    tree.insert_text("world", "tenant1");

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

    for i in 0..100 {
        let text = format!("entry{i:03}");
        tree.insert_text(&text, "tenant1");
    }

    let initial_size = *tree.get_used_size_per_tenant().get("tenant1").unwrap();
    assert!(initial_size > 50, "Should have significant size");

    tree.evict_tenant_by_size(50);

    let final_size = *tree.get_used_size_per_tenant().get("tenant1").unwrap_or(&0);
    assert!(
        final_size <= 50,
        "Size {final_size} should be <= 50 after eviction"
    );
}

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

#[test]
fn test_last_tenant_cache_update() {
    let tree = Tree::new();

    tree.insert_text("hello", "tenant1");

    let (_, tenant) = tree.prefix_match_legacy("hello");
    assert_eq!(tenant, "tenant1");

    tree.insert_text("hello", "tenant2");

    let (matched, _) = tree.prefix_match_legacy("hello");
    assert_eq!(matched, "hello");
}

#[test]
fn test_char_count_consistency_after_operations() {
    let tree = Tree::new();

    let verify_consistency = |tree: &Tree| {
        let maintained = get_maintained_counts(tree);
        let computed = tree.get_used_size_per_tenant();
        assert_eq!(
            maintained, computed,
            "Maintained counts should match computed counts"
        );
    };

    for i in 0..50 {
        tree.insert_text(&format!("prefix{i}"), "tenant1");
        tree.insert_text(&format!("other{i}"), "tenant2");
    }
    verify_consistency(&tree);

    for i in 0..25 {
        tree.insert_text(&format!("prefix{i}"), "tenant2");
    }
    verify_consistency(&tree);

    tree.evict_tenant_by_size(100);
    verify_consistency(&tree);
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
                        tree.insert_text(&key, &tenant);
                    }
                    7..=8 => {
                        let _ = tree.prefix_match_legacy(&key);
                    }
                    _ => {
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

    let sizes = tree.get_used_size_per_tenant();
    for (tenant, size) in &sizes {
        assert!(*size > 0, "Tenant {tenant} should have positive size");
    }

    let maintained = get_maintained_counts(&tree);
    let computed = tree.get_used_size_per_tenant();
    assert_eq!(
        maintained, computed,
        "Counts should be consistent after stress test"
    );
}

#[test]
fn test_very_long_strings() {
    let tree = Tree::new();

    let long_string: String = (0..10000)
        .map(|i| ((i % 26) as u8 + b'a') as char)
        .collect();

    tree.insert_text(&long_string, "tenant1");

    let (matched, tenant) = tree.prefix_match_legacy(&long_string);
    assert_eq!(matched.len(), long_string.len());
    assert_eq!(tenant, "tenant1");

    let partial = &long_string[..5000];
    let (matched, _) = tree.prefix_match_legacy(partial);
    assert_eq!(matched, partial);
}

#[test]
fn test_many_tenants_same_path() {
    let tree = Tree::new();

    for i in 0..100 {
        tree.insert_text("shared_path", &format!("tenant{i}"));
    }

    let (matched, _) = tree.prefix_match_legacy("shared_path");
    assert_eq!(matched, "shared_path");

    let sizes = tree.get_used_size_per_tenant();
    assert_eq!(sizes.len(), 100, "Should have 100 tenants");
}

#[test]
fn test_special_characters() {
    let tree = Tree::new();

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

#[test]
fn test_snapshot_empty_tree() {
    let tree = Tree::new();
    let snap = tree.snapshot();
    assert_eq!(snap.node_count(), 1);
}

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

    let r1 = restored.match_prefix_with_counts("Hello world");
    assert_eq!(r1.matched_char_count, 11);
    assert_eq!(r1.tenant.as_ref(), "worker-1");

    let r2 = restored.match_prefix_with_counts("Hello there");
    assert_eq!(r2.matched_char_count, 11);
    assert_eq!(r2.tenant.as_ref(), "worker-2");

    let r3 = restored.match_prefix_with_counts("Goodbye");
    assert_eq!(r3.matched_char_count, 7);
    assert_eq!(r3.tenant.as_ref(), "worker-3");

    assert_eq!(
        restored.get_tenant_char_count(),
        tree.get_tenant_char_count()
    );
}

#[test]
fn test_snapshot_size_vs_flat_ops() {
    let tree = Tree::new();
    let prefix = "A".repeat(10000);
    for i in 0..100 {
        let text = format!("{prefix}_{i}");
        tree.insert_text(&text, &format!("worker-{i}"));
    }

    let snap = tree.snapshot();
    let snap_bytes = snap.to_bytes().unwrap();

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
fn tree_snapshot_total_edge_bytes_sums_utf8_edge_lengths_across_round_trip() {
    let tree = Tree::new();
    tree.insert_text("hello world", "w1");
    tree.insert_text("hello café", "w2");
    tree.insert_text("日本語", "w1");
    tree.insert_text("🚀✨", "w2");

    // Shared prefix "hello " splits once, leaving six nodes with 20 chars and 32 UTF-8 bytes.
    let expected_bytes =
        "hello ".len() + "world".len() + "café".len() + "日本語".len() + "🚀✨".len();
    assert_eq!(expected_bytes, 32);

    let snapshot = tree.snapshot();
    assert_eq!(snapshot.node_count(), 6);
    assert_eq!(snapshot.total_edge_bytes(), expected_bytes);

    let encoded = snapshot.to_bytes().expect("serialize snapshot");
    let decoded = TreeSnapshot::from_bytes(&encoded).expect("deserialize snapshot");
    assert_eq!(decoded, snapshot);
    assert_eq!(decoded.total_edge_bytes(), expected_bytes);

    let rebuilt = Tree::from_snapshot(&decoded);
    let round_tripped = rebuilt.snapshot();
    assert_eq!(round_tripped.node_count(), 6);
    assert_eq!(round_tripped.total_edge_bytes(), expected_bytes);
    assert_eq!(
        rebuilt
            .match_prefix_with_counts("hello café")
            .matched_char_count,
        10
    );
    assert_eq!(
        rebuilt
            .match_prefix_with_counts("日本語")
            .matched_char_count,
        3
    );
    assert_eq!(
        rebuilt.match_prefix_with_counts("🚀✨").matched_char_count,
        2
    );
}

#[test]
fn test_merge_disjoint_trees() {
    let tree1 = Tree::new();
    tree1.insert_text("Hello", "worker-1");

    let tree2 = Tree::new();
    tree2.insert_text("Goodbye", "worker-2");

    let snap2 = tree2.snapshot();
    tree1.merge_snapshot(&snap2);

    let r1 = tree1.match_prefix_with_counts("Hello");
    assert_eq!(r1.matched_char_count, 5);

    let r2 = tree1.match_prefix_with_counts("Goodbye");
    assert_eq!(r2.matched_char_count, 7);
    assert_eq!(r2.tenant.as_ref(), "worker-2");
}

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
    let leaf = entries
        .iter()
        .find(|(p, _)| p == "hello")
        .expect("leaf with tenants");
    assert_eq!(leaf.1.len(), 1);
    assert_eq!(leaf.1[0].as_ref(), "worker-1");
}

#[test]
fn test_iter_entries_pre_order_and_split_nodes() {
    let tree = Tree::new();
    tree.insert_text("Hello world", "w1");
    tree.insert_text("Hello there", "w2");

    let paths: Vec<String> = tree.iter_entries().map(|(p, _)| p).collect();
    assert_eq!(paths, vec!["", "Hello ", "Hello there", "Hello world"],);
}

#[test]
fn test_iter_entries_round_trips_via_snapshot() {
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

    let hel = Arc::clone(tree.root.children.get(&'h').unwrap().value());
    let replacement = Arc::new(Node {
        children: new_children_map(),
        text: NodeText::new("p".to_string()),
        tenant_last_access_time: new_tenant_map(),
        parent: RwLock::new(Some(Arc::downgrade(&hel))),
        parent_ptr: AtomicUsize::new(Arc::as_ptr(&hel) as usize),
        last_tenant: RwLock::new(Some(intern_tenant("w2"))),
        path_hash: AtomicU64::new(0),
    });
    replacement
        .tenant_last_access_time
        .insert(intern_tenant("w2"), 2);
    let kept_old_p = hel
        .children
        .insert('p', replacement)
        .expect("replaced 'p' child must exist");

    let remaining: Vec<(String, Vec<String>)> = iter
        .map(|(p, ts)| (p, ts.into_iter().map(|(t, _)| t.to_string()).collect()))
        .collect();
    drop(kept_old_p);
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
    // The iterator is captured after `root.children.clear()` and before
    // `root.tenant_last_access_time.clear()`; advancing `clear_epoch` at the end of `clear_inner`
    // must suppress the staged root entry.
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

    // Drops root's `'h'` branch and then merges, which bumps `merge_epoch`, as a concurrent
    // `merge_tree` would; the parked `hel` frame still owns its old `'p'` child.
    let remote = Tree::new();
    remote.insert_text("zzz", "w2");
    tree.root.children.remove(&'h');
    tree.merge_tree(&remote);

    let remaining: Vec<String> = iter.map(|(p, _)| p).collect();
    assert!(
        remaining.is_empty(),
        "iterator must skip descendants of a branch replaced during merge_tree, got: {remaining:?}"
    );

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
    assert_fused_matches_pair(&[
        ("hello world", "w1"), // fresh leaf
        ("hello world", "w1"), // exact re-insert (full match, loop-end)
        ("hello there", "w2"), // shared "hello " prefix -> split
        ("hello", "w3"),       // prefix of "hello " split node
    ]);
}

#[test]
fn test_string_match_and_insert_equiv_deep_chain() {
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

#[test]
fn test_string_match_and_insert_with_select_and_skip() {
    let text = "the quick brown fox";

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

    let leaf = 10 + NODE_WEIGHT;
    for t in 0..8 {
        tree.insert_text(&format!("{t}aaaaaaaaa"), &format!("tenant{t}"));
    }
    assert_eq!(tree.total_char_size(), 8 * leaf);

    tree.evict_tenant_by_size(4 * leaf);

    assert!(tree.total_char_size() <= 4 * leaf);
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

    tree.insert_text("apple", "tenant1");
    tree.insert_text("application", "tenant2");
    tree.insert_text("apple", "tenant1");
    tree.match_and_insert("banana", "tenant3");
    tree.match_and_insert_with("bandana", |_| Some("tenant1"));
    tree.match_and_insert_with("cucumber", |_| None);
    assert_consistent(&tree);

    tree.evict_by_tenant(&Arc::from("tenant1"), 3);
    assert_consistent(&tree);

    tree.evict_tenant_by_size(8);
    assert_consistent(&tree);
    assert!(tree.total_char_size() <= 8);

    tree.remove_tenant_all(&Arc::from("tenant2"));
    assert_consistent(&tree);

    let restored = Tree::from_snapshot(&tree.snapshot());
    assert_consistent(&restored);

    let other = Tree::new();
    other.insert_text("delta", "tenant9");
    tree.merge_tree(&other);
    assert_consistent(&tree);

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

    assert!(!tree.get_tenant_char_count().contains_key("tenant1"));
    assert!(!tree.root.tenant_last_access_time.contains_key("tenant1"));

    assert_eq!(tree.root.children.len(), 1);
    let split = Arc::clone(tree.root.children.iter().next().unwrap().value());
    assert_eq!(split.text.as_str(), "hello ");
    assert_eq!(split.children.len(), 1);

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
    tree.insert_text("solo", "tenant1");
    tree.insert_text("solo prefix chain", "tenant1");
    assert!(!tree.root.children.is_empty());

    tree.remove_tenant_all(&Arc::from("tenant1"));

    assert!(tree.root.children.is_empty());
    assert!(!tree.get_tenant_char_count().contains_key("tenant1"));
    let r = tree.match_prefix_with_counts("solo prefix chain");
    assert_eq!(r.matched_char_count, 0);
}

fn reachable_chars(tree: &Tree, tenant: &str) -> usize {
    fn walk(node: &NodeRef, tenant: &str) -> usize {
        node.children
            .iter()
            .map(|child| {
                let child = child.value();
                let owned = if child.tenant_last_access_time.contains_key(tenant) {
                    child.text.char_count() + NODE_WEIGHT
                } else {
                    0
                };
                owned + walk(child, tenant)
            })
            .sum()
    }
    walk(&tree.root, tenant)
}

fn path_nodes(tree: &Tree, text: &str) -> Vec<NodeRef> {
    let mut nodes = Vec::new();
    let mut current = Arc::clone(&tree.root);
    let mut remaining = text;
    while let Some(first_char) = remaining.chars().next() {
        let child = Arc::clone(current.children.get(&first_char).expect("edge").value());
        let node_text = child.text.as_str().to_string();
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

#[test]
fn test_match_and_insert_with_detached_path_node_keeps_count_reachable() {
    let tree = Tree::new();
    let prefix = "shared system prompt";
    let w1 = intern_tenant("w1");
    tree.insert_text(prefix, "w1"); // one node; w1 is its only tenant
    assert_eq!(path_nodes(&tree, prefix).len(), 1);

    let text = format!("{prefix}, then a user turn");

    let result = tree.match_and_insert_with(&text, |matched| {
        assert_eq!(matched.matched_char_count, prefix.chars().count());
        assert_eq!(matched.tenant.as_ref(), "w1");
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

/// One thread cannot part the two replay steps, so `select` lays the state by hand: the eviction
/// detaches the node and the tenant is put back on it.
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
        node.tenant_last_access_time.insert(w1.clone(), 0);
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

fn hashed_nodes(tree: &Tree) -> Vec<(String, NodeRef)> {
    fn walk(node: &NodeRef, path: &mut String, out: &mut Vec<(String, NodeRef)>) {
        for child in &node.children {
            let child = child.value();
            let edge = child.text.as_str().to_string();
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
    // The first split lands after the space, the second (for `c`) before it.
    assert_eq!(tree.tenant_char_size(&tenant("t3")), 16 + 4 * NODE_WEIGHT);
}

#[test]
fn a_split_leaves_the_hash_on_the_node_that_keeps_the_path() {
    let tree = Tree::new();
    let hash = crate::hash_node_path("hello world");
    tree.insert_text_with_hash("hello world", "t1", hash);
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
    tree.insert_text_with_hash(b, "t1", crate::hash_node_path(b));
    assert!(tree.insert_tenant_by_hash(crate::hash_node_path(a), "t2"));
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

fn byte_wise_prefix(a: &[u8], b: &[u8]) -> usize {
    a.iter()
        .zip(b)
        .position(|(x, y)| x != y)
        .unwrap_or_else(|| a.len().min(b.len()))
}

#[test]
fn the_block_scan_counts_the_bytes_the_byte_wise_scan_counted() {
    let text: Vec<u8> = (0..40u8).map(|i| b'a' + i % 26).collect();
    assert_scan_is_byte_wise(&text, 0..=text.len());
}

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
                        assert_eq!(
                            shared_prefix_len(&a, b.as_bytes()),
                            (chars, bytes),
                            "{case}"
                        );
                        assert_eq!(
                            shared_prefix_len(&b, a.as_bytes()),
                            (chars, bytes),
                            "{case}"
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn the_match_counts_the_input_on_every_way_a_walk_stops() {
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
fn the_fused_walk_counts_whole_nodes_of_wide_characters_in_characters() {
    // Full-node matches reuse cached `char_count()` instead of rescanning.
    // Probes cross 2-, 3-, or 4-byte whole nodes before ending, missing a child,
    // or stopping mid-node; byte counts would overstate both character counts.
    let tree = Tree::new();
    let texts = [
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
        "héllo wörld",
        "héllo wörlds",
        "héllo wörlds and more",
        "héllo wörldly",
        "你好世界",
        "你好世界呀",
        "你好世界呀呀",
        "你好世界们",
        "😀😀😁 face",
        "😀😀😁 f",
        "😀😀😁 fast",
        "😀😀🙂",
    ];
    for probe in probes {
        let result = tree.match_and_insert_with(probe, |_| None);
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
fn the_fused_walk_counts_a_stop_inside_a_node_in_characters() {
    // Partial stops count the shared byte prefix in `counted_prefix`; byte
    // counts overstate `matched_char_count`. Multi-byte `near` differs only in
    // the last UTF-8 byte (mid-char); `lead` shifts stops across 8-byte edges.
    for (wide, near) in [('a', 'b'), ('é', 'è'), ('中', '丮'), ('😀', '😁')] {
        for lead in 0..=8 {
            let tree = Tree::new();
            let lead_text = "x".repeat(lead);
            let stem = format!("{lead_text}{wide}{wide}{wide}");
            let texts = [
                format!("{stem}p{wide}{wide}{wide}q"),
                format!("{stem}r{wide}{wide}{wide}s"),
            ];
            tree.insert_text(&texts[0], "t1");
            tree.insert_text(&texts[1], "t2");
            let probes = [
                String::new(),
                // Inside the first node, `stem`.
                format!("{lead_text}{wide}{wide}"),
                format!("{lead_text}{wide}{near}{wide}"),
                format!("{lead_text}{wide}{wide}z"),
                // Inside a node under it.
                format!("{stem}p"),
                format!("{stem}p{wide}{wide}"),
                format!("{stem}p{wide}{near}{wide}q"),
                format!("{stem}p{wide}{wide}{wide}z"),
            ];
            for probe in &probes {
                let case = format!("{wide:?} lead {lead} probe {probe:?}");
                let result = tree.match_and_insert_with(probe, |_| None);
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
                assert_eq!(result.input_char_count, probe.chars().count(), "{case}");
                assert_eq!(result.matched_char_count, longest_common_prefix, "{case}");
            }
        }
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
    let text: Vec<u8> = (0..200u8).map(|i| b'a' + i % 26).collect();
    let lengths = [
        0, 1, 7, 8, 9, 31, 32, 33, 40, 63, 64, 65, 72, 95, 96, 97, 127, 128, 129, 136, 191, 192,
        193, 200,
    ];
    assert_scan_is_byte_wise(&text, lengths.into_iter());
}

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

#[test]
fn a_removal_beside_a_split_leaves_no_count_without_a_node() {
    let tree = Tree::new();
    let purged = tenant("tenant1");
    tree.insert_text("aaaaaaaabbbbbbbb", "tenant1");
    let node = Arc::clone(tree.root.children.iter().next().unwrap().value());
    let entered = AtomicBool::new(false);
    let until = Instant::now() + Duration::from_secs(60);

    thread::scope(|scope| {
        let held = node.text.write_lock.lock();
        scope.spawn(|| tree.insert_text("aaaaaaaa", "tenant2"));
        while Arc::strong_count(&node) < 3 {
            assert!(
                Instant::now() < until,
                "the split never cloned the target node"
            );
            thread::yield_now();
        }
        scope.spawn(|| {
            entered.store(true, Ordering::Relaxed);
            let taken = tree.remove_tenant_from_node(&node, &purged);
            tree.sub_tenant_chars(&purged, taken);
        });
        while !entered.load(Ordering::Relaxed) {
            thread::yield_now();
        }
        thread::sleep(Duration::from_millis(50));
        drop(held);
    });

    assert_eq!(node.text.char_count(), 8);
    tree.remove_tenant_all(&purged);
    assert!(
        !tree.tenant_char_count.contains_key("tenant1"),
        "{} chars are counted for a tenant no node names",
        tree.tenant_char_size(&purged)
    );
}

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
    tree.insert_text("hello other path", "http://w2:8000");

    let (found_text, tenants) = tree.entry_by_hash(hash).expect("hashed path exists");
    assert_eq!(found_text, text);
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

    tree.insert_text("alps", "t2");
    assert_eq!(
        path_from_root_status(&tree.root, &leaf, &tree.active_merges, &tree.merge_epoch),
        PathLookup::Found("alpha".to_string())
    );

    let old_split = Arc::clone(tree.root.children.get(&'a').unwrap().value());
    let replacement = Arc::new(Node {
        children: new_children_map(),
        text: NodeText::new("apex".to_string()),
        tenant_last_access_time: new_tenant_map(),
        parent: RwLock::new(Some(Arc::downgrade(&tree.root))),
        parent_ptr: AtomicUsize::new(Arc::as_ptr(&tree.root) as usize),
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
    // Simulates a merge Case 3 split between reparenting `leaf` and inserting it into
    // `split_node.children`; with `active_merges > 0` the lookup must report `RetryExhausted`, not
    // `Detached`.
    let split_node = Arc::new(Node {
        children: new_children_map(),
        text: NodeText::new("al".to_string()),
        tenant_last_access_time: new_tenant_map(),
        parent: RwLock::new(Some(Arc::downgrade(&tree.root))),
        parent_ptr: AtomicUsize::new(Arc::as_ptr(&tree.root) as usize),
        last_tenant: RwLock::new(None),
        path_hash: AtomicU64::new(0),
    });
    let g = leaf.text.write_guard();
    let split = g.plan_split("al", None).expect("split alpha");
    leaf.reparent(g, split.suffix_base, split.suffix_chars, &split_node);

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

#[test]
fn attach_counted_drops_zero_row_only_when_off_root() {
    let tenant_key = intern_tenant("http://attach-counted-race:8000");

    let mut dropped = false;
    for _ in 0..64 {
        let tree = Tree::new();
        tree.insert_text("hello", "http://attach-counted-other:8000");
        let node = Arc::clone(tree.root.children.get(&'h').unwrap().value());
        tree.tenant_char_count.insert(tenant_key.clone().into(), 0);
        let entered = AtomicBool::new(false);

        thread::scope(|scope| {
            let guard = tree.tenant_char_count.get_mut(&tenant_key).unwrap();
            scope.spawn(|| {
                entered.store(true, Ordering::Release);
                tree.attach_counted(&node, &tenant_key, 10);
            });
            while !entered.load(Ordering::Acquire) {
                thread::yield_now();
            }
            for _ in 0..64 {
                thread::yield_now();
            }
            node.tenant_last_access_time.insert(tenant_key.clone(), 1);
            drop(guard);
        });

        assert_eq!(tree.total_char_size(), "hello".len() + NODE_WEIGHT);
        if !tree.tenant_char_count.contains_key(&tenant_key) {
            dropped = true;
            break;
        }
    }
    assert!(dropped, "zero row must be dropped when tenant is off root");

    let mut kept = false;
    for _ in 0..64 {
        let tree = Tree::new();
        tree.insert_text("hello", "http://attach-counted-other:8000");
        let node = Arc::clone(tree.root.children.get(&'h').unwrap().value());
        tree.root
            .tenant_last_access_time
            .insert(tenant_key.clone(), 0);
        let entered = AtomicBool::new(false);

        thread::scope(|scope| {
            let guard = tree.tenant_char_count.entry(tenant_key.clone().into());
            scope.spawn(|| {
                entered.store(true, Ordering::Release);
                tree.attach_counted(&node, &tenant_key, 10);
            });
            while !entered.load(Ordering::Acquire) {
                thread::yield_now();
            }
            for _ in 0..64 {
                thread::yield_now();
            }
            node.tenant_last_access_time.insert(tenant_key.clone(), 1);
            drop(guard);
        });

        assert_eq!(tree.total_char_size(), "hello".len() + NODE_WEIGHT);
        if tree.tenant_char_count.get(&tenant_key).map(|v| *v) == Some(0) {
            kept = true;
            break;
        }
    }
    assert!(kept, "zero row must stay when tenant is still on root");
}

#[test]
fn root_bitset_handles_overflow_removal_eviction_and_clear() {
    let tree = Tree::new();
    let names: Vec<String> = (0..70)
        .map(|i| format!("http://str-root-bitset-{i}:8000"))
        .collect();
    let mut overflow_idx = None;
    for (i, name) in names.iter().enumerate() {
        tree.insert_text(&format!("prompt-{i}"), name);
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

    tree.remove_tenant_all(&target_id);
    assert!(!tree.root_tenants.contains(target_key.slot()));
    assert!(!tree.root.tenant_last_access_time.contains_key(&target_key));
    assert!(!tree.tenant_char_count.contains_key(&target_key));

    tree.match_and_insert(&format!("prompt-{idx}"), target_name);
    assert!(tree.root_tenants.contains(target_key.slot()));
    assert!(tree.root.tenant_last_access_time.contains_key(&target_key));
    assert!(tree.tenant_char_count.contains_key(&target_key));

    tree.evict_tenant_by_size(0);
    assert!(tree.root.tenant_last_access_time.contains_key(&target_key));
    assert!(tree.root_tenants.contains(target_key.slot()));

    assert_eq!(tree.remove_tenant_from_node(&tree.root, &target_id), 0);
    assert!(!tree.root_tenants.contains(target_key.slot()));
    assert!(!tree.root.tenant_last_access_time.contains_key(&target_key));

    tree.match_and_insert(&format!("prompt-{idx}"), target_name);
    assert!(tree.root_tenants.contains(target_key.slot()));
    assert!(tree.root.tenant_last_access_time.contains_key(&target_key));

    tree.drop_count_at_zero(&target_id);
    assert!(tree.root_tenants.contains(target_key.slot()));
    assert!(tree.tenant_char_count.contains_key(&target_key));

    tree.evict_by_tenant(&target_id, 0);
    tree.drop_count_at_zero(&target_id);
    assert!(!tree.root_tenants.contains(target_key.slot()));
    assert!(!tree.tenant_char_count.contains_key(&target_key));

    tree.insert_text(&format!("prompt-{idx}"), target_name);
    assert!(tree.root_tenants.contains(target_key.slot()));
    tree.clear();
    assert!(!tree.root_tenants.contains(target_key.slot()));
    tree.insert_text(&format!("prompt-{idx}"), target_name);
    assert!(tree.root_tenants.contains(target_key.slot()));
    assert!(tree.root.tenant_last_access_time.contains_key(&target_key));
    assert!(tree.tenant_char_count.contains_key(&target_key));
}

#[test]
fn node_parent_is_and_stale_parent_ptr_retries_probe() {
    let tree = Tree::new();
    tree.insert_text("abcdef", "stale-w");
    let child = Arc::clone(tree.root.children.get(&'a').unwrap().value());
    assert_eq!(
        child.text.snapshot(Some(&child.parent_ptr)).3,
        Arc::as_ptr(&tree.root) as usize
    );
    assert_ne!(
        child.text.snapshot(Some(&child.parent_ptr)).3,
        Arc::as_ptr(&child) as usize
    );

    let fresh_key = intern_tenant("fresh-w");
    let split_node = Arc::new(Node {
        children: new_children_map(),
        text: NodeText::new("abc".to_string()),
        tenant_last_access_time: new_tenant_map(),
        parent: RwLock::new(Some(Arc::downgrade(&tree.root))),
        parent_ptr: AtomicUsize::new(Arc::as_ptr(&tree.root) as usize),
        last_tenant: RwLock::new(Some(fresh_key.clone())),
        path_hash: AtomicU64::new(0),
    });
    split_node.tenant_last_access_time.insert(fresh_key, 1);

    let reader_done = AtomicBool::new(false);
    let result = thread::scope(|scope| {
        let wguard = child.text.write_lock.lock();
        let ver = child.text.version.load(Ordering::Relaxed);
        child.text.version.store(ver + 1, Ordering::Release);
        let reader = scope.spawn(|| {
            let r = tree.match_and_insert_with("abcdef", |_| Some("stale-w"));
            reader_done.store(true, Ordering::Release);
            r
        });
        while Arc::strong_count(&child) < 3 {
            assert!(
                !reader_done.load(Ordering::Acquire),
                "reader finished while seqlock version was odd"
            );
            thread::yield_now();
        }
        split_node.children.insert('d', Arc::clone(&child));
        *child.parent.write() = Some(Arc::downgrade(&split_node));
        child
            .parent_ptr
            .store(Arc::as_ptr(&split_node) as usize, Ordering::Release);
        child.text.base.store(3, Ordering::Relaxed);
        child.text.char_count.store(3, Ordering::Relaxed);
        tree.root.children.insert('a', Arc::clone(&split_node));
        assert!(
            !reader_done.load(Ordering::Acquire),
            "reader finished before seqlock version became even"
        );
        child.text.version.store(ver + 2, Ordering::Release);
        drop(wguard);
        reader.join().unwrap()
    });
    assert_eq!(result.matched_char_count, 6);
    assert_eq!(result.tenant.as_ref(), "stale-w");
    assert_eq!(
        split_node.text.snapshot(Some(&split_node.parent_ptr)).3,
        Arc::as_ptr(&tree.root) as usize
    );
    assert_eq!(
        child.text.snapshot(Some(&child.parent_ptr)).3,
        Arc::as_ptr(&split_node) as usize
    );
    assert_ne!(
        child.text.snapshot(Some(&child.parent_ptr)).3,
        Arc::as_ptr(&tree.root) as usize
    );

    let rendered = Tree::node_to_string(&tree.root, "", true);
    assert!(rendered.contains("'abc'"));
    assert!(rendered.contains("'def'"));

    let restored = Tree::from_snapshot(&tree.snapshot());
    assert_eq!(
        restored
            .match_prefix_with_counts("abcdef")
            .matched_char_count,
        6
    );
    let merged = Tree::new();
    merged.insert_text("abxy", "w1");
    merged.merge_tree(&restored);
    assert_eq!(
        merged.match_prefix_with_counts("abcdef").matched_char_count,
        6
    );
    assert_eq!(
        merged.match_prefix_with_counts("abxy").matched_char_count,
        4
    );
}

#[test]
fn seqlock_snapshot_fast_path_and_odd_version_retry() {
    let text = NodeText::new("héllo世界".to_string());
    let end = "héllo世界".len();
    SNAPSHOT_RETRIES.set(0);
    let s = text.snapshot(None);
    assert_eq!((s.0, s.1, s.2, s.3), (0, "héllo世界".as_bytes(), 7, 0));
    assert_eq!(SNAPSHOT_RETRIES.get(), 0);

    let wguard = text.write_guard();
    for (step, (base, chars, expected)) in [(3, 5, "llo世界"), (5, 3, "o世界"), (6, 2, "世界")]
        .into_iter()
        .enumerate()
    {
        let expected_odd = (step as u64) * 2 + 1;
        wguard.write_span(base, chars, || {
            assert_eq!(text.version.load(Ordering::Relaxed), expected_odd);
        });
        assert_eq!(text.version.load(Ordering::Relaxed), expected_odd + 1);
        SNAPSHOT_RETRIES.set(0);
        let s = text.snapshot(None);
        assert_eq!((s.0, s.1, s.2, s.3), (base, expected.as_bytes(), chars, 0));
        assert_eq!(SNAPSHOT_RETRIES.get(), 0);
        assert_eq!(text.as_str(), expected);
    }
    drop(wguard);

    let text = NodeText::new("héllo世界".to_string());
    let p_ptr = AtomicUsize::new(11);
    let retrying = Arc::new(AtomicBool::new(false));
    let done = AtomicBool::new(false);

    let (span, retries) = thread::scope(|scope| {
        let wguard = text.write_lock.lock();
        text.version.store(1, Ordering::Release);
        let (text_r, p_ptr_r, done_r, retrying_r) = (&text, &p_ptr, &done, Arc::clone(&retrying));
        let reader = scope.spawn(move || {
            SNAPSHOT_RETRIES.set(0);
            SNAPSHOT_RETRY_SIGNAL.with(|slot| *slot.borrow_mut() = Some(retrying_r));
            let s = text_r.snapshot(Some(p_ptr_r));
            SNAPSHOT_RETRY_SIGNAL.with(|slot| *slot.borrow_mut() = None);
            done_r.store(true, Ordering::Release);
            ((s.0, s.0 + s.1.len(), s.2, s.3), SNAPSHOT_RETRIES.get())
        });
        while !retrying.load(Ordering::Acquire) {
            assert!(
                !done.load(Ordering::Acquire),
                "reader bypassed odd-version retry"
            );
            thread::yield_now();
        }
        assert!(!done.load(Ordering::Acquire));
        text.base.store(3, Ordering::Relaxed);
        text.char_count.store(5, Ordering::Relaxed);
        p_ptr.store(22, Ordering::Release);
        fence(Ordering::Release);
        text.version.store(2, Ordering::Release);
        drop(wguard);
        reader.join().unwrap()
    });
    assert_eq!(span, (3, end, 5, 22));
    assert!(retries >= 1);
    assert_eq!(&text.buf[span.0..span.1], "llo世界");
}

#[test]
fn seqlock_plan_split_multi_step_utf8_and_fallback() {
    let text = NodeText::new("αβγδεζη".to_string());
    let wguard = text.write_guard();
    assert!(wguard.plan_split("zzz", None).is_none());
    assert!(wguard.plan_split("αβγδεζη", None).is_none());

    SPLIT_WALK_CHARS.set(0);
    let first = wguard
        .plan_split("αβγδx", Some((0, (4, 8))))
        .expect("first split");
    assert_eq!(SPLIT_WALK_CHARS.get(), 0);
    assert!(Arc::ptr_eq(&first.prefix.buf, &text.buf));
    assert_eq!(first.prefix.as_str(), "αβγδ");
    assert_eq!(first.prefix.char_count(), 4);
    assert_eq!(first.prefix.end, 8);
    assert_eq!(first.suffix_base, 8);
    assert_eq!(first.suffix_chars, 3);
    assert_eq!(first.first_char, 'ε');
    wguard.write_span(first.suffix_base, first.suffix_chars, || {});
    assert_eq!(text.as_str(), "εζη");

    let prefix_guard = first.prefix.write_guard();
    let copied = prefix_guard
        .plan_split("αβx", None)
        .expect("copy split below half");
    assert!(!Arc::ptr_eq(&copied.prefix.buf, &first.prefix.buf));
    assert_eq!(copied.prefix.as_str(), "αβ");
    assert_eq!(copied.prefix.buf.len(), 4);
    assert_eq!(copied.prefix.char_count(), 2);
    drop(prefix_guard);

    SPLIT_WALK_CHARS.set(0);
    let second = wguard
        .plan_split("εx", Some((0, (99, 99))))
        .expect("second split with stale known");
    assert_eq!(SPLIT_WALK_CHARS.get(), 1);
    assert!(Arc::ptr_eq(&second.prefix.buf, &text.buf));
    assert_eq!(second.prefix.as_str(), "ε");
    assert_eq!(second.prefix.char_count(), 1);
    assert_eq!(second.prefix.end, 10);
    assert_eq!(second.suffix_base, 10);
    assert_eq!(second.suffix_chars, 2);
    assert_eq!(second.first_char, 'ζ');
    wguard.write_span(second.suffix_base, second.suffix_chars, || {});
    assert_eq!(text.as_str(), "ζη");
    assert_eq!(text.char_count(), 2);
}

#[test]
fn seqlock_from_snapshot_non_empty_root_clear_and_iter_fast_path() {
    let snap = TreeSnapshot {
        nodes: vec![
            SnapshotNode {
                edge: "root".to_string(),
                tenants: vec![("t1".to_string(), 1)],
                child_count: 1,
            },
            SnapshotNode {
                edge: "leaf".to_string(),
                tenants: vec![("t1".to_string(), 2)],
                child_count: 0,
            },
        ],
    };
    let tree = Tree::from_snapshot(&snap);
    assert_eq!(tree.root.text.as_str(), "root");
    assert_eq!(tree.root.text.char_count(), 4);
    assert_eq!(tree.tenant_char_size(&tenant("t1")), 4 + 4 + NODE_WEIGHT);

    let mut iter = tree.iter_entries();
    assert_eq!(iter.next().unwrap().0, "");
    PATH_LOOKUP_RETRY_OVERRIDE.with(|cell| cell.set(Some(0)));
    assert_eq!(iter.next().unwrap().0, "leaf");
    assert_eq!(
        PATH_LOOKUP_RETRY_OVERRIDE.with(std::cell::Cell::take),
        Some(0)
    );

    tree.clear();
    assert_eq!(tree.root.text.as_str(), "");
    assert_eq!(tree.root.text.char_count(), 0);

    let same_char_tree = Tree::new();
    same_char_tree.insert_text("aa", "t1");
    let leaf = Arc::clone(same_char_tree.root.children.get(&'a').unwrap().value());
    let split_node = Arc::new(Node {
        children: new_children_map(),
        text: NodeText::new("a".to_string()),
        tenant_last_access_time: new_tenant_map(),
        parent: RwLock::new(Some(Arc::downgrade(&same_char_tree.root))),
        parent_ptr: AtomicUsize::new(Arc::as_ptr(&same_char_tree.root) as usize),
        last_tenant: RwLock::new(None),
        path_hash: AtomicU64::new(0),
    });
    let g = leaf.text.write_guard();
    let split = g.plan_split("a", None).expect("split aa");
    leaf.reparent(g, split.suffix_base, split.suffix_chars, &split_node);
    same_char_tree.root.children.remove(&'a');
    same_char_tree.active_merges.fetch_add(1, Ordering::AcqRel);
    PATH_LOOKUP_RETRY_OVERRIDE.with(|cell| cell.set(Some(1)));
    assert_eq!(
        path_from_root_status(
            &same_char_tree.root,
            &leaf,
            &same_char_tree.active_merges,
            &same_char_tree.merge_epoch,
        ),
        PathLookup::RetryExhausted
    );
    same_char_tree.active_merges.fetch_sub(1, Ordering::AcqRel);

    let race_tree = Tree::new();
    race_tree.insert_text("aa", "t1");
    let race_leaf = Arc::clone(race_tree.root.children.get(&'a').unwrap().value());
    let race_split = Arc::new(Node {
        children: new_children_map(),
        text: NodeText::new("a".to_string()),
        tenant_last_access_time: new_tenant_map(),
        parent: RwLock::new(Some(Arc::downgrade(&race_tree.root))),
        parent_ptr: AtomicUsize::new(Arc::as_ptr(&race_tree.root) as usize),
        last_tenant: RwLock::new(None),
        path_hash: AtomicU64::new(0),
    });
    let status = thread::scope(|scope| {
        let Entry::Occupied(mut entry) = race_tree.root.children.entry('a') else {
            panic!("expected occupied edge");
        };
        let lookup = scope.spawn(|| {
            path_from_root_status(
                &race_tree.root,
                &race_leaf,
                &race_tree.active_merges,
                &race_tree.merge_epoch,
            )
        });
        while Arc::strong_count(&race_tree.root) < 2 {
            thread::yield_now();
        }
        race_split.children.insert('a', Arc::clone(&race_leaf));
        let g = race_leaf.text.write_guard();
        let split = g.plan_split("a", None).expect("split aa");
        race_leaf.reparent(g, split.suffix_base, split.suffix_chars, &race_split);
        entry.insert(Arc::clone(&race_split));
        drop(entry);
        lookup.join().unwrap()
    });
    assert_eq!(status, PathLookup::Found("aa".to_string()));
}

#[test]
fn seqlock_concurrent_utf8_splits_and_lock_free_reads() {
    let tree = Tree::new();
    let prompts: Vec<String> = [
        "こんにちは世界/alpha/one",
        "こんにちは世界/alpha/two",
        "こんにちは世界/beta/three",
        "こんにちは/gamma/four",
        "café résumé/naïve/1",
        "café résumé/naïve/2",
        "café/other/3",
        "αβγδεζηθικλ/x",
        "αβγδεζη/y",
        "αβγ/z",
    ]
    .into_iter()
    .map(String::from)
    .collect();
    let pinned = [&prompts[0], &prompts[4], &prompts[7]];
    for p in pinned {
        tree.insert_text(p, "w0");
    }
    let stop = AtomicBool::new(false);
    struct StopOnDrop<'a>(&'a AtomicBool);
    impl Drop for StopOnDrop<'_> {
        fn drop(&mut self) {
            self.0.store(true, Ordering::Relaxed);
        }
    }

    thread::scope(|scope| {
        let _stop_guard = StopOnDrop(&stop);
        for r in 0..4 {
            let tree = &tree;
            let prompts = &prompts;
            let stop = &stop;
            scope.spawn(move || {
                let mut i = r;
                while !stop.load(Ordering::Relaxed) {
                    let p = &prompts[i % prompts.len()];
                    let chars = p.chars().count();
                    let m1 = tree.match_prefix_with_counts(p);
                    assert_eq!(m1.input_char_count, chars);
                    assert!(m1.matched_char_count <= chars);
                    let m2 = tree.match_and_insert_with(p, |_| None);
                    assert_eq!(m2.input_char_count, chars);
                    assert!(m2.matched_char_count <= chars);
                    let expected = pinned[i % pinned.len()];
                    assert_eq!(tree.prefix_match_tenant(expected, "w0"), *expected);
                    i += 1;
                }
            });
        }
        let writers: Vec<_> = (0..2)
            .map(|w| {
                let tree = &tree;
                let prompts = &prompts;
                scope.spawn(move || {
                    let tenant_name = format!("w{w}");
                    for round in 0..64 {
                        for (j, p) in prompts.iter().enumerate() {
                            if (j + round) % 2 == w {
                                tree.insert_text(p, &tenant_name);
                            } else {
                                tree.match_and_insert(p, &tenant_name);
                            }
                        }
                    }
                })
            })
            .collect();
        let snap_tree = Tree::new();
        for p in prompts.iter().take(4) {
            snap_tree.insert_text(p, "w2");
        }
        tree.merge_tree(&snap_tree);
        for w in writers {
            w.join().unwrap();
        }
        stop.store(true, Ordering::Relaxed);
    });

    for p in &prompts {
        let res = tree.match_prefix_with_counts(p);
        assert_eq!(res.matched_char_count, p.chars().count());
        assert_eq!(tree.prefix_match_tenant(p, "w0"), *p);
    }
    assert_eq!(
        tree.get_tenant_char_count(),
        tree.get_used_size_per_tenant()
    );

    let pruned = Tree::new();
    pruned.insert_text("c-live", "prune-t");
    pruned.insert_text("z-other/sub", "other-t");
    pruned.insert_text("z-other/two", "other-t");
    let z = Arc::clone(pruned.root.children.get(&'z').unwrap().value());
    let z_sub = Arc::clone(z.children.get(&'s').unwrap().value());
    z_sub
        .tenant_last_access_time
        .insert(intern_tenant("prune-t"), 1);
    pruned.remove_tenant_all(&tenant("prune-t"));
    assert!(z_sub.tenant_last_access_time.contains_key("prune-t"));
}

#[test]
fn split_prefix_bounds_retained_text_buffers() {
    fn retained_and_live_bytes(tree: &Tree) -> (usize, usize, usize) {
        let mut live_bytes = 0usize;
        let mut bufs: HashMap<*const u8, usize> = HashMap::new();
        let mut stack: Vec<NodeRef> = tree
            .root
            .children
            .iter()
            .map(|e| Arc::clone(e.value()))
            .collect();
        while let Some(node) = stack.pop() {
            live_bytes += node.text.as_str().len();
            bufs.insert(
                Arc::as_ptr(&node.text.buf).cast::<u8>(),
                node.text.buf.len(),
            );
            for child in &node.children {
                stack.push(Arc::clone(child.value()));
            }
        }
        (bufs.values().sum(), live_bytes, bufs.len())
    }

    let under_half_copy = Tree::new();
    under_half_copy.insert_text("abcdefgh", "t1");
    under_half_copy.insert_text("abcX", "t2");
    let p_under = Arc::clone(under_half_copy.root.children.get(&'a').unwrap().value());
    let s_under = Arc::clone(p_under.children.get(&'d').unwrap().value());
    assert!(!Arc::ptr_eq(&p_under.text.buf, &s_under.text.buf));
    assert_eq!(p_under.text.buf.len(), 3);
    assert_eq!(p_under.text.as_str(), "abc");
    assert_eq!(s_under.text.as_str(), "defgh");

    let half_share = Tree::new();
    half_share.insert_text("abcdefgh", "t1");
    half_share.insert_text("abcdX", "t2");
    let p_half = Arc::clone(half_share.root.children.get(&'a').unwrap().value());
    let s_half = Arc::clone(p_half.children.get(&'e').unwrap().value());
    assert!(Arc::ptr_eq(&p_half.text.buf, &s_half.text.buf));
    assert_eq!(p_half.text.buf.len(), 8);
    assert_eq!(p_half.text.as_str(), "abcd");
    assert_eq!(s_half.text.as_str(), "efgh");

    let over_half_share = Tree::new();
    over_half_share.insert_text("abcdefgh", "t1");
    over_half_share.insert_text("abcdeX", "t2");
    let p_over = Arc::clone(over_half_share.root.children.get(&'a').unwrap().value());
    let s_over = Arc::clone(p_over.children.get(&'f').unwrap().value());
    assert!(Arc::ptr_eq(&p_over.text.buf, &s_over.text.buf));
    assert_eq!(p_over.text.buf.len(), 8);
    assert_eq!(p_over.text.as_str(), "abcde");
    assert_eq!(s_over.text.as_str(), "fgh");

    let multi = Tree::new();
    multi.insert_text("abcdefghij", "t1");
    multi.insert_text("abcdefX", "t2");
    multi.insert_text("abcdefghY", "t3");
    multi.insert_text("abcZ", "t4");
    for (text, len) in [
        ("abcdefghij", 10),
        ("abcdefX", 7),
        ("abcdefghY", 9),
        ("abcZ", 4),
    ] {
        assert_eq!(multi.match_prefix_with_counts(text).matched_char_count, len);
    }
    let m_a = Arc::clone(multi.root.children.get(&'a').unwrap().value());
    let m_d = Arc::clone(m_a.children.get(&'d').unwrap().value());
    let m_g = Arc::clone(m_d.children.get(&'g').unwrap().value());
    let m_i = Arc::clone(m_g.children.get(&'i').unwrap().value());
    assert_eq!(m_a.text.as_str(), "abc");
    assert_eq!(m_d.text.as_str(), "def");
    assert_eq!(m_g.text.as_str(), "gh");
    assert_eq!(m_i.text.as_str(), "ij");
    assert!(!Arc::ptr_eq(&m_a.text.buf, &m_d.text.buf));
    assert!(Arc::ptr_eq(&m_d.text.buf, &m_g.text.buf));
    assert!(Arc::ptr_eq(&m_g.text.buf, &m_i.text.buf));

    let full = "a".repeat(128);
    let balanced = Tree::new();
    balanced.insert_text(&full, "t0");
    let mut step = full.len() / 2;
    while step > 0 {
        for pos in (step..full.len()).step_by(step * 2) {
            balanced.insert_text(&full[..pos], "t0");
        }
        step /= 2;
    }
    let (bal_retained, bal_live, bal_bufs) = retained_and_live_bytes(&balanced);
    assert_eq!(bal_live, full.len());
    assert!(
        bal_retained <= 2 * bal_live,
        "balanced retained {bal_retained} bytes for {bal_live} live across {bal_bufs} buffers"
    );

    let descending = Tree::new();
    descending.insert_text(&full, "t0");
    for len in (1..full.len()).rev() {
        descending.insert_text(&full[..len], "t0");
    }
    let (retained, live, unique_bufs) = retained_and_live_bytes(&descending);
    assert_eq!(live, full.len());
    assert!(
        retained <= 2 * live,
        "retained {retained} bytes for {live} live bytes across {unique_bufs} buffers"
    );
    assert!(unique_bufs <= 8);

    let ascending = Tree::new();
    ascending.insert_text(&full, "t0");
    for len in 1..full.len() {
        ascending.insert_text(&full[..len], "t0");
    }
    let (asc_retained, asc_live, _) = retained_and_live_bytes(&ascending);
    assert_eq!(asc_live, full.len());
    assert!(asc_retained <= 2 * asc_live);

    let repeated_copy = Tree::new();
    let hundred = "b".repeat(100);
    repeated_copy.insert_text(&hundred, "t0");
    for cut in [50, 49, 23, 10, 4, 1] {
        repeated_copy.insert_text(&hundred[..cut], "t0");
    }
    let (rep_retained, rep_live, _) = retained_and_live_bytes(&repeated_copy);
    assert_eq!(rep_live, hundred.len());
    assert!(rep_retained <= 2 * rep_live);

    let evict = Tree::new();
    let large = format!("p{}", "x".repeat(4095));
    evict.insert_text(&large, "t_suffix");
    let large_buf_weak = {
        let leaf = Arc::clone(evict.root.children.get(&'p').unwrap().value());
        Arc::downgrade(&leaf.text.buf)
    };
    evict.insert_text("py", "t_prefix");
    evict.remove_tenant_all(&tenant("t_suffix"));
    assert!(large_buf_weak.upgrade().is_none());
    let prefix_node = Arc::clone(evict.root.children.get(&'p').unwrap().value());
    assert_eq!(prefix_node.text.as_str(), "p");
    assert_eq!(prefix_node.text.buf.len(), 1);
    let (retained_after, live_after, _) = retained_and_live_bytes(&evict);
    assert_eq!(live_after, 2);
    assert_eq!(retained_after, 2);
}

#[test]
fn merge_tree_concurrent_split_and_exact_edge_preserve_paths_and_counts() {
    fn assert_parent_links_valid(node: &NodeRef) {
        let expected = Arc::as_ptr(node) as usize;
        for entry in &node.children {
            let child = entry.value();
            assert_eq!(child.parent_ptr.load(Ordering::Acquire), expected);
            assert_parent_links_valid(child);
        }
    }

    let cases = [
        ("abax", "aby", "abc"),
        ("aab", "ac", "aaZ"),
        ("abcd", "abcd", "abX"),
        ("abcd", "abcdef", "abX"),
    ];
    for (local_text, remote_text, insert_text) in cases {
        for round in 0..64 {
            let tree = Tree::new();
            tree.insert_text(local_text, "t_local");
            let remote = Tree::new();
            remote.insert_text(remote_text, "t_rem");
            let node = Arc::clone(tree.root.children.get(&'a').unwrap().value());

            let barrier = std::sync::Barrier::new(2);
            let merge_first = round % 4 < 2;
            thread::scope(|scope| {
                let held = (round % 2 == 0).then(|| node.text.write_lock.lock());
                let h1 = scope.spawn(|| {
                    barrier.wait();
                    if merge_first {
                        tree.merge_tree(&remote);
                    } else {
                        tree.insert_text(insert_text, "t_ins");
                    }
                });
                let h2 = scope.spawn(|| {
                    barrier.wait();
                    if merge_first {
                        tree.insert_text(insert_text, "t_ins");
                    } else {
                        tree.merge_tree(&remote);
                    }
                });
                if let Some(guard) = held {
                    while Arc::strong_count(&node) < 3 {
                        thread::yield_now();
                    }
                    drop(guard);
                }
                h1.join().unwrap();
                h2.join().unwrap();
            });

            assert_parent_links_valid(&tree.root);
            for text in [local_text, remote_text, insert_text] {
                assert_eq!(
                    tree.match_prefix_with_counts(text).matched_char_count,
                    text.chars().count(),
                    "lost path {text} in case ({local_text}, {remote_text}, {insert_text})"
                );
            }
            assert_eq!(
                tree.get_tenant_char_count(),
                tree.get_used_size_per_tenant(),
                "count mismatch in case ({local_text}, {remote_text}, {insert_text})"
            );
            for name in ["t_rem", "t_local", "t_ins"] {
                let t = tenant(name);
                tree.remove_tenant_all(&t);
                assert_eq!(tree.tenant_char_size(&t), 0);
                assert!(!tree.tenant_char_count.contains_key(name));
            }
            assert_eq!(tree.total_char_size(), 0);
        }
    }
}

#[test]
fn node_text_debug_omits_purged_suffix_bytes() {
    let tree = Tree::new();
    tree.insert_text("hello world", "t_a");
    tree.insert_text("hello there", "t_b");
    tree.remove_tenant_all(&tenant("t_a"));
    let formatted = format!("{tree:?}");
    assert!(formatted.contains("NodeText(\"hello \")"));
    assert!(formatted.contains("NodeText(\"there\")"));
    assert!(!formatted.contains("world"));
}

#[test]
fn merge_tree_self_and_reciprocal_concurrent_do_not_deadlock() {
    fn assert_parent_links(node: &NodeRef) {
        let expected = Arc::as_ptr(node) as usize;
        for entry in &node.children {
            let child = entry.value();
            assert_eq!(child.parent_ptr.load(Ordering::Acquire), expected);
            assert_parent_links(child);
        }
    }

    let self_tree = Tree::new();
    self_tree.insert_text("hello world", "t1");
    self_tree.insert_text("hello there", "t2");
    self_tree.insert_text("alpha", "t1");
    let epoch_before = self_tree.merge_epoch.load(Ordering::Relaxed);
    self_tree.merge_tree(&self_tree);
    assert_eq!(self_tree.merge_epoch.load(Ordering::Relaxed), epoch_before);
    assert_eq!(
        self_tree.get_tenant_char_count(),
        self_tree.get_used_size_per_tenant()
    );

    let left_keys = [
        "alpha/one",
        "alpha/two",
        "beta/prefix",
        "gamma/shared",
        "only_l",
    ];
    let right_keys = [
        "alpha/three",
        "alpha/two",
        "beta/prefix/deep",
        "gamma/split",
        "only_r",
    ];
    for _ in 0..64 {
        let t1 = Tree::new();
        let t2 = Tree::new();
        for key in left_keys {
            t1.insert_text(key, "t_shared");
            t1.insert_text(key, "t_left");
        }
        for key in right_keys {
            t2.insert_text(key, "t_shared");
            t2.insert_text(key, "t_right");
        }
        let barrier = std::sync::Barrier::new(2);
        thread::scope(|scope| {
            let h1 = scope.spawn(|| {
                barrier.wait();
                t1.merge_tree(&t2);
            });
            let h2 = scope.spawn(|| {
                barrier.wait();
                t2.merge_tree(&t1);
            });
            h1.join().unwrap();
            h2.join().unwrap();
        });
        for tree in [&t1, &t2] {
            assert_parent_links(&tree.root);
            for key in left_keys.into_iter().chain(right_keys) {
                assert_eq!(
                    tree.match_prefix_with_counts(key).matched_char_count,
                    key.chars().count(),
                    "missing path {key} after reciprocal merge"
                );
            }
            assert_eq!(
                tree.get_tenant_char_count(),
                tree.get_used_size_per_tenant()
            );
        }
    }
}

#[test]
fn merge_tree_vacant_entry_ignores_concurrent_remote_split() {
    fn assert_edges_and_parents(node: &NodeRef) {
        let expected = Arc::as_ptr(node) as usize;
        for entry in &node.children {
            let child = entry.value();
            assert_eq!(child.parent_ptr.load(Ordering::Acquire), expected);
            assert_eq!(child.text.as_str().chars().next(), Some(*entry.key()));
            assert_edges_and_parents(child);
        }
    }

    let remote = Tree::new();
    remote.insert_text("alpha_edge/one", "t_rem");
    remote.insert_text("alpha_edge/two", "t_rem");
    remote.insert_text("hello_edge/one", "t_rem");
    remote.insert_text("hello_edge/two", "t_rem");

    let order: Vec<char> = remote.root.children.iter().map(|e| *e.key()).collect();
    assert_eq!(order.len(), 2);
    let (occupied_key, vacant_key) = (order[0], order[1]);
    let (occupied_base, vacant_p1, vacant_p2, vacant_split, vacant_after) = if occupied_key == 'a' {
        (
            "alpha_edge/one",
            "hello_edge/one",
            "hello_edge/two",
            "helX",
            "hz_after",
        )
    } else {
        (
            "hello_edge/one",
            "alpha_edge/one",
            "alpha_edge/two",
            "alpX",
            "az_after",
        )
    };

    let local = Tree::new();
    local.insert_text(occupied_base, "t_loc");
    let remote_blocker = Arc::clone(remote.root.children.get(&occupied_key).unwrap().value());
    let remote_vacant = Arc::clone(remote.root.children.get(&vacant_key).unwrap().value());

    struct SetOnDrop<'a>(&'a AtomicBool);
    impl Drop for SetOnDrop<'_> {
        fn drop(&mut self) {
            self.0.store(true, Ordering::Release);
        }
    }

    let merge_done = AtomicBool::new(false);
    thread::scope(|scope| {
        let guard = remote_blocker.last_tenant.write();
        let handle = scope.spawn(|| {
            let _done = SetOnDrop(&merge_done);
            local.merge_tree(&remote);
        });
        while Arc::strong_count(&remote_vacant) < 3 && !merge_done.load(Ordering::Acquire) {
            thread::yield_now();
        }
        if merge_done.load(Ordering::Acquire) {
            drop(guard);
            handle.join().unwrap();
            panic!("merge_tree returned without blocking on remote blocker");
        }
        drop(remote.root.children.entry(vacant_key));
        remote.insert_text(vacant_split, "t_split");
        assert_ne!(remote_vacant.text.as_str().chars().next(), Some(vacant_key));
        drop(guard);
        handle.join().unwrap();
    });

    assert_edges_and_parents(&local.root);
    for path in [occupied_base, vacant_p1, vacant_p2] {
        assert_eq!(
            local.match_prefix_with_counts(path).matched_char_count,
            path.chars().count(),
            "lost path {path} after concurrent remote split"
        );
    }
    local.insert_text(vacant_after, "t_after");
    assert_eq!(
        local
            .match_prefix_with_counts(vacant_after)
            .matched_char_count,
        vacant_after.chars().count()
    );
    assert_edges_and_parents(&local.root);
    assert_eq!(
        local.get_tenant_char_count(),
        local.get_used_size_per_tenant()
    );
    for name in ["t_rem", "t_loc", "t_after"] {
        let t = tenant(name);
        local.remove_tenant_all(&t);
        assert_eq!(local.tenant_char_size(&t), 0);
    }
    assert_eq!(local.total_char_size(), 0);
    assert!(local.root.children.is_empty());
}

#[test]
fn merge_tree_split_and_evict_preserves_remote_tenants() {
    let probe = Tree::new();
    probe.insert_text("a1", "t_blk");
    probe.insert_text("zbcd", "t_rem");
    let order: Vec<char> = probe.root.children.iter().map(|e| *e.key()).collect();
    assert_eq!(order.len(), 2);
    let (blk_ch, tgt_ch) = (order[0], order[1]);
    let blk_key = format!("{blk_ch}1");
    let tgt_full = format!("{tgt_ch}bcd");
    let tgt_pfx = format!("{tgt_ch}b");

    struct SetOnDrop<'a>(&'a AtomicBool);
    impl Drop for SetOnDrop<'_> {
        fn drop(&mut self) {
            self.0.store(true, Ordering::Release);
        }
    }

    let local_shapes = [
        Some(tgt_full.clone()),
        Some(tgt_ch.to_string()),
        Some(format!("{tgt_ch}x")),
        None,
    ];
    for local_key in local_shapes {
        let remote = Tree::new();
        remote.insert_text(&blk_key, "t_blk");
        remote.insert_text(&tgt_full, "t_rem");
        let remote_blk = Arc::clone(remote.root.children.get(&blk_ch).unwrap().value());
        let remote_tgt = Arc::clone(remote.root.children.get(&tgt_ch).unwrap().value());

        let local = Tree::new();
        local.insert_text(&blk_key, "t_loc");
        if let Some(ref lk) = local_key {
            local.insert_text(lk, "t_loc");
        }

        let merge_done = AtomicBool::new(false);
        thread::scope(|scope| {
            let guard = remote_blk.last_tenant.write();
            let handle = scope.spawn(|| {
                let _done = SetOnDrop(&merge_done);
                local.merge_tree(&remote);
            });
            while Arc::strong_count(&remote_tgt) < 3 && !merge_done.load(Ordering::Acquire) {
                thread::yield_now();
            }
            if merge_done.load(Ordering::Acquire) {
                drop(guard);
                handle.join().unwrap();
                panic!("merge_tree returned without blocking on remote blocker");
            }
            drop(remote.root.children.entry(tgt_ch));
            remote.insert_text(&tgt_pfx, "t_rem");
            remote.evict_tenant_by_size(NODE_WEIGHT + 2);
            assert!(remote_tgt.tenant_last_access_time.is_empty());
            assert_eq!(remote.prefix_match_tenant(&tgt_pfx, "t_rem"), tgt_pfx);
            drop(guard);
            handle.join().unwrap();
        });

        let matched = local.match_prefix_with_counts(&tgt_full);
        assert_eq!(matched.matched_char_count, 4);
        assert_ne!(matched.tenant.as_ref(), "empty");
        assert!(matched
            .matched_tenants
            .iter()
            .any(|t| t.as_ref() == "t_rem"));
        assert_eq!(local.prefix_match_tenant(&tgt_pfx, "t_rem"), tgt_pfx);
        assert_eq!(local.prefix_match_tenant(&tgt_full, "t_rem"), tgt_full);
        if let Some(ref lk) = local_key {
            assert_eq!(local.prefix_match_tenant(lk, "t_loc"), *lk);
        }
        assert_eq!(
            local.get_tenant_char_count(),
            local.get_used_size_per_tenant()
        );
        for name in ["t_blk", "t_rem", "t_loc"] {
            let t = tenant(name);
            local.remove_tenant_all(&t);
            assert_eq!(local.tenant_char_size(&t), 0);
        }
        assert_eq!(local.total_char_size(), 0);
        assert!(local.root.children.is_empty());
    }
}

#[test]
fn paused_iter_entries_drops_evicted_split_suffix_buffer() {
    let tree = Tree::new();
    let big = "a".repeat(1 << 20);
    tree.insert_text(&big, "t_big");
    let buf_weak = {
        let leaf = Arc::clone(tree.root.children.get(&'a').unwrap().value());
        Arc::downgrade(&leaf.text.buf)
    };

    let mut iter = tree.iter_entries();
    assert_eq!(iter.next().expect("root entry").0, "");

    tree.insert_text(&big[..big.len() - 1], "t_big");
    tree.remove_tenant_all(&tenant("t_big"));
    assert!(
        buf_weak.upgrade().is_none(),
        "paused iterator must not retain evicted split suffix buffer"
    );
    assert!(iter.next().is_none());

    let sibling = Tree::new();
    sibling.insert_text("alpha", "t1");
    sibling.insert_text("beta", "t2");
    let mut sib_iter = sibling.iter_entries();
    assert_eq!(sib_iter.next().expect("root entry").0, "");
    sibling.remove_tenant_all(&tenant("t1"));
    let rest: Vec<String> = sib_iter.map(|(p, _)| p).collect();
    assert_eq!(rest, vec!["beta"]);

    let active = Tree::new();
    let kx = format!("{big}x");
    active.insert_text(&big, "t_big");
    active.insert_text(&kx, "t_big");
    active.insert_text("beta", "t_keep");
    let active_buf_weak = {
        let node_k = Arc::clone(active.root.children.get(&'a').unwrap().value());
        Arc::downgrade(&node_k.text.buf)
    };
    let mut active_iter = active.iter_entries();
    assert_eq!(active_iter.next().expect("root entry").0, "");
    assert_eq!(active_iter.next().expect("K entry").0, big);
    active.insert_text(&big[..big.len() - 1], "t_big");
    active.remove_tenant_all(&tenant("t_big"));
    assert!(
        active_buf_weak.upgrade().is_none(),
        "paused iterator active frame must not retain evicted split suffix buffer"
    );
    let tail: Vec<String> = active_iter.map(|(p, _)| p).collect();
    assert_eq!(tail, vec!["beta"]);
}

#[test]
fn snapshot_concurrent_split_never_emits_truncated_root_edge() {
    let probe = Tree::new();
    probe.insert_text("alpha", "t_a");
    probe.insert_text("bcde", "t_b");
    let order: Vec<char> = probe.root.children.iter().map(|e| *e.key()).collect();
    assert_eq!(order.len(), 2);
    let (blk_ch, tgt_ch) = (order[0], order[1]);
    let blk_key = format!("{blk_ch}lpha");
    let tgt_key = format!("{tgt_ch}cde");
    let split_key = format!("{tgt_ch}cX");

    let tree = Tree::new();
    tree.insert_text(&blk_key, "t_a");
    tree.insert_text(&tgt_key, "t_b");
    let blk = Arc::clone(tree.root.children.get(&blk_ch).unwrap().value());
    let tgt = Arc::clone(tree.root.children.get(&tgt_ch).unwrap().value());

    struct SetOnDrop<'a>(&'a AtomicBool);
    impl Drop for SetOnDrop<'_> {
        fn drop(&mut self) {
            self.0.store(true, Ordering::Release);
        }
    }

    let snap_done = AtomicBool::new(false);
    let snap = thread::scope(|scope| {
        let lock = blk.last_tenant.write();
        let handle = scope.spawn(|| {
            let _done = SetOnDrop(&snap_done);
            tree.snapshot()
        });
        while Arc::strong_count(&tgt) < 3 && !snap_done.load(Ordering::Acquire) {
            thread::yield_now();
        }
        if snap_done.load(Ordering::Acquire) {
            drop(lock);
            let _ = handle.join();
            panic!("snapshot returned without blocking on first child");
        }
        drop(tree.root.children.entry(tgt_ch));
        tree.insert_text(&split_key, "t_split");
        assert_eq!(tgt.text.as_str(), "de");
        drop(lock);
        handle.join().unwrap()
    });

    assert!(snap.nodes.iter().any(|n| n.edge == tgt_key));
    assert!(!snap.nodes.iter().any(|n| n.edge == "de"));
    let restored = Tree::from_snapshot(&snap);
    assert_eq!(
        restored.match_prefix_with_counts("de").matched_char_count,
        0
    );
    assert_eq!(
        restored
            .match_prefix_with_counts(&tgt_key)
            .matched_char_count,
        4
    );
    assert_eq!(
        restored
            .match_prefix_with_counts(&blk_key)
            .matched_char_count,
        5
    );
    assert_eq!(
        restored.get_tenant_char_count(),
        restored.get_used_size_per_tenant()
    );
}

#[test]
fn merge_tree_concurrent_remote_child_insert_propagates_prefix_tenants() {
    let probe = Tree::new();
    probe.insert_text("a1", "t_blk");
    probe.insert_text("z", "A");
    let order: Vec<char> = probe.root.children.iter().map(|e| *e.key()).collect();
    assert_eq!(order.len(), 2);
    let (blk_ch, tgt_ch) = (order[0], order[1]);
    let blk_key = format!("{blk_ch}1");

    struct SetOnDrop<'a>(&'a AtomicBool);
    impl Drop for SetOnDrop<'_> {
        fn drop(&mut self) {
            self.0.store(true, Ordering::Release);
        }
    }

    let cases: Vec<(Option<String>, String, String, usize)> = vec![
        (
            None,
            tgt_ch.to_string(),
            format!("{tgt_ch}b"),
            2 * (1 + NODE_WEIGHT),
        ),
        (
            Some(format!("{tgt_ch}a")),
            format!("{tgt_ch}a"),
            format!("{tgt_ch}ab"),
            (2 + NODE_WEIGHT) + (1 + NODE_WEIGHT),
        ),
        (
            Some(tgt_ch.to_string()),
            format!("{tgt_ch}a"),
            format!("{tgt_ch}ab"),
            3 * (1 + NODE_WEIGHT),
        ),
        (
            Some(format!("{tgt_ch}x")),
            format!("{tgt_ch}a"),
            format!("{tgt_ch}ab"),
            3 * (1 + NODE_WEIGHT),
        ),
    ];

    for (local_key, remote_pfx, remote_child, expected_b_size) in cases {
        let remote = Tree::new();
        remote.insert_text(&blk_key, "t_blk");
        remote.insert_text(&remote_pfx, "A");
        let remote_blk = Arc::clone(remote.root.children.get(&blk_ch).unwrap().value());
        let remote_tgt = Arc::clone(remote.root.children.get(&tgt_ch).unwrap().value());

        let local = Tree::new();
        if let Some(ref lk) = local_key {
            local.insert_text(lk, "L");
        }

        let merge_done = AtomicBool::new(false);
        thread::scope(|scope| {
            let guard = remote_blk.last_tenant.write();
            let handle = scope.spawn(|| {
                let _done = SetOnDrop(&merge_done);
                local.merge_tree(&remote);
            });
            while Arc::strong_count(&remote_tgt) < 3 && !merge_done.load(Ordering::Acquire) {
                thread::yield_now();
            }
            if merge_done.load(Ordering::Acquire) {
                drop(guard);
                handle.join().unwrap();
                panic!("merge_tree returned without blocking on remote blocker");
            }
            drop(remote.root.children.entry(tgt_ch));
            remote.insert_text(&remote_child, "B");
            drop(guard);
            handle.join().unwrap();
        });

        assert_eq!(local.prefix_match_tenant(&remote_child, "B"), remote_child);
        assert_eq!(local.prefix_match_tenant(&remote_pfx, "A"), remote_pfx);
        assert!(local.root.tenant_last_access_time.contains_key("B"));
        assert_eq!(local.tenant_char_size(&tenant("B")), expected_b_size);
        assert_eq!(
            local.get_tenant_char_count(),
            local.get_used_size_per_tenant()
        );
        for name in ["t_blk", "A", "B", "L"] {
            let t = tenant(name);
            local.remove_tenant_all(&t);
            assert_eq!(local.tenant_char_size(&t), 0);
        }
        assert_eq!(local.total_char_size(), 0);
        assert!(local.root.children.is_empty());
    }
}

#[test]
fn snapshot_concurrent_split_purge_evict_and_child_insert_preserve_invariants() {
    let probe = Tree::new();
    probe.insert_text("alpha", "t_a");
    probe.insert_text("carpet", "A");
    let order: Vec<char> = probe.root.children.iter().map(|e| *e.key()).collect();
    assert_eq!(order.len(), 2);
    let (blk_ch, tgt_ch) = (order[0], order[1]);
    let blk_key = format!("{blk_ch}lpha");
    let carpet_key = format!("{tgt_ch}arpet");
    let car_key = format!("{tgt_ch}ar");

    struct SetOnDrop<'a>(&'a AtomicBool);
    impl Drop for SetOnDrop<'_> {
        fn drop(&mut self) {
            self.0.store(true, Ordering::Release);
        }
    }

    let tree = Tree::new();
    tree.insert_text(&blk_key, "t_a");
    tree.insert_text(&carpet_key, "A");
    let blk = Arc::clone(tree.root.children.get(&blk_ch).unwrap().value());
    let carpet = Arc::clone(tree.root.children.get(&tgt_ch).unwrap().value());

    let snap_done = AtomicBool::new(false);
    let snap = thread::scope(|scope| {
        let lock = blk.last_tenant.write();
        let handle = scope.spawn(|| {
            let _done = SetOnDrop(&snap_done);
            tree.snapshot()
        });
        while Arc::strong_count(&carpet) < 3 && !snap_done.load(Ordering::Acquire) {
            thread::yield_now();
        }
        if snap_done.load(Ordering::Acquire) {
            drop(lock);
            let _ = handle.join();
            panic!("snapshot returned without blocking on first child");
        }
        drop(tree.root.children.entry(tgt_ch));
        tree.insert_text(&car_key, "B");
        tree.remove_tenant_all(&tenant("A"));
        assert_eq!(carpet.text.as_str(), "pet");
        assert!(carpet.tenant_last_access_time.is_empty());
        drop(lock);
        handle.join().unwrap()
    });

    let receiver = Tree::new();
    receiver.insert_text(&car_key, "B");
    receiver.merge_snapshot(&snap);
    let matched = receiver.match_prefix_with_counts(&carpet_key);
    assert_eq!(matched.matched_char_count, 6);
    assert_eq!(matched.tenant.as_ref(), "A");
    assert_eq!(receiver.prefix_match_tenant(&car_key, "B"), car_key);
    assert_eq!(receiver.prefix_match_tenant(&carpet_key, "A"), carpet_key);
    assert_eq!(
        receiver.get_tenant_char_count(),
        receiver.get_used_size_per_tenant()
    );

    let evict_tree = Tree::new();
    evict_tree.insert_text(&blk_key, "t_a");
    evict_tree.insert_text(&carpet_key, "t_b");
    let e_blk = Arc::clone(evict_tree.root.children.get(&blk_ch).unwrap().value());
    let e_tgt = Arc::clone(evict_tree.root.children.get(&tgt_ch).unwrap().value());
    let evict_done = AtomicBool::new(false);
    let evict_snap = thread::scope(|scope| {
        let lock = e_blk.last_tenant.write();
        let handle = scope.spawn(|| {
            let _done = SetOnDrop(&evict_done);
            evict_tree.snapshot()
        });
        while Arc::strong_count(&e_tgt) < 3 && !evict_done.load(Ordering::Acquire) {
            thread::yield_now();
        }
        assert!(!evict_done.load(Ordering::Acquire));
        drop(evict_tree.root.children.entry(tgt_ch));
        evict_tree.evict_by_tenant(&tenant("t_b"), 0);
        assert!(e_tgt.tenant_last_access_time.is_empty());
        drop(lock);
        handle.join().unwrap()
    });
    let restored_evict = Tree::from_snapshot(&evict_snap);
    let evict_match = restored_evict.match_prefix_with_counts(&carpet_key);
    assert_eq!(evict_match.matched_char_count, 6);
    assert_eq!(evict_match.tenant.as_ref(), "t_b");

    let insert_tree = Tree::new();
    insert_tree.insert_text(&blk_key, "t_a");
    let tgt_pfx = tgt_ch.to_string();
    let tgt_child = format!("{tgt_ch}b");
    insert_tree.insert_text(&tgt_pfx, "A");
    let i_blk = Arc::clone(insert_tree.root.children.get(&blk_ch).unwrap().value());
    let i_tgt = Arc::clone(insert_tree.root.children.get(&tgt_ch).unwrap().value());
    let insert_done = AtomicBool::new(false);
    let insert_snap = thread::scope(|scope| {
        let lock = i_blk.last_tenant.write();
        let handle = scope.spawn(|| {
            let _done = SetOnDrop(&insert_done);
            insert_tree.snapshot()
        });
        while Arc::strong_count(&i_tgt) < 3 && !insert_done.load(Ordering::Acquire) {
            thread::yield_now();
        }
        assert!(!insert_done.load(Ordering::Acquire));
        drop(insert_tree.root.children.entry(tgt_ch));
        insert_tree.insert_text(&tgt_child, "B");
        drop(lock);
        handle.join().unwrap()
    });
    let restored_insert = Tree::from_snapshot(&insert_snap);
    assert_eq!(
        restored_insert.prefix_match_tenant(&tgt_child, "B"),
        tgt_child
    );
    assert_eq!(
        restored_insert.tenant_char_size(&tenant("B")),
        2 * (1 + NODE_WEIGHT)
    );
    assert_eq!(
        restored_insert.get_tenant_char_count(),
        restored_insert.get_used_size_per_tenant()
    );
}

#[test]
fn clone_subtree_prunes_evicted_descendant_tenants() {
    struct SetOnDrop<'a>(&'a AtomicBool);
    impl Drop for SetOnDrop<'_> {
        fn drop(&mut self) {
            self.0.store(true, Ordering::Release);
        }
    }

    let probe = Tree::new();
    probe.insert_text("a1", "t_blk");
    probe.insert_text("cat", "A");
    let order: Vec<char> = probe.root.children.iter().map(|e| *e.key()).collect();
    assert_eq!(order.len(), 2);
    let (blk_ch, cat_ch) = (order[0], order[1]);
    let blk_key = format!("{blk_ch}1");
    let cat_key = format!("{cat_ch}at");
    let cats_key = format!("{cat_ch}ats");

    // Subcase 1: cat(A) captured -> insert cats(B) -> capture s(B) -> evict_tenant_by_size(0).
    let remote = Tree::new();
    remote.insert_text(&blk_key, "t_blk");
    remote.insert_text(&cat_key, "A");
    let remote_blk = Arc::clone(remote.root.children.get(&blk_ch).unwrap().value());
    let remote_cat = Arc::clone(remote.root.children.get(&cat_ch).unwrap().value());
    let local = Tree::new();
    let done = AtomicBool::new(false);
    thread::scope(|scope| {
        let blk_guard = remote_blk.last_tenant.write();
        let handle = scope.spawn(|| {
            let _done = SetOnDrop(&done);
            local.merge_tree(&remote);
        });
        while Arc::strong_count(&remote_cat) < 3 && !done.load(Ordering::Acquire) {
            thread::yield_now();
        }
        assert!(!done.load(Ordering::Acquire));
        drop(remote.root.children.entry(cat_ch));
        remote.insert_text(&cats_key, "B");
        let remote_s = Arc::clone(remote_cat.children.get(&'s').unwrap().value());
        let s_guard = remote_s.last_tenant.write();
        drop(blk_guard);
        while Arc::strong_count(&remote_s) < 3 && !done.load(Ordering::Acquire) {
            thread::yield_now();
        }
        assert!(!done.load(Ordering::Acquire));
        drop(remote_cat.children.entry('s'));
        remote.evict_tenant_by_size(0);
        assert!(remote_cat.tenant_last_access_time.is_empty());
        assert!(remote_s.tenant_last_access_time.is_empty());
        drop(s_guard);
        handle.join().unwrap();
    });
    assert_eq!(local.tenant_char_size(&tenant("B")), 0);
    assert_eq!(local.prefix_match_tenant(&cats_key, "B"), "");
    assert_eq!(local.prefix_match_tenant(&cat_key, "A"), cat_key);
    assert!(local
        .root
        .children
        .get(&cat_ch)
        .unwrap()
        .children
        .is_empty());
    assert_eq!(
        local.get_tenant_char_count(),
        local.get_used_size_per_tenant()
    );

    // Subcase 2: multi-level partial prune keeps A's children and drops B's across two levels.
    let catsx_key = format!("{cat_ch}atsx");
    let catsy_key = format!("{cat_ch}atsy");
    let catsy1_key = format!("{cat_ch}atsy1");
    let catsy2_key = format!("{cat_ch}atsy2");
    let remote2 = Tree::new();
    remote2.insert_text(&blk_key, "t_blk");
    remote2.insert_text(&cat_key, "A");
    remote2.insert_text(&cats_key, "A");
    remote2.insert_text(&catsx_key, "A");
    remote2.insert_text(&catsy_key, "A");
    remote2.insert_text(&catsy1_key, "A");
    let r2_blk = Arc::clone(remote2.root.children.get(&blk_ch).unwrap().value());
    let r2_cat = Arc::clone(remote2.root.children.get(&cat_ch).unwrap().value());
    let r2_s = Arc::clone(r2_cat.children.get(&'s').unwrap().value());
    let r2_y = Arc::clone(r2_s.children.get(&'y').unwrap().value());
    let local2 = Tree::new();
    let done2 = AtomicBool::new(false);
    thread::scope(|scope| {
        let blk_guard = r2_blk.last_tenant.write();
        let handle = scope.spawn(|| {
            let _done = SetOnDrop(&done2);
            local2.merge_tree(&remote2);
        });
        while Arc::strong_count(&r2_cat) < 3 && !done2.load(Ordering::Acquire) {
            thread::yield_now();
        }
        assert!(!done2.load(Ordering::Acquire));
        drop(remote2.root.children.entry(cat_ch));
        remote2.insert_text(&catsy2_key, "B");
        let r2_2 = Arc::clone(r2_y.children.get(&'2').unwrap().value());
        let g2 = r2_2.last_tenant.write();
        drop(blk_guard);
        while Arc::strong_count(&r2_2) < 3 && !done2.load(Ordering::Acquire) {
            thread::yield_now();
        }
        assert!(!done2.load(Ordering::Acquire));
        drop(r2_y.children.entry('2'));
        remote2.evict_by_tenant(&tenant("B"), 0);
        drop(g2);
        handle.join().unwrap();
    });
    assert_eq!(local2.tenant_char_size(&tenant("B")), 0);
    assert_eq!(local2.prefix_match_tenant(&catsx_key, "A"), catsx_key);
    assert_eq!(local2.prefix_match_tenant(&catsy1_key, "A"), catsy1_key);
    assert_eq!(local2.prefix_match_tenant(&catsy2_key, "B"), "");
    let local2_s = Arc::clone(
        local2
            .root
            .children
            .get(&cat_ch)
            .unwrap()
            .children
            .get(&'s')
            .unwrap()
            .value(),
    );
    assert_eq!(local2_s.children.len(), 2);
    let local2_y = Arc::clone(local2_s.children.get(&'y').unwrap().value());
    assert_eq!(local2_y.children.len(), 1);
    assert!(local2_y.children.contains_key(&'1'));
    let matched = local2.match_prefix_with_counts(&catsy2_key);
    assert_eq!(matched.matched_char_count, 5);
    assert_eq!(matched.tenant.as_ref(), "A");
    assert_eq!(
        local2.get_tenant_char_count(),
        local2.get_used_size_per_tenant()
    );

    // Subcase 3: root-level remove_tenant_all after child refreshed B onto cloned_cat.
    let sub_probe = Tree::new();
    sub_probe.insert_text(&cat_key, "A");
    sub_probe.insert_text(&format!("{cat_key}s"), "A");
    sub_probe.insert_text(&format!("{cat_key}z"), "A");
    let sub_order: Vec<char> = sub_probe
        .root
        .children
        .get(&cat_ch)
        .unwrap()
        .children
        .iter()
        .map(|e| *e.key())
        .collect();
    assert_eq!(sub_order.len(), 2);
    let (first_sub, second_sub) = (sub_order[0], sub_order[1]);
    let first_key = format!("{cat_key}{first_sub}");
    let second_key = format!("{cat_key}{second_sub}");

    let remote3 = Tree::new();
    remote3.insert_text(&blk_key, "t_blk");
    remote3.insert_text(&cat_key, "A");
    remote3.insert_text(&second_key, "A");
    let r3_blk = Arc::clone(remote3.root.children.get(&blk_ch).unwrap().value());
    let r3_cat = Arc::clone(remote3.root.children.get(&cat_ch).unwrap().value());
    let r3_second = Arc::clone(r3_cat.children.get(&second_sub).unwrap().value());
    let local3 = Tree::new();
    let done3 = AtomicBool::new(false);
    thread::scope(|scope| {
        let blk_guard = r3_blk.last_tenant.write();
        let handle = scope.spawn(|| {
            let _done = SetOnDrop(&done3);
            local3.merge_tree(&remote3);
        });
        while Arc::strong_count(&r3_cat) < 3 && !done3.load(Ordering::Acquire) {
            thread::yield_now();
        }
        assert!(!done3.load(Ordering::Acquire));
        drop(remote3.root.children.entry(cat_ch));
        remote3.insert_text(&first_key, "B");
        let r3_first = Arc::clone(r3_cat.children.get(&first_sub).unwrap().value());
        let second_guard = r3_second.last_tenant.write();
        drop(blk_guard);
        while Arc::strong_count(&r3_second) < 3 && !done3.load(Ordering::Acquire) {
            thread::yield_now();
        }
        assert!(!done3.load(Ordering::Acquire));
        while Arc::strong_count(&r3_first) > 2 && !done3.load(Ordering::Acquire) {
            thread::yield_now();
        }
        assert!(!done3.load(Ordering::Acquire));
        remote3.remove_tenant_all(&tenant("B"));
        drop(second_guard);
        handle.join().unwrap();
    });
    assert_eq!(local3.tenant_char_size(&tenant("B")), 0);
    assert!(!local3.root.tenant_last_access_time.contains_key("B"));
    assert_eq!(local3.prefix_match_tenant(&first_key, "B"), "");
    assert_eq!(local3.prefix_match_tenant(&second_key, "A"), second_key);
    assert_eq!(local3.root.children.get(&cat_ch).unwrap().children.len(), 1);
    assert_eq!(
        local3.get_tenant_char_count(),
        local3.get_used_size_per_tenant()
    );
}

#[test]
fn prefix_match_tenant_retries_stale_child_after_split_and_evict() {
    struct SetOnDrop<'a>(&'a AtomicBool);
    impl Drop for SetOnDrop<'_> {
        fn drop(&mut self) {
            self.0.store(true, Ordering::Release);
        }
    }

    let tree = Tree::new();
    tree.insert_text("abcd", "T");
    let t = intern_tenant("T");
    let abcd = Arc::clone(tree.root.children.get(&'a').unwrap().value());
    let done = AtomicBool::new(false);

    let matched = thread::scope(|scope| {
        let Entry::Occupied(occ) = abcd.tenant_last_access_time.entry(TenantKey::clone(&t)) else {
            panic!("expected T on abcd");
        };
        let handle = scope.spawn(|| {
            let _done = SetOnDrop(&done);
            tree.prefix_match_tenant("abcd", "T")
        });
        while Arc::strong_count(&abcd) < 3 && !done.load(Ordering::Acquire) {
            thread::yield_now();
        }
        if done.load(Ordering::Acquire) {
            drop(occ);
            let _ = handle.join();
            panic!("prefix_match_tenant returned without capturing abcd");
        }
        let ab_tenants = new_tenant_map();
        ab_tenants.insert(TenantKey::clone(&t), get_epoch());
        let ab = Arc::new(Node {
            children: new_children_map(),
            text: NodeText::new("ab".to_string()),
            tenant_last_access_time: ab_tenants,
            parent: RwLock::new(Some(Arc::downgrade(&tree.root))),
            parent_ptr: AtomicUsize::new(Arc::as_ptr(&tree.root) as usize),
            last_tenant: RwLock::new(Some(TenantKey::clone(&t))),
            path_hash: AtomicU64::new(0),
        });
        let g = abcd.text.write_guard();
        let split = g.plan_split("ab", None).expect("split abcd at ab");
        ab.children.insert(split.first_char, Arc::clone(&abcd));
        abcd.reparent(g, split.suffix_base, split.suffix_chars, &ab);
        tree.root.children.insert('a', Arc::clone(&ab));
        occ.remove();
        handle.join().unwrap()
    });
    assert_eq!(matched, "ab");

    for _ in 0..50 {
        let live = Tree::new();
        live.insert_text("abcd", "T");
        let t = tenant("T");
        let res = thread::scope(|scope| {
            let reader = scope.spawn(|| live.prefix_match_tenant("abcd", "T"));
            live.insert_text("ab", "T");
            live.evict_by_tenant(&t, 2 + NODE_WEIGHT);
            reader.join().unwrap()
        });
        assert!(res == "ab" || res == "abcd", "unexpected match: {res:?}");
    }
}

#[test]
fn snapshot_preserves_live_descendant_after_targeted_eviction() {
    struct SetOnDrop<'a>(&'a AtomicBool);
    impl Drop for SetOnDrop<'_> {
        fn drop(&mut self) {
            self.0.store(true, Ordering::Release);
        }
    }

    let tree = Tree::new();
    tree.insert_text("a", "A");
    tree.insert_text("ab", "B");
    tree.insert_text("abc", "B");
    tree.evict_by_tenant(&tenant("B"), 2 * (1 + NODE_WEIGHT));

    let a = Arc::clone(tree.root.children.get(&'a').unwrap().value());
    let b = Arc::clone(a.children.get(&'b').unwrap().value());
    let c = Arc::clone(b.children.get(&'c').unwrap().value());
    assert!(!a.tenant_last_access_time.contains_key("B"));
    assert!(b.tenant_last_access_time.contains_key("B"));
    assert!(c.tenant_last_access_time.contains_key("B"));
    assert_eq!(tree.tenant_char_size(&tenant("B")), 2 * (1 + NODE_WEIGHT));

    let done = AtomicBool::new(false);
    let snap = thread::scope(|scope| {
        let c_guard = c.last_tenant.write();
        let handle = scope.spawn(|| {
            let _done = SetOnDrop(&done);
            tree.snapshot()
        });
        while Arc::strong_count(&c) < 3 && !done.load(Ordering::Acquire) {
            thread::yield_now();
        }
        assert!(!done.load(Ordering::Acquire));
        drop(b.children.entry('c'));
        tree.evict_by_tenant(&tenant("B"), 1 + NODE_WEIGHT);
        assert!(!b.tenant_last_access_time.contains_key("B"));
        assert!(c.tenant_last_access_time.contains_key("B"));
        drop(c_guard);
        handle.join().unwrap()
    });

    let restored = Tree::from_snapshot(&snap);
    let matched = restored.match_prefix_with_counts("abc");
    assert_eq!(matched.matched_char_count, 3);
    assert_eq!(matched.tenant.as_ref(), "B");
    assert_eq!(restored.tenant_char_size(&tenant("B")), 1 + NODE_WEIGHT);
    assert_eq!(
        restored.get_tenant_char_count(),
        restored.get_used_size_per_tenant()
    );
    let rb = Arc::clone(
        restored
            .root
            .children
            .get(&'a')
            .unwrap()
            .children
            .get(&'b')
            .unwrap()
            .value(),
    );
    assert!(rb.tenant_last_access_time.is_empty());
    assert!(rb
        .children
        .get(&'c')
        .unwrap()
        .tenant_last_access_time
        .contains_key("B"));
}

#[test]
fn snapshot_recaptures_split_prefix_when_reparented_suffix_evicted() {
    struct SetOnDrop<'a>(&'a AtomicBool);
    impl Drop for SetOnDrop<'_> {
        fn drop(&mut self) {
            self.0.store(true, Ordering::Release);
        }
    }

    let probe = Tree::new();
    probe.insert_text("a1", "t_blk");
    probe.insert_text("zbcd", "T");
    let order: Vec<char> = probe.root.children.iter().map(|e| *e.key()).collect();
    assert_eq!(order.len(), 2);
    let (blk_ch, tgt_ch) = (order[0], order[1]);
    let blk_key = format!("{blk_ch}1");
    let abcd_key = format!("{tgt_ch}bcd");
    let ab_key = format!("{tgt_ch}b");

    let init = TreeSnapshot {
        nodes: vec![
            SnapshotNode {
                edge: String::new(),
                tenants: vec![("t_blk".to_string(), u64::MAX)],
                child_count: 2,
            },
            SnapshotNode {
                edge: blk_key,
                tenants: vec![("t_blk".to_string(), u64::MAX)],
                child_count: 0,
            },
            SnapshotNode {
                edge: abcd_key.clone(),
                tenants: vec![("T".to_string(), 0)],
                child_count: 0,
            },
        ],
    };
    let tree = Tree::from_snapshot(&init);
    assert!(!tree.root.tenant_last_access_time.contains_key("T"));
    let blk = Arc::clone(tree.root.children.get(&blk_ch).unwrap().value());
    let abcd = Arc::clone(tree.root.children.get(&tgt_ch).unwrap().value());

    let done = AtomicBool::new(false);
    let snap = thread::scope(|scope| {
        let blk_guard = blk.last_tenant.write();
        let handle = scope.spawn(|| {
            let _done = SetOnDrop(&done);
            tree.snapshot()
        });
        while Arc::strong_count(&abcd) < 3 && !done.load(Ordering::Acquire) {
            thread::yield_now();
        }
        assert!(!done.load(Ordering::Acquire));
        drop(tree.root.children.entry(tgt_ch));
        tree.insert_text(&ab_key, "other");
        let total = tree.total_char_size();
        tree.evict_tenant_by_size(total - 1);
        assert!(abcd.tenant_last_access_time.is_empty());
        assert_eq!(abcd.text.as_str(), "cd");
        assert!(tree
            .root
            .children
            .get(&tgt_ch)
            .unwrap()
            .tenant_last_access_time
            .contains_key("T"));
        assert!(!tree.root.tenant_last_access_time.contains_key("T"));
        drop(blk_guard);
        handle.join().unwrap()
    });

    let restored = Tree::from_snapshot(&snap);
    assert_eq!(restored.prefix_match_tenant(&ab_key, "T"), ab_key);
    assert_eq!(restored.prefix_match_tenant(&ab_key, "other"), ab_key);
    assert_eq!(
        restored
            .match_prefix_with_counts(&abcd_key)
            .matched_char_count,
        2
    );
    assert_eq!(restored.tenant_char_size(&tenant("T")), 2 + NODE_WEIGHT);
    assert_eq!(
        restored.get_tenant_char_count(),
        restored.get_used_size_per_tenant()
    );
}

#[test]
fn clone_subtree_bounds_retries_under_alternating_churn() {
    struct SetOnDrop<'a>(&'a AtomicBool);
    impl Drop for SetOnDrop<'_> {
        fn drop(&mut self) {
            self.0.store(true, Ordering::Release);
        }
    }

    let probe = Tree::new();
    probe.insert_text("a1", "t_blk");
    probe.insert_text("z", "A");
    let order: Vec<char> = probe.root.children.iter().map(|e| *e.key()).collect();
    assert_eq!(order.len(), 2);
    let (blk_ch, a_ch) = (order[0], order[1]);
    let blk_key = format!("{blk_ch}1");
    let a_key = a_ch.to_string();
    let ab_key = format!("{a_ch}b");
    let abx_key = format!("{a_ch}bx");

    for use_merge in [false, true] {
        let remote = Tree::new();
        remote.insert_text(&blk_key, "t_blk");
        remote.insert_text(&a_key, "A");
        remote.insert_text(&ab_key, "A");
        remote.insert_text(&abx_key, "A");
        let r_blk = Arc::clone(remote.root.children.get(&blk_ch).unwrap().value());
        let r_a = Arc::clone(remote.root.children.get(&a_ch).unwrap().value());
        let r_b = Arc::clone(r_a.children.get(&'b').unwrap().value());
        let r_x = Arc::clone(r_b.children.get(&'x').unwrap().value());

        let local = Tree::new();
        let done = AtomicBool::new(false);
        let mut swaps = 0usize;
        let snap = thread::scope(|scope| {
            let blk_guard = r_blk.last_tenant.write();
            let handle = scope.spawn(|| {
                let _done = SetOnDrop(&done);
                if use_merge {
                    local.merge_tree(&remote);
                    None
                } else {
                    Some(remote.snapshot())
                }
            });
            while Arc::strong_count(&r_a) < 3 && !done.load(Ordering::Acquire) {
                thread::yield_now();
            }
            assert!(!done.load(Ordering::Acquire));
            drop(remote.root.children.entry(a_ch));
            remote.insert_text(&ab_key, "B");
            let mut b_guard = Some(r_b.last_tenant.write());
            drop(blk_guard);

            let (mut cur, mut next) = ("B", "C");
            for _ in 0..10 {
                let x_guard = r_x.last_tenant.write();
                drop(b_guard.take());
                while Arc::strong_count(&r_x) < 3 && !done.load(Ordering::Acquire) {
                    thread::yield_now();
                }
                if done.load(Ordering::Acquire) {
                    drop(x_guard);
                    break;
                }
                b_guard = Some(r_b.last_tenant.write());
                remote.insert_text(&ab_key, next);
                remote.evict_by_tenant(&tenant(cur), 0);
                std::mem::swap(&mut cur, &mut next);
                swaps += 1;
                drop(x_guard);
                while Arc::strong_count(&r_x) > 2 && !done.load(Ordering::Acquire) {
                    thread::yield_now();
                }
                if done.load(Ordering::Acquire) {
                    drop(b_guard.take());
                    break;
                }
            }
            drop(b_guard);
            handle.join().unwrap()
        });

        assert_eq!(swaps, 2);
        let target = snap.map_or(local, |s| Tree::from_snapshot(&s));
        assert_prefix_closed(&target, &target.root, &mut String::new(), None);
        assert_eq!(target.prefix_match_tenant(&ab_key, "C"), ab_key);
        assert_eq!(target.prefix_match_tenant(&abx_key, "A"), abx_key);
        for t in ["B", "C"] {
            let sz = target.tenant_char_size(&tenant(t));
            let matched = target.prefix_match_tenant(&ab_key, t);
            assert!(
                (sz == 0 && matched.is_empty()) || matched == ab_key,
                "transient tenant {t} broke prefix closure: size={sz}, matched={matched:?}"
            );
        }
        assert_eq!(
            target.get_tenant_char_count(),
            target.get_used_size_per_tenant()
        );
    }

    fn assert_prefix_closed(tree: &Tree, node: &NodeRef, path: &mut String, skip: Option<&str>) {
        let len = path.len();
        let children: Vec<NodeRef> = node
            .children
            .iter()
            .map(|e| Arc::clone(e.value()))
            .collect();
        for child in children {
            path.push_str(child.text.as_str());
            let tenants: Vec<String> = child
                .tenant_last_access_time
                .iter()
                .map(|t| t.key().to_string())
                .collect();
            assert!(!tenants.is_empty(), "empty node retained at {path:?}");
            for name in &tenants {
                if skip == Some(name.as_str()) {
                    continue;
                }
                assert_eq!(
                    tree.prefix_match_tenant(path, name),
                    *path,
                    "tenant {name} missing ancestor along {path:?}"
                );
            }
            assert_prefix_closed(tree, &child, path, skip);
            path.truncate(len);
        }
    }

    let sub_probe = Tree::new();
    sub_probe.insert_text(&a_key, "A");
    sub_probe.insert_text(&ab_key, "A");
    for ch in ['d', 'm', 'y'] {
        sub_probe.insert_text(&format!("{ab_key}{ch}"), "A");
    }
    let sub_order: Vec<char> = sub_probe
        .root
        .children
        .get(&a_ch)
        .unwrap()
        .children
        .get(&'b')
        .unwrap()
        .children
        .iter()
        .map(|e| *e.key())
        .collect();
    assert_eq!(sub_order.len(), 3);
    let (g_ch, d_ch, y_ch) = (sub_order[0], sub_order[1], sub_order[2]);
    let abg_key = format!("{ab_key}{g_ch}");
    let abd_key = format!("{ab_key}{d_ch}");
    let abds_key = format!("{abd_key}s");
    let abdsz_key = format!("{abds_key}z");
    let aby_key = format!("{ab_key}{y_ch}");
    let abyq_key = format!("{aby_key}q");

    let deep = Tree::new();
    deep.insert_text(&a_key, "A");
    deep.insert_text(&ab_key, "A");
    deep.insert_text(&abg_key, "A");
    deep.insert_text(&abd_key, "A");
    deep.insert_text(&abds_key, "A");
    deep.insert_text(&aby_key, "A");
    deep.insert_text(&abyq_key, "P");
    deep.evict_by_tenant(&tenant("P"), 1 + NODE_WEIGHT);
    let d_a = Arc::clone(deep.root.children.get(&a_ch).unwrap().value());
    let d_b = Arc::clone(d_a.children.get(&'b').unwrap().value());
    let d_g = Arc::clone(d_b.children.get(&g_ch).unwrap().value());
    let d_d = Arc::clone(d_b.children.get(&d_ch).unwrap().value());
    let d_y = Arc::clone(d_b.children.get(&y_ch).unwrap().value());
    assert!(!d_a.tenant_last_access_time.contains_key("P"));
    assert!(!d_b.tenant_last_access_time.contains_key("P"));
    assert!(!d_y.tenant_last_access_time.contains_key("P"));
    assert!(d_y
        .children
        .get(&'q')
        .unwrap()
        .tenant_last_access_time
        .contains_key("P"));

    struct ClearEnterSignal;
    impl Drop for ClearEnterSignal {
        fn drop(&mut self) {
            CLONE_ENTER_SIGNAL.with(|slot| *slot.borrow_mut() = None);
        }
    }

    let budget = usize::from(Tree::CLONE_RECAPTURES);
    let max_rounds = budget + 1;
    let done = AtomicBool::new(false);
    let g_entered = Arc::new(AtomicBool::new(false));
    let g_target = Arc::new(AtomicUsize::new(Arc::as_ptr(&d_g) as usize));
    let mut rounds = 0usize;
    let snap = thread::scope(|scope| {
        let mut g_guard = Some(d_g.last_tenant.write());
        let handle = scope.spawn(|| {
            let _done = SetOnDrop(&done);
            CLONE_ENTER_SIGNAL.with(|slot| {
                *slot.borrow_mut() = Some((Arc::clone(&g_target), Arc::clone(&g_entered)));
            });
            let _clear = ClearEnterSignal;
            deep.snapshot()
        });

        for i in 0..(max_rounds * 2) {
            let t_name = format!("T{i}");
            while !g_entered.load(Ordering::Acquire) && !done.load(Ordering::Acquire) {
                thread::yield_now();
            }
            if done.load(Ordering::Acquire) {
                drop(g_guard.take());
                break;
            }
            g_entered.store(false, Ordering::Release);
            if i == max_rounds {
                rounds += 1;
                drop(g_guard.take());
                break;
            }
            drop(d_b.children.entry(g_ch));
            deep.insert_text(&abdsz_key, &t_name);
            let y_guard = d_y.last_tenant.write();
            drop(g_guard.take());
            while (Arc::strong_count(&d_d) > 2 || Arc::strong_count(&d_g) > 2)
                && !done.load(Ordering::Acquire)
            {
                thread::yield_now();
            }
            if done.load(Ordering::Acquire) {
                drop(y_guard);
                break;
            }
            let b_guard = d_b.last_tenant.write();
            deep.remove_tenant_all(&tenant(&t_name));
            rounds += 1;
            drop(y_guard);
            while Arc::strong_count(&d_y) > 2 && !done.load(Ordering::Acquire) {
                thread::yield_now();
            }
            if done.load(Ordering::Acquire) {
                drop(b_guard);
                break;
            }
            g_guard = Some(d_g.last_tenant.write());
            drop(b_guard);
        }
        drop(g_guard);
        handle.join().unwrap()
    });

    assert_eq!(rounds, max_rounds);
    let restored = Tree::from_snapshot(&snap);
    assert_prefix_closed(&restored, &restored.root, &mut String::new(), Some("P"));
    assert_eq!(restored.prefix_match_tenant(&abds_key, "A"), abds_key);
    assert_eq!(restored.prefix_match_tenant(&aby_key, "A"), aby_key);
    let p_hit = restored.match_prefix_with_counts(&abyq_key);
    assert_eq!(p_hit.matched_char_count, abyq_key.chars().count());
    assert_eq!(p_hit.tenant.as_ref(), "P");
    assert_eq!(restored.tenant_char_size(&tenant("P")), 1 + NODE_WEIGHT);
    assert_eq!(
        restored
            .match_prefix_with_counts(&abdsz_key)
            .matched_char_count,
        abds_key.chars().count()
    );
    for i in 0..(max_rounds * 2) {
        let t_name = format!("T{i}");
        let sz = restored.tenant_char_size(&tenant(&t_name));
        let matched = restored.prefix_match_tenant(&abdsz_key, &t_name);
        assert!(
            (sz == 0 && matched.is_empty()) || matched == abdsz_key,
            "transient tenant {t_name} broke prefix closure: size={sz}, matched={matched:?}"
        );
    }
    assert_eq!(restored.tenant_char_size(&tenant(&format!("T{budget}"))), 0);
    assert_eq!(
        restored.get_tenant_char_count(),
        restored.get_used_size_per_tenant()
    );
}

#[test]
fn snapshot_propagates_pruning_upward_when_recapture_empties_intermediate() {
    struct SetOnDrop<'a>(&'a AtomicBool);
    impl Drop for SetOnDrop<'_> {
        fn drop(&mut self) {
            self.0.store(true, Ordering::Release);
        }
    }

    let tree = Tree::new();
    tree.insert_text("a", "A");
    tree.insert_text("ab", "B");
    tree.insert_text("abc", "B");
    tree.evict_by_tenant(&tenant("B"), 1 + NODE_WEIGHT);

    let a = Arc::clone(tree.root.children.get(&'a').unwrap().value());
    let b = Arc::clone(a.children.get(&'b').unwrap().value());
    let c = Arc::clone(b.children.get(&'c').unwrap().value());
    assert!(b.tenant_last_access_time.is_empty());
    assert!(c.tenant_last_access_time.contains_key("B"));

    let done = AtomicBool::new(false);
    let snap = thread::scope(|scope| {
        let c_guard = c.last_tenant.write();
        let handle = scope.spawn(|| {
            let _done = SetOnDrop(&done);
            tree.snapshot()
        });
        while Arc::strong_count(&c) < 3 && !done.load(Ordering::Acquire) {
            thread::yield_now();
        }
        assert!(!done.load(Ordering::Acquire));
        drop(b.children.entry('c'));
        tree.insert_text("abx", "C");
        tree.remove_tenant_all(&tenant("B"));
        assert!(!b.children.contains_key(&'c'));
        assert!(b.tenant_last_access_time.contains_key("C"));
        drop(c_guard);
        handle.join().unwrap()
    });

    let restored = Tree::from_snapshot(&snap);
    let matched = restored.match_prefix_with_counts("abc");
    assert_ne!(matched.tenant.as_ref(), "empty");
    assert_eq!(matched.matched_char_count, 1);
    assert_eq!(matched.tenant.as_ref(), "A");
    assert!(restored
        .root
        .children
        .get(&'a')
        .unwrap()
        .children
        .is_empty());
    assert_eq!(restored.tenant_char_size(&tenant("B")), 0);
    assert_eq!(
        restored.get_tenant_char_count(),
        restored
            .get_used_size_per_tenant()
            .into_iter()
            .filter(|(_, s)| *s > 0)
            .collect()
    );

    let deep = Tree::new();
    deep.insert_text("a", "A");
    deep.insert_text("ab", "B");
    deep.insert_text("abc", "B");
    deep.insert_text("abcd", "B");
    deep.evict_by_tenant(&tenant("B"), 1 + NODE_WEIGHT);

    let da = Arc::clone(deep.root.children.get(&'a').unwrap().value());
    let db = Arc::clone(da.children.get(&'b').unwrap().value());
    let dc = Arc::clone(db.children.get(&'c').unwrap().value());
    let dd = Arc::clone(dc.children.get(&'d').unwrap().value());
    assert!(db.tenant_last_access_time.is_empty());
    assert!(dc.tenant_last_access_time.is_empty());
    assert!(dd.tenant_last_access_time.contains_key("B"));

    let done2 = AtomicBool::new(false);
    let snap2 = thread::scope(|scope| {
        let d_guard = dd.last_tenant.write();
        let handle = scope.spawn(|| {
            let _done = SetOnDrop(&done2);
            deep.snapshot()
        });
        while Arc::strong_count(&dd) < 3 && !done2.load(Ordering::Acquire) {
            thread::yield_now();
        }
        assert!(!done2.load(Ordering::Acquire));
        drop(dc.children.entry('d'));
        deep.insert_text("abx", "C");
        deep.evict_by_tenant(&tenant("B"), 0);
        assert!(dd.tenant_last_access_time.is_empty());
        drop(d_guard);
        handle.join().unwrap()
    });

    let restored2 = Tree::from_snapshot(&snap2);
    let matched2 = restored2.match_prefix_with_counts("abcd");
    assert_ne!(matched2.tenant.as_ref(), "empty");
    assert_eq!(matched2.matched_char_count, 1);
    assert_eq!(matched2.tenant.as_ref(), "A");
    assert!(restored2
        .root
        .children
        .get(&'a')
        .unwrap()
        .children
        .is_empty());
    assert_eq!(restored2.tenant_char_size(&tenant("B")), 0);
    assert_eq!(
        restored2.get_tenant_char_count(),
        restored2
            .get_used_size_per_tenant()
            .into_iter()
            .filter(|(_, s)| *s > 0)
            .collect()
    );

    let quiescent = Tree::new();
    quiescent.insert_text("a", "A");
    quiescent.insert_text("ab", "B");
    quiescent.evict_by_tenant(&tenant("B"), 0);
    let q_restored = Tree::from_snapshot(&quiescent.snapshot());
    let q_matched = q_restored.match_prefix_with_counts("ab");
    assert_eq!(q_matched.matched_char_count, 2);
    assert_eq!(q_matched.tenant.as_ref(), "empty");
}

#[test]
fn snapshot_revalidates_parent_after_evict_reinsert_race() {
    struct SetOnDrop<'a>(&'a AtomicBool);
    impl Drop for SetOnDrop<'_> {
        fn drop(&mut self) {
            self.0.store(true, Ordering::Release);
        }
    }
    struct ClearRevalidateSignal;
    impl Drop for ClearRevalidateSignal {
        fn drop(&mut self) {
            CLONE_REVALIDATE_SIGNAL.with(|slot| *slot.borrow_mut() = None);
        }
    }

    for _ in 0..10 {
        let tree = Tree::new();
        tree.insert_text("a", "A");
        tree.insert_text("ab", "A");
        tree.insert_text("abx", "A");
        tree.insert_text("abq", "Q");
        tree.evict_by_tenant(&tenant("Q"), 0);
        let a = Arc::clone(tree.root.children.get(&'a').unwrap().value());
        let b = Arc::clone(a.children.get(&'b').unwrap().value());
        let x = Arc::clone(b.children.get(&'x').unwrap().value());

        let done = AtomicBool::new(false);
        let revalidating = Arc::new(AtomicBool::new(false));
        let a_ptr = Arc::as_ptr(&a) as usize;
        let snap = thread::scope(|scope| {
            let a_last = a.last_tenant.write();
            let handle = scope.spawn(|| {
                let _done = SetOnDrop(&done);
                CLONE_REVALIDATE_SIGNAL
                    .with(|slot| *slot.borrow_mut() = Some((a_ptr, Arc::clone(&revalidating))));
                let _clear = ClearRevalidateSignal;
                tree.snapshot()
            });
            while Arc::strong_count(&a) < 3 && !done.load(Ordering::Acquire) {
                thread::yield_now();
            }
            assert!(!done.load(Ordering::Acquire));
            drop(tree.root.children.entry('a'));
            tree.insert_text("ab", "B");
            let b_last = b.last_tenant.write();
            drop(a_last);

            while Arc::strong_count(&b) < 3 && !done.load(Ordering::Acquire) {
                thread::yield_now();
            }
            assert!(!done.load(Ordering::Acquire));
            drop(a.children.entry('b'));
            tree.evict_by_tenant(&tenant("B"), 0);
            assert!(!a.tenant_last_access_time.contains_key("B"));
            assert!(!b.tenant_last_access_time.contains_key("B"));

            let x_last = x.last_tenant.write();
            let a_wg = a.text.write_guard();
            drop(b_last);
            while Arc::strong_count(&x) < 3 && !done.load(Ordering::Acquire) {
                thread::yield_now();
            }
            drop(x_last);
            while !revalidating.load(Ordering::Acquire)
                && Arc::strong_count(&b) >= 3
                && !done.load(Ordering::Acquire)
            {
                thread::yield_now();
            }
            assert!(revalidating.load(Ordering::Acquire));
            assert!(!done.load(Ordering::Acquire));
            tree.match_and_insert_with("ab", |_| Some("B"));
            drop(a_wg);
            handle.join().unwrap()
        });

        let restored = Tree::from_snapshot(&snap);
        assert_eq!(restored.prefix_match_tenant("ab", "B"), "ab");
        assert_eq!(restored.tenant_char_size(&tenant("B")), 2 + 2 * NODE_WEIGHT);
        let q_hit = restored.match_prefix_with_counts("abq");
        assert_eq!(q_hit.matched_char_count, 3);
        assert_eq!(q_hit.tenant.as_ref(), "empty");
        assert_eq!(
            restored.get_tenant_char_count(),
            restored
                .get_used_size_per_tenant()
                .into_iter()
                .filter(|(_, s)| *s > 0)
                .collect()
        );
    }
}

#[test]
fn snapshot_revalidates_empty_first_capture_against_live_edge() {
    struct SetOnDrop<'a>(&'a AtomicBool);
    impl Drop for SetOnDrop<'_> {
        fn drop(&mut self) {
            self.0.store(true, Ordering::Release);
        }
    }

    let tree = Tree::new();
    tree.insert_text("a", "A");
    tree.insert_text("ab", "B");
    tree.insert_text("abc", "B");
    tree.evict_by_tenant(&tenant("B"), 1 + NODE_WEIGHT);
    let a = Arc::clone(tree.root.children.get(&'a').unwrap().value());
    let b = Arc::clone(a.children.get(&'b').unwrap().value());
    assert!(b.tenant_last_access_time.is_empty());

    let done = AtomicBool::new(false);
    let snap = thread::scope(|scope| {
        let b_guard = b.last_tenant.write();
        let handle = scope.spawn(|| {
            let _done = SetOnDrop(&done);
            tree.snapshot()
        });
        while Arc::strong_count(&b) < 3 && !done.load(Ordering::Acquire) {
            thread::yield_now();
        }
        assert!(!done.load(Ordering::Acquire));
        drop(a.children.entry('b'));
        tree.insert_text("ab", "C");
        tree.remove_tenant_all(&tenant("B"));
        assert!(!b.children.contains_key(&'c'));
        assert!(b.tenant_last_access_time.contains_key("C"));
        drop(b_guard);
        handle.join().unwrap()
    });

    let restored = Tree::from_snapshot(&snap);
    let matched = restored.match_prefix_with_counts("abc");
    assert_eq!(matched.matched_char_count, 2);
    assert_eq!(matched.tenant.as_ref(), "C");
    assert_eq!(restored.prefix_match_tenant("ab", "C"), "ab");
    assert_eq!(restored.tenant_char_size(&tenant("B")), 0);
    assert_eq!(
        restored.get_tenant_char_count(),
        restored
            .get_used_size_per_tenant()
            .into_iter()
            .filter(|(_, s)| *s > 0)
            .collect()
    );

    let purged = Tree::new();
    purged.insert_text("a", "A");
    purged.insert_text("ab", "B");
    purged.insert_text("abc", "B");
    purged.evict_by_tenant(&tenant("B"), 1 + NODE_WEIGHT);
    let pa = Arc::clone(purged.root.children.get(&'a').unwrap().value());
    let pb = Arc::clone(pa.children.get(&'b').unwrap().value());

    let done2 = AtomicBool::new(false);
    let snap2 = thread::scope(|scope| {
        let pb_guard = pb.last_tenant.write();
        let handle = scope.spawn(|| {
            let _done = SetOnDrop(&done2);
            purged.snapshot()
        });
        while Arc::strong_count(&pb) < 3 && !done2.load(Ordering::Acquire) {
            thread::yield_now();
        }
        assert!(!done2.load(Ordering::Acquire));
        drop(pa.children.entry('b'));
        purged.remove_tenant_all(&tenant("B"));
        assert!(!pa.children.contains_key(&'b'));
        drop(pb_guard);
        handle.join().unwrap()
    });

    let restored2 = Tree::from_snapshot(&snap2);
    let matched2 = restored2.match_prefix_with_counts("abc");
    assert_eq!(matched2.matched_char_count, 1);
    assert_eq!(matched2.tenant.as_ref(), "A");
    assert!(restored2
        .root
        .children
        .get(&'a')
        .unwrap()
        .children
        .is_empty());
    assert_eq!(restored2.tenant_char_size(&tenant("B")), 0);
}

#[test]
fn snapshot_pins_replacement_edge_after_recapture_exhaustion() {
    struct SetOnDrop<'a>(&'a AtomicBool);
    impl Drop for SetOnDrop<'_> {
        fn drop(&mut self) {
            self.0.store(true, Ordering::Release);
        }
    }
    struct ClearCloneSignals;
    impl Drop for ClearCloneSignals {
        fn drop(&mut self) {
            CLONE_REVALIDATE_SIGNAL.with(|slot| *slot.borrow_mut() = None);
            CLONE_ENTER_SIGNAL.with(|slot| *slot.borrow_mut() = None);
        }
    }

    let budget = usize::from(Tree::CLONE_RECAPTURES);
    let full_key: String = ('a'..).take(budget + 3).collect();
    let split_keys: Vec<&str> = (2..=budget + 2).rev().map(|len| &full_key[..len]).collect();
    let run_case = |evict_x_to: usize| {
        let tree = Tree::new();
        tree.insert_text("a", "A");
        tree.insert_text(&full_key, "T");
        tree.insert_text(&full_key, "X");
        let suffix_len = full_key.len() - 1;
        tree.evict_by_tenant(&tenant("T"), suffix_len + NODE_WEIGHT);
        tree.evict_by_tenant(&tenant("X"), suffix_len + NODE_WEIGHT);

        let a = Arc::clone(tree.root.children.get(&'a').unwrap().value());
        let g_leaf = Arc::clone(a.children.get(&'b').unwrap().value());
        assert!(!a.tenant_last_access_time.contains_key("T"));
        assert!(!a.tenant_last_access_time.contains_key("X"));
        assert!(g_leaf.tenant_last_access_time.contains_key("T"));
        assert!(g_leaf.tenant_last_access_time.contains_key("X"));

        let done = AtomicBool::new(false);
        let revalidating = Arc::new(AtomicBool::new(false));
        let enter_target = Arc::new(AtomicUsize::new(0));
        let entered = Arc::new(AtomicBool::new(false));
        let a_ptr = Arc::as_ptr(&a) as usize;
        let snap = thread::scope(|scope| {
            let mut g_last = Some(g_leaf.last_tenant.write());
            let handle = scope.spawn(|| {
                let _done = SetOnDrop(&done);
                CLONE_REVALIDATE_SIGNAL
                    .with(|slot| *slot.borrow_mut() = Some((a_ptr, Arc::clone(&revalidating))));
                CLONE_ENTER_SIGNAL.with(|slot| {
                    *slot.borrow_mut() = Some((Arc::clone(&enter_target), Arc::clone(&entered)));
                });
                let _clear = ClearCloneSignals;
                tree.snapshot()
            });

            while Arc::strong_count(&g_leaf) < 3 && !done.load(Ordering::Acquire) {
                thread::yield_now();
            }
            assert!(!done.load(Ordering::Acquire));
            let mut a_wg = a.text.write_lock.try_lock();
            assert!(a_wg.is_some());
            drop(g_last.take());

            let mut cur_edge: Option<NodeRef> = None;
            for (i, split_key) in split_keys.iter().enumerate() {
                let watching = cur_edge.as_ref().unwrap_or(&g_leaf);
                while !revalidating.load(Ordering::Acquire)
                    && Arc::strong_count(watching) >= 3
                    && !done.load(Ordering::Acquire)
                {
                    thread::yield_now();
                }
                assert!(revalidating.load(Ordering::Acquire));
                assert!(!done.load(Ordering::Acquire));
                revalidating.store(false, Ordering::Release);

                tree.insert_text(split_key, "A");
                let next_edge = Arc::clone(a.children.get(&'b').unwrap().value());
                assert_ne!(Arc::as_ptr(&next_edge), Arc::as_ptr(watching));
                cur_edge = Some(next_edge);
                let next_ref = cur_edge.as_ref().unwrap();
                g_last = Some(g_leaf.last_tenant.write());
                entered.store(false, Ordering::Release);
                enter_target.store(Arc::as_ptr(next_ref) as usize, Ordering::Release);
                drop(a_wg.take());

                while !entered.load(Ordering::Acquire) && !done.load(Ordering::Acquire) {
                    thread::yield_now();
                }
                assert!(entered.load(Ordering::Acquire));
                assert!(!done.load(Ordering::Acquire));

                if i < budget {
                    a_wg = a.text.write_lock.try_lock();
                    assert!(a_wg.is_some(), "unexpectedly pinned on recapture {i}");
                    drop(g_last.take());
                } else {
                    while Arc::strong_count(&g_leaf) < 3 && !done.load(Ordering::Acquire) {
                        thread::yield_now();
                    }
                    assert!(!done.load(Ordering::Acquire));
                    assert!(a.text.write_lock.try_lock().is_none());
                    tree.evict_by_tenant(&tenant("X"), evict_x_to);
                    assert!(!next_ref.tenant_last_access_time.contains_key("X"));
                    assert!(next_ref.tenant_last_access_time.contains_key("T"));
                    drop(g_last.take());
                }
            }

            handle.join().unwrap()
        });

        assert!(revalidating.load(Ordering::Acquire));
        let restored = Tree::from_snapshot(&snap);
        let rb = Arc::clone(
            restored
                .root
                .children
                .get(&'a')
                .unwrap()
                .children
                .get(&'b')
                .unwrap()
                .value(),
        );
        assert_eq!(rb.text.as_str(), "b");
        assert!(rb.tenant_last_access_time.contains_key("T"));
        assert!(!rb.tenant_last_access_time.contains_key("X"));
        assert_eq!(
            restored.prefix_match_tenant(split_keys[0], "A"),
            split_keys[0]
        );
        assert_eq!(
            restored.tenant_char_size(&tenant("T")),
            suffix_len * (NODE_WEIGHT + 1)
        );
        assert_eq!(restored.tenant_char_size(&tenant("X")), evict_x_to);
        let hit = restored.match_prefix_with_counts(&full_key);
        assert_eq!(hit.matched_char_count, full_key.len());
        assert_eq!(
            restored.get_tenant_char_count(),
            restored
                .get_used_size_per_tenant()
                .into_iter()
                .filter(|(_, s)| *s > 0)
                .collect()
        );
        restored
    };

    let full_restored = run_case(0);
    assert_eq!(
        full_restored
            .match_prefix_with_counts(&full_key)
            .tenant
            .as_ref(),
        "T"
    );

    let partial_units = (budget + 1) * (NODE_WEIGHT + 1);
    let partial_restored = run_case(partial_units);
    let mut cur = Arc::clone(
        partial_restored
            .root
            .children
            .get(&'a')
            .unwrap()
            .children
            .get(&'b')
            .unwrap()
            .value(),
    );
    for ch in full_key[2..].chars() {
        let next = Arc::clone(cur.children.get(&ch).unwrap().value());
        cur = next;
        assert!(
            cur.tenant_last_access_time.contains_key("X"),
            "descendant {ch:?} must keep live tenant X on partial eviction"
        );
    }

    // Verify prune handles a concurrently split multi-char descendant and its children.
    let live = Tree::new();
    live.insert_text("a", "A");
    live.insert_text("acde", "X");
    live.insert_text("acdef", "X");
    live.insert_text("ac", "A");
    let clone_tree = Tree::new();
    clone_tree.insert_text("a", "A");
    clone_tree.insert_text("acde", "X");
    clone_tree.insert_text("acdef", "X");
    let live_a = Arc::clone(live.root.children.get(&'a').unwrap().value());
    let clone_a = Arc::clone(clone_tree.root.children.get(&'a').unwrap().value());
    assert!(prune(&clone_a, Some(&live_a), "", &[intern_tenant("X")]));
    let clone_cde = Arc::clone(clone_a.children.get(&'c').unwrap().value());
    assert!(clone_cde.tenant_last_access_time.contains_key("X"));
    assert!(clone_cde
        .children
        .get(&'f')
        .unwrap()
        .tenant_last_access_time
        .contains_key("X"));

    // A live child that matches only a proper prefix (`"cx"` vs `"cy"`) must not advance to `"y"`.
    let div_live = Tree::new();
    div_live.insert_text("a", "A");
    div_live.insert_text("acx", "A");
    div_live.insert_text("acxy", "X");
    let div_clone = Tree::new();
    div_clone.insert_text("a", "A");
    div_clone.insert_text("acy", "X");
    let div_live_a = Arc::clone(div_live.root.children.get(&'a').unwrap().value());
    let div_clone_a = Arc::clone(div_clone.root.children.get(&'a').unwrap().value());
    assert!(prune(
        &div_clone_a,
        Some(&div_live_a),
        "",
        &[intern_tenant("X")]
    ));
    assert!(div_clone_a.children.get(&'c').is_none());

    // A stale `parent_ptr` during live lookup retries and finds the replacement child.
    let retry_live = Tree::new();
    retry_live.insert_text("a", "A");
    retry_live.insert_text("ac", "X");
    let retry_clone = Tree::new();
    retry_clone.insert_text("a", "A");
    retry_clone.insert_text("ac", "X");
    let retry_live_a = Arc::clone(retry_live.root.children.get(&'a').unwrap().value());
    let retry_clone_a = Arc::clone(retry_clone.root.children.get(&'a').unwrap().value());
    let real_c = Arc::clone(retry_live_a.children.get(&'c').unwrap().value());
    let stale_c = Arc::new(Node {
        children: new_children_map(),
        text: NodeText::new("c".to_string()),
        tenant_last_access_time: new_tenant_map(),
        parent: RwLock::new(None),
        parent_ptr: AtomicUsize::new(0),
        last_tenant: RwLock::new(None),
        path_hash: AtomicU64::new(0),
    });
    stale_c.text.version.store(1, Ordering::Release);
    retry_live_a.children.insert('c', Arc::clone(&stale_c));
    let retrying = Arc::new(AtomicBool::new(false));
    let kept = thread::scope(|scope| {
        let sig = Arc::clone(&retrying);
        let h = scope.spawn(|| {
            SNAPSHOT_RETRY_SIGNAL.with(|slot| *slot.borrow_mut() = Some(sig));
            let res = prune(
                &retry_clone_a,
                Some(&retry_live_a),
                "",
                &[intern_tenant("X")],
            );
            SNAPSHOT_RETRY_SIGNAL.with(|slot| *slot.borrow_mut() = None);
            res
        });
        while !retrying.load(Ordering::Acquire) {
            thread::yield_now();
        }
        retry_live_a.children.insert('c', Arc::clone(&real_c));
        stale_c.text.version.store(2, Ordering::Release);
        h.join().unwrap()
    });
    assert!(kept);
    assert!(retry_clone_a
        .children
        .get(&'c')
        .unwrap()
        .tenant_last_access_time
        .contains_key("X"));
}

use std::{
    cell::{Cell, RefCell},
    rc::Rc,
    sync::{atomic::AtomicBool, mpsc, Barrier, Mutex},
    thread::{self, LocalKey},
    time::{Duration, Instant},
};

use rand::{
    distr::{Alphanumeric, SampleString},
    rng as thread_rng, RngExt,
};
use tracing_test::traced_test;

use super::*;
use crate::common::{
    tests::touch_order_tests::{BEFORE_EXCHANGE, BEFORE_SECOND_LOOK},
    LEAF_EVICTING,
};

#[path = "fused_hit_state_tests.rs"]
mod fused_hit_state_tests;
#[path = "hit_state_tests.rs"]
mod hit_state_tests;
#[path = "inline_path_tests.rs"]
mod inline_path_tests;
#[path = "quiesce_hit_tests.rs"]
mod quiesce_hit_tests;
pub(super) use hit_state_tests::{
    force_sample, on_fallback_step, on_hit_gap, on_missing_child_check,
};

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
fn test_matched_tenants_across_cardinalities() {
    let tree = Tree::new();
    let mut expected: HashSet<String> = HashSet::new();
    for count in 1..=(MATCHED_TENANTS_CAP + 4) {
        let name = format!("card-str-{count}");
        tree.insert_text("shared prefix node", &name);
        expected.insert(name);
        let res = tree.match_prefix_with_counts("shared prefix node");
        let got: HashSet<String> = res
            .matched_tenants
            .iter()
            .map(ToString::to_string)
            .collect();
        assert_eq!(got.len(), res.matched_tenants.len());
        assert_eq!(got.len(), count.min(MATCHED_TENANTS_CAP));
        assert!(got.is_subset(&expected));
    }
    let mut printed = String::new();
    Tree::append_subtree(&tree.root, true, &mut printed);
    assert!(printed.contains("shared prefix node") && printed.contains("card-str-1"));
}

#[test]
fn test_from_snapshot_preserves_epochs_and_local_writes_overwrite_them() {
    let empty_tenants = TreeSnapshot {
        nodes: vec![SnapshotNode {
            edge: String::new(),
            tenants: Vec::new(),
            child_count: 0,
        }],
    };
    assert_eq!(Tree::from_snapshot(&empty_tenants).total_char_size(), 0);

    let snap = TreeSnapshot {
        nodes: vec![
            SnapshotNode {
                edge: String::new(),
                tenants: vec![("t1".into(), 1)],
                child_count: 2,
            },
            SnapshotNode {
                edge: "alpha".into(),
                tenants: vec![("t1".into(), u64::MAX)],
                child_count: 0,
            },
            SnapshotNode {
                edge: "bravo".into(),
                tenants: vec![("t1".into(), u64::MAX - 1)],
                child_count: 0,
            },
        ],
    };
    let tree = Tree::from_snapshot(&snap);
    assert_eq!(tree.snapshot(), snap);
    let alpha = Arc::clone(tree.root.children.get(&'a').expect("alpha").value());
    let bravo = Arc::clone(tree.root.children.get(&'b').expect("bravo").value());
    assert_eq!(alpha.tenant_last_access_time.get("t1"), Some(u64::MAX));
    assert_eq!(bravo.tenant_last_access_time.get("t1"), Some(u64::MAX - 1));

    assert_eq!(tree.prefix_match_tenant("alpha", "t1"), "alpha");
    let ts_a = alpha.tenant_last_access_time.get("t1").expect("alpha ts");
    assert!(ts_a < u64::MAX - 1);
    assert_eq!(tree.prefix_match_tenant("bravo", "t1"), "bravo");
    let ts_b = bravo.tenant_last_access_time.get("t1").expect("bravo ts");
    assert!(ts_b > ts_a && ts_b < u64::MAX - 1);
    tree.evict_tenant_by_size(5 + NODE_WEIGHT);
    assert_eq!(tree.prefix_match_tenant("alpha", "t1"), "");
    assert_eq!(tree.prefix_match_tenant("bravo", "t1"), "bravo");

    let live = Tree::new();
    live.insert_text("live-hit", "t1");
    let live_node = Arc::clone(live.root.children.get(&'l').expect("l").value());
    let high = u64::MAX - 10;
    live_node
        .tenant_last_access_time
        .insert(intern_tenant("t1"), high);
    live.insert_text("live-hit", "t1");
    let after_insert = live_node.tenant_last_access_time.get("t1").expect("insert");
    assert!(after_insert < high);

    live_node
        .tenant_last_access_time
        .insert(intern_tenant("t1"), high);
    let _ = live.match_and_insert("live-hit", "t1");
    let after_fused = live_node.tenant_last_access_time.get("t1").expect("fused");
    assert!(after_fused < high);

    live_node
        .tenant_last_access_time
        .insert(intern_tenant("t1"), high);
    let older_remote = Tree::new();
    older_remote.insert_text("live-hit", "t1");
    live.merge_tree(&older_remote);
    assert_eq!(live_node.tenant_last_access_time.get("t1"), Some(high));

    let newer_remote = Tree::new();
    newer_remote.insert_text("live-hit", "t1");
    let newer_node = Arc::clone(newer_remote.root.children.get(&'l').expect("l").value());
    newer_node
        .tenant_last_access_time
        .insert(intern_tenant("t1"), high + 5);
    live.merge_tree(&newer_remote);
    assert_eq!(live_node.tenant_last_access_time.get("t1"), Some(high + 5));
}

#[test]
fn test_merge_snapshot_compares_raw_oversized_and_ordinary_epochs() {
    let local_snap = TreeSnapshot {
        nodes: vec![
            SnapshotNode {
                edge: String::new(),
                tenants: vec![("t1".into(), 1)],
                child_count: 2,
            },
            SnapshotNode {
                edge: "alpha".into(),
                tenants: vec![("t1".into(), 10)],
                child_count: 0,
            },
            SnapshotNode {
                edge: "bravo".into(),
                tenants: vec![("t1".into(), 11)],
                child_count: 0,
            },
        ],
    };
    let local = Tree::from_snapshot(&local_snap);

    let remote_snap = TreeSnapshot {
        nodes: vec![
            SnapshotNode {
                edge: String::new(),
                tenants: vec![("t1".into(), u64::MAX)],
                child_count: 1,
            },
            SnapshotNode {
                edge: "alpha".into(),
                tenants: vec![("t1".into(), 1)],
                child_count: 0,
            },
        ],
    };
    local.merge_snapshot(&remote_snap);

    let alpha = Arc::clone(local.root.children.get(&'a').expect("a").value());
    let bravo = Arc::clone(local.root.children.get(&'b').expect("b").value());
    assert_eq!(alpha.tenant_last_access_time.get("t1"), Some(10));
    assert_eq!(bravo.tenant_last_access_time.get("t1"), Some(11));
    assert_eq!(local.root.tenant_last_access_time.get("t1"), Some(u64::MAX));
    local.evict_tenant_by_size(5 + NODE_WEIGHT);
    assert_eq!(local.prefix_match_tenant("alpha", "t1"), "");
    assert_eq!(local.prefix_match_tenant("bravo", "t1"), "bravo");

    let oversized = Tree::from_snapshot(&TreeSnapshot {
        nodes: vec![
            SnapshotNode {
                edge: String::new(),
                tenants: vec![("t1".into(), 1)],
                child_count: 2,
            },
            SnapshotNode {
                edge: "a".into(),
                tenants: vec![("t1".into(), u64::MAX)],
                child_count: 0,
            },
            SnapshotNode {
                edge: "b".into(),
                tenants: vec![("t1".into(), u64::MAX - 1)],
                child_count: 0,
            },
        ],
    });
    oversized.merge_snapshot(&TreeSnapshot {
        nodes: vec![
            SnapshotNode {
                edge: String::new(),
                tenants: vec![("t1".into(), 1)],
                child_count: 1,
            },
            SnapshotNode {
                edge: "b".into(),
                tenants: vec![("t1".into(), u64::MAX - 2)],
                child_count: 0,
            },
        ],
    });
    let oa = Arc::clone(oversized.root.children.get(&'a').expect("a").value());
    let ob = Arc::clone(oversized.root.children.get(&'b').expect("b").value());
    assert_eq!(oa.tenant_last_access_time.get("t1"), Some(u64::MAX));
    assert_eq!(ob.tenant_last_access_time.get("t1"), Some(u64::MAX - 1));
    oversized.evict_tenant_by_size(1 + NODE_WEIGHT);
    assert_eq!(oversized.prefix_match_tenant("a", "t1"), "a");
    assert_eq!(oversized.prefix_match_tenant("b", "t1"), "");
}

#[test]
fn test_prefix_match_tenant_never_stores_a_stale_epoch_over_a_newer_one() {
    // A lookup on `alpha` stalls after its draw while lookups on `bravo`, then `alpha`, complete.
    let tree = Tree::new();
    tree.insert_text("alpha", "t1");
    tree.insert_text("bravo", "t1");
    let alpha = Arc::clone(tree.root.children.get(&'a').expect("alpha").value());
    let bravo = Arc::clone(tree.root.children.get(&'b').expect("bravo").value());
    let mut stale = None;
    alpha
        .tenant_last_access_time
        .restamp(&intern_tenant("t1"), || {
            let epoch = get_epoch();
            if stale.is_none() {
                stale = Some(epoch);
                assert_eq!(tree.prefix_match_tenant("bravo", "t1"), "bravo");
                assert_eq!(tree.prefix_match_tenant("alpha", "t1"), "alpha");
            }
            epoch
        });
    let ts_a = alpha.tenant_last_access_time.get("t1").expect("alpha ts");
    let ts_b = bravo.tenant_last_access_time.get("t1").expect("bravo ts");
    assert!(stale.expect("drew") < ts_b && ts_b < ts_a);
    tree.evict_tenant_by_size(5 + NODE_WEIGHT);
    assert_eq!(tree.prefix_match_tenant("bravo", "t1"), "");
    assert_eq!(tree.prefix_match_tenant("alpha", "t1"), "alpha");

    // Through `prefix_match_tenant` alone: once a lookup returns, the stamp is no older than the
    // clock that lookup started from.
    let hot = Tree::new();
    hot.insert_text("alpha", "t1");
    let node = Arc::clone(hot.root.children.get(&'a').expect("alpha").value());
    let start = Barrier::new(4);
    thread::scope(|scope| {
        for _ in 0..4 {
            scope.spawn(|| {
                start.wait();
                for _ in 0..20_000 {
                    let before = EPOCH_COUNTER.load(Ordering::Relaxed);
                    assert_eq!(hot.prefix_match_tenant("alpha", "t1"), "alpha");
                    let now = node.tenant_last_access_time.get("t1").expect("alpha ts");
                    assert!(
                        now >= before,
                        "stamp {now} predates a lookup begun at {before}"
                    );
                }
            });
        }
    });
}

/// Matches `text` until a sampled lookup reaches its touch and runs `hook` there.
fn match_until_sampled(tree: &Tree, text: &str, hook: TestHook) {
    struct Clear;
    impl Drop for Clear {
        fn drop(&mut self) {
            AFTER_TOUCH_DRAW_HOOK.with(|cell| *cell.borrow_mut() = None);
        }
    }
    let _clear = Clear;
    AFTER_TOUCH_DRAW_HOOK.with(|cell| *cell.borrow_mut() = Some(hook));
    for _ in 0..10_000 {
        let _ = tree.match_prefix_with_counts(text);
        if AFTER_TOUCH_DRAW_HOOK.with(|cell| cell.borrow().is_none()) {
            return;
        }
    }
    panic!("sampled hook never fired");
}

type HeldTouch = fn(&Tree, &str, TestHook);

/// Every path that draws an epoch before it stamps `alpha`, with `hook` run between the two.
const HELD_TOUCHES: [(&str, HeldTouch); 3] = [
    ("sampled match", |tree, _, hook| {
        match_until_sampled(tree, "alpha", hook);
    }),
    ("insert", |tree, tenant, hook| {
        AFTER_TOUCH_DRAW_HOOK.with(|cell| *cell.borrow_mut() = Some(hook));
        tree.insert_text("alpha", tenant);
    }),
    ("match_and_insert", |tree, tenant, hook| {
        tree.match_and_insert_with("alpha", |_| {
            AFTER_TOUCH_DRAW_HOOK.with(|cell| *cell.borrow_mut() = Some(hook));
            Some(tenant)
        });
    }),
];

#[test]
fn a_touch_held_after_its_draw_keeps_the_newer_stamp_of_another_thread() {
    let one_leaf = 5 + NODE_WEIGHT;
    for (path, touch) in HELD_TOUCHES {
        for (multi_owner, foreign) in [(false, false), (true, false), (false, true), (true, true)] {
            let case = format!("{path}, multi_owner={multi_owner}, foreign={foreign}");
            let tree = Arc::new(Tree::new());
            tree.insert_text("alpha", "t1");
            if multi_owner {
                tree.insert_text("alpha", "peer");
            }
            let owner = tree.match_prefix_with_counts("alpha").tenant;
            tree.insert_text("bravo", &owner);
            let alpha = Arc::clone(tree.root.children.get(&'a').expect("alpha").value());
            let bravo = Arc::clone(tree.root.children.get(&'b').expect("bravo").value());

            let newer = Arc::new(AtomicU64::new(0));
            let owner2 = Arc::clone(&owner);
            let (alpha2, newer2) = (Arc::clone(&alpha), Arc::clone(&newer));
            let hook = move || {
                if foreign {
                    let key = intern_tenant(&owner2);
                    alpha2.tenant_last_access_time.insert(key.clone(), u64::MAX);
                    bravo.tenant_last_access_time.insert(key, u64::MAX - 1);
                }
                let other = thread::spawn(move || {
                    // As lookups past the edges: an insert holds its edge until it has stamped.
                    let key = intern_tenant(&owner2);
                    for node in [&bravo, &alpha2] {
                        node.tenant_last_access_time.restamp(&key, get_epoch);
                    }
                    let stamp = alpha2.tenant_last_access_time.get(&*owner2);
                    newer2.store(stamp.expect("alpha ts"), Ordering::Relaxed);
                });
                other.join().expect("other thread panicked");
            };
            touch(&tree, &owner, Box::new(hook));

            let newer = newer.load(Ordering::Relaxed);
            assert!(newer > 0, "{case}: hook never ran");
            let after = alpha.tenant_last_access_time.get(&*owner);
            assert_eq!(after, Some(newer), "{case}: the held touch moved alpha");
            tree.evict_by_tenant(&owner, one_leaf);
            assert_eq!(tree.prefix_match_tenant("alpha", &owner), "alpha", "{case}");
            assert_eq!(tree.prefix_match_tenant("bravo", &owner), "", "{case}");
        }
    }
}

#[test]
fn a_touch_held_before_its_write_lock_keeps_the_order_of_another_thread() {
    let tree = Tree::new();
    tree.insert_text("alpha", "t1");
    tree.insert_text("bravo", "t1");
    let alpha = Arc::clone(tree.root.children.get(&'a').expect("alpha").value());
    let stamps = &alpha.tenant_last_access_time;
    let key = intern_tenant("t1");
    stamps.insert(key.clone(), u64::MAX);

    let (saw_foreign, hit_bravo) = (AtomicBool::new(false), AtomicBool::new(false));
    thread::scope(|scope| {
        scope.spawn(|| {
            assert!(wait_until(|| saw_foreign.load(Ordering::Acquire)));
            assert_eq!(tree.prefix_match_tenant("alpha", "t1"), "alpha");
            assert_eq!(tree.prefix_match_tenant("bravo", "t1"), "bravo");
            hit_bravo.store(true, Ordering::Release);
        });
        let mut draws = 0;
        stamps.restamp(&key, || {
            draws += 1;
            if draws == 2 {
                // Still under the read lock: the other thread queues first for the write lock.
                saw_foreign.store(true, Ordering::Release);
                assert!(wait_until(|| stamps.is_write_locked()));
            } else if draws == 3 {
                assert!(wait_until(|| hit_bravo.load(Ordering::Acquire)));
            }
            get_epoch()
        });
        assert_eq!(draws, 3);
    });
    tree.evict_tenant_by_size(5 + NODE_WEIGHT);
    assert_eq!(tree.prefix_match_tenant("alpha", "t1"), "");
    assert_eq!(tree.prefix_match_tenant("bravo", "t1"), "bravo");
}

#[test]
fn every_touch_lowers_a_stamp_ahead_of_the_local_clock() {
    let one_leaf = 5 + NODE_WEIGHT;
    for (path, touch) in HELD_TOUCHES {
        let tree = Tree::new();
        tree.insert_text("alpha", "t1");
        tree.insert_text("bravo", "t1");
        let alpha = Arc::clone(tree.root.children.get(&'a').expect("alpha").value());
        let bravo = Arc::clone(tree.root.children.get(&'b').expect("bravo").value());
        // Set while the touch is held: `match_and_insert` may take a sampled touch before it.
        let held = Arc::new(AtomicBool::new(false));
        let ran = Arc::clone(&held);
        let hook = move || {
            let key = intern_tenant("t1");
            alpha.tenant_last_access_time.insert(key.clone(), u64::MAX);
            bravo.tenant_last_access_time.insert(key, u64::MAX - 1);
            ran.store(true, Ordering::Relaxed);
        };
        touch(&tree, "t1", Box::new(hook));
        assert!(held.load(Ordering::Relaxed), "{path}: hook never ran");
        assert_eq!(tree.prefix_match_tenant("bravo", "t1"), "bravo");
        tree.evict_tenant_by_size(one_leaf);
        assert_eq!(tree.prefix_match_tenant("alpha", "t1"), "", "{path}");
        assert_eq!(tree.prefix_match_tenant("bravo", "t1"), "bravo", "{path}");
    }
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
        text: RwLock::new(NodeText::new("p".to_string())),
        tenant_last_access_time: new_tenant_map(),
        parent: RwLock::new(Some(Arc::downgrade(&hel))),
        parent_ptr: AtomicUsize::new(Arc::as_ptr(&hel) as usize),
        last_tenant: RwLock::new(Some(intern_tenant("w2"))),
        leaf_state: AtomicU32::new(0),
        path_hash: AtomicU64::new(0),
        children_epoch: AtomicU64::new(0),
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
    assert_eq!(split.text.read().as_str(), "hello ");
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

fn sends(tree: &Tree, text: &str, worker: &str) {
    tree.match_and_insert_with(text, |_| Some(worker));
}

fn taken(tree: &Tree) -> (Vec<(u64, String)>, u64) {
    let mut ends = Vec::new();
    let left_out = tree.take_ends(|path_hash, worker| ends.push((path_hash, worker.to_string())));
    (ends, left_out)
}

fn end(text: &str, worker: &str) -> (u64, String) {
    (crate::hash_node_path(text), worker.to_owned())
}

#[test]
fn a_tree_told_to_keep_ends_hands_each_request_once_under_its_own_paths_hash() {
    let tree = Tree::new();
    sends(&tree, "hello world", "t1");
    assert_eq!(taken(&tree), (Vec::new(), 0), "a tree not told to");

    tree.keep_ends(8);
    let sent = ["hello world", "hello there", "hello", "hello there", ""];
    for text in sent {
        sends(&tree, text, "t1");
    }
    let named = sent[..4].iter().map(|text| end(text, "t1")).collect();
    assert_eq!(taken(&tree), (named, 0), "the empty text is no prompt");
    assert_eq!(taken(&tree), (Vec::new(), 0), "once");
    assert_hashes_name_live_nodes(&tree);
    for text in &sent[..3] {
        assert!(tree.insert_tenant_by_hash(crate::hash_node_path(text), "peer"));
    }
}

#[test]
fn what_a_peer_or_a_plain_insert_writes_is_no_end_of_a_request() {
    let tree = Tree::new();
    tree.keep_ends(8);
    let hash = crate::hash_node_path("hello world");
    tree.insert_text_with_hash_unless_named("hello world", "peer", hash, None);
    assert!(tree.insert_tenant_by_hash(hash, "another"));
    tree.insert_text("hello there", "t1");
    tree.match_and_insert_with_hash("hello world", Some(hash), |_| Some("t1"));
    tree.match_and_insert_with("hello world", |_| None);
    assert_eq!(taken(&tree), (Vec::new(), 0));
}

#[test]
fn an_end_whose_worker_left_or_whose_node_was_evicted_is_not_handed() {
    let tree = Tree::new();
    tree.keep_ends(8);
    sends(&tree, "hello world", "leaves");
    sends(&tree, "hello world", "stays");
    sends(&tree, "another prompt", "leaves");
    tree.remove_tenant_all(&tenant("leaves"));
    assert_eq!(taken(&tree), (vec![end("hello world", "stays")], 0));

    sends(&tree, "hello world", "stays");
    tree.evict_tenant_by_size(0);
    assert_eq!(taken(&tree), (Vec::new(), 0));
    assert_eq!(tree.hashed_paths(), 0);
}

/// An open iterator keeps the nodes of a cleared tree, and their names, alive.
#[test]
fn a_cleared_tree_hands_no_end_from_before() {
    let tree = Tree::new();
    tree.keep_ends(8);
    sends(&tree, "hello world", "t1");
    assert_eq!(taken(&tree), (vec![end("hello world", "t1")], 0));
    sends(&tree, "hello world", "t1");
    let open = tree.iter_entries();
    tree.clear();
    assert_eq!(taken(&tree), (Vec::new(), 0));
    drop(open);
    sends(&tree, "hello world", "t2");
    assert_eq!(taken(&tree), (vec![end("hello world", "t2")], 0));
}

#[test]
fn an_empty_request_takes_no_place_in_the_log() {
    let tree = Tree::new();
    tree.keep_ends(1);
    sends(&tree, "", "t1");
    sends(&tree, "alpha", "t1");
    assert_eq!(taken(&tree), (vec![end("alpha", "t1")], 0));
}

#[test]
fn a_full_log_counts_the_ends_it_leaves_out() {
    let tree = Tree::new();
    tree.keep_ends(2);
    for text in ["alpha", "bravo", "charlie", "delta"] {
        sends(&tree, text, "t1");
    }
    let kept = vec![end("alpha", "t1"), end("bravo", "t1")];
    assert_eq!(taken(&tree), (kept, 2));
    sends(&tree, "charlie", "t1");
    assert_eq!(taken(&tree), (vec![end("charlie", "t1")], 0));
}

/// The take starts right behind the log's push, on another thread: it hands the end once the insert
/// lets go of the edge that the new leaf hangs under.
fn a_take_beside_the_insert_of(text: &str) {
    let tree = Arc::new(Tree::new());
    tree.keep_ends(8);
    sends(&tree, "system prompt A", "t1");
    assert_eq!(taken(&tree), (vec![end("system prompt A", "t1")], 0));

    let (beside, started) = (Arc::clone(&tree), Arc::new(Mutex::new(None)));
    let kept = Arc::clone(&started);
    AFTER_END_KEPT_HOOK.with(|cell| {
        *cell.borrow_mut() = Some(Box::new(move || {
            let (tell, told) = mpsc::channel();
            let taker = thread::spawn(move || {
                let ends = taken(&beside);
                let _ = tell.send(());
                ends
            });
            // Long enough for a take that waits for nothing to end inside the insert.
            let _ = told.recv_timeout(Duration::from_millis(200));
            *kept.lock().expect("the lock") = Some(taker);
        }));
    });
    sends(&tree, text, "t1");
    let taker = started.lock().expect("the lock").take();
    let handed = taker.expect("the hook ran").join().expect("the taker");
    assert_eq!(handed, (vec![end(text, "t1")], 0));
    assert_eq!(taken(&tree), (Vec::new(), 0), "once");
}

#[test]
fn a_take_beside_a_split_hands_the_new_leafs_end() {
    a_take_beside_the_insert_of("system prompt B");
}

#[test]
fn a_take_beside_a_fresh_leaf_hands_its_end() {
    a_take_beside_the_insert_of("another prompt");
}

#[test]
fn ends_pushed_beside_takes_are_each_handed_or_counted_once() {
    const EACH: usize = 2_000;
    let tree = Tree::new();
    tree.keep_ends(64);
    let done = AtomicBool::new(false);
    let (mut handed, mut left_out) = (0, 0);
    thread::scope(|scope| {
        let callers: Vec<_> = (0..4)
            .map(|caller| {
                let tree = &tree;
                scope.spawn(move || {
                    for at in 0..EACH {
                        sends(tree, &format!("{caller} says {at}"), "t1");
                    }
                })
            })
            .collect();
        let (tree, done) = (&tree, &done);
        let taker = scope.spawn(move || {
            let (mut handed, mut left_out) = (0, 0);
            loop {
                let last = done.load(Ordering::Acquire);
                left_out += tree.take_ends(|_, _| handed += 1);
                if last {
                    return (handed, left_out);
                }
            }
        });
        for caller in callers {
            caller.join().expect("a caller");
        }
        done.store(true, Ordering::Release);
        (handed, left_out) = taker.join().expect("the taker");
    });
    assert_eq!(handed + left_out, 4 * EACH as u64);
    assert_hashes_name_live_nodes(&tree);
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
    tree.insert_text_with_hash_unless_named("hello world", "t2", repair, None);
    assert_eq!(tree.hashed_paths(), 1);
    assert_eq!(tree.tenant_char_size(&tenant("t2")), 11 + NODE_WEIGHT);
    assert!(tree.insert_tenant_by_hash(request, "t3"));
    assert!(!tree.insert_tenant_by_hash(repair, "t3"));

    tree.insert_text("other text", "t1");
    tree.insert_text_with_hash_unless_named(
        "other text",
        "t2",
        crate::hash_node_path("other text"),
        None,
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
    tree.insert_text_with_hash_unless_named("", "t1", empty, None);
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

    assert_eq!(node.text.read().char_count(), 8);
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
        text: RwLock::new(NodeText::new("apex".to_string())),
        tenant_last_access_time: new_tenant_map(),
        parent: RwLock::new(Some(Arc::downgrade(&tree.root))),
        parent_ptr: AtomicUsize::new(Arc::as_ptr(&tree.root) as usize),
        last_tenant: RwLock::new(None),
        leaf_state: AtomicU32::new(0),
        path_hash: AtomicU64::new(0),
        children_epoch: AtomicU64::new(0),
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
        text: RwLock::new(NodeText::new("al".to_string())),
        tenant_last_access_time: new_tenant_map(),
        parent: RwLock::new(Some(Arc::downgrade(&tree.root))),
        parent_ptr: AtomicUsize::new(Arc::as_ptr(&tree.root) as usize),
        last_tenant: RwLock::new(None),
        leaf_state: AtomicU32::new(0),
        path_hash: AtomicU64::new(0),
        children_epoch: AtomicU64::new(0),
    });
    *leaf.parent.write() = Some(Arc::downgrade(&split_node));
    leaf.parent_ptr
        .store(Arc::as_ptr(&split_node) as usize, Ordering::Release);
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

#[test]
fn attach_counted_drops_zero_row_only_when_off_root() {
    assert_attach_drops_zero_row_only_when_off_root(|tree, node, tenant_key| {
        tree.attach_counted(node, tenant_key, 10, 0);
    });
}

#[test]
fn attach_end_drops_zero_row_only_when_off_root() {
    assert_attach_drops_zero_row_only_when_off_root(|tree, node, tenant_key| {
        tree.attach_end(node, tenant_key, 10, 1);
    });
}

/// `attach` counts 10 for the node ahead of the attach, which another then wins.
fn assert_attach_drops_zero_row_only_when_off_root(attach: fn(&Tree, &Node, &TenantKey)) {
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
                attach(&tree, &node, &tenant_key);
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
                attach(&tree, &node, &tenant_key);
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
    assert!(node_parent_is(&child, &tree.root));
    assert!(!node_parent_is(&child, &child));

    let fresh_key = intern_tenant("fresh-w");
    let split_node = Arc::new(Node {
        children: new_children_map(),
        text: RwLock::new(NodeText::new("abc".to_string())),
        tenant_last_access_time: new_tenant_map(),
        parent: RwLock::new(Some(Arc::downgrade(&tree.root))),
        parent_ptr: AtomicUsize::new(Arc::as_ptr(&tree.root) as usize),
        last_tenant: RwLock::new(Some(fresh_key.clone())),
        leaf_state: AtomicU32::new(0),
        path_hash: AtomicU64::new(0),
        children_epoch: AtomicU64::new(0),
    });
    split_node.tenant_last_access_time.insert(fresh_key, 1);

    let result = thread::scope(|scope| {
        let mut text_guard = child.text.write();
        let reader = scope.spawn(|| tree.match_and_insert_with("abcdef", |_| Some("stale-w")));
        while Arc::strong_count(&child) < 3 {
            thread::yield_now();
        }
        split_node.children.insert('d', Arc::clone(&child));
        *child.parent.write() = Some(Arc::downgrade(&split_node));
        child
            .parent_ptr
            .store(Arc::as_ptr(&split_node) as usize, Ordering::Release);
        *text_guard = NodeText::new("def".to_string());
        tree.root.children.insert('a', Arc::clone(&split_node));
        drop(text_guard);
        reader.join().unwrap()
    });
    assert_eq!(result.matched_char_count, 6);
    assert_eq!(result.tenant.as_ref(), "stale-w");
    assert!(node_parent_is(&split_node, &tree.root));
    assert!(node_parent_is(&child, &split_node));
    assert!(!node_parent_is(&child, &tree.root));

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

fn assert_tenant_counts_match(tree: &Tree) {
    let used = tree.get_used_size_per_tenant();
    assert_eq!(
        tree.total_char_size(),
        used.values().copied().sum::<usize>()
    );
    for (tenant, &chars) in &used {
        assert_eq!(tree.tenant_char_size(&Arc::from(tenant.as_str())), chars);
    }
    for (tenant, &chars) in &tree.get_tenant_char_count() {
        assert_eq!(used.get(tenant).copied().unwrap_or(0), chars);
    }
}

fn wait_until(cond: impl Fn() -> bool) -> bool {
    for _ in 0..10_000 {
        if cond() {
            return true;
        }
        thread::yield_now();
    }
    let (_tx, rx) = mpsc::channel::<()>();
    for _ in 0..10_000 {
        if cond() {
            return true;
        }
        let _ = rx.recv_timeout(Duration::from_millis(1));
    }
    cond()
}

#[test]
fn merge_tree_reciprocal_concurrent_merges_do_not_deadlock() {
    let timeout = Duration::from_secs(10);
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
        for _ in 0..2 {
            rx.recv_timeout(timeout)
                .expect("reciprocal merge timed out (possible deadlock)");
        }
    };

    {
        let (a, b) = build_pair();
        let b_ab = Arc::clone(b.root.children.get(&'a').unwrap().value());
        let (snap_tx, snap_rx) = mpsc::channel();
        let (go_tx, go_rx) = mpsc::channel();
        let (done1_tx, done1_rx) = mpsc::channel();
        let (done2_tx, done2_rx) = mpsc::channel();

        let h1 = {
            let (a, b) = (Arc::clone(&a), Arc::clone(&b));
            thread::spawn(move || {
                MERGE_AFTER_CLONE_HOOK.with(|cell| {
                    *cell.borrow_mut() = Some(Box::new(move || {
                        let _ = snap_tx.send(());
                        let _ = go_rx.recv_timeout(timeout);
                    }));
                });
                a.merge_tree(&b);
                let _ = done1_tx.send("a->b");
            })
        };
        snap_rx
            .recv_timeout(timeout)
            .expect("a.merge_tree(&b) never reached post-snapshot checkpoint");

        let hold_b_ab = b_ab.text.write();
        let h2 = {
            let (a, b) = (Arc::clone(&a), Arc::clone(&b));
            thread::spawn(move || {
                b.merge_tree(&a);
                let _ = done2_tx.send("b->a");
            })
        };
        if !wait_until(|| b.root.children.try_get(&'a').is_locked()) {
            let _ = go_tx.send(());
            drop(hold_b_ab);
            panic!("b.merge_tree(&a) never parked on Case 3 split entry");
        }

        let _ = go_tx.send(());
        let res1 = done1_rx.recv_timeout(timeout);
        drop(hold_b_ab);
        res1.expect("a.merge_tree(&b) did not complete while b->a held Case 3 split entry");
        done2_rx
            .recv_timeout(timeout)
            .expect("b.merge_tree(&a) timed out after releasing split lock");
        h1.join().expect("a.merge_tree(&b) panicked");
        h2.join().expect("b.merge_tree(&a) panicked");
        assert_reciprocal_merge_result(&a, &b);
    }

    {
        let (a, b) = build_pair();
        let a_a = Arc::clone(a.root.children.get(&'a').unwrap().value());
        let a_b = Arc::clone(a_a.children.get(&'b').unwrap().value());
        let (snap_tx, snap_rx) = mpsc::channel();
        let (go_tx, go_rx) = mpsc::channel();
        let (done1_tx, done1_rx) = mpsc::channel();
        let (done2_tx, done2_rx) = mpsc::channel();

        let h2 = {
            let (a, b) = (Arc::clone(&a), Arc::clone(&b));
            thread::spawn(move || {
                MERGE_AFTER_CLONE_HOOK.with(|cell| {
                    *cell.borrow_mut() = Some(Box::new(move || {
                        let _ = snap_tx.send(());
                        let _ = go_rx.recv_timeout(timeout);
                    }));
                });
                b.merge_tree(&a);
                let _ = done2_tx.send("b->a");
            })
        };
        snap_rx
            .recv_timeout(timeout)
            .expect("b.merge_tree(&a) never reached post-snapshot checkpoint");

        let hold_a_b = a_b.text.write();
        let h1 = {
            let (a, b) = (Arc::clone(&a), Arc::clone(&b));
            thread::spawn(move || {
                a.merge_tree(&b);
                let _ = done1_tx.send("a->b");
            })
        };
        if !wait_until(|| {
            a_a.tenant_last_access_time.contains_key("tb-0")
                && a_a.children.try_get(&'b').is_locked()
        }) {
            let _ = go_tx.send(());
            drop(hold_a_b);
            panic!("a.merge_tree(&b) never parked on Case 2 remainder");
        }

        let _ = go_tx.send(());
        let res2 = done2_rx.recv_timeout(timeout);
        drop(hold_a_b);
        res2.expect("b.merge_tree(&a) did not complete Case 3 split while a->b held remainder");
        done1_rx
            .recv_timeout(timeout)
            .expect("a.merge_tree(&b) timed out after releasing remainder lock");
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

            if !wait_until(|| local_a.tenant_last_access_time.contains_key("t1")) {
                drop(held);
                panic!("merge never reached prefix node `a`");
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
        assert_eq!(
            local_c.last_tenant.read().as_deref().map(AsRef::as_ref),
            Some("t1")
        );
        assert_eq!(
            local.get_tenant_char_count(),
            local.get_used_size_per_tenant()
        );
    }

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

            if !wait_until(|| local_a.tenant_last_access_time.contains_key("t1")) {
                drop(held);
                panic!("merge never reached prefix node `a`");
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
        assert_eq!(
            local_d.last_tenant.read().as_deref().map(AsRef::as_ref),
            Some("t1")
        );
        assert_eq!(
            local.get_tenant_char_count(),
            local.get_used_size_per_tenant()
        );
    }
}

#[test]
fn merge_tree_does_not_orphan_concurrently_inserted_descendant_tenants() {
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

        if !wait_until(|| local.root.children.try_get(&'a').is_locked()) {
            drop(held);
            panic!("merge never reached Case 1 lock on `a`");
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

        if !wait_until(|| local.root.children.try_get(&'a').is_locked()) {
            drop(held);
            panic!("merge never reached Case 1 lock on `a`");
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

        if !wait_until(|| local_a.tenant_last_access_time.contains_key("t1")) {
            drop(held);
            panic!("merge never reached Case 2 prefix node `a`");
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
        assert!(grafted.last_tenant.read().is_none());
    }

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
        assert_eq!(
            grafted_ab.last_tenant.read().as_deref().map(AsRef::as_ref),
            Some("t1")
        );
        assert_eq!(
            grafted_c.last_tenant.read().as_deref().map(AsRef::as_ref),
            Some("t1")
        );
    }

    {
        let remote = Tree::new();
        remote.insert_text("ab", "t1");
        let remote_ab = Arc::clone(remote.root.children.get(&'a').unwrap().value());
        *remote_ab.last_tenant.write() = Some(intern_tenant("evicted"));

        let local = Tree::new();
        local.merge_tree(&remote);
        let grafted_ab = Arc::clone(local.root.children.get(&'a').unwrap().value());
        assert!(grafted_ab.last_tenant.read().is_none());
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
    assert!(local_a.tenant_last_access_time.contains_key("L"));
    assert!(!local_a.tenant_last_access_time.contains_key("R"));
    assert!(!local_a.tenant_last_access_time.contains_key("T"));
    assert!(local_a.children.get(&'b').is_none());
    assert_eq!(local.prefix_match_tenant("abc", "T"), "");
    assert_eq!(local.prefix_match_tenant("x", "T"), "x");
    assert_eq!(local.tenant_char_size(&Arc::from("T")), 1 + NODE_WEIGHT);
    assert_tenant_counts_match(&local);

    let t: TenantId = Arc::from("T");
    let local2 = Arc::new(Tree::new());
    local2.insert_text("a", "L");
    local2.insert_text("x", "T");
    let remote2 = Arc::new(Tree::from_snapshot(&snap));
    let r2_0 = Arc::clone(remote2.root.children.get(&'0').unwrap().value());
    let r2_z = Arc::clone(r2_0.children.get(&'z').unwrap().value());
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
    drop(hold_z2);

    if !wait_until(|| r2_u.children.try_get_mut(&'v').is_locked()) {
        drop(hold_v2);
        panic!("clone never parked on gate `v`");
    }
    remote2.remove_tenant_all(&t);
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
    remote3.clear();
    drop(hold_v3);

    rx3.recv_timeout(Duration::from_secs(10))
        .expect("clear merge timed out");
    h3.join().expect("clear merge panicked");

    let local3_a = Arc::clone(local3.root.children.get(&'a').unwrap().value());
    assert!(!local3_a.tenant_last_access_time.contains_key("T"));
    assert!(local3_a.children.get(&'b').is_none());
    assert_eq!(local3.prefix_match_tenant("ab", "T"), "");
    assert_eq!(local3.tenant_char_size(&t), 1 + NODE_WEIGHT);
    assert_eq!(
        local3.get_tenant_char_count(),
        local3.get_used_size_per_tenant()
    );
}

#[test]
fn merge_tree_preserves_surviving_descendant_across_mid_clone_targeted_eviction() {
    let t: TenantId = Arc::from("T");
    let tmp: TenantId = Arc::from("tmp");

    {
        let local = Arc::new(Tree::new());
        let remote = Arc::new(Tree::new());
        remote.insert_text("abc", "tmp");
        remote.insert_text("ab", "tmp");
        remote.insert_text("a", "tmp");
        remote.insert_text("abc", "T");
        remote.remove_tenant_all(&tmp);
        remote.insert_text("qwuv", "G");
        remote.insert_text("qwu", "G");
        remote.insert_text("qw", "G");
        remote.insert_text("q", "G");

        remote.evict_by_tenant(&t, 2 * (1 + NODE_WEIGHT));
        let r_a = Arc::clone(remote.root.children.get(&'a').unwrap().value());
        let r_b = Arc::clone(r_a.children.get(&'b').unwrap().value());
        let r_c = Arc::clone(r_b.children.get(&'c').unwrap().value());
        assert!(!r_a.tenant_last_access_time.contains_key("T"));
        assert!(r_b.tenant_last_access_time.contains_key("T"));
        assert!(r_c.tenant_last_access_time.contains_key("T"));

        let r_q = Arc::clone(remote.root.children.get(&'q').unwrap().value());
        let r_w = Arc::clone(r_q.children.get(&'w').unwrap().value());
        let r_u = Arc::clone(r_w.children.get(&'u').unwrap().value());
        let r_v = Arc::clone(r_u.children.get(&'v').unwrap().value());

        let (tx, rx) = mpsc::channel();
        let hold_v = r_v.text.write();
        let handle = {
            let (local, remote) = (Arc::clone(&local), Arc::clone(&remote));
            thread::spawn(move || {
                local.merge_tree(&remote);
                let _ = tx.send(());
            })
        };

        if !wait_until(|| r_u.children.try_get_mut(&'v').is_locked()) {
            drop(hold_v);
            panic!("clone never parked on gate `v`");
        }
        remote.evict_by_tenant(&t, 1 + NODE_WEIGHT);
        assert!(!r_b.tenant_last_access_time.contains_key("T"));
        assert!(r_c.tenant_last_access_time.contains_key("T"));
        drop(hold_v);

        rx.recv_timeout(Duration::from_secs(10))
            .expect("merge timed out");
        handle.join().expect("merge panicked");

        let l_a = Arc::clone(local.root.children.get(&'a').unwrap().value());
        let l_b = Arc::clone(l_a.children.get(&'b').unwrap().value());
        let l_c = Arc::clone(l_b.children.get(&'c').unwrap().value());
        assert!(!l_a.tenant_last_access_time.contains_key("T"));
        assert!(!l_b.tenant_last_access_time.contains_key("T"));
        assert!(l_c.tenant_last_access_time.contains_key("T"));
        assert_eq!(local.tenant_char_size(&t), 1 + NODE_WEIGHT);
        assert_eq!(
            local.get_tenant_char_count(),
            local.get_used_size_per_tenant()
        );
    }

    {
        let local = Arc::new(Tree::new());
        local.insert_text("ab", "T");

        let remote = Arc::new(Tree::new());
        remote.insert_text("ab", "R");
        remote.insert_text("a", "R");
        remote.insert_text("abc", "T");
        remote.insert_text("qwuv", "G");
        remote.insert_text("qwu", "G");
        remote.insert_text("qw", "G");
        remote.insert_text("q", "G");

        remote.evict_by_tenant(&t, 2 * (1 + NODE_WEIGHT));
        let r_q = Arc::clone(remote.root.children.get(&'q').unwrap().value());
        let r_w = Arc::clone(r_q.children.get(&'w').unwrap().value());
        let r_u = Arc::clone(r_w.children.get(&'u').unwrap().value());
        let r_v = Arc::clone(r_u.children.get(&'v').unwrap().value());

        let (tx, rx) = mpsc::channel();
        let hold_v = r_v.text.write();
        let handle = {
            let (local, remote) = (Arc::clone(&local), Arc::clone(&remote));
            thread::spawn(move || {
                local.merge_tree(&remote);
                let _ = tx.send(());
            })
        };

        if !wait_until(|| r_u.children.try_get_mut(&'v').is_locked()) {
            drop(hold_v);
            panic!("clone never parked on gate `v`");
        }
        remote.evict_by_tenant(&t, 1 + NODE_WEIGHT);
        drop(hold_v);

        rx.recv_timeout(Duration::from_secs(10))
            .expect("merge timed out");
        handle.join().expect("merge panicked");

        assert_eq!(local.prefix_match_tenant("abc", "T"), "abc");
        assert_eq!(
            local.get_tenant_char_count(),
            local.get_used_size_per_tenant()
        );
    }
}

#[test]
fn merge_tree_keeps_child_tenant_across_static_gap_above_live_parent() {
    let t: TenantId = Arc::from("T");
    let local = Arc::new(Tree::new());
    let remote = Arc::new(Tree::new());
    remote.insert_text("0yz", "R");
    remote.insert_text("0y", "R");
    remote.insert_text("0", "R");
    remote.insert_text("xab", "R");
    remote.insert_text("xa", "R");
    remote.insert_text("x", "R");
    remote.insert_text("xab", "T");
    remote.evict_by_tenant(&t, 1 + NODE_WEIGHT);

    let r_0 = Arc::clone(remote.root.children.get(&'0').unwrap().value());
    let r_y = Arc::clone(r_0.children.get(&'y').unwrap().value());
    let r_z = Arc::clone(r_y.children.get(&'z').unwrap().value());
    let r_x = Arc::clone(remote.root.children.get(&'x').unwrap().value());
    let r_a = Arc::clone(r_x.children.get(&'a').unwrap().value());
    let r_b = Arc::clone(r_a.children.get(&'b').unwrap().value());
    assert!(!r_x.tenant_last_access_time.contains_key("T"));
    assert!(!r_a.tenant_last_access_time.contains_key("T"));
    assert!(r_b.tenant_last_access_time.contains_key("T"));

    let (tx, rx) = mpsc::channel();
    let hold_z = r_z.text.write();
    let handle = {
        let (local, remote) = (Arc::clone(&local), Arc::clone(&remote));
        thread::spawn(move || {
            local.merge_tree(&remote);
            let _ = tx.send(());
        })
    };

    if !wait_until(|| r_y.children.try_get_mut(&'z').is_locked()) {
        drop(hold_z);
        panic!("clone never parked on gate `z`");
    }
    remote.insert_text("xab", "T");
    remote.evict_by_tenant(&t, 2 * (1 + NODE_WEIGHT));
    assert!(!r_x.tenant_last_access_time.contains_key("T"));
    assert!(r_a.tenant_last_access_time.contains_key("T"));
    assert!(r_b.tenant_last_access_time.contains_key("T"));
    drop(hold_z);

    rx.recv_timeout(Duration::from_secs(10))
        .expect("merge timed out");
    handle.join().expect("merge panicked");

    let l_x = Arc::clone(local.root.children.get(&'x').unwrap().value());
    let l_a = Arc::clone(l_x.children.get(&'a').unwrap().value());
    let l_b = Arc::clone(l_a.children.get(&'b').unwrap().value());
    assert!(!l_x.tenant_last_access_time.contains_key("T"));
    assert!(l_a.tenant_last_access_time.contains_key("T"));
    assert!(l_b.tenant_last_access_time.contains_key("T"));
    assert_eq!(local.tenant_char_size(&t), 2 * (1 + NODE_WEIGHT));
    assert_eq!(
        local.get_tenant_char_count(),
        local.get_used_size_per_tenant()
    );
}

#[test]
fn merge_tree_does_not_fabricate_purged_suffix_on_parent_reinsert() {
    let t: TenantId = Arc::from("T");

    {
        let local = Arc::new(Tree::new());
        let remote = Arc::new(Tree::new());
        remote.insert_text("a", "R");
        remote.insert_text("ab", "T");
        remote.evict_by_tenant(&t, 1 + NODE_WEIGHT);
        remote.insert_text("qwu", "G");
        remote.insert_text("qw", "G");
        remote.insert_text("q", "G");

        let r_q = Arc::clone(remote.root.children.get(&'q').unwrap().value());
        let r_w = Arc::clone(r_q.children.get(&'w').unwrap().value());
        let r_u = Arc::clone(r_w.children.get(&'u').unwrap().value());

        let (tx, rx) = mpsc::channel();
        let hold_u = r_u.text.write();
        let handle = {
            let (local, remote) = (Arc::clone(&local), Arc::clone(&remote));
            thread::spawn(move || {
                local.merge_tree(&remote);
                let _ = tx.send(());
            })
        };

        if !wait_until(|| r_w.children.try_get_mut(&'u').is_locked()) {
            drop(hold_u);
            panic!("clone never parked on gate `u`");
        }
        remote.remove_tenant_all(&t);
        remote.insert_text("a", "T");
        drop(hold_u);

        rx.recv_timeout(Duration::from_secs(10))
            .expect("merge timed out");
        handle.join().expect("merge panicked");

        let l_a = Arc::clone(local.root.children.get(&'a').unwrap().value());
        assert_eq!(local.prefix_match_tenant("ab", "T"), "a");
        assert!(l_a.tenant_last_access_time.contains_key("T"));
        assert!(l_a.children.get(&'b').is_none());
        assert_eq!(local.tenant_char_size(&t), 1 + NODE_WEIGHT);
        let used = local.get_used_size_per_tenant();
        assert_eq!(used.get("T").copied().unwrap_or(0), 1 + NODE_WEIGHT);
        assert_eq!(
            local.total_char_size(),
            used.values().copied().sum::<usize>()
        );
        for (tenant, &chars) in &used {
            assert_eq!(local.tenant_char_size(&Arc::from(tenant.as_str())), chars);
        }
        for (tenant, &chars) in &local.get_tenant_char_count() {
            assert_eq!(used.get(tenant).copied().unwrap_or(0), chars);
        }
    }

    {
        let local = Arc::new(Tree::new());
        let remote = Arc::new(Tree::new());
        remote.insert_text("ab", "R");
        remote.insert_text("a", "R");
        remote.insert_text("ab", "T");
        remote.evict_by_tenant(&t, 1 + NODE_WEIGHT);
        remote.insert_text("qwu", "G");
        remote.insert_text("qw", "G");
        remote.insert_text("q", "G");

        let r_q = Arc::clone(remote.root.children.get(&'q').unwrap().value());
        let r_w = Arc::clone(r_q.children.get(&'w').unwrap().value());
        let r_u = Arc::clone(r_w.children.get(&'u').unwrap().value());

        let (tx, rx) = mpsc::channel();
        let hold_u = r_u.text.write();
        let handle = {
            let (local, remote) = (Arc::clone(&local), Arc::clone(&remote));
            thread::spawn(move || {
                local.merge_tree(&remote);
                let _ = tx.send(());
            })
        };

        if !wait_until(|| r_w.children.try_get_mut(&'u').is_locked()) {
            drop(hold_u);
            panic!("clone never parked on gate `u`");
        }
        remote.remove_tenant_all(&t);
        remote.insert_text("a", "T");
        drop(hold_u);

        rx.recv_timeout(Duration::from_secs(10))
            .expect("merge timed out");
        handle.join().expect("merge panicked");

        let l_a = Arc::clone(local.root.children.get(&'a').unwrap().value());
        let l_b = Arc::clone(l_a.children.get(&'b').unwrap().value());
        assert_eq!(local.prefix_match_tenant("ab", "T"), "a");
        assert!(l_a.tenant_last_access_time.contains_key("T"));
        assert!(l_b.tenant_last_access_time.contains_key("R"));
        assert!(!l_b.tenant_last_access_time.contains_key("T"));
        assert_eq!(local.tenant_char_size(&t), 1 + NODE_WEIGHT);
        let used = local.get_used_size_per_tenant();
        assert_eq!(used.get("T").copied().unwrap_or(0), 1 + NODE_WEIGHT);
        assert_eq!(
            local.total_char_size(),
            used.values().copied().sum::<usize>()
        );
        for (tenant, &chars) in &used {
            assert_eq!(local.tenant_char_size(&Arc::from(tenant.as_str())), chars);
        }
        for (tenant, &chars) in &local.get_tenant_char_count() {
            assert_eq!(used.get(tenant).copied().unwrap_or(0), chars);
        }
    }
}

#[test]
fn merge_tree_drops_mid_clone_insert_when_purge_strips_ancestors_first() {
    let t: TenantId = Arc::from("T");
    let build_remote = || {
        let remote = Arc::new(Tree::new());
        remote.insert_text("0z", "R");
        remote.insert_text("0", "R");
        remote.insert_text("a", "R");
        remote
    };

    for insert_three_levels in [false, true] {
        let local = Arc::new(Tree::new());
        local.insert_text("a", "L");
        local.insert_text("x", "T");

        let remote = build_remote();
        let r_0 = Arc::clone(remote.root.children.get(&'0').unwrap().value());
        let r_z = Arc::clone(r_0.children.get(&'z').unwrap().value());
        let r_a = Arc::clone(remote.root.children.get(&'a').unwrap().value());

        let (tx, rx) = mpsc::channel();
        let hold_z = r_z.text.write();
        let handle = {
            let (local, remote) = (Arc::clone(&local), Arc::clone(&remote));
            thread::spawn(move || {
                local.merge_tree(&remote);
                let _ = tx.send(());
            })
        };

        if !wait_until(|| r_0.children.try_get_mut(&'z').is_locked()) {
            drop(hold_z);
            panic!("clone never parked on gate `z`");
        }
        remote.insert_text("ab", "T");
        let r_b = Arc::clone(r_a.children.get(&'b').unwrap().value());
        let leaf = if insert_three_levels {
            remote.insert_text("abc", "T");
            Arc::clone(r_b.children.get(&'c').unwrap().value())
        } else {
            Arc::clone(&r_b)
        };

        let (purge_tx, purge_rx) = mpsc::channel();
        let hold_leaf = leaf.tenant_last_access_time.read_lock();
        assert!(hold_leaf.get("T").is_some(), "leaf must hold T");
        let purge_handle = {
            let (remote, t) = (Arc::clone(&remote), Arc::clone(&t));
            thread::spawn(move || {
                remote.remove_tenant_all(&t);
                let _ = purge_tx.send(());
            })
        };

        if !wait_until(|| {
            !remote.root.tenant_last_access_time.contains_key("T")
                && !r_a.tenant_last_access_time.contains_key("T")
                && (!insert_three_levels || !r_b.tenant_last_access_time.contains_key("T"))
                && leaf.text.try_write().is_none()
        }) {
            drop(hold_z);
            drop(hold_leaf);
            panic!("remove_tenant_all never stripped ancestors before pausing on leaf");
        }
        assert!(hold_leaf.get("T").is_some());
        let hold_count = remote
            .tenant_char_count
            .get_mut("T")
            .expect("T must have a char count row");
        drop(hold_z);
        drop(hold_leaf);

        if !wait_until(|| remote.quiesce.quiesce_waiters.load(Ordering::Acquire) > 0) {
            drop(hold_count);
            panic!("clone never waited on active purge");
        }
        drop(hold_count);

        purge_rx
            .recv_timeout(Duration::from_secs(10))
            .expect("remove_tenant_all timed out");
        rx.recv_timeout(Duration::from_secs(10))
            .expect("merge timed out");
        purge_handle.join().expect("remove_tenant_all panicked");
        handle.join().expect("merge panicked");

        let query = if insert_three_levels { "abc" } else { "ab" };
        let l_a = Arc::clone(local.root.children.get(&'a').unwrap().value());
        assert!(!l_a.tenant_last_access_time.contains_key("T"));
        assert!(l_a.children.get(&'b').is_none());
        assert_eq!(local.prefix_match_tenant(query, "T"), "");
        assert!(!local
            .match_prefix_with_counts(query)
            .matched_tenants
            .iter()
            .any(|id| id.as_ref() == "T"));
        assert_eq!(local.tenant_char_size(&t), 1 + NODE_WEIGHT);
        assert_eq!(
            local.get_tenant_char_count(),
            local.get_used_size_per_tenant()
        );
    }
}

#[test]
fn merge_tree_cascades_mid_clone_drop_across_untagged_intermediate() {
    let t: TenantId = Arc::from("T");
    let local = Arc::new(Tree::new());
    let remote = Arc::new(Tree::new());
    for text in ["01234", "0123", "012", "01", "0", "xab", "xa", "x"] {
        remote.insert_text(text, "R");
    }

    let r_0 = Arc::clone(remote.root.children.get(&'0').unwrap().value());
    let r_1 = Arc::clone(r_0.children.get(&'1').unwrap().value());
    let r_2 = Arc::clone(r_1.children.get(&'2').unwrap().value());
    let r_3 = Arc::clone(r_2.children.get(&'3').unwrap().value());
    let r_4 = Arc::clone(r_3.children.get(&'4').unwrap().value());

    let (tx, rx) = mpsc::channel();
    let hold_1 = r_1.text.write();
    let hold_3 = r_3.text.write();
    let hold_4 = r_4.text.write();
    let handle = {
        let (local, remote) = (Arc::clone(&local), Arc::clone(&remote));
        thread::spawn(move || {
            local.merge_tree(&remote);
            let _ = tx.send(());
        })
    };

    if !wait_until(|| r_0.children.try_get_mut(&'1').is_locked()) {
        drop(hold_1);
        drop(hold_3);
        drop(hold_4);
        panic!("clone never parked on gate `1`");
    }
    remote.insert_text("xa", "T");
    drop(hold_1);

    if !wait_until(|| r_2.children.try_get_mut(&'3').is_locked()) {
        drop(hold_3);
        drop(hold_4);
        panic!("clone never parked on gate `3`");
    }
    remote.insert_text("xabc", "T");
    drop(hold_3);

    if !wait_until(|| r_3.children.try_get_mut(&'4').is_locked()) {
        drop(hold_4);
        panic!("clone never parked on gate `4`");
    }
    remote.remove_tenant_all(&t);
    drop(hold_4);

    rx.recv_timeout(Duration::from_secs(10))
        .expect("merge timed out");
    handle.join().expect("merge panicked");

    let l_x = Arc::clone(local.root.children.get(&'x').unwrap().value());
    let l_a = Arc::clone(l_x.children.get(&'a').unwrap().value());
    let l_b = Arc::clone(l_a.children.get(&'b').unwrap().value());
    assert!(!l_x.tenant_last_access_time.contains_key("T"));
    assert!(!l_a.tenant_last_access_time.contains_key("T"));
    assert!(!l_b.tenant_last_access_time.contains_key("T"));
    assert!(l_b.children.get(&'c').is_none());
    assert_eq!(local.prefix_match_tenant("xabc", "T"), "");
    assert_eq!(local.tenant_char_size(&t), 0);
    assert_eq!(
        local.get_tenant_char_count(),
        local.get_used_size_per_tenant()
    );
}

#[test]
fn merge_tree_backfills_ancestors_across_mid_clone_edge_split() {
    let t: TenantId = Arc::from("T");

    {
        let local = Arc::new(Tree::new());
        let remote = Arc::new(Tree::new());
        for text in ["012", "01", "0", "pab", "p"] {
            remote.insert_text(text, "R");
        }

        let r_0 = Arc::clone(remote.root.children.get(&'0').unwrap().value());
        let r_1 = Arc::clone(r_0.children.get(&'1').unwrap().value());
        let r_2 = Arc::clone(r_1.children.get(&'2').unwrap().value());

        let (tx, rx) = mpsc::channel();
        let hold_2 = r_2.text.write();
        let handle = {
            let (local, remote) = (Arc::clone(&local), Arc::clone(&remote));
            thread::spawn(move || {
                local.merge_tree(&remote);
                let _ = tx.send(());
            })
        };

        if !wait_until(|| r_1.children.try_get_mut(&'2').is_locked()) {
            drop(hold_2);
            panic!("clone never parked on gate `2`");
        }
        remote.insert_text("pax", "S");
        remote.insert_text("pabd", "T");
        drop(hold_2);

        rx.recv_timeout(Duration::from_secs(10))
            .expect("merge timed out");
        handle.join().expect("merge panicked");

        assert_eq!(remote.prefix_match_tenant("pabd", "T"), "pabd");
        assert_eq!(local.prefix_match_tenant("pabd", "T"), "pabd");
        let l_p = Arc::clone(local.root.children.get(&'p').unwrap().value());
        let l_a = Arc::clone(l_p.children.get(&'a').unwrap().value());
        let l_b = Arc::clone(l_a.children.get(&'b').unwrap().value());
        let l_d = Arc::clone(l_b.children.get(&'d').unwrap().value());
        assert!(l_p.tenant_last_access_time.contains_key("T"));
        assert!(l_a.tenant_last_access_time.contains_key("T"));
        assert!(l_b.tenant_last_access_time.contains_key("T"));
        assert!(l_d.tenant_last_access_time.contains_key("T"));
        assert_eq!(local.tenant_char_size(&t), 4 + 4 * NODE_WEIGHT);
        assert_eq!(local.tenant_char_size(&t), remote.tenant_char_size(&t));
        assert_eq!(
            local.get_tenant_char_count(),
            local.get_used_size_per_tenant()
        );
    }

    {
        let local = Arc::new(Tree::new());
        let remote = Arc::new(Tree::new());
        for text in ["012", "01", "0", "pabcd", "p"] {
            remote.insert_text(text, "R");
        }

        let r_0 = Arc::clone(remote.root.children.get(&'0').unwrap().value());
        let r_1 = Arc::clone(r_0.children.get(&'1').unwrap().value());
        let r_2 = Arc::clone(r_1.children.get(&'2').unwrap().value());

        let (tx, rx) = mpsc::channel();
        let hold_2 = r_2.text.write();
        let handle = {
            let (local, remote) = (Arc::clone(&local), Arc::clone(&remote));
            thread::spawn(move || {
                local.merge_tree(&remote);
                let _ = tx.send(());
            })
        };

        if !wait_until(|| r_1.children.try_get_mut(&'2').is_locked()) {
            drop(hold_2);
            panic!("clone never parked on gate `2`");
        }
        remote.insert_text("paby", "S");
        remote.insert_text("pax", "S");
        remote.insert_text("pabcde", "T");
        drop(hold_2);

        rx.recv_timeout(Duration::from_secs(10))
            .expect("merge timed out");
        handle.join().expect("merge panicked");

        assert_eq!(remote.prefix_match_tenant("pabcde", "T"), "pabcde");
        assert_eq!(local.prefix_match_tenant("pabcde", "T"), "pabcde");
        assert_eq!(local.tenant_char_size(&t), 6 + 5 * NODE_WEIGHT);
        assert_eq!(local.tenant_char_size(&t), remote.tenant_char_size(&t));
        assert_eq!(
            local.get_tenant_char_count(),
            local.get_used_size_per_tenant()
        );
    }

    {
        let local = Arc::new(Tree::new());
        let remote = Arc::new(Tree::new());
        for text in ["0123", "012", "01", "0", "pab", "p"] {
            remote.insert_text(text, "R");
        }

        let r_0 = Arc::clone(remote.root.children.get(&'0').unwrap().value());
        let r_1 = Arc::clone(r_0.children.get(&'1').unwrap().value());
        let r_2 = Arc::clone(r_1.children.get(&'2').unwrap().value());
        let r_3 = Arc::clone(r_2.children.get(&'3').unwrap().value());

        let (tx, rx) = mpsc::channel();
        let hold_2 = r_2.text.write();
        let hold_3 = r_3.text.write();
        let handle = {
            let (local, remote) = (Arc::clone(&local), Arc::clone(&remote));
            thread::spawn(move || {
                local.merge_tree(&remote);
                let _ = tx.send(());
            })
        };

        if !wait_until(|| r_1.children.try_get_mut(&'2').is_locked()) {
            drop(hold_2);
            drop(hold_3);
            panic!("clone never parked on gate `2`");
        }
        remote.insert_text("pabd", "T");
        drop(hold_2);

        if !wait_until(|| r_2.children.try_get_mut(&'3').is_locked()) {
            drop(hold_3);
            panic!("clone never parked on gate `3`");
        }
        remote.remove_tenant_all(&t);
        drop(hold_3);

        rx.recv_timeout(Duration::from_secs(10))
            .expect("merge timed out");
        handle.join().expect("merge panicked");

        let l_p = Arc::clone(local.root.children.get(&'p').unwrap().value());
        let l_ab = Arc::clone(l_p.children.get(&'a').unwrap().value());
        assert!(!l_p.tenant_last_access_time.contains_key("T"));
        assert!(!l_ab.tenant_last_access_time.contains_key("T"));
        assert!(l_ab.children.get(&'d').is_none());
        assert_eq!(local.prefix_match_tenant("pabd", "T"), "");
        assert_eq!(local.tenant_char_size(&t), 0);
        assert_eq!(
            local.get_tenant_char_count(),
            local.get_used_size_per_tenant()
        );
    }

    {
        let local = Arc::new(Tree::new());
        let remote = Arc::new(Tree::new());
        for text in ["0123", "012", "01", "0", "pab", "p"] {
            remote.insert_text(text, "R");
        }

        let r_0 = Arc::clone(remote.root.children.get(&'0').unwrap().value());
        let r_1 = Arc::clone(r_0.children.get(&'1').unwrap().value());
        let r_2 = Arc::clone(r_1.children.get(&'2').unwrap().value());
        let r_3 = Arc::clone(r_2.children.get(&'3').unwrap().value());

        let (tx, rx) = mpsc::channel();
        let hold_2 = r_2.text.write();
        let hold_3 = r_3.text.write();
        let handle = {
            let (local, remote) = (Arc::clone(&local), Arc::clone(&remote));
            thread::spawn(move || {
                local.merge_tree(&remote);
                let _ = tx.send(());
            })
        };

        if !wait_until(|| r_1.children.try_get_mut(&'2').is_locked()) {
            drop(hold_2);
            drop(hold_3);
            panic!("clone never parked on gate `2`");
        }
        remote.insert_text("pax", "S");
        remote.insert_text("pabd", "T");
        drop(hold_2);

        if !wait_until(|| r_2.children.try_get_mut(&'3').is_locked()) {
            drop(hold_3);
            panic!("clone never parked on gate `3`");
        }
        remote.remove_tenant_all(&t);
        drop(hold_3);

        rx.recv_timeout(Duration::from_secs(10))
            .expect("merge timed out");
        handle.join().expect("merge panicked");

        let l_p = Arc::clone(local.root.children.get(&'p').unwrap().value());
        let l_a = Arc::clone(l_p.children.get(&'a').unwrap().value());
        let l_b = Arc::clone(l_a.children.get(&'b').unwrap().value());
        assert!(!l_p.tenant_last_access_time.contains_key("T"));
        assert!(!l_a.tenant_last_access_time.contains_key("T"));
        assert!(!l_b.tenant_last_access_time.contains_key("T"));
        assert!(l_b.children.get(&'d').is_none());
        assert_eq!(local.prefix_match_tenant("pabd", "T"), "");
        assert_eq!(local.tenant_char_size(&t), 0);
        assert_eq!(
            local.get_tenant_char_count(),
            local.get_used_size_per_tenant()
        );
    }
}

#[test]
fn merge_tree_drops_depth3_mid_clone_insert_when_purge_strips_root_and_ancestor() {
    let t: TenantId = Arc::from("T");

    for four_levels in [false, true] {
        let local = Arc::new(Tree::new());
        let remote = Arc::new(Tree::new());
        for text in ["01234", "0123", "012", "01", "0", "ab", "a"] {
            remote.insert_text(text, "R");
        }

        let r_0 = Arc::clone(remote.root.children.get(&'0').unwrap().value());
        let r_1 = Arc::clone(r_0.children.get(&'1').unwrap().value());
        let r_2 = Arc::clone(r_1.children.get(&'2').unwrap().value());
        let r_3 = Arc::clone(r_2.children.get(&'3').unwrap().value());
        let r_4 = Arc::clone(r_3.children.get(&'4').unwrap().value());
        let r_a = Arc::clone(remote.root.children.get(&'a').unwrap().value());
        let r_b = Arc::clone(r_a.children.get(&'b').unwrap().value());

        let (tx, rx) = mpsc::channel();
        let hold_2 = r_2.text.write();
        let hold_4 = r_4.text.write();
        let handle = {
            let (local, remote) = (Arc::clone(&local), Arc::clone(&remote));
            thread::spawn(move || {
                local.merge_tree(&remote);
                let _ = tx.send(());
            })
        };

        if !wait_until(|| r_1.children.try_get_mut(&'2').is_locked()) {
            drop(hold_2);
            drop(hold_4);
            panic!("clone never parked on gate `2`");
        }
        remote.insert_text("abc", "T");
        let r_c = Arc::clone(r_b.children.get(&'c').unwrap().value());
        let leaf = if four_levels {
            remote.insert_text("abcd", "T");
            Arc::clone(r_c.children.get(&'d').unwrap().value())
        } else {
            Arc::clone(&r_c)
        };
        drop(hold_2);

        if !wait_until(|| r_3.children.try_get_mut(&'4').is_locked()) {
            drop(hold_4);
            panic!("clone never parked on gate `4`");
        }
        let (purge_tx, purge_rx) = mpsc::channel();
        let hold_leaf = leaf.tenant_last_access_time.read_lock();
        assert!(hold_leaf.get("T").is_some(), "leaf must hold T");
        let purge_handle = {
            let (remote, t) = (Arc::clone(&remote), Arc::clone(&t));
            thread::spawn(move || {
                remote.remove_tenant_all(&t);
                let _ = purge_tx.send(());
            })
        };
        if !wait_until(|| {
            !remote.root.tenant_last_access_time.contains_key("T")
                && !r_a.tenant_last_access_time.contains_key("T")
                && !r_b.tenant_last_access_time.contains_key("T")
                && (!four_levels || !r_c.tenant_last_access_time.contains_key("T"))
                && leaf.text.try_write().is_none()
        }) {
            drop(hold_4);
            drop(hold_leaf);
            panic!("remove_tenant_all never stripped root and ancestors before pausing on leaf");
        }
        assert!(hold_leaf.get("T").is_some());
        drop(hold_4);
        if !wait_until(|| {
            !r_3.children.try_get_mut(&'4').is_locked()
                && remote.quiesce.quiesce_waiters.load(Ordering::Acquire) > 0
        }) {
            drop(hold_leaf);
            panic!("clone never waited on active purge");
        }
        drop(hold_leaf);

        purge_rx
            .recv_timeout(Duration::from_secs(10))
            .expect("remove_tenant_all timed out");
        rx.recv_timeout(Duration::from_secs(10))
            .expect("merge timed out");
        purge_handle.join().expect("remove_tenant_all panicked");
        handle.join().expect("merge panicked");

        let query = if four_levels { "abcd" } else { "abc" };
        let l_a = Arc::clone(local.root.children.get(&'a').unwrap().value());
        let l_b = Arc::clone(l_a.children.get(&'b').unwrap().value());
        assert!(!local.root.tenant_last_access_time.contains_key("T"));
        assert!(!l_a.tenant_last_access_time.contains_key("T"));
        assert!(!l_b.tenant_last_access_time.contains_key("T"));
        assert!(l_b.children.get(&'c').is_none());
        assert_eq!(local.prefix_match_tenant(query, "T"), "");
        assert_eq!(local.tenant_char_size(&t), 0);
        assert_eq!(
            local.get_tenant_char_count(),
            local.get_used_size_per_tenant()
        );
    }
}

#[test]
fn merge_tree_mid_clone_purge_and_sibling_reinsert_does_not_leak_purged_sibling() {
    let t: TenantId = Arc::from("T");
    let local = Arc::new(Tree::new());
    let remote = Arc::new(Tree::new());
    for text in ["ab", "a"] {
        remote.insert_text(text, "R");
    }
    remote.insert_text("ab", "T");
    remote.insert_text("ac", "T");
    remote.evict_by_tenant(&t, 2 * (1 + NODE_WEIGHT));
    for text in ["qwu", "qw", "q"] {
        remote.insert_text(text, "G");
    }

    let r_a = Arc::clone(remote.root.children.get(&'a').unwrap().value());
    let r_b = Arc::clone(r_a.children.get(&'b').unwrap().value());
    let r_c = Arc::clone(r_a.children.get(&'c').unwrap().value());
    assert!(!r_a.tenant_last_access_time.contains_key("T"));
    assert!(r_b.tenant_last_access_time.contains_key("T"));
    assert!(r_c.tenant_last_access_time.contains_key("T"));

    let r_q = Arc::clone(remote.root.children.get(&'q').unwrap().value());
    let r_w = Arc::clone(r_q.children.get(&'w').unwrap().value());
    let r_u = Arc::clone(r_w.children.get(&'u').unwrap().value());

    let (tx, rx) = mpsc::channel();
    let hold_u = r_u.text.write();
    let handle = {
        let (local, remote) = (Arc::clone(&local), Arc::clone(&remote));
        thread::spawn(move || {
            local.merge_tree(&remote);
            let _ = tx.send(());
        })
    };

    if !wait_until(|| r_w.children.try_get_mut(&'u').is_locked()) {
        drop(hold_u);
        panic!("clone never parked on gate `u`");
    }
    remote.remove_tenant_all(&t);
    remote.insert_text("ab", "T");
    drop(hold_u);

    rx.recv_timeout(Duration::from_secs(10))
        .expect("merge timed out");
    handle.join().expect("merge panicked");

    let l_a = Arc::clone(local.root.children.get(&'a').unwrap().value());
    assert_eq!(local.prefix_match_tenant("ab", "T"), "ab");
    assert_eq!(local.prefix_match_tenant("ac", "T"), "a");
    assert!(l_a.children.get(&'c').is_none());
    assert_eq!(local.tenant_char_size(&t), 2 + 2 * NODE_WEIGHT);
    assert_eq!(local.tenant_char_size(&t), remote.tenant_char_size(&t));
    assert_eq!(
        local.get_tenant_char_count(),
        local.get_used_size_per_tenant()
    );
}

#[test]
fn merge_tree_mid_clone_temporary_parent_reattach_preserves_child_tenant() {
    let t: TenantId = Arc::from("T");
    let local = Arc::new(Tree::new());
    local.insert_text("a", "T");

    let remote = Arc::new(Tree::new());
    for text in ["0z", "0", "a", "qv", "q"] {
        remote.insert_text(text, "R");
    }
    remote.insert_text("ab", "T");
    remote.evict_by_tenant(&t, 1 + NODE_WEIGHT);

    let r_0 = Arc::clone(remote.root.children.get(&'0').unwrap().value());
    let r_z = Arc::clone(r_0.children.get(&'z').unwrap().value());
    let r_a = Arc::clone(remote.root.children.get(&'a').unwrap().value());
    let r_b = Arc::clone(r_a.children.get(&'b').unwrap().value());
    let r_q = Arc::clone(remote.root.children.get(&'q').unwrap().value());
    let r_v = Arc::clone(r_q.children.get(&'v').unwrap().value());
    assert!(!r_a.tenant_last_access_time.contains_key("T"));
    assert!(r_b.tenant_last_access_time.contains_key("T"));

    let (tx, rx) = mpsc::channel();
    let hold_z = r_z.text.write();
    let hold_v = r_v.text.write();
    let handle = {
        let (local, remote) = (Arc::clone(&local), Arc::clone(&remote));
        thread::spawn(move || {
            local.merge_tree(&remote);
            let _ = tx.send(());
        })
    };

    if !wait_until(|| r_0.children.try_get_mut(&'z').is_locked()) {
        drop(hold_z);
        drop(hold_v);
        panic!("clone never parked on gate `z`");
    }
    remote.insert_text("ax", "T");
    let r_x = Arc::clone(r_a.children.get(&'x').unwrap().value());
    assert!(r_a.tenant_last_access_time.contains_key("T"));
    assert!(r_b.tenant_last_access_time.contains_key("T"));
    assert!(r_x.tenant_last_access_time.contains_key("T"));
    drop(hold_z);

    if !wait_until(|| r_q.children.try_get_mut(&'v').is_locked()) {
        drop(hold_v);
        panic!("clone never parked on gate `v`");
    }
    remote.evict_by_tenant(&t, 2 * (1 + NODE_WEIGHT));
    assert!(!r_a.tenant_last_access_time.contains_key("T"));
    assert!(r_b.tenant_last_access_time.contains_key("T"));
    assert!(r_x.tenant_last_access_time.contains_key("T"));
    drop(hold_v);

    rx.recv_timeout(Duration::from_secs(10))
        .expect("merge timed out");
    handle.join().expect("merge panicked");

    assert_eq!(local.prefix_match_tenant("ab", "T"), "ab");
    assert_eq!(local.prefix_match_tenant("ax", "T"), "ax");
    assert_eq!(
        local.get_tenant_char_count(),
        local.get_used_size_per_tenant()
    );
}

#[test]
fn merge_tree_waits_for_in_flight_remove_tenant_all_without_orphans() {
    let t: TenantId = Arc::from("T");
    let local = Arc::new(Tree::new());
    let remote = Arc::new(Tree::new());
    remote.insert_text("a", "R");
    remote.insert_text("ab", "T");

    let r_a = Arc::clone(remote.root.children.get(&'a').unwrap().value());
    let r_b = Arc::clone(r_a.children.get(&'b').unwrap().value());

    let (purge_tx, purge_rx) = mpsc::channel();
    let (merge_tx, merge_rx) = mpsc::channel();
    let hold_b = r_b.tenant_last_access_time.read_lock();
    assert!(hold_b.get("T").is_some(), "b must hold T");
    let purge_handle = {
        let (remote, t) = (Arc::clone(&remote), Arc::clone(&t));
        thread::spawn(move || {
            remote.remove_tenant_all(&t);
            let _ = purge_tx.send(());
        })
    };

    if !wait_until(|| {
        !remote.root.tenant_last_access_time.contains_key("T")
            && !r_a.tenant_last_access_time.contains_key("T")
            && r_b.text.try_write().is_none()
    }) {
        drop(hold_b);
        panic!("remove_tenant_all never stripped root and `a` before pausing on `b`");
    }
    assert!(hold_b.get("T").is_some());

    let merge_handle = {
        let (local, remote) = (Arc::clone(&local), Arc::clone(&remote));
        thread::spawn(move || {
            local.merge_tree(&remote);
            let _ = merge_tx.send(());
        })
    };

    // Wait until the cloner has escalated to quiesce fallback while the purge is paused.
    if !wait_until(|| remote.quiesce.quiesce_waiters.load(Ordering::Acquire) > 0) {
        drop(hold_b);
        panic!("merge_tree never waited on paused remove_tenant_all");
    }
    drop(hold_b);

    purge_rx
        .recv_timeout(Duration::from_secs(10))
        .expect("remove_tenant_all timed out");
    merge_rx
        .recv_timeout(Duration::from_secs(10))
        .expect("merge_tree timed out");
    purge_handle.join().expect("remove_tenant_all panicked");
    merge_handle.join().expect("merge_tree panicked");

    let l_a = Arc::clone(local.root.children.get(&'a').unwrap().value());
    assert!(!local.root.tenant_last_access_time.contains_key("T"));
    assert!(!l_a.tenant_last_access_time.contains_key("T"));
    assert!(l_a.children.get(&'b').is_none());
    assert_eq!(local.prefix_match_tenant("ab", "T"), "");
    assert_eq!(local.tenant_char_size(&t), 0);
    assert_eq!(remote.quiesce.quiesce_waiters.load(Ordering::Acquire), 0);
    assert_eq!(
        local.get_tenant_char_count(),
        local.get_used_size_per_tenant()
    );
}

#[test]
fn merge_tree_completes_under_continuous_remote_writers_via_quiesce() {
    let remote = Arc::new(Tree::new());
    for i in 0..64usize {
        remote.insert_text(&format!("seed/{i:02}/alpha/beta"), "seed");
    }

    let stop = Arc::new(AtomicBool::new(false));
    let (writer_done_tx, writer_done_rx) = mpsc::channel();
    let mut writers = Vec::new();
    for worker in 0..4usize {
        let remote = Arc::clone(&remote);
        let stop = Arc::clone(&stop);
        let writer_done_tx = writer_done_tx.clone();
        writers.push(thread::spawn(move || {
            let tenant = format!("w{worker}");
            let tenant_id: TenantId = Arc::from(tenant.as_str());
            let mut step = 0usize;
            while !stop.load(Ordering::Acquire) {
                let key = format!("k{worker}/{:02}/msg/{}", step % 32, step % 7);
                if step.is_multiple_of(2) {
                    remote.insert_text(&key, &tenant);
                } else {
                    let _ = remote.match_and_insert(&key, &tenant);
                }
                if step % 16 == 15 {
                    remote.evict_by_tenant(&tenant_id, 4 * NODE_WEIGHT);
                }
                if step % 64 == 63 {
                    remote.remove_tenant_all(&tenant_id);
                }
                step = step.wrapping_add(1);
            }
            let _ = writer_done_tx.send(worker);
        }));
    }
    drop(writer_done_tx);

    assert!(
        wait_until(|| remote.quiesce.mutations_started.load(Ordering::Acquire) >= 128),
        "writers never reached active contention"
    );

    let local = Arc::new(Tree::new());
    let (done_tx, done_rx) = mpsc::channel();
    let merge_handle = {
        let (local, remote) = (Arc::clone(&local), Arc::clone(&remote));
        thread::spawn(move || {
            for _ in 0..8 {
                local.merge_tree(&remote);
            }
            let _ = done_tx.send(());
        })
    };

    let merged = done_rx.recv_timeout(Duration::from_secs(10));
    merged.expect("merge_tree starved under continuous writers");
    stop.store(true, Ordering::Release);
    for _ in 0..writers.len() {
        writer_done_rx
            .recv_timeout(Duration::from_secs(10))
            .expect("writer stalled after merge_tree completed");
    }
    for handle in writers {
        handle.join().expect("writer thread panicked");
    }
    merge_handle.join().expect("merge_tree thread panicked");

    assert_eq!(remote.quiesce.quiesce_waiters.load(Ordering::Acquire), 0);
    remote.insert_text("post_quiesce_probe", "post");
    assert_eq!(
        remote.prefix_match_tenant("post_quiesce_probe", "post"),
        "post_quiesce_probe"
    );
    assert_tenant_counts_match(&local);
    assert_tenant_counts_match(&remote);

    let mut stack = vec![Arc::clone(&local.root)];
    while let Some(node) = stack.pop() {
        if let Some(ref last) = *node.last_tenant.read() {
            assert!(
                node.tenant_last_access_time.contains_key(last),
                "stale last_tenant `{last}` on merged node"
            );
        }
        for child in &node.children {
            stack.push(Arc::clone(child.value()));
        }
    }
}

#[test]
fn merge_tree_self_merge_is_immediate_noop() {
    let tree = Tree::new();
    tree.insert_text("ab", "t1");
    tree.insert_text("ac", "t2");

    let started_before = tree.quiesce.mutations_started.load(Ordering::Relaxed);
    let merge_epoch_before = tree.merge_epoch.load(Ordering::Relaxed);
    let snap_before = tree.snapshot();
    let counts_before = tree.get_tenant_char_count();

    tree.merge_tree(&tree);

    assert_eq!(
        tree.quiesce.mutations_started.load(Ordering::Relaxed),
        started_before
    );
    assert_eq!(tree.merge_epoch.load(Ordering::Relaxed), merge_epoch_before);
    assert_eq!(tree.snapshot(), snap_before);
    assert_eq!(tree.get_tenant_char_count(), counts_before);
}

#[test]
fn merge_tree_concurrent_lookup_after_eviction_does_not_recreate_membership() {
    let t: TenantId = Arc::from("T");

    {
        let remote = Tree::new();
        remote.insert_text("a", "T");
        remote.insert_text("ab", "T");
        let r_a = Arc::clone(remote.root.children.get(&'a').unwrap().value());
        let r_b = Arc::clone(r_a.children.get(&'b').unwrap().value());

        let (resolved, slow) = remote.resolve_lookup(&r_b, 2);
        assert_eq!(resolved.as_ref(), "T");
        let ts_before = r_b.tenant_last_access_time.get("T").unwrap();
        let mut updated = false;
        for _ in 0..1_024 {
            let mut named = TenantKey::clone(&resolved);
            let holders = r_b.tenants_of_hit(&mut named);
            let _ = remote.finish_lookup_matched(&r_b, (named, holders, slow), 2, 2, false);
            if r_b.tenant_last_access_time.get("T").unwrap() > ts_before {
                updated = true;
                break;
            }
        }
        assert!(updated, "live finish_lookup_matched must advance timestamp");

        remote.evict_by_tenant(&t, 0);
        assert!(!r_a.tenant_last_access_time.contains_key("T"));
        assert!(!r_b.tenant_last_access_time.contains_key("T"));

        for _ in 0..256 {
            let _ = remote.finish_lookup_matched(
                &r_b,
                (TenantKey::clone(&resolved), Vec::new(), slow),
                2,
                2,
                false,
            );
        }
        assert!(!r_a.tenant_last_access_time.contains_key("T"));
        assert!(
            !r_b.tenant_last_access_time.contains_key("T"),
            "finish_match must not recreate evicted membership on `b`"
        );

        let local = Tree::new();
        local.merge_tree(&remote);
        let l_a = Arc::clone(local.root.children.get(&'a').unwrap().value());
        let l_b = Arc::clone(l_a.children.get(&'b').unwrap().value());
        assert!(!l_a.tenant_last_access_time.contains_key("T"));
        assert!(!l_b.tenant_last_access_time.contains_key("T"));
        assert_eq!(local.tenant_char_size(&t), 0);
        assert_eq!(local.prefix_match_tenant("ab", "T"), "");
        assert_tenant_counts_match(&remote);
        assert_tenant_counts_match(&local);
    }

    {
        let remote = Arc::new(Tree::new());
        remote.insert_text("a", "T");
        remote.insert_text("ab", "T");
        let r_a = Arc::clone(remote.root.children.get(&'a').unwrap().value());
        let r_b = Arc::clone(r_a.children.get(&'b').unwrap().value());

        let ts_before = r_b.tenant_last_access_time.get("T").unwrap();
        assert_eq!(remote.prefix_match_tenant("ab", "T"), "ab");
        assert!(r_b.tenant_last_access_time.get("T").unwrap() > ts_before);

        {
            let remote = Arc::clone(&remote);
            let t = Arc::clone(&t);
            BEFORE_LOOKUP_TOUCH_HOOK.with(|cell| {
                *cell.borrow_mut() = Some(Box::new(move || remote.evict_by_tenant(&t, 0)));
            });
        }
        assert_eq!(remote.prefix_match_tenant("ab", "T"), "ab");
        assert!(!r_a.tenant_last_access_time.contains_key("T"));
        assert!(
            !r_b.tenant_last_access_time.contains_key("T"),
            "prefix_match_tenant must not recreate evicted membership on `b`"
        );

        let local = Tree::new();
        local.merge_tree(&remote);
        let l_a = Arc::clone(local.root.children.get(&'a').unwrap().value());
        let l_b = Arc::clone(l_a.children.get(&'b').unwrap().value());
        assert!(!l_a.tenant_last_access_time.contains_key("T"));
        assert!(!l_b.tenant_last_access_time.contains_key("T"));
        assert_eq!(local.tenant_char_size(&t), 0);
        assert_tenant_counts_match(&remote);
        assert_tenant_counts_match(&local);
    }

    {
        let remote = Arc::new(Tree::new());
        remote.insert_text("a", "R");
        remote.insert_text("ab", "R");
        remote.insert_text("a", "T");
        remote.insert_text("ab", "T");
        let r_a = Arc::clone(remote.root.children.get(&'a').unwrap().value());
        let r_b = Arc::clone(r_a.children.get(&'b').unwrap().value());

        {
            let remote = Arc::clone(&remote);
            let t = Arc::clone(&t);
            BEFORE_LOOKUP_TOUCH_HOOK.with(|cell| {
                *cell.borrow_mut() = Some(Box::new(move || remote.remove_tenant_all(&t)));
            });
        }
        assert_eq!(remote.prefix_match_tenant("ab", "T"), "ab");
        assert!(!remote.root.tenant_last_access_time.contains_key("T"));
        assert!(!r_a.tenant_last_access_time.contains_key("T"));
        assert!(
            !r_b.tenant_last_access_time.contains_key("T"),
            "prefix_match_tenant must not recreate purged membership on `b`"
        );

        let local = Tree::new();
        local.merge_tree(&remote);
        let l_a = Arc::clone(local.root.children.get(&'a').unwrap().value());
        let l_b = Arc::clone(l_a.children.get(&'b').unwrap().value());
        assert!(!l_a.tenant_last_access_time.contains_key("T"));
        assert!(!l_b.tenant_last_access_time.contains_key("T"));
        assert_eq!(local.tenant_char_size(&t), 0);
        assert_tenant_counts_match(&remote);
        assert_tenant_counts_match(&local);
    }

    for _ in 0..64 {
        let remote = Arc::new(Tree::new());
        remote.insert_text("a", "R");
        remote.insert_text("ab", "R");
        remote.insert_text("a", "T");
        remote.insert_text("ab", "T");
        let r_a = Arc::clone(remote.root.children.get(&'a').unwrap().value());
        let r_b = Arc::clone(r_a.children.get(&'b').unwrap().value());

        let start = Arc::new(Barrier::new(2));
        let stop = Arc::new(AtomicBool::new(false));
        let reader = {
            let (remote, start, stop) =
                (Arc::clone(&remote), Arc::clone(&start), Arc::clone(&stop));
            thread::spawn(move || {
                start.wait();
                while !stop.load(Ordering::Acquire) {
                    let _ = remote.prefix_match_tenant("ab", "T");
                    let _ = remote.match_prefix_with_counts("ab");
                }
            })
        };

        start.wait();
        remote.evict_by_tenant(&t, 0);
        stop.store(true, Ordering::Release);
        reader.join().expect("reader thread panicked");

        assert!(!r_a.tenant_last_access_time.contains_key("T"));
        assert!(
            !r_b.tenant_last_access_time.contains_key("T"),
            "concurrent lookup must not recreate evicted membership on `b`"
        );
        let local = Tree::new();
        local.merge_tree(&remote);
        let l_a = Arc::clone(local.root.children.get(&'a').unwrap().value());
        let l_b = Arc::clone(l_a.children.get(&'b').unwrap().value());
        assert!(!l_a.tenant_last_access_time.contains_key("T"));
        assert!(!l_b.tenant_last_access_time.contains_key("T"));
        assert_eq!(local.tenant_char_size(&t), 0);
        assert_tenant_counts_match(&remote);
        assert_tenant_counts_match(&local);
    }
}

struct SetFlagOnDrop(Arc<AtomicBool>);

impl Drop for SetFlagOnDrop {
    fn drop(&mut self) {
        self.0.store(true, Ordering::Release);
    }
}

struct ClearEvictHookOnDrop;

impl Drop for ClearEvictHookOnDrop {
    fn drop(&mut self) {
        AFTER_EVICT_LEAF_CHECK_HOOK.with(|cell| {
            *cell.borrow_mut() = None;
        });
        BEFORE_EVICT_PARENT_READ_HOOK.with(|cell| {
            *cell.borrow_mut() = None;
        });
    }
}

struct ClearSplitHooksOnDrop;

impl Drop for ClearSplitHooksOnDrop {
    fn drop(&mut self) {
        BEFORE_SPLIT_PARENT_LINK_HOOK.with(|cell| {
            *cell.borrow_mut() = None;
        });
        AFTER_SPLIT_ATTACH_HOOK.with(|cell| {
            *cell.borrow_mut() = None;
        });
    }
}

type SplitNodeHook = Box<dyn FnOnce(&NodeRef)>;
type MutHook = Box<dyn FnMut()>;
type Hook<T = TestHook> = RefCell<Option<T>>;

thread_local! {
    static AFTER_END_STAMP_HOOK: Hook = const { Hook::new(None) };
    static AFTER_TOUCH_DRAW_HOOK: Hook = const { Hook::new(None) };
    static BEFORE_END_ATTACH_HOOK: Hook = const { Hook::new(None) };
    static BEFORE_SPLIT_PARENT_LINK_HOOK: Hook<SplitNodeHook> = const { Hook::new(None) };
    static AFTER_SPLIT_ATTACH_HOOK: Hook = const { Hook::new(None) };
    static AFTER_END_KEPT_HOOK: Hook = const { Hook::new(None) };
    static AFTER_MERGE_ATTACH_HOOK: Hook = const { Hook::new(None) };
    static BEFORE_EXTEND_PUBLISH_HOOK: Hook = const { Hook::new(None) };
    static ON_EXTEND_CONTEND_HOOK: Hook = const { Hook::new(None) };
    static AFTER_EVICT_LEAF_CHECK_HOOK: Hook = const { Hook::new(None) };
    static BEFORE_EVICT_PARENT_READ_HOOK: Hook<MutHook> = const { Hook::new(None) };
    static BEFORE_CLONE_START_HOOK: Hook = const { Hook::new(None) };
    static BEFORE_CLONE_CHILD_HOOK: Hook = const { Hook::new(None) };
    static AFTER_CLONE_GRAFT_HOOK: Hook<MutHook> = const { Hook::new(None) };
    static CLONE_PARENT_PROBES: Cell<usize> = const { Cell::new(0) };
}

fn fire_hook(when: bool, cell: &'static LocalKey<Hook>) {
    if let Some(hook) = when.then(|| cell.with(|c| c.borrow_mut().take())).flatten() {
        hook();
    }
}

fn fire_mut_hook(when: bool, cell: &'static LocalKey<Hook<MutHook>>) {
    if !when {
        return;
    }
    if let Some(mut hook) = cell.with(|c| c.borrow_mut().take()) {
        hook();
        cell.with(|c| *c.borrow_mut() = Some(hook));
    }
}

pub(super) fn on_extend_lock(state: &AtomicU32) {
    fire_hook(
        state.load(Ordering::Acquire) & LEAF_EVICTING != 0,
        &ON_EXTEND_CONTEND_HOOK,
    );
}

pub(super) fn on_extend_publish(when: bool) {
    fire_hook(when, &BEFORE_EXTEND_PUBLISH_HOOK);
}

pub(super) fn on_split_link(node: &NodeRef) {
    if let Some(hook) = BEFORE_SPLIT_PARENT_LINK_HOOK.with(|c| c.borrow_mut().take()) {
        hook(node);
    }
}

pub(super) fn on_split_attach() {
    fire_hook(true, &AFTER_SPLIT_ATTACH_HOOK);
}

pub(super) fn on_end_kept() {
    fire_hook(true, &AFTER_END_KEPT_HOOK);
}

pub(super) fn on_insert_end() {
    fire_hook(true, &AFTER_END_STAMP_HOOK);
}

pub(super) fn on_touch_drawn() {
    fire_hook(true, &AFTER_TOUCH_DRAW_HOOK);
}

pub(super) fn on_end_attach() {
    fire_hook(true, &BEFORE_END_ATTACH_HOOK);
}

pub(super) fn on_evict_leaf() {
    fire_hook(true, &AFTER_EVICT_LEAF_CHECK_HOOK);
}

pub(super) fn on_evict_parent() {
    fire_mut_hook(true, &BEFORE_EVICT_PARENT_READ_HOOK);
}

pub(super) fn on_merge_attach(when: bool) {
    fire_hook(when, &AFTER_MERGE_ATTACH_HOOK);
}

pub(super) fn on_clone_start(when: bool) {
    fire_hook(when, &BEFORE_CLONE_START_HOOK);
}

pub(super) fn on_clone_child(when: bool) {
    fire_hook(when, &BEFORE_CLONE_CHILD_HOOK);
}

pub(super) fn on_clone_done(when: bool) {
    fire_mut_hook(when, &AFTER_CLONE_GRAFT_HOOK);
}

pub(super) fn on_clone_probe() {
    CLONE_PARENT_PROBES.set(CLONE_PARENT_PROBES.get() + 1);
}

struct ClearExtendHookOnDrop;

impl Drop for ClearExtendHookOnDrop {
    fn drop(&mut self) {
        BEFORE_EXTEND_PUBLISH_HOOK.with(|cell| {
            *cell.borrow_mut() = None;
        });
        ON_EXTEND_CONTEND_HOOK.with(|cell| {
            *cell.borrow_mut() = None;
        });
        BEFORE_CLONE_START_HOOK.with(|cell| {
            *cell.borrow_mut() = None;
        });
        BEFORE_CLONE_CHILD_HOOK.with(|cell| {
            *cell.borrow_mut() = None;
        });
        AFTER_CLONE_GRAFT_HOOK.with(|cell| {
            *cell.borrow_mut() = None;
        });
    }
}

#[test]
fn split_prefix_credit_before_parent_exposure_prevents_phantom_chars() {
    let tree = Arc::new(Tree::new());
    let t1: TenantId = Arc::from("t1");
    tree.insert_text("abcdef", "t1");

    let stripped_first = Arc::new(AtomicBool::new(false));
    let checked_before_parent_link = Arc::new(AtomicBool::new(false));
    let allow_parent_read = Arc::new(AtomicBool::new(false));
    let stripped_second = Arc::new(AtomicBool::new(false));
    let inserter_done = Arc::new(AtomicBool::new(false));
    let evictor_done = Arc::new(AtomicBool::new(false));

    thread::scope(|scope| {
        let _allow_guard = SetFlagOnDrop(Arc::clone(&allow_parent_read));
        let _second_guard = SetFlagOnDrop(Arc::clone(&stripped_second));
        let evictor = {
            let stripped_first = Arc::clone(&stripped_first);
            let allow_parent_read = Arc::clone(&allow_parent_read);
            let stripped_second = Arc::clone(&stripped_second);
            let inserter_done = Arc::clone(&inserter_done);
            let evictor_done = Arc::clone(&evictor_done);
            let tree = &tree;
            scope.spawn(move || {
                let _done_guard = SetFlagOnDrop(evictor_done);
                let _clear_hook = ClearEvictHookOnDrop;
                let mut calls = 0usize;
                BEFORE_EVICT_PARENT_READ_HOOK.with(|cell| {
                    *cell.borrow_mut() = Some(Box::new(move || {
                        calls += 1;
                        if calls == 1 {
                            stripped_first.store(true, Ordering::Release);
                            assert!(
                                wait_until(|| {
                                    allow_parent_read.load(Ordering::Acquire)
                                        || inserter_done.load(Ordering::Acquire)
                                }),
                                "timed out waiting for inserter to release evictor"
                            );
                            assert!(
                                allow_parent_read.load(Ordering::Acquire),
                                "inserter exited without hitting AFTER_SPLIT_ATTACH_HOOK"
                            );
                        } else if calls == 2 {
                            stripped_second.store(true, Ordering::Release);
                        }
                    }));
                });
                tree.evict_tenant_by_size(0);
            })
        };

        assert!(
            wait_until(|| stripped_first.load(Ordering::Acquire)),
            "evictor never stripped t1 from matched_node"
        );
        // The pass did not list it, so it stays over its budget and goes on to the split prefix.
        tree.insert_text("keep", "t2");
        let start = Tree::next_stamp();

        let inserter = {
            let checked_before_parent_link = Arc::clone(&checked_before_parent_link);
            let allow_parent_read = Arc::clone(&allow_parent_read);
            let stripped_second = Arc::clone(&stripped_second);
            let inserter_done = Arc::clone(&inserter_done);
            let evictor_done = Arc::clone(&evictor_done);
            let tree_for_hook = Arc::clone(&tree);
            let t1_for_hook = Arc::clone(&t1);
            let tree = &tree;
            scope.spawn(move || {
                let _done_guard = SetFlagOnDrop(inserter_done);
                let _clear_hooks = ClearSplitHooksOnDrop;
                BEFORE_SPLIT_PARENT_LINK_HOOK.with(|cell| {
                    *cell.borrow_mut() = Some(Box::new(move |new_node| {
                        checked_before_parent_link.store(true, Ordering::Release);
                        assert!(
                            new_node.tenant_last_access_time.get(&t1_for_hook) >= Some(start),
                            "split prefix must stamp t1 before matched_node.parent exposes it"
                        );
                        assert_eq!(
                            tree_for_hook.tenant_char_size(&t1_for_hook),
                            3 + NODE_WEIGHT,
                            "split prefix must credit t1 before matched_node.parent exposes it"
                        );
                    }));
                });
                AFTER_SPLIT_ATTACH_HOOK.with(|cell| {
                    *cell.borrow_mut() = Some(Box::new(move || {
                        allow_parent_read.store(true, Ordering::Release);
                        assert!(
                            wait_until(|| {
                                stripped_second.load(Ordering::Acquire)
                                    || evictor_done.load(Ordering::Acquire)
                            }),
                            "timed out waiting for evictor's second pass"
                        );
                        assert!(
                            stripped_second.load(Ordering::Acquire),
                            "evictor never completed second eviction pass"
                        );
                    }));
                });
                tree.insert_text("abc", "t1");
            })
        };

        inserter.join().expect("inserter panicked");
        evictor.join().expect("evictor panicked");
    });

    assert!(
        checked_before_parent_link.load(Ordering::Acquire),
        "BEFORE_SPLIT_PARENT_LINK_HOOK must fire before parent-link exposure"
    );
    assert_tenant_counts_match(&tree);
    assert_eq!(
        reachable_chars(&tree, "t1"),
        0,
        "evictor must strip t1 from the split prefix inside the window"
    );
    assert_eq!(tree.tenant_char_size(&t1), 0);
    assert_eq!(tree.prefix_match_tenant("abc", "t1"), "");
    tree.remove_tenant_all(&t1);
    assert_eq!(
        tree.tenant_char_size(&t1),
        0,
        "t1 retained phantom char counts after remove_tenant_all"
    );
    assert_eq!(reachable_chars(&tree, "t1"), 0);
    assert_tenant_counts_match(&tree);
}

#[test]
fn merge_remote_tenants_credits_before_attach_preventing_phantom_chars() {
    let remote = Tree::from_snapshot(&TreeSnapshot {
        nodes: vec![
            SnapshotNode {
                edge: String::new(),
                tenants: vec![("t1".to_string(), 0)],
                child_count: 1,
            },
            SnapshotNode {
                edge: "ab".to_string(),
                tenants: vec![("t1".to_string(), 0)],
                child_count: 0,
            },
        ],
    });
    let local = Tree::from_snapshot(&TreeSnapshot {
        nodes: vec![
            SnapshotNode {
                edge: String::new(),
                tenants: vec![
                    ("t1".to_string(), 1),
                    ("t2".to_string(), 10),
                    ("t3".to_string(), 20),
                ],
                child_count: 3,
            },
            SnapshotNode {
                edge: "ab".to_string(),
                tenants: vec![("t2".to_string(), 14)],
                child_count: 1,
            },
            SnapshotNode {
                edge: "cd".to_string(),
                tenants: vec![("t1".to_string(), 1), ("t2".to_string(), 13)],
                child_count: 0,
            },
            SnapshotNode {
                edge: "old".to_string(),
                tenants: vec![("t2".to_string(), 11), ("t3".to_string(), 21)],
                child_count: 0,
            },
            SnapshotNode {
                edge: "keep".to_string(),
                tenants: vec![("t2".to_string(), 12), ("t3".to_string(), 22)],
                child_count: 0,
            },
        ],
    });
    let t1: TenantId = Arc::from("t1");

    let stripped_first = Arc::new(AtomicBool::new(false));
    let allow_parent_read = Arc::new(AtomicBool::new(false));
    let stripped_second = Arc::new(AtomicBool::new(false));
    let merger_done = Arc::new(AtomicBool::new(false));
    let evictor_done = Arc::new(AtomicBool::new(false));

    thread::scope(|scope| {
        let _allow_guard = SetFlagOnDrop(Arc::clone(&allow_parent_read));
        let _second_guard = SetFlagOnDrop(Arc::clone(&stripped_second));
        let evictor = {
            let stripped_first = Arc::clone(&stripped_first);
            let allow_parent_read = Arc::clone(&allow_parent_read);
            let stripped_second = Arc::clone(&stripped_second);
            let merger_done = Arc::clone(&merger_done);
            let evictor_done = Arc::clone(&evictor_done);
            let local = &local;
            scope.spawn(move || {
                let _done_guard = SetFlagOnDrop(evictor_done);
                let _clear_hook = ClearEvictHookOnDrop;
                let mut calls = 0usize;
                BEFORE_EVICT_PARENT_READ_HOOK.with(|cell| {
                    *cell.borrow_mut() = Some(Box::new(move || {
                        calls += 1;
                        if calls == 1 {
                            stripped_first.store(true, Ordering::Release);
                            assert!(
                                wait_until(|| {
                                    allow_parent_read.load(Ordering::Acquire)
                                        || merger_done.load(Ordering::Acquire)
                                }),
                                "timed out waiting for merger to release evictor"
                            );
                            assert!(
                                allow_parent_read.load(Ordering::Acquire),
                                "merger exited without hitting AFTER_MERGE_ATTACH_HOOK"
                            );
                        } else if calls == 2 {
                            stripped_second.store(true, Ordering::Release);
                        }
                    }));
                });
                local.evict_tenant_by_size(5000);
            })
        };

        assert!(
            wait_until(|| stripped_first.load(Ordering::Acquire)),
            "evictor never stripped t1 from child"
        );

        let merger = {
            let allow_parent_read = Arc::clone(&allow_parent_read);
            let stripped_second = Arc::clone(&stripped_second);
            let merger_done = Arc::clone(&merger_done);
            let evictor_done = Arc::clone(&evictor_done);
            let local = &local;
            let remote = &remote;
            scope.spawn(move || {
                let _done_guard = SetFlagOnDrop(merger_done);
                AFTER_MERGE_ATTACH_HOOK.with(|cell| {
                    *cell.borrow_mut() = Some(Box::new(move || {
                        allow_parent_read.store(true, Ordering::Release);
                        assert!(
                            wait_until(|| {
                                stripped_second.load(Ordering::Acquire)
                                    || evictor_done.load(Ordering::Acquire)
                            }),
                            "timed out waiting for evictor's second pass"
                        );
                        assert!(
                            stripped_second.load(Ordering::Acquire),
                            "evictor never completed second eviction pass"
                        );
                    }));
                });
                local.merge_tree(remote);
            })
        };

        merger.join().expect("merger panicked");
        evictor.join().expect("evictor panicked");
    });

    assert_tenant_counts_match(&local);
    assert_eq!(
        reachable_chars(&local, "t1"),
        0,
        "evictor must strip merged t1 from `ab` inside the window"
    );
    assert_eq!(local.tenant_char_size(&t1), 0);
    local.remove_tenant_all(&t1);
    assert_eq!(
        local.tenant_char_size(&t1),
        0,
        "t1 retained phantom char counts after remove_tenant_all"
    );
    assert_eq!(reachable_chars(&local, "t1"), 0);
    assert_tenant_counts_match(&local);
}

#[test]
fn a_purge_after_the_end_stamp_of_an_insert_is_not_undone() {
    let t1: TenantId = Arc::from("t1");

    for (path, use_match_and_insert) in [
        (&["hello"][..], false),
        (&["hello"], true),
        (&["h", "hel", "hello"], false),
        (&["h", "hel", "hello"], true),
    ] {
        let tree = Arc::new(Tree::new());
        for text in path {
            tree.insert_text(text, "t1");
            tree.insert_text(text, "t2");
        }

        let tree_for_hook = Arc::clone(&tree);
        let t1_for_hook = Arc::clone(&t1);
        AFTER_END_STAMP_HOOK.with(|cell| {
            *cell.borrow_mut() = Some(Box::new(move || {
                tree_for_hook.remove_tenant_all(&t1_for_hook);
            }));
        });

        tree.keep_ends(8);
        if use_match_and_insert {
            tree.match_and_insert("hello", "t1");
        } else {
            tree.insert_text("hello", "t1");
        }

        assert_eq!(
            reachable_chars(&tree, "t1"),
            0,
            "{path:?}, use_match_and_insert={use_match_and_insert}: evicted tenant must not be reattached without credit"
        );
        assert_eq!(tree.tenant_char_size(&t1), 0);
        assert_tenant_counts_match(&tree);
        // The end is kept behind the stamp: a take leaves it out, as its worker is gone.
        let kept = tree.ends.log.len();
        assert_eq!(kept, usize::from(use_match_and_insert));
        assert_eq!(taken(&tree), (Vec::new(), 0));
    }
}

fn stamp_at(tree: &Tree, path: &str, tenant: &str) -> Option<u64> {
    let (_, holders) = tree.iter_entries().find(|(entry, _)| entry == path)?;
    let (_, stamp) = holders.into_iter().find(|(id, _)| id.as_ref() == tenant)?;
    Some(stamp)
}

#[test]
fn an_eviction_beside_an_insert_keeps_what_the_insert_ends_at() {
    type Insert = fn(&Tree);
    let inserts: [(&str, Insert); 5] = [
        ("insert", |tree| tree.insert_text("prompt", "w2")),
        ("fused", |tree| drop(tree.match_and_insert("prompt", "w2"))),
        ("hashed", |tree| {
            tree.insert_text_with_hash("prompt", "w2", 9);
        }),
        ("fused, hashed", |tree| {
            tree.match_and_insert_with_hash("prompt", Some(9), |_| Some("w2"));
        }),
        ("by hash", |tree| {
            assert!(tree.insert_tenant_by_hash(6, "w2"));
        }),
    ];
    let one_node = &["prompt"][..];
    let inside_an_edge = &["prompt, longer"][..];
    let three_nodes = &["p", "pro", "prompt"][..];
    let (mut lost, mut ran) = (Vec::new(), 0);
    for stored in [one_node, inside_an_edge, three_nodes] {
        for (name, insert) in inserts {
            if name == "by hash" && stored == inside_an_edge {
                continue; // No node carries the hash.
            }
            for (known, by_size) in [(false, false), (true, false), (false, true), (true, true)] {
                let tree = Arc::new(Tree::new());
                let store = |tenant| {
                    for text in stored {
                        tree.insert_text_with_hash(text, tenant, text.len() as u64);
                    }
                };
                if known {
                    store("w2");
                }
                store("w1");
                let cutoff = Tree::next_stamp();
                store("w1");
                let (beside, read) = (Arc::clone(&tree), Rc::new(Cell::new(None)));
                let reader = Rc::clone(&read);
                AFTER_END_STAMP_HOOK.with(|cell| {
                    *cell.borrow_mut() = Some(Box::new(move || {
                        reader.set(stamp_at(&beside, "prompt", "w2"));
                        if by_size {
                            beside.evict_tenant_by_size(beside.total_char_size() - 1);
                        } else {
                            beside.evict_idle(cutoff);
                        }
                    }));
                });
                tree.keep_ends(1);
                insert(&tree);
                assert!(AFTER_END_STAMP_HOOK.with(|cell| cell.borrow().is_none()));
                ran += 1;
                // What a repair would have sent on, and what is left.
                let is_fresh = read.get() >= Some(cutoff);
                let mut ends = 0;
                tree.take_ends(|_, _| ends += 1);
                let is_held = tree.prefix_match_tenant("prompt", "w2") == "prompt"
                    && ends == usize::from(name == "fused");
                if !is_fresh || !is_held {
                    lost.push((name, stored.len(), known, by_size, is_fresh, is_held));
                }
                assert_tenant_counts_match(&tree);
            }
        }
    }
    assert_eq!((lost, ran), (Vec::new(), 56));
}

/// "w1" holds `path`; if `is_known`, "w2" does too, with stamps older than the one returned.
fn tree_and_cutoff(path: &[&str], is_known: bool) -> (Arc<Tree>, u64) {
    let tree = Arc::new(Tree::new());
    let store = |id| path.iter().for_each(|text| tree.insert_text(text, id));
    // The lookup names w1, which made the nodes: a hit in eight stamps whom it names.
    store("w1");
    if is_known {
        store("w2");
    }
    let cutoff = Tree::next_stamp();
    store("w1");
    (tree, cutoff)
}

/// Lets an idle pass that has walked the tree come to the last node of "prompt" at the next touch
/// after the call. A whole pass would wait there for the entry that the insert holds.
fn idle_pass_at_next_touch(tree: &Arc<Tree>, cutoff: u64) -> impl FnOnce() + 'static {
    let (beside, mut nodes) = (Arc::clone(tree), path_nodes(tree, "prompt"));
    let end = nodes.pop().expect("the last node");
    let pass = move || {
        let is_idle = |_: &_, stamp: &u64| *stamp < cutoff;
        let taken = end.tenant_last_access_time.remove_if("w2", is_idle);
        if taken.is_some() {
            let size = end.text.read().char_count() + NODE_WEIGHT;
            beside.sub_tenant_chars(&tenant("w2"), size);
        }
    };
    || AFTER_TOUCH_DRAW_HOOK.with(|cell| *cell.borrow_mut() = Some(Box::new(pass)))
}

#[test]
fn a_fused_insert_finds_and_stamps_its_worker_in_one_step() {
    for path in [&["prompt"][..], &["p", "pro", "prompt"]] {
        let (tree, cutoff) = tree_and_cutoff(path, true);
        let beside = Arc::clone(&tree);
        hit_state_tests::forbid_fallback(|| {
            tree.match_and_insert_with("prompt", |_| {
                AFTER_TOUCH_DRAW_HOOK.with(|cell| {
                    *cell.borrow_mut() = Some(Box::new(move || {
                        assert!(
                            beside.root.children.try_entry('p').is_some(),
                            "fused replay must not hold parent children write lock"
                        );
                        beside.evict_idle(cutoff);
                        assert_eq!(stamp_at(&beside, "prompt", "w2"), None);
                    }));
                });
                Some("w2")
            });
        });
        assert!(AFTER_TOUCH_DRAW_HOOK.with(|cell| cell.borrow().is_none()));
        assert!(stamp_at(&tree, "prompt", "w2") > Some(cutoff), "{path:?}");
        assert_tenant_counts_match(&tree);
    }
}

#[test]
fn attach_end_finds_and_stamps_a_holder_in_one_step() {
    for fused in [false, true] {
        let (tree, cutoff) = tree_and_cutoff(&["pro", "prompt"], !fused);
        let pass = idle_pass_at_next_touch(&tree, cutoff);
        if fused {
            // The walk has found nobody on the last node; a repair comes before `attach_end` looks.
            let beside = Arc::clone(&tree);
            BEFORE_EXTEND_PUBLISH_HOOK.with(|cell| {
                *cell.borrow_mut() = Some(Box::new(move || {
                    let old = Some(cutoff - 1);
                    beside.insert_text_with_hash_unless_named("prompt", "w2", 1, old);
                    assert_eq!(stamp_at(&beside, "prompt", "w2"), old);
                    pass();
                }));
            });
            hit_state_tests::forbid_fallback(|| {
                tree.match_and_insert("prompt", "w2");
            });
        } else {
            pass();
            tree.insert_text("prompt", "w2");
        }
        assert!(AFTER_TOUCH_DRAW_HOOK.with(|cell| cell.borrow().is_none()));
        assert!(stamp_at(&tree, "prompt", "w2") > Some(cutoff), "{fused}");
        assert_tenant_counts_match(&tree);
    }
}

#[test]
fn attach_end_attaches_and_stamps_in_one_step() {
    for path in [&["prompt"][..], &["p", "pro", "prompt"]] {
        for fused in [false, true] {
            let (tree, cutoff) = tree_and_cutoff(path, false);
            let pass = idle_pass_at_next_touch(&tree, cutoff);
            BEFORE_END_ATTACH_HOOK.with(|cell| *cell.borrow_mut() = Some(Box::new(pass)));
            if fused {
                hit_state_tests::forbid_fallback(|| {
                    tree.match_and_insert("prompt", "w2");
                });
            } else {
                tree.insert_text("prompt", "w2");
            }
            assert!(BEFORE_END_ATTACH_HOOK.with(|cell| cell.borrow().is_none()));
            // No touch comes behind the attach, so the pass has not run.
            AFTER_TOUCH_DRAW_HOOK.with(|cell| *cell.borrow_mut() = None);
            assert!(
                stamp_at(&tree, "prompt", "w2") > Some(cutoff),
                "{path:?}, {fused}"
            );
            assert_tenant_counts_match(&tree);
        }
    }
}

#[test]
fn a_fused_insert_renews_what_an_older_insert_of_its_worker_attached_beside_it() {
    type Older = fn(&Tree, u64);
    let older: [(&str, Older); 4] = [
        ("repair", |tree, stamp| {
            tree.insert_text_with_hash_unless_named("prompt", "w2", 1, Some(stamp));
        }),
        ("repair of a longer prompt", |tree, stamp| {
            tree.insert_text_with_hash_unless_named("prompt, longer", "w2", 1, Some(stamp));
        }),
        ("insert of a longer prompt", |tree, _| {
            tree.insert_text("prompt, longer", "w2");
        }),
        ("merge", |tree, stamp| {
            let peer = Tree::new();
            peer.insert_text_with_hash_unless_named("prompt", "w2", 1, Some(stamp));
            tree.merge_tree(&peer);
        }),
    ];
    let mut aged = Vec::new();
    for (name, insert) in older {
        // The hook is at the second node: the last one, or one above it.
        for path in [&["pro", "prompt"][..], &["p", "pro", "prompt"]] {
            let tree = Arc::new(Tree::new());
            for text in path {
                tree.insert_text(text, "w1");
            }
            let cutoff = Tree::next_stamp();
            let beside = Arc::clone(&tree);
            BEFORE_EXTEND_PUBLISH_HOOK.with(|cell| {
                *cell.borrow_mut() = Some(Box::new(move || {
                    insert(&beside, cutoff - 1);
                    let attached = stamp_at(&beside, "prompt", "w2").expect("attached");
                    assert!(attached < cutoff, "{name}");
                }));
            });
            hit_state_tests::forbid_fallback(|| {
                tree.match_and_insert("prompt", "w2");
            });
            assert!(BEFORE_EXTEND_PUBLISH_HOOK.with(|cell| cell.borrow().is_none()));
            if stamp_at(&tree, "prompt", "w2") < Some(cutoff) {
                aged.push((name, path.len()));
            }
            assert_tenant_counts_match(&tree);
        }
    }
    assert_eq!(aged, [], "(beside, nodes)");
}

#[test]
fn a_fused_insert_stamps_the_node_that_another_attaches_on_the_way_past_it() {
    let tree = Arc::new(Tree::new());
    tree.insert_text("prompt", "w1");
    let (start, beside) = (Tree::next_stamp(), Arc::clone(&tree));
    BEFORE_END_ATTACH_HOOK.with(|cell| {
        *cell.borrow_mut() = Some(Box::new(move || {
            assert!(
                beside.root.children.try_get(&'p').is_present(),
                "fused attach_end must not hold parent children write lock"
            );
            beside.match_and_insert("prompt, longer", "w2");
            assert_eq!(stamp_at(&beside, "prompt", "w2"), Some(0));
        }));
    });
    hit_state_tests::forbid_fallback(|| {
        tree.match_and_insert("prompt", "w2");
    });
    assert!(BEFORE_END_ATTACH_HOOK.with(|cell| cell.borrow().is_none()));
    assert!(stamp_at(&tree, "prompt", "w2") > Some(start));
    assert_tenant_counts_match(&tree);
}

#[test]
fn an_insert_stamps_the_node_it_ends_at_and_none_on_the_way() {
    // What w1 holds, the text, and the nodes of w2 with whether they are stamped.
    type Case = (
        &'static [&'static str],
        &'static str,
        &'static [(&'static str, bool)],
    );
    let cases: [Case; 6] = [
        (&[], "prompt", &[("prompt", true)]),
        (&["pro"], "prompt", &[("pro", false), ("prompt", true)]),
        (&["promise"], "prompt", &[("prom", false), ("prompt", true)]),
        (&["prompt, longer"], "prompt", &[("prompt", true)]),
        (
            &["pro", "prompt"],
            "prompt",
            &[("pro", false), ("prompt", true)],
        ),
        (
            &["pro", "prompt"],
            "prompts",
            &[("pro", false), ("prompt", false), ("prompts", true)],
        ),
    ];
    let nodes_of_w2 = |tree: &Tree, start| -> Vec<(String, bool)> {
        let of_w2 = |(path, holders): (String, Vec<(TenantId, u64)>)| {
            let (_, stamp) = holders.into_iter().find(|(id, _)| id.as_ref() == "w2")?;
            assert!(stamp == 0 || stamp > start, "{path}");
            Some((path, stamp > 0))
        };
        let entries = tree.iter_entries().filter(|(path, _)| !path.is_empty());
        entries.filter_map(of_w2).collect()
    };
    for (stored, text, nodes) in cases {
        let nodes: Vec<_> = nodes.iter().map(|&(p, s)| (p.to_string(), s)).collect();
        for fused in [false, true] {
            let tree = Arc::new(Tree::new());
            for text in stored {
                tree.insert_text(text, "w1");
            }
            // The second time w2 is on every node already.
            for _ in 0..2 {
                let start = Tree::next_stamp();
                if fused {
                    tree.match_and_insert(text, "w2");
                } else {
                    tree.insert_text(text, "w2");
                }
                assert_eq!(
                    nodes_of_w2(&tree, start),
                    nodes,
                    "{stored:?}, {text}, {fused}"
                );
            }
        }
    }

    // The empty text ends at the root.
    let tree = Tree::new();
    let inserts: [fn(&Tree); 2] = [
        |tree| tree.insert_text("", "w2"),
        |tree| drop(tree.match_and_insert("", "w2")),
    ];
    for insert in inserts {
        let start = Tree::next_stamp();
        insert(&tree);
        assert!(stamp_at(&tree, "", "w2") > Some(start));
    }

    // A split of the matched path sends a fused insert back to the root.
    for text in ["prompt", "prompts"] {
        let tree = Arc::new(Tree::new());
        tree.insert_text("pro", "w1");
        tree.insert_text("prompt", "w1");
        let (start, beside) = (Tree::next_stamp(), Arc::clone(&tree));
        BEFORE_EXTEND_PUBLISH_HOOK.with(|cell| {
            *cell.borrow_mut() = Some(Box::new(move || beside.insert_text("prom", "w3")));
        });
        tree.keep_ends(8);
        hit_state_tests::forbid_fallback(|| {
            tree.match_and_insert(text, "w2");
        });
        assert_eq!(taken(&tree), (vec![end(text, "w2")], 0));
        let stamped = nodes_of_w2(&tree, start);
        let paths: Vec<&str> = stamped.iter().map(|(path, _)| path.as_str()).collect();
        assert_eq!(
            paths,
            ["pro", "prom", "prompt", "prompts"][..text.len() - 3]
        );
        assert!(stamped
            .iter()
            .all(|(path, stamped)| *stamped == (path == text)));
    }
}

#[test]
fn a_repair_at_stamp_0_renews_nothing_and_its_entries_go_first() {
    let tree = Tree::new();
    tree.insert_text("prompt", "w1");
    let used = stamp_at(&tree, "prompt", "w1");
    for (text, tenant) in [
        ("prompt", "w1"),
        ("prompt", "w2"),
        ("pro", "w2"),
        ("other", "w2"),
    ] {
        tree.insert_text_with_hash_unless_named(text, tenant, 1, Some(0));
    }
    assert_eq!(stamp_at(&tree, "prompt", "w1"), used);
    for text in ["prompt", "pro", "other"] {
        assert_eq!(stamp_at(&tree, text, "w2"), Some(0), "{text}");
    }
    tree.evict_idle(1);
    assert_eq!(tree.tenant_char_size(&tenant("w2")), 0);
    assert_eq!(stamp_at(&tree, "prompt", "w1"), used);
}

#[test]
fn an_eviction_beside_a_fused_insert_does_not_take_what_an_old_repair_raised() {
    let mut lost = Vec::new();
    for path in [&["prompt"][..], &["p", "pro", "prompt"]] {
        for by_size in [false, true] {
            let tree = Arc::new(Tree::new());
            // The lookup names w1, which made the nodes: a hit in eight stamps whom it names.
            for id in ["w1", "w2"] {
                path.iter().for_each(|text| tree.insert_text(text, id));
            }
            let old = Tree::next_stamp();
            let cutoff = Tree::next_stamp();
            path.iter().for_each(|text| tree.insert_text(text, "w1"));
            let beside = Arc::clone(&tree);
            tree.match_and_insert_with("prompt", |_| {
                BEFORE_EXCHANGE.with(|cell| {
                    *cell.borrow_mut() = Some(Box::new(move || {
                        beside.insert_text_with_hash_unless_named("prompt", "w2", 1, Some(old));
                        assert_eq!(stamp_at(&beside, "prompt", "w2"), Some(old));
                        // Runs only if the insert gives the entry up before it is fresh.
                        BEFORE_SECOND_LOOK.with(|cell| {
                            *cell.borrow_mut() = Some(Box::new(move || {
                                if by_size {
                                    beside.evict_tenant_by_size(beside.total_char_size() - 1);
                                } else {
                                    beside.evict_idle(cutoff);
                                }
                            }));
                        });
                    }));
                });
                Some("w2")
            });
            assert!(BEFORE_EXCHANGE.with(|cell| cell.borrow().is_none()));
            BEFORE_SECOND_LOOK.with(|cell| *cell.borrow_mut() = None);
            if stamp_at(&tree, "prompt", "w2") <= Some(cutoff) {
                lost.push((path.len(), by_size));
            }
            assert_tenant_counts_match(&tree);
        }
    }
    assert_eq!(lost, [], "(nodes, by size)");
}

/// What is left of a purge that has walked the tree and found `nodes`, which others hold too.
fn finish_purge(tree: &Tree, tenant: &TenantId, nodes: &[NodeRef]) {
    tree.remove_tenant_from_node(&tree.root, tenant);
    let strip = |node| tree.remove_tenant_from_node(node, tenant);
    tree.sub_tenant_chars(tenant, nodes.iter().map(strip).sum());
    tree.drop_count_at_zero(tenant);
}

#[test]
fn a_purge_between_the_two_looks_of_an_end_stamp_is_not_undone() {
    let (w2, mut undone) = (tenant("w2"), Vec::new());
    for path in [&["prompt"][..], &["p", "pro", "prompt"]] {
        for fused in [false, true] {
            let tree = Arc::new(Tree::new());
            for text in path {
                tree.insert_text(text, "w1");
                tree.insert_text(text, "w2");
            }
            let nodes = path_nodes(&tree, "prompt");
            assert_eq!(nodes.len(), path.len());
            let end = Arc::clone(&nodes[nodes.len() - 1]);
            let (beside, purged) = (Arc::clone(&tree), w2.clone());
            let hold = move || {
                AFTER_TOUCH_DRAW_HOOK.with(|cell| {
                    *cell.borrow_mut() = Some(Box::new(move || {
                        let key = intern_tenant("w2");
                        end.tenant_last_access_time.restamp(&key, get_epoch);
                    }));
                });
                BEFORE_SECOND_LOOK.with(|cell| {
                    *cell.borrow_mut() = Some(Box::new(move || {
                        if fused {
                            assert!(
                                beside.root.children.try_entry('p').is_some(),
                                "fused replay must not hold parent children write lock"
                            );
                            beside.remove_tenant_all(&purged);
                        } else {
                            // The insert is under an entry that the walk of a purge would need.
                            finish_purge(&beside, &purged, &nodes);
                        }
                    }));
                });
            };
            if fused {
                // The match before it stamps too, now and then.
                hit_state_tests::forbid_fallback(|| {
                    tree.match_and_insert_with("prompt", |_| {
                        hold();
                        Some("w2")
                    });
                });
            } else {
                hold();
                tree.insert_text("prompt", "w2");
            }
            let is_run = BEFORE_SECOND_LOOK.with(|cell| cell.borrow().is_none());
            assert!(is_run, "{path:?}, fused {fused}");
            let is_listed = tree.root.tenant_last_access_time.contains_key("w2");
            let left = (reachable_chars(&tree, "w2"), tree.tenant_char_size(&w2));
            if left != (0, 0) || is_listed {
                undone.push((path.len(), fused, left, is_listed));
            }
            assert_tenant_counts_match(&tree);
        }
    }
    assert_eq!(undone, [], "(nodes, fused, left and counted, on the root)");
}

#[cfg(not(miri))]
#[test]
fn a_split_and_purge_during_fused_end_stamp_does_not_resurrect_purged_worker() {
    struct PeerGuard {
        go: Arc<AtomicBool>,
        cancel: Arc<AtomicBool>,
        handle: Option<thread::JoinHandle<()>>,
    }
    impl PeerGuard {
        fn finish(mut self) {
            self.go.store(true, Ordering::Release);
            if let Some(handle) = self.handle.take() {
                handle.join().expect("split+purge peer panicked");
            }
        }
    }
    impl Drop for PeerGuard {
        fn drop(&mut self) {
            self.cancel.store(true, Ordering::Release);
            self.go.store(true, Ordering::Release);
            if let Some(handle) = self.handle.take() {
                let _ = handle.join();
            }
        }
    }

    let w2 = tenant("w2");
    for _ in 0..8 {
        let tree = Arc::new(Tree::new());
        tree.insert_text("ab", "w1");
        tree.insert_text("ab", "w2");
        let end = Arc::clone(tree.root.children.get(&'a').unwrap().value());

        let go = Arc::new(AtomicBool::new(false));
        let cancel = Arc::new(AtomicBool::new(false));
        let started = Arc::new(AtomicBool::new(false));
        let done = Arc::new(AtomicBool::new(false));
        let (t_tree, t_go, t_cancel, t_started, t_done, t_w2) = (
            Arc::clone(&tree),
            Arc::clone(&go),
            Arc::clone(&cancel),
            Arc::clone(&started),
            Arc::clone(&done),
            w2.clone(),
        );
        let peer = PeerGuard {
            go: Arc::clone(&go),
            cancel: Arc::clone(&cancel),
            handle: Some(thread::spawn(move || {
                while !t_go.load(Ordering::Acquire) {
                    thread::yield_now();
                }
                if t_cancel.load(Ordering::Acquire) {
                    return;
                }
                t_started.store(true, Ordering::Release);
                t_tree.insert_text("a", "w1");
                t_tree.remove_tenant_all(&t_w2);
                t_done.store(true, Ordering::Release);
            })),
        };

        let (h_go, h_started, h_done) = (Arc::clone(&go), Arc::clone(&started), Arc::clone(&done));
        let arm = move || {
            AFTER_TOUCH_DRAW_HOOK.with(|cell| {
                *cell.borrow_mut() = Some(Box::new(move || {
                    let key = intern_tenant("w2");
                    end.tenant_last_access_time.restamp(&key, get_epoch);
                }));
            });
            BEFORE_SECOND_LOOK.with(|cell| {
                *cell.borrow_mut() = Some(Box::new(move || {
                    h_go.store(true, Ordering::Release);
                    while !h_started.load(Ordering::Acquire) {
                        thread::yield_now();
                    }
                    for _ in 0..4_096 {
                        if h_done.load(Ordering::Acquire) {
                            break;
                        }
                        thread::yield_now();
                    }
                }));
            });
        };

        hit_state_tests::forbid_fallback(|| {
            tree.match_and_insert_with("ab", |_| {
                arm();
                Some("w2")
            });
        });
        assert!(
            BEFORE_SECOND_LOOK.with(|cell| cell.borrow().is_none()),
            "end stamp hook must fire"
        );
        peer.finish();
        assert!(
            !tree.root.tenant_last_access_time.contains_key("w2"),
            "purged worker must stay absent from root"
        );
        assert_eq!(
            (reachable_chars(&tree, "w2"), tree.tenant_char_size(&w2)),
            (0, 0),
            "split+purge during end stamp must not resurrect purged worker"
        );
        assert_tenant_counts_match(&tree);
    }
}

#[test]
fn a_purge_after_the_end_stamp_still_registers_hash_for_surviving_owner() {
    #[derive(Copy, Clone, Debug)]
    enum Mode {
        RepairUnlessNamed,
        InsertWithHash,
        MatchAndInsertWithHash,
    }

    let tenant_a: TenantId = Arc::from("tenant-a");
    let hash = crate::hash_node_path("hello");

    for mode in [
        Mode::RepairUnlessNamed,
        Mode::InsertWithHash,
        Mode::MatchAndInsertWithHash,
    ] {
        let tree = Arc::new(Tree::new());
        tree.insert_text("hello", "tenant-b");

        let tree_for_hook = Arc::clone(&tree);
        let a_for_hook = Arc::clone(&tenant_a);
        AFTER_END_STAMP_HOOK.with(|cell| {
            *cell.borrow_mut() = Some(Box::new(move || {
                tree_for_hook.remove_tenant_all(&a_for_hook);
            }));
        });

        match mode {
            Mode::RepairUnlessNamed => {
                tree.insert_text_with_hash_unless_named("hello", "tenant-a", hash, None);
            }
            Mode::InsertWithHash => {
                tree.insert_text_with_hash("hello", "tenant-a", hash);
            }
            Mode::MatchAndInsertWithHash => {
                tree.match_and_insert_with_hash("hello", Some(hash), |_| Some("tenant-a"));
            }
        }

        assert_eq!(
            reachable_chars(&tree, "tenant-a"),
            0,
            "{mode:?}: purged tenant must not be reattached without credit"
        );
        assert_eq!(tree.tenant_char_size(&tenant_a), 0);
        assert!(
            tree.insert_tenant_by_hash(hash, "tenant-c"),
            "{mode:?}: surviving shared node must be named for subsequent hash-only inserts"
        );
        assert_eq!(
            tree.prefix_match_tenant("hello", "tenant-c"),
            "hello",
            "{mode:?}: hash-only insert must attach tenant-c to the repaired path"
        );
        assert_eq!(
            reachable_chars(&tree, "tenant-b"),
            5 + NODE_WEIGHT,
            "{mode:?}: surviving owner must remain intact"
        );
        assert_tenant_counts_match(&tree);
    }

    for use_match_and_insert in [false, true] {
        let solo_tree = Arc::new(Tree::new());
        solo_tree.insert_text("hello", "tenant-a");
        let solo_for_hook = Arc::clone(&solo_tree);
        let a_for_hook = Arc::clone(&tenant_a);
        AFTER_END_STAMP_HOOK.with(|cell| {
            *cell.borrow_mut() = Some(Box::new(move || {
                solo_for_hook.remove_tenant_all(&a_for_hook);
            }));
        });
        if use_match_and_insert {
            solo_tree.match_and_insert_with_hash("hello", Some(hash), |_| Some("tenant-a"));
        } else {
            solo_tree.insert_text_with_hash_unless_named("hello", "tenant-a", hash, None);
        }
        assert_eq!(
            solo_tree.hashed_paths(),
            0,
            "use_match_and_insert={use_match_and_insert}: detached node must not be registered"
        );
        assert!(!solo_tree.insert_tenant_by_hash(hash, "tenant-c"));
        assert_tenant_counts_match(&solo_tree);
    }
}

#[test]
fn split_suffix_publication_preserves_prefix_ownership_under_eviction() {
    let tree = Arc::new(Tree::new());
    let t1: TenantId = Arc::from("t1");
    tree.insert_text("abcdef", "t1");
    tree.insert_text("old", "t2");
    tree.insert_text("keep", "t2");
    tree.insert_text("abcdef", "t2");
    tree.insert_text("old", "t3");
    tree.insert_text("keep", "t3");

    let stripped_first = Arc::new(AtomicBool::new(false));
    let checked_before_parent_link = Arc::new(AtomicBool::new(false));
    let allow_parent_read = Arc::new(AtomicBool::new(false));
    let stripped_second = Arc::new(AtomicBool::new(false));
    let inserter_done = Arc::new(AtomicBool::new(false));
    let evictor_done = Arc::new(AtomicBool::new(false));

    thread::scope(|scope| {
        let _allow_guard = SetFlagOnDrop(Arc::clone(&allow_parent_read));
        let _second_guard = SetFlagOnDrop(Arc::clone(&stripped_second));
        let evictor = {
            let stripped_first = Arc::clone(&stripped_first);
            let allow_parent_read = Arc::clone(&allow_parent_read);
            let stripped_second = Arc::clone(&stripped_second);
            let inserter_done = Arc::clone(&inserter_done);
            let evictor_done = Arc::clone(&evictor_done);
            let tree = &tree;
            scope.spawn(move || {
                let _done_guard = SetFlagOnDrop(evictor_done);
                let _clear_hook = ClearEvictHookOnDrop;
                let mut calls = 0usize;
                BEFORE_EVICT_PARENT_READ_HOOK.with(|cell| {
                    *cell.borrow_mut() = Some(Box::new(move || {
                        calls += 1;
                        if calls == 1 {
                            stripped_first.store(true, Ordering::Release);
                            assert!(
                                wait_until(|| {
                                    allow_parent_read.load(Ordering::Acquire)
                                        || inserter_done.load(Ordering::Acquire)
                                }),
                                "timed out waiting for inserter to release evictor"
                            );
                            assert!(
                                allow_parent_read.load(Ordering::Acquire),
                                "inserter exited without hitting AFTER_SPLIT_ATTACH_HOOK"
                            );
                        } else if calls == 2 {
                            stripped_second.store(true, Ordering::Release);
                        }
                    }));
                });
                tree.evict_tenant_by_size(4200);
            })
        };

        assert!(
            wait_until(|| stripped_first.load(Ordering::Acquire)),
            "evictor never stripped t1 from matched_node"
        );

        let inserter = {
            let checked_before_parent_link = Arc::clone(&checked_before_parent_link);
            let allow_parent_read = Arc::clone(&allow_parent_read);
            let stripped_second = Arc::clone(&stripped_second);
            let inserter_done = Arc::clone(&inserter_done);
            let evictor_done = Arc::clone(&evictor_done);
            let tree_for_hook = Arc::clone(&tree);
            let t1_for_hook = Arc::clone(&t1);
            let tree = &tree;
            scope.spawn(move || {
                let _done_guard = SetFlagOnDrop(inserter_done);
                let _clear_hooks = ClearSplitHooksOnDrop;
                BEFORE_SPLIT_PARENT_LINK_HOOK.with(|cell| {
                    *cell.borrow_mut() = Some(Box::new(move |new_node| {
                        checked_before_parent_link.store(true, Ordering::Release);
                        assert_eq!(new_node.text.read().as_str(), "abc");
                        assert!(
                            new_node.tenant_last_access_time.contains_key(&t1_for_hook),
                            "split prefix must attach t1 before matched_node.parent exposes it"
                        );
                        let suffix_child = new_node
                            .children
                            .get(&'x')
                            .map(|entry| Arc::clone(entry.value()))
                            .expect("split suffix `xyz` must attach before matched_node.parent exposes it");
                        assert_eq!(suffix_child.text.read().as_str(), "xyz");
                        assert!(
                            suffix_child
                                .tenant_last_access_time
                                .contains_key(&t1_for_hook),
                            "split suffix `xyz` must attach t1 before matched_node.parent exposes it"
                        );
                        assert_eq!(
                            tree_for_hook.tenant_char_size(&t1_for_hook),
                            6 + 2 * NODE_WEIGHT,
                            "split prefix and suffix must credit t1 before matched_node.parent exposes it"
                        );
                    }));
                });
                AFTER_SPLIT_ATTACH_HOOK.with(|cell| {
                    *cell.borrow_mut() = Some(Box::new(move || {
                        allow_parent_read.store(true, Ordering::Release);
                        assert!(
                            wait_until(|| {
                                stripped_second.load(Ordering::Acquire)
                                    || evictor_done.load(Ordering::Acquire)
                            }),
                            "timed out waiting for evictor's second pass"
                        );
                        assert!(
                            stripped_second.load(Ordering::Acquire),
                            "evictor never completed second eviction pass"
                        );
                    }));
                });
                tree.insert_text("abcxyz", "t1");
            })
        };

        inserter.join().expect("inserter panicked");
        evictor.join().expect("evictor panicked");
    });

    assert!(
        checked_before_parent_link.load(Ordering::Acquire),
        "BEFORE_SPLIT_PARENT_LINK_HOOK must fire before parent-link exposure"
    );
    assert_tenant_counts_match(&tree);
    assert_eq!(
        tree.prefix_match_tenant("abcxyz", "t1"),
        "abcxyz",
        "t1 must keep split prefix ownership alongside suffix `xyz`"
    );
    assert_eq!(
        reachable_chars(&tree, "t1"),
        6 + 2 * NODE_WEIGHT,
        "t1 must retain both split prefix `abc` and suffix `xyz`"
    );
    tree.remove_tenant_all(&t1);
    assert_eq!(tree.tenant_char_size(&t1), 0);
    assert_eq!(reachable_chars(&tree, "t1"), 0);
    assert_tenant_counts_match(&tree);
}

#[test]
fn prefix_extension_serializes_with_size_eviction_leaf_check() {
    for use_match_and_insert in [false, true] {
        let tree = Tree::new();
        let t1: TenantId = Arc::from("t1");
        tree.insert_text("abc", "t1");
        if use_match_and_insert {
            tree.insert_text("abcxyz", "t2");
        } else {
            tree.insert_text("abc", "t2");
        }
        let max_size = if use_match_and_insert {
            6 + 2 * NODE_WEIGHT
        } else {
            3 + NODE_WEIGHT
        };

        let evictor_paused = Arc::new(AtomicBool::new(false));
        let resume_evictor = Arc::new(AtomicBool::new(false));
        let inserter_started = Arc::new(AtomicBool::new(false));
        let inserter_done = Arc::new(AtomicBool::new(false));

        let finished_during_pause = thread::scope(|scope| {
            let _resume_guard = SetFlagOnDrop(Arc::clone(&resume_evictor));
            let evictor = {
                let evictor_paused = Arc::clone(&evictor_paused);
                let resume_evictor = Arc::clone(&resume_evictor);
                let tree = &tree;
                scope.spawn(move || {
                    let _clear_hook = ClearEvictHookOnDrop;
                    AFTER_EVICT_LEAF_CHECK_HOOK.with(|cell| {
                        *cell.borrow_mut() = Some(Box::new(move || {
                            evictor_paused.store(true, Ordering::Release);
                            assert!(
                                wait_until(|| resume_evictor.load(Ordering::Acquire)),
                                "timed out waiting to resume evictor"
                            );
                        }));
                    });
                    tree.evict_tenant_by_size(max_size);
                })
            };

            assert!(
                wait_until(|| evictor_paused.load(Ordering::Acquire)),
                "evictor never paused after leaf check"
            );

            let inserter = {
                let inserter_started = Arc::clone(&inserter_started);
                let inserter_done = Arc::clone(&inserter_done);
                let tree = &tree;
                scope.spawn(move || {
                    let _done_guard = SetFlagOnDrop(inserter_done);
                    inserter_started.store(true, Ordering::Release);
                    if use_match_and_insert {
                        tree.match_and_insert("abcxyz", "t1");
                    } else {
                        tree.insert_text("abcxyz", "t1");
                    }
                })
            };

            assert!(
                wait_until(|| inserter_started.load(Ordering::Acquire)),
                "inserter thread never started"
            );
            let deadline = Instant::now() + Duration::from_millis(50);
            while !inserter_done.load(Ordering::Acquire) && Instant::now() < deadline {
                thread::sleep(Duration::from_millis(1));
            }
            let finished = inserter_done.load(Ordering::Acquire);
            resume_evictor.store(true, Ordering::Release);

            inserter.join().expect("inserter panicked");
            evictor.join().expect("evictor panicked");
            finished
        });

        assert_tenant_counts_match(&tree);
        assert_eq!(
            tree.prefix_match_tenant("abcxyz", "t1"),
            "abcxyz",
            "use_match_and_insert={use_match_and_insert}: eviction must not strip t1 from `abc` while leaving t1 on `xyz`"
        );
        assert_eq!(
            reachable_chars(&tree, "t1"),
            6 + 2 * NODE_WEIGHT,
            "use_match_and_insert={use_match_and_insert}: t1 must retain both `abc` and `xyz`"
        );
        assert_eq!(tree.tenant_char_size(&t1), 6 + 2 * NODE_WEIGHT);
        assert!(
            !finished_during_pause,
            "use_match_and_insert={use_match_and_insert}: extension must wait while eviction holds the prefix leaf guard"
        );
        tree.remove_tenant_all(&t1);
        assert_eq!(tree.tenant_char_size(&t1), 0);
        assert_eq!(reachable_chars(&tree, "t1"), 0);
        assert_tenant_counts_match(&tree);
    }

    for use_match_and_insert in [false, true] {
        let tree = Tree::new();
        let t1: TenantId = Arc::from("t1");
        tree.insert_text("abc", "t1");
        if use_match_and_insert {
            tree.insert_text("abcxyz", "t2");
        } else {
            tree.insert_text("abc", "t2");
        }
        tree.insert_text("def", "t2");
        let max_size = 6 + 2 * NODE_WEIGHT;
        let abc = tree
            .root
            .children
            .get(&'a')
            .map(|entry| Arc::clone(entry.value()))
            .expect("prefix `abc` must exist");

        let writer_paused = Arc::new(AtomicBool::new(false));
        let resume_writer = Arc::new(AtomicBool::new(false));
        let evictor_done = Arc::new(AtomicBool::new(false));

        let (waited_on_guard, kept_t1_during_pause) = thread::scope(|scope| {
            let _resume_guard = SetFlagOnDrop(Arc::clone(&resume_writer));
            let writer = {
                let writer_paused = Arc::clone(&writer_paused);
                let resume_writer = Arc::clone(&resume_writer);
                let tree = &tree;
                scope.spawn(move || {
                    let _clear_hook = ClearExtendHookOnDrop;
                    BEFORE_EXTEND_PUBLISH_HOOK.with(|cell| {
                        *cell.borrow_mut() = Some(Box::new(move || {
                            writer_paused.store(true, Ordering::Release);
                            assert!(
                                wait_until(|| resume_writer.load(Ordering::Acquire)),
                                "timed out waiting to resume writer"
                            );
                        }));
                    });
                    if use_match_and_insert {
                        tree.match_and_insert("abcxyz", "t1");
                    } else {
                        tree.insert_text("abcxyz", "t1");
                    }
                })
            };

            assert!(
                wait_until(|| writer_paused.load(Ordering::Acquire)),
                "use_match_and_insert={use_match_and_insert}: writer never paused after parent check"
            );

            let evictor = {
                let evictor_done = Arc::clone(&evictor_done);
                let tree = &tree;
                scope.spawn(move || {
                    let _done_guard = SetFlagOnDrop(evictor_done);
                    tree.evict_tenant_by_size(max_size);
                })
            };

            let waiting = |s: u32| s & LEAF_EVICTING != 0 && s & !LEAF_EVICTING != 0;
            assert!(
                wait_until(|| {
                    waiting(abc.leaf_state.load(Ordering::Acquire))
                        || evictor_done.load(Ordering::Acquire)
                }),
                "use_match_and_insert={use_match_and_insert}: evictor never reached prefix guard"
            );
            let waited = waiting(abc.leaf_state.load(Ordering::Acquire))
                && !evictor_done.load(Ordering::Acquire);
            let kept = abc.tenant_last_access_time.contains_key(&t1);
            resume_writer.store(true, Ordering::Release);

            writer.join().expect("writer panicked");
            evictor.join().expect("evictor panicked");
            (waited, kept)
        });

        assert!(
            waited_on_guard,
            "use_match_and_insert={use_match_and_insert}: evictor must wait for ExtendGuard through child publication"
        );
        assert!(
            kept_t1_during_pause,
            "use_match_and_insert={use_match_and_insert}: evictor must not strip `t1` while ExtendGuard is held"
        );
        assert_tenant_counts_match(&tree);
        assert_eq!(tree.prefix_match_tenant("abcxyz", "t1"), "abcxyz");
        assert_eq!(reachable_chars(&tree, "t1"), 6 + 2 * NODE_WEIGHT);
        assert_eq!(reachable_chars(&tree, "t2"), 0);
        assert!(
            tree.total_char_size() <= max_size,
            "use_match_and_insert={use_match_and_insert}: final total size must respect budget"
        );
    }
}

#[test]
fn size_eviction_rechecks_budget_after_evict_guard_wait() {
    let tree = Tree::new();
    let t1: TenantId = Arc::from("t1");
    let t3: TenantId = Arc::from("t3");
    tree.insert_text("abc", "t1");
    tree.insert_text("abc", "t2");
    tree.insert_text("zzz", "t3");
    tree.insert_text("yyy", "t3");
    let max_size = 9 + 3 * NODE_WEIGHT;
    let abc = tree
        .root
        .children
        .get(&'a')
        .map(|entry| Arc::clone(entry.value()))
        .expect("prefix `abc` must exist");

    let extender_paused = Arc::new(AtomicBool::new(false));
    let resume_extender = Arc::new(AtomicBool::new(false));

    thread::scope(|scope| {
        let _resume_guard = SetFlagOnDrop(Arc::clone(&resume_extender));
        let extender = {
            let extender_paused = Arc::clone(&extender_paused);
            let resume_extender = Arc::clone(&resume_extender);
            let tree = &tree;
            scope.spawn(move || {
                let _clear_hook = ClearExtendHookOnDrop;
                BEFORE_EXTEND_PUBLISH_HOOK.with(|cell| {
                    *cell.borrow_mut() = Some(Box::new(move || {
                        extender_paused.store(true, Ordering::Release);
                        assert!(
                            wait_until(|| resume_extender.load(Ordering::Acquire)),
                            "timed out waiting to resume extender"
                        );
                    }));
                });
                tree.insert_text("abcxyz", "t2");
            })
        };

        assert!(
            wait_until(|| extender_paused.load(Ordering::Acquire)),
            "t2 extender never paused holding ExtendGuard on `abc`"
        );

        let evictor = {
            let tree = &tree;
            scope.spawn(move || {
                tree.evict_tenant_by_size(max_size);
            })
        };

        assert!(
            wait_until(|| {
                let s = abc.leaf_state.load(Ordering::Acquire);
                s & LEAF_EVICTING != 0 && s & !LEAF_EVICTING != 0
            }),
            "evictor never blocked waiting for EvictGuard on `abc`"
        );

        // Bring total size within budget while the evictor is waiting on `EvictGuard`.
        tree.remove_tenant_all(&t3);
        resume_extender.store(true, Ordering::Release);

        extender.join().expect("extender panicked");
        evictor.join().expect("evictor panicked");
    });

    assert_tenant_counts_match(&tree);
    assert_eq!(
        tree.prefix_match_tenant("abc", "t1"),
        "abc",
        "evictor must not strip `t1` once total size is back within budget"
    );
    assert_eq!(reachable_chars(&tree, "t1"), 3 + NODE_WEIGHT);
    assert_eq!(tree.tenant_char_size(&t1), 3 + NODE_WEIGHT);
    assert_eq!(reachable_chars(&tree, "t2"), 6 + 2 * NODE_WEIGHT);
    assert_eq!(reachable_chars(&tree, "t3"), 0);
    assert_eq!(tree.total_char_size(), max_size);
}

#[test]
fn merge_nodes_graft_serializes_with_size_eviction() {
    // Merger-first: pause the graft under `ab` after acquiring `ExtendGuard` and verify eviction
    // waits for child publication so `prefix_match_tenant("abcd", "t1")` keeps `"abcd"`.
    let local = Tree::new();
    let remote = Tree::new();
    let t1: TenantId = Arc::from("t1");
    // Seed remote before local `t2` so `merge_remote_tenants` on `ab` does not bump `t1` past `t2`.
    remote.insert_text("ab", "t1");
    remote.insert_text("abcd", "t1");
    local.insert_text("ab", "t1");
    local.insert_text("ab", "t2");
    local.insert_text("xy", "t2");
    let max_size = 4 + 2 * NODE_WEIGHT;
    let ab = local
        .root
        .children
        .get(&'a')
        .map(|entry| Arc::clone(entry.value()))
        .expect("prefix `ab` must exist");

    let merger_paused = Arc::new(AtomicBool::new(false));
    let resume_merger = Arc::new(AtomicBool::new(false));
    let evictor_done = Arc::new(AtomicBool::new(false));

    let waited_on_guard = thread::scope(|scope| {
        let _resume_guard = SetFlagOnDrop(Arc::clone(&resume_merger));
        let merger = {
            let merger_paused = Arc::clone(&merger_paused);
            let resume_merger = Arc::clone(&resume_merger);
            let local = &local;
            let remote = &remote;
            scope.spawn(move || {
                let _clear_hook = ClearExtendHookOnDrop;
                BEFORE_EXTEND_PUBLISH_HOOK.with(|cell| {
                    *cell.borrow_mut() = Some(Box::new(move || {
                        merger_paused.store(true, Ordering::Release);
                        assert!(
                            wait_until(|| resume_merger.load(Ordering::Acquire)),
                            "timed out waiting to resume merger"
                        );
                    }));
                });
                local.merge_tree(remote);
            })
        };

        assert!(
            wait_until(|| merger_paused.load(Ordering::Acquire)),
            "merger never paused before grafting `cd` under `ab`"
        );

        let evictor = {
            let evictor_done = Arc::clone(&evictor_done);
            let local = &local;
            scope.spawn(move || {
                let _done_guard = SetFlagOnDrop(evictor_done);
                local.evict_tenant_by_size(max_size);
            })
        };

        let waiting = |s: u32| s & LEAF_EVICTING != 0 && s & !LEAF_EVICTING != 0;
        assert!(
            wait_until(|| {
                waiting(ab.leaf_state.load(Ordering::Acquire))
                    || evictor_done.load(Ordering::Acquire)
            }),
            "evictor never reached `ab` leaf guard"
        );
        let waited =
            waiting(ab.leaf_state.load(Ordering::Acquire)) && !evictor_done.load(Ordering::Acquire);
        resume_merger.store(true, Ordering::Release);

        merger.join().expect("merger panicked");
        evictor.join().expect("evictor panicked");
        waited
    });

    assert_tenant_counts_match(&local);
    assert_eq!(
        local.prefix_match_tenant("abcd", "t1"),
        "abcd",
        "eviction must not strip `t1` from `ab` while merge grafts `cd`"
    );
    assert!(
        waited_on_guard,
        "evictor must wait for `ab`'s ExtendGuard while merge grafts `cd`"
    );
    assert_eq!(reachable_chars(&local, "t1"), 4 + 2 * NODE_WEIGHT);
    assert_eq!(reachable_chars(&local, "t2"), 0);
    assert!(local.total_char_size() <= max_size);

    // Evictor-first: pause eviction after the leaf check on `(ab, t1)` and verify merge waits for
    // `EvictGuard` and then skips grafting `cd` once `t1` is stripped from `ab`.
    let local = Tree::new();
    let remote = Tree::new();
    local.insert_text("ab", "t1");
    local.insert_text("ab", "t2");
    remote.insert_text("ab", "t1");
    remote.insert_text("abcd", "t1");
    let ab = local
        .root
        .children
        .get(&'a')
        .map(|entry| Arc::clone(entry.value()))
        .expect("prefix `ab` must exist");

    let evictor_paused = Arc::new(AtomicBool::new(false));
    let resume_evictor = Arc::new(AtomicBool::new(false));
    let merger_contended = Arc::new(AtomicBool::new(false));
    let merger_done = Arc::new(AtomicBool::new(false));

    let waited_on_evict_guard = thread::scope(|scope| {
        let _resume_guard = SetFlagOnDrop(Arc::clone(&resume_evictor));
        let evictor = {
            let evictor_paused = Arc::clone(&evictor_paused);
            let resume_evictor = Arc::clone(&resume_evictor);
            let local = &local;
            scope.spawn(move || {
                let _clear_hook = ClearEvictHookOnDrop;
                AFTER_EVICT_LEAF_CHECK_HOOK.with(|cell| {
                    *cell.borrow_mut() = Some(Box::new(move || {
                        evictor_paused.store(true, Ordering::Release);
                        assert!(
                            wait_until(|| resume_evictor.load(Ordering::Acquire)),
                            "timed out waiting to resume evictor"
                        );
                    }));
                });
                local.evict_tenant_by_size(2 + NODE_WEIGHT);
            })
        };

        assert!(
            wait_until(|| evictor_paused.load(Ordering::Acquire)),
            "evictor never paused after leaf check on `ab`"
        );

        let merger = {
            let merger_contended = Arc::clone(&merger_contended);
            let merger_done = Arc::clone(&merger_done);
            let local = &local;
            let remote = &remote;
            scope.spawn(move || {
                let _clear_hook = ClearExtendHookOnDrop;
                let _done_guard = SetFlagOnDrop(merger_done);
                ON_EXTEND_CONTEND_HOOK.with(|cell| {
                    *cell.borrow_mut() = Some(Box::new(move || {
                        merger_contended.store(true, Ordering::Release);
                    }));
                });
                local.merge_tree(remote);
            })
        };

        assert!(
            wait_until(|| {
                merger_contended.load(Ordering::Acquire) || merger_done.load(Ordering::Acquire)
            }),
            "merger never encountered held EvictGuard on `ab`"
        );
        let waited =
            merger_contended.load(Ordering::Acquire) && !merger_done.load(Ordering::Acquire);
        resume_evictor.store(true, Ordering::Release);

        merger.join().expect("merger panicked");
        evictor.join().expect("evictor panicked");
        waited
    });

    assert!(
        waited_on_evict_guard,
        "merge must encounter and wait on `ab`'s held EvictGuard"
    );
    assert_tenant_counts_match(&local);
    assert_eq!(local.prefix_match_tenant("abcd", "t1"), "");
    assert_eq!(
        reachable_chars(&local, "t1"),
        0,
        "merge must not orphan `cd` for `t1` after `ab` loses `t1`"
    );
    assert_eq!(local.tenant_char_size(&t1), 0);
    assert!(
        ab.children.is_empty(),
        "empty or orphaned child must not attach"
    );
}

#[test]
fn merge_nodes_graft_retry_does_not_credit_detached_parent() {
    let local = Tree::new();
    let remote = Tree::new();
    let t1: TenantId = Arc::from("t1");
    let t2: TenantId = Arc::from("t2");

    remote.insert_text("a", "t1");
    remote.insert_text("ab", "t1");
    remote.insert_text("ab", "t2");
    remote.evict_by_tenant(&t2, 1 + NODE_WEIGHT);

    let ra = Arc::clone(remote.root.children.get(&'a').unwrap().value());
    let rb = Arc::clone(ra.children.get(&'b').unwrap().value());
    assert!(ra.tenant_last_access_time.contains_key("t1"));
    assert!(!ra.tenant_last_access_time.contains_key("t2"));
    assert!(rb.tenant_last_access_time.contains_key("t1"));
    assert!(rb.tenant_last_access_time.contains_key("t2"));

    local.insert_text("a", "t1");
    let local_a = Arc::clone(local.root.children.get(&'a').unwrap().value());

    let start_evict = Arc::new(AtomicBool::new(false));
    let evict_stripped = Arc::new(AtomicBool::new(false));
    let allow_detach = Arc::new(AtomicBool::new(false));
    let evictor_done = Arc::new(AtomicBool::new(false));
    let clone_count = Arc::new(AtomicUsize::new(0));

    thread::scope(|scope| {
        let _start_guard = SetFlagOnDrop(Arc::clone(&start_evict));
        let _detach_guard = SetFlagOnDrop(Arc::clone(&allow_detach));

        let evictor = {
            let start_evict = Arc::clone(&start_evict);
            let evict_stripped = Arc::clone(&evict_stripped);
            let allow_detach = Arc::clone(&allow_detach);
            let evictor_done = Arc::clone(&evictor_done);
            let local = &local;
            scope.spawn(move || {
                let _clear = ClearEvictHookOnDrop;
                let _done = SetFlagOnDrop(evictor_done);
                assert!(
                    wait_until(|| start_evict.load(Ordering::Acquire)),
                    "timed out waiting to start eviction"
                );
                BEFORE_EVICT_PARENT_READ_HOOK.with(|cell| {
                    *cell.borrow_mut() = Some(Box::new(move || {
                        evict_stripped.store(true, Ordering::Release);
                        assert!(
                            wait_until(|| allow_detach.load(Ordering::Acquire)),
                            "timed out waiting to allow detach"
                        );
                    }));
                });
                local.evict_tenant_by_size(0);
            })
        };

        let merger = {
            let start_evict = Arc::clone(&start_evict);
            let evict_stripped = Arc::clone(&evict_stripped);
            let allow_detach = Arc::clone(&allow_detach);
            let evictor_done = Arc::clone(&evictor_done);
            let clone_count = Arc::clone(&clone_count);
            let local = &local;
            let remote = &remote;
            scope.spawn(move || {
                let _clear = ClearExtendHookOnDrop;
                let _detach = SetFlagOnDrop(Arc::clone(&allow_detach));
                AFTER_CLONE_GRAFT_HOOK.with(|cell| {
                    *cell.borrow_mut() = Some(Box::new(move || {
                        let calls = clone_count.fetch_add(1, Ordering::AcqRel) + 1;
                        if calls == 1 {
                            start_evict.store(true, Ordering::Release);
                            assert!(
                                wait_until(|| {
                                    evict_stripped.load(Ordering::Acquire)
                                        || evictor_done.load(Ordering::Acquire)
                                }),
                                "evictor never stripped `t1` from `a`"
                            );
                            assert!(
                                evict_stripped.load(Ordering::Acquire),
                                "evictor exited without firing strip hook"
                            );
                        } else if calls == 2 {
                            allow_detach.store(true, Ordering::Release);
                            assert!(
                                wait_until(|| evictor_done.load(Ordering::Acquire)),
                                "evictor never detached `a`"
                            );
                        }
                    }));
                });
                local.merge_tree(remote);
            })
        };

        merger.join().expect("merger panicked");
        evictor.join().expect("evictor panicked");
    });

    assert!(
        evict_stripped.load(Ordering::Acquire),
        "eviction strip hook must fire before retry"
    );
    assert!(
        clone_count.load(Ordering::Acquire) >= 2,
        "graft retry must trigger a second clone"
    );
    assert!(local.root.children.is_empty(), "`a` must stay detached");
    assert!(
        local_a.children.is_empty(),
        "graft retry must not attach `b` under detached `a`"
    );
    assert_eq!(local.tenant_char_size(&t1), 0);
    assert_eq!(local.tenant_char_size(&t2), 0);
    assert_tenant_counts_match(&local);
    local.remove_tenant_all(&t2);
    assert_eq!(local.tenant_char_size(&t2), 0);
    assert_eq!(local.total_char_size(), 0);
}

#[test]
fn merge_nodes_clone_freezes_parent_eligibility_across_reinsert() {
    let local = Arc::new(Tree::new());
    let remote = Tree::new();

    remote.insert_text("a", "t1");
    remote.insert_text("ab", "t1");
    remote.insert_text("abc", "t1");
    remote.insert_text("ab", "t2");

    let ra = Arc::clone(remote.root.children.get(&'a').unwrap().value());
    let rb = Arc::clone(ra.children.get(&'b').unwrap().value());
    let rc = Arc::clone(rb.children.get(&'c').unwrap().value());
    assert!(ra.tenant_last_access_time.contains_key("t1"));
    assert!(ra.tenant_last_access_time.contains_key("t2"));
    assert!(rb.tenant_last_access_time.contains_key("t1"));
    assert!(rb.tenant_last_access_time.contains_key("t2"));
    assert!(rc.tenant_last_access_time.contains_key("t1"));
    assert!(!rc.tenant_last_access_time.contains_key("t2"));

    local.insert_text("a", "t1");
    local.insert_text("a", "t2");
    let local_a = Arc::clone(local.root.children.get(&'a').unwrap().value());

    let _clear = ClearExtendHookOnDrop;
    {
        let local = Arc::clone(&local);
        let local_a = Arc::clone(&local_a);
        BEFORE_CLONE_START_HOOK.with(|cell| {
            *cell.borrow_mut() = Some(Box::new(move || {
                local.evict_tenant_by_size(1 + NODE_WEIGHT);
                assert!(!local_a.tenant_last_access_time.contains_key("t1"));
                assert!(local_a.tenant_last_access_time.contains_key("t2"));
            }));
        });
    }
    {
        let local = Arc::clone(&local);
        BEFORE_CLONE_CHILD_HOOK.with(|cell| {
            *cell.borrow_mut() = Some(Box::new(move || {
                local.insert_text("a", "t1");
            }));
        });
    }

    local.merge_tree(&remote);

    assert_tenant_counts_match(&local);
    let local_b = Arc::clone(local_a.children.get(&'b').unwrap().value());
    assert!(!local_b.tenant_last_access_time.contains_key("t1"));
    assert!(local_b.tenant_last_access_time.contains_key("t2"));
    assert!(
        local_b.children.get(&'c').is_none(),
        "re-inserting `t1` on `a` mid-clone must not publish `c` for `t1` without `b`"
    );
    assert_eq!(local.prefix_match_tenant("abc", "t1"), "a");
    assert_eq!(local.prefix_match_tenant("abc", "t2"), "ab");
    assert_eq!(reachable_chars(&local, "t1"), 1 + NODE_WEIGHT);
}

#[test]
fn merge_nodes_prunes_ownerless_branch_bottom_up() {
    let t1: TenantId = Arc::from("t1");
    let t2: TenantId = Arc::from("t2");

    // Case 1: entire filtered branch `b -> c -> d` must prune so `abc` matches `a` (`t2`), not `"empty"`.
    {
        let local = Arc::new(Tree::new());
        let remote = Tree::new();
        remote.insert_text("a", "t1");
        remote.insert_text("ab", "t1");
        remote.insert_text("abc", "t1");
        remote.insert_text("abcd", "t1");

        local.insert_text("a", "t1");
        local.insert_text("a", "t2");
        let local_a = Arc::clone(local.root.children.get(&'a').unwrap().value());

        let _clear = ClearExtendHookOnDrop;
        {
            let local = Arc::clone(&local);
            let local_a = Arc::clone(&local_a);
            BEFORE_CLONE_START_HOOK.with(|cell| {
                *cell.borrow_mut() = Some(Box::new(move || {
                    local.evict_tenant_by_size(1 + NODE_WEIGHT);
                    assert!(!local_a.tenant_last_access_time.contains_key("t1"));
                }));
            });
        }

        local.merge_tree(&remote);

        let res = local.match_prefix_with_counts("abc");
        assert_eq!(res.matched_char_count, 1);
        assert_eq!(res.tenant.as_ref(), "t2");
        assert_eq!(res.matched_tenants, vec![Arc::clone(&t2)]);
        assert!(local_a.children.is_empty());
        assert_tenant_counts_match(&local);
    }

    // Case 2: empty intermediate `cd{}` above filtered `ef{t1}` prunes bottom-up to empty.
    {
        let local = Arc::new(Tree::new());
        let remote = Tree::new();
        remote.insert_text("ab", "t1");
        remote.insert_text("abcd", "t1");
        remote.insert_text("abcdef", "t1");
        remote.insert_text("ab", "t1");
        remote.evict_by_tenant(&t1, 4 + 2 * NODE_WEIGHT);

        let r_ab = Arc::clone(remote.root.children.get(&'a').unwrap().value());
        let r_cd = Arc::clone(r_ab.children.get(&'c').unwrap().value());
        let r_ef = Arc::clone(r_cd.children.get(&'e').unwrap().value());
        assert!(r_ab.tenant_last_access_time.contains_key("t1"));
        assert!(r_cd.tenant_last_access_time.is_empty());
        assert!(r_ef.tenant_last_access_time.contains_key("t1"));

        local.insert_text("ab", "t1");
        local.insert_text("ab", "t2");
        let local_ab = Arc::clone(local.root.children.get(&'a').unwrap().value());

        let _clear = ClearExtendHookOnDrop;
        {
            let local = Arc::clone(&local);
            let local_ab = Arc::clone(&local_ab);
            BEFORE_CLONE_START_HOOK.with(|cell| {
                *cell.borrow_mut() = Some(Box::new(move || {
                    local.evict_tenant_by_size(2 + NODE_WEIGHT);
                    assert!(!local_ab.tenant_last_access_time.contains_key("t1"));
                }));
            });
        }

        local.merge_tree(&remote);

        let res = local.match_prefix_with_counts("abcdef");
        assert_eq!(res.matched_char_count, 2);
        assert_eq!(res.tenant.as_ref(), "t2");
        assert!(local_ab.children.is_empty());
        assert_tenant_counts_match(&local);
    }
}

#[test]
fn merge_nodes_prunes_ownerless_leaf_under_surviving_prefix() {
    let t2: TenantId = Arc::from("t2");
    let t3: TenantId = Arc::from("t3");

    // Surviving `cd{t2}` must prune newly ownerless child `ef` whose own children were filtered.
    {
        let local = Arc::new(Tree::new());
        let remote = Tree::new();
        remote.insert_text("abcdefgh", "t1");
        remote.insert_text("abcdefzz", "t1");
        remote.insert_text("abcd", "t2");
        remote.insert_text("ab", "t2");

        let r_ab = Arc::clone(remote.root.children.get(&'a').unwrap().value());
        let r_cd = Arc::clone(r_ab.children.get(&'c').unwrap().value());
        let r_ef = Arc::clone(r_cd.children.get(&'e').unwrap().value());
        assert!(r_ef.tenant_last_access_time.contains_key("t1"));
        assert!(!r_ef.tenant_last_access_time.contains_key("t2"));
        assert_eq!(r_ef.children.len(), 2);

        local.insert_text("ab", "t1");
        local.insert_text("ab", "t2");
        let local_ab = Arc::clone(local.root.children.get(&'a').unwrap().value());

        let _clear = ClearExtendHookOnDrop;
        {
            let local = Arc::clone(&local);
            let local_ab = Arc::clone(&local_ab);
            BEFORE_CLONE_START_HOOK.with(|cell| {
                *cell.borrow_mut() = Some(Box::new(move || {
                    local.evict_tenant_by_size(2 + NODE_WEIGHT);
                    assert!(!local_ab.tenant_last_access_time.contains_key("t1"));
                }));
            });
        }

        local.merge_tree(&remote);

        let res = local.match_prefix_with_counts("abcdef");
        assert_eq!(res.matched_char_count, 4);
        assert_eq!(res.tenant.as_ref(), "t2");
        assert_eq!(res.matched_tenants, vec![Arc::clone(&t2)]);
        let local_cd = Arc::clone(local_ab.children.get(&'c').unwrap().value());
        assert!(
            local_cd.children.is_empty(),
            "empty `ef` leaf must be pruned"
        );
        assert_tenant_counts_match(&local);
        local.remove_tenant_all(&t2);
        assert!(local.root.children.is_empty());
        assert_eq!(local.total_char_size(), 0);
    }

    // Non-prefix-closed static gap keeps surviving `ef{t3}` under `cd{}` and reclaims cleanly.
    {
        let local = Arc::new(Tree::new());
        let remote = Tree::new();
        remote.insert_text("ab", "t1");
        remote.insert_text("abcd", "t1");
        remote.insert_text("abcdef", "t1");
        remote.insert_text("abcdef", "t3");
        remote.evict_by_tenant(&t3, 2 + NODE_WEIGHT);

        let r_ab = Arc::clone(remote.root.children.get(&'a').unwrap().value());
        let r_cd = Arc::clone(r_ab.children.get(&'c').unwrap().value());
        let r_ef = Arc::clone(r_cd.children.get(&'e').unwrap().value());
        assert!(!r_ab.tenant_last_access_time.contains_key("t3"));
        assert!(!r_cd.tenant_last_access_time.contains_key("t3"));
        assert!(r_ef.tenant_last_access_time.contains_key("t3"));

        local.insert_text("ab", "t1");
        local.insert_text("ab", "t2");
        let local_ab = Arc::clone(local.root.children.get(&'a').unwrap().value());

        let _clear = ClearExtendHookOnDrop;
        {
            let local = Arc::clone(&local);
            let local_ab = Arc::clone(&local_ab);
            BEFORE_CLONE_START_HOOK.with(|cell| {
                *cell.borrow_mut() = Some(Box::new(move || {
                    local.evict_tenant_by_size(2 + NODE_WEIGHT);
                    assert!(!local_ab.tenant_last_access_time.contains_key("t1"));
                }));
            });
        }

        local.merge_tree(&remote);

        let local_cd = Arc::clone(local_ab.children.get(&'c').unwrap().value());
        assert!(local_cd.tenant_last_access_time.is_empty());
        let local_ef = Arc::clone(local_cd.children.get(&'e').unwrap().value());
        assert!(local_ef.tenant_last_access_time.contains_key("t3"));
        assert_tenant_counts_match(&local);
        local.remove_tenant_all(&t2);
        local.remove_tenant_all(&t3);
        assert!(local.root.children.is_empty());
        assert_eq!(local.total_char_size(), 0);
    }
}

#[test]
fn merge_nodes_lazy_filter_handles_wide_merge_and_deep_static_gaps() {
    {
        let local = Arc::new(Tree::new());
        let remote = Tree::new();
        let tenants: Vec<TenantId> = (0..64).map(|i| Arc::from(format!("wide-t{i}"))).collect();
        for (i, t) in tenants.iter().enumerate() {
            let child = char::from(b'!' + u8::try_from(i).unwrap());
            remote.insert_text("p", t);
            remote.insert_text(&format!("p{child}"), t);
            local.insert_text("p", t);
        }
        let local_p = Arc::clone(local.root.children.get(&'p').unwrap().value());

        let _clear = ClearExtendHookOnDrop;
        {
            let local = Arc::clone(&local);
            let local_p = Arc::clone(&local_p);
            BEFORE_CLONE_START_HOOK.with(|cell| {
                *cell.borrow_mut() = Some(Box::new(move || {
                    local.evict_tenant_by_size(63 * (1 + NODE_WEIGHT));
                    assert!(!local_p.tenant_last_access_time.contains_key("wide-t0"));
                }));
            });
        }

        CLONE_PARENT_PROBES.set(0);
        local.merge_tree(&remote);

        let probes = CLONE_PARENT_PROBES.get();
        assert!(
            (64..=128).contains(&probes),
            "wide merge must probe parent linearly (expected 64..=128, got {probes})"
        );
        assert_eq!(probes, 64);

        assert!(local_p.children.get(&'!').is_none());
        assert_eq!(local_p.children.len(), 63);
        assert_eq!(local.tenant_char_size(&tenants[0]), 0);
        for (i, t) in tenants.iter().enumerate().skip(1) {
            let child = char::from(b'!' + u8::try_from(i).unwrap());
            assert_eq!(
                local.prefix_match_tenant(&format!("p{child}"), t),
                format!("p{child}")
            );
            assert_eq!(local.tenant_char_size(t), 2 + 2 * NODE_WEIGHT);
        }
        assert_tenant_counts_match(&local);
    }

    {
        let local = Arc::new(Tree::new());
        let remote = Tree::new();
        let t1: TenantId = Arc::from("t1");
        let t2: TenantId = Arc::from("t2");

        remote.insert_text("ab", "t1");
        remote.insert_text("abcd", "t1");
        remote.insert_text("abcdef", "t1");
        remote.insert_text("abcdefgh", "t1");
        remote.insert_text("ab", "t1");
        remote.evict_by_tenant(&t1, 4 + 2 * NODE_WEIGHT);

        let r_ab = Arc::clone(remote.root.children.get(&'a').unwrap().value());
        let r_cd = Arc::clone(r_ab.children.get(&'c').unwrap().value());
        let r_ef = Arc::clone(r_cd.children.get(&'e').unwrap().value());
        let r_gh = Arc::clone(r_ef.children.get(&'g').unwrap().value());
        assert!(r_ab.tenant_last_access_time.contains_key("t1"));
        assert!(r_cd.tenant_last_access_time.is_empty());
        assert!(r_ef.tenant_last_access_time.is_empty());
        assert!(r_gh.tenant_last_access_time.contains_key("t1"));

        local.insert_text("ab", "t1");
        local.insert_text("ab", "t2");
        let local_ab = Arc::clone(local.root.children.get(&'a').unwrap().value());

        let _clear = ClearExtendHookOnDrop;
        {
            let local = Arc::clone(&local);
            let local_ab = Arc::clone(&local_ab);
            BEFORE_CLONE_START_HOOK.with(|cell| {
                *cell.borrow_mut() = Some(Box::new(move || {
                    local.evict_tenant_by_size(2 + NODE_WEIGHT);
                    assert!(!local_ab.tenant_last_access_time.contains_key("t1"));
                }));
            });
        }

        local.merge_tree(&remote);

        let res = local.match_prefix_with_counts("abcdefgh");
        assert_eq!(res.matched_char_count, 2);
        assert_eq!(res.tenant.as_ref(), "t2");
        assert!(local_ab.children.is_empty());
        assert_tenant_counts_match(&local);
        local.remove_tenant_all(&t2);
        assert!(local.root.children.is_empty());
        assert_eq!(local.total_char_size(), 0);
    }
}

#[test]
fn merge_nodes_prunes_preexisting_tenantless_chain_under_parent() {
    let t1: TenantId = Arc::from("t1");
    let t2: TenantId = Arc::from("t2");

    // Pre-existing linked tenantless chain on remote must be rejected even when `lost` sees 0 tenants.
    {
        let local = Arc::new(Tree::new());
        let remote = Tree::new();

        remote.insert_text("ab", "t1");
        remote.insert_text("abcd", "t1");
        remote.insert_text("abcdef", "t1");
        remote.insert_text("abcdefgh", "t1");
        remote.insert_text("ab", "t1");
        remote.evict_by_tenant(&t1, 4 + 2 * NODE_WEIGHT);
        remote.evict_by_tenant(&t1, 2 + NODE_WEIGHT);

        let r_ab = Arc::clone(remote.root.children.get(&'a').unwrap().value());
        let r_cd = Arc::clone(r_ab.children.get(&'c').unwrap().value());
        let r_ef = Arc::clone(r_cd.children.get(&'e').unwrap().value());
        let r_gh = Arc::clone(r_ef.children.get(&'g').unwrap().value());
        assert!(r_ab.tenant_last_access_time.contains_key("t1"));
        assert!(r_cd.tenant_last_access_time.is_empty());
        assert!(r_ef.tenant_last_access_time.is_empty());
        assert!(r_gh.tenant_last_access_time.is_empty());

        local.insert_text("ab", "t1");
        local.insert_text("ab", "t2");
        let local_ab = Arc::clone(local.root.children.get(&'a').unwrap().value());

        let _clear = ClearExtendHookOnDrop;
        {
            let local = Arc::clone(&local);
            let local_ab = Arc::clone(&local_ab);
            BEFORE_CLONE_START_HOOK.with(|cell| {
                *cell.borrow_mut() = Some(Box::new(move || {
                    local.evict_tenant_by_size(2 + NODE_WEIGHT);
                    assert!(!local_ab.tenant_last_access_time.contains_key("t1"));
                }));
            });
        }

        CLONE_PARENT_PROBES.set(0);
        local.merge_tree(&remote);

        assert_eq!(CLONE_PARENT_PROBES.get(), 0);
        let res = local.match_prefix_with_counts("abcdefgh");
        assert_eq!(res.matched_char_count, 2);
        assert_eq!(res.tenant.as_ref(), "t2");
        assert!(local_ab.children.is_empty());
        assert_tenant_counts_match(&local);
        local.remove_tenant_all(&t2);
        assert!(local.root.children.is_empty());
        assert_eq!(local.total_char_size(), 0);
    }

    // Tenantless tail below a live cloned edge must also prune bottom-up when no tenant is filtered.
    {
        let local = Tree::new();
        let remote = Tree::new();

        remote.insert_text("ab", "t2");
        remote.insert_text("abcd", "t2");
        remote.insert_text("abcdef", "t1");
        remote.insert_text("abcdefgh", "t1");
        remote.evict_by_tenant(&t1, 0);

        let r_ab = Arc::clone(remote.root.children.get(&'a').unwrap().value());
        let r_cd = Arc::clone(r_ab.children.get(&'c').unwrap().value());
        let r_ef = Arc::clone(r_cd.children.get(&'e').unwrap().value());
        let r_gh = Arc::clone(r_ef.children.get(&'g').unwrap().value());
        assert!(r_cd.tenant_last_access_time.contains_key("t2"));
        assert!(r_ef.tenant_last_access_time.is_empty());
        assert!(r_gh.tenant_last_access_time.is_empty());

        local.insert_text("ab", "t2");
        let local_ab = Arc::clone(local.root.children.get(&'a').unwrap().value());

        local.merge_tree(&remote);

        let res = local.match_prefix_with_counts("abcdefgh");
        assert_eq!(res.matched_char_count, 4);
        assert_eq!(res.tenant.as_ref(), "t2");
        let local_cd = Arc::clone(local_ab.children.get(&'c').unwrap().value());
        assert!(local_cd.children.is_empty());
        assert_tenant_counts_match(&local);
        local.remove_tenant_all(&t2);
        assert!(local.root.children.is_empty());
        assert_eq!(local.total_char_size(), 0);
    }
}

#[test]
fn concurrent_insert_merge_evict_and_purge_match_reachable_chars() {
    let tree = Tree::new();
    let remote = Tree::new();
    let tenants: Vec<String> = (0..10).map(|i| format!("str-stress-t{i}")).collect();
    for (idx, name) in tenants.iter().enumerate() {
        remote.insert_text(&format!("shared_{}_a", idx % 4), name);
        remote.insert_text(&format!("shared_{}_ab", idx % 4), name);
    }

    let start = Barrier::new(6);
    let done = Arc::new(AtomicBool::new(false));

    thread::scope(|scope| {
        let _done_guard = SetFlagOnDrop(Arc::clone(&done));
        let mut writers = Vec::new();
        for worker in 0..3usize {
            let tenants = &tenants;
            let tree = &tree;
            let start = &start;
            writers.push(scope.spawn(move || {
                start.wait();
                for seq in 0..200usize {
                    let name = &tenants[(worker * 3 + seq) % tenants.len()];
                    let prefix = format!("shared_{}_", seq % 4);
                    let text = if seq.is_multiple_of(2) {
                        format!("{prefix}a")
                    } else {
                        format!("{prefix}a_{worker}_{}", seq % 11)
                    };
                    if seq.is_multiple_of(3) {
                        tree.match_and_insert(&text, name);
                    } else {
                        tree.insert_text(&text, name);
                    }
                }
            }));
        }

        writers.push(scope.spawn(|| {
            start.wait();
            for _ in 0..32 {
                tree.merge_tree(&remote);
                thread::yield_now();
            }
        }));

        let size_evictor = scope.spawn(|| {
            start.wait();
            let mut round = 0usize;
            while !done.load(Ordering::Acquire) {
                let budget = if round.is_multiple_of(5) {
                    0
                } else {
                    8 * NODE_WEIGHT
                };
                tree.evict_tenant_by_size(budget);
                round += 1;
                thread::yield_now();
            }
        });

        let purger = scope.spawn(|| {
            start.wait();
            let mut idx = 0usize;
            while !done.load(Ordering::Acquire) {
                let victim: TenantId = Arc::from(tenants[idx % tenants.len()].as_str());
                if idx.is_multiple_of(2) {
                    tree.remove_tenant_all(&victim);
                } else {
                    tree.evict_by_tenant(&victim, NODE_WEIGHT);
                }
                idx += 1;
                thread::yield_now();
            }
        });

        for handle in writers {
            handle.join().expect("writer panicked");
        }
        done.store(true, Ordering::Release);
        size_evictor.join().expect("size_evictor panicked");
        purger.join().expect("purger panicked");
    });

    assert_tenant_counts_match(&tree);
    for name in &tenants {
        let tid: TenantId = Arc::from(name.as_str());
        tree.remove_tenant_all(&tid);
        assert_eq!(tree.tenant_char_size(&tid), 0);
        assert_eq!(reachable_chars(&tree, name), 0);
    }
    assert_eq!(tree.total_char_size(), 0);
    assert_tenant_counts_match(&tree);
}

#[test]
fn eviction_drops_zero_count_when_tenant_is_absent_from_root() {
    let t1 = tenant("t1");
    let t1_key = intern_tenant("t1");

    let tree = Tree::new();
    tree.insert_text("alpha", "t1");
    tree.root.tenant_last_access_time.remove(t1.as_ref());
    tree.evict_by_tenant(&t1, 0);
    assert!(!tree.get_tenant_char_count().contains_key("t1"));
    assert!(!tree.root_tenants.contains(t1_key.slot()));

    let tree = Tree::new();
    tree.insert_text("alpha", "t1");
    tree.root.tenant_last_access_time.remove(t1.as_ref());
    tree.evict_tenant_by_size(0);
    assert!(!tree.get_tenant_char_count().contains_key("t1"));
    assert!(!tree.root_tenants.contains(t1_key.slot()));

    // Concurrent purge finishing between eviction's node removal and count debit.
    let tree = Tree::new();
    tree.insert_text("alpha", "t1");
    let leaf = Arc::clone(tree.root.children.get(&'a').unwrap().value());
    let taken = tree.remove_tenant_from_node(&leaf, &t1);
    tree.remove_tenant_all(&t1);
    assert!(!tree.root.tenant_last_access_time.contains_key("t1"));
    assert_eq!(tree.get_tenant_char_count().get("t1"), Some(&taken));
    tree.sub_tenant_chars(&t1, taken);
    assert!(!tree.get_tenant_char_count().contains_key("t1"));
    assert_eq!(tree.total_char_size(), 0);

    let tree = Tree::new();
    tree.insert_text("alpha", "t1");
    tree.insert_text("bravo", "t1");
    tree.root.tenant_last_access_time.remove(t1.as_ref());
    let one_node = 5 + NODE_WEIGHT;
    tree.evict_by_tenant(&t1, one_node);
    assert_eq!(tree.get_tenant_char_count().get("t1"), Some(&one_node));
    tree.evict_by_tenant(&t1, 0);
    assert!(!tree.get_tenant_char_count().contains_key("t1"));
}

#[test]
fn eviction_keeps_zero_count_while_tenant_stays_on_root() {
    let t1 = tenant("t1");
    let t1_key = intern_tenant("t1");
    let tree = Tree::new();

    tree.insert_text("alpha", "t1");
    tree.evict_by_tenant(&t1, 0);
    assert!(tree.root.tenant_last_access_time.contains_key("t1"));
    assert!(tree.root_tenants.contains(t1_key.slot()));
    assert_eq!(tree.get_tenant_char_count().get("t1"), Some(&0));

    tree.insert_text("alpha", "t1");
    tree.evict_tenant_by_size(0);
    assert!(tree.root.tenant_last_access_time.contains_key("t1"));
    assert!(tree.root_tenants.contains(t1_key.slot()));
    assert_eq!(tree.get_tenant_char_count().get("t1"), Some(&0));
}

#[test]
fn a_restore_keeps_the_count_of_a_node_beside_a_replaced_child() {
    let node = |edge: &str, tenant: &str| SnapshotNode {
        edge: edge.to_string(),
        tenants: vec![(tenant.to_string(), 1)],
        child_count: 0,
    };
    let snap = TreeSnapshot {
        nodes: vec![
            SnapshotNode {
                edge: String::new(),
                tenants: Vec::new(),
                child_count: 3,
            },
            node("abc", "worker-1"),
            node("hello", "worker-1"),
            node("help", "worker-2"),
        ],
    };

    let restored = Tree::from_snapshot(&snap);

    let counts = restored.get_tenant_char_count();
    assert_eq!(counts.get("worker-1"), Some(&(3 + NODE_WEIGHT)));
    assert_eq!(counts, restored.get_used_size_per_tenant());
}

#[path = "interleaving_tests.rs"]
mod interleaving_tests;
#[path = "internal_invariants.rs"]
mod internal_invariants;

#[test]
fn an_idle_eviction_takes_a_tenants_unused_branch_and_leaves_the_shared_prefix() {
    let tree = Tree::new();
    tree.insert_text("system prompt, first", "w1");
    tree.insert_text("system prompt, first", "w2");
    tree.insert_text("system prompt, other", "w1");
    let cutoff = Tree::next_stamp();
    tree.insert_text("system prompt, other", "w1");

    tree.evict_idle(cutoff);

    let sizes = tree.get_used_size_per_tenant();
    assert_eq!(sizes.get("w1"), Some(&(20 + 2 * NODE_WEIGHT)));
    assert_eq!(sizes.get("w2").copied().unwrap_or(0), 0);
    let matched = |text| tree.match_prefix_with_counts(text).matched_char_count;
    assert_eq!(matched("system prompt, other"), 20);
    assert_eq!(matched("system prompt, first"), 15);
}

#[test]
fn an_idle_eviction_drops_the_rest_of_an_edge_a_later_prompt_left() {
    let tree = Tree::new();
    tree.insert_text("system prompt, first", "w1");
    let cutoff = Tree::next_stamp();
    for _ in 0..16 {
        tree.match_prefix_with_counts("system prompt, other");
    }
    for _ in 0..16 {
        tree.match_and_insert_with("system prompt", |_| None);
    }
    tree.match_and_insert("system prompt, other", "w1");

    tree.evict_idle(cutoff);

    assert_eq!(tree.total_char_size(), 20 + 2 * NODE_WEIGHT);
    let matched = |text| tree.match_prefix_with_counts(text).matched_char_count;
    assert_eq!(matched("system prompt, first"), 15);
}

#[test]
fn an_idle_eviction_detaches_a_node_that_no_tenant_stands_on() {
    let tree = Tree::new();
    tree.insert_text("a private prompt", "w1");
    let leaf = Arc::clone(tree.root.children.iter().next().unwrap().value());
    // As a split leaves it that links its prefix while an eviction detaches this node.
    leaf.tenant_last_access_time.clear();

    tree.evict_idle(0);

    assert!(tree.root.children.is_empty());
}

#[test]
fn an_idle_eviction_rules_out_the_tenants_of_a_shared_prefix_in_one_pass() {
    const TENANTS: usize = 64;
    let tree = Tree::new();
    let insert_all = || {
        for i in 0..TENANTS {
            let own = char::from_u32(0x4e00 + i as u32).unwrap();
            tree.insert_text(&format!("system prompt{own}"), &format!("w{i}"));
        }
    };
    insert_all();
    let cutoff = Tree::next_stamp();
    insert_all();
    let size = tree.total_char_size();
    CHILD_TENANT_CHECKS.with(|n| n.set(0));

    tree.evict_idle(cutoff);

    assert_eq!(tree.total_char_size(), size);
    assert_eq!(CHILD_TENANT_CHECKS.with(Cell::get), 0);
}

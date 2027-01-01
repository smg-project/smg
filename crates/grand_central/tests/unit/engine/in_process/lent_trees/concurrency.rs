use std::{
    sync::{
        atomic::{AtomicBool, Ordering},
        mpsc, Arc, Barrier, OnceLock, Weak,
    },
    thread,
    time::{Duration, Instant},
};

use super::*;
use crate::document::{
    routing_settings::RoutingSettings,
    spec::{IndexKind, IndexSpec, PolicySpec},
};

fn base_doc() -> PolicySpec {
    let mut doc = RoutingSettings::default()
        .policy_document()
        .expect("default routing settings document");
    doc.index.clear();
    doc
}

#[derive(Debug, Default)]
struct TestHost {
    said: Mutex<Vec<String>>,
}

impl TestHost {
    fn said(&self) -> Vec<String> {
        self.said.lock().clone()
    }
}

impl TreeHost for TestHost {
    fn hold_to_size(&self, _: &ModelTrees, _: usize, _: Duration) {}
    fn sweep(&self, _: &ModelPlacements, _: Duration, _: Instant) {}
    fn tree_let_go(&self, _: &str, _: LentTree) {}
    fn map_let_go(&self, _: &str) {}
    fn unnamed_key(&self) -> &str {
        "default"
    }
    fn says(&self, word: TreeWord<'_>) {
        self.said.lock().push(format!("{word:?}"));
    }
}

fn tree_spec(max_size: u64, sweep_s: u32) -> IndexSpec {
    IndexSpec {
        kind: IndexKind::Tree,
        ttl_s: None,
        max_size,
        sweep_s,
        ..IndexSpec::default()
    }
}

fn hash_spec(ttl_s: u32, sweep_s: u32) -> IndexSpec {
    IndexSpec {
        kind: IndexKind::Hash,
        ttl_s: Some(ttl_s),
        sweep_s,
        ..IndexSpec::default()
    }
}

fn multi_model_doc(
    generation: u64,
    page: u32,
    size_a: u64,
    size_b: u64,
    ttl_a: u32,
    ttl_b: u32,
) -> PolicySpec {
    let mut doc = base_doc();
    doc.generation = generation;
    doc.view.block_size = Some(page);
    doc.index
        .insert("model-a".to_owned(), tree_spec(size_a, 3_600));
    doc.index
        .insert("model-b".to_owned(), tree_spec(size_b, 3_600));
    doc.index
        .insert("hash-a".to_owned(), hash_spec(ttl_a, 3_600));
    doc.index
        .insert("hash-b".to_owned(), hash_spec(ttl_b, 3_600));
    doc.index
        .insert("hash-c".to_owned(), hash_spec(ttl_a, 7_200));
    doc
}

#[test]
fn warm_readers_proceed_while_stores_and_placements_write_locks_are_held() {
    let doc = multi_model_doc(7, 16, 128, 256, 60, 120);
    let trees = Arc::new(LentTrees::of_document(TestHost::default(), doc, 16));

    // Warm tree stores (including side maps and dated_text_tree) and placement stores.
    let tok_a = trees.token_tree("model-a");
    let tok_b = trees.token_tree("model-b");
    assert_eq!(trees.side_maps(), 0);
    let pre_a = trees.token_tree_of("model-a", Kept::Prefills);
    let dec_a = trees.token_tree_of("model-a", Kept::Decodes);
    let str_a = trees.string_tree("model-a");
    let str_b = trees.string_tree("model-b");
    let dated_a = trees
        .dated_text_tree("model-a")
        .expect("tree index yields dated_text_tree")
        .1;
    let map_a = trees.placement_map("hash-a");
    let map_b = trees.placement_map("hash-b");
    let map_c = trees.placement_map("hash-c");

    // Hold both writer mutexes on the main thread: any lock-acquiring read path deadlocks here.
    let result = thread::scope(|scope| {
        let held_stores = trees.hold_stores();
        let held_placements = trees.placements.lock();
        let (tx, rx) = mpsc::channel();
        for _ in 0..4 {
            let trees = Arc::clone(&trees);
            let tx = tx.clone();
            scope.spawn(move || {
                let res = (
                    trees.token_tree("model-a"),
                    trees.token_tree("model-b"),
                    trees.token_tree_of("model-a", Kept::Prefills),
                    trees.token_tree_of("model-a", Kept::Decodes),
                    trees.string_tree("model-a"),
                    trees.string_tree("model-b"),
                    trees.dated_text_tree("model-a").map(|(_, t)| t),
                    trees.dated_text_tree("hash-a").is_none(),
                    trees.take_sent(|_, _, _| {}),
                    trees.placement_map("hash-a"),
                    trees.placement_map("hash-b"),
                    trees.placement_map("hash-c"),
                    trees.pages_by(16),
                    trees.follows(),
                    trees.side_maps(),
                );
                let _ = tx.send(res);
            });
        }
        drop(tx);
        let mut received = Vec::with_capacity(4);
        let mut timed_out = false;
        for _ in 0..4 {
            match rx.recv_timeout(Duration::from_secs(5)) {
                Ok(item) => received.push(item),
                Err(_) => {
                    timed_out = true;
                    break;
                }
            }
        }
        // Release writer mutexes before returning so any blocked thread unblocks and joins cleanly.
        drop(held_placements);
        drop(held_stores);
        (!timed_out).then_some(received)
    });

    let received = result.expect(
        "warm token_tree/string_tree/dated_text_tree/take_sent/placement_map reads must not block on held store write locks",
    );
    assert_eq!(received.len(), 4);
    for (ta, tb, pa, dca, sa, sb, da, hash_none, dropped, ma, mb, mc, pages16, generation, sides) in
        received
    {
        assert!(Arc::ptr_eq(&ta, &tok_a));
        assert!(Arc::ptr_eq(&tb, &tok_b));
        assert!(Arc::ptr_eq(&pa, &pre_a));
        assert!(Arc::ptr_eq(&dca, &dec_a));
        assert!(Arc::ptr_eq(&sa, &str_a));
        assert!(Arc::ptr_eq(&sb, &str_b));
        assert!(Arc::ptr_eq(
            &da.expect("warm dated_text_tree present"),
            &dated_a
        ));
        assert!(hash_none);
        assert_eq!(dropped, 0);
        assert!(Arc::ptr_eq(&ma, &map_a));
        assert!(Arc::ptr_eq(&mb, &map_b));
        assert!(Arc::ptr_eq(&mc, &map_c));
        assert!(pages16);
        assert_eq!(generation, 7);
        assert_eq!(sides, 2);
    }
}

#[derive(Default)]
struct UnlockProbeHost {
    owner: OnceLock<Weak<LentTrees<Self>>>,
    stores_free_on_key: AtomicBool,
    placements_free_on_key: AtomicBool,
}

impl TreeHost for UnlockProbeHost {
    fn hold_to_size(&self, _: &ModelTrees, _: usize, _: Duration) {}
    fn sweep(&self, _: &ModelPlacements, _: Duration, _: Instant) {}
    fn tree_let_go(&self, _: &str, _: LentTree) {}
    fn map_let_go(&self, _: &str) {}

    fn unnamed_key(&self) -> &str {
        if let Some(owner) = self.owner.get().and_then(Weak::upgrade) {
            self.stores_free_on_key
                .store(owner.stores.try_lock().is_some(), Ordering::Release);
            self.placements_free_on_key
                .store(owner.placements.try_lock().is_some(), Ordering::Release);
        }
        "default"
    }

    fn says(&self, _: TreeWord<'_>) {}
}

#[test]
fn store_locks_are_released_before_tree_and_placement_map_lookup() {
    let fresh = || {
        let trees = Arc::new(LentTrees::of_document(
            UnlockProbeHost::default(),
            base_doc(),
            16,
        ));
        trees
            .host
            .owner
            .set(Arc::downgrade(&trees))
            .expect("set owner once");
        trees
    };

    // Each call runs cold on a fresh owner (directly probing placement_or_insert,
    // tree_store_or_insert, and store_or_insert) and then warm on the same owner.
    let placement_trees = fresh();
    assert!(placement_trees.placements_snap.load().is_empty());
    for pass in ["cold", "warm"] {
        placement_trees
            .host
            .placements_free_on_key
            .store(false, Ordering::Release);
        let _ = placement_trees.placement_map("");
        assert!(
            placement_trees
                .host
                .placements_free_on_key
                .load(Ordering::Acquire),
            "{pass}: placements lock must be released before get_or_new"
        );
        assert_eq!(placement_trees.placements_snap.load().len(), 1);
    }

    let dated_trees = fresh();
    assert!(dated_trees.stores_snap.load().is_empty());
    for pass in ["cold", "warm"] {
        dated_trees
            .host
            .stores_free_on_key
            .store(false, Ordering::Release);
        let _ = dated_trees
            .dated_text_tree("")
            .expect("default index is tree");
        assert!(
            dated_trees.host.stores_free_on_key.load(Ordering::Acquire),
            "{pass}: stores lock must be released before dated_text_tree lookup"
        );
        assert_eq!(dated_trees.stores_snap.load().len(), 1);
    }

    let token_trees = fresh();
    assert!(token_trees.stores_snap.load().is_empty());
    for pass in ["cold", "warm"] {
        token_trees
            .host
            .stores_free_on_key
            .store(false, Ordering::Release);
        let _ = token_trees.token_tree("");
        assert!(
            token_trees.host.stores_free_on_key.load(Ordering::Acquire),
            "{pass}: stores lock must be released before token_tree_or_new"
        );
        assert_eq!(token_trees.stores_snap.load().len(), 1);
    }

    let string_trees = fresh();
    assert!(string_trees.stores_snap.load().is_empty());
    for pass in ["cold", "warm"] {
        string_trees
            .host
            .stores_free_on_key
            .store(false, Ordering::Release);
        let _ = string_trees.string_tree("");
        assert!(
            string_trees.host.stores_free_on_key.load(Ordering::Acquire),
            "{pass}: stores lock must be released before string_tree_or_new"
        );
        assert_eq!(string_trees.stores_snap.load().len(), 1);
    }
}

#[test]
fn slow_path_double_check_reuses_existing_store_and_emits_unheld_words_once() {
    let doc = multi_model_doc(1, 16, 128, 256, 60, 120);
    let trees = LentTrees::of_document(TestHost::default(), doc, 16);

    let tok_a = trees.token_tree("model-a");
    let tok_b = trees.token_tree("model-b");
    let map_a = trees.placement_map("hash-a");
    let map_b = trees.placement_map("hash-b");
    let map_c = trees.placement_map("hash-c");

    // Direct slow-path calls with existing stores must match the exact store and not duplicate.
    let view_b = trees.store_or_insert("model-b");
    assert_eq!(trees.stores.lock().len(), 2);
    assert!(Arc::ptr_eq(
        &view_b.trees.token_tree_or_new("model-b"),
        &tok_b
    ));
    assert!(!Arc::ptr_eq(
        &view_b.trees.token_tree_or_new("model-a"),
        &tok_a
    ));

    let dated_b = trees
        .tree_store_or_insert("model-b")
        .expect("tree index matches existing store");
    assert_eq!(trees.stores.lock().len(), 2);
    assert!(Arc::ptr_eq(&dated_b.trees, &view_b.trees));
    assert!(trees.tree_store_or_insert("hash-a").is_none());
    assert_eq!(trees.stores.lock().len(), 2);

    let (maps_b, unswept) = trees.placement_or_insert("hash-b");
    assert!(unswept.is_none());
    assert_eq!(trees.placements.lock().len(), 3);
    assert!(Arc::ptr_eq(&maps_b.get_or_new("hash-b"), &map_b));
    assert!(!Arc::ptr_eq(&maps_b.get_or_new("hash-a"), &map_a));

    let (maps_c, unswept_c) = trees.placement_or_insert("hash-c");
    assert!(unswept_c.is_none());
    assert_eq!(trees.placements.lock().len(), 3);
    assert!(Arc::ptr_eq(&maps_c.get_or_new("hash-c"), &map_c));
    assert!(!Arc::ptr_eq(&maps_c.get_or_new("hash-a"), &map_a));

    // Concurrent cold race on unheld tree & unswept placement stores emits each word exactly once.
    let mut unsaid_doc = base_doc();
    unsaid_doc
        .index
        .insert("unheld".to_owned(), tree_spec(128, u32::MAX));
    unsaid_doc
        .index
        .insert("unswept".to_owned(), hash_spec(60, u32::MAX));
    let racing = Arc::new(LentTrees::of_document(TestHost::default(), unsaid_doc, 16));
    let start = Arc::new(Barrier::new(8));
    thread::scope(|scope| {
        for _ in 0..8 {
            let racing = Arc::clone(&racing);
            let start = Arc::clone(&start);
            scope.spawn(move || {
                start.wait();
                let _ = racing.token_tree("unheld");
                let _ = racing.placement_map("unswept");
            });
        }
    });
    assert_eq!(racing.stores.lock().len(), 1);
    assert_eq!(racing.placements.lock().len(), 1);
    let words = racing.host.said();
    assert_eq!(
        words.iter().filter(|w| w.starts_with("NoSizePass")).count(),
        1,
        "NoSizePass must be emitted once across 8 racing threads: {words:?}"
    );
    assert_eq!(
        words.iter().filter(|w| w.starts_with("NoSweep")).count(),
        1,
        "NoSweep must be emitted once across 8 racing threads: {words:?}"
    );

    // Warm fast path still emits NoSizePass once when string_tree created the store first.
    let mut str_first_doc = base_doc();
    str_first_doc
        .index
        .insert("str-first".to_owned(), tree_spec(128, u32::MAX));
    let str_first = LentTrees::of_document(TestHost::default(), str_first_doc, 16);
    let _ = str_first.string_tree("str-first");
    assert!(str_first.host.said().is_empty());
    let _ = str_first.token_tree("str-first");
    let _ = str_first.token_tree("str-first");
    assert_eq!(
        str_first
            .host
            .said()
            .iter()
            .filter(|w| w.starts_with("NoSizePass"))
            .count(),
        1,
        "warm token_tree path must emit NoSizePass once when string_tree created the store"
    );
}

#[test]
fn concurrent_follow_retire_forget_and_readers_leave_no_deadlock_or_zombie_stores() {
    let spec_a = multi_model_doc(1, 16, 128, 256, 60, 120);
    let spec_b = multi_model_doc(2, 32, 512, 1024, 90, 180);
    let trees = Arc::new(LentTrees::of_document(
        TestHost::default(),
        spec_a.clone(),
        16,
    ));
    let stop = Arc::new(AtomicBool::new(false));
    let start = Arc::new(Barrier::new(8));

    let (done_tx, done_rx) = mpsc::channel();
    let stress = {
        let trees = Arc::clone(&trees);
        let stop = Arc::clone(&stop);
        let start = Arc::clone(&start);
        thread::spawn(move || {
            thread::scope(|scope| {
                // 6 concurrent reader threads across token, side, string, dated_text, and placement lookups.
                for tid in 0..6usize {
                    let trees = Arc::clone(&trees);
                    let stop = Arc::clone(&stop);
                    let start = Arc::clone(&start);
                    scope.spawn(move || {
                        start.wait();
                        let mut i = tid;
                        while !stop.load(Ordering::Relaxed) {
                            let m = if i % 2 == 0 { "model-a" } else { "model-b" };
                            let h = if i % 2 == 0 { "hash-a" } else { "hash-b" };
                            let _ = trees.token_tree(m);
                            let _ = trees.token_tree_of(
                                m,
                                if i % 3 == 0 {
                                    Kept::Prefills
                                } else {
                                    Kept::Decodes
                                },
                            );
                            let _ = trees.string_tree(m);
                            let _ = trees.dated_text_tree(m);
                            let _ = trees.placement_map(h);
                            let _ = trees.pages_by(16);
                            i = i.wrapping_add(1);
                        }
                    });
                }

                // 1 purger/drainer thread removing workers and taking sent prompts concurrently.
                {
                    let trees = Arc::clone(&trees);
                    let stop = Arc::clone(&stop);
                    let start = Arc::clone(&start);
                    scope.spawn(move || {
                        start.wait();
                        while !stop.load(Ordering::Relaxed) {
                            trees.forget_workers(&["http://w0:8000"]);
                            let _ = trees.take_sent(|_, _, _| {});
                        }
                    });
                }

                // 1 reloader thread alternating follow() + retire(); round 23 settles on spec_a.
                {
                    let trees = Arc::clone(&trees);
                    let stop = Arc::clone(&stop);
                    let start = Arc::clone(&start);
                    let (spec_a, spec_b) = (spec_a.clone(), spec_b.clone());
                    scope.spawn(move || {
                        start.wait();
                        for round in 0..24u64 {
                            let next = if round % 2 == 0 {
                                spec_b.clone()
                            } else {
                                spec_a.clone()
                            };
                            let prev = trees.follow(next);
                            assert!(prev.generation == 1 || prev.generation == 2);
                            trees.retire();
                        }
                        while trees.stores_snap.load().is_empty()
                            || trees.placements_snap.load().is_empty()
                        {
                            thread::yield_now();
                        }
                        stop.store(true, Ordering::Release);
                    });
                }
            });
            let _ = done_tx.send(());
        })
    };

    done_rx
        .recv_timeout(Duration::from_secs(30))
        .expect("concurrent follow/retire/forget/readers stress deadlocked");
    stress.join().expect("stress worker thread panicked");

    // Round 23 followed and retired spec_a: snapshots must match writer vectors with only spec_a stores.
    let default_ttl = IndexSpec::default().ttl_seconds();
    {
        let stores = trees.stores.lock();
        let snap_stores = trees.stores_snap.load();
        assert!(
            !stores.is_empty(),
            "readers must populate spec_a tree stores"
        );
        assert_eq!(snap_stores.len(), stores.len());
        assert!(
            stores
                .iter()
                .zip(snap_stores.iter())
                .all(|(s, v)| Arc::ptr_eq(&s.view, v)),
            "stores_snap must point to the exact views held by stores"
        );
        assert!(
            snap_stores.iter().all(|s| s.page == 16),
            "no retired spec_b (page 32) tree store may survive"
        );
    }
    {
        let placements = trees.placements.lock();
        let snap_placements = trees.placements_snap.load();
        assert!(
            !placements.is_empty(),
            "readers must populate spec_a placement stores"
        );
        assert_eq!(snap_placements.len(), placements.len());
        assert!(
            placements
                .iter()
                .zip(snap_placements.iter())
                .all(|(s, v)| Arc::ptr_eq(&s.view, v)),
            "placements_snap must point to the exact views held by placements"
        );
        assert!(
            snap_placements
                .iter()
                .all(|p| p.ttl_s == 60 || p.ttl_s == 120 || p.ttl_s == default_ttl),
            "no retired spec_b (ttl 90/180) placement store may survive"
        );
    }
}

#[test]
fn apply_repair_skips_elapsed_ages_when_either_sweep_or_ttl_is_unbounded() {
    for (sweep_s, ttl_s, expect_undated) in [
        (u32::MAX, Some(60), true),
        (60, Some(u32::MAX), true),
        (60, Some(60), false),
    ] {
        let mut doc = base_doc();
        doc.index.insert(
            "m".into(),
            IndexSpec {
                kind: IndexKind::Tree,
                sweep_s,
                ttl_s,
                ..IndexSpec::default()
            },
        );
        let trees = LentTrees::of_document(TestHost::default(), doc, 16);
        let applied = trees.apply_repair(
            "m",
            [
                ("unaged", [("http://w1", None)]),
                ("zero-age", [("http://w1", Some(0))]),
            ],
            |_| true,
        );
        assert_eq!(applied, 2);
        let (_, tree) = trees.dated_text_tree("m").expect("dated tree");
        let stamp_of = |path: &str| {
            tree.iter_entries()
                .find(|(p, _)| p == path)
                .map(|(_, ts)| ts[0].1)
                .expect("entry present")
        };
        let (ts_none, ts_zero) = (stamp_of("unaged"), stamp_of("zero-age"));
        assert_eq!(
            ts_zero >= ts_none,
            expect_undated,
            "sweep_s={sweep_s}, ttl_s={ttl_s:?}: ts_none={ts_none}, ts_zero={ts_zero}"
        );
    }
}

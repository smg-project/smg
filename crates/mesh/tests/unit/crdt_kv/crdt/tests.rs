use std::{
    sync::{
        atomic::{AtomicUsize, Ordering},
        Arc, Weak,
    },
    time::Duration,
};

use super::*;
use crate::crdt_kv::{engine::NamespaceCrdtEngine, epoch_max_wins::encode};

struct StubEngine {
    len: usize,
    gen: u64,
    gc_removed: usize,
    len_calls: AtomicUsize,
    max_strong_count: AtomicUsize,
    self_weak: Weak<Self>,
}

impl StubEngine {
    fn new(len: usize, gen: u64, gc_removed: usize) -> Arc<Self> {
        Arc::new_cyclic(|weak| Self {
            len,
            gen,
            gc_removed,
            len_calls: AtomicUsize::new(0),
            max_strong_count: AtomicUsize::new(0),
            self_weak: weak.clone(),
        })
    }

    fn observe_refcount(&self) {
        self.max_strong_count
            .fetch_max(self.self_weak.strong_count(), Ordering::Relaxed);
    }
}

impl NamespaceCrdtEngine for StubEngine {
    fn put_local(&self, _: &str, _: Vec<u8>) -> Option<Vec<u8>> {
        None
    }
    fn delete_local(&self, _: &str) -> Option<Vec<u8>> {
        None
    }
    fn get(&self, _: &str) -> Option<Vec<u8>> {
        None
    }
    fn contains_key(&self, _: &str) -> bool {
        false
    }
    fn keys(&self) -> Vec<String> {
        Vec::new()
    }
    fn len(&self) -> usize {
        self.observe_refcount();
        self.len_calls.fetch_add(1, Ordering::Relaxed);
        self.len
    }
    fn generation(&self) -> u64 {
        self.observe_refcount();
        self.gen
    }
    fn op_generation(&self) -> u64 {
        self.gen
    }
    fn export_ops(&self) -> Vec<Operation> {
        Vec::new()
    }
    fn apply_remote_ops(&self, _: Vec<Operation>) -> Vec<CrdtChange> {
        Vec::new()
    }
    fn gc_tombstones(&self, _: Duration) -> usize {
        self.observe_refcount();
        self.gc_removed
    }
}

fn map_with_stubs(default: Arc<StubEngine>, registered: Vec<(&str, Arc<StubEngine>)>) -> CrdtOrMap {
    let table: Vec<(String, EngineHandle)> = registered
        .into_iter()
        .map(|(p, e)| (p.to_owned(), e as EngineHandle))
        .collect();
    CrdtOrMap {
        engines: Arc::new(RwLock::new(Arc::from(table))),
        default_engine: default,
        clock: Arc::new(LamportClock::new()),
        replica_id: ReplicaId::new(),
        op_snapshot: Arc::new(RwLock::new(None)),
    }
}

#[test]
fn generation_wraps_across_engines_and_reads_skip_engine_arc_clones() {
    let default_stub = StubEngine::new(2, u64::MAX - 3, 2);
    let prefix_a = StubEngine::new(3, 10, 4);
    let prefix_b = StubEngine::new(5, 7, 1);
    let map = map_with_stubs(
        Arc::clone(&default_stub),
        vec![("a:", Arc::clone(&prefix_a)), ("b:", Arc::clone(&prefix_b))],
    );

    assert_eq!(map.generation(), 13);
    assert_eq!(map.len(), 10);
    assert!(!map.is_empty());
    assert_eq!(map.gc_tombstones_with_grace(Duration::ZERO), 7);

    // Each stub is held only by this test + the map (strong_count == 2), never cloned into a Vec.
    for (label, stub) in [
        ("default", &default_stub),
        ("a:", &prefix_a),
        ("b:", &prefix_b),
    ] {
        assert_eq!(
            stub.max_strong_count.load(Ordering::Relaxed),
            2,
            "{label}: engine Arc must not be cloned during read/gc traversal"
        );
    }
}

#[test]
fn is_empty_short_circuits_on_first_non_empty_engine() {
    // Non-empty default engine skips registered engines completely.
    let def_non_empty = StubEngine::new(1, 0, 0);
    let reg_a = StubEngine::new(0, 0, 0);
    let reg_b = StubEngine::new(2, 0, 0);
    let map1 = map_with_stubs(
        Arc::clone(&def_non_empty),
        vec![("a:", Arc::clone(&reg_a)), ("b:", Arc::clone(&reg_b))],
    );
    assert!(!map1.is_empty());
    assert_eq!(def_non_empty.len_calls.load(Ordering::Relaxed), 1);
    assert_eq!(reg_a.len_calls.load(Ordering::Relaxed), 0);
    assert_eq!(reg_b.len_calls.load(Ordering::Relaxed), 0);

    // Empty default engine stops at the first non-empty registered engine.
    let def_empty = StubEngine::new(0, 0, 0);
    let reg_first = StubEngine::new(3, 0, 0);
    let reg_second = StubEngine::new(4, 0, 0);
    let map2 = map_with_stubs(
        Arc::clone(&def_empty),
        vec![
            ("a:", Arc::clone(&reg_first)),
            ("b:", Arc::clone(&reg_second)),
        ],
    );
    assert!(!map2.is_empty());
    assert_eq!(def_empty.len_calls.load(Ordering::Relaxed), 1);
    assert_eq!(reg_first.len_calls.load(Ordering::Relaxed), 1);
    assert_eq!(reg_second.len_calls.load(Ordering::Relaxed), 0);

    // All empty visits every engine and returns true.
    let def_zero = StubEngine::new(0, 0, 0);
    let reg_zero = StubEngine::new(0, 0, 0);
    let map3 = map_with_stubs(Arc::clone(&def_zero), vec![("a:", Arc::clone(&reg_zero))]);
    assert!(map3.is_empty());
    assert_eq!(def_zero.len_calls.load(Ordering::Relaxed), 1);
    assert_eq!(reg_zero.len_calls.load(Ordering::Relaxed), 1);
}

#[test]
fn multi_prefix_engines_preserve_generation_len_empty_keys_all_log_and_gc() {
    let map = CrdtOrMap::new();
    map.register_merge_strategy("lww:".to_owned(), MergeStrategy::LastWriterWins);
    map.register_merge_strategy("rl:".to_owned(), MergeStrategy::EpochMaxWins);

    assert!(map.is_empty());
    assert_eq!(map.len(), 0);
    assert_eq!(map.generation(), 0);

    // Only registered prefix populated -> non-empty, len == 1, generation > 0.
    let rl_val = encode(1, 42).to_vec();
    map.insert("rl:t1".to_owned(), rl_val.clone());
    assert!(!map.is_empty());
    assert_eq!(map.len(), 1);
    let gen1 = map.generation();
    assert!(gen1 > 0);

    // Populate second registered prefix and default engine.
    map.insert("lww:k1".to_owned(), b"v1".to_vec());
    map.insert("default_k".to_owned(), b"dv".to_vec());
    assert!(!map.is_empty());
    assert_eq!(map.len(), 3);
    let gen3 = map.generation();
    assert!(gen3 > gen1);

    let mut keys = map.keys();
    keys.sort();
    assert_eq!(keys, vec!["default_k", "lww:k1", "rl:t1"]);

    let all = map.all();
    assert_eq!(all.len(), 3);
    assert_eq!(all.get("default_k").map(Vec::as_slice), Some(&b"dv"[..]));
    assert_eq!(all.get("lww:k1").map(Vec::as_slice), Some(&b"v1"[..]));
    assert_eq!(all.get("rl:t1"), map.get("rl:t1").as_ref());
    assert!(all.contains_key("rl:t1"));
    assert_eq!(map.get_operation_log().len(), 3);

    // Delete across multiple LWW engines and verify gc_tombstones_with_grace removes >= 2.
    assert_eq!(map.remove("default_k"), Some(b"dv".to_vec()));
    assert_eq!(map.remove("lww:k1"), Some(b"v1".to_vec()));
    assert_eq!(map.len(), 1);
    assert!(!map.is_empty());
    assert_eq!(map.gc_tombstones_with_grace(Duration::ZERO), 2);
    assert_eq!(map.gc_tombstones_with_grace(Duration::ZERO), 0);

    // Default-only non-empty check: only default engine has a key.
    let map_def = CrdtOrMap::new();
    map_def.register_merge_strategy("lww:".to_owned(), MergeStrategy::LastWriterWins);
    map_def.insert("plain".to_owned(), b"x".to_vec());
    assert!(!map_def.is_empty());
    assert_eq!(map_def.len(), 1);
    assert!(map_def.generation() > 0);
}

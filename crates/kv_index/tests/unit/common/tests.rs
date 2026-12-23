use std::{
    collections::HashSet,
    hash::BuildHasher,
    sync::{
        atomic::{AtomicBool, AtomicUsize, Ordering},
        Arc,
    },
    thread,
};

use rustc_hash::FxBuildHasher;

use super::{
    credit_size_row, ensure_root_rows, intern_tenant, InternedTenant, SizeKey, SizeMap,
    TenantBitset, TenantHashBuilder, TenantId, TenantMap, WalkPath, BITSET_INLINE_SLOTS,
    BITSET_OVERFLOW_CHUNK_WORDS, BITSET_OVERFLOW_DIR, TENANT_ROW_WRITES, WALK_PATH_INLINE,
};
use crate::{token_tree::PAGE_SIZE, TokenTree, Tree};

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

    fn wait(&self, round: usize) -> bool {
        let target = (round + 1) * self.threads;
        self.ready.fetch_add(1, Ordering::AcqRel);
        let mut spins = 0_u8;
        while self.ready.load(Ordering::Acquire) < target {
            if self.aborted.load(Ordering::Acquire) {
                return false;
            }
            if cfg!(miri) || spins >= 64 {
                thread::yield_now();
            } else {
                spins += 1;
                std::hint::spin_loop();
            }
        }
        !self.aborted.load(Ordering::Acquire)
    }
}

#[test]
fn the_pool_holds_one_key_a_name() {
    let first = intern_tenant("http://one-key-a-name:8000");
    let again = intern_tenant("http://one-key-a-name:8000");
    let other = intern_tenant("http://one-key-a-name:8001");
    assert!(first == again);
    assert!(Arc::ptr_eq(&first, &again), "one handle a name");
    assert!(first != other);
    let handle: TenantId = again.into();
    assert!(Arc::ptr_eq(&handle, &first));
    assert_eq!(handle.as_ref(), "http://one-key-a-name:8000");
}

#[test]
fn concurrent_first_sight_intern_returns_one_key() {
    const THREADS: usize = 8;
    const ROUNDS: usize = if cfg!(miri) { 4 } else { 64 };

    let names: Vec<String> = (0..ROUNDS)
        .map(|round| format!("http://concurrent-first-sight-{round}:8000"))
        .collect();
    let rendezvous = Rendezvous::new(THREADS);

    let per_thread: Vec<Vec<_>> = thread::scope(|scope| {
        let _abort = rendezvous.abort_guard();
        let handles: Vec<_> = (0..THREADS)
            .map(|_| {
                let names = &names;
                let rendezvous = &rendezvous;
                scope.spawn(move || {
                    let _abort = rendezvous.abort_guard();
                    let mut keys = Vec::with_capacity(ROUNDS);
                    for (round, name) in names.iter().enumerate() {
                        if !rendezvous.wait(round) {
                            break;
                        }
                        keys.push(intern_tenant(name));
                    }
                    keys
                })
            })
            .collect();
        handles
            .into_iter()
            .map(|handle| handle.join().expect("intern racer panicked"))
            .collect()
    });

    for (round, name) in names.iter().enumerate() {
        let first = &per_thread[0][round];
        assert_eq!(first.as_ref(), name);
        for thread_keys in &per_thread[1..] {
            let key = &thread_keys[round];
            assert!(key == first, "{name}: one key per name");
            assert!(Arc::ptr_eq(key, first), "{name}: one handle per name");
            assert_eq!(key.slot(), first.slot(), "{name}: one slot per name");
        }
    }
    assert!(per_thread[0][0] != per_thread[0][1]);
    assert_ne!(per_thread[0][0].slot(), per_thread[0][1].slot());
}

#[test]
fn the_pools_entry_fills_its_64_bytes() {
    assert_eq!(align_of::<InternedTenant>(), 64);
    assert_eq!(size_of::<InternedTenant>(), 64);
}

#[test]
fn a_key_hashes_as_its_name() {
    let maps = TenantHashBuilder::default();
    for name in [
        "",
        "w",
        "worker-7",
        "http://worker-0000000000000000000000000000000000017:8000",
    ] {
        let key = intern_tenant(name);
        let by_key = maps.hash_one(&key);
        assert_eq!(by_key, maps.hash_one(name), "{name:?} by name");
        let own: TenantId = Arc::from(name);
        assert_eq!(by_key, maps.hash_one(&own), "{name:?} by a caller's handle");
        assert_eq!(
            by_key,
            FxBuildHasher.hash_one(name),
            "{name:?} under FxBuildHasher"
        );
    }
}

#[test]
fn a_tenant_map_finds_a_key_by_handle_and_by_name() {
    let name = "http://by-handle-and-by-name:8000";
    let map: TenantMap<u64> = TenantMap::with_hasher(TenantHashBuilder::default());
    let key = intern_tenant(name);
    let absent = intern_tenant("http://by-handle-and-by-name:8001");
    let own: TenantId = Arc::from(name);
    assert!(!Arc::ptr_eq(&own, &key));
    map.insert(key.clone(), 7);

    assert_eq!(map.get(&key).map(|stamp| *stamp), Some(7));
    assert_eq!(map.get(name).map(|stamp| *stamp), Some(7));
    assert_eq!(map.get(&own).map(|stamp| *stamp), Some(7));
    assert!(!map.contains_key(&absent));
    assert!(!map.contains_key("http://by-handle-and-by-name:8001"));

    *map.get_mut(&own).expect("by a caller's handle") = 8;
    assert_eq!(map.get(&key).map(|stamp| *stamp), Some(8));
    assert_eq!(map.remove(name).map(|(_, stamp)| stamp), Some(8));
    assert!(map.is_empty());
}

#[test]
fn the_trees_take_a_callers_own_handle() {
    let name = "http://callers-own-handle:8000";
    let own: TenantId = Arc::from(name);
    assert!(!Arc::ptr_eq(&own, &intern_tenant(name)));

    let tokens: Vec<u32> = (0..4 * PAGE_SIZE as u32).collect();
    let token_tree = TokenTree::new();
    token_tree.insert_tokens(&tokens, name);
    assert_eq!(token_tree.tenant_token_size(&own), tokens.len());
    token_tree.evict_tenant(&own, 0);
    assert_eq!(token_tree.tenant_token_size(&own), 0);
    token_tree.insert_tokens(&tokens, name);
    token_tree.remove_tenant_all(&own);
    assert!(token_tree.get_tenant_token_counts().is_empty());

    let string_tree = Tree::new();
    string_tree.insert_text("a prompt the tenant holds", name);
    let held = string_tree.tenant_char_size(&own);
    assert!(held > 0);
    assert_eq!(held, string_tree.tenant_char_size(&intern_tenant(name)));
    string_tree.evict_by_tenant(&own, 0);
    assert_eq!(string_tree.tenant_char_size(&own), 0);
    string_tree.insert_text("a prompt the tenant holds", name);
    string_tree.remove_tenant_all(&own);
    assert!(string_tree.get_tenant_char_count().is_empty());
}

#[test]
fn a_size_row_is_found_by_key_by_handle_and_by_name() {
    let name = "http://size-row-by-handle:8000";
    let rows = SizeMap::with_hasher(TenantHashBuilder::default());
    let key = intern_tenant(name);
    let absent = intern_tenant("http://size-row-by-handle:8001");
    let own: TenantId = Arc::from(name);
    assert!(!Arc::ptr_eq(&own, &key));
    rows.insert(SizeKey::from(key.clone()), 7);

    assert_eq!(rows.get(&key).map(|size| *size), Some(7));
    assert_eq!(rows.get(name).map(|size| *size), Some(7));
    assert_eq!(rows.get(&own).map(|size| *size), Some(7));
    assert!(!rows.contains_key(&absent));
    assert!(!rows.contains_key("http://size-row-by-handle:8001"));

    assert_eq!(size_of::<SizeKey>(), 3 * size_of::<usize>());
    let row = rows.get(&own).expect("by a caller's handle");
    assert!(row.key().key == key);
    assert!(Arc::ptr_eq(&row.key().id, &key), "the pool's handle");
    assert_eq!(row.key().to_string(), name);
    drop(row);

    *rows.get_mut(name).expect("by name") = 8;
    assert_eq!(rows.remove(&own).map(|(_, size)| size), Some(8));
    assert!(rows.is_empty());
}

#[test]
fn a_size_rows_key_hashes_as_its_name() {
    let maps = TenantHashBuilder::default();
    for name in ["", "w", "worker-7", "http://worker-17:8000"] {
        let key = intern_tenant(name);
        let row = SizeKey::from(key.clone());
        assert_eq!(maps.hash_one(&row), maps.hash_one(&key), "{name:?} by key");
        assert_eq!(maps.hash_one(&row), maps.hash_one(name), "{name:?} by name");
        assert_eq!(
            maps.hash_one(&row),
            FxBuildHasher.hash_one(name),
            "{name:?} under FxBuildHasher"
        );
    }
}

#[test]
fn tenant_key_and_size_key_debug_and_equality() {
    let name_a = "http://key-debug-eq:8000";
    let name_b = "http://key-debug-eq:8001";
    let key_a = intern_tenant(name_a);
    let key_b = intern_tenant(name_b);
    let size_a1 = SizeKey::from(key_a.clone());
    let size_a2 = SizeKey::from(intern_tenant(name_a));
    let size_b = SizeKey::from(key_b.clone());

    assert_eq!(format!("{key_a:?}"), format!("{name_a:?}"));
    assert_eq!(format!("{size_a1:?}"), format!("{name_a:?}"));
    assert_eq!(size_a1, size_a2);
    assert_ne!(size_a1, size_b);
}

#[test]
fn colliding_keys_stay_distinct_in_tenant_and_size_maps() {
    let hasher = TenantHashBuilder::default();
    let name_a = "http://h2-collide-0:8000";
    let hash_a = hasher.hash_one(name_a);
    let name_b = (1_u32..)
        .map(|i| format!("http://h2-collide-{i}:8000"))
        .find(|cand| {
            let h = hasher.hash_one(cand.as_str());
            (h >> 55) == (hash_a >> 55) && (h & 0xf) == (hash_a & 0xf)
        })
        .expect("collision on top 9 bits (H2 + 4-shard index) and low 4 bucket bits");

    let key_a = intern_tenant(name_a);
    let key_b = intern_tenant(&name_b);
    let tenants: TenantMap<u64> =
        TenantMap::with_hasher_and_shard_amount(TenantHashBuilder::default(), 4);
    tenants.insert(key_a.clone(), 11);
    tenants.insert(key_b.clone(), 22);
    assert_eq!(tenants.len(), 2);
    assert_eq!(tenants.get(&key_a).map(|v| *v), Some(11));
    assert_eq!(tenants.get(&key_b).map(|v| *v), Some(22));

    let sizes: SizeMap = SizeMap::with_hasher_and_shard_amount(TenantHashBuilder::default(), 4);
    sizes.insert(SizeKey::from(key_a.clone()), 33);
    sizes.insert(SizeKey::from(key_b.clone()), 44);
    assert_eq!(sizes.len(), 2);
    assert_eq!(sizes.get(&key_a).map(|v| *v), Some(33));
    assert_eq!(sizes.get(&key_b).map(|v| *v), Some(44));
    assert_eq!(sizes.get(name_a).map(|v| *v), Some(33));
    assert_eq!(sizes.get(name_b.as_str()).map(|v| *v), Some(44));
}

#[test]
fn credit_size_row_accumulates_under_concurrent_first_insert() {
    const THREADS: usize = 4;
    const ROUNDS: usize = 512;
    const DELTA: usize = 3;

    let key = intern_tenant("http://credit-race:8000");
    let maps: Vec<SizeMap> = (0..ROUNDS)
        .map(|_| SizeMap::with_hasher_and_shard_amount(TenantHashBuilder::default(), 4))
        .collect();
    let rendezvous = Rendezvous::new(THREADS);

    thread::scope(|scope| {
        let _abort = rendezvous.abort_guard();
        for _ in 0..THREADS {
            let key = key.clone();
            let maps = &maps;
            let rendezvous = &rendezvous;
            scope.spawn(move || {
                let _abort = rendezvous.abort_guard();
                for (round, map) in maps.iter().enumerate() {
                    if !rendezvous.wait(round) {
                        return;
                    }
                    credit_size_row(map, &key, DELTA);
                }
            });
        }
    });

    for map in &maps {
        assert_eq!(map.get(&key).map(|v| *v), Some(THREADS * DELTA));
    }
}

#[test]
fn intern_tenant_assigns_unique_dense_slots_and_size_key_matches() {
    let mut seen = HashSet::new();
    let mut saw_overflow = false;
    for i in 0..80_usize {
        let name = format!("http://dense-slot-{i}:8000");
        let first = intern_tenant(&name);
        let again = intern_tenant(&name);
        assert_eq!(first.slot(), again.slot());
        assert!(seen.insert(first.slot()));
        assert_eq!(SizeKey::from(first.clone()).slot(), first.slot());
        if first.slot() >= BITSET_INLINE_SLOTS {
            saw_overflow = true;
        }
    }
    assert_eq!(seen.len(), 80);
    assert!(saw_overflow);
}

#[test]
fn tenant_bitset_inline_overflow_bounds_clear_and_debug() {
    let max_valid: u32 =
        BITSET_INLINE_SLOTS + (BITSET_OVERFLOW_DIR * BITSET_OVERFLOW_CHUNK_WORDS * 64) as u32 - 1;
    let first_oob = max_valid + 1;
    let bitset = TenantBitset::new();

    assert!(format!("{bitset:?}").contains("TenantBitset"));
    for slot in [
        0,
        1,
        63,
        64,
        65,
        128,
        1088,
        1285,
        max_valid,
        first_oob,
        u32::MAX,
    ] {
        assert!(!bitset.contains(slot));
    }

    bitset.insert(0);
    bitset.insert(1);
    bitset.insert(63);
    assert!(bitset.contains(0));
    assert!(bitset.contains(1));
    assert!(!bitset.contains(2));
    assert!(bitset.contains(63));
    assert!(!bitset.contains(64));

    bitset.remove(0);
    assert!(!bitset.contains(0));
    assert!(bitset.contains(1));
    assert!(bitset.contains(63));
    bitset.remove(1);
    assert!(!bitset.contains(1));
    assert!(bitset.contains(63));

    bitset.insert(64);
    assert!(bitset.contains(64));
    assert!(!bitset.contains(0));
    assert!(!bitset.contains(65));

    bitset.insert(0);
    bitset.remove(64);
    assert!(!bitset.contains(64));
    assert!(bitset.contains(0));

    let overflow_slots = [64, 65, 127, 128, 1088, 1285, max_valid];
    for &slot in &overflow_slots {
        bitset.insert(slot);
        assert!(bitset.contains(slot));
        assert!(!bitset.contains(slot + 1));
    }
    bitset.remove(64);
    assert!(!bitset.contains(64));
    assert!(bitset.contains(65));

    bitset.insert(1286);
    bitset.remove(1285);
    assert!(!bitset.contains(1285));
    assert!(bitset.contains(1286));
    assert!(bitset.contains(1088));

    bitset.remove(max_valid);
    assert!(!bitset.contains(max_valid));
    bitset.insert(max_valid);
    assert!(bitset.contains(max_valid));

    for oob in [first_oob, u32::MAX] {
        bitset.insert(oob);
        assert!(!bitset.contains(oob));
        bitset.remove(oob);
        assert!(!bitset.contains(oob));
    }

    bitset.clear();
    for slot in [0, 1, 63, 64, 65, 127, 128, 1088, 1285, 1286, max_valid] {
        assert!(!bitset.contains(slot));
    }
    bitset.insert(0);
    bitset.insert(1285);
    assert!(bitset.contains(0));
    assert!(bitset.contains(1285));

    let single_chunk = TenantBitset::new();
    single_chunk.insert(1285);
    assert!(single_chunk.contains(1285));
    single_chunk.clear();
    assert!(!single_chunk.contains(1285));
}

#[test]
fn ensure_root_rows_populates_once_and_respects_bitset() {
    let written = || TENANT_ROW_WRITES.with(|writes| writes.get());
    let bitset = TenantBitset::new();
    let root_map: TenantMap<u64> = TenantMap::with_hasher(TenantHashBuilder::default());
    let counts: SizeMap = SizeMap::with_hasher(TenantHashBuilder::default());

    let key = (0..80_usize)
        .map(|i| intern_tenant(&format!("http://ensure-root-{i}:8000")))
        .find(|k| k.slot() >= BITSET_INLINE_SLOTS)
        .expect("overflow slot");

    let before = written();
    ensure_root_rows(&bitset, &root_map, &counts, &key);
    assert_eq!(written() - before, 2);
    assert!(bitset.contains(key.slot()));
    assert_eq!(root_map.get(&key).map(|v| *v), Some(0));
    assert_eq!(counts.get(&key).map(|v| *v), Some(0));

    ensure_root_rows(&bitset, &root_map, &counts, &key);
    assert_eq!(written() - before, 2);

    let preset_counts = intern_tenant("http://ensure-root-preset-counts:8000");
    counts.insert(SizeKey::from(preset_counts.clone()), 42);
    let before_preset = written();
    ensure_root_rows(&bitset, &root_map, &counts, &preset_counts);
    assert_eq!(written() - before_preset, 1);
    assert_eq!(counts.get(&preset_counts).map(|v| *v), Some(42));
    assert_eq!(root_map.get(&preset_counts).map(|v| *v), Some(0));
    assert!(bitset.contains(preset_counts.slot()));

    let preset_root = intern_tenant("http://ensure-root-preset-root:8000");
    root_map.insert(preset_root.clone(), 99);
    let before_root = written();
    ensure_root_rows(&bitset, &root_map, &counts, &preset_root);
    assert_eq!(written() - before_root, 1);
    assert_eq!(root_map.get(&preset_root).map(|v| *v), Some(99));
    assert_eq!(counts.get(&preset_root).map(|v| *v), Some(0));
    assert!(bitset.contains(preset_root.slot()));

    let gated = intern_tenant("http://ensure-root-gated:8000");
    bitset.insert(gated.slot());
    let before_gated = written();
    ensure_root_rows(&bitset, &root_map, &counts, &gated);
    assert_eq!(written() - before_gated, 0);
    assert!(!root_map.contains_key(&gated));
    assert!(!counts.contains_key(&gated));
}

#[test]
fn walk_path_inline_overflow_capacity_and_drop() {
    struct DropCounter<'a>(usize, &'a AtomicUsize);

    impl Drop for DropCounter<'_> {
        fn drop(&mut self) {
            self.1.fetch_add(1, Ordering::Relaxed);
        }
    }

    let drops = AtomicUsize::new(0);
    let mut empty: WalkPath<DropCounter<'_>> = WalkPath::new();
    assert_eq!(empty.len(), 0);
    assert!(empty.last().is_none());
    assert!(empty.pop().is_none());
    assert!(empty.get(0).is_none());
    assert!(empty.get(WALK_PATH_INLINE).is_none());
    assert_eq!(empty.iter().count(), 0);
    drop(empty);
    assert_eq!(drops.load(Ordering::Relaxed), 0);

    let mut inline = WalkPath::new();
    for i in 0..5 {
        inline.push(DropCounter(i, &drops));
    }
    assert_eq!(inline.len(), 5);
    assert!(inline.overflow.is_none());
    assert_eq!(inline.last().map(|x| x.0), Some(4));
    assert_eq!(inline.get(0).map(|x| x.0), Some(0));
    assert_eq!(inline.get(4).map(|x| x.0), Some(4));
    assert!(inline.get(5).is_none());
    assert!(inline.get(WALK_PATH_INLINE).is_none());
    let seen: Vec<usize> = inline.iter().map(|x| x.0).collect();
    assert_eq!(seen, vec![0, 1, 2, 3, 4]);
    assert_eq!(inline.pop().map(|x| x.0), Some(4));
    assert_eq!(inline.len(), 4);
    assert_eq!(inline.last().map(|x| x.0), Some(3));
    assert!(inline.get(4).is_none());
    assert_eq!(drops.load(Ordering::Relaxed), 1);
    drop(inline);
    assert_eq!(drops.load(Ordering::Relaxed), 5);

    drops.store(0, Ordering::Relaxed);
    let mut deep = WalkPath::new();
    for i in 0..WALK_PATH_INLINE {
        deep.push(DropCounter(i, &drops));
    }
    assert_eq!(deep.len(), WALK_PATH_INLINE);
    assert!(deep.overflow.is_none());
    assert_eq!(deep.last().map(|x| x.0), Some(WALK_PATH_INLINE - 1));
    assert!(deep.get(WALK_PATH_INLINE).is_none());

    deep.push(DropCounter(WALK_PATH_INLINE, &drops));
    assert_eq!(deep.len(), WALK_PATH_INLINE + 1);
    assert_eq!(
        deep.overflow.as_ref().map(Vec::capacity),
        Some(WALK_PATH_INLINE)
    );
    assert_eq!(
        deep.get(WALK_PATH_INLINE).map(|x| x.0),
        Some(WALK_PATH_INLINE)
    );
    assert_eq!(deep.last().map(|x| x.0), Some(WALK_PATH_INLINE));

    deep.push(DropCounter(WALK_PATH_INLINE + 1, &drops));
    assert_eq!(
        deep.overflow.as_ref().map(Vec::capacity),
        Some(WALK_PATH_INLINE)
    );
    assert_eq!(deep.last().map(|x| x.0), Some(WALK_PATH_INLINE + 1));

    for i in (WALK_PATH_INLINE + 2)..40 {
        deep.push(DropCounter(i, &drops));
    }
    assert_eq!(deep.len(), 40);
    assert_eq!(deep.last().map(|x| x.0), Some(39));
    for i in 0..40 {
        assert_eq!(deep.get(i).map(|x| x.0), Some(i));
    }
    assert!(deep.get(40).is_none());
    let seen: Vec<usize> = deep.iter().map(|x| x.0).collect();
    assert_eq!(seen, (0..40).collect::<Vec<_>>());
    drop(deep);
    assert_eq!(drops.load(Ordering::Relaxed), 40);

    drops.store(0, Ordering::Relaxed);
    let mut popped = WalkPath::new();
    for i in 0..(WALK_PATH_INLINE + 2) {
        popped.push(DropCounter(i, &drops));
    }
    assert_eq!(popped.pop().map(|x| x.0), Some(WALK_PATH_INLINE + 1));
    assert_eq!(popped.len(), WALK_PATH_INLINE + 1);
    assert_eq!(popped.last().map(|x| x.0), Some(WALK_PATH_INLINE));
    assert_eq!(popped.pop().map(|x| x.0), Some(WALK_PATH_INLINE));
    assert_eq!(popped.len(), WALK_PATH_INLINE);
    assert_eq!(popped.last().map(|x| x.0), Some(WALK_PATH_INLINE - 1));
    assert!(popped.get(WALK_PATH_INLINE).is_none());
    assert_eq!(popped.pop().map(|x| x.0), Some(WALK_PATH_INLINE - 1));
    assert_eq!(popped.len(), WALK_PATH_INLINE - 1);
    assert_eq!(popped.last().map(|x| x.0), Some(WALK_PATH_INLINE - 2));
    popped.push(DropCounter(99, &drops));
    assert_eq!(popped.len(), WALK_PATH_INLINE);
    assert_eq!(popped.last().map(|x| x.0), Some(99));
    drop(popped);
    assert_eq!(drops.load(Ordering::Relaxed), WALK_PATH_INLINE + 3);
}

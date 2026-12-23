use smg_worker::test_support::without_runtime_state;

use super::*;

#[test]
fn a_lists_table_stands_for_a_second() {
    let (affinity, host, _) = hosted(true);
    let index = host.index.as_ref().expect("the index");
    store(index, 3, &hashes_of(&prompt(9_000, 1)));
    let bed = Bed::new(affinity, preset("cache_aware"), 4);
    let asked = prompt(1_000, 4);
    let asks = || host.asked.load(Ordering::Relaxed);
    assert_eq!(asks(), 0);
    bed.holders(&asked, NOW);
    assert_eq!(asks(), 2, "one read: the index and the token tree");
    for step in 1..100 {
        bed.holders(&asked, NOW + step * (SECOND / 100) - 1);
    }
    assert_eq!(asks(), 2, "the table stands");
    bed.holders(&asked, NOW + SECOND);
    assert_eq!(asks(), 4, "a second read");
    store(index, 2, &hashes_of(&asked));
    assert!(bed.holders(&asked, NOW + SECOND + 1).is_empty());
    assert_eq!(bed.holders(&asked, NOW + 2 * SECOND), [(2, 4, 0)]);
}

#[test]
fn a_number_that_changed_hands_names_its_new_worker() {
    let (affinity, _, index) = hosted(true);
    let index = index.expect("an index");
    let bed = Bed::new(affinity, preset("cache_aware"), 4);
    let asked = prompt(1_000, 4);
    let (number, map) = stored(&index, 0, &hashes_of(&prompt(5_000, 2)));
    assert!(bed.holders(&asked, NOW).is_empty());
    index.remove_worker(number, map);
    store(&index, 1, &hashes_of(&asked));
    assert_eq!(index.worker_id(&address(1)), Some(number));
    assert_eq!(bed.holders(&asked, NOW), [(1, 4, 0)]);
}

#[test]
fn a_number_handed_on_under_a_lookup_names_nobody() {
    struct HandedOn {
        index: ChainIndex,
        handoff: Mutex<Option<(u32, ChainBlockMap, Vec<u64>)>>,
    }

    impl CacheIndex for HandedOn {
        fn worker_number(&self, address: &str) -> Option<u32> {
            self.index.worker_id(address)
        }

        fn numbers_reused(&self) -> u64 {
            self.index.ids_reused()
        }

        fn worker_blocks(&self, number: u32) -> usize {
            self.index.worker_block_count(number)
        }

        fn deepest_into(
            &self,
            block_hashes: &[u64],
            block_size: u32,
            within: &[u64],
            cap: usize,
            below: &mut dyn FnMut(u32) -> u32,
            kept: &mut Vec<(u32, u32)>,
        ) {
            if let Some((number, map, hashes)) = self.handoff.lock().take() {
                self.index.remove_worker(number, map);
                store(&self.index, 1, &hashes);
            }
            CacheIndex::deepest_into(
                &self.index,
                block_hashes,
                block_size,
                within,
                cap,
                below,
                kept,
            );
        }
    }

    struct Lends(Arc<HandedOn>);

    impl CacheIndexes for Lends {
        fn index(&self, _: &str) -> Option<Arc<dyn CacheIndex>> {
            Some(Arc::clone(&self.0) as Arc<dyn CacheIndex>)
        }

        fn block_size(&self, _: &str) -> Option<u32> {
            Some(BLOCK)
        }
    }

    let asked = prompt(1_000, 4);
    let handed_on = |spec: AppliedSpec| {
        let index = ChainIndex::new();
        let (number, map) = stored(&index, 0, &hashes_of(&prompt(5_000, 2)));
        let handed = Arc::new(HandedOn {
            index,
            handoff: Mutex::new(Some((number, map, hashes_of(&asked)))),
        });
        let bed = Bed::new(Affinity::default(), spec, 4);
        bed.affinity
            .set_indexes(Arc::new(Lends(Arc::clone(&handed))) as Arc<dyn CacheIndexes>);
        (bed, handed, number)
    };

    let (bed, handed, number) = handed_on(preset("cache_aware"));
    assert!(bed.holders(&asked, NOW).is_empty());
    assert_eq!(handed.index.worker_id(&address(1)), Some(number));
    assert_eq!(bed.holders(&asked, NOW), [(1, 4, 0)]);

    let (bed, handed, number) = handed_on(paired());
    let facts = request(&asked, 7, NOW);
    assert_eq!(held(&bed.column(&facts, Phase::Prefill).0), [(0, 0); 4]);
    assert_eq!(handed.index.worker_id(&address(1)), Some(number));
    assert_eq!(
        held(&bed.column(&facts, Phase::Prefill).0),
        [(0, 0), (4, 0), (0, 0), (0, 0)]
    );
}

#[test]
fn a_models_first_block_names_a_single_request_its_young_worker() {
    let (affinity, index, _tree) = lending_whenever();
    let mut bed = Bed::new(affinity, warming_by(3_600), 7);
    // The first seven track no admission: at two hours in, they are past the
    // hour's warm-up window, and the eighth, admitted now, is not.
    let aged = bed.workers.drain(..).map(without_runtime_state).collect();
    bed.workers = aged;
    bed.workers.push(ready_worker(&address(7), MODEL));
    bed.ids.push(WorkerId(8));
    let asked = prompt(50_000, 2);
    let warming = || {
        let named = bed.decide(&request(&asked, 7, 7_200 * SECOND), None);
        named.map_or_else(Vec::new, |rows| rows.warming)
    };
    assert!(warming().is_empty(), "under an index that holds no block");
    store(&index, 9, &hashes_of(&prompt(1_000, 8)));
    assert_eq!(warming(), [7], "from the model's first block");
}

#[test]
fn a_host_that_hands_no_empty_index_learns_of_a_block_with_the_next_table() {
    /// The default `holds_a_block` stays true after the last block leaves.
    struct Quiet(Arc<ChainIndex>);

    impl CacheIndex for Quiet {
        fn worker_number(&self, address: &str) -> Option<u32> {
            self.0.worker_id(address)
        }

        fn numbers_reused(&self) -> u64 {
            self.0.ids_reused()
        }

        fn worker_blocks(&self, number: u32) -> usize {
            self.0.worker_block_count(number)
        }

        fn deepest_into(
            &self,
            block_hashes: &[u64],
            block_size: u32,
            within: &[u64],
            cap: usize,
            below: &mut dyn FnMut(u32) -> u32,
            kept: &mut Vec<(u32, u32)>,
        ) {
            CacheIndex::deepest_into(&*self.0, block_hashes, block_size, within, cap, below, kept);
        }
    }

    struct Lends {
        index: Arc<ChainIndex>,
        tree: Arc<TokenTree>,
    }

    impl CacheIndexes for Lends {
        fn index(&self, _: &str) -> Option<Arc<dyn CacheIndex>> {
            let held = !self.index.is_empty();
            held.then(|| Arc::new(Quiet(Arc::clone(&self.index))) as Arc<dyn CacheIndex>)
        }

        fn block_size(&self, _: &str) -> Option<u32> {
            Some(BLOCK)
        }

        fn token_tree(&self, _: &str, _: Phase) -> Option<Arc<TokenTree>> {
            Some(Arc::clone(&self.tree))
        }
    }

    let index = Arc::new(ChainIndex::new());
    let tree = Arc::new(TokenTree::with_config(BLOCK as usize, Default::default()));
    let bed = Bed::new(Affinity::default(), preset("cache_aware"), 4);
    let lends = Lends {
        index: Arc::clone(&index),
        tree,
    };
    bed.affinity
        .set_indexes(Arc::new(lends) as Arc<dyn CacheIndexes>);
    let asked = tokens(1_000, 4);
    let hashes = hashed(&asked);
    let named_at = |now: u64| {
        let key = TokenKey::of(Cow::Borrowed(&asked[..]), 0);
        let named = bed.decide_keyed(&request(&hashes, 7, now), Some(key), None);
        named.expect("rows named").holders
    };
    assert!(bed.keyed(&asked, 0, Some(1)).is_empty());
    assert_eq!(named_at(NOW), [(1, 0, 4)]);
    let (number, mut map) = stored(&index, 2, &hashes_of(&hashes));
    assert_eq!(named_at(NOW + SECOND - 1), [(1, 0, 4)]);
    assert_eq!(named_at(NOW + SECOND), [(2, 4, 0)]);
    index.apply_cleared(number, &mut map);
    assert_eq!(named_at(NOW + 2 * SECOND - 1), []);
    assert_eq!(named_at(NOW + 2 * SECOND), [(1, 0, 4)]);
}

#[test]
fn a_profile_that_reads_affinity_is_named_its_rows_beside_one_that_reads_none() {
    let mut document = PolicySpec::preset("least_load").expect("the preset");
    let reader = PolicySpec::preset("cache_aware").expect("the preset");
    let mut binding = reader.bindings[0].clone();
    binding.matcher.model = MODEL.into();
    document.bindings.insert(0, binding);
    document.profiles.extend(reader.profiles);
    let spec = AppliedSpec::validate(&document).expect("the document validates");
    let engine = spec.engine();
    assert!(engine.needs_for(MODEL, Phase::Single).affinity);
    assert!(!engine.needs_for("model-b", Phase::Single).affinity);
    let (affinity, _, index) = hosted(true);
    let index = index.expect("the index");
    let asked = prompt(1_000, 4);
    store(&index, 2, &hashes_of(&asked));
    let bed = Bed::new(affinity, spec, 4);
    let other = RequestFacts {
        model: "model-b",
        ..request(&asked, 7, NOW)
    };
    assert_eq!(bed.decide(&other, Some(1)), None);
    assert!(bed.pool.table.load().is_some(), "the list's table says so");
    assert_eq!(bed.holders(&asked, NOW), [(2, 4, 0)]);
}

#[test]
fn a_cached_table_is_reread_when_its_hosts_tree_generation_moves() {
    use parking_lot::Mutex;

    struct Rotating {
        tree: Mutex<Arc<TokenTree>>,
        generation: AtomicU64,
    }

    impl CacheIndexes for Rotating {
        fn index(&self, _: &str) -> Option<Arc<dyn CacheIndex>> {
            None
        }

        fn block_size(&self, _: &str) -> Option<u32> {
            Some(BLOCK)
        }

        fn token_tree(&self, _: &str, _: Phase) -> Option<Arc<TokenTree>> {
            Some(Arc::clone(&self.tree.lock()))
        }

        fn tree_generation(&self) -> u64 {
            self.generation.load(Ordering::Acquire)
        }
    }

    let first = Arc::new(TokenTree::with_config(BLOCK as usize, Default::default()));
    let second = Arc::new(TokenTree::with_config(BLOCK as usize, Default::default()));
    let host = Arc::new(Rotating {
        tree: Mutex::new(Arc::clone(&first)),
        generation: AtomicU64::new(0),
    });
    let bed = Bed::new(Affinity::default(), preset("cache_aware"), 4);
    bed.affinity
        .set_indexes(Arc::clone(&host) as Arc<dyn CacheIndexes>);

    let asked = tokens(1_000, 4);
    let hashes = hashed(&asked);
    let key = || TokenKey::of(Cow::Borrowed(&asked[..]), 0);
    let _ = bed.decide_keyed(&request(&hashes, 7, NOW), Some(key()), Some(1));
    assert!(first.total_token_size() > 0);
    assert_eq!(second.total_token_size(), 0);

    *host.tree.lock() = Arc::clone(&second);
    host.generation.fetch_add(1, Ordering::Release);

    let named = bed.decide_keyed(&request(&hashes, 8, NOW + 1), Some(key()), Some(2));
    assert!(
        named.expect("rows named").holders.is_empty(),
        "stale table from the old tree generation must not be reused within TABLE_STANDS_MICROS"
    );
    assert!(second.total_token_size() > 0);
}

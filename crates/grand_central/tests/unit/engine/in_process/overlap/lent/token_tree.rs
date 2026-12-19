//! The host and engine share a token tree whose tenants are worker addresses. For the named
//! rows here, a nonempty event index takes precedence for token IDs unless the profile reads
//! holders from the tree alone. Text bypasses the index and can use the token tree when the host
//! lends no string tree.

use super::*;

/// The prefix stage counts the host's hash blocks, falling back to the spec's size if unhashed.
/// Classic token scoring divides matched tokens by prompt tokens regardless of tree page size.
#[test]
fn a_tree_of_another_page_is_counted_in_the_requests_blocks() {
    let (affinity, _tree) = lending_by(4 * BLOCK as usize, false);
    let bed = Bed::new(affinity, preset("cache_aware"), 4);
    let asked = tokens(1_000, 8);
    // Hashed by blocks of 16 tokens.
    assert!(bed.keyed(&asked, 0, Some(1)).is_empty());
    assert_eq!(bed.keyed(&asked, 0, None), [(1, 0, 8)]);
    let unhashed = RequestFacts {
        model: MODEL,
        seed: 7,
        now_micros: NOW,
        prompt_tokens: 8 * BLOCK,
        ..RequestFacts::default()
    };
    let key = || TokenKey::of(Cow::Borrowed(&asked), 0);
    let named = bed.decide_keyed(&unhashed, Some(key()), None);
    assert_eq!(named.expect("rows named").holders, [(1, 0, 8)]);
    // The workers reported 32 tokens per block, twice the spec's size.
    let spec = preset("cache_aware");
    let wide =
        PromptHashes::under_document(&spec, Some(2 * BLOCK), Some(&asked), None, HashSeeds::PLAIN);
    let named = bed.decide_keyed(&request(&wide, 7, NOW), Some(key()), None);
    assert_eq!(named.expect("rows named").holders, [(1, 0, 4)]);
}

/// The host sets `page_tokens` for non-token IDs. Both counts use whole pages past the marker
/// at that many tokens per page and saturate at `u32::MAX`. Zero means one token per ID.
#[test]
fn a_key_that_states_a_unit_is_counted_by_its_pages() {
    const PAGE: u32 = 2;
    let (affinity, _tree) = lending_by(PAGE as usize, false);
    let bed = Bed::new(affinity, preset("cache_aware"), 4);
    // With `unit = BLOCK`, each two-ID page after the marker represents one 16-token block.
    let hashes = prompt(1_000, 8);
    let paged = |first: u32, blocks: u32| -> Vec<u32> {
        let marker = first..first + PAGE;
        marker.chain(7_000..7_000 + blocks * PAGE).collect()
    };
    let named = |ids: &[u32], marker: usize, unit: u32, target: Option<u32>| {
        let mut key = TokenKey::of(Cow::Borrowed(ids), marker);
        key.page_tokens = unit;
        let named = bed.decide_keyed(&request(&hashes, 7, NOW), Some(key), target);
        named.expect("rows named")
    };
    let marker = PAGE as usize;
    let whole = paged(100, 8);
    assert!(named(&whole, marker, BLOCK, Some(1)).holders.is_empty());
    let again = named(&whole, marker, BLOCK, None);
    assert_eq!(again.holders, [(1, 0, 8)]);
    assert_eq!(again.tree, Some(TreeMatch::new(8 * BLOCK, 8 * BLOCK)));
    // Its first five blocks, then three others.
    let turned = [&whole[..12], &paged(100, 11)[18..]].concat();
    let partly = named(&turned, marker, BLOCK, None);
    assert_eq!(partly.holders, [(1, 0, 5)]);
    assert_eq!(partly.tree, Some(TreeMatch::new(5 * BLOCK, 8 * BLOCK)));
    let plain = named(&whole, marker, 0, None);
    assert_eq!(plain.holders, [(1, 0, 1)]);
    assert_eq!(plain.tree, Some(TreeMatch::new(8 * PAGE, 8 * PAGE)));
    // With a page unit, a marker ending inside a page consumes that page.
    let short = &whole[2..];
    assert!(named(short, 1, BLOCK, Some(2)).holders.is_empty());
    let inside = named(short, 1, BLOCK, None);
    assert_eq!(inside.holders, [(2, 0, 7)]);
    assert_eq!(inside.tree, Some(TreeMatch::new(7 * BLOCK, 7 * BLOCK)));
    let (huge, most) = (paged(200, 3), u32::MAX);
    assert!(named(&huge, marker, most, Some(3)).holders.is_empty());
    let passed = named(&huge, marker, most, None);
    assert_eq!(passed.holders, [(3, 0, most / BLOCK)]);
    assert_eq!(passed.tree, Some(TreeMatch::new(most, most)));
    let two = [&huge[..6], &[1, 2][..]].concat();
    let passed = named(&two, marker, most, None);
    assert_eq!(passed.tree, Some(TreeMatch::new(most, most)));
}

/// With a page unit, exclude the incomplete tail from both counts. Subtracting the one marker ID
/// first would combine two partial pages into a page the tree never held.
#[test]
fn an_entry_whose_ids_do_not_fill_their_last_page_counts_its_whole_pages() {
    const PAGE: u32 = 2;
    let (affinity, _tree) = lending_by(PAGE as usize, false);
    let bed = Bed::new(affinity, preset("cache_aware"), 4);
    let hashes = prompt(1_000, 8);
    let named = |ids: &[u32], marker: usize, target: Option<u32>| {
        let mut key = TokenKey::of(Cow::Borrowed(ids), marker);
        key.page_tokens = BLOCK;
        let named = bed.decide_keyed(&request(&hashes, 7, NOW), Some(key), target);
        named.expect("rows named")
    };
    let ragged: Vec<u32> = (7_000..7_000 + 8 * PAGE + 1).collect();
    assert!(named(&ragged, 1, Some(2)).holders.is_empty());
    let inside = named(&ragged, 1, None);
    assert_eq!(inside.holders, [(2, 0, 7)]);
    assert_eq!(inside.tree, Some(TreeMatch::new(7 * BLOCK, 7 * BLOCK)));
    let whole = named(&ragged, PAGE as usize, None);
    assert_eq!(whole.holders, [(2, 0, 7)]);
    assert_eq!(whole.tree, Some(TreeMatch::new(7 * BLOCK, 7 * BLOCK)));
}

/// Without raw text, the host can use one hash page per window and give its size in tokens.
/// Both counts convert back to whole windows in bytes for text and stay in tokens for token IDs.
#[test]
fn a_text_request_under_a_unit_states_its_match_in_bytes() {
    const PAGE: u32 = 2;
    const WINDOW: u32 = BLOCK * crate::engine::TEXT_BYTES_PER_TOKEN;
    let (affinity, _tree) = lending_by(PAGE as usize, false);
    let bed = Bed::new(affinity, preset("cache_aware"), 4);
    let ids: Vec<u32> = (100..100 + PAGE).chain(7_000..7_000 + 8 * PAGE).collect();
    let facts = |hash_kind, block_size| RequestFacts {
        model: MODEL,
        seed: 7,
        now_micros: NOW,
        prompt_tokens: 8 * BLOCK,
        hash_kind,
        block_size,
        ..RequestFacts::default()
    };
    let named = |facts: &RequestFacts<'_>, pages: usize, target: Option<u32>| {
        let ids = &ids[..(1 + pages) * PAGE as usize];
        let mut key = TokenKey::of(Cow::Borrowed(ids), PAGE as usize);
        key.page_tokens = BLOCK;
        bed.decide_keyed(facts, Some(key), target)
            .expect("rows named")
    };
    let text = facts(HashKind::Text, WINDOW);
    assert!(named(&text, 5, Some(1)).holders.is_empty());
    let partly = named(&text, 8, Some(1));
    assert_eq!(partly.holders, [(1, 0, 5)]);
    assert_eq!(partly.tree, Some(TreeMatch::new(5 * WINDOW, 8 * WINDOW)));
    let tokens = named(&facts(HashKind::Token, BLOCK), 8, None);
    assert_eq!(tokens.holders, [(1, 0, 8)]);
    assert_eq!(tokens.tree, Some(TreeMatch::new(8 * BLOCK, 8 * BLOCK)));
}

/// With a block in the index and no string tree lent, only the text request here needs a key.
#[test]
fn a_text_request_under_a_unit_is_decided_in_the_tree_beside_an_index() {
    const PAGE: u32 = 2;
    const WINDOW: u32 = BLOCK * crate::engine::TEXT_BYTES_PER_TOKEN;
    let (affinity, tree) = lending_by(PAGE as usize, true);
    let bed = Bed::new(affinity, preset("cache_aware"), 4);
    let ids: Vec<u32> = (100..100 + PAGE).chain(7_000..7_000 + 8 * PAGE).collect();
    let facts = |hash_kind, block_size| RequestFacts {
        model: MODEL,
        seed: 7,
        now_micros: NOW,
        prompt_tokens: 8 * BLOCK,
        hash_kind,
        block_size,
        ..RequestFacts::default()
    };
    let named = |facts: &RequestFacts<'_>, pages: usize, target: Option<u32>| {
        let ids = &ids[..(1 + pages) * PAGE as usize];
        let mut key = TokenKey::of(Cow::Borrowed(ids), PAGE as usize);
        key.page_tokens = BLOCK;
        bed.decide_keyed(facts, Some(key), target)
    };
    let text = facts(HashKind::Text, WINDOW);
    let first = named(&text, 5, Some(1));
    assert!(first.is_none_or(|named| named.holders.is_empty()));
    let entry = (1 + 5) * PAGE as usize;
    assert_eq!(tree.total_token_size(), entry, "the tree took the entry");
    let partly = named(&text, 8, Some(1)).expect("rows named");
    assert_eq!(partly.holders, [(1, 0, 5)]);
    assert_eq!(partly.tree, Some(TreeMatch::new(5 * WINDOW, 8 * WINDOW)));
    let held = tree.total_token_size();
    let asked = Cell::new(0);
    decide(
        &bed.affinity,
        &bed.pool,
        &bed.spec,
        &bed.workers,
        &bed.ids,
        &mut facts(HashKind::Token, BLOCK),
        None,
        |_| {
            asked.set(asked.get() + 1);
            None
        },
        || None,
        |_| true,
        |facts| {
            assert!(facts.named.is_none_or(|named| named.tree.is_none()));
            picked(2, bed.ids[2])
        },
    );
    assert_eq!(asked.get(), 0, "a request of token ids is asked no entry");
    assert_eq!(tree.total_token_size(), held, "the index decides it");
}

#[test]
fn a_host_that_lends_both_trees_is_asked_for_no_token_tree_beside_an_index() {
    let index = Arc::new(ChainIndex::new());
    store(&index, 0, &[7]);
    let tree = Arc::new(TokenTree::with_config(BLOCK as usize, Default::default()));
    let host = Arc::new(Host {
        index: Some(index),
        tree: Some(Arc::clone(&tree)),
        text: Some(Arc::new(StringTree::new())),
        ..Host::default()
    });
    let affinity = Affinity::default();
    affinity.set_indexes(Arc::clone(&host) as Arc<dyn CacheIndexes>);
    let bed = Bed::new(affinity, preset("cache_aware"), 4);
    let asks = |facts: &RequestFacts<'_>, key: &[u32], words: Option<&str>| {
        let (keyed, worded) = (Cell::new(0), Cell::new(0));
        decide(
            &bed.affinity,
            &bed.pool,
            &bed.spec,
            &bed.workers,
            &bed.ids,
            &mut { *facts },
            None,
            |_| {
                keyed.set(keyed.get() + 1);
                Some(TokenKey::of(Cow::Borrowed(key), 0))
            },
            || {
                worded.set(worded.get() + 1);
                words.map(|text| TextKey {
                    text: Cow::Borrowed(text),
                    marker: 0,
                })
            },
            |_| true,
            |_| picked(1, bed.ids[1]),
        );
        (keyed.get(), worded.get())
    };
    let (ids, words) = (tokens(3_000, 4), text(3_000, 4));
    let (tokenized, of_text) = (hashed(&ids), worded(&words));
    let entries = asks(&request(&of_text, 7, NOW), &ids, Some(&words));
    assert_eq!(entries, (0, 1), "a request of text");
    let entries = asks(&request(&tokenized, 7, NOW), &ids, None);
    assert_eq!(entries, (0, 0), "a tokenized request");
    // One table was read: its host was asked for its index, and no more.
    assert_eq!(host.asked.load(Ordering::Relaxed), 1, "no token tree");
    assert_eq!(bed.worded(&words, 0, None), [(1, 0, 4)]);
    assert_eq!(tree.total_token_size(), 0);
}

/// The hashed record stops at 4,096 blocks. The tree can match beyond the shared 4,100-block prefix.
#[test]
fn conversations_alike_past_the_hashed_blocks_are_named_their_own_workers() {
    let (affinity, _) = lending(false);
    let bed = Bed::new(affinity, preset("cache_aware"), 4);
    let head = tokens(1_000, 4_100);
    let turn = |tail: u32, blocks: u32| [head.as_slice(), &tokens(tail, blocks)].concat();
    bed.keyed(&turn(900_000, 1), 0, Some(0));
    bed.keyed(&turn(800_000, 1), 0, Some(3));
    assert_eq!(bed.keyed(&turn(900_000, 2), 0, None), [(0, 0, 4_101)]);
    assert_eq!(bed.keyed(&turn(800_000, 2), 0, None), [(3, 0, 4_101)]);
    let hashes = hashed(&turn(900_000, 1));
    assert_eq!(hashes_of(&hashes), hashes_of(&hashed(&turn(800_000, 1))));
}

/// The host's marker separates partitions from each other and from plain keys. Exclude it from
/// the block count and both `TreeMatch` counts.
#[test]
fn a_hosts_marker_keeps_two_partitions_apart() {
    let (affinity, _) = lending(false);
    let bed = Bed::new(affinity, preset("cache_aware"), 4);
    let marker = BLOCK as usize;
    // One page of ids no vocabulary holds, then the prompt.
    let under = |partition: u32, prompt: &[u32]| {
        let page = vec![partition | 1 << 31; marker];
        [page.as_slice(), prompt].concat()
    };
    let asked = tokens(1_000, 4);
    assert!(bed.keyed(&under(1, &asked), marker, Some(2)).is_empty());
    let named = bed.keyed_whole(&under(1, &asked), marker, None);
    assert_eq!(named.holders, [(2, 0, 4)]);
    assert_eq!(named.tree, Some(TreeMatch::new(64, 64)));
    assert!(bed.keyed(&under(2, &asked), marker, None).is_empty());
    assert!(bed.keyed(&asked, 0, None).is_empty());
    let named = bed.keyed_whole(&under(1, &tokens(5_000, 4)), marker, None);
    assert!(named.holders.is_empty());
    assert_eq!(named.tree, Some(TreeMatch::new(0, 64)));
}

/// Concurrent writes must preserve every block of each caller's previous turn.
#[test]
fn every_callers_next_turn_is_named_the_worker_of_its_last() {
    const CALLERS: u32 = 64;
    const TURNS: u32 = 16;
    let (affinity, _) = lending(false);
    let bed = Bed::new(affinity, preset("cache_aware"), 8);
    thread::scope(|scope| {
        for caller in 0..CALLERS {
            let bed = &bed;
            scope.spawn(move || {
                let own = caller % 8;
                let mut said = Vec::new();
                for turn in 1..=TURNS {
                    said.extend(tokens(caller * 1_000_000 + turn * BLOCK, 1));
                    let named = bed.keyed(&said, 0, Some(own));
                    let before: &[(u32, u32, u32)] = &[(own, 0, turn - 1)];
                    assert_eq!(named, before[..usize::from(turn > 1)], "turn {turn}");
                }
            });
        }
    });
}

#[test]
fn the_host_and_the_engine_read_and_write_one_tree() {
    let (affinity, tree) = lending(false);
    let bed = Bed::new(affinity, preset("cache_aware"), 4);
    let asked = tokens(1_000, 4);
    let at = address(2);
    tree.match_and_insert_with(&asked, |_| Some(at.as_str()));
    assert_eq!(bed.keyed(&asked, 0, None), [(2, 0, 4)]);
    let longer = tokens(1_000, 6);
    assert_eq!(bed.keyed(&longer, 0, Some(0)), [(2, 0, 4)]);
    let held = tree.get_tenant_token_counts();
    assert_eq!(held.get(&address(0)), Some(&longer.len()));
    assert_eq!(held.get(&at), Some(&asked.len()));
    let found = tree.match_prefix_with_counts(&longer);
    assert_eq!(found.matched_token_count, longer.len());
    assert_eq!(&*found.tenant, address(0));
}

/// Check the full address after hashing and keep matching rows in list order. A former worker
/// or a worker on another list cannot match by address prefix.
#[test]
fn a_tree_names_every_worker_at_an_address_and_nobody_at_a_strangers() {
    let (affinity, tree) = lending(false);
    let mut bed = Bed::new(affinity, preset("cache_aware"), 4);
    bed.workers[3] = ready_worker(&address(1), MODEL);
    let asked = tokens(1_000, 4);
    assert!(bed.keyed(&asked, 0, Some(1)).is_empty());
    assert_eq!(bed.keyed(&asked, 0, None), [(1, 0, 4), (3, 0, 4)]);
    let other = tokens(5_000, 4);
    for stranger in [
        format!("{}0", address(2)),
        "http://elsewhere:8000".to_owned(),
    ] {
        tree.match_and_insert_with(&other, |_| Some(stranger.as_str()));
        assert!(bed.keyed(&other, 0, None).is_empty(), "{stranger}");
    }
}

/// Ask once with the tree's page size only when the profile reads affinity and uses a lent tree.
/// See `index_word` for the tree-only exception beside a nonempty event index.
#[test]
fn the_entry_is_asked_for_once_and_only_where_the_host_lends_a_tree() {
    let hashes = prompt(1_000, 4);
    let pages = |lends: bool, indexed: bool, policy: &str| {
        let affinity = if lends {
            lending_by(4 * BLOCK as usize, indexed).0
        } else {
            hosted(indexed).0
        };
        let bed = Bed::new(affinity, preset(policy), 4);
        let mut pages = Vec::new();
        for _ in 0..2 {
            let asks = |page| {
                pages.push(page);
                None
            };
            let (list, ids) = (&bed.workers, &bed.ids);
            let facts = &mut request(&hashes, 7, NOW);
            decide(
                &bed.affinity,
                &bed.pool,
                &bed.spec,
                list,
                ids,
                facts,
                None,
                asks,
                || None,
                |_| true,
                |_| shed(),
            );
        }
        pages
    };
    assert_eq!(pages(true, false, "cache_aware"), [4 * BLOCK as usize; 2]);
    assert!(pages(false, false, "cache_aware").is_empty());
    assert!(pages(true, true, "cache_aware").is_empty());
    assert!(pages(true, false, "least_load").is_empty());
}

/// Asked for one side alone, a tree-only reader uses that phase's lent tree even beside a
/// nonempty index. The gateway lends separate prefill and decode trees through `EngineCaches`.
#[test]
fn a_reader_of_a_tree_alone_asked_a_sides_phase_is_decided_in_that_phases_tree() {
    struct LendsSide {
        index: Arc<ChainIndex>,
        tree: Arc<TokenTree>,
        side: Phase,
    }
    impl CacheIndexes for LendsSide {
        fn index(&self, _: &str) -> Option<Arc<dyn CacheIndex>> {
            Some(Arc::clone(&self.index) as Arc<dyn CacheIndex>)
        }

        fn block_size(&self, _: &str) -> Option<u32> {
            Some(BLOCK)
        }

        fn token_tree(&self, _: &str, phase: Phase) -> Option<Arc<TokenTree>> {
            (phase == self.side).then(|| Arc::clone(&self.tree))
        }
    }
    let asked = tokens(1_000, 4);
    let hashes = hashed(&asked);
    let key = || TokenKey::of(Cow::Borrowed(&asked[..]), 0);
    for (side, other) in [
        (Phase::Decode, Phase::Prefill),
        (Phase::Prefill, Phase::Decode),
    ] {
        let spec = alone_sampled(4);
        let engine = spec.engine();
        assert!(engine.reads_tree_alone_for(MODEL, side), "{side:?}");
        assert_eq!(engine.affinity_rows_cap(MODEL, side), 4, "{side:?}");
        let index = Arc::new(ChainIndex::new());
        let host = LendsSide {
            index: Arc::clone(&index),
            tree: Arc::new(TokenTree::with_config(BLOCK as usize, Default::default())),
            side,
        };
        let affinity = Affinity::default();
        affinity.set_indexes(Arc::new(host) as Arc<dyn CacheIndexes>);
        store(&index, 2, &hashes_of(&hashes));
        let mut bed = Bed::new(affinity, spec, 4);
        let at = |phase| RequestFacts {
            phase,
            ..request(&hashes, 7, NOW)
        };
        let first = bed.decide_keyed(&at(side), Some(key()), Some(1));
        let first = first.expect("rows named");
        assert!(first.holders.is_empty(), "{side:?}: sent nowhere yet");
        let again = bed.decide_keyed(&at(side), Some(key()), None);
        let again = again.expect("rows named");
        assert_eq!(again.holders, [(1, 0, 4)], "{side:?}: the tree's worker");
        assert!(again.tree.is_some(), "{side:?}: a tree's match");
        for phase in [other, Phase::Single] {
            // The list's table is read anew, for the phase asked.
            bed.pool = PoolAffinity::default();
            let named = bed.decide_keyed(&at(phase), Some(key()), None);
            assert_eq!(named, Some(Named::default()), "{side:?} at {phase:?}");
        }
    }
}

/// A list makes its rows at its first table read, not when it is published: a list no affinity
/// stage reads allocates nothing for them.
#[test]
fn a_list_makes_its_rows_at_its_first_table_read() {
    let (affinity, _tree) = lending_by(BLOCK as usize, false);
    let bed = Bed::new(affinity, preset("cache_aware"), 4);
    assert!(bed.pool.rows.get().is_none(), "no table read, no rows made");
    let asked = tokens(1_000, 8);
    let hashes = hashed(&asked);
    let key = TokenKey::of(Cow::Borrowed(&asked[..]), 0);
    bed.decide_keyed(&request(&hashes, 7, NOW), Some(key), Some(1));
    assert!(
        bed.pool.rows.get().is_some(),
        "the first table read made them"
    );
}

/// A table read again over an unchanged list builds neither of the list's indexes again: it
/// shares the rows by address and by id the first table built.
#[test]
fn a_table_read_again_over_one_list_shares_its_indexes() {
    let (affinity, _tree) = lending_by(BLOCK as usize, false);
    let bed = Bed::new(affinity, preset("cache_aware"), 4);
    let asked = tokens(1_000, 8);
    let hashes = hashed(&asked);
    let read_at = |now: u64| {
        let key = TokenKey::of(Cow::Borrowed(&asked[..]), 0);
        bed.decide_keyed(&request(&hashes, 7, now), Some(key), Some(1));
        bed.pool.table.load_full().expect("the list's table")
    };
    let first = read_at(NOW);
    let again = read_at(NOW + 2 * SECOND);
    assert!(!Arc::ptr_eq(&first, &again), "the table is read again");
    assert!(
        first.by_address.is(&again.by_address),
        "one index by address"
    );
    assert!(first.by_id.is(&again.by_id), "one index by id");
    let mut rows = Vec::new();
    let address = bed.workers[1].url();
    again
        .by_address
        .rows_at(&bed.workers, address, |row| rows.push(row));
    assert_eq!(rows, [1], "the index finds the worker it names");
}

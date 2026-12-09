//! A host's token tree and the requests decided inside it: when the host is
//! asked for an entry, a tree's page beside the request's blocks,
//! conversations alike past the blocks a host hashes, a partition's marker,
//! many callers at once, the one tree the host and the engine read and
//! write, the workers at one address beside a holder that is no worker of
//! the list, and a tree lent for a side's phase.

use super::*;

/// A tree's page is no unit of the request. The match is counted in the
/// request's blocks: by the size its host hashed it by, and by the
/// document's where the host hashed nothing. So a host's tree of 64-token
/// pages under a document of 16-token blocks names a prompt of 128 tokens
/// by eight blocks either way, the count the prefix stage sizes the request
/// by, and by four where its host hashed it by blocks of 32. The classic
/// policy divides the tokens its tree matched by the prompt's tokens,
/// whatever the page (`select_worker_with_tokens`,
/// `model_gateway/src/policies/cache_aware.rs`).
#[test]
fn a_tree_of_another_page_is_counted_in_the_requests_blocks() {
    let (affinity, _tree) = lending_by(4 * BLOCK as usize, false);
    let bed = Bed::new(affinity, preset("cache_aware"), 4);
    let asked = tokens(1_000, 8);
    // Hashed by blocks of 16 tokens.
    assert!(bed.keyed(&asked, 0, Some(1)).is_empty());
    assert_eq!(bed.keyed(&asked, 0, None), [(1, 0, 8)]);
    // Hashed by nothing: the request states its size alone.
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
    // Hashed by blocks of 32 tokens, the size the model's workers reported:
    // the request's own size counts the match, not the document's.
    let spec = preset("cache_aware");
    let wide =
        PromptHashes::under_document(&spec, Some(2 * BLOCK), Some(&asked), None, HashSeeds::PLAIN);
    let named = bed.decide_keyed(&request(&wide, 7, NOW), Some(key()), None);
    assert_eq!(named.expect("rows named").holders, [(1, 0, 4)]);
}

/// A host whose ids are no token ids states how many tokens one page of
/// its tree stands for ([`TokenKey::page_tokens`]), and the engine counts
/// a match by it: the tree's whole pages behind the marker, each as that
/// many tokens, and the entry's size the same way. So a host that names
/// each block of sixteen tokens by one page of two ids has its match read
/// in the request's own blocks, as a host of token ids has. With no unit
/// the same ids are tokens: the match of eight pages is sixteen tokens,
/// one block.
///
/// Under a unit the marker is a whole number of pages: one that ends
/// inside a page takes that page off with it. A count past what 32 bits
/// hold is read as the most they hold, the match's and the entry's alike.
#[test]
fn a_key_that_states_a_unit_is_counted_by_its_pages() {
    const PAGE: u32 = 2;
    let (affinity, _tree) = lending_by(PAGE as usize, false);
    let bed = Bed::new(affinity, preset("cache_aware"), 4);
    // A request of eight blocks of sixteen tokens, and the entries its host
    // names it by: one page of a partition counted from `first`, then
    // `blocks` pages counted from 7,000, a page a block.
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
    // The same entry with no unit: sixteen ids, sixteen tokens.
    let plain = named(&whole, marker, 0, None);
    assert_eq!(plain.holders, [(1, 0, 1)]);
    assert_eq!(plain.tree, Some(TreeMatch::new(8 * PAGE, 8 * PAGE)));
    // A marker of one id ends inside the first page: that page is no page
    // of the prompt, and seven of the entry's eight pages behind it are.
    let short = &whole[2..];
    assert!(named(short, 1, BLOCK, Some(2)).holders.is_empty());
    let inside = named(short, 1, BLOCK, None);
    assert_eq!(inside.holders, [(2, 0, 7)]);
    assert_eq!(inside.tree, Some(TreeMatch::new(7 * BLOCK, 7 * BLOCK)));
    // Three pages of the largest unit pass 32 bits, and so do two of them.
    let (huge, most) = (paged(200, 3), u32::MAX);
    assert!(named(&huge, marker, most, Some(3)).holders.is_empty());
    let passed = named(&huge, marker, most, None);
    assert_eq!(passed.holders, [(3, 0, most / BLOCK)]);
    assert_eq!(passed.tree, Some(TreeMatch::new(most, most)));
    let two = [&huge[..6], &[1, 2][..]].concat();
    let passed = named(&two, marker, most, None);
    assert_eq!(passed.tree, Some(TreeMatch::new(most, most)));
}

/// Under a unit both counts go by one rule: the pages the ids fill, less
/// the marker's pages. So an entry whose ids do not fill their last page
/// counts none for it, as the tree holds none of it, also where the marker
/// ends inside a page and takes that page off. Counted as the ids less the
/// marker, the marker's rest of its page and the entry's one id more would
/// make a page that no ids fill.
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
    // Eight pages and one id more. A marker of one id ends inside the first
    // page: seven whole pages lie behind it, and the last id fills none.
    let ragged: Vec<u32> = (7_000..7_000 + 8 * PAGE + 1).collect();
    assert!(named(&ragged, 1, Some(2)).holders.is_empty());
    let inside = named(&ragged, 1, None);
    assert_eq!(inside.holders, [(2, 0, 7)]);
    assert_eq!(inside.tree, Some(TreeMatch::new(7 * BLOCK, 7 * BLOCK)));
    // A marker of one whole page over the same ids: the same seven.
    let whole = named(&ragged, PAGE as usize, None);
    assert_eq!(whole.holders, [(2, 0, 7)]);
    assert_eq!(whole.tree, Some(TreeMatch::new(7 * BLOCK, 7 * BLOCK)));
}

/// A host that holds no text names a request hashed by its text by the
/// hashes of its windows, a page a window, and its key states the tokens a
/// window stands for: the window's bytes at the crate's bytes a token.
/// The engine states that match in bytes again, both counts, and it ends
/// where a window ends. The request's blocks are its windows. A request
/// hashed by its token ids under the same key states tokens, as before.
#[test]
fn a_text_request_under_a_unit_states_its_match_in_bytes() {
    const PAGE: u32 = 2;
    const WINDOW: u32 = BLOCK * crate::engine::TEXT_BYTES_PER_TOKEN;
    let (affinity, _tree) = lending_by(PAGE as usize, false);
    let bed = Bed::new(affinity, preset("cache_aware"), 4);
    // Eight windows behind one page of a partition, a page a window.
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
    // The entry that ask wrote, for a request hashed by its token ids.
    let tokens = named(&facts(HashKind::Token, BLOCK), 8, None);
    assert_eq!(tokens.holders, [(1, 0, 8)]);
    assert_eq!(tokens.tree, Some(TreeMatch::new(8 * BLOCK, 8 * BLOCK)));
}

/// The same beside an index of cache events that holds a block. A request
/// hashed by its text reads no index. So a host that lends no string tree
/// is asked for its token tree beside one too, and has such a request
/// decided inside the tree's match there. A request hashed by its token
/// ids is the index's beside it, as before: its host is asked no entry,
/// and the tree takes nothing of it.
#[test]
fn a_text_request_under_a_unit_is_decided_in_the_tree_beside_an_index() {
    const PAGE: u32 = 2;
    const WINDOW: u32 = BLOCK * crate::engine::TEXT_BYTES_PER_TOKEN;
    let (affinity, tree) = lending_by(PAGE as usize, true);
    let bed = Bed::new(affinity, preset("cache_aware"), 4);
    // Eight windows behind one page of a partition, a page a window.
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
    // The first five windows stand in the tree for the worker at 1.
    let entry = (1 + 5) * PAGE as usize;
    assert_eq!(tree.total_token_size(), entry, "the tree took the entry");
    let partly = named(&text, 8, Some(1)).expect("rows named");
    assert_eq!(partly.holders, [(1, 0, 5)]);
    assert_eq!(partly.tree, Some(TreeMatch::new(5 * WINDOW, 8 * WINDOW)));
    // A request hashed by its token ids is the index's: its host is asked
    // no entry, the decision is handed no match, and the tree stands.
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

/// A host that lends its string tree is asked for no token tree beside an
/// index that holds a block. Its request of text is decided inside the
/// string tree, asked its text entry once and no token entry. Its request
/// of token ids is the index's, asked neither. So a host that holds a
/// request's text pays nothing for the host that holds none.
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
    // How often a decision of `facts` asks for each entry, where the
    // request names `key` in the token tree and `words` in the string tree.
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
    // The text stands in the string tree for the worker picked, and the
    // token tree took nothing.
    assert_eq!(bed.worded(&words, 0, None), [(1, 0, 4)]);
    assert_eq!(tree.total_token_size(), 0);
}

/// Two conversations that begin alike for longer than a host hashes are each
/// named their own worker, by every block they were sent: the tree matches
/// the whole prompt. The record of hashed prefixes holds the first 256
/// blocks of a prompt, and reads the two as one.
#[test]
fn conversations_alike_past_the_hashed_blocks_are_named_their_own_workers() {
    let (affinity, _) = lending(false);
    let bed = Bed::new(affinity, preset("cache_aware"), 4);
    let head = tokens(1_000, 300);
    let turn = |tail: u32, blocks: u32| [head.as_slice(), &tokens(tail, blocks)].concat();
    bed.keyed(&turn(900_000, 1), 0, Some(0));
    bed.keyed(&turn(800_000, 1), 0, Some(3));
    assert_eq!(bed.keyed(&turn(900_000, 2), 0, None), [(0, 0, 301)]);
    assert_eq!(bed.keyed(&turn(800_000, 2), 0, None), [(3, 0, 301)]);
    // Named no entry, the same two requests are told apart by nothing.
    let hashes = hashed(&turn(900_000, 1));
    assert_eq!(hashes_of(&hashes), hashes_of(&hashed(&turn(800_000, 1))));
}

/// The naming of a cache partition is the host's. An entry named behind a
/// partition's marker shares no prefix with another partition's nor with a
/// plain one, and the marker is no part of the blocks a worker is named by,
/// nor of the match's two numbers.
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
    // Another prompt of the partition shares the marker alone, and a
    // marker is no block of a prompt: a match of nothing, of the prompt's
    // own sixty-four tokens.
    let named = bed.keyed_whole(&under(1, &tokens(5_000, 4)), marker, None);
    assert!(named.holders.is_empty());
    assert_eq!(named.tree, Some(TreeMatch::new(0, 64)));
}

/// Many callers at once lose no write: each of sixty-four callers holds a
/// conversation that grows a block a turn and is sent to one worker, and
/// every turn behind the first is named that worker by all the blocks of the
/// turn before.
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

/// The host and the engine read and write one tree. A prompt the host's own
/// policy stored for a worker is followed by the engine's next decision, and
/// what the engine decided stands in the host's tree under the worker's
/// address, as the host's own walk would have written it.
#[test]
fn the_host_and_the_engine_read_and_write_one_tree() {
    let (affinity, tree) = lending(false);
    let bed = Bed::new(affinity, preset("cache_aware"), 4);
    // The host's policy placed a prompt on the worker at 2, in its own walk.
    let asked = tokens(1_000, 4);
    let at = address(2);
    tree.match_and_insert_with(&asked, |_| Some(at.as_str()));
    assert_eq!(bed.keyed(&asked, 0, None), [(2, 0, 4)]);
    // The engine places a longer one on the worker at 0: the host's tree
    // holds it for that worker, every token of it, and matches it whole.
    let longer = tokens(1_000, 6);
    assert_eq!(bed.keyed(&longer, 0, Some(0)), [(2, 0, 4)]);
    let held = tree.get_tenant_token_counts();
    assert_eq!(held.get(&address(0)), Some(&longer.len()));
    assert_eq!(held.get(&at), Some(&asked.len()));
    let found = tree.match_prefix_with_counts(&longer);
    assert_eq!(found.matched_token_count, longer.len());
    assert_eq!(&*found.tenant, address(0));
}

/// A tree names a worker by its address, and the table finds the rows at an
/// address by a word of it, each held to the address itself. Workers that
/// share an address are each named, in the order of their rows. A holder
/// whose address is no worker's of the list names nobody: a worker of
/// another list of the model, or one that left, though its address begins
/// as a worker's does.
#[test]
fn a_tree_names_every_worker_at_an_address_and_nobody_at_a_strangers() {
    let (affinity, tree) = lending(false);
    let mut bed = Bed::new(affinity, preset("cache_aware"), 4);
    // The worker at 3 stands at the address of the worker at 1.
    bed.workers[3] = ready_worker(&address(1), MODEL);
    let asked = tokens(1_000, 4);
    assert!(bed.keyed(&asked, 0, Some(1)).is_empty());
    assert_eq!(bed.keyed(&asked, 0, None), [(1, 0, 4), (3, 0, 4)]);
    // The host stored another prompt for two workers that have no row here.
    let other = tokens(5_000, 4);
    for stranger in [
        format!("{}0", address(2)),
        "http://elsewhere:8000".to_owned(),
    ] {
        tree.match_and_insert_with(&other, |_| Some(stranger.as_str()));
        assert!(bed.keyed(&other, 0, None).is_empty(), "{stranger}");
    }
}

/// The host is asked for the entry once a decision, with the tree's page,
/// here four of the document's blocks, and only where it lends the place a
/// tree: not where it lends none, and not under a profile that reads no
/// affinity. Beside an index that holds a block a request of token ids is
/// asked for none, unless its profile reads its holders in a tree alone
/// (`a_reader_of_sent_prefixes_alone_is_decided_in_the_token_tree_beside_an_index`).
/// The token tree a list's table asks for there, of a host that lends no
/// string tree, is read by a request of text alone
/// (`a_text_request_under_a_unit_is_decided_in_the_tree_beside_an_index`).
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

/// A reader of its holders in a tree alone that is asked a side's phase
/// alone is decided in the tree its host lends for that phase, beside an
/// index that holds a block too: a list's table asks for its token tree at
/// its own phase, whichever that is. For each side in turn, the decodes'
/// and the prefills', the host lends its tree for that phase alone, and
/// its index holds the prompt for the third worker. A request of the phase
/// asked alone under the cache-aware preset, its prefix stage reading sent
/// prefixes alone, is written for the second worker in that tree and named
/// it again, and not the index's holder. Asked at the other side's phase,
/// or as a single request, it is lent no tree and named nobody: the index
/// names such a reader nothing. The crate's own owner of lent trees lends
/// a tree for a side's phase too, a tree a side (`EngineCaches::token_tree`
/// in `crates/grand_central/src/engine/in_process/lent_trees.rs`): a
/// gateway lends through it.
#[test]
fn a_reader_of_a_tree_alone_asked_a_sides_phase_is_decided_in_that_phases_tree() {
    /// A host that hands its index of cache events whenever it is asked
    /// and lends its token tree for one side's phase alone.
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
        // Worker 2 holds the prompt by its events.
        store(&index, 2, &hashes_of(&hashes));
        let mut bed = Bed::new(affinity, spec, 4);
        let at = |phase| RequestFacts {
            phase,
            ..request(&hashes, 7, NOW)
        };
        // The request of the side's phase asked alone is written for worker
        // 1 in the tree lent for that phase, beside the index, and named
        // that worker again.
        let first = bed.decide_keyed(&at(side), Some(key()), Some(1));
        let first = first.expect("rows named");
        assert!(first.holders.is_empty(), "{side:?}: sent nowhere yet");
        let again = bed.decide_keyed(&at(side), Some(key()), None);
        let again = again.expect("rows named");
        assert_eq!(again.holders, [(1, 0, 4)], "{side:?}: the tree's worker");
        assert!(again.tree.is_some(), "{side:?}: a tree's match");
        // At the other side's phase, and as a single request, it is lent no
        // tree: the index names such a reader nothing, though it holds the
        // prompt for worker 2.
        for phase in [other, Phase::Single] {
            // The list's table is read anew, for the phase asked.
            bed.pool = PoolAffinity::default();
            let named = bed.decide_keyed(&at(phase), Some(key()), None);
            assert_eq!(named, Some(Named::default()), "{side:?} at {phase:?}");
        }
    }
}

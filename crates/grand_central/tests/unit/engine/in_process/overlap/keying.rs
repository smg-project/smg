//! How a record of sent prefixes is keyed: the depths it keys a request at
//! under a hash index, the request it keys nothing of under either kind of
//! index, and what a record keyed another way keeps of the one it replaces.

use super::*;

/// Under a hash index the record of sent prefixes keys a request at the
/// whole blocks under each boundary of the view, each depth once
/// ([`Table::depths`]). A boundary under one block is no depth, and two
/// boundaries that end in one block are one depth, whichever block it is:
/// the same fold is keyed once. Two of the view's boundaries here end in
/// the first block and two in the third.
#[test]
fn two_boundaries_that_end_in_one_block_are_one_depth() {
    let (affinity, _, _) = hosted(false);
    // Half a block, one block, a block and a half, three blocks, three and
    // a half.
    let boundaries = [
        BLOCK / 2,
        BLOCK,
        BLOCK + BLOCK / 2,
        3 * BLOCK,
        3 * BLOCK + BLOCK / 2,
    ];
    let bed = Bed::new(affinity, hashed_at(&boundaries, 60), 4);
    let asked = prompt(1_000, 4);
    let facts = request(&asked, 7, NOW);
    let list = Asked {
        affinity: &bed.affinity,
        spec: &bed.spec,
        workers: &bed.workers,
        ids: &bed.ids,
        model: MODEL,
        phase: Phase::Single,
        now: NOW,
    };
    let depths: Vec<usize> = bed.pool.with_table(&list, |table| {
        let keyed = table.boundaries.as_deref().expect("a hash index's table");
        assert_eq!(keyed, boundaries, "the view's own boundaries");
        table.depths(keyed, &facts).collect()
    });
    assert_eq!(depths, [1, 3]);
}

/// How many keys the record of sent prefixes folds of `facts` under the
/// bed's document ([`Table::fold_keys`]).
fn keys_of(bed: &Bed, facts: &RequestFacts<'_>) -> usize {
    let list = Asked {
        affinity: &bed.affinity,
        spec: &bed.spec,
        workers: &bed.workers,
        ids: &bed.ids,
        model: MODEL,
        phase: Phase::Single,
        now: NOW,
    };
    bed.pool.with_table(&list, |table| {
        let mut keys = Vec::new();
        table.fold_keys(&mut keys, facts);
        keys.len()
    })
}

/// What a host hashes of a prompt of `count` token ids by blocks of
/// `size`.
fn sized(size: u32, count: u32) -> PromptHashes {
    let ids: Vec<u32> = (1_000..1_000 + count).collect();
    let spec = preset("cache_aware");
    PromptHashes::under_document(&spec, Some(size), Some(&ids), None, HashSeeds::PLAIN)
}

/// Under a tree index a request of token ids that holds no whole block has
/// no key of the record of sent prefixes ([`Table::under_one_block`]). The
/// classic policy's tree stores a prompt's whole pages and none of a
/// prompt under one page, and its accounting keys a prompt's whole blocks
/// (`CacheAwarePolicy`, `model_gateway/src/policies/cache_aware.rs`).
///
/// A block is counted by the size that hashed the prompt, the request's
/// own, whatever the view's. A prompt hashed by blocks of half the view's
/// size holds a block of its own under one of the view's. One hashed by
/// blocks of twice that size holds none past one of the view's. A request
/// whose host states no count of its ids keeps its key. So does one that
/// carries a second hash, whatever count its host states, and one hashed
/// by its text.
#[test]
fn under_a_tree_index_a_prompt_under_one_block_has_no_key() {
    let (affinity, _, _) = hosted(false);
    let tree = Bed::new(affinity, preset("cache_aware"), 2);
    // The size that hashed the prompt, the prompt's ids, its keys.
    let rows = [
        (BLOCK, BLOCK / 2, 0),
        (BLOCK, BLOCK - 1, 0),
        (BLOCK, BLOCK, 1),
        (BLOCK, BLOCK + BLOCK / 2, 1),
        (BLOCK, 3 * BLOCK, 3),
        (BLOCK / 2, BLOCK / 2 + 2, 1),
        (2 * BLOCK, BLOCK + BLOCK / 2, 0),
    ];
    for (size, count, keys) in rows {
        let asked = sized(size, count);
        let facts = request(&asked, 7, NOW);
        assert_eq!(keys_of(&tree, &facts), keys, "{count} ids by {size}");
    }
    // No count stated: the request is read as holding a block.
    let short = sized(BLOCK, BLOCK / 2);
    let mut uncounted = request(&short, 7, NOW);
    uncounted.prompt_tokens = 0;
    assert_eq!(keys_of(&tree, &uncounted), 1);
    // Two hashes beside a count of half a block: each is a whole block's.
    let long = sized(BLOCK, 2 * BLOCK);
    let mut miscounted = request(&long, 7, NOW);
    miscounted.prompt_tokens = BLOCK / 2;
    assert_eq!(keys_of(&tree, &miscounted), 2);
    // A text of one window whose host states a count of half a block.
    let window = worded(&text(1_000, 1));
    let mut stated = request(&window, 7, NOW);
    stated.prompt_tokens = BLOCK / 2;
    assert_eq!(keys_of(&tree, &stated), 1);
}

/// Under a hash index too a request of token ids that holds no whole block
/// has no key of the record of sent prefixes ([`Table::under_one_block`]).
/// It shows where the view's first boundary is one block: such a prompt
/// carries one hash of what it has, and that hash is no block's. The
/// classic policy's placement map keys no prompt shorter than its first
/// boundary and sends it by expected wait (`CacheAwarePolicy`,
/// `model_gateway/src/policies/cache_aware.rs`, its `short_request`
/// branch).
///
/// A prompt of one whole block keeps its key at that boundary, and so does
/// a request whose host states no count of its ids. Under a first boundary
/// of two blocks a prompt of one block has no key, as before.
#[test]
fn under_a_hash_index_a_prompt_under_one_block_has_no_key() {
    let (affinity, _, _) = hosted(false);
    let hash = Bed::new(affinity, hashed_at(&[BLOCK], 60), 2);
    // The prompt's ids, its keys.
    let rows = [
        (BLOCK / 2, 0),
        (BLOCK - 1, 0),
        (BLOCK, 1),
        (BLOCK + BLOCK / 2, 1),
        (3 * BLOCK, 1),
    ];
    for (count, keys) in rows {
        let asked = sized(BLOCK, count);
        let facts = request(&asked, 7, NOW);
        assert_eq!(keys_of(&hash, &facts), keys, "{count} ids");
    }
    // No count stated: the request is read as holding a block.
    let short = sized(BLOCK, BLOCK / 2);
    let mut uncounted = request(&short, 7, NOW);
    uncounted.prompt_tokens = 0;
    assert_eq!(keys_of(&hash, &uncounted), 1);

    let (affinity, _, _) = hosted(false);
    let deeper = Bed::new(affinity, hashed_at(&[2 * BLOCK], 60), 2);
    let whole = sized(BLOCK, BLOCK);
    assert_eq!(keys_of(&deeper, &request(&whole, 7, NOW)), 0);
    assert_eq!(keys_of(&deeper, &request(&short, 7, NOW)), 0);
}

/// Under a tree index a pair's side records nothing of a prompt under one
/// block. Its host lends no tree, so the side's column reads the record. A
/// pick behind such a prompt writes no placement, and the prompt asked
/// again is handed a column that holds nobody. A prompt of one whole block
/// is written for its pick, and the side's column then holds that worker.
#[test]
fn a_pairs_side_records_nothing_of_a_prompt_under_one_block() {
    let (affinity, _, _) = hosted(false);
    let bed = Bed::new(affinity, paired(), 3);
    let nobody = [(0, 0); 3];
    let side = |asked: &PromptHashes| {
        let facts = request(asked, 7, NOW + MS);
        held(&bed.column(&facts, Phase::Prefill).0)
    };
    // A request of the prompt, with the second prefill picked behind it.
    let send = |asked: &PromptHashes| {
        let facts = request(asked, 7, NOW);
        let (filled, read) = bed.column(&facts, Phase::Prefill);
        assert_eq!(held(&filled), nobody);
        let read = read.expect("the record speaks for a prefill");
        record_by_column(&bed.pool, Phase::Prefill, &facts, read, &filled, bed.ids[1]);
    };
    let short = sized(BLOCK, BLOCK - 1);
    send(&short);
    assert_eq!(recorded_blocks(&bed), 0, "no key, so no placement");
    assert_eq!(side(&short), nobody);
    let whole = sized(BLOCK, BLOCK);
    send(&whole);
    assert_eq!(recorded_blocks(&bed), 1);
    assert_eq!(side(&whole), [(0, 0), (0, 1), (0, 0)]);
}

/// Under an accounting time a single request of a prompt under one block
/// is recorded for nobody and names nobody inside the time. The classic
/// policy's accounting keys a dispatch by the hashes of the prompt's whole
/// blocks and books none for a prompt with no whole block
/// (`select_worker_event_driven`,
/// `model_gateway/src/policies/cache_aware.rs`). A prompt of one whole
/// block names its worker, as before.
#[test]
fn under_an_accounting_time_a_prompt_under_one_block_names_nobody() {
    let bed = accounting_bed(Some(200));
    let short = sized(BLOCK, BLOCK - 1);
    bed.decide(&request(&short, 7, NOW), Some(2));
    assert_eq!(recorded_blocks(&bed), 0);
    assert!(bed.holders(&short, NOW + 100 * MS).is_empty());
    let whole = sized(BLOCK, BLOCK);
    bed.decide(&request(&whole, 7, NOW), Some(2));
    assert_eq!(recorded_blocks(&bed), 1);
    assert_eq!(bed.holders(&whole, NOW + 100 * MS), [(2, 0, 1)]);
}

/// A record keyed another way takes the place of its model's record, as at
/// a reload to another kind of index or to other boundaries
/// ([`Affinity::record_of`]). What the old record left out stays in the
/// total ([`Affinity::left_out`]), and the new one begins its count of
/// leaves past the old one's, so a write that read the old count names no
/// worker of the new record.
#[test]
fn a_record_keyed_anew_counts_on_from_the_one_it_replaces() {
    let affinity = Affinity::default();
    // A record of blocks that was told three leaves, with two writes
    // counted as left out.
    let old = affinity.record_of(MODEL, 8, 1, false, None);
    for worker in 1..=3 {
        affinity.forget(WorkerId(worker));
    }
    old.left_out.store(2, Ordering::Relaxed);
    drop(old);
    // The same model, keyed at a view's boundaries.
    let boundaries = [2 * BLOCK, 4 * BLOCK];
    let anew = affinity.record_of(MODEL, 8, 1, false, Some(&boundaries[..]));
    let leaves = anew.left.load(Ordering::Relaxed);
    assert_eq!(leaves, 4, "past the three leaves of the record it replaces");
    assert_eq!(affinity.left_out(), 2, "what that record left out is kept");
    // The same model, keyed at other boundaries: another way too.
    anew.left_out.store(1, Ordering::Relaxed);
    drop(anew);
    let moved = [BLOCK, 3 * BLOCK];
    let again = affinity.record_of(MODEL, 8, 1, false, Some(&moved[..]));
    let leaves = again.left.load(Ordering::Relaxed);
    assert_eq!(leaves, 5, "past the count of the record keyed at the first");
    assert_eq!(affinity.left_out(), 3, "and what that record left out too");
}

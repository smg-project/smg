//! For single requests hashed by token IDs here, one prefix stage reading events suffices to
//! skip record reads and writes once the table sees a nonempty index, even for workers with
//! no blocks. Text skips the event index, so the record covers every worker in a full tree-mode
//! column. In hash mode it covers every worker for token hashes when the profile reads only sent
//! prefixes. The writing thread can see its own pending write in either case.

use super::*;

#[test]
fn the_index_decides_a_single_request_of_token_ids_alone() {
    let (affinity, _, index) = hosted(true);
    let index = index.expect("the index");
    let asked = prompt(1_000, 4);
    let bed = Bed::new(affinity, handed_whole(), 4);
    // This host withholds the empty index.
    bed.decide(&request(&asked, 7, NOW), Some(3));
    assert_eq!(bed.holding(&asked, NOW), [(3, 0, 4)]);
    let (filled_before, before) = bed.column(&request(&asked, 7, NOW), Phase::Single);
    let before = before.expect("the record speaks while the index holds no block");
    store(&index, 0, &hashes_of(&asked)[..2]);
    assert_eq!(bed.holding(&asked, NOW + SECOND), [(0, 2, 0)]);
    let later = request(&asked, 7, NOW + SECOND);
    let (column, read) = bed.column(&later, Phase::Single);
    assert_eq!(held(&column), [(2, 0), (0, 0), (0, 0), (0, 0)]);
    assert!(read.is_none(), "the fill reads no record");
    // Even for an earlier column, the write must check the current table and skip the record here.
    bed.decide(&later, Some(2));
    let (list, id) = (&bed.pool, bed.ids[1]);
    record_by_column(list, Phase::Single, &later, before, &filled_before, id);
    assert_eq!(bed.holding(&asked, NOW + SECOND), [(0, 2, 0)]);
    {
        let standing = bed.pool.table.load();
        let table = standing.as_deref().expect("the list's table");
        let record = table.record.as_ref().expect("the model's record");
        assert_eq!(record.predictor.read().len(), 4, "one pick's blocks");
    }
    let words = worded(&text(1_000, 4));
    bed.decide(&request(&words, 7, NOW + SECOND), Some(2));
    assert_eq!(bed.holding(&words, NOW + SECOND), [(2, 0, 4)]);
}

#[test]
fn a_request_of_text_is_recorded_for_a_worker_the_index_holds_blocks_for() {
    let (affinity, _, index) = hosted(true);
    let index = index.expect("the index");
    let tokens = prompt(1_000, 4);
    store(&index, 0, &hashes_of(&tokens)[..2]);
    let bed = Bed::new(affinity, handed_whole(), 4);
    let said = text(1_000, 4);
    let asked = worded(&said);
    let facts = request(&asked, 7, NOW);
    assert_eq!(
        (facts.hash_kind, facts.block_hashes.len()),
        (HashKind::Text, 4)
    );
    assert!(
        bed.holding(&asked, NOW).is_empty(),
        "nobody was sent the text, whatever the index holds"
    );
    bed.decide(&facts, Some(0));
    assert_eq!(bed.holding(&asked, NOW), [(0, 0, 4)]);
    let record = {
        let records = bed.affinity.records.lock();
        Arc::clone(records.get(MODEL).expect("the model's record"))
    };
    assert_eq!(record.predictor.read().len(), 4, "one placement a window");

    bed.decide(&request(&tokens, 7, NOW), Some(0));
    assert_eq!(bed.holding(&tokens, NOW), [(0, 2, 0)]);
    assert_eq!(
        record.predictor.read().len(),
        4,
        "a token request's pick of the worker writes nothing"
    );

    let waiting = text(5_000, 4);
    let waiting = worded(&waiting);
    {
        let _reader = record.predictor.read();
        bed.decide(&request(&waiting, 7, NOW), Some(0));
    }
    assert_eq!(record.predictor.read().len(), 4, "the write waits");
    assert_eq!(bed.holding(&waiting, NOW), [(0, 0, 4)]);
    assert_eq!(bed.affinity.left_out(), 0);
}

/// Classic keeps one policy per model. Without event blocks its token-tree path matches and
/// stores in one walk. It has no tree-only setting beside a nonempty index.
#[test]
fn a_profile_that_reads_sent_prefixes_alone_is_named_a_worker_the_index_holds_blocks_for() {
    let (affinity, _, index) = hosted(true);
    let index = index.expect("the index");
    let other = hashes_of(&prompt(9_000, 1));
    store(&index, 0, &other);
    store(&index, 1, &other);
    let asked = prompt(1_000, 4);
    let facts = request(&asked, 7, NOW);

    let merged = Bed::new(affinity, recorded("cache_aware"), 2);
    merged.decide(&facts, Some(1));
    assert!(
        merged.holders(&asked, NOW).is_empty(),
        "the preset's pick of a worker with a block writes nothing"
    );

    // The same list, index and record under the profile that reads alone.
    let alone = Bed {
        pool: PoolAffinity::default(),
        spec: alone_sampled_as(2, keyed_by_block),
        ..merged
    };
    assert!(
        alone.holders(&asked, NOW).is_empty(),
        "no send the preset placed there is known"
    );
    alone.decide(&facts, Some(1));
    assert_eq!(alone.holders(&asked, NOW), [(1, 0, 4)]);
    let record = {
        let standing = alone.pool.table.load();
        let table = standing.as_deref().expect("the list's table");
        assert!(
            table.reader.alone() && !table.unheard_any,
            "the index holds a block for every worker"
        );
        Arc::clone(table.record.as_ref().expect("the model's record"))
    };
    assert_eq!(record.predictor.read().len(), 4, "one placement a block");

    let waiting = prompt(5_000, 4);
    {
        let _reader = record.predictor.read();
        alone.decide(&request(&waiting, 7, NOW), Some(0));
    }
    assert_eq!(record.predictor.read().len(), 4, "the write waits");
    assert_eq!(alone.holders(&waiting, NOW), [(0, 0, 4)]);

    store(&index, 1, &hashes_of(&asked));
    assert_eq!(alone.holders(&asked, NOW + SECOND), [(1, 4, 4)]);
    assert_eq!(alone.affinity.left_out(), 0);
}

/// In hash mode with a predictor-only prefix source, a worker drawn by both sources takes two
/// slots before merging into one row with both counts. The sample may end up short.
#[test]
fn a_worker_the_record_and_the_index_both_name_stands_once_in_a_naming() {
    let (affinity, _, index) = hosted(true);
    let index = index.expect("the index");
    let asked = prompt(1_000, 4);
    for at in 0..3 {
        store(&index, at, &hashes_of(&asked));
    }
    let bed = Bed::new(affinity, alone_sampled_as(2, keyed_by_block), 3);
    bed.decide(&request(&asked, 7, NOW), Some(1));
    let mut short = 0;
    for seed in 0..32 {
        let named = bed.decide(&request(&asked, seed, NOW), None);
        match named.expect("rows").holders[..] {
            [(1, 4, 4)] => short += 1,
            [(0, 4, 0), (1, 0, 4)] | [(1, 0, 4), (2, 4, 0)] => {}
            ref other => panic!("seed {seed}: {other:?}"),
        }
    }
    assert!(
        (1..32).contains(&short),
        "{short} of 32 namings stand one short"
    );
}

/// For this event reader, both the decode column and a standalone decode must skip deeper sends
/// to indexed workers, including pending writes, to find the shorter prefix sent to worker 2.
#[test]
fn a_profile_that_reads_cache_events_is_named_no_send_to_a_worker_the_index_holds_blocks_for() {
    let (affinity, _, index) = hosted(true);
    let index = index.expect("the index");
    let other = hashes_of(&prompt(9_000, 1));
    store(&index, 0, &other);
    store(&index, 1, &other);
    // Worker 2 has no indexed block, so the decode side records both prefixes for it.
    let side = Bed::new(affinity, paired_as(keyed_by_block), 3);
    let (written, waiting) = (prompt(1_000, 4), prompt(5_000, 4));
    for first in [1_000, 5_000] {
        let begun = prompt(first, 2);
        let facts = request(&begun, 7, NOW);
        let (column_of, read) = side.column(&facts, Phase::Decode);
        let read = read.expect("the record speaks for the third worker");
        let (list, id) = (&side.pool, side.ids[2]);
        record_by_column(list, Phase::Decode, &facts, read, &column_of, id);
    }
    let holds = |side: &Bed| {
        [&written, &waiting].map(|prompt| {
            let facts = request(prompt, 7, NOW);
            let (column_of, _) = side.column(&facts, Phase::Decode);
            let asked_alone = RequestFacts {
                phase: Phase::Decode,
                ..facts
            };
            let named = side.decide(&asked_alone, None).expect("rows");
            (held(&column_of), named.holders)
        })
    };
    let short = (vec![(0, 0), (0, 0), (0, 2)], vec![(2, 0, 2)]);
    assert_eq!(holds(&side), [short.clone(), short.clone()]);

    // The other profile writes one full prompt and keeps the second write pending on its thread.
    let alone = Bed {
        pool: PoolAffinity::default(),
        spec: alone_sampled_as(2, keyed_by_block),
        ..side
    };
    alone.decide(&request(&written, 7, NOW), Some(1));
    let record = {
        let standing = alone.pool.table.load();
        let table = standing.as_deref().expect("the list's table");
        Arc::clone(table.record.as_ref().expect("the model's record"))
    };
    let placements = record.predictor.read().len();
    {
        let _reader = record.predictor.read();
        alone.decide(&request(&waiting, 7, NOW), Some(0));
    }
    assert_eq!(record.predictor.read().len(), placements, "the write waits");
    assert_eq!(alone.holders(&written, NOW), [(1, 0, 4)]);
    assert_eq!(alone.holders(&waiting, NOW), [(0, 0, 4)]);

    let side = Bed {
        pool: PoolAffinity::default(),
        spec: paired_as(keyed_by_block),
        ..alone
    };
    assert_eq!(holds(&side), [short.clone(), short]);
    let merged = Bed {
        pool: PoolAffinity::default(),
        spec: recorded("cache_aware"),
        ..side
    };
    assert!(merged.holders(&written, NOW).is_empty());
    assert!(merged.holders(&waiting, NOW).is_empty());
    assert_eq!(merged.affinity.left_out(), 0);
}

#[test]
fn a_pool_whose_workers_are_all_heard_reads_the_record_for_a_request_of_text() {
    let (affinity, _, index) = hosted(true);
    let index = index.expect("the index");
    let other = hashes_of(&prompt(9_000, 1));
    store(&index, 0, &other);
    store(&index, 1, &other);
    let bed = Bed::new(affinity, handed_whole(), 2);
    let said = text(1_000, 4);
    let asked = worded(&said);
    let tokens = prompt(1_000, 4);

    assert_eq!(
        bed.handed(&request(&asked, 7, NOW), Some(1)),
        [(0, 0); 2],
        "nobody was sent the text before this pick"
    );
    assert_eq!(bed.holding(&asked, NOW), [(1, 0, 4)]);
    bed.decide(&request(&tokens, 7, NOW), Some(1));
    assert!(
        bed.holding(&tokens, NOW).is_empty(),
        "a token request's pick writes nothing"
    );

    let standing = bed.pool.table.load();
    let table = standing.as_deref().expect("the list's table");
    assert!(
        table.heard_any && !table.unheard_any,
        "the index holds a block for every worker"
    );
    let record = table.record.as_ref().expect("the model's record");
    assert_eq!(record.predictor.read().len(), 4, "the text's four windows");
    let reads = |prompt: &PromptHashes| {
        let (mut buffers, mut column) = (Buffers::new(), Column::default());
        let read = table.fill(
            &request(prompt, 7, NOW),
            table.reader,
            &mut buffers,
            &mut column,
            table.column.len(),
        );
        (read.is_some(), buffers.keys.len())
    };
    assert_eq!(reads(&asked), (true, 4), "a request of text reads it");
    assert_eq!(reads(&tokens), (false, 0), "a token request reads none");
}

/// The table holds the index, so it detects the last block leaving. The next hash-mode decision
/// here reads and writes the record without waiting for the one-second refresh.
#[test]
fn a_list_under_an_index_that_holds_a_block_reads_no_record() {
    let (affinity, _, index) = hosted(true);
    let index = index.expect("the index");
    let bed = Bed::new(affinity, recorded("cache_aware"), 2);
    let asked = prompt(1_000, 4);
    let other = hashes_of(&prompt(9_000, 1))[0];

    // Keep each worker's block map for the matching clear.
    let mut stored = [0, 1].map(|at| {
        let number = index.intern_worker(&address(at)).expect("a worker number");
        let mut map = ChainBlockMap::new();
        let block = StoredBlock {
            seq_hash: other.into(),
            content_hash: ContentHash(other),
        };
        index
            .apply_stored(number, &[block], None, &mut map)
            .expect("a stored block");
        (number, map)
    });

    let check = |now, reads| {
        let facts = request(&asked, 7, now);
        let named = bed.decide(&facts, Some(0)).expect("rows");
        assert!(
            named.holders.is_empty(),
            "no worker holds the prefix before this pick"
        );

        let standing = bed.pool.table.load();
        let table = standing.as_deref().expect("the list's table");
        let record = table.record.as_ref().expect("the model's record");
        let placements = record.predictor.read().len();

        let mut buffers = Buffers::new();
        let read = table.name(&facts, None, &mut buffers);
        assert_eq!(read.is_some(), reads, "record read at {now}");
        let blocks = if reads { 4 } else { 0 };
        assert_eq!(buffers.keys.len(), blocks, "folded keys at {now}");
        assert_eq!(placements, blocks, "placements after the pick at {now}");
    };

    check(NOW, false);
    let (number, map) = &mut stored[0];
    index.apply_cleared(*number, map);
    check(NOW + SECOND, false);
    let (number, map) = &mut stored[1];
    index.apply_cleared(*number, map);
    check(NOW + SECOND + 1, true);
}

/// For this prefill reader, a worker number alone leaves predictions visible. On refresh even
/// a block of another prompt makes the index authoritative for that worker.
#[test]
fn an_empty_index_write_keeps_the_predicted_worker_named() {
    let (affinity, _, index) = hosted(true);
    let index = index.expect("the index");
    let prefills = Bed::new(affinity, paired(), 2);
    // Worker 1 keeps the model's event index nonempty throughout.
    let other = prompt(9_000, 1);
    store(&index, 1, &hashes_of(&other));
    let asked = prompt(1_000, 4);
    let facts = request(&asked, 7, NOW);
    let (column_of, read) = prefills.column(&facts, Phase::Prefill);
    let read = read.expect("the record speaks for the first prefill");
    record_by_column(
        &prefills.pool,
        Phase::Prefill,
        &facts,
        read,
        &column_of,
        prefills.ids[0],
    );

    store(&index, 0, &[]);
    let later = request(&asked, 7, NOW + SECOND);
    let (column_of, _) = prefills.column(&later, Phase::Prefill);
    assert_eq!(held(&column_of), [(0, 4), (0, 0)]);

    store(&index, 0, &hashes_of(&other));
    let later = request(&asked, 7, NOW + 2 * SECOND);
    let (column_of, _) = prefills.column(&later, Phase::Prefill);
    assert_eq!(
        held(&column_of),
        [(0, 0); 2],
        "the index speaks for the worker, and holds no block of the request"
    );
}

#[test]
fn a_stale_prediction_cannot_name_a_worker_the_index_already_names() {
    let (affinity, _, index) = hosted(true);
    let index = index.expect("the index");
    let bed = Bed::new(affinity, recorded("cache_aware"), 2);
    let asked = prompt(1_000, 4);

    bed.decide(&request(&asked, 7, NOW), Some(1))
        .expect("rows named");
    assert_eq!(bed.holders(&asked, NOW), [(1, 0, 4)]);

    store(&index, 1, &hashes_of(&asked));
    assert_eq!(
        bed.holders(&asked, NOW + SECOND),
        [(1, 4, 0)],
        "only the index names row 1 after the refresh"
    );
}

/// One prefix stage reads events and the other reads only sent prefixes.
fn mixed() -> AppliedSpec {
    mixed_as(|document| document)
}

fn mixed_as(change: impl FnOnce(PolicySpec) -> PolicySpec) -> AppliedSpec {
    use crate::document::spec::{AffinitySource, BestParams, PickStage, PrefixAffinityParams};

    let mut document = PolicySpec::preset("cache_aware").expect("the preset");
    let profile = document
        .profiles
        .get_mut("cache_aware")
        .expect("the preset profile");
    profile.pick = PickStage::Best(BestParams { sample: 1 }).into();
    profile.score.push(
        ScoreStage::PrefixAffinity(PrefixAffinityParams {
            weight: 0.01,
            source: Some(AffinitySource::Predictor),
            ..PrefixAffinityParams::default()
        })
        .into(),
    );
    let spec = AppliedSpec::validate(&change(document)).expect("valid mixed profile");
    assert_eq!(spec.engine().affinity_rows_cap(MODEL, Phase::Single), 1);
    spec
}

#[test]
fn a_stage_that_reads_cache_events_keeps_the_index_holders_first() {
    let (affinity, _, index) = hosted(true);
    let index = index.expect("the host index");
    let asked = prompt(1_000, 4);
    store(&index, 1, &hashes_of(&asked));
    let bed = Bed::new(affinity, mixed(), 2);
    let facts = request(&asked, 0, NOW);

    let cold = bed.decide(&facts, Some(0)).expect("named rows");
    assert_eq!(cold.holders, [(1, 4, 0)]);
    let (column, _) = bed.column(&facts, Phase::Single);
    assert_eq!(
        held(&column),
        [(0, 0), (4, 0)],
        "row 0 was sent the request, and no record holds it"
    );
    let warm = bed.decide(&facts, None).expect("named rows");
    assert_eq!(warm.holders, [(1, 4, 0)], "row 1 keeps the only slot");
}

/// This host withholds an empty index. The mixed profile uses the hash record where classic
/// tree mode would use the token tree for token IDs past the KV pressure check.
#[test]
fn a_mixed_profiles_request_under_an_empty_index_reads_and_writes_the_record() {
    let (affinity, _, _) = hosted(true);
    let bed = Bed::new(affinity, mixed_as(keyed_by_block), 2);
    let asked = prompt(1_000, 4);
    let facts = request(&asked, 0, NOW);

    let cold = bed.decide(&facts, Some(0)).expect("named rows");
    assert!(cold.holders.is_empty(), "nothing is sent yet");
    let (column, _) = bed.column(&facts, Phase::Single);
    assert_eq!(held(&column), [(0, 4), (0, 0)], "the record holds the pick");
    let warm = bed.decide(&facts, None).expect("named rows");
    assert_eq!(warm.holders, [(0, 0, 4)]);
}

/// Once the table sees event blocks, even a full sample of head sends adds no record entries
/// and cannot hide the indexed holder of the turn.
#[test]
fn a_hash_index_follows_the_cache_events_however_many_workers_were_sent_a_head() {
    use crate::document::spec::{IndexKind, IndexSpec};
    let (affinity, _, index) = hosted(true);
    let index = index.expect("the index");
    let mut document = PolicySpec::preset("cache_aware").expect("the preset");
    document.generation = 1;
    document.view.boundaries = vec![2 * BLOCK, 4 * BLOCK];
    let hash = IndexSpec {
        kind: IndexKind::Hash,
        ..IndexSpec::default()
    };
    document.index.insert("*".into(), hash);
    let spec = AppliedSpec::validate(&document).expect("the document validates");
    let bed = Bed::new(affinity, spec, 20);
    let head = prompt(1_000, 4);
    let turn = prompt(1_000, 6);
    for w in 0..4 {
        bed.decide(&request(&head, 7, NOW), Some(w));
    }
    assert_eq!(
        bed.holders(&turn, NOW),
        [(0, 0, 4), (1, 0, 4), (2, 0, 4), (3, 0, 4)]
    );
    store(&index, 19, &hashes_of(&turn));
    for w in 0..16 {
        bed.decide(&request(&head, 7, NOW + SECOND), Some(w));
    }
    assert_eq!(bed.holders(&turn, NOW + SECOND), [(19, 6, 0)]);
}

//! The record beside an index of cache events: which of the two speaks for
//! a request of token ids, for one of text and for a worker the index
//! holds no block for, while the index holds a block and while it holds
//! none, under a profile that reads sent prefixes alone, cache events too,
//! or each in a stage of its own.

use super::*;

/// A single request of token ids under a model whose index holds a block
/// is decided by the index alone, where its profile is handed the column
/// whole too: the record of sent prefixes is neither read nor written for
/// it. A worker the record holds the request for is read no more once the
/// index holds a block, and a pick beside the index leaves no entry. A
/// request of text reads no index, and the record speaks for it as before.
///
/// The classic policy takes its event path wherever the model's index
/// holds a block and the request holds token ids, and reads no tree there
/// (`event_index_for` and `select_worker_scanned` in
/// `model_gateway/src/policies/cache_aware.rs`).
#[test]
fn the_index_decides_a_single_request_of_token_ids_alone() {
    let (affinity, _, index) = hosted(true);
    let index = index.expect("the index");
    let asked = prompt(1_000, 4);
    let bed = Bed::new(affinity, handed_whole(), 4);
    // The index holds no block yet, so its host hands none: the record
    // takes the request's prefix for the fourth worker.
    bed.decide(&request(&asked, 7, NOW), Some(3));
    assert_eq!(bed.holding(&asked, NOW), [(3, 0, 4)]);
    // A column filled beside no index keeps what it read of the record.
    let (filled_before, before) = bed.column(&request(&asked, 7, NOW), Phase::Single);
    let before = before.expect("the record speaks while the index holds no block");
    // The index holds two of the request's blocks for the first worker, and
    // decides alone from the table's next read.
    store(&index, 0, &hashes_of(&asked)[..2]);
    assert_eq!(bed.holding(&asked, NOW + SECOND), [(0, 2, 0)]);
    // The list's column reads no record either: the fourth worker's entry
    // holds no prefix.
    let later = request(&asked, 7, NOW + SECOND);
    let (column, read) = bed.column(&later, Phase::Single);
    assert_eq!(held(&column), [(2, 0), (0, 0), (0, 0), (0, 0)]);
    assert!(read.is_none(), "the fill reads no record");
    // A pick of a third worker writes nothing, and neither does a write
    // behind the column filled before the index held a block: the table
    // that stands is asked at the write. The record holds the first pick's
    // four blocks and no more.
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
    // The same windows as text: the record takes the pick's write.
    let words = worded(&text(1_000, 4));
    bed.decide(&request(&words, 7, NOW + SECOND), Some(2));
    assert_eq!(bed.holding(&words, NOW + SECOND), [(2, 0, 4)]);
}

/// A request hashed by its text asks no index, so the record of sent
/// prefixes speaks for every worker of its list's column. The pick of a
/// worker the index holds blocks for writes the text's prefix for it, and
/// the column of the repeat holds it. So does a write that met a held
/// record and waits with its thread. Among its cache-aware roads the
/// classic router sends a request with no token ids to its tree of sent
/// texts, whatever its index of cache events holds (`select_worker_scanned`
/// and `select_worker_with_text` in
/// `model_gateway/src/policies/cache_aware.rs`).
///
/// A request hashed by token blocks answers as before beside it: its pick of
/// that worker writes no entry, and the index alone speaks for the worker.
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

    // Another text's write meets a held record: its thread reads it kept.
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

/// A profile whose prefix stage reads sent prefixes alone
/// (`source: predictor`) is named the worker a request with token ids was
/// sent to, though the index holds a block for that worker, and its pick of
/// such a worker is written. No stage of it reads what the index holds, so
/// the record speaks to it for every worker of its list. So does a write
/// that met a held record and waits with its thread. Before, the record was
/// neither read nor written for such a worker, and the request was never
/// named one.
///
/// The gateway's own cache-aware selection reads its approximate token tree
/// alone where the model has no index of cache events that holds a block
/// (`select_worker_scanned` and `event_index_for`,
/// `model_gateway/src/policies/cache_aware.rs`). There one walk of the tree
/// matches a request with token ids against every worker a prefix was sent
/// to and stores it for the worker chosen (`select_worker_with_tokens`). It
/// has no setting that reads the tree alone beside an index that holds
/// blocks, and it keeps one policy a model
/// (`model_gateway/src/policies/registry.rs:242`): the reading beside an
/// index is the engine's own.
///
/// The preset, whose prefix stage reads cache events too, answers as before
/// over the same list: its pick of such a worker writes nothing. So the
/// profile that reads alone knows no send the preset placed there. Once the
/// index holds the request for the worker the record names, the two stand as
/// one holder with both counts.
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

    // Another prompt's write meets a held record: its thread reads it kept.
    let waiting = prompt(5_000, 4);
    {
        let _reader = record.predictor.read();
        alone.decide(&request(&waiting, 7, NOW), Some(0));
    }
    assert_eq!(record.predictor.read().len(), 4, "the write waits");
    assert_eq!(alone.holders(&waiting, NOW), [(0, 0, 4)]);

    // The table read a second on finds the request's blocks in the index.
    store(&index, 1, &hashes_of(&asked));
    assert_eq!(alone.holders(&asked, NOW + SECOND), [(1, 4, 4)]);
    assert_eq!(alone.affinity.left_out(), 0);
}

/// Under a hash index and a profile that reads sent prefixes alone, a
/// worker the record and the index both name stands once in a naming, with
/// both counts. The
/// record's holders are named first and the index is asked in the room they
/// leave. Such a worker has taken two of the sample's places before the two
/// are made one, so the naming can stand short of the sample, by an entry
/// of the index's own.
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
            // The index's one place went to the worker the record named.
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

/// A profile that reads cache events too is named no send to a worker the
/// index holds a block for, beside a profile that reads sent prefixes alone
/// over the same list and record. The second sent a whole prompt to such a
/// worker, and keeps another such write with its thread where it met a held
/// record. A pair's decode side under the first reads past both: it still
/// holds the shorter prefix it sent itself to a worker with no block, for
/// that worker alone, in its list's column and in the holders a decode
/// asked alone is named. A single request under the first is named no send
/// at all: the index decides it alone.
#[test]
fn a_profile_that_reads_cache_events_is_named_no_send_to_a_worker_the_index_holds_blocks_for() {
    let (affinity, _, index) = hosted(true);
    let index = index.expect("the index");
    let other = hashes_of(&prompt(9_000, 1));
    store(&index, 0, &other);
    store(&index, 1, &other);
    // The index holds no block for the third worker: the decode side's
    // sends to it are written, two blocks of each prompt.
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
    // What the side holds of each whole prompt: its list's column, and the
    // holders a decode asked alone is named.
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

    // The profile that reads alone sends each whole prompt to a worker with
    // a block: one write stands in the record, the other waits.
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

    // The side holds no more: the second worker was sent the first prompt's
    // two blocks too, and neither its entry nor a naming holds them.
    let side = Bed {
        pool: PoolAffinity::default(),
        spec: paired_as(keyed_by_block),
        ..alone
    };
    assert_eq!(holds(&side), [short.clone(), short]);
    // A single request under the preset is named neither profile's send.
    let merged = Bed {
        pool: PoolAffinity::default(),
        spec: recorded("cache_aware"),
        ..side
    };
    assert!(merged.holders(&written, NOW).is_empty());
    assert!(merged.holders(&waiting, NOW).is_empty());
    assert_eq!(merged.affinity.left_out(), 0);
}

/// A column whose every worker the index holds a block for still reads the
/// record for a request hashed by its text, and writes its pick there: such
/// a request asks the index nothing. The classic router reads its tree of
/// sent texts for a request with no token ids, however many workers its
/// index of cache events names
/// (`select_worker_scanned` and `select_worker_with_text`,
/// `model_gateway/src/policies/cache_aware.rs`). A
/// request hashed by token blocks reads no record over the same list and
/// writes none, as before.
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

/// A single request of token ids under an index that holds a block reads
/// no record and writes none, whoever of the list the index speaks for: a
/// naming folds no key and a pick leaves no entry. Once the index holds no
/// block it says so, the next decision reads the table again, and under a
/// hash index, as here, the record is read and written from that decision
/// on: the table's second is not waited for.
#[test]
fn a_list_under_an_index_that_holds_a_block_reads_no_record() {
    let (affinity, _, index) = hosted(true);
    let index = index.expect("the index");
    let bed = Bed::new(affinity, recorded("cache_aware"), 2);
    let asked = prompt(1_000, 4);
    let other = hashes_of(&prompt(9_000, 1))[0];

    // Each worker holds one block of another prompt. Its block map is kept
    // for its clear.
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
    // The first worker's block leaves: the index speaks for the second
    // alone, and still decides alone.
    let (number, map) = &mut stored[0];
    index.apply_cleared(*number, map);
    check(NOW + SECOND, false);
    // The last block leaves. The table that stands holds the index, which
    // says it holds none: the next decision reads the table again inside
    // its second, and that one is handed no index.
    let (number, map) = &mut stored[1];
    index.apply_cleared(*number, map);
    check(NOW + SECOND + 1, true);
}

/// A worker the index numbers and holds no block for is the record's to
/// speak for, where the record is asked for a request of token ids: here
/// for a side of a pair, which keeps the record beside an index. An empty
/// write of the worker's events leaves its entry of the side's column
/// holding the prefix it was sent. Once the index holds a block for it the
/// index speaks for it, and the record names it no more.
#[test]
fn an_empty_index_write_keeps_the_predicted_worker_named() {
    let (affinity, _, index) = hosted(true);
    let index = index.expect("the index");
    let prefills = Bed::new(affinity, paired(), 2);
    // The index holds a block throughout, the second worker's, as an
    // index its host lends does.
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

/// A worker the record names until the index holds blocks for it is named
/// by the index alone from the next read of the table: its entry in the
/// record names no second row.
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

/// The cache-aware preset with a second prefix stage, which reads the
/// record alone, under a pick of the best of one: a profile one stage of
/// which reads cache events and another does not.
fn mixed() -> AppliedSpec {
    mixed_as(|document| document)
}

/// [`mixed`], its document as `change` leaves it.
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

/// One prefix stage that reads cache events has the index decide a single
/// request of token ids alone, whatever another reads. Beside a stage
/// that reads the record alone, the record is neither read nor written:
/// the worker the index names keeps a sample of one after the request
/// went to another worker, whose column entry holds no prefix.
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

/// Nor does the index decide alone while it holds no block: its host hands
/// no index then, and the record takes a request of token ids as it does
/// under a profile whose every prefix stage reads cache events.
///
/// The classic policy reads its token tree while its index is empty
/// (`event_index_for` in `model_gateway/src/policies/cache_aware.rs`).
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

/// Under a hash index a model's cache events are followed wherever they
/// hold a block, however many workers were sent a request's head. Before
/// the model's first cache event the record names the workers the head was
/// sent to. From it on the index decides alone: sixteen more picks of the
/// head, the preset's whole sample, write nothing and hide nothing.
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
    // From the table's next read the index holds the turn's six blocks for
    // the last worker of the list.
    store(&index, 19, &hashes_of(&turn));
    for w in 0..16 {
        bed.decide(&request(&head, 7, NOW + SECOND), Some(w));
    }
    assert_eq!(bed.holders(&turn, NOW + SECOND), [(19, 6, 0)]);
}

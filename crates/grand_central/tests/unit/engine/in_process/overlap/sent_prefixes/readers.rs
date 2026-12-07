//! The record read by a reader's own word: the stock profile's decision
//! over the rows named, a pair side's column, a decode asked alone and a
//! single decision beside a pair's side, and a profile named no row,
//! which is handed the column whole.

use super::*;

/// The stock profile's whole decision over the rows named: a request goes
/// to the worker that holds its prefix by the index, whatever the seed
/// draws, and with no index to the worker its prefix was sent to before.
#[test]
fn the_engine_decides_by_the_rows_named() {
    const WORKERS: usize = 32;
    for indexed in [true, false] {
        let (affinity, _, index) = hosted(indexed);
        let asked = prompt(1_000, 8);
        if let Some(index) = &index {
            store(index, 7, &hashes_of(&asked));
        }
        let bed = Bed::new(affinity, recorded("cache_aware"), WORKERS);
        let rows = records(&bed.ids);
        let facts = PoolFacts {
            pool_size: WORKERS as u32,
            generation: 1,
            ..PoolFacts::default()
        };
        let mut scratch = Scratch::new();
        let mut place = |seed| {
            let mut request = request(&asked, seed, NOW);
            let decision = decide(
                &bed.affinity,
                &bed.pool,
                &bed.spec,
                &bed.workers,
                &bed.ids,
                &mut request,
                None,
                |_| None,
                || None,
                |_| true,
                |request| {
                    let engine = bed.spec.engine();
                    engine.decide(
                        request,
                        &facts,
                        &rows,
                        &Constraints::default(),
                        &mut scratch,
                    )
                },
            );
            let pick = decision.pick().expect("a pick");
            let target = pick.targets.first().expect("a target");
            assert_eq!(target.id, bed.ids[target.position as usize]);
            target.position
        };
        let first = place(1);
        if indexed {
            assert_eq!(first, 7);
        }
        for seed in 2..64 {
            assert_eq!(place(seed), first, "indexed: {indexed}, seed {seed}");
        }
    }
}

/// A pair side's column is read by its own profile's word of the record,
/// which its list's table reads from the document, and the write behind its
/// pick by the word of its read. Two documents decide over one list, one
/// record and one index, each through a table of its own, as a list's value
/// stands under each applied document. A side whose profile reads sent
/// prefixes alone is handed what was sent to a worker the index holds a
/// block for, and its pick of such a worker is written. A side whose
/// profile reads cache events too is handed none of it over the same list,
/// and its pick of such a worker writes nothing, as before: the reader that
/// reads alone knows no send the other placed there.
#[test]
fn a_sides_column_is_read_by_its_readers_word_of_the_record() {
    let pair = PolicySpec::pair_presets("cache_aware", "cache_aware");
    let mut pair = reading_alone(pair.expect("the pair presets"));
    pair.generation = 1;
    let read_alone = AppliedSpec::validate(&pair).expect("the pair document validates");
    let (affinity, _, index) = hosted(true);
    let index = index.expect("the index");
    let other = hashes_of(&prompt(9_000, 1));
    store(&index, 0, &other);
    store(&index, 1, &other);
    let prefills = Bed::new(affinity, paired(), 3);
    // The same list under the document whose sides read alone, through a
    // table of its own.
    let alone_pool = PoolAffinity::default();
    let asked = prompt(1_000, 4);
    let facts = request(&asked, 7, NOW);
    let side = |alone: bool| {
        let (pool, spec) = if alone {
            (&alone_pool, &read_alone)
        } else {
            (&prefills.pool, &prefills.spec)
        };
        let mut filled = Column::default();
        let read = column(
            &prefills.affinity,
            pool,
            spec,
            &prefills.workers,
            &prefills.ids,
            Phase::Prefill,
            &facts,
            &mut filled,
        );
        let read = read.expect("the record speaks for the third prefill");
        (filled.rows().to_vec(), read, pool)
    };
    let record = |(filled, read, pool): (Vec<AffinityFacts>, PrefixRead, &PoolAffinity)| {
        record_by_column(pool, Phase::Prefill, &facts, read, &filled, prefills.ids[1]);
    };
    let holds = |alone: bool| held(&side(alone).0);
    let nobody = [(0, 0); 3];

    // The second prefill picked behind the read of the side that reads cache
    // events: the index speaks for it to that reader, so nothing is written.
    assert_eq!(holds(false), nobody);
    record(side(false));
    assert_eq!(holds(true), nobody, "a pick read by the index's word");

    // The same pick behind the read of the side that reads alone is written.
    record(side(true));
    assert_eq!(holds(true), [(0, 0), (0, 4), (0, 0)]);
    assert_eq!(holds(false), nobody, "the index speaks to that reader");

    // Each table read both its words from its own document.
    let words = |pool: &PoolAffinity| {
        let standing = pool.table.load();
        let table = standing.as_deref().expect("the list's table");
        (table.reader.alone(), table.side_reader.alone())
    };
    assert_eq!(words(&prefills.pool), (false, false));
    assert_eq!(words(&alone_pool), (true, true));
    assert_eq!(prefills.affinity.left_out(), 0);
}

/// Under a tree index a decode asked alone and named its rows reads no
/// record of sent prefixes, whatever the pair's decode side reads. A
/// binding of the decode phase alone whose prefix stage reads cache
/// events alone (`source: index`) is listed ahead of a pair whose decode
/// profile reads sent prefixes alone. The decodes' pool keeps the record
/// for that side, and the table holds the two readers' words apart:
/// `false` for the request asked alone, `true` for the side. That request
/// is named its rows. So it is named the index's holder under a sample of
/// one, though the side sent the prompt to another worker, and none of its
/// picks is written: not of a worker the index holds a block for, and not
/// of a worker with no block. The side reads what it sent itself
/// throughout.
///
/// The classic router has no twin: it keeps one policy object for a pair's
/// decode side (`get_decode_policy` in
/// `model_gateway/src/policies/registry.rs`), which a pair's selection asks
/// (`pair_pass` in `model_gateway/src/routers/common/placement.rs`), so no
/// second policy decides over a side's list.
#[test]
fn a_decode_asked_alone_reads_no_record_beside_a_pairs_side() {
    use crate::document::spec::{AffinitySource, BestParams, PickStage, ScoreSpec};

    let pair = PolicySpec::pair_presets("round_robin", "cache_aware");
    let mut document = reading_alone(pair.expect("the pair presets"));
    document.generation = 1;
    let stock = PolicySpec::preset("cache_aware").expect("the preset");
    let mut ahead = stock.bindings[0].clone();
    ahead.matcher.phase = vec![Phase::Decode];
    ahead.profile = Some("ahead".into());
    document.bindings.insert(0, ahead);
    let by_index = stock.profiles.into_values().next();
    let mut by_index = by_index.expect("the preset's profile");
    for stage in &mut by_index.score {
        if let ScoreSpec::Params(ScoreStage::PrefixAffinity(prefix)) = stage {
            prefix.source = Some(AffinitySource::Index);
        }
    }
    by_index.pick = PickStage::Best(BestParams { sample: 1 }).into();
    document.profiles.insert("ahead".into(), by_index);
    let spec = AppliedSpec::validate(&document).expect("the document validates");
    let engine = spec.engine();
    assert!(!engine.reads_sent_for(MODEL, Phase::Decode));
    assert!(engine.side_reads_sent_alone(MODEL, Phase::Decode));
    assert_eq!(engine.pool_record_for(MODEL, Phase::Decode), Some(false));
    assert_eq!(engine.affinity_rows_cap(MODEL, Phase::Decode), 1);

    // The index holds the prompt for the third decode, another prompt's
    // block for the first two and nothing for the fourth.
    let (affinity, _, index) = hosted(true);
    let index = index.expect("the index");
    let asked = prompt(1_000, 4);
    let other = hashes_of(&prompt(9_000, 1));
    store(&index, 0, &other);
    store(&index, 1, &other);
    store(&index, 2, &hashes_of(&asked));
    let decodes = Bed::new(affinity, spec, 4);
    let paired = request(&asked, 7, NOW);
    let asked_alone = RequestFacts {
        phase: Phase::Decode,
        ..paired
    };
    let side = || {
        let mut filled = Column::default();
        let read = column(
            &decodes.affinity,
            &decodes.pool,
            &decodes.spec,
            &decodes.workers,
            &decodes.ids,
            Phase::Decode,
            &paired,
            &mut filled,
        );
        let read = read.expect("the record speaks to the side");
        (filled.rows().to_vec(), read)
    };
    let holds = || held(&side().0);

    // The pair's side sends the prompt to the second decode.
    let (filled, read) = side();
    assert_eq!(held(&filled), [(0, 0), (0, 0), (4, 0), (0, 0)]);
    record_by_column(
        &decodes.pool,
        Phase::Decode,
        &paired,
        read,
        &filled,
        decodes.ids[1],
    );
    let sent = [(0, 0), (0, 4), (4, 0), (0, 0)];
    assert_eq!(holds(), sent);

    // The decode request asked alone is named the index's holder, and
    // neither of its picks is written.
    let named = decodes.decide(&asked_alone, None).expect("rows");
    assert_eq!(named.holders, [(2, 4, 0)]);
    decodes.decide(&asked_alone, Some(0));
    assert_eq!(holds(), sent, "a pick of a worker with a block");
    decodes.decide(&asked_alone, Some(3));
    assert_eq!(holds(), sent, "a pick of a worker with no block");

    // The table holds the two words apart: the single decision's reader
    // reads no record alone, and the side's own profile does.
    let standing = decodes.pool.table.load();
    let table = standing.as_deref().expect("the decodes' table");
    assert!(!table.reader.alone() && table.side_reader.alone() && table.record.is_some());
    assert_eq!(decodes.affinity.left_out(), 0);
}

/// A single decision reads the record of sent prefixes by its own reader's
/// word, and never by a pair's side's. A binding of the decode phase alone
/// whose prefix stage reads cache events alone (`source: index`) is listed
/// ahead of a pair whose decode profile reads sent prefixes alone. The
/// decodes' pool keeps the record for that side, and a decode request asked
/// alone is decided by a profile that reads none of it: the table's word is
/// `false`. So that request is named the index's holder under a sample of
/// one, though the side sent the prompt to another worker. Its pick of a
/// worker the index holds a block for writes nothing, and its pick of a
/// worker with no block is written, as under any profile that reads cache
/// events. The side reads what it sent itself throughout.
///
/// Before, the pool's word there was the side's, and the record's holders
/// were named ahead of the index's for that request. The classic router has
/// no twin: it keeps one policy a side
/// (`model_gateway/src/policies/registry.rs:1338-1354`), so no second
/// profile decides over a side's list.
#[test]
fn a_single_decision_reads_the_record_by_its_own_word_beside_a_pairs_side() {
    use crate::document::spec::{AffinitySource, BestParams, PickStage, ScoreSpec};

    let pair = PolicySpec::pair_presets("round_robin", "cache_aware");
    let mut document = reading_alone(pair.expect("the pair presets"));
    document.generation = 1;
    let stock = PolicySpec::preset("cache_aware").expect("the preset");
    let mut ahead = stock.bindings[0].clone();
    ahead.matcher.phase = vec![Phase::Decode];
    ahead.profile = Some("ahead".into());
    document.bindings.insert(0, ahead);
    let by_index = stock.profiles.into_values().next();
    let mut by_index = by_index.expect("the preset's profile");
    for stage in &mut by_index.score {
        if let ScoreSpec::Params(ScoreStage::PrefixAffinity(prefix)) = stage {
            prefix.source = Some(AffinitySource::Index);
        }
    }
    by_index.pick = PickStage::Best(BestParams { sample: 1 }).into();
    document.profiles.insert("ahead".into(), by_index);
    let spec =
        AppliedSpec::validate(&keyed_by_block(document.clone())).expect("the document validates");
    let engine = spec.engine();
    assert!(!engine.reads_sent_for(MODEL, Phase::Decode));
    assert!(engine.side_reads_sent_alone(MODEL, Phase::Decode));
    assert_eq!(engine.pool_record_for(MODEL, Phase::Decode), Some(false));
    assert_eq!(engine.affinity_rows_cap(MODEL, Phase::Decode), 1);

    // The index holds the prompt for the third decode, another prompt's
    // block for the first two and nothing for the fourth.
    let (affinity, _, index) = hosted(true);
    let index = index.expect("the index");
    let asked = prompt(1_000, 4);
    let other = hashes_of(&prompt(9_000, 1));
    store(&index, 0, &other);
    store(&index, 1, &other);
    store(&index, 2, &hashes_of(&asked));
    let decodes = Bed::new(affinity, spec, 4);
    let paired = request(&asked, 7, NOW);
    let asked_alone = RequestFacts {
        phase: Phase::Decode,
        ..paired
    };
    let side = || {
        let mut filled = Column::default();
        let read = column(
            &decodes.affinity,
            &decodes.pool,
            &decodes.spec,
            &decodes.workers,
            &decodes.ids,
            Phase::Decode,
            &paired,
            &mut filled,
        );
        let read = read.expect("the record speaks to the side");
        (filled.rows().to_vec(), read)
    };
    let holds = || held(&side().0);

    // The pair's side sends the prompt to the second decode.
    let (filled, read) = side();
    assert_eq!(held(&filled), [(0, 0), (0, 0), (4, 0), (0, 0)]);
    record_by_column(
        &decodes.pool,
        Phase::Decode,
        &paired,
        read,
        &filled,
        decodes.ids[1],
    );
    let sent = [(0, 0), (0, 4), (4, 0), (0, 0)];
    assert_eq!(holds(), sent);

    // The decode request asked alone is named the index's holder.
    let named = decodes.decide(&asked_alone, None).expect("rows");
    assert_eq!(named.holders, [(2, 4, 0)]);
    decodes.decide(&asked_alone, Some(0));
    assert_eq!(holds(), sent, "a pick of a worker with a block");
    decodes.decide(&asked_alone, Some(3));
    assert_eq!(holds(), [(0, 0), (0, 4), (4, 0), (0, 4)]);

    // The table holds the two words apart: the single decision's reader
    // reads no record alone, and the side's own profile does.
    let standing = decodes.pool.table.load();
    let table = standing.as_deref().expect("the decodes' table");
    assert!(!table.reader.alone() && table.side_reader.alone() && table.record.is_some());
    assert_eq!(decodes.affinity.left_out(), 0);
}

/// A profile that reads affinity and is named no row is handed the column
/// whole: here its two warm-up stages rule by different windows, so no one
/// ruling names its warming rows.
#[test]
fn a_profile_named_no_row_is_handed_the_column() {
    let spec = handed_whole();
    let (affinity, _, index) = hosted(true);
    let index = index.expect("the index");
    let asked = prompt(1_000, 4);
    store(&index, 2, &hashes_of(&asked));
    let bed = Bed::new(affinity, spec, 4);
    let mut seen = None;
    let decision = decide(
        &bed.affinity,
        &bed.pool,
        &bed.spec,
        &bed.workers,
        &bed.ids,
        &mut request(&asked, 7, NOW),
        None,
        |_| None,
        || None,
        |_| true,
        |facts| {
            assert!(facts.named.is_none());
            seen = Some(held(facts.affinity));
            shed()
        },
    );
    assert!(decision.pick().is_none());
    let seen = seen.expect("a decision");
    assert_eq!(seen, [(0, 0), (0, 0), (4, 0), (0, 0)]);
}

/// A profile that is named no row and reads sent prefixes is handed what
/// its own picks sent: a request's pick writes its prefix for its worker,
/// and the column of the repeat holds it.
#[test]
fn a_profile_named_no_row_is_handed_the_prefix_its_pick_sent() {
    let asked = prompt(1_000, 4);
    let bed = Bed::new(hosted(false).0, handed_whole(), 4);
    assert!(bed.decide(&request(&asked, 7, NOW), Some(1)).is_none());
    let mut seen = None;
    decide(
        &bed.affinity,
        &bed.pool,
        &bed.spec,
        &bed.workers,
        &bed.ids,
        &mut request(&asked, 7, NOW),
        None,
        |_| None,
        || None,
        |_| true,
        |facts| {
            seen = Some(held(facts.affinity));
            shed()
        },
    );
    assert_eq!(seen.expect("a decision"), [(0, 0), (0, 4), (0, 0), (0, 0)]);
}

/// A profile that is named no row is handed a text's prefix for a worker
/// the index holds blocks for: its pick of that worker is written, and the
/// column of the repeat holds it. A request hashed by its text asks no
/// index, as under the classic router
/// (`select_worker_scanned` and `select_worker_with_text`,
/// `model_gateway/src/policies/cache_aware.rs`).
/// A request hashed by token blocks answers as before beside it: its pick
/// of that worker writes nothing, and its column holds the index's blocks.
#[test]
fn a_profile_named_no_row_is_handed_a_text_sent_to_a_worker_the_index_holds_blocks_for() {
    let (affinity, _, index) = hosted(true);
    let index = index.expect("the index");
    let tokens = prompt(1_000, 4);
    store(&index, 1, &hashes_of(&tokens)[..2]);
    let bed = Bed::new(affinity, handed_whole(), 4);
    let said = text(1_000, 4);
    let asked = worded(&said);
    let handed = |prompt: &PromptHashes| {
        let mut seen = None;
        decide(
            &bed.affinity,
            &bed.pool,
            &bed.spec,
            &bed.workers,
            &bed.ids,
            &mut request(prompt, 7, NOW),
            None,
            |_| None,
            || None,
            |_| true,
            |facts| {
                seen = Some(held(facts.affinity));
                shed()
            },
        );
        seen.expect("a decision")
    };
    assert_eq!(handed(&asked), [(0, 0); 4]);
    assert!(bed.decide(&request(&asked, 7, NOW), Some(1)).is_none());
    assert_eq!(handed(&asked), [(0, 0), (0, 4), (0, 0), (0, 0)]);
    let by_index = [(0, 0), (2, 0), (0, 0), (0, 0)];
    assert_eq!(handed(&tokens), by_index);
    assert!(bed.decide(&request(&tokens, 7, NOW), Some(1)).is_none());
    assert_eq!(handed(&tokens), by_index);
}

/// A profile that is named no row and reads sent prefixes alone is handed
/// the prefix its pick sent to a worker the index holds blocks for: the
/// worker's entry of the column then holds both counts. Under the same
/// profile with a prefix stage that reads cache events too, the pick of that
/// worker writes nothing and its entry holds the index's blocks alone, as
/// before: ahead of the other profile's send and behind it.
#[test]
fn a_profile_named_no_row_reads_the_record_alone_for_a_worker_the_index_holds_blocks_for() {
    let (affinity, _, index) = hosted(true);
    let index = index.expect("the index");
    let asked = prompt(1_000, 4);
    store(&index, 1, &hashes_of(&asked)[..2]);
    let handed = |bed: &Bed| {
        let mut seen = None;
        decide(
            &bed.affinity,
            &bed.pool,
            &bed.spec,
            &bed.workers,
            &bed.ids,
            &mut request(&asked, 7, NOW),
            None,
            |_| None,
            || None,
            |_| true,
            |facts| {
                seen = Some(held(facts.affinity));
                shed()
            },
        );
        seen.expect("a decision")
    };
    let by_index = [(0, 0), (2, 0), (0, 0), (0, 0)];
    let merged = Bed::new(affinity, handed_whole(), 4);
    assert!(merged.decide(&request(&asked, 7, NOW), Some(1)).is_none());
    assert_eq!(handed(&merged), by_index);

    let alone = Bed {
        pool: PoolAffinity::default(),
        spec: named_no_row(reading_alone),
        ..merged
    };
    assert_eq!(handed(&alone), by_index);
    assert!(alone.decide(&request(&asked, 7, NOW), Some(1)).is_none());
    assert_eq!(handed(&alone), [(0, 0), (2, 4), (0, 0), (0, 0)]);

    // The first profile is handed none of that send.
    let merged = Bed {
        pool: PoolAffinity::default(),
        spec: handed_whole(),
        ..alone
    };
    assert_eq!(handed(&merged), by_index);
}

//! The record read inside an accounting time and with none: an equal
//! prompt and one that shares its first blocks, a spill, the stamp a write
//! and a kept write move, a request hashed by its text, a pair's side,
//! the profile's sample, and a model whose index holds no block.

use super::*;

/// A prompt that shares the first `shared` blocks of the prompt counted
/// from `first` and goes on with `more` blocks of its own.
fn sibling(first: u32, shared: u32, more: u32) -> PromptHashes {
    hashed(&[tokens(first, shared), tokens(first + 500_000, more)].concat())
}

/// With no accounting time, and with one of zero, the model's index
/// decides a single request alone where it holds a block: the record of
/// sent prefixes is neither read nor written, and the preset keeps its
/// sample. To the letter of the engine before the time was built.
#[test]
fn with_no_accounting_time_the_index_decides_alone_and_the_record_stands_empty() {
    let asked = prompt(1_000, 4);
    for time in [None, Some(0)] {
        let bed = accounting_bed(time);
        assert_eq!(bed.spec.engine().sample_for(MODEL, Phase::Single), 16);
        bed.decide(&request(&asked, 7, NOW), Some(2));
        assert!(bed.holders(&asked, NOW + MS).is_empty(), "{time:?}");
        assert_eq!(recorded_blocks(&bed), 0, "{time:?}: nothing was written");
        let standing = bed.pool.table.load();
        let table = standing.as_deref().expect("the list's table");
        assert_eq!(table.reader, Reader::EVENTS, "{time:?}");
    }
}

/// Under an accounting time a placement the engines have not reported
/// names its worker: an equal prompt inside the time is named the first
/// one's worker at the whole depth, where the index holds none of the
/// prompt. Each send arms the time again, and behind the time the index
/// decides alone as it does with no time.
#[test]
fn under_an_accounting_time_an_equal_prompt_names_the_first_ones_worker() {
    let bed = accounting_bed(Some(200));
    let asked = prompt(1_000, 4);
    assert!(bed.holders(&asked, NOW).is_empty());
    bed.decide(&request(&asked, 7, NOW), Some(2));
    assert_eq!(recorded_blocks(&bed), 4);
    assert_eq!(bed.holders(&asked, NOW + 100 * MS), [(2, 0, 4)]);
    // The time's last millisecond, and the first behind it.
    assert_eq!(bed.holders(&asked, NOW + 200 * MS), [(2, 0, 4)]);
    assert!(bed.holders(&asked, NOW + 201 * MS).is_empty());
    // A second send inside the time arms it again: the write ends at the
    // prompt's last block and moves its stamp.
    let named = bed.decide(&request(&asked, 7, NOW + 150 * MS), Some(2));
    assert_eq!(named.expect("rows").holders, [(2, 0, 4)]);
    assert_eq!(bed.holders(&asked, NOW + 350 * MS), [(2, 0, 4)]);
    assert!(bed.holders(&asked, NOW + 351 * MS).is_empty());
    assert_eq!(bed.affinity.left_out(), 0);
}

/// Prompts that share their first blocks and differ behind them: under an
/// accounting time each names the first one's worker at the blocks they
/// share, and a prompt that shares none names nobody.
#[test]
fn under_an_accounting_time_a_prompt_names_the_worker_at_the_blocks_it_shares() {
    let bed = accounting_bed(Some(200));
    bed.decide(&request(&prompt(1_000, 6), 7, NOW), Some(2));
    assert_eq!(
        bed.holders(&sibling(1_000, 4, 2), NOW + 50 * MS),
        [(2, 0, 4)]
    );
    assert_eq!(
        bed.holders(&sibling(1_000, 1, 5), NOW + 50 * MS),
        [(2, 0, 1)]
    );
    assert!(bed.holders(&prompt(7_000, 6), NOW + 50 * MS).is_empty());
    // The index names its own holder beside the record's: a worker both
    // name stands once, with both counts.
    let (affinity, _, index) = hosted(true);
    let whole = prompt(1_000, 6);
    let index = index.expect("the index");
    store(&index, 0, &hashes_of(&whole)[..2]);
    store(&index, 2, &hashes_of(&whole)[..1]);
    let bed = Bed::new(affinity, accounted(Some(200)), 4);
    bed.decide(&request(&whole, 7, NOW), Some(2));
    assert_eq!(
        bed.holders(&whole, NOW + 50 * MS),
        [(0, 2, 0), (2, 1, 6)],
        "the index's two holders, and the worker sent the prompt"
    );
    // Behind the time the index's holders stand alone: today's answer.
    assert_eq!(bed.holders(&whole, NOW + 201 * MS), [(0, 2, 0), (2, 1, 0)]);
}

/// The spill: a worker newly sent blocks that another worker holds. The
/// write adds the worker to each block that stood and moves the block's
/// stamp, so a prompt that shares those blocks alone names the new worker.
/// One stamp names the block's whole group: the worker sent the blocks
/// long before is named beside it.
#[test]
fn under_an_accounting_time_a_spill_names_the_new_worker_over_blocks_that_stood() {
    let bed = accounting_bed(Some(200));
    bed.decide(&request(&prompt(1_000, 4), 7, NOW), Some(1));
    let later = NOW + 10 * SECOND;
    assert!(
        bed.holders(&prompt(1_000, 4), later).is_empty(),
        "the first placement lies behind the time"
    );
    // A longer prompt over the same four blocks goes to another worker.
    bed.decide(&request(&prompt(1_000, 6), 7, later), Some(3));
    let shares_four = sibling(1_000, 4, 2);
    assert_eq!(
        bed.holders(&shares_four, later + 100 * MS),
        [(1, 0, 4), (3, 0, 4)]
    );
    assert!(bed.holders(&shares_four, later + 201 * MS).is_empty());
}

/// A worker sent a longer prompt over a prefix it was sent before: the
/// write starts behind the last block the worker holds and moves that
/// block's stamp, one store a write. A prompt that shares the older part
/// alone then names the worker by it. A shallower block keeps its older
/// stamp: a prompt that shares less names nobody once that has run out.
#[test]
fn under_an_accounting_time_a_write_stamps_the_block_it_starts_behind() {
    let bed = accounting_bed(Some(200));
    bed.decide(&request(&prompt(1_000, 4), 7, NOW), Some(1));
    // Inside the time the worker is named at four blocks, and the longer
    // prompt's write starts behind them.
    let named = bed.decide(&request(&prompt(1_000, 6), 7, NOW + 150 * MS), Some(1));
    assert_eq!(named.expect("rows").holders, [(1, 0, 4)]);
    assert_eq!(recorded_blocks(&bed), 6);
    let (four, two) = (sibling(1_000, 4, 2), sibling(1_000, 2, 4));
    // The fourth block was stamped by the second write, the second block
    // by the first alone.
    assert_eq!(bed.holders(&four, NOW + 300 * MS), [(1, 0, 4)]);
    assert!(bed.holders(&two, NOW + 300 * MS).is_empty());
    assert_eq!(bed.holders(&two, NOW + 200 * MS), [(1, 0, 2)]);
}

/// A write its thread keeps behind a held lock speaks to that thread by
/// the stamp of its own pick, and is written with it: a placement that
/// waited is never read as newer than its pick.
#[test]
fn under_an_accounting_time_a_kept_write_speaks_by_its_picks_instant() {
    let bed = accounting_bed(Some(200));
    // A first pick makes the model's record, which a reader then holds.
    bed.decide(&request(&prompt(7_000, 4), 7, NOW), Some(0));
    assert_eq!(recorded_blocks(&bed), 4);
    let asked = prompt(1_000, 4);
    bed.affinity.while_held(|| {
        bed.decide(&request(&asked, 7, NOW), Some(2));
        assert_eq!(recorded_blocks(&bed), 4, "the write is kept, not made");
        // The thread reads what it wrote, inside the time and not behind.
        assert_eq!(bed.holders(&asked, NOW + 100 * MS), [(2, 0, 4)]);
        assert!(bed.holders(&asked, NOW + 201 * MS).is_empty());
    });
    // The next pick's write carries the kept one on, with its own stamp.
    bed.decide(&request(&prompt(5_000, 4), 7, NOW + 150 * MS), Some(3));
    assert_eq!(recorded_blocks(&bed), 12);
    assert_eq!(bed.holders(&asked, NOW + 200 * MS), [(2, 0, 4)]);
    assert!(bed.holders(&asked, NOW + 201 * MS).is_empty());
    assert_eq!(bed.affinity.left_out(), 0);
}

/// A write its thread kept moves no later stamp back. A prompt is picked
/// for one worker while the record's lock is held, so its write is kept.
/// A hundred milliseconds on the prompt is picked for another worker:
/// that write stands with its own stamp, and the kept one is written on
/// behind it with the stamp of its own pick. Both workers are then named
/// by the later stamp, to its last millisecond.
#[test]
fn under_an_accounting_time_a_kept_write_moves_no_later_stamp_back() {
    let bed = accounting_bed(Some(200));
    // A first pick makes the model's record, which a reader then holds.
    bed.decide(&request(&prompt(7_000, 4), 7, NOW), Some(0));
    let asked = prompt(1_000, 4);
    bed.affinity.while_held(|| {
        bed.decide(&request(&asked, 7, NOW), Some(2));
        assert_eq!(recorded_blocks(&bed), 4, "the write is kept, not made");
    });
    bed.decide(&request(&asked, 7, NOW + 100 * MS), Some(3));
    assert_eq!(
        recorded_blocks(&bed),
        12,
        "the pick's write, then the kept one"
    );
    assert_eq!(
        bed.holders(&asked, NOW + 300 * MS),
        [(2, 0, 4), (3, 0, 4)],
        "the later stamp stands"
    );
    assert!(bed.holders(&asked, NOW + 301 * MS).is_empty());
    assert_eq!(bed.affinity.left_out(), 0);
}

/// A request hashed by its text reads no time. Under a tree index its
/// naming is named nobody by the record and its pick writes nothing,
/// under a time as with none: the record names a reader under a time for
/// a request hashed by token blocks alone.
#[test]
fn under_an_accounting_time_a_request_hashed_by_its_text_is_named_nobody() {
    let said = text(1_000, 4);
    let asked = worded(&said);
    for time in [None, Some(200)] {
        let bed = accounting_bed(time);
        let facts = request(&asked, 7, NOW);
        assert_eq!(facts.hash_kind, HashKind::Text);
        bed.decide(&facts, Some(2));
        assert!(bed.holders(&asked, NOW + MS).is_empty(), "{time:?}");
        assert_eq!(recorded_blocks(&bed), 0, "{time:?}: nothing was written");
    }
}

/// A pair's side reads under its own profile's accounting time, over the
/// column its host fills. The index holds a block of another prompt for
/// the first two prefills, so it speaks for them. With no time a pick of
/// the second prefill writes nothing, and the side's column holds nobody.
/// Under a time the pick is written with its instant: the column holds
/// that worker while the send is inside the time, and behind the time the
/// index's answer stands. The classic policy books each side's dispatch
/// under its accounting too.
#[test]
fn under_an_accounting_time_a_pairs_side_reads_what_it_sent_inside_the_time() {
    use crate::document::spec::{Bounds, ScoreSpec};

    let asked = prompt(1_000, 4);
    let nobody = [(0, 0); 3];
    for (time, by_size) in [(None, false), (Some(200), false), (Some(200), true)] {
        let spec = paired_as(|mut document| {
            document.bindings[0].matcher.prompt_tokens = by_size.then_some(Bounds {
                min: Some(1),
                max: None,
            });
            for profile in document.profiles.values_mut() {
                for stage in &mut profile.score {
                    if let ScoreSpec::Params(ScoreStage::PrefixAffinity(prefix)) = stage {
                        prefix.accounting_ttl_ms = time;
                    }
                }
            }
            document
        });
        let (affinity, _, index) = hosted(true);
        let index = index.expect("the index");
        let other = hashes_of(&prompt(9_000, 1));
        store(&index, 0, &other);
        store(&index, 1, &other);
        let bed = Bed::new(affinity, spec, 3);
        let facts = request(&asked, 7, NOW);
        let (filled, read) = bed.column(&facts, Phase::Prefill);
        assert_eq!(held(&filled), nobody, "{time:?}");
        let read = read.expect("the record speaks for a prefill");
        record_by_column(&bed.pool, Phase::Prefill, &facts, read, &filled, bed.ids[1]);
        let side = |now: u64| held(&bed.column(&request(&asked, 7, now), Phase::Prefill).0);
        let sent = [(0, 0), (0, 4), (0, 0)];
        match time {
            Some(_) => {
                assert_eq!(side(NOW + 200 * MS), sent, "inside the time");
                assert_eq!(side(NOW + 201 * MS), nobody, "behind the time");
            }
            None => assert_eq!(side(NOW + MS), nobody, "the index speaks for it"),
        }
        let standing = bed.pool.table.load();
        let table = standing.as_deref().expect("the list's table");
        assert_eq!(table.side_reader.timed(), time.is_some());
    }
}

/// Under an accounting time the prefix stage says that it weighs every
/// holder: a placement the engines have not reported may be deeper than
/// every holder a sample's cap names. The stage answers row by row as it
/// did, so the profile keeps its sample, and a decision is named each
/// holder, the record's beside the index's.
#[test]
fn under_an_accounting_time_the_profile_keeps_its_sample_and_is_named_every_holder() {
    let timed = accounted(Some(200));
    assert_eq!(timed.engine().sample_for(MODEL, Phase::Single), 16);
    let cap = timed.engine().affinity_rows_cap(MODEL, Phase::Single);
    assert_eq!(
        cap,
        u32::MAX,
        "the sample stands, and every holder is named"
    );
    let bed = accounting_bed(Some(200));
    let standing = {
        bed.holders(&prompt(1_000, 4), NOW);
        bed.pool.table.load()
    };
    let table = standing.as_deref().expect("the list's table");
    assert_eq!(table.reader, Reader(200));
    // A hash index reads no time: the classic policy books no dispatch on
    // that road. The index decides alone there, as with no time.
    let (affinity, _, index) = hosted(true);
    store(
        &index.expect("the index"),
        0,
        &hashes_of(&prompt(900_000, 4)),
    );
    let hash = keyed_by_block(accounted_document(Some(200)));
    let hash = AppliedSpec::validate(&hash).expect("the document validates");
    let bed = Bed::new(affinity, hash, 4);
    bed.decide(&request(&prompt(1_000, 4), 7, NOW), Some(2));
    assert!(bed.holders(&prompt(1_000, 4), NOW + MS).is_empty());
    assert_eq!(recorded_blocks(&bed), 0);
    let standing = bed.pool.table.load();
    let table = standing.as_deref().expect("the list's table");
    assert_eq!(table.reader, Reader::EVENTS);
}

/// A model whose index of cache events holds no block reads no time: no
/// table of it reads under one, whatever its document writes.
#[test]
fn a_model_whose_index_holds_no_block_reads_no_accounting_time() {
    let (affinity, _, _) = hosted(true);
    let bed = Bed::new(affinity, accounted(Some(200)), 4);
    bed.decide(&request(&prompt(1_000, 4), 7, NOW), Some(2));
    let standing = bed.pool.table.load();
    let table = standing.as_deref().expect("the list's table");
    assert_eq!(table.reader, Reader::EVENTS);
    assert!(!table.named_by_record());
}

//! For these profiles, timed accounting applies only to token hashes with a positive
//! `accounting_ttl_ms`, a tree index and at least one indexed event block. The deadline is
//! inclusive. After expiry the index alone decides these single requests hashed by token IDs.

use super::*;

/// `shared` and `more` count prefix and suffix blocks respectively.
fn sibling(first: u32, shared: u32, more: u32) -> PromptHashes {
    hashed(&[tokens(first, shared), tokens(first + 500_000, more)].concat())
}

/// With a nonempty index, zero and omission both disable record reads and writes for this request.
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

/// Resending the same prompt to the same worker within the accounting time renews the last
/// block's timestamp even when the index holds none of the prompt.
#[test]
fn under_an_accounting_time_an_equal_prompt_names_the_first_ones_worker() {
    let bed = accounting_bed(Some(200));
    let asked = prompt(1_000, 4);
    assert!(bed.holders(&asked, NOW).is_empty());
    bed.decide(&request(&asked, 7, NOW), Some(2));
    assert_eq!(recorded_blocks(&bed), 4);
    assert_eq!(bed.holders(&asked, NOW + 100 * MS), [(2, 0, 4)]);
    assert_eq!(bed.holders(&asked, NOW + 200 * MS), [(2, 0, 4)]);
    assert!(bed.holders(&asked, NOW + 201 * MS).is_empty());
    let named = bed.decide(&request(&asked, 7, NOW + 150 * MS), Some(2));
    assert_eq!(named.expect("rows").holders, [(2, 0, 4)]);
    assert_eq!(bed.holders(&asked, NOW + 350 * MS), [(2, 0, 4)]);
    assert!(bed.holders(&asked, NOW + 351 * MS).is_empty());
    assert_eq!(bed.affinity.left_out(), 0);
}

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
    // A worker named by both sources gets one row carrying both counts.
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
    assert_eq!(bed.holders(&whole, NOW + 201 * MS), [(0, 2, 0), (2, 1, 0)]);
}

/// A spill adds the new worker to each shared block. Refreshing the block's one timestamp
/// can make earlier workers in that group visible again.
#[test]
fn under_an_accounting_time_a_spill_names_the_new_worker_over_blocks_that_stood() {
    let bed = accounting_bed(Some(200));
    bed.decide(&request(&prompt(1_000, 4), 7, NOW), Some(1));
    let later = NOW + 10 * SECOND;
    assert!(
        bed.holders(&prompt(1_000, 4), later).is_empty(),
        "the first placement lies behind the time"
    );
    bed.decide(&request(&prompt(1_000, 6), 7, later), Some(3));
    let shares_four = sibling(1_000, 4, 2);
    assert_eq!(
        bed.holders(&shares_four, later + 100 * MS),
        [(1, 0, 4), (3, 0, 4)]
    );
    assert!(bed.holders(&shares_four, later + 201 * MS).is_empty());
}

/// When a worker gets a longer prompt within the deadline, the write starts after its last
/// held block. One store refreshes that block's timestamp. Shallower blocks keep their deadlines.
#[test]
fn under_an_accounting_time_a_write_stamps_the_block_it_starts_behind() {
    let bed = accounting_bed(Some(200));
    bed.decide(&request(&prompt(1_000, 4), 7, NOW), Some(1));
    let named = bed.decide(&request(&prompt(1_000, 6), 7, NOW + 150 * MS), Some(1));
    assert_eq!(named.expect("rows").holders, [(1, 0, 4)]);
    assert_eq!(recorded_blocks(&bed), 6);
    let (four, two) = (sibling(1_000, 4, 2), sibling(1_000, 2, 4));
    assert_eq!(bed.holders(&four, NOW + 300 * MS), [(1, 0, 4)]);
    assert!(bed.holders(&two, NOW + 300 * MS).is_empty());
    assert_eq!(bed.holders(&two, NOW + 200 * MS), [(1, 0, 2)]);
}

/// A write deferred by the record lock keeps the pick's timestamp both for the thread's own
/// reads and when the write reaches the record.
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

/// For the same prompt, the newer pick writes first. Its timestamp applies to both workers
/// even after the thread flushes the older write.
#[test]
fn under_an_accounting_time_a_kept_write_moves_no_later_stamp_back() {
    let bed = accounting_bed(Some(200));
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

/// Text hashes use no accounting time. In tree mode these picks neither read nor write the record.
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

/// The host-filled column uses the side's own accounting time. This indexed prefill records a
/// send only with a positive time. Classic also accounts for each side's dispatch.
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

/// An unreported placement may be deeper than any sampled holder. Row-by-row scoring keeps
/// the profile's sample while exposing all holders from both sources.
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
    // Hash mode ignores the time. Here the index decides alone. Classic skips dispatch accounting.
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

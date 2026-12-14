//! What a pick writes to the record: a long prompt whole and in slices of
//! sixteen, nothing for a repeat of its tick or behind a decision that
//! names no row, a namespace's own prefixes, a text's windows, a fresh
//! target's prefix, and the sweep a lower bound owes.

use super::*;

/// A prompt of more blocks than one turn of the record's lock writes is
/// recorded to its end.
#[test]
fn a_long_prompt_is_recorded_whole() {
    let (affinity, _, _) = hosted(false);
    let bed = Bed::new(affinity, recorded("cache_aware"), 4);
    let asked = prompt(1_000, 40);
    let blocks = hashes_of(&asked).len() as u32;
    assert!(blocks > 32, "the document reads {blocks} blocks");
    bed.decide(&request(&asked, 7, NOW), Some(2));
    assert_eq!(bed.holders(&asked, NOW), [(2, 0, blocks)]);
}

/// A pick records the eight-block prompt. A same-tick repeat preserves
/// its place in eviction order. A repeat one tick later renews its last use.
#[test]
fn a_request_sent_a_moment_ago_writes_nothing() {
    let asked = prompt(1_000, 8);
    let marker = prompt(2_000, 1);
    let first = request(&asked, 7, NOW);

    for (last, depth_after_eviction) in [(NOW, 7), (NOW + (1 << 20), 8)] {
        let (affinity, _, _) = hosted(false);
        let bed = Bed::new(affinity, recorded("cache_aware"), 1);
        bed.decide(&first, Some(0));
        assert_eq!(bed.holders(&asked, NOW), [(0, 0, 8)]);

        bed.decide(&request(&marker, 7, NOW), Some(0));
        bed.decide(&first, Some(0));
        if last != NOW {
            bed.decide(&request(&asked, 7, last), Some(0));
        }

        // The older of the two ends loses one block. The record is the
        // one the document keys at its boundaries.
        let keyed = Some(bed.spec.boundaries());
        let record = bed.affinity.record_of(MODEL, 8, 1, false, keyed);
        record.predictor.write().sweep(1);
        assert_eq!(
            bed.holders(&asked, last),
            [(0, 0, depth_after_eviction)],
            "prompt depth after one eviction at {last} microseconds"
        );
    }
}

/// Full write slices contain sixteen blocks. The last slice can be shorter.
/// Same-tick hits at the slice ends preserve their eviction order.
#[test]
fn a_long_request_is_written_in_slices_of_sixteen() {
    let cases: [(u32, u32, &[u32]); 3] = [
        (1_000, 40, &[16, 32, 40]),
        (2_000, 32, &[16, 32]),
        (3_000, 33, &[16, 32, 33]),
    ];
    let (affinity, _, _) = hosted(false);
    let previous = Bed::new(affinity, recorded("cache_aware"), 2);

    // Give every block an older tick on a worker outside the next list.
    for &(first, blocks, _) in &cases {
        let asked = prompt(first, blocks);
        previous.decide(&request(&asked, 7, NOW - (1 << 20)), Some(1));
    }
    let bed = Bed::new(previous.affinity, previous.spec, 1);

    for (first, blocks, expected_ends) in cases {
        let asked = prompt(first, blocks);
        let facts = request(&asked, 7, NOW);
        let cold = bed.decide(&facts, Some(0)).expect("named rows");
        assert!(cold.holders.is_empty(), "cold prompt of {blocks} blocks");

        // Only the ends of writes receive the new tick on existing blocks.
        let mut ends = Vec::new();
        for end in 1..=blocks {
            let prefix = RequestFacts {
                block_hashes: &facts.block_hashes[..end as usize],
                prompt_tokens: end * BLOCK,
                ..facts
            };
            let (_, read) = bed.column(&prefix, Phase::Single);
            let read = read.expect("the prefix record").read;
            assert_eq!(read.blocks, end, "recorded depth for prefix {end}");
            if read.fresh {
                ends.push(end);
            }
        }
        assert_eq!(ends.as_slice(), expected_ends, "{blocks} cold blocks");
    }

    let marker = prompt(9_000, 1);
    bed.decide(&request(&marker, 7, NOW), Some(0));
    for end in [40, 16, 32] {
        let prefix = prompt(1_000, end);
        let named = bed
            .decide(&request(&prefix, 7, NOW), Some(0))
            .expect("named rows");
        assert_eq!(named.holders, [(0, 0, end)]);
    }

    // A write at any repeated end puts it after the marker. The record is
    // the one the document keys at its boundaries.
    let keyed = Some(bed.spec.boundaries());
    let record = bed.affinity.record_of(MODEL, 1, 1, false, keyed);
    record.predictor.write().sweep(usize::MAX);
    assert_eq!(
        bed.holders(&marker, NOW),
        [(0, 0, 1)],
        "the marker stays newest"
    );
    // Behind the sweep the long prompt names no worker of the list: its
    // blocks for worker 0, named above, left that record.
    assert!(bed.holders(&prompt(1_000, 40), NOW).is_empty());
}

/// A repeat names the picked worker at a predicted depth of twelve blocks.
/// Changing only the namespace seed leaves the holder list empty.
#[test]
fn a_namespace_keeps_its_prefixes_apart() {
    let (affinity, _, _) = hosted(false);
    let bed = Bed::new(affinity, recorded("cache_aware"), 1);
    let asked = prompt(1_000, 12);
    let mut facts = request(&asked, 7, NOW);

    bed.decide(&facts, Some(0));
    assert_eq!(bed.holders(&asked, NOW), [(0, 0, 12)]);

    facts.namespace_seed ^= 1;
    let named = bed.decide(&facts, None).expect("rows named");
    assert!(named.holders.is_empty());
}

/// A pick with no hashes leaves the prefix record empty.
/// A pick for twelve text windows records all twelve for its worker.
#[test]
fn a_text_request_is_recorded_and_absent_hashes_are_not() {
    use crate::engine::view::TEXT_BYTES_PER_TOKEN;

    let (affinity, _, _) = hosted(false);
    let bed = Bed::new(affinity, handed_whole(), 1);
    let empty = PromptHashes::default();
    bed.decide(&request(&empty, 7, NOW), Some(0));

    let record = {
        let records = bed.affinity.records.lock();
        Arc::clone(records.get(MODEL).expect("the model's record"))
    };
    assert!(record.predictor.read().is_empty());

    let window = (BLOCK * TEXT_BYTES_PER_TOKEN) as usize;
    let text = "x".repeat(12 * window);
    let asked =
        PromptHashes::under_document(&bed.spec, Some(BLOCK), None, Some(&text), HashSeeds::PLAIN);
    let facts = request(&asked, 7, NOW);
    assert_eq!(
        (facts.hash_kind, facts.block_hashes.len()),
        (HashKind::Text, 12)
    );

    bed.decide(&facts, Some(0));
    assert_eq!(
        record.predictor.read().len(),
        12,
        "one placement per window"
    );
    assert_eq!(bed.holding(&asked, NOW), [(0, 0, 12)]);
}

/// A shed leaves the first prompt's twelve prefix keys in the buffer.
/// An unhashed least-load pick for another model leaves the first record empty.
/// A repeat of the first prompt still names no holder.
#[test]
fn a_decision_that_names_no_row_writes_nothing_of_the_one_before() {
    let mut document = PolicySpec::preset("least_load").expect("least-load preset");
    let reader = PolicySpec::preset("cache_aware").expect("cache-aware preset");
    let mut binding = reader.bindings[0].clone();
    binding.matcher.model = MODEL.into();
    document.bindings.insert(0, binding);
    document.profiles.extend(reader.profiles);
    let spec =
        AppliedSpec::validate(&keyed_by_block(document.clone())).expect("both bindings validate");

    let (affinity, _, _) = hosted(false);
    let bed = Bed::new(affinity, spec, 1);
    let asked = prompt(1_000, 12);
    assert!(bed.holders(&asked, NOW).is_empty());
    assert_eq!(
        with_buffers(|buffers| buffers.keys.len()),
        12,
        "the first lookup leaves its prefix keys"
    );

    let empty = PromptHashes::default();
    let mut other = request(&empty, 7, NOW);
    other.model = "model-b";
    let rows = records(&bed.ids);
    let pool = PoolFacts {
        pool_size: 1,
        generation: 1,
        ..PoolFacts::default()
    };
    let decision = decide(
        &bed.affinity,
        &bed.pool,
        &bed.spec,
        &bed.workers,
        &bed.ids,
        &mut other,
        None,
        |_| None,
        || None,
        |_| true,
        |facts| {
            assert!(facts.named.is_none(), "least load receives no named rows");
            bed.spec.engine().decide(
                facts,
                &pool,
                &rows,
                &Constraints::default(),
                &mut Scratch::new(),
            )
        },
    );
    let pick = decision.pick().expect("least-load pick");
    assert_eq!(pick.targets.first().expect("first target").id, bed.ids[0]);

    {
        let records = bed.affinity.records.lock();
        let record = records.get(MODEL).expect("the first model's record");
        assert!(record.predictor.read().is_empty());
    }
    assert!(bed.holders(&asked, NOW).is_empty());
}

/// A pick of a worker the record holds no part of the request for is
/// written, though the record holds the whole request for another worker
/// at this tick: both then hold it.
#[test]
fn a_fresh_prefix_still_writes_for_a_new_target() {
    use crate::document::spec::{BestParams, PickStage};

    let mut document = PolicySpec::preset("cache_aware").expect("the preset");
    let profile = document
        .profiles
        .get_mut("cache_aware")
        .expect("the preset profile");
    profile.pick = PickStage::Best(BestParams { sample: 1 }).into();
    let spec = AppliedSpec::validate(&keyed_by_block(document.clone())).expect("valid profile");

    let (affinity, _, _) = hosted(false);
    let bed = Bed::new(affinity, spec, 2);
    let asked = prompt(1_000, 4);
    let facts = request(&asked, 7, NOW);
    let cold = bed.decide(&facts, Some(0)).expect("named rows");
    assert!(cold.holders.is_empty());
    let warm = bed.decide(&facts, Some(1)).expect("named rows");
    assert_eq!(warm.holders, [(0, 0, 4)]);
    assert_eq!(
        bed.holders(&asked, NOW).len(),
        1,
        "only one holder is named"
    );

    let standing = bed.pool.table.load();
    let table = standing.as_deref().expect("the list table");
    let record = table.record.as_deref().expect("the prefix record");
    let mut keys = Vec::new();
    let mut holders = Vec::new();
    let (blocks, _) = table.read_record(record, &facts, table.reader, &mut keys, &mut holders);
    assert_eq!(blocks, 4);
    // The record names a block's holders in no order.
    holders.sort_unstable();
    assert_eq!(holders, bed.ids, "both workers hold the fourth block");
}

/// A pick of a worker that holds the whole request at this tick is a
/// repeat and writes nothing, though the sample left that worker unnamed.
/// A write would have moved the prompt's last use: the next block to leave
/// a full record is the prompt's own last one.
#[test]
fn a_fresh_target_outside_the_holder_cap_writes_nothing() {
    use crate::document::spec::{BestParams, PickStage};

    let mut document = PolicySpec::preset("cache_aware").expect("the preset");
    let profile = document
        .profiles
        .get_mut("cache_aware")
        .expect("the preset profile");
    profile.pick = PickStage::Best(BestParams { sample: 1 }).into();
    // Four blocks per worker and one other block fill the record.
    document.index.entry(MODEL.into()).or_default().max_size = 9 * u64::from(BLOCK);
    let spec =
        AppliedSpec::validate(&keyed_by_block(document.clone())).expect("valid bounded profile");

    let (affinity, _, _) = hosted(false);
    let bed = Bed::new(affinity, spec, 2);
    let asked = prompt(1_000, 4);
    let facts = request(&asked, 7, NOW);
    for row in [0, 1] {
        bed.decide(&facts, Some(row)).expect("named rows");
    }
    let (before, _) = bed.column(&facts, Phase::Single);
    assert_eq!(held(&before), [(0, 4); 2]);

    let newer = prompt(9_000, 1);
    bed.decide(&request(&newer, 7, NOW), Some(0))
        .expect("named rows");
    let named = bed.holders(&asked, NOW);
    assert_eq!(named.len(), 1);
    let target = if named[0].0 == 0 { 1 } else { 0 };
    let repeat = bed.decide(&facts, Some(target)).expect("named rows");
    assert_eq!(
        repeat.holders,
        [(1 - target, 0, 4)],
        "the picked holder is omitted"
    );

    let incoming = prompt(50_000, 1);
    bed.decide(&request(&incoming, 7, NOW), Some(0))
        .expect("named rows");
    let (after, _) = bed.column(&facts, Phase::Single);
    assert_eq!(
        held(&after),
        [(0, 3); 2],
        "a repeat write would keep the fourth block"
    );
    assert_eq!(bed.holders(&newer, NOW), [(0, 0, 1)]);
}

/// A bound that came down forgets nothing by itself. The write that ends
/// behind it sweeps one step (`PrefixRecord::SWEEP` placements): of a
/// hundred placements at most the others stay.
#[test]
fn the_last_slice_sweeps_placements_owed_by_a_lower_bound() {
    let (affinity, _, _) = hosted(false);
    let mut bed = Bed::new(affinity, recorded("cache_aware"), 1);
    let first = prompt(1_000, 100);
    bed.decide(&request(&first, 7, NOW), Some(0))
        .expect("rows for the first pick");
    let record = {
        let records = bed.affinity.records.lock();
        Arc::clone(records.get(MODEL).expect("the model's record"))
    };

    let mut smaller = PolicySpec::preset("cache_aware").expect("the preset");
    smaller.generation = 2;
    smaller.index.entry(MODEL.into()).or_default().max_size = u64::from(BLOCK);
    bed.spec =
        AppliedSpec::validate(&keyed_by_block(smaller.clone())).expect("the smaller document");

    let cold = prompt(50_000, 4);
    let now = NOW + SECOND;
    assert!(bed.holders(&cold, now).is_empty(), "the new prompt is cold");
    assert_eq!(record.predictor.read().bound(), 1);
    assert_eq!(
        record.predictor.read().len(),
        100,
        "the sweep waits for the write"
    );

    bed.decide(&request(&cold, 7, now), Some(0))
        .expect("rows for the cold pick");
    let left = record.predictor.read().len();
    assert!(
        left <= 100 - PrefixRecord::SWEEP,
        "the cold write leaves {left} placements"
    );
}

/// A bound that comes down while a decision holds the record keeps its
/// sweep. The holder's own sweep finds nothing owed under the bound the
/// record still reads, and the work waits for the next writer all the
/// same.
#[test]
fn a_lower_bound_keeps_its_sweep_past_a_decider_that_holds_the_record() {
    let (affinity, _, _) = hosted(false);
    let bed = Bed::new(affinity, recorded("cache_aware"), 1);
    let first = prompt(1_000, 100);
    bed.decide(&request(&first, 7, NOW), Some(0))
        .expect("rows for the first pick");
    let record = {
        let records = bed.affinity.records.lock();
        Arc::clone(records.get(MODEL).expect("the model's record"))
    };
    assert!(!record.sweeping.load(Ordering::Relaxed), "nothing is owed");
    let was = record.bound.load(Ordering::Relaxed);

    // A decision holds the record while another thread lowers the bound,
    // and sweeps once that thread waits for it.
    let mut held = record.predictor.write();
    assert_eq!(held.len(), 100, "the record holds the prompt whole");
    thread::scope(|scope| {
        scope.spawn(|| record.bound_to(1));
        // Five seconds at most for the bound's word to move: a lowering
        // that never moves it fails the case below and hangs nothing.
        for _ in 0..5_000 {
            if record.bound.load(Ordering::Relaxed) != was {
                break;
            }
            thread::sleep(Duration::from_millis(1));
        }
        // Time for a step the lowering must not take ahead of the guard:
        // a lowering that takes it later than this passes here unseen.
        thread::sleep(Duration::from_millis(20));
        record.sweep(&mut held);
        drop(held);
    });
    assert_eq!(record.bound.load(Ordering::Relaxed), 1, "the bound's word");
    assert_eq!(record.predictor.read().bound(), 1, "the lower bound");
    assert!(
        record.sweeping.load(Ordering::Relaxed),
        "the lower bound's sweep is still owed"
    );
    bed.affinity.sweep();
    let left = record.predictor.read().len();
    assert!(
        left <= 100 - PrefixRecord::SWEEP,
        "one step of the sweep leaves {left} placements"
    );
}

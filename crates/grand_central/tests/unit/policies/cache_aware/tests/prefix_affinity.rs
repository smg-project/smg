//! The `prefix-affinity` stage: which rows it ranks first for a request's
//! prefix, what it counts as a match, and the word it leaves of a pass.

use super::*;

#[test]
fn the_deepest_holders_rank_first_and_a_miss_leaves_every_row_alike() {
    let pool = [candidate(0, 1, 2), candidate(1, 1, 8), candidate(2, 1, 8)];
    assert_eq!(
        scores(&affinity(None), &facts(16), &pool),
        vec![0.5, 1.0, 1.0]
    );
    let miss = [candidate(0, 1, 0), candidate(1, 1, 0)];
    assert_eq!(scores(&affinity(None), &facts(16), &miss), vec![0.5, 0.5]);
}

/// The pass reads a kept row's entry once: the row's match rides its score
/// slot to the scoring, which reads no entry again.
#[test]
fn the_affinity_pass_reads_a_kept_rows_entry_once() {
    let pool = [candidate(0, 1, 2), candidate(1, 1, 8)];
    let (rows, column) = (rows(&pool), column(&pool));
    let facts = RequestFacts {
        affinity: &column,
        ..facts(16)
    };
    let reads = std::cell::Cell::new(0u32);
    let mut out = [0.0; 2];
    let feed = Feed::Column(&column);
    affinity(None).rank(
        &facts,
        &rows,
        &kept(2),
        &mut out,
        feed,
        |c| c.load.as_ref(),
        LoadReportCutoff::ANY_AGE,
        NoSpillSends,
        || {
            |i: u32| {
                reads.set(reads.get() + 1);
                column[i as usize]
            }
        },
    );
    assert_eq!(out, [0.5, 1.0], "the deeper holder leads");
    assert_eq!(reads.get(), 2, "one read a kept row");
}

#[test]
fn a_holder_over_the_spill_gate_yields_to_the_rows_under_it() {
    // Mean 10 in flight; the holder at 40 is over 1.5 times the mean and
    // over the mean by the margin (min(64, max(ceil(2 * sqrt(10)), 4))
    // = 7), so it spills; the other rows are under the gate.
    let pool = [candidate(0, 40, 8), candidate(1, 0, 0), candidate(2, 0, 2)];
    let gated = affinity(Some(SpillParams {
        abs: Some(64),
        rel: Some(1.5),
        ..SpillParams::default()
    }));
    let mean = mean_in_flight(&RequestFacts::default(), &rows(&pool), &kept(3));
    assert!((mean - 40.0 / 3.0).abs() < 1e-6);
    assert_eq!(scores(&gated, &facts(16), &pool), vec![0.0, 0.5, 0.5]);
    // Under a lifted relative part the holder keeps the request.
    let lifted = affinity(Some(SpillParams {
        rel: Some(4.0),
        ..SpillParams::default()
    }));
    assert_eq!(scores(&lifted, &facts(16), &pool), vec![1.0, 0.5, 0.5]);
}

#[test]
fn a_priced_prefix_keeps_its_holder_through_a_skew_the_swing_would_spill() {
    // Mean 10: the swing margin is 7 and the holder at 20 is over it. A
    // prefix of 8 blocks of 16 tokens priced at 8 tokens a request is
    // worth 16 requests, so the margin is 16 and the holder stays.
    let pool = [candidate(0, 20, 8), candidate(1, 0, 0)];
    let unpriced = affinity(Some(SpillParams {
        rel: Some(1.1),
        ..SpillParams::default()
    }));
    assert_eq!(scores(&unpriced, &facts(16), &pool), vec![0.0, 0.5]);
    let priced = affinity(Some(SpillParams {
        rel: Some(1.1),
        prefix_margin_tokens: Some(8),
        ..SpillParams::default()
    }));
    assert_eq!(scores(&priced, &facts(16), &pool), vec![1.0, 0.5]);
    // The price reads the block size the request was counted with: at
    // one token a block the eight blocks are one request, the margin
    // falls back to the swing and the holder spills; at 128 a block
    // they are 128 requests, capped at the absolute 64, and it stays.
    let narrow = RequestFacts {
        block_size: 1,
        ..facts(16)
    };
    assert_eq!(scores(&priced, &narrow, &pool), vec![0.0, 0.5]);
    let wide = RequestFacts {
        block_size: 128,
        ..facts(16)
    };
    assert_eq!(scores(&priced, &wide, &pool), vec![1.0, 0.5]);
    // A decode decision prices nothing.
    let decode = RequestFacts {
        phase: Phase::Decode,
        ..facts(16)
    };
    assert_eq!(scores(&priced, &decode, &pool), vec![0.0, 0.5]);
}

#[test]
fn a_predicted_placement_counts_only_above_the_threshold_and_the_index_at_any_depth() {
    let params = PrefixAffinityParams {
        threshold: Some(0.5),
        source: Some(AffinitySource::Merged),
        ..PrefixAffinityParams::default()
    };
    let merged = PrefixAffinity::new(&params, Gates::of(Some(&params), None, Some(16)));
    let predicted = |(row, held): Held, predicted_blocks: u32| {
        (
            row,
            AffinityFacts {
                predicted_blocks,
                ..held
            },
        )
    };
    let shallow = predicted(candidate(0, 0, 0), 4);
    let deep = predicted(candidate(1, 0, 0), 9);
    let indexed = candidate(2, 0, 1);
    // 4 of 16 is under the threshold, 9 of 16 over it; the index's one
    // block is a match whatever the threshold, and the deepest wins.
    assert_eq!(
        scores(&merged, &facts(16), &[shallow, deep, indexed]),
        vec![0.5, 1.0, 0.5]
    );
    assert_eq!(
        scores(&merged, &facts(16), &[shallow, indexed]),
        vec![0.5, 1.0]
    );
    // Without hashes the request is sized by its tokens.
    let by_tokens = RequestFacts {
        block_hashes: &[],
        prompt_tokens: 256,
        ..RequestFacts::default()
    };
    assert_eq!(
        scores(&merged, &by_tokens, &[shallow, deep]),
        vec![0.5, 1.0]
    );
}

/// A sent prefix's share is taken of the whole prompt, as the classic
/// policy takes it: its matched tokens over the prompt's tokens, above
/// the threshold (`select_worker_with_tokens`,
/// `model_gateway/src/policies/cache_aware.rs`).
/// A prompt that ends inside a block is larger than its whole blocks, so
/// a share of those would let a prefix under the threshold count. The
/// share is one division of the two counts: at the threshold itself it
/// does not clear it.
#[test]
fn a_sent_prefix_counts_by_its_share_of_the_whole_prompt() {
    static HASHES: [u64; 64] = [0; 64];
    // Whether `held` blocks of `block` tokens sent to a worker count
    // for a prompt of `tokens` tokens, hashed by its whole blocks.
    let counts = |threshold: Option<f32>, block: u32, held: u32, tokens: u32| {
        let params = PrefixAffinityParams {
            threshold,
            source: Some(AffinitySource::Predictor),
            ..PrefixAffinityParams::default()
        };
        let stage = PrefixAffinity::new(&params, Gates::of(Some(&params), None, Some(block)));
        let (row, nothing) = candidate(0, 0, 0);
        let sent = AffinityFacts {
            predicted_blocks: held,
            ..nothing
        };
        let facts = RequestFacts {
            block_hashes: &HASHES[..(tokens / block) as usize],
            prompt_tokens: tokens,
            seed: 7,
            ..RequestFacts::default()
        };
        let scored = scores(&stage, &facts, &[(row, sent), candidate(1, 0, 0)]);
        assert!(scored == [1.0, 0.5] || scored == [0.5, 0.5], "{scored:?}");
        scored[0] == 1.0
    };
    // One block of 16 tokens at the default share of 0.3: it is 0.302 of
    // 53 tokens and 0.296 of 54, and a third of either prompt's three
    // whole blocks.
    let counted = [48, 53, 54, 63, 64].map(|tokens| counts(None, 16, 1, tokens));
    assert_eq!(counted, [true, true, false, false, false]);
    // Four blocks: 0.3005 of 213 tokens, 0.2991 of 214.
    assert!(counts(None, 16, 4, 213));
    assert!(!counts(None, 16, 4, 214));
    // 72 tokens of 160 are 0.45 to the bit, and do not clear 0.45. Three
    // blocks over 160 / 24 blocks would read one bit above it.
    assert!(!counts(Some(0.45), 24, 3, 160));
    assert!(counts(Some(0.45), 24, 3, 159));
    // The whole keeps what the request's block count guards: a size
    // stated under the hashes the host sent reads as the hashes, a
    // prompt of no size as one block, and the text kind's as its bytes
    // beside a window of bytes. A request of text states its length and
    // no count of tokens: 100 two-byte characters are 200 bytes, and
    // the share is taken of the bytes.
    let whole = |facts: RequestFacts<'_>| {
        let whole = Gates::of(None, None, Some(16)).whole(&facts);
        (whole.block, whole.size)
    };
    let hashed = RequestFacts {
        block_hashes: &HASHES[..3],
        ..RequestFacts::default()
    };
    let sized = |prompt_tokens| RequestFacts {
        prompt_tokens,
        ..hashed
    };
    assert_eq!(whole(sized(54)), (16, 54));
    assert_eq!(whole(sized(20)), (16, 48));
    assert_eq!(whole(RequestFacts::default()), (16, 16));
    let text = RequestFacts {
        hash_kind: HashKind::Text,
        block_size: 64,
        prompt_chars: 100,
        prompt_bytes: 200,
        ..hashed
    };
    assert_eq!(whole(text), (64, 200));
}

/// The engine of the built-in `cache_aware` document.
fn built_in() -> Engine {
    PolicySpec::preset("cache_aware")
        .expect("a preset")
        .validate()
        .expect("the preset validates")
}

/// The built-in document's decision over `pool`, a pool of more than
/// twice its sample of sixteen rows, for a prompt of `tokens` tokens in
/// three whole blocks whose first block was sent to row 7: the row
/// picked. The host names row 7, and the decision runs behind a draw.
fn decided_past_the_sample(engine: &Engine, pool: &[Candidate], tokens: u32, seed: u64) -> u32 {
    static HASHES: [u64; 3] = [0; 3];
    let sent = [AffinityHolder {
        row: 7,
        overlap_blocks: 0,
        predicted_blocks: 1,
    }];
    let facts = RequestFacts {
        model: "m",
        block_hashes: &HASHES,
        prompt_tokens: tokens,
        seed: Draw::new(seed).next_u64(),
        named: Some(named(&sent, &[], false)),
        ..RequestFacts::default()
    };
    let decision = engine.decide(
        &facts,
        &PoolFacts::default(),
        pool,
        &Constraints::default(),
        &mut Scratch::new(),
    );
    assert!(decision.trace().drew_first(), "seed {seed}");
    let pick = decision.pick().expect("a pick");
    pick.targets.first().expect("a target").position
}

/// Behind a draw the share is the same one. A pool of more than twice
/// the built-in document's sample is decided over the rows drawn and the
/// rows its host named, and 16 tokens sent of a prompt of 54 hold
/// nothing there: they are under 0.3 of the prompt, and a third of its
/// three whole blocks. The classic policy divides the same two counts,
/// and under its threshold it selects with no holder named
/// (`select_worker_with_tokens`, `model_gateway/src/policies/cache_aware.rs`).
#[test]
fn behind_a_draw_a_sent_prefix_counts_by_its_share_of_the_whole_prompt() {
    let engine = built_in();
    // Sixty-four rows. Row 7 was sent the prefix and is the one busy
    // row: it takes a request it holds, and an idle row takes any other.
    let pool: Vec<Candidate> = (0..64)
        .map(|row| candidate(row, if row == 7 { 2 } else { 0 }, 0).0)
        .collect();
    for seed in 0..32 {
        // 0.302 of 53 tokens, 0.296 of 54.
        let held = decided_past_the_sample(&engine, &pool, 53, seed);
        assert_eq!(held, 7, "53 tokens, seed {seed}");
        let missed = decided_past_the_sample(&engine, &pool, 54, seed);
        assert_ne!(missed, 7, "54 tokens, seed {seed}");
    }
}

/// The stage's word of a row: its match by the stage's source, of the
/// request's blocks, and where the match was read.
#[test]
fn the_stage_says_what_a_row_holds_by_its_source() {
    use AffinitySource::{Index, Merged, Predictor};
    let said = |source, overlap_blocks, predicted_blocks| {
        let params = PrefixAffinityParams {
            source: Some(source),
            ..PrefixAffinityParams::default()
        };
        let stage = PrefixAffinity::new(&params, Gates::of(Some(&params), None, Some(16)));
        let column = [AffinityFacts {
            overlap_blocks,
            predicted_blocks,
            ..AffinityFacts::default()
        }];
        let facts = RequestFacts {
            affinity: &column,
            ..facts(16)
        };
        let said = stage.said(&facts, &rows(&[candidate(0, 0, 0)]), 0);
        assert!(!said.margin_held);
        (said.blocks, said.of, said.source)
    };
    // The index's blocks, at any depth.
    assert_eq!(said(Index, 3, 12), (3, 16, OverlapSource::Index));
    // The predictor's, past the stage's threshold alone.
    assert_eq!(said(Predictor, 9, 12), (12, 16, OverlapSource::Predictor));
    assert_eq!(said(Predictor, 9, 4), (0, 16, OverlapSource::None));
    // Merged: the larger of the two, the index on a tie.
    assert_eq!(said(Merged, 3, 12), (12, 16, OverlapSource::Predictor));
    assert_eq!(said(Merged, 13, 12), (13, 16, OverlapSource::Index));
    assert_eq!(said(Merged, 12, 12), (12, 16, OverlapSource::Index));
    assert_eq!(said(Merged, 0, 0), (0, 16, OverlapSource::None));
}

/// A row no host named and a row past a column hold nothing. A request
/// past sixteen bits of blocks halves both counts until its own fits,
/// and their share stands.
#[test]
fn a_row_nobody_named_holds_nothing_and_a_long_request_keeps_its_share() {
    let stage = affinity(None);
    let pool = rows(&[candidate(0, 0, 0), candidate(1, 0, 0)]);
    let holders = [holder(1, 5)];
    let named = RequestFacts {
        named: Some(named(&holders, &[], false)),
        ..facts(16)
    };
    let nothing = Overlap {
        of: 16,
        ..Overlap::default()
    };
    assert_eq!(stage.said(&named, &pool, 1).blocks, 5);
    assert_eq!(stage.said(&named, &pool, 0), nothing);
    let column = [AffinityFacts {
        overlap_blocks: 70_000,
        ..AffinityFacts::default()
    }];
    let long = RequestFacts {
        affinity: &column,
        prompt_tokens: 16 * 80_000,
        ..facts(16)
    };
    let said = stage.said(&long, &pool, 0);
    assert_eq!((said.blocks, said.of), (35_000, 40_000));
    assert_eq!(stage.said(&long, &pool, 9).blocks, 0);
    let longer = RequestFacts {
        affinity: &column,
        prompt_tokens: 16 * 300_000,
        ..facts(16)
    };
    let said = stage.said(&longer, &pool, 0);
    assert_eq!((said.blocks, said.of), (8_750, 37_500));
}

/// The rows a lent tree's match named: `holders`, and the match's two
/// numbers.
fn in_tree(holders: &[AffinityHolder], matched: u32, of: u32) -> AffinityRows<'_> {
    AffinityRows {
        tree: Some(TreeMatch::new(matched, of)),
        ..named(holders, &[], false)
    }
}

/// Rows a lent tree's match named are scored by the match's own share:
/// its size over the request's, nothing rounded to a block. Where the
/// share is over the threshold every row named is a holder, though its
/// whole blocks would not clear, or are none. At the threshold, or
/// with nobody named, nobody is. The same rows with no tree's match are
/// read by their whole blocks, as before. Behind a draw the scores are
/// the same, and a source that reads the index alone follows no tree.
///
/// The classic policy follows a tree's match where its share is over
/// `cache_threshold` and makes every tenant of it a candidate
/// (`select_worker_with_tokens` and `select_matched_candidate` in
/// `model_gateway/src/policies/cache_aware.rs`).
#[test]
fn rows_a_trees_match_named_are_scored_by_the_matchs_share() {
    let stage = affinity(None);
    let pool = rows(&[candidate(0, 0, 0), candidate(1, 0, 0), candidate(2, 0, 0)]);
    // One whole block of the request's sixteen, and no whole block.
    let sent = |row, predicted_blocks| AffinityHolder {
        row,
        overlap_blocks: 0,
        predicted_blocks,
    };
    let holders = [sent(0, 1), sent(2, 0)];
    let facts = facts(16);
    let alike = [0.5, 0.5, 0.5];
    let over = scores_named(&stage, &facts, &pool, in_tree(&holders, 31, 100));
    assert_eq!(over, [1.0, 0.5, 1.0]);
    // Three of ten is the default threshold, and not over it.
    let at = scores_named(&stage, &facts, &pool, in_tree(&holders, 3, 10));
    assert_eq!(at, alike);
    let nobody = scores_named(&stage, &facts, &pool, in_tree(&[], 31, 100));
    assert_eq!(nobody, alike);
    // No tree's match: one block of sixteen is under the threshold.
    let blocks = scores_named(&stage, &facts, &pool, named(&holders, &[], false));
    assert_eq!(blocks, alike);
    let drawn = AffinityRows {
        mean_in_flight: Some(0.0),
        ..in_tree(&holders, 31, 100)
    };
    assert_eq!(scores_named(&stage, &facts, &pool, drawn), over);
    let params = PrefixAffinityParams {
        source: Some(AffinitySource::Index),
        ..PrefixAffinityParams::default()
    };
    let indexed = PrefixAffinity::new(&params, Gates::of(Some(&params), None, Some(16)));
    let unread = scores_named(&indexed, &facts, &pool, in_tree(&holders, 31, 100));
    assert_eq!(unread, alike);
}

/// A tree's match is priced at its whole blocks of the tree's unit, a
/// text's UTF-8 bytes at four a token: the one count of a tree's match that
/// is rounded, as the classic policy prices it
/// (`select_matched_candidate` and `tree_request` in
/// `model_gateway/src/policies/cache_aware.rs`). So a loaded holder of
/// eight blocks is kept by its price, and one of a match under one
/// block is not. The stage says the match's two numbers of a row the
/// match named, where it follows the match, and a miss of the request's
/// blocks of any other row.
#[test]
fn a_trees_match_is_priced_in_whole_blocks_and_said_in_its_own_unit() {
    let gates = Gates::of(None, None, Some(16));
    assert_eq!(gates.tokens_in_tree(40, HashKind::Token), 32.0);
    assert_eq!(gates.tokens_in_tree(40, HashKind::Text), 8.0);
    assert_eq!(gates.tokens_in_tree(15, HashKind::Token), 0.0);

    let stage = affinity(Some(SpillParams {
        rel: Some(1.1),
        prefix_margin_tokens: Some(8),
        ..SpillParams::default()
    }));
    let pool = rows(&[
        candidate(0, 10, 0),
        candidate(1, 0, 0),
        candidate(2, 0, 0),
        candidate(3, 0, 0),
    ]);
    let holders = [AffinityHolder {
        row: 0,
        overlap_blocks: 0,
        predicted_blocks: 0,
    }];
    let said = |matched: u32, of: u32, row: u32| {
        let facts = RequestFacts {
            named: Some(in_tree(&holders, matched, of)),
            ..facts(16)
        };
        let mut out = vec![0.0; 4];
        stage.score(&facts, &pool, &kept(4), &mut out);
        (out, stage.said(&facts, &pool, row))
    };
    let tree = |blocks: u16, of: u16, margin_held: bool| Overlap {
        blocks,
        of,
        source: OverlapSource::Tree,
        margin_held,
    };
    // Eight whole blocks are sixteen requests' worth: over the swing's
    // margin of four, and under the priced one.
    let (scores, word) = said(128, 256, 0);
    assert_eq!(scores, [1.0, 0.5, 0.5, 0.5]);
    assert_eq!(word, tree(128, 256, true));
    // Fifteen tokens of forty clear the threshold and are no whole
    // block: nothing is priced, and the loaded holder spills.
    let (scores, word) = said(15, 40, 0);
    assert_eq!(scores, [0.0, 0.5, 0.5, 0.5]);
    assert_eq!(word, tree(15, 40, false));
    // A row the match did not name, and a match the stage does not
    // follow: a miss of the request's sixteen blocks.
    let miss = Overlap {
        of: 16,
        ..Overlap::default()
    };
    assert_eq!(said(128, 256, 1).1, miss);
    assert_eq!(said(30, 100, 0).1, miss);
}

/// A head a placement map holds is priced by its whole count, where a
/// tree's match of as many tokens is priced by its whole blocks
/// ([`TreeMatch::counted`]). Forty-seven tokens at eight a request are six
/// requests' worth, and their two whole blocks are four. A holder seven
/// requests over three idle workers stands under the first margin and
/// over the second: it keeps the request as a map's holder, and spills it
/// as a tree's. A head is in tokens whatever the request's hash kind: under
/// the text kind nothing divides it by four, so the holder keeps the
/// request there too.
///
/// The classic policy prices a hash index's holder by its boundary's
/// tokens: `select_worker_hash` hands `select_final_from_affinity` the
/// boundary, and `held_prefix_margin` divides it
/// (`model_gateway/src/policies/cache_aware.rs`).
#[test]
fn a_counted_head_is_priced_by_its_tokens() {
    let stage = affinity(Some(SpillParams {
        rel: Some(1.1),
        prefix_margin_tokens: Some(8),
        ..SpillParams::default()
    }));
    let pool = rows(&[
        candidate(0, 7, 0),
        candidate(1, 0, 0),
        candidate(2, 0, 0),
        candidate(3, 0, 0),
    ]);
    let holders = [AffinityHolder {
        row: 0,
        overlap_blocks: 0,
        predicted_blocks: 2,
    }];
    let scored = |tree: TreeMatch, hash_kind: HashKind| {
        let rows = AffinityRows {
            tree: Some(tree),
            ..named(&holders, &[], false)
        };
        let facts = RequestFacts {
            hash_kind,
            ..facts(6)
        };
        scores_named(&stage, &facts, &pool, rows)
    };
    let held = [1.0, 0.5, 0.5, 0.5];
    assert_eq!(scored(TreeMatch::head(47, 96), HashKind::Token), held);
    assert_eq!(scored(TreeMatch::head(47, 96), HashKind::Text), held);
    let spilt = [0.0, 0.5, 0.5, 0.5];
    assert_eq!(scored(TreeMatch::new(47, 96), HashKind::Token), spilt);
}

/// One holder over the swing's margin and under the priced one: the
/// stage says the margin held. It says so once, of its own pass, of a
/// deepest holder, and not behind [`forget_prefix_pass`].
#[test]
fn the_word_of_a_pass_is_one_decisions_and_one_stages() {
    let gate = || {
        affinity(Some(SpillParams {
            rel: Some(1.1),
            prefix_margin_tokens: Some(8),
            ..SpillParams::default()
        }))
    };
    let (stage, other) = (gate(), gate());
    let pool = [
        candidate(0, 10, 8),
        candidate(1, 0, 0),
        candidate(2, 0, 0),
        candidate(3, 0, 0),
    ];
    let (rows, column) = (rows(&pool), column(&pool));
    let facts = RequestFacts {
        affinity: &column,
        ..facts(16)
    };
    let pass = |stage: &PrefixAffinity| {
        let mut out = vec![0.0; 4];
        stage.score(&facts, &rows, &kept(4), &mut out);
        out
    };
    assert_eq!(pass(&stage), vec![1.0, 0.5, 0.5, 0.5]);
    let held = Overlap {
        blocks: 8,
        of: 16,
        source: OverlapSource::Index,
        margin_held: true,
    };
    assert_eq!(stage.said(&facts, &rows, 0), held);
    // Asked again, the word is spent.
    assert!(!stage.said(&facts, &rows, 0).margin_held);
    // A row that is no deepest holder was kept by no price.
    pass(&stage);
    assert!(!stage.said(&facts, &rows, 1).margin_held);
    // The first stage of a decision to judge keeps the slot: a later
    // stage's pass does not take its word.
    pass(&stage);
    pass(&other);
    assert!(stage.said(&facts, &rows, 0).margin_held);
    // One stage's pass is no word of another's.
    pass(&other);
    assert!(!stage.said(&facts, &rows, 0).margin_held);
    // A decision whose overlap the engine states begins with no word.
    pass(&stage);
    forget_prefix_pass();
    assert!(!stage.said(&facts, &rows, 0).margin_held);
}

/// A later pass of the same stage writes over its own word: the word
/// left is of the stage's last pass. Over level loads the swing's
/// margin spills nobody, so no price kept the holder.
#[test]
fn a_later_pass_of_a_stage_writes_over_its_own_word() {
    let stage = affinity(Some(SpillParams {
        rel: Some(1.1),
        prefix_margin_tokens: Some(8),
        ..SpillParams::default()
    }));
    let pool = |others| {
        [
            candidate(0, 10, 8),
            candidate(1, others, 0),
            candidate(2, others, 0),
            candidate(3, others, 0),
        ]
    };
    let (busy, level) = (pool(0), pool(10));
    let pass = |pool: &[Held]| scores(&stage, &facts(16), pool);
    let held = |pool: &[Held]| {
        let column = column(pool);
        let facts = RequestFacts {
            affinity: &column,
            ..facts(16)
        };
        stage.said(&facts, &rows(pool), 0).margin_held
    };
    forget_prefix_pass();
    assert_eq!(pass(&busy), vec![1.0, 0.5, 0.5, 0.5]);
    assert!(held(&busy));
    assert_eq!(pass(&busy), vec![1.0, 0.5, 0.5, 0.5]);
    assert_eq!(pass(&level), vec![1.0, 0.5, 0.5, 0.5]);
    assert!(!held(&level));
}

/// The margin's bit is the difference of two scores: the stage that
/// prices the held prefix puts the row in front, and the same gate
/// with no price puts it behind. Over pools, holders, loads and
/// orders drawn at random, on a column, on named rows and behind a
/// draw with the engine's mean, a decode phase among them. The word
/// is one decision's: asked a second time it says no margin.
#[test]
fn the_margin_held_is_the_price_alone_keeping_a_row_in_front() {
    let gate = |prefix_margin_tokens| {
        affinity(Some(SpillParams {
            rel: Some(1.1),
            prefix_margin_tokens,
            ..SpillParams::default()
        }))
    };
    let (priced, plain) = (gate(Some(8)), gate(None));
    let mut state = 0x9e37_79b9_7f4a_7c15u64;
    let mut next = |below: u64| {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (state >> 33) % below
    };
    let mut held = [0u32; 3];
    for round in 0..3_000u32 {
        let n = 1 + next(24) as u32;
        let pool: Vec<Candidate> = (0..n)
            .map(|row| candidate(row, next(40) as u32, 0).0)
            .collect();
        // Every fourth round names nobody.
        let mut holders = Vec::new();
        let mut column = vec![AffinityFacts::default(); n as usize];
        for row in 0..n {
            if round % 4 != 0 && next(3) == 0 {
                let blocks = 1 + next(16) as u32;
                holders.push(holder(row, blocks));
                column[row as usize].overlap_blocks = blocks;
            }
        }
        // A draw's order: some of the rows, each once.
        let mut order: Vec<u32> = (0..n).filter(|&row| row == 0 || next(4) != 0).collect();
        for i in (1..order.len()).rev() {
            order.swap(i, next(i as u64 + 1) as usize);
        }
        let whole = named(&holders, &[], false);
        let drawn = AffinityRows {
            mean_in_flight: Some(mean_in_flight(&RequestFacts::default(), &pool, &order)),
            ..whole
        };
        // Named rows, named rows behind a draw, a column.
        let feed = round as usize % 3;
        let facts = RequestFacts {
            affinity: if feed == 2 { &column } else { &[] },
            named: [Some(whole), Some(drawn), None][feed],
            phase: if round % 5 == 0 {
                Phase::Decode
            } else {
                Phase::Single
            },
            ..facts(16)
        };
        let scored = |stage: &PrefixAffinity| {
            let mut out = vec![0.0; order.len()];
            stage.score(&facts, &pool, &order, &mut out);
            out
        };
        let unpriced = scored(&plain);
        for (at, &row) in order.iter().enumerate() {
            // The pass that decided is the last that ran.
            let by_price = scored(&priced);
            let kept = by_price[at] >= 1.0 && unpriced[at] <= 0.0;
            assert_eq!(
                priced.said(&facts, &pool, row).margin_held,
                kept,
                "round {round}, row {row}: {holders:?}, order {order:?}"
            );
            assert!(
                !priced.said(&facts, &pool, row).margin_held,
                "round {round}, row {row}: asked twice"
            );
            held[feed] += u32::from(kept);
        }
    }
    assert!(
        held.iter().all(|&rows| rows > 30),
        "rows the price alone kept, a feed: {held:?}"
    );
}

/// The prefix stage's body behind a draw scores as the whole pass's
/// does: over pools, holders, loads and orders drawn at random, under
/// a plain gate, a relative one and one that prices the held prefix,
/// a decode phase among them. Both reads judge by one mean.
#[test]
fn behind_a_draw_the_prefix_stage_scores_as_the_whole_pass_does() {
    let gate = |prefix_margin_tokens| {
        affinity(Some(SpillParams {
            rel: Some(1.1),
            prefix_margin_tokens,
            ..SpillParams::default()
        }))
    };
    let stages = [affinity(None), gate(None), gate(Some(8))];
    let mut state = 0x9e37_79b9_7f4a_7c15u64;
    let mut next = |below: u64| {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (state >> 33) % below
    };
    let mut reached = [0u32; 3];
    for round in 0..3_000u32 {
        let n = 1 + next(24) as u32;
        let pool: Vec<Candidate> = (0..n)
            .map(|row| candidate(row, next(40) as u32, 0).0)
            .collect();
        // Every fourth round names nobody.
        let mut holders = Vec::new();
        for row in 0..n {
            if round % 4 != 0 && next(3) == 0 {
                holders.push(holder(row, 1 + next(16) as u32));
            }
        }
        // A draw's order: some of the rows, each once.
        let mut order: Vec<u32> = (0..n).filter(|&row| row == 0 || next(4) != 0).collect();
        for i in (1..order.len()).rev() {
            order.swap(i, next(i as u64 + 1) as usize);
        }
        let whole = named(&holders, &[], false);
        let drawn = AffinityRows {
            mean_in_flight: Some(mean_in_flight(&RequestFacts::default(), &pool, &order)),
            ..whole
        };
        let stage = &stages[round as usize % stages.len()];
        let [by_pass, by_draw] = [whole, drawn].map(|named| {
            let facts = RequestFacts {
                named: Some(named),
                phase: if round % 5 == 0 {
                    Phase::Decode
                } else {
                    Phase::Single
                },
                ..facts(16)
            };
            let mut out = vec![0.0; order.len()];
            stage.score(&facts, &pool, &order, &mut out);
            out
        });
        assert_eq!(
            by_draw, by_pass,
            "round {round}: {holders:?}, order {order:?}"
        );
        for (score, count) in [0.0, 0.5, 1.0].into_iter().zip(&mut reached) {
            *count += u32::from(by_pass.contains(&score));
        }
    }
    // The rounds reach every score.
    assert!(reached.iter().all(|&rounds| rounds > 300), "{reached:?}");
}

/// A holder whose local in-flight count is diluted across router replicas
/// spills when its backend report states concurrency past the count gate.
#[test]
fn a_holder_loaded_past_the_gate_by_its_backend_report_spills() {
    let mut pool: Vec<(Candidate, AffinityFacts)> = (0..12)
        .map(|row| candidate(row, 0, if row == 0 { 16 } else { 0 }))
        .collect();
    pool[0].0.in_flight = 1;
    pool[0].0.load = Some(LoadRow {
        running: 5,
        ..LoadRow::default()
    });
    for (c, _) in &mut pool[1..3] {
        c.load = Some(LoadRow {
            running: 1,
            ..LoadRow::default()
        });
    }
    for (c, _) in &mut pool[3..] {
        c.load = Some(LoadRow::default());
    }
    let scored = scores(&affinity(None), &facts(16), &pool);
    assert_eq!(
        scored[0], 0.0,
        "backend running count past the gate spills the holder"
    );
    assert!(
        scored[1..].iter().all(|&s| s == 0.5),
        "idle peers stay under the gate: {scored:?}"
    );
}

/// A queueing holder spills below the four-request count floor when its
/// excess waiting token-work outweighs both its held prefix and one mean
/// prefill, holds when its cached prefix or a peer's in-transit load is
/// larger, holds under uniform queueing, and ignores held prefix on decode.
#[test]
fn a_queueing_holder_spills_when_excess_waiting_work_beats_its_held_prefix() {
    let stage = affinity(None);

    // 4,096 held tokens (256 blocks) vs 32,768 waiting uncached tokens -> spills.
    let mut pool = [candidate(0, 1, 256), candidate(1, 0, 0)];
    pool[0].0.load = Some(LoadRow {
        running: 1,
        queued: 1,
        waiting_uncached_tokens: 32_768,
        ..LoadRow::default()
    });
    pool[1].0.load = Some(LoadRow::default());
    let req_4k = RequestFacts {
        prompt_tokens: 4_096,
        ..facts(16)
    };
    assert_eq!(
        scores(&stage, &req_4k, &pool),
        [0.0, 0.5],
        "excess waiting tokens above held prefix must spill"
    );

    // 65,536 held tokens (4,096 blocks) vs 4,096 waiting uncached tokens -> keeps affinity.
    let mut deep = [candidate(0, 1, 4_096), candidate(1, 0, 0)];
    deep[0].0.load = Some(LoadRow {
        running: 1,
        queued: 1,
        waiting_uncached_tokens: 4_096,
        ..LoadRow::default()
    });
    deep[1].0.load = Some(LoadRow::default());
    let req_64k = RequestFacts {
        prompt_tokens: 65_536,
        ..facts(16)
    };
    assert_eq!(
        scores(&stage, &req_64k, &deep),
        [1.0, 0.5],
        "a deep cached prefix must hold against a smaller waiting queue"
    );

    // Decode prefills nothing again: the same 65,536-token match spills on
    // 4,096 waiting tokens.
    let decode = RequestFacts {
        phase: Phase::Decode,
        ..req_64k
    };
    assert_eq!(
        scores(&stage, &decode, &deep),
        [0.0, 0.5],
        "decode ignores held prefix when testing queue pressure"
    );

    // Uniform saturation: both workers carry the same queue -> holds.
    let mut uniform = [candidate(0, 1, 64), candidate(1, 1, 0)];
    let saturated = Some(LoadRow {
        running: 2,
        queued: 2,
        waiting_uncached_tokens: 32_768,
        ..LoadRow::default()
    });
    uniform[0].0.load = saturated;
    uniform[1].0.load = saturated;
    assert_eq!(
        scores(&stage, &facts(64), &uniform),
        [1.0, 0.5],
        "uniformly queueing pools keep cache affinity"
    );

    // Peer hiding four in-transit requests (4,096 backlog) protects a holder
    // with 2,048 reported waiting tokens.
    let mut in_transit = [candidate(0, 0, 32), candidate(1, 4, 0)];
    in_transit[0].0.load = Some(LoadRow {
        running: 1,
        queued: 1,
        waiting_uncached_tokens: 2_048,
        ..LoadRow::default()
    });
    in_transit[1].0.load = Some(LoadRow::default());
    assert_eq!(
        scores(&stage, &facts(32), &in_transit),
        [1.0, 0.5],
        "unaccounted local in-flight work on a peer floors the pool backlog"
    );
}

/// Local dispatches recorded after a worker's latest load sample add to its
/// reported concurrency so a local burst still spills even when
/// `reported >= local`.
#[test]
fn a_local_burst_between_polls_spills_when_dispatch_credit_is_shared() {
    use std::sync::Arc;

    use crate::{
        engine::decision::Target,
        tracking::{
            dispatch_credit::{DispatchCredit, SentSettings},
            lease::{Lease, Side},
        },
    };

    let sent = Arc::new(DispatchCredit::new(SentSettings::default()));
    let stage = PrefixAffinity::new(&PrefixAffinityParams::default(), Gates::default())
        .with_sent(Arc::clone(&sent));
    let mut pool: Vec<(Candidate, AffinityFacts)> = (0..12)
        .map(|row| {
            let mut item = candidate(
                row,
                if row == 0 { 10 } else { 0 },
                if row == 0 { 16 } else { 0 },
            );
            item.0.load_sampled_at_micros = 1_000_000;
            item.0.load = Some(LoadRow {
                running: 10,
                ..LoadRow::default()
            });
            item
        })
        .collect();
    let target = Target {
        position: 0,
        id: pool[0].0.id,
        dp_rank: 0,
        pair: None,
    };
    let lease = Lease {
        issued_micros: 1_100_000,
        tokens: 1_024,
        ..Lease::default()
    };
    for _ in 0..10 {
        sent.dispatched(&lease, &target, Side::Single, 0, || true);
    }
    let req = RequestFacts {
        now_micros: 1_200_000,
        ..facts(16)
    };
    let scored = scores(&stage, &req, &pool);
    assert_eq!(
        scored[0], 0.0,
        "10 post-sample local dispatches atop 10 reported must spill: {scored:?}"
    );
    assert!(scored[1..].iter().all(|&s| s == 0.5));

    // Completed local dispatches before the next sample do not keep inflating
    // concurrency once local in-flight drops to zero.
    pool[0].0.in_flight = 0;
    let drained = scores(&stage, &req, &pool);
    assert_eq!(
        drained[0], 1.0,
        "completed dispatches between samples must not falsely spill"
    );

    // Once the worker's sample catches up past the burst, the credit clears
    // and no double counting happens even if new local requests are active.
    pool[0].0.in_flight = 10;
    pool[0].0.load_sampled_at_micros = 1_200_000;
    let settled = scores(&stage, &req, &pool);
    assert_eq!(settled[0], 1.0, "post-sample credit retires once sampled");
}

/// An unreported worker must not pull `min_backlog` down to zero when every
/// reporting worker carries the same waiting queue.
#[test]
fn a_missing_report_does_not_pull_down_the_reporting_pools_queue_baseline() {
    let stage = affinity(None);
    let mut pool = [candidate(0, 1, 64), candidate(1, 1, 0), candidate(2, 0, 0)];
    let saturated = Some(LoadRow {
        running: 2,
        queued: 2,
        waiting_uncached_tokens: 8_192,
        ..LoadRow::default()
    });
    pool[0].0.load = saturated;
    pool[1].0.load = saturated;
    pool[2].0.load = None;
    assert_eq!(
        scores(&stage, &facts(64), &pool),
        [1.0, 0.5, 0.5],
        "missing report must not make reporting workers spill against a fake zero baseline"
    );
}

/// Positive `waiting_uncached_tokens` triggers the queue gate even when
/// `queued == 0` (matching engines that publish pending token-work before
/// their first request-count sample).
#[test]
fn a_waiting_token_report_without_waiting_request_count_spills() {
    let stage = affinity(None);
    let mut pool = [candidate(0, 1, 16), candidate(1, 0, 0)];
    pool[0].0.load = Some(LoadRow {
        running: 1,
        queued: 0,
        waiting_uncached_tokens: 8_192,
        ..LoadRow::default()
    });
    pool[1].0.load = Some(LoadRow::default());
    assert_eq!(
        scores(&stage, &facts(16), &pool),
        [0.0, 0.5],
        "positive waiting_uncached_tokens must spill even when queued == 0"
    );
}

/// Stale backend load reports older than the spill freshness bound fall back
/// to local in-flight counts instead of spilling an idle holder.
#[test]
fn a_stale_backend_report_is_ignored_by_the_spill_gate() {
    let stage = affinity(None);
    let mut pool = [candidate(0, 1, 16), candidate(1, 0, 0)];
    pool[0].0.load_sampled_at_micros = 5_000_000;
    pool[0].0.load = Some(LoadRow {
        running: 10,
        queued: 4,
        waiting_uncached_tokens: 32_768,
        ..LoadRow::default()
    });
    pool[1].0.load_sampled_at_micros = 9_900_000;
    pool[1].0.load = Some(LoadRow::default());

    let req = RequestFacts {
        now_micros: 10_000_000,
        ..facts(16)
    };
    assert_eq!(
        scores(&stage, &req, &pool),
        [1.0, 0.5],
        "5s-old report must be ignored by the spill gate"
    );

    pool[0].0.load_sampled_at_micros = 9_500_000;
    assert_eq!(
        scores(&stage, &req, &pool),
        [0.0, 0.5],
        "fresh 500ms report must trip the spill gate"
    );
}

/// `said` respects both `WithLoadReportAgeLimit` cutoffs and the queue spill
/// gate when reporting `prefix_margin_held`.
#[test]
fn said_respects_load_report_age_limit_and_queue_gate() {
    use crate::stages::scorers::with_load_report_age_limit;

    let priced = PrefixAffinity::new(
        &PrefixAffinityParams::default(),
        Gates {
            prefix_margin_tokens: 128,
            ..Gates::default()
        },
    );
    let wrapped = with_load_report_age_limit(priced, Some(500));

    // Case 1: 1s-old report is within the 2s spill limit but past the 500ms
    // profile age limit; local load is 0, so margin was not needed.
    let mut aged = [candidate(0, 0, 64), candidate(1, 0, 0)];
    aged[0].0.load_sampled_at_micros = 9_000_000;
    aged[0].0.load = Some(LoadRow {
        running: 6,
        ..LoadRow::default()
    });
    aged[1].0.load_sampled_at_micros = 9_900_000;
    aged[1].0.load = Some(LoadRow::default());
    let req = RequestFacts {
        now_micros: 10_000_000,
        ..facts(64)
    };
    let (cands, aff) = (rows(&aged), column(&aged));
    let req = RequestFacts {
        affinity: &aff,
        ..req
    };
    let mut out = [0.0; 2];
    wrapped.score(&req, &cands, &[0, 1], &mut out);
    assert_eq!(out, [1.0, 0.5]);
    assert!(
        !wrapped.said(&req, &cands, 0).margin_held,
        "stale-for-profile report must not mark margin_held"
    );

    // Case 2: fresh report has running=12 (mean=6, swing=5 -> 12 > 11 over
    // swing margin, and priced margin for 1,024 held tokens is 8 -> 12 <= 14)
    // AND a large waiting queue that actually spills the holder -> margin_held
    // must be false.
    let mut queued = aged;
    queued[0].0.load_sampled_at_micros = 9_900_000;
    queued[0].0.load = Some(LoadRow {
        running: 12,
        queued: 2,
        waiting_uncached_tokens: 32_768,
        ..LoadRow::default()
    });
    let (cands, aff) = (rows(&queued), column(&queued));
    let req = RequestFacts {
        affinity: &aff,
        ..req
    };
    wrapped.score(&req, &cands, &[0, 1], &mut out);
    assert_eq!(out, [0.0, 0.5], "queue gate spilled the holder");
    assert!(
        !wrapped.said(&req, &cands, 0).margin_held,
        "spilled holder must not report margin_held"
    );

    // Case 3: clearing the waiting queue keeps the holder via the priced count
    // margin -> margin_held must be true.
    queued[0].0.load = Some(LoadRow {
        running: 12,
        ..LoadRow::default()
    });
    let (cands, aff) = (rows(&queued), column(&queued));
    let req = RequestFacts {
        affinity: &aff,
        ..req
    };
    wrapped.score(&req, &cands, &[0, 1], &mut out);
    assert_eq!(out, [1.0, 0.5]);
    assert!(
        wrapped.said(&req, &cands, 0).margin_held,
        "holder kept by priced margin must report margin_held"
    );
}

/// Completed post-sample dispatches must drop out of the spill gate's credit
/// even while older pre-sample local requests stay active on the holder.
#[test]
fn completed_post_sample_dispatches_do_not_inflate_spill_load() {
    use crate::{
        engine::Target,
        tracking::{
            dispatch_credit::{DispatchCredit, SentSettings},
            lease::{Lease, Side},
        },
    };

    let credit = Arc::new(DispatchCredit::new(SentSettings::default()));
    let stage = PrefixAffinity::new(&PrefixAffinityParams::default(), Gates::default())
        .with_sent(Arc::clone(&credit));

    // Twelve workers each report 10 running requests sampled at t=9.9s; holder
    // 0 has 10 active pre-sample local requests.
    let mut pool: Vec<(Candidate, AffinityFacts)> = (0..12)
        .map(|i| {
            let mut row = candidate(i, if i == 0 { 10 } else { 0 }, if i == 0 { 16 } else { 0 });
            row.0.load_sampled_at_micros = 9_900_000;
            row.0.load = Some(LoadRow {
                running: 10,
                ..LoadRow::default()
            });
            row
        })
        .collect();

    // One pre-sample dispatch sits in the tally ahead of the sample at t=9.9s;
    // eight short requests then dispatch after the sample and complete before
    // the scorer reads that sample for the first time. Releasing the pre-sample
    // dispatch must preserve completion credit for the eight post-sample ends.
    let target = Target {
        id: pool[0].0.id,
        dp_rank: pool[0].0.dp_rank,
        ..Target::default()
    };
    let pre_sample = Lease {
        issued_micros: 9_800_000,
        tokens: 512,
        ..Lease::default()
    };
    credit.dispatched(&pre_sample, &target, Side::Single, 0, || true);
    for k in 0..8u64 {
        let lease = Lease {
            issued_micros: 9_910_000 + k * 1_000,
            tokens: 256,
            ..Lease::default()
        };
        credit.dispatched(&lease, &target, Side::Single, 0, || true);
        credit.send_ended(0, (target.id, target.dp_rank), &lease, Side::Single, 0);
    }

    let req = RequestFacts {
        now_micros: 10_000_000,
        ..facts(16)
    };
    let s = scores(&stage, &req, &pool);
    assert_eq!(
        s[0], 1.0,
        "completed post-sample dispatches must not inflate holder concurrency past the spill gate"
    );

    // By contrast, 10 still-outstanding post-sample dispatches DO spill the
    // holder when all 10 are still in flight locally.
    pool[0].0.in_flight = 10;
    for k in 0..10u64 {
        let lease = Lease {
            issued_micros: 9_950_000 + k * 1_000,
            tokens: 256,
            ..Lease::default()
        };
        credit.dispatched(&lease, &target, Side::Single, 0, || true);
    }
    let s = scores(&stage, &req, &pool);
    assert_eq!(
        s[0], 0.0,
        "10 still-outstanding post-sample dispatches must stack on reported concurrency and spill"
    );
}

/// When one peer's report expires on an equally loaded two-worker pool, the
/// fresh holder is compared against fresh reporters alone instead of letting
/// the expired peer drag the reported mean down by half.
#[test]
fn an_expired_peer_report_does_not_drag_down_reported_mean() {
    let stage = affinity(None);
    let mut pool = [candidate(0, 0, 16), candidate(1, 0, 0)];
    pool[0].0.load_sampled_at_micros = 9_900_000;
    pool[0].0.load = Some(LoadRow {
        running: 32,
        ..LoadRow::default()
    });
    pool[1].0.load_sampled_at_micros = 4_000_000;
    pool[1].0.load = Some(LoadRow {
        running: 32,
        ..LoadRow::default()
    });
    let req = RequestFacts {
        now_micros: 10_000_000,
        ..facts(16)
    };
    assert_eq!(
        scores(&stage, &req, &pool),
        [1.0, 0.5],
        "an expired peer report must not halve the fresh-reporter mean and spill the holder"
    );
}

/// Behind a draw where none of the sampled rows carried a fresh report, a
/// holder outside the sample that does carry a fresh report must not be judged
/// against a fabricated zero backlog or zero reported mean.
#[test]
fn a_drawn_sample_without_fresh_reports_does_not_spill_a_reporting_holder() {
    use crate::engine::view::{AffinityHolder, AffinityRows, SpillStats};

    let stage = affinity(None);
    let mut pool = [candidate(0, 0, 16), candidate(1, 0, 0)];
    pool[0].0.load_sampled_at_micros = 9_900_000;
    pool[0].0.load = Some(LoadRow {
        running: 10,
        queued: 2,
        waiting_uncached_tokens: 32_768,
        ..LoadRow::default()
    });
    let holders = [AffinityHolder {
        row: 0,
        overlap_blocks: 16,
        predicted_blocks: 0,
    }];
    let named = AffinityRows {
        holders: &holders,
        ..AffinityRows::default()
    }
    .with_drawn_spill(SpillStats {
        avg_local: 0.0,
        avg_reported: None,
        all_reported: false,
        min_backlog: None,
    });
    let cands = rows(&pool);
    let req = RequestFacts {
        now_micros: 10_000_000,
        named: Some(named),
        ..facts(16)
    };
    let mut out = [0.0; 2];
    stage.score(&req, &cands, &[0, 1], &mut out);
    assert_eq!(
        out,
        [1.0, 0.5],
        "a drawn sample with no fresh reports must not spill a reporting holder outside the sample"
    );
}

/// One sized dispatch (1 token) must not suppress the `mean_prefill_tokens`
/// fallback estimate for a concurrent unsized/textless dispatch on the same
/// rank, and completing either must leave the exact other's tokens.
#[test]
fn sized_dispatch_does_not_suppress_unsized_fallback_tokens() {
    use crate::{
        engine::Target,
        tracking::{
            dispatch_credit::{DispatchCredit, ReportedSends, SentSettings},
            lease::{Lease, Side},
        },
    };

    let credit = DispatchCredit::new(SentSettings::default());
    let target = Target {
        id: WorkerId(7),
        dp_rank: 0,
        ..Target::default()
    };
    let sized = Lease {
        issued_micros: 1_010_000,
        tokens: 1,
        ..Lease::default()
    };
    let unsized_req = Lease {
        issued_micros: 1_020_000,
        tokens: 0,
        bytes: 0,
        ..Lease::default()
    };
    credit.dispatched(&sized, &target, Side::Single, 0, || true);
    credit.dispatched(&unsized_req, &target, Side::Single, 0, || true);

    let row = Candidate {
        id: target.id,
        dp_rank: target.dp_rank,
        load: Some(LoadRow::default()),
        load_sampled_at_micros: 1_000_000,
        ..Candidate::default()
    };
    let req = RequestFacts {
        now_micros: 1_050_000,
        ..facts(16)
    };
    assert_eq!(
        credit.pass(&req).rows().outstanding(&row, 1_024),
        (1_025, 2),
        "sized 1-token dispatch must not suppress 1,024-token fallback for unsized dispatch"
    );
    credit.send_ended(0, (target.id, target.dp_rank), &sized, Side::Single, 0);
    assert_eq!(
        credit.pass(&req).rows().outstanding(&row, 1_024),
        (1_024, 1),
        "completing the 1-token dispatch leaves the unsized fallback"
    );
    credit.send_ended(
        0,
        (target.id, target.dp_rank),
        &unsized_req,
        Side::Single,
        0,
    );
    assert_eq!(
        credit.pass(&req).rows().outstanding(&row, 1_024),
        (0, 0),
        "completing the unsized dispatch clears the remaining fallback"
    );
}

/// Decision-time multi-rank spill evaluation:
/// 1. A partial-fresh holder (one stale rank, one fresh rank with a 32,768-token
///    queue) spills to a fully reported idle peer, while a partial-fresh idle
///    peer does not lower `min_backlog` for a fully reported queued holder.
/// 2. An expired rank's 32,768-token queue is dropped at decision time even when
///    another rank sent a fresh idle heartbeat 1.5 s later.
/// 3. Staggered fresh ranks neither double-count sends reflected in a busy newer
///    rank nor allow an idle newer rank's heartbeat to erase active local sends
///    to an older-sampled rank.
#[test]
fn multi_rank_spill_evaluates_per_rank_freshness_and_staggered_credit_at_decision_time() {
    use std::sync::Arc;

    use crate::{
        engine::{
            view::{with_multi_rank_spill, MultiRankSpill, RankSpillSample},
            Target,
        },
        tracking::{
            dispatch_credit::{DispatchCredit, SentSettings},
            lease::{Lease, Side},
        },
    };

    let stage = affinity(None);
    let mut pool = [candidate(0, 0, 16), candidate(1, 0, 0)];
    pool[0].0.load_sampled_at_micros = 5_000_000;
    pool[0].0.load = Some(LoadRow {
        running: 2,
        queued: 2,
        waiting_uncached_tokens: 32_768,
        ..LoadRow::default()
    });
    pool[1].0.load_sampled_at_micros = 9_950_000;
    pool[1].0.load = Some(LoadRow::default());

    let req = RequestFacts {
        now_micros: 10_000_000,
        ..facts(16)
    };

    // Case 1a: holder has one fresh queued rank (9.95s) and one stale rank (5s).
    let mut ranks = MultiRankSpill::default();
    ranks.insert(
        pool[0].0.id,
        Box::new([
            RankSpillSample {
                running: 2,
                queued: 2,
                waiting_uncached_tokens: 32_768,
                sampled_at_micros: 9_950_000,
            },
            RankSpillSample {
                running: 0,
                queued: 0,
                waiting_uncached_tokens: 0,
                sampled_at_micros: 5_000_000,
            },
        ]),
    );
    let s = with_multi_rank_spill(Some(Arc::new(ranks)), || scores(&stage, &req, &pool));
    assert_eq!(
        s,
        [0.0, 0.5],
        "a fresh rank's 32,768-token queue must spill even when another rank on the holder is stale"
    );

    // Case 1b: conversely, a partially fresh idle peer must not lower
    // min_backlog for a fully fresh queued holder.
    pool[0].0.load_sampled_at_micros = 9_950_000;
    let mut peer_partial = MultiRankSpill::default();
    peer_partial.insert(
        pool[1].0.id,
        Box::new([
            RankSpillSample {
                running: 0,
                queued: 0,
                waiting_uncached_tokens: 0,
                sampled_at_micros: 9_950_000,
            },
            RankSpillSample {
                running: 0,
                queued: 0,
                waiting_uncached_tokens: 0,
                sampled_at_micros: 5_000_000,
            },
        ]),
    );
    let s = with_multi_rank_spill(Some(Arc::new(peer_partial)), || scores(&stage, &req, &pool));
    assert_eq!(
        s,
        [1.0, 0.5],
        "a partially fresh idle peer must not drag the reporting pool's min_backlog to 0"
    );

    // Case 2: rank 0 reported 32,768 queued tokens at t=1.0s, rank 1 sent an
    // idle heartbeat at t=2.5s, and the decision runs at t=3.5s (cutoff=1.5s).
    // Rank 0's expired queue must be dropped so the hit is NOT falsely spilled.
    let mut expired_queue = MultiRankSpill::default();
    expired_queue.insert(
        pool[0].0.id,
        Box::new([
            RankSpillSample {
                running: 2,
                queued: 2,
                waiting_uncached_tokens: 32_768,
                sampled_at_micros: 1_000_000,
            },
            RankSpillSample {
                running: 0,
                queued: 0,
                waiting_uncached_tokens: 0,
                sampled_at_micros: 2_500_000,
            },
        ]),
    );
    pool[1].0.load_sampled_at_micros = 3_400_000;
    let req_later = RequestFacts {
        now_micros: 3_500_000,
        ..facts(16)
    };
    let s = with_multi_rank_spill(Some(Arc::new(expired_queue)), || {
        scores(&stage, &req_later, &pool)
    });
    assert_eq!(
        s,
        [1.0, 0.5],
        "a newer idle heartbeat on rank 1 must not keep rank 0's expired queue alive past 2s"
    );

    // Case 3: 5 workers (holder + 4 peers at load 10) with 10 active local
    // dispatches sent to holder at t=9.85s (between rank 0 at 9.80s and rank 1
    // at 9.90s).
    let credit = Arc::new(DispatchCredit::new(SentSettings::default()));
    let credited = PrefixAffinity::new(&PrefixAffinityParams::default(), Gates::default())
        .with_sent(Arc::clone(&credit));
    let mut five: Vec<(Candidate, AffinityFacts)> = (0..5)
        .map(|i| {
            let mut row = candidate(i, if i == 0 { 10 } else { 0 }, if i == 0 { 16 } else { 0 });
            row.0.load_sampled_at_micros = if i == 0 { 9_800_000 } else { 9_900_000 };
            row.0.load = Some(LoadRow {
                running: 10,
                ..LoadRow::default()
            });
            row
        })
        .collect();
    let target = Target {
        id: five[0].0.id,
        dp_rank: five[0].0.dp_rank,
        ..Target::default()
    };
    for k in 0..10u64 {
        let lease = Lease {
            issued_micros: 9_850_000 + k * 1_000,
            tokens: 256,
            ..Lease::default()
        };
        credit.dispatched(&lease, &target, Side::Single, 0, || true);
    }

    // Case 3a: rank 1 reported running=10 at 9.90s -> absorbs the 10 local sends
    // -> no double-counting -> holder stays at effective load 10 (s[0] == 1.0).
    let mut busy_newer = MultiRankSpill::default();
    busy_newer.insert(
        five[0].0.id,
        Box::new([
            RankSpillSample {
                running: 0,
                queued: 0,
                waiting_uncached_tokens: 0,
                sampled_at_micros: 9_800_000,
            },
            RankSpillSample {
                running: 10,
                queued: 0,
                waiting_uncached_tokens: 0,
                sampled_at_micros: 9_900_000,
            },
        ]),
    );
    let s = with_multi_rank_spill(Some(Arc::new(busy_newer)), || {
        scores(&credited, &req, &five)
    });
    assert_eq!(
        s[0], 1.0,
        "staggered fresh rank 1 reporting 10 running must not double-count the 10 local sends"
    );

    // Case 3b: rank 0 reported 10 external at 9.80s and rank 1 sent an idle
    // heartbeat (running=0) at 9.90s -> rank 1 cannot reflect the 10 local sends
    // -> holder effective load is 20 > 19 -> holder spills (s[0] == 0.0).
    let mut idle_newer = MultiRankSpill::default();
    idle_newer.insert(
        five[0].0.id,
        Box::new([
            RankSpillSample {
                running: 10,
                queued: 0,
                waiting_uncached_tokens: 0,
                sampled_at_micros: 9_800_000,
            },
            RankSpillSample {
                running: 0,
                queued: 0,
                waiting_uncached_tokens: 0,
                sampled_at_micros: 9_900_000,
            },
        ]),
    );
    five[0].0.load_sampled_at_micros = 9_800_000;
    let s = with_multi_rank_spill(Some(Arc::new(idle_newer)), || {
        scores(&credited, &req, &five)
    });
    assert_eq!(
        s[0], 0.0,
        "an idle heartbeat on rank 1 must not erase 10 active local sends to rank 0"
    );
}

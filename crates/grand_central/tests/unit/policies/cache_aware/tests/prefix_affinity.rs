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

#[test]
fn a_standalone_stage_does_not_read_the_loads_it_does_not_declare() {
    let mut pool = [candidate(0, 0, 8), candidate(1, 0, 0)];
    pool[0].0.load = Some(LoadRow {
        queue_complete: true,
        queued: 1,
        waiting_uncached_tokens: DEFAULT_MEAN_PREFILL_TOKENS + 1,
        ..LoadRow::default()
    });
    pool[1].0.load = Some(LoadRow {
        queue_complete: true,
        ..LoadRow::default()
    });
    let (rows, column) = (rows(&pool), column(&pool));
    let facts = RequestFacts {
        affinity: &column,
        ..facts(16)
    };
    let stage = affinity(None);
    assert!(!stage.needs().loads);
    LOAD_READS.set(0);
    let mut out = [0.0; 2];
    stage.score(&facts, &rows, &kept(2), &mut out);
    assert_eq!(out, [1.0, 0.5]);
    assert_eq!(LOAD_READS.get(), 0);
    let (_, front) = stage.score_front(&facts, &rows, &kept(2), &kept(2), &mut out);
    assert_eq!(out, [1.0, 0.5]);
    assert_eq!(front, ScoreFront::At(1));
    assert_eq!(LOAD_READS.get(), 0);
}

#[test]
fn the_affinity_pass_reads_a_kept_rows_entry_once() {
    let pool = [candidate(0, 1, 2), candidate(1, 1, 8)];
    let (rows, column) = (rows(&pool), column(&pool));
    let facts = RequestFacts {
        affinity: &column,
        ..facts(16)
    };
    let reads = Cell::new(0u32);
    let mut out = [0.0; 2];
    let feed = Feed::Column(&column);
    affinity(None).rank(&facts, &rows, &kept(2), &mut out, feed, || {
        |i: u32| {
            reads.set(reads.get() + 1);
            column[i as usize]
        }
    });
    assert_eq!(out, [0.5, 1.0], "the deeper holder leads");
    assert_eq!(reads.get(), 2, "one read a kept row");
}

#[test]
fn a_holder_over_the_spill_gate_yields_to_the_rows_under_it() {
    let pool = [candidate(0, 40, 8), candidate(1, 0, 0), candidate(2, 0, 2)];
    let gated = affinity(Some(SpillParams {
        abs: Some(64),
        rel: Some(1.5),
        ..SpillParams::default()
    }));
    let mean = mean_in_flight(&RequestFacts::default(), &rows(&pool), &kept(3));
    assert!((mean - 40.0 / 3.0).abs() < 1e-6);
    assert_eq!(scores(&gated, &facts(16), &pool), vec![0.0, 0.5, 0.5]);
    let lifted = affinity(Some(SpillParams {
        rel: Some(4.0),
        ..SpillParams::default()
    }));
    assert_eq!(scores(&lifted, &facts(16), &pool), vec![1.0, 0.5, 0.5]);
}

#[test]
fn a_local_spill_does_not_mask_a_holders_backend_queue() {
    let stage = affinity(None).with_backend_queue(true);
    let mut pool = [candidate(0, 0, 8), candidate(1, 0, 0), candidate(2, 40, 0)];
    pool[0].0.load = Some(LoadRow {
        queue_complete: true,
        queued: 1,
        waiting_uncached_tokens: DEFAULT_MEAN_PREFILL_TOKENS + 1,
        ..LoadRow::default()
    });
    assert_eq!(scores(&stage, &facts(16), &pool), vec![1.0, 0.5, 0.0]);

    pool[1].0.load = Some(LoadRow {
        queue_complete: true,
        ..LoadRow::default()
    });
    assert_eq!(scores(&stage, &facts(16), &pool), vec![0.0, 0.5, 0.0]);
}

#[test]
fn a_priced_prefix_keeps_its_holder_through_a_skew_the_swing_would_spill() {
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
    assert_eq!(
        scores(&merged, &facts(16), &[shallow, deep, indexed]),
        vec![0.5, 1.0, 0.5]
    );
    assert_eq!(
        scores(&merged, &facts(16), &[shallow, indexed]),
        vec![0.5, 1.0]
    );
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

#[test]
fn a_sent_prefix_counts_by_its_share_of_the_whole_prompt() {
    static HASHES: [u64; 64] = [0; 64];
    // A share of the whole is taken of tokens, not whole blocks: a prompt ending inside a block is
    // larger than its blocks, and at the threshold itself a prefix does not clear it.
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
    let counted = [48, 53, 54, 63, 64].map(|tokens| counts(None, 16, 1, tokens));
    assert_eq!(counted, [true, true, false, false, false]);
    assert!(counts(None, 16, 4, 213));
    assert!(!counts(None, 16, 4, 214));
    // 72 tokens of 160 are 0.45 to the bit, and do not clear 0.45. Three blocks over 160 / 24
    // blocks would read one bit above it.
    assert!(!counts(Some(0.45), 24, 3, 160));
    assert!(counts(Some(0.45), 24, 3, 159));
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

fn built_in() -> Engine {
    PolicySpec::preset("cache_aware")
        .expect("a preset")
        .validate()
        .expect("the preset validates")
}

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

#[test]
fn behind_a_draw_a_sent_prefix_counts_by_its_share_of_the_whole_prompt() {
    let engine = built_in();
    let pool: Vec<Candidate> = (0..64)
        .map(|row| candidate(row, if row == 7 { 2 } else { 0 }, 0).0)
        .collect();
    for seed in 0..32 {
        let held = decided_past_the_sample(&engine, &pool, 53, seed);
        assert_eq!(held, 7, "53 tokens, seed {seed}");
        let missed = decided_past_the_sample(&engine, &pool, 54, seed);
        assert_ne!(missed, 7, "54 tokens, seed {seed}");
    }
}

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
    assert_eq!(said(Index, 3, 12), (3, 16, OverlapSource::Index));
    assert_eq!(said(Predictor, 9, 12), (12, 16, OverlapSource::Predictor));
    assert_eq!(said(Predictor, 9, 4), (0, 16, OverlapSource::None));
    assert_eq!(said(Merged, 3, 12), (12, 16, OverlapSource::Predictor));
    assert_eq!(said(Merged, 13, 12), (13, 16, OverlapSource::Index));
    assert_eq!(said(Merged, 12, 12), (12, 16, OverlapSource::Index));
    assert_eq!(said(Merged, 0, 0), (0, 16, OverlapSource::None));
}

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

fn in_tree(holders: &[AffinityHolder], matched: u32, of: u32) -> AffinityRows<'_> {
    AffinityRows {
        tree: Some(TreeMatch::new(matched, of)),
        ..named(holders, &[], false)
    }
}

#[test]
fn rows_a_trees_match_named_are_scored_by_the_matchs_share() {
    let stage = affinity(None);
    let pool = rows(&[candidate(0, 0, 0), candidate(1, 0, 0), candidate(2, 0, 0)]);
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
    let at = scores_named(&stage, &facts, &pool, in_tree(&holders, 3, 10));
    assert_eq!(at, alike);
    let nobody = scores_named(&stage, &facts, &pool, in_tree(&[], 31, 100));
    assert_eq!(nobody, alike);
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
    let (scores, word) = said(128, 256, 0);
    assert_eq!(scores, [1.0, 0.5, 0.5, 0.5]);
    assert_eq!(word, tree(128, 256, true));
    let (scores, word) = said(15, 40, 0);
    assert_eq!(scores, [0.0, 0.5, 0.5, 0.5]);
    assert_eq!(word, tree(15, 40, false));
    let miss = Overlap {
        of: 16,
        ..Overlap::default()
    };
    assert_eq!(said(128, 256, 1).1, miss);
    assert_eq!(said(30, 100, 0).1, miss);
}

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
    assert!(!stage.said(&facts, &rows, 0).margin_held);
    pass(&stage);
    assert!(!stage.said(&facts, &rows, 1).margin_held);
    pass(&stage);
    pass(&other);
    assert!(stage.said(&facts, &rows, 0).margin_held);
    pass(&other);
    assert!(!stage.said(&facts, &rows, 0).margin_held);
    pass(&stage);
    forget_prefix_pass();
    assert!(!stage.said(&facts, &rows, 0).margin_held);
}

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
        let mut holders = Vec::new();
        let mut column = vec![AffinityFacts::default(); n as usize];
        for row in 0..n {
            if round % 4 != 0 && next(3) == 0 {
                let blocks = 1 + next(16) as u32;
                holders.push(holder(row, blocks));
                column[row as usize].overlap_blocks = blocks;
            }
        }
        let mut order: Vec<u32> = (0..n).filter(|&row| row == 0 || next(4) != 0).collect();
        for i in (1..order.len()).rev() {
            order.swap(i, next(i as u64 + 1) as usize);
        }
        let whole = named(&holders, &[], false);
        let drawn = AffinityRows {
            mean_in_flight: Some(mean_in_flight(&RequestFacts::default(), &pool, &order)),
            ..whole
        };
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
        let mut holders = Vec::new();
        for row in 0..n {
            if round % 4 != 0 && next(3) == 0 {
                holders.push(holder(row, 1 + next(16) as u32));
            }
        }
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
    assert!(reached.iter().all(|&rounds| rounds > 300), "{reached:?}");
}

#[test]
fn proportional_scores_runner_up_holders_between_cold_and_deepest() {
    let stage = PrefixAffinity::new(
        &PrefixAffinityParams {
            proportional: Some(true),
            ..PrefixAffinityParams::default()
        },
        Gates::default(),
    );
    assert_eq!(stage.spread(), ScoreSpread::Any);
    assert!(stage.weighs_every_holder());

    let pool = [
        candidate(0, 0, 10),
        candidate(1, 0, 8),
        candidate(2, 0, 5),
        candidate(3, 0, 0),
    ];
    let scored = scores(&stage, &facts(16), &pool);
    assert_eq!(scored, vec![1.0, 0.9, 0.75, 0.5]);

    let spill_pool = [candidate(0, 20, 10), candidate(1, 2, 8), candidate(2, 2, 0)];
    let spill_scored = scores(&stage, &facts(16), &spill_pool);
    assert_eq!(spill_scored, vec![0.0, 0.9, 0.5]);

    let spill_candidates: Vec<Candidate> = spill_pool.iter().map(|(c, _)| *c).collect();
    let holders = [
        AffinityHolder {
            row: 0,
            overlap_blocks: 10,
            predicted_blocks: 0,
        },
        AffinityHolder {
            row: 1,
            overlap_blocks: 8,
            predicted_blocks: 0,
        },
    ];
    let order = [0u32, 1, 2];
    let drawn = AffinityRows {
        holders: &holders,
        mean_in_flight: Some(mean_in_flight(
            &RequestFacts::default(),
            &spill_candidates,
            &order,
        )),
        ..AffinityRows::default()
    };
    let drawn_req = RequestFacts {
        named: Some(drawn),
        ..facts(16)
    };
    let mut drawn_out = vec![0.0; 3];
    let (_, front) = stage.score_front(
        &drawn_req,
        &spill_candidates,
        &order,
        &order,
        &mut drawn_out,
    );
    assert_eq!(front, ScoreFront::Unsaid);
    assert_eq!(drawn_out, spill_scored);

    let unpriced_pool = [
        candidate(0, 32, 10),
        candidate(1, 18, 8),
        candidate(2, 0, 0),
        candidate(3, 0, 0),
        candidate(4, 0, 0),
    ];
    let unpriced_stage = PrefixAffinity::new(
        &PrefixAffinityParams {
            proportional: Some(true),
            ..PrefixAffinityParams::default()
        },
        Gates {
            rel: 1.5,
            abs: 17,
            prefix_margin_tokens: 0,
            ..Gates::default()
        },
    );
    let unpriced_scored = scores(&unpriced_stage, &facts(16), &unpriced_pool);
    assert_eq!(
        unpriced_scored[1], 0.0,
        "runner-up over unpriced gate must spill: {unpriced_scored:?}"
    );
    let priced_stage = PrefixAffinity::new(
        &PrefixAffinityParams {
            proportional: Some(true),
            ..PrefixAffinityParams::default()
        },
        Gates {
            rel: 1.5,
            abs: 17,
            prefix_margin_tokens: 8,
            ..Gates::default()
        },
    );
    let priced_scored = scores(&priced_stage, &facts(16), &unpriced_pool);
    assert_eq!(
        priced_scored[1], 0.9,
        "runner-up under its own prefix-priced margin must score 0.9: {priced_scored:?}"
    );
    assert_eq!(priced_scored[2], 0.5);
}

#[test]
fn proportional_rejects_positive_temperature_in_spec_and_keeps_full_step_if_drawn() {
    use crate::document::spec::PolicySpec;

    let yaml = |extra: &str| {
        format!(
            "
apiVersion: smg.policy/v1
profiles:
  p:
    score:
      - prefix-affinity:
          proportional: true
{extra}
    pick: best
bindings:
  - profile: p
"
        )
    };
    let rejected: PolicySpec =
        serde_yaml::from_str(&yaml("          temperature: 2.0")).expect("valid yaml");
    let err = rejected
        .validate()
        .expect_err("proportional: true with temperature > 0 must be rejected");
    assert!(
        err.to_string().contains("proportional"),
        "expected proportional validation error, got: {err}"
    );

    let zero_temp: PolicySpec =
        serde_yaml::from_str(&yaml("          temperature: 0.0")).expect("valid yaml");
    zero_temp
        .validate()
        .expect("proportional: true with temperature: 0.0 should validate");

    let decay_yaml = "
apiVersion: smg.policy/v1
profiles:
  p:
    score:
      - prefix-affinity:
          proportional: true
          decay: 1.0
    pick: best
bindings:
  - profile: p
";
    let decay_spec: PolicySpec = serde_yaml::from_str(decay_yaml).expect("valid yaml");
    decay_spec
        .validate()
        .expect("proportional: true with decay > 0 and no temperature should validate");

    // Defensive check built directly past spec validation: a tempered draw that selects 128 drops
    // the unselected deeper 256 holder to 0.5.
    let tempered = PrefixAffinity::<true>::tempered(
        &PrefixAffinityParams {
            proportional: Some(true),
            temperature: Some(2.0),
            ..PrefixAffinityParams::default()
        },
        Gates::default(),
    );
    let pool = [
        candidate(0, 0, 256),
        candidate(1, 0, 128),
        candidate(2, 0, 64),
        candidate(3, 0, 0),
    ];
    let hashes = [1u64; 256];
    let mut saw_128_draw = false;
    for seed in 0..256u64 {
        let req = RequestFacts {
            seed,
            block_hashes: &hashes,
            block_size: 16,
            prompt_tokens: 256 * 16,
            ..RequestFacts::default()
        };
        let scored = scores(&tempered, &req, &pool);
        let ones = scored.iter().filter(|&&s| s == 1.0).count();
        assert_eq!(
            ones, 1,
            "seed {seed}: exactly one depth must hold 1.0, got {scored:?}"
        );
        if scored[1] == 1.0 {
            saw_128_draw = true;
            assert_eq!(
                scored[0], 0.5,
                "unselected deeper holder must drop to 0.5 for full step: {scored:?}"
            );
            assert!(
                (scored[2] - 0.75).abs() < 1e-6,
                "shallower holder keeps published matched/best scale: {scored:?}"
            );
            assert_eq!(scored[3], 0.5);
        }
    }
    assert!(
        saw_128_draw,
        "expected at least one draw on 128-block depth"
    );
}

fn loaded(
    position: u32,
    in_flight: u32,
    overlap_blocks: u32,
    running: u32,
    queued: u32,
    waiting_uncached_tokens: u32,
) -> Held {
    let (row, held) = candidate(position, in_flight, overlap_blocks);
    (
        Candidate {
            load: Some(LoadRow {
                running,
                queued,
                queue_complete: true,
                waiting_uncached_tokens,
                live_rate: 1_000,
                ..LoadRow::default()
            }),
            ..row
        },
        held,
    )
}

#[test]
fn per_worker_kv_pressure_spills_only_over_pressured_workers() {
    let kv = KvPressureParams {
        ceiling: Some(0.82),
        spread: Some(0.25),
        ..KvPressureParams::default()
    };
    let params = PrefixAffinityParams::default();
    let gated = PrefixAffinity::new(&params, Gates::of(Some(&params), Some(&kv), Some(16)));
    let ceiling_pool = [
        reporting(0, 0, 0, 900),
        reporting(1, 0, 8, 300),
        reporting(2, 0, 0, 300),
    ];
    assert_eq!(scores(&gated, &facts(16), &ceiling_pool), [0.0, 1.0, 0.5]);

    let hot_holder_with_cool_runner = [
        reporting(0, 0, 8, 900),
        reporting(1, 0, 4, 300),
        reporting(2, 0, 0, 300),
    ];
    assert_eq!(
        scores(&gated, &facts(16), &hot_holder_with_cool_runner),
        [0.0, 1.0, 0.5]
    );

    let spread_only = KvPressureParams {
        spread: Some(0.25),
        ..KvPressureParams::default()
    };
    let by_spread = PrefixAffinity::new(
        &params,
        Gates::of(Some(&params), Some(&spread_only), Some(16)),
    );
    let spread_pool = [
        reporting(0, 0, 0, 700),
        reporting(1, 0, 8, 300),
        reporting(2, 0, 0, 300),
    ];
    assert_eq!(
        scores(&by_spread, &facts(16), &spread_pool),
        [0.0, 1.0, 0.5]
    );
}

#[test]
fn multi_gw_reported_concurrency_and_queue_work_spill_without_idle_peer_restriction() {
    let stage = affinity(None).with_backend_queue(true);
    let req = facts(16);

    let heavy_concurrency = [
        loaded(0, 0, 8, 16, 4, 1_024),
        loaded(1, 0, 0, 2, 0, 0),
        loaded(2, 0, 0, 2, 0, 0),
        loaded(3, 0, 0, 2, 0, 0),
    ];
    assert_eq!(
        scores(&stage, &req, &heavy_concurrency),
        [0.0, 0.5, 0.5, 0.5]
    );

    let non_idle_peer_and_local_in_flight =
        [loaded(0, 1, 8, 2, 2, 8_192), loaded(1, 0, 0, 2, 0, 0)];
    assert_eq!(
        scores(&stage, &req, &non_idle_peer_and_local_in_flight),
        [0.0, 0.5]
    );

    let long_hashes = [1u64; 256];
    let long_req = RequestFacts {
        block_hashes: &long_hashes,
        prompt_tokens: 256 * 16,
        seed: 7,
        ..RequestFacts::default()
    };
    let within_recompute = [loaded(0, 1, 256, 2, 1, 3_000), loaded(1, 0, 0, 2, 0, 0)];
    assert_eq!(scores(&stage, &long_req, &within_recompute), [1.0, 0.5]);

    let past_recompute = [loaded(0, 1, 256, 2, 2, 5_000), loaded(1, 0, 0, 2, 0, 0)];
    assert_eq!(scores(&stage, &long_req, &past_recompute), [0.0, 0.5]);
}

#[test]
fn balanced_multi_gw_load_preserves_prefix_affinity() {
    let stage = affinity(None).with_backend_queue(true);
    let req = facts(16);

    let balanced_running = [
        loaded(0, 10, 8, 10, 0, 0),
        loaded(1, 0, 0, 10, 0, 0),
        loaded(2, 0, 0, 10, 0, 0),
    ];
    assert_eq!(scores(&stage, &req, &balanced_running), [1.0, 0.5, 0.5]);

    let equal_queues = [loaded(0, 1, 8, 4, 2, 8_192), loaded(1, 0, 0, 4, 2, 8_192)];
    assert_eq!(scores(&stage, &req, &equal_queues), [1.0, 0.5]);

    let mild_skew = [loaded(0, 0, 8, 2, 0, 0), loaded(1, 0, 0, 0, 0, 0)];
    assert_eq!(scores(&stage, &req, &mild_skew), [1.0, 0.5]);
}

#[test]
fn drawn_tree_and_decayed_passes_apply_per_worker_kv_and_multi_gw_spill() {
    let kv = KvPressureParams {
        ceiling: Some(0.82),
        spread: Some(0.25),
        ..KvPressureParams::default()
    };
    let params = PrefixAffinityParams::default();
    let stage = PrefixAffinity::new(&params, Gates::of(Some(&params), Some(&kv), Some(16)))
        .with_backend_queue(true);
    let req = facts(16);

    // Drawn non-tree pass: rows 0..2 were drawn, row 2 (holder) joined after draw.
    let drawn_pool = [
        loaded(0, 0, 0, 2, 0, 0),
        loaded(1, 0, 0, 2, 0, 0),
        loaded(2, 0, 8, 16, 4, 8_192),
    ];
    let drawn_rows = rows(&drawn_pool);
    let holders = [holder(2, 8)];
    let drawn = AffinityRows {
        mean_in_flight: Some(0.0),
        drawn_count: 2,
        ..named(&holders, &[], false)
    };
    assert_eq!(
        scores_named(&stage, &req, &drawn_rows, drawn),
        [0.5, 0.5, 0.0]
    );

    // Tree pass: hot holder 0 spills by KV ceiling while cool holder 1 keeps affinity.
    let tree_pool = [
        reporting(0, 0, 0, 900),
        reporting(1, 0, 0, 300),
        reporting(2, 0, 0, 300),
    ];
    let tree_rows = rows(&tree_pool);
    let tree_holders = [holder(0, 0), holder(1, 0)];
    assert_eq!(
        scores_named(&stage, &req, &tree_rows, in_tree(&tree_holders, 128, 256)),
        [0.0, 1.0, 0.5]
    );

    // Decayed pass: hot worker 0 spills by KV while cool holder 1 keeps affinity.
    let decay_params = PrefixAffinityParams {
        decay: Some(1.0),
        ..PrefixAffinityParams::default()
    };
    let decayed_stage = PrefixAffinity::tempered(
        &decay_params,
        Gates::of(Some(&decay_params), Some(&kv), Some(16)),
    )
    .with_backend_queue(true);
    let decay_pool = [
        reporting(0, 0, 8, 900),
        reporting(1, 0, 4, 300),
        reporting(2, 0, 0, 300),
    ];
    assert_eq!(scores(&decayed_stage, &req, &decay_pool), [0.0, 1.0, 0.5]);
}

#[test]
fn missing_report_uses_unified_effective_concurrency_mean() {
    let stage = affinity(None).with_backend_queue(true);
    let req = facts(16);
    let missing_third = [
        loaded(0, 12, 8, 12, 0, 0),
        loaded(1, 0, 0, 12, 0, 0),
        candidate(2, 0, 0),
    ];
    let reported_zero_third = [
        loaded(0, 12, 8, 12, 0, 0),
        loaded(1, 0, 0, 12, 0, 0),
        loaded(2, 0, 0, 0, 0, 0),
    ];
    assert_eq!(scores(&stage, &req, &reported_zero_third), [1.0, 0.5, 0.5]);
    assert_eq!(scores(&stage, &req, &missing_third), [1.0, 0.5, 0.5]);

    let mut incomplete_third = missing_third;
    incomplete_third[2].0.load = Some(LoadRow {
        running: 0,
        queue_complete: false,
        ..LoadRow::default()
    });
    assert_eq!(scores(&stage, &req, &incomplete_third), [1.0, 0.5, 0.5]);
}

#[test]
fn kv_or_concurrency_blocked_peers_do_not_set_backlog_spill_floor() {
    let req = facts(16);
    let with_kv = |mut held: Held, kv: u16| -> Held {
        if let Some(load) = held.0.load.as_mut() {
            load.active_kv_permille = kv;
            load.kv_usage_permille = kv;
        }
        held
    };

    let ceiling = KvPressureParams {
        ceiling: Some(0.82),
        ..KvPressureParams::default()
    };
    let params = PrefixAffinityParams::default();
    let ceiling_stage =
        PrefixAffinity::new(&params, Gates::of(Some(&params), Some(&ceiling), Some(16)))
            .with_backend_queue(true);
    let ceiling_pool = [
        with_kv(loaded(0, 0, 8, 2, 1, 2_048), 300),
        with_kv(loaded(1, 0, 0, 2, 0, 0), 900),
        with_kv(loaded(2, 0, 0, 2, 1, 8_192), 300),
    ];
    assert_eq!(scores(&ceiling_stage, &req, &ceiling_pool), [1.0, 0.0, 0.5]);

    let spread = KvPressureParams {
        spread: Some(0.25),
        ..KvPressureParams::default()
    };
    let spread_stage =
        PrefixAffinity::new(&params, Gates::of(Some(&params), Some(&spread), Some(16)))
            .with_backend_queue(true);
    let spread_pool = [
        with_kv(loaded(0, 0, 8, 2, 2, 2_000), 400),
        with_kv(loaded(1, 0, 0, 4, 0, 0), 650),
        with_kv(loaded(2, 0, 0, 2, 2, 2_000), 350),
    ];
    assert_eq!(scores(&spread_stage, &req, &spread_pool), [1.0, 0.0, 0.5]);

    let concurrency_stage = affinity(None).with_backend_queue(true);
    let concurrency_pool = [
        loaded(0, 0, 8, 2, 2, 2_048),
        loaded(1, 0, 0, 20, 0, 0),
        loaded(2, 0, 0, 2, 2, 2_048),
    ];
    assert_eq!(
        scores(&concurrency_stage, &req, &concurrency_pool),
        [1.0, 0.0, 0.5]
    );
}

#[test]
fn priced_holder_surviving_concurrency_gate_sets_backlog_spill_floor() {
    let req = facts(16);
    let spill = SpillParams {
        prefix_margin_tokens: Some(8),
        ..SpillParams::default()
    };
    let stage = affinity(Some(spill.clone())).with_backend_queue(true);
    let two_holders = [loaded(0, 2, 8, 2, 0, 2_048), loaded(1, 20, 8, 20, 0, 0)];
    assert_eq!(scores(&stage, &req, &two_holders), [0.0, 1.0]);

    // Converse: a cold peer at 20 still exceeds the unpriced limit (18) and cannot set the floor.
    let cold_peer_over = [
        loaded(0, 2, 8, 2, 0, 2_048),
        loaded(1, 20, 0, 20, 0, 0),
        loaded(2, 2, 0, 2, 0, 2_048),
    ];
    assert_eq!(scores(&stage, &req, &cold_peer_over), [1.0, 0.0, 0.5]);

    // Converse: a holder past even its priced limit (27) cannot set the floor either.
    let priced_holder_over = [loaded(0, 2, 8, 2, 0, 2_048), loaded(1, 40, 8, 40, 0, 0)];
    assert_eq!(scores(&stage, &req, &priced_holder_over), [1.0, 0.0]);

    // Proportional runner-up surviving its own runner-up priced limit also sets the floor.
    let prop_params = PrefixAffinityParams {
        proportional: Some(true),
        spill: Some(spill.clone()),
        ..PrefixAffinityParams::default()
    };
    let prop_stage =
        PrefixAffinity::new(&prop_params, Gates::of(Some(&prop_params), None, Some(16)))
            .with_backend_queue(true);
    let prop_pool = [loaded(0, 2, 16, 2, 0, 2_048), loaded(1, 20, 8, 20, 0, 0)];
    let prop_scores = scores(&prop_stage, &req, &prop_pool);
    assert_eq!(prop_scores[0], 0.0);
    assert!(prop_scores[1] > 0.5 && prop_scores[1] < 1.0);

    // Tree and decayed passes apply the same per-holder prefix margin to floor eligibility.
    let tree_rows = rows(&two_holders);
    let tree_holders = [holder(0, 0), holder(1, 0)];
    assert_eq!(
        scores_named(&stage, &req, &tree_rows, in_tree(&tree_holders, 128, 256)),
        [0.0, 1.0]
    );

    let decay_params = PrefixAffinityParams {
        decay: Some(1.0),
        proportional: Some(true),
        spill: Some(spill),
        ..PrefixAffinityParams::default()
    };
    let decayed_stage = PrefixAffinity::tempered(
        &decay_params,
        Gates::of(Some(&decay_params), None, Some(16)),
    )
    .with_backend_queue(true);
    assert_eq!(scores(&decayed_stage, &req, &two_holders), [0.0, 1.0]);
}

#[test]
fn sampled_cache_miss_respects_joined_warming_workers_complete_report() {
    let stage = affinity(None).with_backend_queue(true);
    let req = facts(16);
    let pool = [
        candidate(0, 1, 0),
        candidate(1, 1, 0),
        loaded(2, 0, 0, 20, 0, 0),
    ];
    let pool_rows = rows(&pool);
    let drawn_miss = AffinityRows {
        mean_in_flight: Some(1.0),
        drawn_count: 2,
        ..named(&[], &[2], true)
    };
    assert_eq!(
        scores_named(&stage, &req, &pool_rows, drawn_miss),
        [0.5, 0.5, 0.0]
    );

    // Matches when a drawn peer reports its unchanged count of 1.
    let reported_drawn = [
        loaded(0, 1, 0, 1, 0, 0),
        candidate(1, 1, 0),
        loaded(2, 0, 0, 20, 0, 0),
    ];
    assert_eq!(
        scores_named(&stage, &req, &rows(&reported_drawn), drawn_miss),
        [0.5, 0.5, 0.0]
    );

    // Same for a joined holder when drawn peers are unreported.
    let holders = [holder(2, 8)];
    let drawn_holder = AffinityRows {
        mean_in_flight: Some(1.0),
        drawn_count: 2,
        ..named(&holders, &[], false)
    };
    assert_eq!(
        scores_named(&stage, &req, &pool_rows, drawn_holder),
        [0.5, 0.5, 0.0]
    );

    // Same for drawn tree miss and drawn decayed miss.
    let tree_miss = AffinityRows {
        mean_in_flight: Some(1.0),
        drawn_count: 2,
        ..in_tree(&[], 0, 256)
    };
    assert_eq!(
        scores_named(&stage, &req, &pool_rows, tree_miss),
        [0.5, 0.5, 0.0]
    );

    let decay_params = PrefixAffinityParams {
        decay: Some(1.0),
        ..PrefixAffinityParams::default()
    };
    let decayed = PrefixAffinity::tempered(
        &decay_params,
        Gates::of(Some(&decay_params), None, Some(16)),
    )
    .with_backend_queue(true);
    assert_eq!(
        scores_named(&decayed, &req, &pool_rows, drawn_miss),
        [0.5, 0.5, 0.0]
    );
}

#[test]
fn rank_reads_each_kept_load_once_before_scoring() {
    let stage = affinity(None).with_backend_queue(true);
    let pool = [
        candidate(0, 1, 8),
        candidate(1, 1, 0),
        loaded(2, 1, 0, 1, 0, 0),
    ];
    let (pool_rows, col) = (rows(&pool), column(&pool));
    let req = RequestFacts {
        affinity: &col,
        ..facts(16)
    };
    LOAD_READS.set(0);
    let mut out = [0.0; 3];
    stage.score(&req, &pool_rows, &kept(3), &mut out);
    assert_eq!(out, [1.0, 0.5, 0.5]);
    assert_eq!(
        LOAD_READS.get(),
        6,
        "one load read per row in rank count pass plus one in score_loaded"
    );
}

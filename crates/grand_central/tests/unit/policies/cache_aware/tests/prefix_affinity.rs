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
    let pool = [candidate(0, 0, 8), candidate(1, 0, 0)];
    let (rows, column) = (rows(&pool), column(&pool));
    let mut out = [0.0; 2];
    let stage = affinity(None);
    assert!(!stage.needs().loads);
    stage.score_with(
        &RequestFacts {
            affinity: &column,
            ..facts(16)
        },
        &rows,
        &kept(2),
        &mut out,
        |_| panic!("a standalone prefix-affinity stage declared no load reads"),
    );
    assert_eq!(out, [1.0, 0.5]);
}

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
        |_| None,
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
        queue_state: QueueState::COMPLETE,
        queued: 1,
        waiting_uncached_tokens: DEFAULT_MEAN_PREFILL_TOKENS + 1,
        ..LoadRow::default()
    });
    assert_eq!(scores(&stage, &facts(16), &pool), vec![1.0, 0.5, 0.0]);

    pool[1].0.load = Some(LoadRow {
        queue_state: QueueState::COMPLETE,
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

#[test]
fn reported_concurrency_and_waiting_queue_spill_loaded_holder() {
    let complete = |running, queued, waiting_uncached_tokens| {
        Some(LoadRow {
            running,
            queued,
            waiting_uncached_tokens,
            queue_state: QueueState::COMPLETE,
            ..LoadRow::default()
        })
    };
    let with_load = |pos, in_flight, blocks, load| {
        let mut h = candidate(pos, in_flight, blocks);
        h.0.load = load;
        h
    };
    let req_with = |blocks: usize, phase: Phase| {
        let hashes = vec![1u64; blocks];
        (
            hashes,
            RequestFacts {
                prompt_tokens: (blocks * 16) as u32,
                block_size: 16,
                phase,
                seed: 7,
                ..RequestFacts::default()
            },
        )
    };

    // Parity repro: running=30, queued=10 (reqs-only), abs=2, rel=1.2 spills across all passes.
    let tight = affinity(Some(SpillParams {
        abs: Some(2),
        rel: Some(1.2),
        ..SpillParams::default()
    }))
    .with_backend_queue(true);
    let pair = [
        with_load(0, 0, 8, complete(30, 10, 0)),
        with_load(1, 0, 0, complete(0, 0, 0)),
    ];
    assert_eq!(scores(&tight, &facts(16), &pair), vec![0.0, 0.5]);

    let tree_rows = rows(&pair);
    let tree_holders = [AffinityHolder {
        row: 0,
        overlap_blocks: 0,
        predicted_blocks: 0,
    }];
    let tree_facts = RequestFacts {
        named: Some(AffinityRows {
            holders: &tree_holders,
            tree: Some(TreeMatch {
                matched: 128,
                of: 256,
                counted: false,
            }),
            ..AffinityRows::default()
        }),
        ..facts(16)
    };
    let mut out = [0.0; 2];
    tight.score(&tree_facts, &tree_rows, &[0, 1], &mut out);
    assert_eq!(out, [0.0, 0.5], "rank_tree must spill on reported load");
    let mut partial_tree = tree_rows.clone();
    partial_tree[0].load = Some(LoadRow {
        running: 30,
        queued: 10,
        queue_state: QueueState::default(),
        ..LoadRow::default()
    });
    partial_tree[1].load = None;
    tight.score(&tree_facts, &partial_tree, &[0, 1], &mut out);
    assert_eq!(
        out,
        [1.0, 0.5],
        "undrawn rank_tree with incomplete reports keeps holder"
    );

    let decayed = PrefixAffinity::<true>::tempered(
        &PrefixAffinityParams {
            decay: Some(0.5),
            spill: Some(SpillParams {
                abs: Some(2),
                rel: Some(1.2),
                ..SpillParams::default()
            }),
            ..PrefixAffinityParams::default()
        },
        Gates::of(
            Some(&PrefixAffinityParams {
                spill: Some(SpillParams {
                    abs: Some(2),
                    rel: Some(1.2),
                    ..SpillParams::default()
                }),
                ..PrefixAffinityParams::default()
            }),
            None,
            Some(16),
        ),
    )
    .with_backend_queue(true);
    assert_eq!(
        scores(&decayed, &facts(16), &pair),
        vec![0.0, 0.5],
        "rank_decayed must spill on reported load"
    );

    // Multi-replica reported concurrency with no waiting queue spills despite local=1.
    let stock = affinity(None).with_backend_queue(true);
    let mut twelve: Vec<Held> = (0..12)
        .map(|i| with_load(i, 0, 0, complete(0, 0, 0)))
        .collect();
    twelve[0] = with_load(0, 1, 16, complete(5, 0, 0));
    twelve[1] = with_load(1, 0, 0, complete(1, 0, 0));
    twelve[2] = with_load(2, 0, 0, complete(1, 0, 0));
    assert_eq!(scores(&stock, &facts(16), &twelve)[0], 0.0);

    // Reqs-only waiting floor: holds at 1 waiting req (1024), spills at 2 (2048).
    let reqs_only = |waiting| {
        [
            with_load(0, 0, 16, complete(1, waiting, 0)),
            with_load(1, 0, 0, complete(0, 0, 0)),
            with_load(2, 0, 0, complete(0, 0, 0)),
            with_load(3, 0, 0, complete(0, 0, 0)),
        ]
    };
    assert_eq!(scores(&stock, &facts(32), &reqs_only(1))[0], 1.0);
    assert_eq!(scores(&stock, &facts(32), &reqs_only(2))[0], 0.0);

    // Saturation with local > 0 and running peers (no idle peer): queued holder spills.
    let saturated = [
        with_load(0, 14, 16, complete(12, 2, 6_000)),
        with_load(1, 12, 0, complete(12, 0, 0)),
        with_load(2, 12, 0, complete(12, 0, 0)),
        with_load(3, 12, 0, complete(12, 0, 0)),
    ];
    assert_eq!(
        scores(&stock, &facts(32), &saturated)[0],
        0.0,
        "queued holder must spill with local > 0 and running peers"
    );

    // Fleet-wide queueing: divergent queue spills, uniform queue keeps affinity.
    let divergent = [
        with_load(0, 16, 16, complete(16, 20, 20_000)),
        with_load(1, 16, 0, complete(16, 5, 5_000)),
        with_load(2, 16, 0, complete(16, 5, 5_000)),
        with_load(3, 16, 0, complete(16, 5, 5_000)),
    ];
    assert_eq!(scores(&stock, &facts(32), &divergent)[0], 0.0);
    let uniform = [
        with_load(0, 16, 16, complete(16, 5, 20_000)),
        with_load(1, 16, 0, complete(16, 5, 20_000)),
        with_load(2, 16, 0, complete(16, 5, 20_000)),
        with_load(3, 16, 0, complete(16, 5, 20_000)),
    ];
    assert_eq!(scores(&stock, &facts(32), &uniform)[0], 1.0);

    // Deep 24K prefix resists 5K waiting burst, spills at 32K.
    let (h24k, mut f24k) = req_with(1_600, Phase::Prefill);
    f24k.block_hashes = &h24k;
    let mut agentic: Vec<Held> = (0..12)
        .map(|i| with_load(i, 0, 0, complete(0, 0, 0)))
        .collect();
    agentic[0] = with_load(0, 0, 1_536, complete(1, 5, 5_120));
    assert_eq!(scores(&stock, &f24k, &agentic)[0], 1.0);
    agentic[0] = with_load(0, 0, 1_536, complete(1, 3, 32_768));
    assert_eq!(scores(&stock, &f24k, &agentic)[0], 0.0);

    // Discounted waiting reqs must not inflate reported mean for overloaded running holder.
    let (h16k, mut f16k) = req_with(1_056, Phase::Prefill);
    f16k.block_hashes = &h16k;
    agentic[0] = with_load(0, 0, 1_024, complete(5, 7, 3_584));
    assert_eq!(scores(&stock, &f16k, &agentic)[0], 0.0);

    // Decode spills on backend queue regardless of deep cached prefix.
    let (h64k, mut f_dec) = req_with(4_096, Phase::Decode);
    f_dec.block_hashes = &h64k;
    let decode_pair = [
        with_load(0, 0, 4_096, complete(4, 2, 0)),
        with_load(1, 0, 0, complete(4, 0, 0)),
    ];
    assert_eq!(scores(&stock, &f_dec, &decode_pair), vec![0.0, 0.5]);

    // Peer hiding 4 in-transit local requests (4096 tok) blocks spill of 2048-tok holder.
    let in_transit = [
        with_load(0, 0, 32, complete(1, 1, 2_048)),
        with_load(1, 4, 0, complete(0, 0, 0)),
    ];
    assert_eq!(scores(&stock, &facts(32), &in_transit)[0], 1.0);

    // Deep-prefix waiting protection keeps holder at price=0, so margin_held stays false;
    // reported concurrency held only by prefix_margin_tokens sets margin_held true.
    let priced_stage = affinity(Some(SpillParams {
        prefix_margin_tokens: Some(4_096),
        ..SpillParams::default()
    }))
    .with_backend_queue(true);
    agentic[0] = with_load(0, 0, 1_536, complete(1, 5, 5_120));
    let col_ag = column(&agentic);
    let rows_ag = rows(&agentic);
    let f24k_col = RequestFacts {
        affinity: &col_ag,
        ..f24k
    };
    let mut out_ag = vec![0.0; rows_ag.len()];
    priced_stage.score(&f24k_col, &rows_ag, &kept(12), &mut out_ag);
    assert_eq!(out_ag[0], 1.0);
    assert!(
        !priced_stage.said(&f24k_col, &rows_ag, 0).margin_held,
        "deep-prefix waiting protection must not count as margin_held"
    );
    agentic[0] = with_load(0, 0, 1_536, complete(6, 0, 0));
    let rows_ag2 = rows(&agentic);
    priced_stage.score(&f24k_col, &rows_ag2, &kept(12), &mut out_ag);
    assert_eq!(out_ag[0], 1.0);
    assert!(
        priced_stage.said(&f24k_col, &rows_ag2, 0).margin_held,
        "reported concurrency kept only by prefix_margin_tokens must set margin_held"
    );
}

#[test]
fn sampled_cache_aware_spills_loaded_holder_and_keeps_unsampled_mean() {
    use crate::engine::Role;

    let complete = |running, queued, waiting_uncached_tokens| {
        Some(LoadRow {
            running,
            queued,
            waiting_uncached_tokens,
            queue_state: QueueState::COMPLETE,
            ..LoadRow::default()
        })
    };
    let engine = PolicySpec::preset("cache_aware")
        .expect("cache_aware preset")
        .validate()
        .expect("cache_aware validates");
    let mut scratch = Scratch::new();

    // 40-worker sampled pool: holder 0 has running=30, queued=10 (reqs-only); must spill.
    let mut cands: Vec<Candidate> = (0..40)
        .map(|i| {
            let mut c = Candidate::ready(i, WorkerId(u64::from(i) + 1), Role::Prefill);
            c.load = complete(0, 0, 0);
            c
        })
        .collect();
    cands[0].load = complete(30, 10, 0);
    let holders = [AffinityHolder {
        row: 0,
        overlap_blocks: 32,
        predicted_blocks: 0,
    }];
    let hashes = [1u64; 32];
    for seed in 0..8u64 {
        let req = RequestFacts {
            model: "m",
            phase: Phase::Prefill,
            block_hashes: &hashes,
            prompt_tokens: 512,
            block_size: 16,
            seed,
            named: Some(AffinityRows {
                holders: &holders,
                ..AffinityRows::default()
            }),
            ..RequestFacts::default()
        };
        let picked = engine
            .decide(
                &req,
                &PoolFacts {
                    pool_size: 40,
                    generation: 1,
                    reported: true,
                    ..PoolFacts::default()
                },
                &cands,
                &Constraints::default(),
                &mut scratch,
            )
            .pick()
            .expect("a pick")
            .targets
            .first()
            .expect("a target")
            .position;
        assert_ne!(picked, 0, "seed {seed}: sampled pool must spill holder 0");
    }

    // Unsampled holder with discounted waiting reqs must not lower peers' sampled mean.
    for c in &mut cands {
        c.load = complete(6, 0, 0);
    }
    cands[39].load = complete(6, 96, 12_288);
    let mut draw = Draw::new(3);
    let mut sampled = Vec::with_capacity(16);
    while sampled.len() < 16 {
        let row = draw.below(40) as u32;
        if !sampled.contains(&row) {
            sampled.push(row);
        }
    }
    assert!(
        !sampled.contains(&39),
        "seed 3 precondition: holder 39 must lie outside the 16-row draw ({sampled:?})"
    );
    let deep_holder = [AffinityHolder {
        row: 39,
        overlap_blocks: 1_024,
        predicted_blocks: 0,
    }];
    let deep_hashes = vec![1u64; 1_024];
    let req = RequestFacts {
        model: "m",
        phase: Phase::Prefill,
        block_hashes: &deep_hashes,
        prompt_tokens: 16_384,
        block_size: 16,
        seed: 3,
        named: Some(AffinityRows {
            holders: &deep_holder,
            ..AffinityRows::default()
        }),
        ..RequestFacts::default()
    };
    let picked = engine
        .decide(
            &req,
            &PoolFacts {
                pool_size: 40,
                generation: 1,
                reported: true,
                ..PoolFacts::default()
            },
            &cands,
            &Constraints::default(),
            &mut scratch,
        )
        .pick()
        .expect("a pick")
        .targets
        .first()
        .expect("a target")
        .position;
    assert_eq!(
        picked, 39,
        "unsampled deep holder with 6 running must keep affinity when peers average 6"
    );
}

#[test]
fn missing_peer_report_does_not_flip_local_pressure_veto() {
    let complete = |running| {
        Some(LoadRow {
            running,
            queue_state: QueueState::COMPLETE,
            ..LoadRow::default()
        })
    };
    let with_load = |pos, in_flight, blocks, load| {
        let mut h = candidate(pos, in_flight, blocks);
        h.0.load = load;
        h
    };
    let stock = affinity(None).with_backend_queue(true);
    let all_reported = [
        with_load(0, 8, 16, complete(8)),
        with_load(1, 0, 0, complete(8)),
        with_load(2, 0, 0, complete(8)),
    ];
    let missing_peer = [
        with_load(0, 8, 16, complete(8)),
        with_load(1, 0, 0, complete(8)),
        with_load(2, 0, 0, None),
    ];
    let a = scores(&stock, &facts(32), &all_reported);
    let b = scores(&stock, &facts(32), &missing_peer);
    assert_eq!(a, b, "dropping a peer report must not add a local veto");
    assert_eq!(a, vec![0.0, 0.5, 0.5]);
}

#[test]
fn waiting_discount_subtracts_integer_sum_before_dividing() {
    let complete = |running, queued| {
        Some(LoadRow {
            running,
            queued,
            queue_state: QueueState::COMPLETE,
            ..LoadRow::default()
        })
    };
    let with_load = |pos, blocks, load| {
        let mut h = candidate(pos, 0, blocks);
        h.0.load = load;
        h
    };
    let hashes = vec![1u64; 1_024];
    let f16k = RequestFacts {
        block_hashes: &hashes,
        prompt_tokens: 16_384,
        block_size: 16,
        phase: Phase::Prefill,
        ..RequestFacts::default()
    };
    let pool = [
        with_load(0, 1_024, complete(8, 13)),
        with_load(1, 0, complete(2, 0)),
        with_load(2, 0, complete(2, 0)),
    ];
    let stock = affinity(None).with_backend_queue(true);
    assert_eq!(
        scores(&stock, &f16k, &pool),
        vec![1.0, 0.5, 0.5],
        "exact discounted mean 12/3=4.0 must keep holder at boundary 8"
    );
}

#[test]
fn post_sample_dispatches_count_in_spill_and_backlog() {
    use std::num::NonZeroU32;

    use crate::{
        engine::{Role, Target},
        tracking::{Lease, Side},
    };

    let complete = |running, queued, waiting_uncached_tokens| {
        Some(LoadRow {
            running,
            queued,
            waiting_uncached_tokens,
            queue_state: QueueState::COMPLETE,
            ..LoadRow::default()
        })
    };
    let baseline = |n: u32| NonZeroU32::new(n + 1);
    let engine = PolicySpec::preset("cache_aware")
        .expect("cache_aware preset")
        .validate()
        .expect("cache_aware validates");
    let mut scratch = Scratch::new();

    let mut cands: Vec<Candidate> = (0..12)
        .map(|i| {
            let mut c = Candidate::ready(i, WorkerId(u64::from(i) + 1), Role::Single);
            c.in_flight = 10;
            c.load = complete(10, 0, 0);
            c.load_local_at_sample = baseline(10);
            c
        })
        .collect();
    cands[0].in_flight = 8;
    cands[0].load_local_at_sample = baseline(0);
    let holders = [AffinityHolder {
        row: 0,
        overlap_blocks: 32,
        predicted_blocks: 0,
    }];
    let hashes = [1u64; 32];
    let decide = |cands: &[Candidate], engine: &Engine, scratch: &mut Scratch| {
        let req = RequestFacts {
            model: "m",
            phase: Phase::Single,
            block_hashes: &hashes,
            prompt_tokens: 512,
            block_size: 16,
            now_micros: 3_000,
            named: Some(AffinityRows {
                holders: &holders,
                ..AffinityRows::default()
            }),
            ..RequestFacts::default()
        };
        engine
            .decide(
                &req,
                &PoolFacts {
                    pool_size: cands.len() as u32,
                    generation: 1,
                    reported: true,
                    ..PoolFacts::default()
                },
                cands,
                &Constraints::default(),
                scratch,
            )
            .pick()
            .expect("a pick")
            .targets
            .first()
            .expect("a target")
            .position
    };
    assert_ne!(
        decide(&cands, &engine, &mut scratch),
        0,
        "local growth since sample must raise holder count from 10 to 18 and spill"
    );

    cands[0].load_local_at_sample = baseline(8);
    let target0 = Target {
        id: cands[0].id,
        position: 0,
        dp_rank: 0,
        pair: None,
    };
    for _ in 0..8 {
        let lease = Lease {
            issued_micros: 2_000,
            tokens: 512,
            ..Lease::default()
        };
        engine.dispatched_held(&lease, &target0, Side::Single, 0, || true, || 0);
    }
    assert_eq!(
        decide(&cands, &engine, &mut scratch),
        0,
        "reconciled baseline matching local in-flight must not double-count or drift on live credits"
    );

    let mut pair = [
        Candidate::ready(0, WorkerId(1), Role::Single),
        Candidate::ready(1, WorkerId(2), Role::Single),
    ];
    pair[0].load = complete(1, 1, 2_048);
    pair[0].load_local_at_sample = baseline(0);
    pair[1].in_flight = 4;
    pair[1].load = complete(10, 0, 0);
    pair[1].load_local_at_sample = baseline(0);
    assert_eq!(
        decide(&pair, &engine, &mut scratch),
        0,
        "peer local growth since sample must raise min_backlog and keep holder"
    );
}

#[test]
fn sampled_margin_held_matches_drawn_holder_discount() {
    use crate::engine::Role;

    let complete = |running, queued, waiting_uncached_tokens| {
        Some(LoadRow {
            running,
            queued,
            waiting_uncached_tokens,
            queue_state: QueueState::COMPLETE,
            ..LoadRow::default()
        })
    };
    let spec: PolicySpec = serde_yaml::from_str(
        r"
apiVersion: smg.policy/v1
profiles:
  cache_aware:
    filter: [healthy, not-overloaded, not-tried]
    score:
      - warmup-slice: { weight: 8 }
      - prefix-affinity: { weight: 4, spill: { prefix_margin_tokens: 2048 } }
      - kv-pressure
      - least-load: { weight: 1 }
    pick: { best: { sample: 16 } }
bindings:
  - match: { model: '*' }
    profile: cache_aware
",
    )
    .expect("valid yaml");
    let engine = spec.validate().expect("spec validates");
    let mut scratch = Scratch::new();

    let mut cands: Vec<Candidate> = (0..40)
        .map(|i| {
            let mut c = Candidate::ready(i, WorkerId(u64::from(i) + 1), Role::Prefill);
            c.load = complete(4, 0, 0);
            c
        })
        .collect();
    cands[39].load = complete(10, 64, 12_288);
    let holders = [AffinityHolder {
        row: 39,
        overlap_blocks: 1_024,
        predicted_blocks: 0,
    }];
    let hashes = vec![1u64; 1_024];
    let req = RequestFacts {
        model: "m",
        phase: Phase::Prefill,
        block_hashes: &hashes,
        prompt_tokens: 16_384,
        block_size: 16,
        seed: 1,
        named: Some(AffinityRows {
            holders: &holders,
            ..AffinityRows::default()
        }),
        ..RequestFacts::default()
    };
    let decision = engine.decide(
        &req,
        &PoolFacts {
            pool_size: 40,
            generation: 1,
            reported: true,
            ..PoolFacts::default()
        },
        &cands,
        &Constraints::default(),
        &mut scratch,
    );
    let pick = decision.pick().expect("a pick");
    assert_eq!(pick.targets.first().expect("a target").position, 39);
    let prefix_scorer = engine
        .profiles()
        .iter()
        .flat_map(|p| &p.scorers)
        .find(|w| w.scorer.name() == "prefix-affinity")
        .expect("prefix-affinity scorer");
    assert!(
        prefix_scorer.scorer.said(&req, &cands, 39).margin_held,
        "drawn holder kept only by prefix_margin_tokens must report margin_held=true"
    );
}

#[test]
fn backend_queue_spill_uses_profile_mean_prefill_tokens() {
    use crate::engine::Role;

    let complete = |running, queued| {
        Some(LoadRow {
            running,
            queued,
            queue_state: QueueState::COMPLETE,
            ..LoadRow::default()
        })
    };
    let spec: PolicySpec = serde_yaml::from_str(
        r"
apiVersion: smg.policy/v1
profiles:
  cache_aware:
    filter: [healthy, not-overloaded, not-tried]
    score:
      - warmup-slice: { weight: 8 }
      - prefix-affinity: { weight: 4 }
      - kv-pressure
      - least-load: { weight: 1, mean_prefill_tokens: 4096 }
    pick: best
bindings:
  - match: { model: '*' }
    profile: cache_aware
",
    )
    .expect("valid yaml");
    let engine = spec.validate().expect("spec validates");
    let mut scratch = Scratch::new();
    let mut cands = [
        Candidate::ready(0, WorkerId(1), Role::Prefill),
        Candidate::ready(1, WorkerId(2), Role::Prefill),
    ];
    cands[0].load = complete(1, 2);
    cands[1].load = complete(0, 0);
    let holders = [AffinityHolder {
        row: 0,
        overlap_blocks: 128,
        predicted_blocks: 0,
    }];
    let hashes = vec![1u64; 128];
    let req = RequestFacts {
        model: "m",
        phase: Phase::Prefill,
        block_hashes: &hashes,
        prompt_tokens: 2_048,
        block_size: 16,
        named: Some(AffinityRows {
            holders: &holders,
            ..AffinityRows::default()
        }),
        ..RequestFacts::default()
    };
    let picked = engine
        .decide(
            &req,
            &PoolFacts {
                pool_size: 2,
                generation: 1,
                reported: true,
                ..PoolFacts::default()
            },
            &cands,
            &Constraints::default(),
            &mut scratch,
        )
        .pick()
        .expect("a pick")
        .targets
        .first()
        .expect("a target")
        .position;
    assert_eq!(
        picked, 1,
        "2 reqs-only waits at mean_prefill_tokens=4096 (8192) must spill over 4096 floor"
    );
}

#[test]
fn large_mean_prefill_tokens_queue_estimate_does_not_saturate_u32() {
    use crate::engine::Role;

    let complete = |queued| {
        Some(LoadRow {
            running: 1,
            queued,
            queue_state: QueueState::COMPLETE,
            ..LoadRow::default()
        })
    };
    let spec: PolicySpec = serde_yaml::from_str(
        r"
apiVersion: smg.policy/v1
profiles:
  cache_aware:
    filter: [healthy, not-overloaded, not-tried]
    score:
      - warmup-slice: { weight: 8 }
      - prefix-affinity: { weight: 4 }
      - kv-pressure
      - least-load: { weight: 1, mean_prefill_tokens: 1048576 }
    pick: best
bindings:
  - match: { model: '*' }
    profile: cache_aware
",
    )
    .expect("valid yaml");
    let engine = spec.validate().expect("spec validates");
    let mut scratch = Scratch::new();
    let mut cands = [
        Candidate::ready(0, WorkerId(1), Role::Prefill),
        Candidate::ready(1, WorkerId(2), Role::Prefill),
    ];
    cands[0].load = complete(4_098);
    cands[1].load = complete(4_096);
    let holders = [AffinityHolder {
        row: 0,
        overlap_blocks: 16,
        predicted_blocks: 0,
    }];
    let hashes = [1u64; 16];
    let req = RequestFacts {
        model: "m",
        phase: Phase::Prefill,
        block_hashes: &hashes,
        prompt_tokens: 256,
        block_size: 16,
        named: Some(AffinityRows {
            holders: &holders,
            ..AffinityRows::default()
        }),
        ..RequestFacts::default()
    };
    let picked = engine
        .decide(
            &req,
            &PoolFacts {
                pool_size: 2,
                generation: 1,
                reported: true,
                ..PoolFacts::default()
            },
            &cands,
            &Constraints::default(),
            &mut scratch,
        )
        .pick()
        .expect("a pick")
        .targets
        .first()
        .expect("a target")
        .position;
    assert_eq!(
        picked, 1,
        "2,097,152-token queue lead at mean_prefill_tokens=1,048,576 must not saturate u32"
    );
}

#[test]
fn reported_spill_reads_each_row_at_most_twice_without_extra_base_scan() {
    use std::cell::Cell;

    use crate::stages::scorers::ReadsLoad;

    let complete = |running| {
        Some(LoadRow {
            running,
            queue_state: QueueState::COMPLETE,
            ..LoadRow::default()
        })
    };
    let with_load = |pos, blocks, load| {
        let mut h = candidate(pos, 0, blocks);
        h.0.load = load;
        h
    };
    let pool = [
        with_load(0, 16, complete(10)),
        with_load(1, 0, complete(0)),
        with_load(2, 0, complete(0)),
        with_load(3, 0, complete(0)),
    ];
    let rows_v = rows(&pool);
    let col = column(&pool);
    let req = RequestFacts {
        affinity: &col,
        ..facts(32)
    };
    let kept = [0u32, 1, 2, 3];
    let stage = affinity(None).with_backend_queue(true);
    let reads = Cell::new(0usize);
    let mut out = [0.0f32; 4];
    stage.score_with(&req, &rows_v, &kept, &mut out, |c| {
        reads.set(reads.get() + 1);
        c.load.as_ref()
    });
    assert_eq!(out, [0.0, 0.5, 0.5, 0.5]);
    assert!(
        reads.get() <= kept.len() * 2,
        "expected at most {} load reads without extra base scan, got {}",
        kept.len() * 2,
        reads.get()
    );
}

#[cfg(feature = "in-process")]
#[tokio::test]
async fn dp_rank_oldest_timestamp_does_not_double_count_local_requests() {
    use std::{
        sync::Arc,
        time::{Duration, Instant},
    };

    use smg_worker::{
        common_proto::EngineLoad,
        identity::basic::Worker,
        load::monitor::WorkerMonitor,
        test_support::{BasicWorkerBuilder, LoadReaders, WorkerRegistry},
        worker::{ConnectionMode, RuntimeType, WorkerStatus},
    };

    use crate::{
        document::AppliedSpec,
        engine::{
            records::{Live, PoolRecords},
            DecisionClock, Target,
        },
        tracking::{Lease, Side},
    };

    let registry = Arc::new(WorkerRegistry::new());
    let workers: Vec<Arc<dyn Worker>> = (0..12)
        .map(|i| {
            let w: Arc<dyn Worker> = Arc::new(
                BasicWorkerBuilder::new(format!("grpc://dp-spill-{i}.invalid:50051"))
                    .connection_mode(ConnectionMode::Grpc)
                    .runtime_type(RuntimeType::Sglang)
                    .build(),
            );
            w.set_status(WorkerStatus::Ready);
            registry.register(Arc::clone(&w)).expect("register worker");
            w
        })
        .collect();
    let monitor = Arc::new(WorkerMonitor::new(
        Arc::clone(&registry),
        Arc::new(LoadReaders::Aware),
        1,
        false,
        false,
    ));
    let clock = DecisionClock::new();
    let spec = PolicySpec::preset("cache_aware").expect("cache_aware preset");
    let applied = AppliedSpec::validate(&spec).expect("valid preset");
    let engine = applied.engine();
    let pool_records = PoolRecords::new(&workers, &applied, &clock);

    let margin = Duration::from_millis(20);
    for w in &workers {
        w.enable_load_timeline();
    }
    for w in &workers[1..] {
        for _ in 0..10 {
            w.increment_load();
        }
    }
    let t0 = Instant::now();
    let idle = EngineLoad {
        dp_rank_count: Some(2),
        ..Default::default()
    };
    monitor.apply_pushed_load(&workers[0], 0, &idle, t0 + margin);
    monitor.flush_pushed_for_test();

    std::thread::sleep(Duration::from_millis(5));
    let t1 = Instant::now();
    for _ in 0..8 {
        workers[0].increment_load();
    }
    let mut rows = Vec::new();
    let live0 = Live::at(engine, &clock, t1, None, None);
    let (base_rows, _) = pool_records.write(&workers, &live0, &mut rows);
    let target0 = Target {
        id: base_rows[0].id,
        position: 0,
        dp_rank: 0,
        pair: None,
    };
    for _ in 0..8 {
        let lease = Lease {
            issued_micros: clock.micros(t1),
            tokens: 512,
            ..Lease::default()
        };
        engine.dispatched_held(&lease, &target0, Side::Single, 0, || true, || 0);
    }

    std::thread::sleep(Duration::from_millis(5));
    let t2 = Instant::now();
    let busy_holder = EngineLoad {
        running_requests: 10,
        dp_rank_count: Some(2),
        ..Default::default()
    };
    let peer_half = EngineLoad {
        running_requests: 5,
        dp_rank_count: Some(2),
        ..Default::default()
    };
    monitor.apply_pushed_load(&workers[0], 1, &busy_holder, t2 + margin);
    for w in &workers[1..] {
        monitor.apply_pushed_load(w, 0, &peer_half, t2 + margin);
        monitor.apply_pushed_load(w, 1, &peer_half, t2 + margin);
    }
    monitor.flush_pushed_for_test();

    let snap = monitor.subscribe().borrow().clone();
    let now = Instant::now();
    let live = Live::at(engine, &clock, now, Some(&snap), None);
    let (cands, pool_facts) = pool_records.write(&workers, &live, &mut rows);
    assert!(
        cands[0].load_sampled_at_micros < clock.micros(t1),
        "aggregate timestamp must be dated at oldest idle rank t0 < t1"
    );
    assert_eq!(
        cands[0].load_local_at_sample,
        std::num::NonZeroU32::new(9),
        "reconciled local_at_sample at busy rank t2 must be 8"
    );
    let holders = [AffinityHolder {
        row: 0,
        overlap_blocks: 32,
        predicted_blocks: 0,
    }];
    let hashes = [1u64; 32];
    let mut scratch = Scratch::new();
    let req = RequestFacts {
        model: "m",
        phase: Phase::Single,
        block_hashes: &hashes,
        prompt_tokens: 512,
        block_size: 16,
        now_micros: clock.micros(now),
        named: Some(AffinityRows {
            holders: &holders,
            ..AffinityRows::default()
        }),
        ..RequestFacts::default()
    };
    let picked = engine
        .decide(
            &req,
            &pool_facts,
            cands,
            &Constraints::default(),
            &mut scratch,
        )
        .pick()
        .expect("a pick")
        .targets
        .first()
        .expect("a target")
        .position;
    assert_eq!(
        picked, 0,
        "requests already included in busy DP rank at t2 must not double-count behind idle rank at t0"
    );

    for _ in 0..8 {
        workers[0].increment_load();
    }
    let live_after = Live::at(engine, &clock, Instant::now(), Some(&snap), None);
    let (cands_after, pool_after) = pool_records.write(&workers, &live_after, &mut rows);
    let picked_after = engine
        .decide(
            &req,
            &pool_after,
            cands_after,
            &Constraints::default(),
            &mut scratch,
        )
        .pick()
        .expect("a pick")
        .targets
        .first()
        .expect("a target")
        .position;
    assert_ne!(
        picked_after, 0,
        "eight new local requests arriving after t2 must raise effective load to 18 and spill"
    );
}

#[cfg(feature = "in-process")]
#[tokio::test]
async fn intra_window_dp_rank_movement_preserves_conservative_baseline_and_spills() {
    use std::{
        num::NonZeroU32,
        sync::Arc,
        time::{Duration, Instant},
    };

    use smg_worker::{
        common_proto::EngineLoad,
        identity::basic::Worker,
        load::monitor::WorkerMonitor,
        test_support::{BasicWorkerBuilder, LoadReaders, WorkerRegistry},
        worker::{ConnectionMode, RuntimeType, WorkerStatus},
    };

    use crate::{
        document::AppliedSpec,
        engine::{
            records::{Live, PoolRecords},
            DecisionClock,
        },
    };

    let registry = Arc::new(WorkerRegistry::new());
    let workers: Vec<Arc<dyn Worker>> = (0..12)
        .map(|i| {
            let w: Arc<dyn Worker> = Arc::new(
                BasicWorkerBuilder::new(format!("grpc://dp-window-{i}.invalid:50051"))
                    .connection_mode(ConnectionMode::Grpc)
                    .runtime_type(RuntimeType::Sglang)
                    .build(),
            );
            w.set_status(WorkerStatus::Ready);
            registry.register(Arc::clone(&w)).expect("register worker");
            w
        })
        .collect();
    let monitor = Arc::new(WorkerMonitor::new(
        Arc::clone(&registry),
        Arc::new(LoadReaders::Aware),
        1,
        false,
        false,
    ));
    let clock = DecisionClock::new();
    let spec = PolicySpec::preset("cache_aware").expect("cache_aware preset");
    let applied = AppliedSpec::validate(&spec).expect("valid preset");
    let engine = applied.engine();
    let pool_records = PoolRecords::new(&workers, &applied, &clock);

    let margin = Duration::from_millis(20);
    for w in &workers {
        w.enable_load_timeline();
    }
    for w in &workers[1..] {
        for _ in 0..10 {
            w.increment_load();
        }
    }
    let half = EngineLoad {
        running_requests: 5,
        dp_rank_count: Some(2),
        ..Default::default()
    };
    let t0 = Instant::now();
    monitor.apply_pushed_load(&workers[0], 0, &half, t0 + margin);
    monitor.flush_pushed_for_test();

    std::thread::sleep(Duration::from_millis(5));
    workers[0].increment_load();
    std::thread::sleep(Duration::from_millis(5));
    let t1 = Instant::now();
    monitor.apply_pushed_load(&workers[0], 1, &half, t1 + margin);
    for w in &workers[1..] {
        monitor.apply_pushed_load(w, 0, &half, t1 + margin);
        monitor.apply_pushed_load(w, 1, &half, t1 + margin);
    }
    monitor.flush_pushed_for_test();

    for _ in 0..8 {
        workers[0].increment_load();
    }
    let snap = monitor.subscribe().borrow().clone();
    let now = Instant::now();
    let live = Live::at(engine, &clock, now, Some(&snap), None);
    let mut rows = Vec::new();
    let (cands, pool_facts) = pool_records.write(&workers, &live, &mut rows);
    assert_eq!(
        cands[0].load_local_at_sample,
        NonZeroU32::new(2),
        "0->1 intra-window movement must keep conservative baseline 1"
    );
    let holders = [AffinityHolder {
        row: 0,
        overlap_blocks: 32,
        predicted_blocks: 0,
    }];
    let hashes = [1u64; 32];
    let mut scratch = Scratch::new();
    let req = RequestFacts {
        model: "m",
        phase: Phase::Single,
        block_hashes: &hashes,
        prompt_tokens: 512,
        block_size: 16,
        now_micros: clock.micros(now),
        named: Some(AffinityRows {
            holders: &holders,
            ..AffinityRows::default()
        }),
        ..RequestFacts::default()
    };
    let picked = engine
        .decide(
            &req,
            &pool_facts,
            cands,
            &Constraints::default(),
            &mut scratch,
        )
        .pick()
        .expect("a pick")
        .targets
        .first()
        .expect("a target")
        .position;
    assert_ne!(
        picked, 0,
        "eight arrivals after 0->1 busy-rank window must raise effective count to 18 and spill"
    );
}

#[cfg(feature = "in-process")]
#[test]
fn measured_queue_tokens_past_u32_max_match_equal_depth_estimate() {
    use std::time::Instant;

    use smg_worker::worker::{SchedulerLoadSnapshot, WorkerLoadResponse};

    use crate::{
        engine::{Role, SignalSource},
        load::load_report::load_row,
    };

    let spec: PolicySpec = serde_yaml::from_str(
        r"
apiVersion: smg.policy/v1
profiles:
  cache_aware:
    filter: [healthy, not-overloaded, not-tried]
    score:
      - warmup-slice: { weight: 8 }
      - prefix-affinity: { weight: 4 }
      - kv-pressure
      - least-load: { weight: 1, mean_prefill_tokens: 1048576 }
    pick: best
bindings:
  - match: { model: '*' }
    profile: cache_aware
",
    )
    .expect("valid yaml");
    let engine = spec.validate().expect("spec validates");
    let make_report = |measured: bool| WorkerLoadResponse {
        loads: (0..4)
            .map(|dp_rank| SchedulerLoadSnapshot {
                dp_rank,
                num_running_reqs: 1,
                num_waiting_reqs: 1_025,
                num_waiting_uncached_tokens: if measured { 1_025 * 1_048_576 } else { 0 },
                ..Default::default()
            })
            .collect(),
        dp_rank_count: 4,
        ..Default::default()
    };
    let now = Instant::now();
    let depth_only = load_row(
        &make_report(false),
        Role::Prefill,
        now,
        now,
        SignalSource::Poll,
    );
    let measured = load_row(
        &make_report(true),
        Role::Prefill,
        now,
        now,
        SignalSource::Poll,
    );
    assert_eq!(
        measured.complete_queue_tokens(1_048_576),
        depth_only.complete_queue_tokens(1_048_576),
        "measured 4-rank queue past u32::MAX must equal identical depth-only estimate"
    );

    let mut cands = [
        Candidate::ready(0, WorkerId(1), Role::Prefill),
        Candidate::ready(1, WorkerId(2), Role::Prefill),
    ];
    cands[0].load = Some(depth_only);
    cands[1].load = Some(measured);
    let holders = [AffinityHolder {
        row: 0,
        overlap_blocks: 16,
        predicted_blocks: 0,
    }];
    let hashes = [1u64; 16];
    let mut scratch = Scratch::new();
    let req = RequestFacts {
        model: "m",
        phase: Phase::Prefill,
        block_hashes: &hashes,
        prompt_tokens: 256,
        block_size: 16,
        named: Some(AffinityRows {
            holders: &holders,
            ..AffinityRows::default()
        }),
        ..RequestFacts::default()
    };
    let picked = engine
        .decide(
            &req,
            &PoolFacts {
                pool_size: 2,
                generation: 1,
                reported: true,
                ..PoolFacts::default()
            },
            &cands,
            &Constraints::default(),
            &mut scratch,
        )
        .pick()
        .expect("a pick")
        .targets
        .first()
        .expect("a target")
        .position;
    assert_eq!(
        picked, 0,
        "depth-only holder with equal backlog to measured peer must not falsely spill"
    );
}

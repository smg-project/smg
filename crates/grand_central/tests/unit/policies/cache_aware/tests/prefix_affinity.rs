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
    use crate::tracking::dispatch_credit::{DispatchCredit, SentSettings};

    let sent = Arc::new(DispatchCredit::new(SentSettings::default()));
    let stage = affinity(None).with_backend_queue(Some(sent));
    let mut pool = [candidate(0, 0, 9), candidate(1, 0, 0), candidate(2, 40, 0)];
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

/// 64 blocks of a prompt of 312, each way a host states them, with the request's hashes and without.
#[test]
fn a_match_cut_short_counts_as_the_whole_prompt_and_a_measured_one_by_its_share() {
    let pool = rows(&[candidate(0, 0, 0), candidate(1, 0, 0)]);
    let follows = |cut, threshold| {
        let params = PrefixAffinityParams {
            threshold: Some(threshold),
            source: Some(AffinitySource::Predictor),
            ..PrefixAffinityParams::default()
        };
        let stage = PrefixAffinity::new(&params, Gates::of(Some(&params), None, Some(16)));
        let held = AffinityFacts {
            predicted_blocks: 64,
            cut,
            ..AffinityFacts::default()
        };
        let column = [held, AffinityFacts::default()];
        let holders = [AffinityHolder {
            predicted_blocks: 64,
            ..AffinityHolder::default()
        }];
        let walked = AffinityRows {
            cut,
            ..named(&holders, &[], false)
        };
        let drawn = AffinityRows {
            mean_in_flight: Some(0.0),
            ..walked
        };
        let mut seen = Vec::new();
        for hashed in [0, 64] {
            for (affinity, named) in [(&column[..], None), (&[], Some(walked)), (&[], Some(drawn))]
            {
                let long = RequestFacts {
                    prompt_tokens: 5_000,
                    affinity,
                    named,
                    ..facts(hashed)
                };
                let mut out = [0.0; 2];
                stage.score(&long, &pool, &kept(2), &mut out);
                let said = stage.said(&long, &pool, 0);
                assert_eq!(said.of, 312);
                seen.push((out == [1.0, 0.5], said.blocks));
            }
        }
        assert_eq!(seen, [seen[0]; 6], "cut {cut}, threshold {threshold}");
        seen[0]
    };
    let (followed, missed) = ((true, 64), (false, 0));
    assert_eq!(follows(true, 0.99), followed, "the part known is stated");
    assert_eq!(follows(true, 1.0), missed, "as a short prompt's");
    assert_eq!(follows(false, 0.3), missed, "1,024 tokens of 5,000");
    assert_eq!(follows(false, 0.2), followed);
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
fn backlogged_shallow_holder_spreads_agent_turns_across_busy_queue_free_peers_while_deep_hits_stay_sticky(
) {
    use crate::{
        engine::decision::Target,
        tracking::{
            dispatch_credit::SentSettings,
            lease::{Lease, Side},
        },
    };

    const BLOCK: u32 = 576;
    const SAMPLE_AT: u64 = 1_000_000;
    static HASHES: [u64; 16] = [1; 16];

    let busy_pool = |n: u32, holder_waiting: u32| -> Vec<Candidate> {
        (0..n)
            .map(|row| {
                let is_hot = row == 0;
                let in_flight = if is_hot { 115 } else { 135 };
                let mut c = candidate(row, in_flight, 0).0;
                c.load_sampled_at_micros = SAMPLE_AT;
                c.load = Some(LoadRow {
                    queue_complete: true,
                    running: in_flight,
                    queued: u32::from(is_hot && holder_waiting > 0) * 5,
                    waiting_uncached_tokens: if is_hot { holder_waiting } else { 0 },
                    live_rate: 26_000,
                    ..LoadRow::default()
                });
                c
            })
            .collect()
    };
    let decide_one = |engine: &Engine,
                      pool: &[Candidate],
                      overlap_blocks: u32,
                      prompt_blocks: usize,
                      now_micros: u64,
                      seed: u64,
                      tree: Option<TreeMatch>|
     -> (Target, bool) {
        let holders = [AffinityHolder {
            row: 0,
            overlap_blocks: if tree.is_some() { 0 } else { overlap_blocks },
            predicted_blocks: 0,
        }];
        let mut rows = named(&holders, &[], false);
        rows.tree = tree;
        let facts = RequestFacts {
            model: "m",
            block_hashes: &HASHES[..prompt_blocks],
            block_size: BLOCK,
            prompt_tokens: BLOCK * prompt_blocks as u32,
            now_micros,
            seed: Draw::new(seed).next_u64(),
            named: Some(rows),
            ..RequestFacts::default()
        };
        let decision = engine.decide(
            &facts,
            &PoolFacts::default(),
            pool,
            &Constraints::default(),
            &mut Scratch::new(),
        );
        let drew = decision.trace().drew_first();
        let target = *decision
            .pick()
            .expect("a pick")
            .targets
            .first()
            .expect("a target");
        (target, drew)
    };

    let engine = built_in();
    let mut pool = busy_pool(16, 40_970);
    let mut distinct = FxHashSet::default();
    for step in 0..15u64 {
        let now = SAMPLE_AT + 1_000 + step * 100;
        let (target, drew) = decide_one(&engine, &pool, 1, 4, now, step + 1, None);
        let pos = target.position;
        assert!(!drew);
        assert_ne!(
            pos, 0,
            "step {step}: 1-block shallow hit must spill off backlogged holder"
        );
        assert!(
            distinct.insert(pos),
            "step {step}: fresh-send guard must spread across distinct peers, got repeat {pos}"
        );
        let lease = Lease {
            issued_micros: now,
            tokens: BLOCK * 4,
            ..Lease::default()
        };
        engine.on_dispatched(&lease, &target, Side::Single, 0);
    }
    assert_eq!(distinct.len(), 15);

    let (paused, _) = decide_one(&engine, &pool, 1, 4, SAMPLE_AT + 5_000, 99, None);
    assert_eq!(paused.position, 0, "all peers have unreflected sends");

    pool[3].load_sampled_at_micros = SAMPLE_AT + 10_000;
    let (resumed, _) = decide_one(&engine, &pool, 1, 4, SAMPLE_AT + 11_000, 100, None);
    assert_eq!(resumed.position, 3, "fresh empty report re-opens peer 3");

    let fresh = built_in();
    let base_pool = busy_pool(16, 40_970);
    assert_ne!(
        decide_one(&fresh, &base_pool, 2, 6, SAMPLE_AT + 500, 7, None)
            .0
            .position,
        0
    );
    assert_eq!(
        decide_one(&fresh, &base_pool, 10, 12, SAMPLE_AT + 500, 7, None)
            .0
            .position,
        0
    );
    assert_eq!(
        decide_one(&fresh, &base_pool, 16, 16, SAMPLE_AT + 500, 7, None)
            .0
            .position,
        0
    );

    let at_limit = busy_pool(16, 8 * BLOCK);
    let over_limit = busy_pool(16, 8 * BLOCK + 1);
    assert_eq!(
        decide_one(&fresh, &at_limit, 1, 4, SAMPLE_AT + 500, 7, None)
            .0
            .position,
        0
    );
    assert_ne!(
        decide_one(&fresh, &over_limit, 1, 4, SAMPLE_AT + 500, 7, None)
            .0
            .position,
        0
    );

    let drawn_pool = busy_pool(64, 40_970);
    let (target, drew) = decide_one(&fresh, &drawn_pool, 1, 4, SAMPLE_AT + 500, 11, None);
    assert!(drew);
    assert_ne!(
        target.position, 0,
        "rank_drawn must spill shallow backlogged holder"
    );
    let (deep_target, drew) = decide_one(&fresh, &drawn_pool, 10, 12, SAMPLE_AT + 500, 11, None);
    assert!(drew);
    assert_eq!(
        deep_target.position, 0,
        "rank_drawn must keep deep multi-turn holder"
    );

    let shallow_tree = Some(TreeMatch {
        matched: BLOCK,
        of: BLOCK * 2,
        counted: true,
    });
    let deep_tree = Some(TreeMatch {
        matched: BLOCK * 10,
        of: BLOCK * 12,
        counted: true,
    });
    assert_ne!(
        decide_one(&fresh, &base_pool, 0, 2, SAMPLE_AT + 500, 13, shallow_tree)
            .0
            .position,
        0,
        "non-drawn rank_tree must spill shallow backlogged holder"
    );
    assert_eq!(
        decide_one(&fresh, &base_pool, 0, 12, SAMPLE_AT + 500, 13, deep_tree)
            .0
            .position,
        0,
        "non-drawn rank_tree must keep deep holder"
    );
    let (tree_target, tree_drew) =
        decide_one(&fresh, &drawn_pool, 0, 2, SAMPLE_AT + 500, 13, shallow_tree);
    assert!(tree_drew);
    assert_ne!(
        tree_target.position, 0,
        "drawn rank_tree must spill shallow backlogged holder"
    );
    assert_eq!(
        decide_one(&fresh, &drawn_pool, 0, 12, SAMPLE_AT + 500, 13, deep_tree)
            .0
            .position,
        0,
        "drawn rank_tree must keep deep holder"
    );

    let front_holders = [AffinityHolder {
        row: 0,
        overlap_blocks: 1,
        predicted_blocks: 0,
    }];
    let front_facts = RequestFacts {
        model: "m",
        block_hashes: &HASHES[..4],
        block_size: BLOCK,
        prompt_tokens: BLOCK * 4,
        now_micros: SAMPLE_AT + 500,
        seed: 17,
        named: Some(named(&front_holders, &[], false)),
        ..RequestFacts::default()
    };
    let stage = affinity(None)
        .with_backend_queue(Some(Arc::new(DispatchCredit::new(SentSettings::default()))));
    let order = kept(base_pool.len() as u32);
    let mut front_out = vec![0.0; base_pool.len()];
    let (_, front) = stage.score_front(&front_facts, &base_pool, &order, &order, &mut front_out);
    assert_eq!(front, ScoreFront::Unsaid);
    assert_eq!(front_out[0], 0.0);
    assert!(front_out[1..].iter().all(|&s| s == 1.0));
    #[cfg(feature = "in-process")]
    {
        let mut front_scratch = Scratch::new();
        front_scratch.first_alone(true);
        let reported = PoolFacts {
            reported: true,
            ..PoolFacts::default()
        };
        let front_pick = fresh
            .decide(
                &front_facts,
                &reported,
                &base_pool,
                &Constraints::default(),
                &mut front_scratch,
            )
            .pick()
            .expect("a pick")
            .targets
            .first()
            .expect("a target")
            .position;
        assert_ne!(front_pick, 0);
    }
}

#[test]
fn backlogged_holder_busy_spill_guards_and_options_stay_unchanged() {
    use crate::document::spec::{AppliedSpec, ScoreSpec};

    const BLOCK: u32 = 576;
    static HASHES: [u64; 4] = [1; 4];

    let pick_for = |engine: &Engine, pool: &[Candidate], phase: Phase| -> u32 {
        let holders = [AffinityHolder {
            row: 0,
            overlap_blocks: 1,
            predicted_blocks: 0,
        }];
        let facts = RequestFacts {
            model: "m",
            phase,
            block_hashes: &HASHES,
            block_size: BLOCK,
            prompt_tokens: BLOCK * 4,
            now_micros: 1_001_000,
            seed: 19,
            named: Some(named(&holders, &[], false)),
            ..RequestFacts::default()
        };
        engine
            .decide(
                &facts,
                &PoolFacts::default(),
                pool,
                &Constraints::default(),
                &mut Scratch::new(),
            )
            .pick()
            .expect("a pick")
            .targets
            .first()
            .expect("a target")
            .position
    };
    let make_row = |row: u32, in_flight: u32, load: LoadRow| -> Candidate {
        let mut c = candidate(row, in_flight, 0).0;
        c.load_sampled_at_micros = 1_000_000;
        c.load = Some(load);
        c
    };
    let hot = LoadRow {
        queue_complete: true,
        running: 10,
        queued: 5,
        waiting_uncached_tokens: 40_970,
        live_rate: 26_000,
        ..LoadRow::default()
    };
    let free = LoadRow {
        queue_complete: true,
        running: 10,
        live_rate: 26_000,
        ..LoadRow::default()
    };
    let engine = built_in();

    // All peers backlogged: holder stays.
    let all_busy = [
        make_row(0, 10, hot),
        make_row(
            1,
            10,
            LoadRow {
                queued: 1,
                waiting_uncached_tokens: 2_000,
                ..free
            },
        ),
    ];
    assert_eq!(pick_for(&engine, &all_busy, Phase::Single), 0);

    // Partial peer or depth-only peer does not count as free.
    let partial_peer = [
        make_row(0, 10, hot),
        make_row(
            1,
            10,
            LoadRow {
                queue_complete: false,
                ..free
            },
        ),
    ];
    assert_eq!(pick_for(&engine, &partial_peer, Phase::Single), 0);
    let depth_only_peer = [
        make_row(0, 10, hot),
        make_row(1, 10, LoadRow { queued: 1, ..free }),
    ];
    assert_eq!(pick_for(&engine, &depth_only_peer, Phase::Single), 0);

    // Free peer over the count spill gate must not spill holder onto a backlogged peer.
    let over_spill_free = [
        make_row(0, 10, hot),
        make_row(1, 300, free),
        make_row(
            2,
            10,
            LoadRow {
                queued: 4,
                waiting_uncached_tokens: 30_000,
                ..free
            },
        ),
    ];
    assert_eq!(pick_for(&engine, &over_spill_free, Phase::Single), 0);

    // Non-single phases keep today's idle-peer rule.
    let mut pair_doc = PolicySpec::pair_presets("cache_aware", "cache_aware").expect("pair preset");
    for profile in pair_doc.profiles.values_mut() {
        profile.filter = vec!["healthy".into()];
    }
    let pair_spec = pair_doc.validate().expect("pair validates");
    let two_busy = [make_row(0, 10, hot), make_row(1, 10, free)];
    assert_eq!(pick_for(&pair_spec, &two_busy, Phase::Prefill), 0);
    assert_eq!(pick_for(&pair_spec, &two_busy, Phase::Decode), 0);

    // cache_aware prefill must not flip sizes_prefill_sends().
    let applied_pair = AppliedSpec::validate(
        &PolicySpec::pair_presets("cache_aware", "least_load").expect("pair preset"),
    )
    .expect("pair validates");
    assert!(!applied_pair.engine().sizes_prefill_sends());

    // Options and whole pools (> MAX_SAMPLE) keep today's rule.
    let with_opt = |edit: fn(&mut PolicySpec)| -> Engine {
        let mut spec = PolicySpec::preset("cache_aware").expect("preset");
        edit(&mut spec);
        spec.validate().expect("option validates")
    };
    let decayed_eng = with_opt(|s| {
        if let ScoreSpec::Params(ScoreStage::PrefixAffinity(p)) =
            &mut s.profiles.get_mut("cache_aware").unwrap().score[0]
        {
            p.decay = Some(0.5);
        }
    });
    let temp_eng = with_opt(|s| {
        if let ScoreSpec::Params(ScoreStage::PrefixAffinity(p)) =
            &mut s.profiles.get_mut("cache_aware").unwrap().score[0]
        {
            p.temperature = Some(0.5);
        }
    });
    let ttl_eng = with_opt(|s| {
        if let ScoreSpec::Params(ScoreStage::PrefixAffinity(p)) =
            &mut s.profiles.get_mut("cache_aware").unwrap().score[0]
        {
            p.accounting_ttl_ms = Some(1_000);
        }
    });
    let prop_eng = with_opt(|s| {
        if let ScoreSpec::Params(ScoreStage::PrefixAffinity(p)) =
            &mut s.profiles.get_mut("cache_aware").unwrap().score[0]
        {
            p.proportional = Some(true);
        }
    });
    let priced_eng = with_opt(|s| {
        if let ScoreSpec::Params(ScoreStage::PrefixAffinity(p)) =
            &mut s.profiles.get_mut("cache_aware").unwrap().score[0]
        {
            p.spill = Some(SpillParams {
                prefix_margin_tokens: Some(1_024),
                ..SpillParams::default()
            });
        }
    });
    let kv_eng = with_opt(|s| {
        s.profiles.get_mut("cache_aware").unwrap().score[1] =
            ScoreStage::KvPressure(KvPressureParams {
                ceiling: Some(0.95),
                ..KvPressureParams::default()
            })
            .into();
    });
    let whole_eng = with_opt(|s| {
        s.profiles.get_mut("cache_aware").unwrap().pick = "best".into();
    });
    for opt in [
        &decayed_eng,
        &temp_eng,
        &ttl_eng,
        &prop_eng,
        &priced_eng,
        &kv_eng,
    ] {
        assert_eq!(pick_for(opt, &two_busy, Phase::Single), 0);
    }
    let big_pool: Vec<Candidate> = (0..65)
        .map(|row| make_row(row, 10, if row == 0 { hot } else { free }))
        .collect();
    assert_eq!(pick_for(&whole_eng, &big_pool, Phase::Single), 0);
}

#[test]
fn skewed_busy_spill_still_spreads_across_all_queue_free_peers_once_per_report() {
    use crate::tracking::lease::{Lease, Side};

    const BLOCK: u32 = 576;
    const SAMPLE_AT: u64 = 1_000_000;
    static HASHES: [u64; 4] = [1; 4];

    let pool: Vec<Candidate> = (0..16u32)
        .map(|row| {
            let is_hot = row == 0;
            let running = if row <= 1 { 115 } else { 135 };
            let mut c = candidate(row, running, 0).0;
            c.load_sampled_at_micros = SAMPLE_AT;
            c.load = Some(LoadRow {
                queue_complete: true,
                running,
                queued: u32::from(is_hot) * 5,
                waiting_uncached_tokens: if is_hot { 40_970 } else { 0 },
                live_rate: 26_000,
                ..LoadRow::default()
            });
            c
        })
        .collect();

    let engine = built_in();
    let holders = [AffinityHolder {
        row: 0,
        overlap_blocks: 1,
        predicted_blocks: 0,
    }];
    let mut distinct = FxHashSet::default();
    for step in 0..15u64 {
        let now = SAMPLE_AT + 1_000 + step * 100;
        let facts = RequestFacts {
            model: "m",
            block_hashes: &HASHES,
            block_size: BLOCK,
            prompt_tokens: BLOCK * 4,
            now_micros: now,
            seed: Draw::new(step + 1).next_u64(),
            named: Some(named(&holders, &[], false)),
            ..RequestFacts::default()
        };
        let target = *engine
            .decide(
                &facts,
                &PoolFacts::default(),
                &pool,
                &Constraints::default(),
                &mut Scratch::new(),
            )
            .pick()
            .expect("a pick")
            .targets
            .first()
            .expect("a target");
        let pos = target.position;
        if step == 0 {
            assert_eq!(pos, 1, "lowest-load free peer wins first");
        }
        assert_ne!(pos, 0, "step {step}: hot holder must spill");
        assert!(
            distinct.insert(pos),
            "step {step}: skewed peer must not win twice while untouched peers exist, got repeat {pos}"
        );
        let lease = Lease {
            issued_micros: now,
            tokens: BLOCK * 4,
            ..Lease::default()
        };
        engine.on_dispatched(&lease, &target, Side::Single, 0);
    }
    assert_eq!(distinct.len(), 15);

    let paused_facts = RequestFacts {
        model: "m",
        block_hashes: &HASHES,
        block_size: BLOCK,
        prompt_tokens: BLOCK * 4,
        now_micros: SAMPLE_AT + 5_000,
        seed: 99,
        named: Some(named(&holders, &[], false)),
        ..RequestFacts::default()
    };
    let paused = engine
        .decide(
            &paused_facts,
            &PoolFacts::default(),
            &pool,
            &Constraints::default(),
            &mut Scratch::new(),
        )
        .pick()
        .expect("a pick")
        .targets
        .first()
        .expect("a target")
        .position;
    assert_eq!(
        paused, 0,
        "16th arrival stays on holder once all peers are credited"
    );
}

#[test]
fn mixed_pool_spill_targets_only_queue_free_peers_and_respects_cool_holders() {
    use crate::tracking::{
        dispatch_credit::SentSettings,
        lease::{Lease, Side},
    };

    const BLOCK: u32 = 576;
    const SAMPLE_AT: u64 = 1_000_000;
    static HASHES: [u64; 4] = [1; 4];

    let mixed: Vec<Candidate> = (0..16u32)
        .map(|row| {
            let mut c = candidate(row, 10, 0).0;
            c.load_sampled_at_micros = SAMPLE_AT;
            c.load = Some(match row {
                0 => LoadRow {
                    queue_complete: true,
                    running: 10,
                    queued: 5,
                    waiting_uncached_tokens: 40_970,
                    live_rate: 26_000,
                    ..LoadRow::default()
                },
                1 => LoadRow {
                    queue_complete: true,
                    running: 135,
                    live_rate: 26_000,
                    ..LoadRow::default()
                },
                _ => LoadRow {
                    queue_complete: true,
                    running: 10,
                    queued: 2,
                    waiting_uncached_tokens: 10_000,
                    live_rate: 26_000,
                    ..LoadRow::default()
                },
            });
            c
        })
        .collect();

    let holders = [AffinityHolder {
        row: 0,
        overlap_blocks: 1,
        predicted_blocks: 0,
    }];
    let facts_at = |now_micros: u64, seed: u64| RequestFacts {
        model: "m",
        block_hashes: &HASHES,
        block_size: BLOCK,
        prompt_tokens: BLOCK * 4,
        now_micros,
        seed,
        named: Some(named(&holders, &[], false)),
        ..RequestFacts::default()
    };

    let stage = affinity(None)
        .with_backend_queue(Some(Arc::new(DispatchCredit::new(SentSettings::default()))));
    let order = kept(mixed.len() as u32);
    let mut out = vec![0.0; mixed.len()];
    let (_, front) = stage.score_front(
        &facts_at(SAMPLE_AT + 500, 1),
        &mixed,
        &order,
        &order,
        &mut out,
    );
    assert_eq!(front, ScoreFront::At(1));
    assert_eq!(out[0], 0.0, "hot holder is demoted");
    assert_eq!(out[1], 1.0, "only queue-free peer lifts to 1.0");
    assert!(
        out[2..].iter().all(|&s| s == 0.0),
        "queued non-holders must be demoted during spill, got {:?}",
        &out[2..]
    );

    let engine = built_in();
    let first_target = *engine
        .decide(
            &facts_at(SAMPLE_AT + 1_000, 2),
            &PoolFacts::default(),
            &mixed,
            &Constraints::default(),
            &mut Scratch::new(),
        )
        .pick()
        .expect("a pick")
        .targets
        .first()
        .expect("a target");
    assert_eq!(
        first_target.position, 1,
        "mixed-pool spill must land on the sole queue-free peer, not a lower-cost queued peer"
    );
    let lease = Lease {
        issued_micros: SAMPLE_AT + 1_000,
        tokens: BLOCK * 4,
        ..Lease::default()
    };
    engine.on_dispatched(&lease, &first_target, Side::Single, 0);

    let second = engine
        .decide(
            &facts_at(SAMPLE_AT + 1_500, 3),
            &PoolFacts::default(),
            &mixed,
            &Constraints::default(),
            &mut Scratch::new(),
        )
        .pick()
        .expect("a pick")
        .targets
        .first()
        .expect("a target")
        .position;
    assert_eq!(
        second, 0,
        "once the sole free peer has an unreflected send, the next arrival stays on the holder"
    );

    let two_holders = [
        AffinityHolder {
            row: 0,
            overlap_blocks: 1,
            predicted_blocks: 0,
        },
        AffinityHolder {
            row: 1,
            overlap_blocks: 1,
            predicted_blocks: 0,
        },
    ];
    let cool_pool: Vec<Candidate> = [
        LoadRow {
            queue_complete: true,
            running: 10,
            queued: 5,
            waiting_uncached_tokens: 40_970,
            live_rate: 26_000,
            ..LoadRow::default()
        },
        LoadRow {
            queue_complete: true,
            running: 10,
            queued: 1,
            waiting_uncached_tokens: 500,
            live_rate: 26_000,
            ..LoadRow::default()
        },
        LoadRow {
            queue_complete: true,
            running: 10,
            live_rate: 26_000,
            ..LoadRow::default()
        },
        LoadRow {
            queue_complete: true,
            running: 10,
            queued: 2,
            waiting_uncached_tokens: 10_000,
            live_rate: 26_000,
            ..LoadRow::default()
        },
    ]
    .into_iter()
    .enumerate()
    .map(|(row, load)| {
        let mut c = candidate(row as u32, 10, 0).0;
        c.load_sampled_at_micros = SAMPLE_AT;
        c.load = Some(load);
        c
    })
    .collect();
    let cool_facts = RequestFacts {
        model: "m",
        block_hashes: &HASHES,
        block_size: BLOCK,
        prompt_tokens: BLOCK * 4,
        now_micros: SAMPLE_AT + 500,
        seed: 5,
        named: Some(named(&two_holders, &[], false)),
        ..RequestFacts::default()
    };
    let mut cool_out = [0.0; 4];
    let cool_order = kept(4);
    let (_, cool_front) = stage.score_front(
        &cool_facts,
        &cool_pool,
        &cool_order,
        &cool_order,
        &mut cool_out,
    );
    assert_eq!(cool_front, ScoreFront::At(1));
    assert_eq!(cool_out, [0.0, 1.0, 0.5, 0.0]);
    let cool_pick = built_in()
        .decide(
            &cool_facts,
            &PoolFacts::default(),
            &cool_pool,
            &Constraints::default(),
            &mut Scratch::new(),
        )
        .pick()
        .expect("a pick")
        .targets
        .first()
        .expect("a target")
        .position;
    assert_eq!(cool_pick, 1, "cool deepest holder beats free non-holder");
}

#[test]
fn out_of_scope_drawn_and_tree_paths_do_not_probe_holder_load() {
    use crate::tracking::dispatch_credit::SentSettings;

    const BLOCK: u32 = 576;
    static HASHES: [u64; 4] = [1; 4];

    let stage = affinity(None)
        .with_backend_queue(Some(Arc::new(DispatchCredit::new(SentSettings::default()))));
    let make_pool = |n: u32| -> Vec<Candidate> {
        (0..n)
            .map(|row| {
                let mut c = candidate(row, 10, 0).0;
                c.load_sampled_at_micros = 1_000_000;
                c.load = Some(LoadRow {
                    queue_complete: true,
                    running: 10,
                    queued: u32::from(row == 0) * 5,
                    waiting_uncached_tokens: if row == 0 { 40_970 } else { 0 },
                    live_rate: 26_000,
                    ..LoadRow::default()
                });
                c
            })
            .collect()
    };
    let holders = [AffinityHolder {
        row: 0,
        overlap_blocks: 1,
        predicted_blocks: 0,
    }];
    let small = make_pool(16);
    let large = make_pool(65);
    let tree = Some(TreeMatch {
        matched: BLOCK,
        of: BLOCK * 2,
        counted: true,
    });

    for (label, pool, phase, use_tree) in [
        ("drawn prefill", &small, Phase::Prefill, false),
        ("drawn decode", &small, Phase::Decode, false),
        ("drawn over MAX_SAMPLE", &large, Phase::Single, false),
        ("tree prefill", &small, Phase::Prefill, true),
        ("tree over MAX_SAMPLE", &large, Phase::Single, true),
    ] {
        let mut rows_named = named(&holders, &[], true);
        rows_named.mean_in_flight = Some(10.0);
        if use_tree {
            rows_named.tree = tree;
        }
        let facts = RequestFacts {
            model: "m",
            phase,
            block_hashes: &HASHES,
            block_size: BLOCK,
            prompt_tokens: BLOCK * 4,
            now_micros: 1_001_000,
            seed: 7,
            named: Some(rows_named),
            ..RequestFacts::default()
        };
        let order = kept(pool.len() as u32);
        let mut out = vec![0.0; pool.len()];
        LOAD_READS.set(0);
        stage.score(&facts, pool, &order, &mut out);
        assert_eq!(
            LOAD_READS.get(),
            0,
            "{label}: out-of-scope path must not probe holder load"
        );
    }
}

#[test]
fn busy_spill_reads_each_compared_load_at_most_once() {
    use crate::tracking::dispatch_credit::SentSettings;

    const BLOCK: u32 = 576;
    static HASHES: [u64; 16] = [1; 16];

    let stage = affinity(None)
        .with_backend_queue(Some(Arc::new(DispatchCredit::new(SentSettings::default()))));
    let make_pool = |n: u32, over_gate_row: Option<u32>| -> Vec<Candidate> {
        (0..n)
            .map(|row| {
                let in_flight = if over_gate_row == Some(row) { 300 } else { 10 };
                let mut c = candidate(row, in_flight, 0).0;
                c.load_sampled_at_micros = 1_000_000;
                c.load = Some(LoadRow {
                    queue_complete: true,
                    running: in_flight,
                    queued: u32::from(row == 0) * 5,
                    waiting_uncached_tokens: if row == 0 { 40_970 } else { 0 },
                    live_rate: 26_000,
                    ..LoadRow::default()
                });
                c
            })
            .collect()
    };
    let holders = [AffinityHolder {
        row: 0,
        overlap_blocks: 1,
        predicted_blocks: 0,
    }];
    let tree = Some(TreeMatch {
        matched: BLOCK,
        of: BLOCK * 2,
        counted: true,
    });

    // Whole-pool rank (16 and 64 rows, named and column) reads each row's load once.
    for n in [16u32, 64] {
        let pool = make_pool(n, None);
        let order = kept(n);
        let mut out = vec![0.0; n as usize];
        let named_facts = RequestFacts {
            model: "m",
            block_hashes: &HASHES[..4],
            block_size: BLOCK,
            prompt_tokens: BLOCK * 4,
            now_micros: 1_001_000,
            seed: 11,
            named: Some(named(&holders, &[], false)),
            ..RequestFacts::default()
        };
        LOAD_READS.set(0);
        stage.score_front(&named_facts, &pool, &order, &order, &mut out);
        assert_eq!(out[0], 0.0, "whole-pool n={n}: hot holder must spill");
        assert_eq!(
            LOAD_READS.get(),
            n as usize,
            "whole-pool named rank (n={n}) must not rescan loads during spill"
        );

        let mut col = vec![AffinityFacts::default(); n as usize];
        col[0].overlap_blocks = 1;
        let col_facts = RequestFacts {
            model: "m",
            block_hashes: &HASHES[..4],
            block_size: BLOCK,
            prompt_tokens: BLOCK * 4,
            now_micros: 1_001_000,
            seed: 11,
            affinity: &col,
            ..RequestFacts::default()
        };
        LOAD_READS.set(0);
        stage.score(&col_facts, &pool, &order, &mut out);
        assert_eq!(out[0], 0.0, "column n={n}: hot holder must spill");
        assert_eq!(
            LOAD_READS.get(),
            n as usize,
            "whole-pool column rank (n={n}) must not rescan loads during spill"
        );
    }

    // Non-drawn rank_tree reads each row's load once during spill.
    let pool16 = make_pool(16, None);
    let order16 = kept(16);
    let mut out16 = vec![0.0; 16];
    let mut tree_named = named(&holders, &[], false);
    tree_named.tree = tree;
    let tree_facts = RequestFacts {
        model: "m",
        block_hashes: &HASHES[..2],
        block_size: BLOCK,
        prompt_tokens: BLOCK * 2,
        now_micros: 1_001_000,
        seed: 13,
        named: Some(tree_named),
        ..RequestFacts::default()
    };
    LOAD_READS.set(0);
    stage.score_front(&tree_facts, &pool16, &order16, &order16, &mut out16);
    assert_eq!(out16[0], 0.0, "non-drawn tree: hot holder must spill");
    assert_eq!(
        LOAD_READS.get(),
        16,
        "non-drawn rank_tree must not rescan loads during spill"
    );

    // Drawn rank_drawn and rank_tree never reread the holder and skip 0.0 over-gate rows.
    let pool_with_over = make_pool(16, Some(15));
    for (label, use_tree) in [("rank_drawn", false), ("drawn rank_tree", true)] {
        let mut drawn_named = named(&holders, &[], true);
        drawn_named.mean_in_flight = Some(10.0);
        if use_tree {
            drawn_named.tree = tree;
        }
        let drawn_facts = RequestFacts {
            model: "m",
            block_hashes: &HASHES[..4],
            block_size: BLOCK,
            prompt_tokens: BLOCK * 4,
            now_micros: 1_001_000,
            seed: 15,
            named: Some(drawn_named),
            ..RequestFacts::default()
        };
        LOAD_READS.set(0);
        stage.score_front(
            &drawn_facts,
            &pool_with_over,
            &order16,
            &order16,
            &mut out16,
        );
        assert_eq!(out16[0], 0.0, "{label}: hot holder must spill");
        assert_eq!(out16[15], 0.0, "{label}: over-gate peer stays 0.0");
        assert_eq!(
            LOAD_READS.get(),
            15,
            "{label}: must read holder and each 0.5 peer once, skipping 0.0 rows"
        );
    }

    // Deep multi-turn hit on drawn path does not scan peers at all.
    let deep_holders = [AffinityHolder {
        row: 0,
        overlap_blocks: 10,
        predicted_blocks: 0,
    }];
    let mut deep_named = named(&deep_holders, &[], true);
    deep_named.mean_in_flight = Some(10.0);
    let deep_facts = RequestFacts {
        model: "m",
        block_hashes: &HASHES[..12],
        block_size: BLOCK,
        prompt_tokens: BLOCK * 12,
        now_micros: 1_001_000,
        seed: 17,
        named: Some(deep_named),
        ..RequestFacts::default()
    };
    LOAD_READS.set(0);
    stage.score(&deep_facts, &pool16, &order16, &mut out16);
    assert_eq!(out16[0], 1.0, "deep holder stays sticky");
    assert_eq!(
        LOAD_READS.get(),
        1,
        "deep drawn hit must probe only its holder and skip peer loads"
    );
}

#[test]
fn mixed_report_spill_prioritizes_confirmed_free_peers_without_demoting_unreported() {
    use crate::tracking::{
        dispatch_credit::SentSettings,
        lease::{Lease, Side},
    };

    const BLOCK: u32 = 576;
    const SAMPLE_AT: u64 = 1_000_000;
    static HASHES: [u64; 4] = [1; 4];

    let row_with = |row: u32, in_flight: u32, load: Option<LoadRow>| -> Candidate {
        let mut c = candidate(row, in_flight, 0).0;
        c.load_sampled_at_micros = if load.is_some() { SAMPLE_AT } else { 0 };
        c.load = load;
        c
    };
    let hot = LoadRow {
        queue_complete: true,
        running: 10,
        queued: 5,
        waiting_uncached_tokens: 40_970,
        live_rate: 26_000,
        ..LoadRow::default()
    };
    let free_load = |running: u32| LoadRow {
        queue_complete: true,
        running,
        live_rate: 26_000,
        ..LoadRow::default()
    };
    let partial = LoadRow {
        queue_complete: false,
        running: 10,
        live_rate: 26_000,
        ..LoadRow::default()
    };
    let queued = LoadRow {
        queue_complete: true,
        running: 10,
        queued: 2,
        waiting_uncached_tokens: 10_000,
        live_rate: 26_000,
        ..LoadRow::default()
    };

    // Row 0: hot holder, Row 1: confirmed free (running=135), Row 2: unreported (in_flight=10),
    // Row 3: partial report, Row 4: confirmed queued (low least-load cost).
    let pool = [
        row_with(0, 10, Some(hot)),
        row_with(1, 10, Some(free_load(135))),
        row_with(2, 10, None),
        row_with(3, 10, Some(partial)),
        row_with(4, 10, Some(queued)),
    ];
    let holders = [AffinityHolder {
        row: 0,
        overlap_blocks: 1,
        predicted_blocks: 0,
    }];
    let facts_for = |now_micros: u64, seed: u64, drawn: bool, with_tree: bool| {
        let mut rows = named(&holders, &[], drawn);
        if drawn {
            rows.mean_in_flight = Some(10.0);
        }
        if with_tree {
            rows.tree = Some(TreeMatch {
                matched: BLOCK,
                of: BLOCK * 2,
                counted: true,
            });
        }
        RequestFacts {
            model: "m",
            block_hashes: &HASHES,
            block_size: BLOCK,
            prompt_tokens: BLOCK * 4,
            now_micros,
            seed,
            named: Some(rows),
            ..RequestFacts::default()
        }
    };

    let stage = affinity(None)
        .with_backend_queue(Some(Arc::new(DispatchCredit::new(SentSettings::default()))));
    let order = kept(pool.len() as u32);
    for (label, drawn, with_tree) in [
        ("rank", false, false),
        ("rank_drawn", true, false),
        ("rank_tree", false, true),
        ("drawn rank_tree", true, true),
    ] {
        let mut out = [0.0; 5];
        let (_, front) = stage.score_front(
            &facts_for(SAMPLE_AT + 500, 1, drawn, with_tree),
            &pool,
            &order,
            &order,
            &mut out,
        );
        assert_eq!(
            front,
            ScoreFront::At(1),
            "{label}: sole free peer lifts to 1.0"
        );
        assert_eq!(
            out,
            [0.0, 1.0, 0.5, 0.5, 0.0],
            "{label}: confirmed free=1.0, unreported/partial=0.5, hot/confirmed-queued=0.0"
        );
    }

    // End-to-end: confirmed-free peer wins first; unreported/partial rank above queued/hot;
    // once the sole free peer carries an unreflected send, the next arrival stays on the holder.
    let engine = built_in();
    let dec1 = engine.decide(
        &facts_for(SAMPLE_AT + 1_000, 2, false, false),
        &PoolFacts::default(),
        &pool,
        &Constraints::default(),
        &mut Scratch::new(),
    );
    let targets1: Vec<_> = dec1
        .pick()
        .expect("a pick")
        .targets
        .iter()
        .copied()
        .collect();
    assert_eq!(
        targets1[0].position, 1,
        "confirmed queue-free peer must beat lower-cost unreported and queued peers"
    );
    let mid: Vec<u32> = targets1[1..3].iter().map(|t| t.position).collect();
    assert!(
        mid.contains(&2) && mid.contains(&3),
        "unreported and partial peers must stay ahead of confirmed queued/hot peers, got {mid:?}"
    );
    let lease = Lease {
        issued_micros: SAMPLE_AT + 1_000,
        tokens: BLOCK * 4,
        ..Lease::default()
    };
    engine.on_dispatched(&lease, &targets1[0], Side::Single, 0);

    let pick2 = engine
        .decide(
            &facts_for(SAMPLE_AT + 1_500, 3, false, false),
            &PoolFacts::default(),
            &pool,
            &Constraints::default(),
            &mut Scratch::new(),
        )
        .pick()
        .expect("a pick")
        .targets
        .first()
        .expect("target")
        .position;
    assert_eq!(
        pick2, 0,
        "after crediting the sole free peer, next arrival stays on holder"
    );

    // Two skewed free peers + unreported + queued: spreads across both free peers once each,
    // demoting the credited peer without demoting the unreported peer, then pauses on holder.
    let two_free = [
        row_with(0, 10, Some(hot)),
        row_with(1, 10, Some(free_load(115))),
        row_with(2, 10, Some(free_load(135))),
        row_with(3, 10, None),
        row_with(4, 10, Some(queued)),
    ];
    let eng2 = built_in();
    let t1 = *eng2
        .decide(
            &facts_for(SAMPLE_AT + 1_000, 4, false, false),
            &PoolFacts::default(),
            &two_free,
            &Constraints::default(),
            &mut Scratch::new(),
        )
        .pick()
        .expect("pick 1")
        .targets
        .first()
        .expect("target 1");
    assert_eq!(t1.position, 1);
    eng2.on_dispatched(&lease, &t1, Side::Single, 0);

    let t2 = *eng2
        .decide(
            &facts_for(SAMPLE_AT + 1_200, 5, false, false),
            &PoolFacts::default(),
            &two_free,
            &Constraints::default(),
            &mut Scratch::new(),
        )
        .pick()
        .expect("pick 2")
        .targets
        .first()
        .expect("target 2");
    assert_eq!(
        t2.position, 2,
        "second untouched free peer wins before unreported"
    );
    eng2.on_dispatched(
        &Lease {
            issued_micros: SAMPLE_AT + 1_200,
            tokens: BLOCK * 4,
            ..Lease::default()
        },
        &t2,
        Side::Single,
        0,
    );

    let t3 = eng2
        .decide(
            &facts_for(SAMPLE_AT + 1_400, 6, false, false),
            &PoolFacts::default(),
            &two_free,
            &Constraints::default(),
            &mut Scratch::new(),
        )
        .pick()
        .expect("pick 3")
        .targets
        .first()
        .expect("target 3")
        .position;
    assert_eq!(
        t3, 0,
        "third arrival stays on holder once both free peers are credited"
    );

    // When a cool deepest holder remains, it keeps 1.0, free and unreported stay 0.5,
    // and only the hot holder and confirmed queued peer drop to 0.0.
    let cool_holders = [
        AffinityHolder {
            row: 0,
            overlap_blocks: 1,
            predicted_blocks: 0,
        },
        AffinityHolder {
            row: 1,
            overlap_blocks: 1,
            predicted_blocks: 0,
        },
    ];
    let cool_pool = [
        row_with(0, 10, Some(hot)),
        row_with(
            1,
            10,
            Some(LoadRow {
                queue_complete: true,
                running: 10,
                queued: 1,
                waiting_uncached_tokens: 500,
                live_rate: 26_000,
                ..LoadRow::default()
            }),
        ),
        row_with(2, 10, Some(free_load(135))),
        row_with(3, 10, None),
        row_with(4, 10, Some(queued)),
    ];
    let cool_facts = RequestFacts {
        model: "m",
        block_hashes: &HASHES,
        block_size: BLOCK,
        prompt_tokens: BLOCK * 4,
        now_micros: SAMPLE_AT + 500,
        seed: 7,
        named: Some(named(&cool_holders, &[], false)),
        ..RequestFacts::default()
    };
    let mut cool_out = [0.0; 5];
    let (_, cool_front) = stage.score_front(&cool_facts, &cool_pool, &order, &order, &mut cool_out);
    assert_eq!(cool_front, ScoreFront::At(1));
    assert_eq!(
        cool_out,
        [0.0, 1.0, 0.5, 0.5, 0.0],
        "cool holder keeps 1.0; free and unreported stay 0.5; hot and confirmed queued drop to 0.0"
    );
}

use super::*;

#[test]
fn one_thin_miss_in_a_period_goes_to_the_least_loaded_thin_worker() {
    let slice = warmup(0.25, 0);
    let pool = [sized(0, 3, 0, 64), sized(1, 2, 0, 64), sized(2, 2, 0, 0)];
    let taken: Vec<bool> = (0..8)
        .map(|_| scores(&slice, &facts(16), &pool) == vec![0.0, 0.0, 1.0])
        .collect();
    assert_eq!(
        taken,
        vec![true, false, false, false, true, false, false, false]
    );
    let settled = [sized(0, 3, 0, 64), sized(1, 2, 0, 64)];
    assert_eq!(scores(&slice, &facts(16), &settled), vec![1.0, 1.0]);
    assert_eq!(slice.misses.load(Ordering::Relaxed), 8);
}

#[test]
fn a_thin_miss_goes_to_the_thin_worker_with_the_fewest_requests() {
    let slice = warmup(0.25, 0);
    let pool = [
        sized(0, 3, 0, 64),
        sized(1, 2, 0, 64),
        sized(2, 4, 0, 64),
        sized(3, 5, 0, 0),
        sized(4, 1, 0, 0),
    ];
    let column = column(&pool);
    let rows = rows(&pool);
    let facts = RequestFacts {
        affinity: &column,
        ..facts(16)
    };
    let kept = kept(rows.len() as u32);
    let mut out = vec![0.0; rows.len()];
    slice.score(&facts, &rows, &kept, &mut out);
    assert_eq!(out, vec![0.0, 0.0, 0.0, 0.0, 1.0]);
}

#[test]
fn a_few_block_hit_on_a_long_request_is_sliced_as_a_miss() {
    let params = WarmupSliceParams {
        share: Some(1.0),
        divert_every: Some(0),
        blocks: Some(8),
        miss_share: Some(0.0),
        ..WarmupSliceParams::default()
    };
    let slice = WarmupSlice::new(&params, Gates::of(None, None, Some(16)));
    let held = |blocks: u32| {
        [
            sized(0, 3, blocks, 64),
            sized(1, 2, 0, 64),
            sized(2, 2, 0, 0),
        ]
    };
    assert_eq!(scores(&slice, &facts(16), &held(3)), vec![0.0, 0.0, 1.0]);
    assert_eq!(scores(&slice, &facts(16), &held(5)), vec![1.0, 1.0, 1.0]);
    assert_eq!(scores(&slice, &facts(8), &held(4)), vec![1.0, 1.0, 1.0]);
    assert_eq!(scores(&slice, &facts(8), &held(3)), vec![0.0, 0.0, 1.0]);
}

#[test]
fn a_request_past_the_hash_cap_keeps_its_token_size() {
    let params = WarmupSliceParams {
        share: Some(1.0),
        divert_every: Some(0),
        blocks: Some(8),
        miss_share: Some(0.0),
        ..WarmupSliceParams::default()
    };
    let slice = WarmupSlice::new(&params, Gates::of(None, None, Some(16)));
    let held = |blocks: u32| {
        [
            sized(0, 3, blocks, 64),
            sized(1, 2, 0, 64),
            sized(2, 2, 0, 0),
        ]
    };
    let mut capped = facts(8);
    capped.prompt_tokens = 16 * 16;
    assert_eq!(scores(&slice, &capped, &held(4)), vec![0.0, 0.0, 1.0]);
    assert_eq!(scores(&slice, &capped, &held(8)), vec![1.0, 1.0, 1.0]);
    let mut text = facts(8);
    text.hash_kind = HashKind::Text;
    (text.prompt_tokens, text.prompt_chars, text.prompt_bytes) = (0, 128, 256);
    assert_eq!(scores(&slice, &text, &held(4)), vec![1.0, 1.0, 1.0]);
}

#[test]
fn a_diverting_hit_reserves_its_thin_worker_on_the_same_turn() {
    let slice = warmup(0.25, 4);
    let pool = [sized(0, 2, 12, 64), sized(1, 1, 0, 64), sized(2, 0, 0, 0)];
    let mut now = facts(16);
    now.now_micros = 1_000;
    for _ in 0..3 {
        assert_eq!(scores(&slice, &now, &pool), vec![1.0, 1.0, 1.0]);
        assert!(slice.divert_until.lock().is_empty());
    }
    assert_eq!(scores(&slice, &now, &pool), vec![0.0, 0.0, 1.0]);
    assert_eq!(
        slice.divert_until.lock().get(&pool[2].0.id).copied(),
        Some(1_000 + DIVERT_WINDOW_MICROS),
        "the diverted worker holds its window from the turn that picked it"
    );
}

#[test]
fn a_young_fleet_slices_nothing_and_a_young_worker_among_warm_ones_takes_its_share() {
    let slice = warmup(1.0, 0);
    let (row, held) = sized(2, 0, 0, 2);
    let young = (
        row,
        AffinityFacts {
            admitted_age_ms: 1_000,
            indexed_growth: 2,
            ..held
        },
    );
    let all_young = [young, young, young];
    assert_eq!(scores(&slice, &facts(16), &all_young), vec![1.0, 1.0, 1.0]);
    let mixed = [sized(0, 1, 0, 0), sized(1, 1, 0, 0), young];
    assert_eq!(scores(&slice, &facts(16), &mixed), vec![0.0, 0.0, 1.0]);
    let hit = [sized(0, 1, 12, 0), sized(1, 1, 0, 0), young];
    assert_eq!(scores(&slice, &facts(16), &hit), vec![1.0, 1.0, 1.0]);
}

#[test]
fn the_median_sets_the_thin_boundary_when_one_index_is_large() {
    let slice = warmup(1.0, 0);
    let pool = [sized(0, 0, 0, 32), sized(1, 0, 0, 64), sized(2, 0, 0, 1024)];
    assert_eq!(scores(&slice, &facts(16), &pool), vec![1.0; 3]);
    assert_eq!(slice.misses.load(Ordering::Relaxed), 0);
}

#[test]
fn one_hit_in_divert_every_goes_to_a_thin_worker_within_its_window() {
    let slice = warmup(0.25, 4);
    let pool = [sized(0, 2, 12, 64), sized(1, 1, 0, 64), sized(2, 0, 0, 0)];
    let mut now = facts(16);
    now.now_micros = 1_000;
    let diverted: Vec<bool> = (0..8)
        .map(|_| scores(&slice, &now, &pool) == vec![0.0, 0.0, 1.0])
        .collect();
    assert_eq!(
        diverted,
        vec![false, false, false, true, false, false, false, true]
    );
    let busy = [sized(0, 2, 12, 64), sized(1, 1, 0, 64), sized(2, 1, 0, 0)];
    for _ in 0..8 {
        assert_eq!(scores(&slice, &now, &busy), vec![1.0, 1.0, 1.0]);
    }
    now.now_micros = 1_000 + DIVERT_WINDOW_MICROS;
    let later: Vec<bool> = (0..8)
        .map(|_| scores(&slice, &now, &busy) == vec![0.0, 0.0, 1.0])
        .collect();
    assert!(later.iter().any(|&d| d), "{later:?}");
    let fresh = warmup(0.25, 4);
    let shallow = [sized(0, 2, 7, 64), sized(1, 1, 0, 64), sized(2, 0, 0, 0)];
    let hits: Vec<bool> = (0..4)
        .map(|_| scores(&fresh, &now, &shallow) == vec![0.0, 0.0, 1.0])
        .collect();
    assert_eq!(hits, vec![false, false, false, true]);
    fresh.on_membership(&Membership::Removed(WorkerId(3)));
    assert!(fresh.divert_until.lock().is_empty());
}

#[test]
fn a_maximal_diversion_period_does_not_overflow() {
    let slice = warmup(0.25, (1_u64 << 63) + 1);
    let shallow = [sized(0, 2, 7, 64), sized(1, 1, 0, 64), sized(2, 0, 0, 0)];
    for _ in 0..2 {
        assert_eq!(scores(&slice, &facts(16), &shallow), vec![1.0, 1.0, 1.0]);
    }
}

#[test]
fn a_deep_hit_is_not_diverted_to_a_thin_worker_busier_than_its_holder() {
    let slice = warmup(0.25, 1);
    let deep = [sized(0, 0, 12, 64), sized(1, 0, 0, 64), sized(2, 1, 0, 0)];
    let mut now = facts(16);
    now.now_micros = 5_000_000;
    for _ in 0..3 {
        assert_eq!(scores(&slice, &now, &deep), vec![1.0, 1.0, 1.0]);
    }
    let shallow = [sized(0, 0, 7, 64), sized(1, 0, 0, 64), sized(2, 1, 0, 0)];
    assert_eq!(scores(&slice, &now, &shallow), vec![0.0, 0.0, 1.0]);
    let busier = [sized(0, 4, 12, 64), sized(1, 0, 0, 64), sized(2, 1, 0, 0)];
    assert_eq!(scores(&warmup(0.25, 1), &now, &busier), vec![0.0, 0.0, 1.0]);
}

#[test]
fn a_thin_worker_among_the_deepest_holders_takes_a_due_hit_however_busy() {
    let pool = [sized(0, 0, 12, 64), sized(1, 0, 0, 64), sized(2, 3, 12, 12)];
    let sizes = column(&pool);
    let holders = [holder(0, 12), holder(2, 12)];
    let by_column = RequestFacts {
        affinity: &sizes,
        now_micros: 5_000_000,
        ..facts(16)
    };
    let by_named = RequestFacts {
        named: Some(named(&holders, &[2], true)),
        now_micros: 5_000_000,
        ..facts(16)
    };
    for (facts, feed) in [(&by_column, "the column"), (&by_named, "the rows named")] {
        let mut out = [0.0; 3];
        warmup(0.25, 1).score(facts, &rows(&pool), &[0, 1, 2], &mut out);
        assert_eq!(out, [0.0, 0.0, 1.0], "{feed}");
    }
}

#[test]
fn no_worker_warms_over_a_column_of_no_size_and_none_over_the_load_gate_takes_a_miss() {
    let (row, held) = sized(2, 0, 0, 0);
    let young = (
        row,
        AffinityFacts {
            admitted_age_ms: 1_000,
            ..held
        },
    );
    let unfed = [sized(0, 1, 0, 0), sized(1, 1, 0, 0), young];
    let slice = warmup(1.0, 0);
    assert_eq!(scores(&slice, &facts(16), &unfed), vec![1.0, 1.0, 1.0]);
    assert_eq!(slice.misses.load(Ordering::Relaxed), 0, "no counter moves");
    let fed = [sized(0, 1, 0, 1), sized(1, 1, 0, 0), young];
    assert_eq!(
        scores(&warmup(1.0, 0), &facts(16), &fed),
        vec![0.0, 0.0, 1.0]
    );
    let fleet = |load: u32| {
        let mut pool: Vec<Held> = (0..9).map(|at| sized(at, 10, 0, 64)).collect();
        pool.push(sized(9, load, 0, 0));
        pool
    };
    let mut alone = vec![0.0; 10];
    alone[9] = 1.0;
    assert_eq!(scores(&warmup(1.0, 0), &facts(16), &fleet(10)), alone);
    assert_eq!(
        scores(&warmup(1.0, 0), &facts(16), &fleet(1_000)),
        vec![1.0; 10]
    );
}

#[test]
fn no_warming_row_named_slices_nothing_and_moves_no_counter() {
    let slice = warmup(1.0, 1);
    let pool = [candidate(0, 3, 0), candidate(1, 2, 0), candidate(2, 5, 0)];
    for holders in [&[][..], &[holder(1, 9)][..]] {
        assert_eq!(
            scores_named(&slice, &facts(16), &rows(&pool), named(holders, &[], true)),
            vec![1.0, 1.0, 1.0]
        );
    }
    assert_eq!(
        (
            slice.misses.load(Ordering::Relaxed),
            slice.hits.load(Ordering::Relaxed)
        ),
        (0, 0)
    );
}

#[test]
fn a_request_with_no_token_ids_takes_no_turn_and_moves_no_counter() {
    let pool = [sized(0, 3, 0, 64), sized(1, 2, 0, 64), sized(2, 2, 0, 0)];
    let text = RequestFacts {
        hash_kind: HashKind::Text,
        prompt_tokens: 0,
        prompt_bytes: 1_024,
        block_size: 64,
        ..facts(16)
    };
    let no_prompt = facts(0);
    let slice = warmup(1.0, 1);
    let moved = |slice: &WarmupSlice| {
        (
            slice.misses.load(Ordering::Relaxed),
            slice.hits.load(Ordering::Relaxed),
        )
    };
    for (request, kind) in [(&text, "text"), (&no_prompt, "no prompt")] {
        assert_eq!(scores(&slice, request, &pool), vec![1.0; 3], "{kind}");
        let by_rows = scores_named(&slice, request, &rows(&pool), named(&[], &[2], true));
        assert_eq!(by_rows, vec![1.0; 3], "{kind}, the rows named");
    }
    assert_eq!(moved(&slice), (0, 0));
    let short = RequestFacts {
        prompt_tokens: 5,
        ..facts(0)
    };
    for request in [&facts(16), &short] {
        assert_eq!(scores(&slice, request, &pool), vec![0.0, 0.0, 1.0]);
    }
    assert_eq!(moved(&slice), (2, 0));
}

#[test]
fn behind_a_draw_a_diverted_hit_reads_the_rows_named_as_a_whole_read_does() {
    let pool: Vec<Held> = (0..)
        .zip([6, 5, 1, 6, 5, 1])
        .map(|(row, busy)| candidate(row, busy, 0))
        .collect();
    let pool = rows(&pool);
    let order = [4u32, 1, 5, 3, 0, 2];
    let holders = [holder(1, 12), holder(4, 12)];
    let whole = named(&holders, &[0, 2, 3], true);
    let drawn = AffinityRows {
        mean_in_flight: Some(4.0),
        ..whole
    };
    let [by_walk, by_search] = [whole, drawn].map(|named| {
        let facts = RequestFacts {
            named: Some(named),
            ..facts(16)
        };
        let mut out = vec![0.0; order.len()];
        warmup(0.25, 1).score(&facts, &pool, &order, &mut out);
        out
    });
    assert_eq!(by_walk, [0.0, 0.0, 0.0, 0.0, 0.0, 1.0]);
    assert_eq!(by_search, by_walk);
}

#[test]
fn a_host_that_names_warming_rows_enters_the_stages_own_ruling() {
    const NOW: u64 = 600_000_000;
    let stage = warmup(0.25, 8);
    let rule = stage.warm_up_rule().expect("the stage rules who warms");
    let fleets: [&[(u32, u64)]; 8] = [
        &[(40, 500), (40, 500), (4, 500), (40, 500)],
        &[(40, 500), (40, 10), (0, 10), (40, 500)],
        &[(6, 500), (2, 10), (7, 500), (3, 20)],
        &[(0, 10), (0, 20), (0, 30)],
        &[(0, 500), (0, 500)],
        &[(50, 500), (50, 500)],
        &[(40, 10), (40, 500), (5, 10)],
        &[(9, 10), (3, 10), (6, 500), (7, 500)],
    ];
    let read_at = |rule: &WarmUpRule, fleet: &[(u32, u64)], read: u64, now: u64| {
        let sizes: Vec<u32> = fleet.iter().map(|row| row.0).collect();
        let admitted: Vec<u64> = fleet.iter().map(|row| NOW - row.1 * 1_000_000).collect();
        let (mut scratch, mut rows) = (Vec::new(), vec![(99, 0)]);
        let warming = rule.list_warming_rows(&sizes, &admitted, read, &mut scratch, &mut rows);
        let named = rows
            .iter()
            .filter(|&&(_, until)| warming.from <= now && now < until);
        (
            named.map(|&(row, _)| row).collect::<Vec<u32>>(),
            warming.thin,
        )
    };
    let named_by =
        |rule: &WarmUpRule, fleet: &[(u32, u64)], now: u64| read_at(rule, fleet, now, now);
    let mut seen = Vec::new();
    for fleet in fleets {
        let column: Vec<AffinityFacts> = fleet
            .iter()
            .map(|&(size, age)| AffinityFacts {
                admitted_age_ms: (age * 1_000) as u32,
                indexed_growth: size,
                indexed_blocks: size,
                ..AffinityFacts::default()
            })
            .collect();
        let by_stage = stage.ruled(&column).map_or((Vec::new(), false), |warm| {
            let mut warming = stage.warming::<false>(warm, Feed::Column(&column));
            let rows: Vec<u32> = (0..column.len() as u32)
                .filter(|&row| warming(row))
                .collect();
            (rows, warm.thin())
        });
        let named = named_by(&rule, fleet, NOW);
        assert_eq!(named, by_stage, "{fleet:?}");
        seen.push(named);
    }
    assert_eq!(seen[0], (vec![2], true));
    assert_eq!(seen[2], (vec![1, 3], false));
    assert_eq!(seen[3], (vec![], false));
    let no_size: [(u32, u64); 3] = [(0, 500), (0, 10), (0, 500)];
    assert_eq!(named_by(&rule, &no_size, NOW), (vec![1], false));
    let column: Vec<AffinityFacts> = no_size
        .iter()
        .map(|&(_, age)| AffinityFacts {
            admitted_age_ms: (age * 1_000) as u32,
            ..AffinityFacts::default()
        })
        .collect();
    assert!(stage.ruled(&column).is_none());
    // A young row is named until its window ends: sixty seconds from its admission.
    assert_eq!(named_by(&rule, fleets[2], 639_999_999).0, vec![1, 3]);
    assert_eq!(named_by(&rule, fleets[2], 640_000_000).0, vec![1]);
    let laters = [
        1, 29_999_999, 30_000_000, 39_999_999, 40_000_000, 49_999_999, 50_000_000, 70_000_000,
    ];
    for fleet in fleets {
        for later in laters {
            let now = NOW + later;
            let stood = read_at(&rule, fleet, NOW, now);
            assert_eq!(stood, named_by(&rule, fleet, now), "{fleet:?} +{later}");
        }
    }
    let all_young = |later: u64| read_at(&rule, fleets[3], NOW, NOW + later).0;
    assert_eq!(all_young(29_999_999), Vec::<u32>::new());
    assert_eq!(all_young(30_000_000), vec![0, 1]);
    assert_eq!(all_young(40_000_000), vec![0]);
    assert_eq!(all_young(50_000_000), Vec::<u32>::new());
    let fleet = [(40, 500), (40, 500), (15, 500), (40, 500)];
    assert_eq!(named_by(&rule, &fleet, NOW).0, vec![2]);
    let narrow = WarmupSliceParams {
        thin_ratio: Some(0.25),
        blocks: Some(8),
        ..WarmupSliceParams::default()
    };
    let narrow = WarmupSlice::new(&narrow, Gates::of(None, None, Some(16)));
    let narrow = narrow.warm_up_rule().expect("the stage rules who warms");
    assert_eq!(named_by(&narrow, &fleet, NOW).0, Vec::<u32>::new());
}

#[test]
fn a_busy_warming_worker_takes_no_miss_while_an_idle_or_lighter_peer_stands_kept() {
    let slice = warmup(1.0, 0);
    for busy in 1..=5 {
        let pool = [sized(0, 0, 0, 64), sized(1, 0, 0, 64), sized(2, busy, 0, 0)];
        assert_eq!(scores(&slice, &facts(16), &pool), vec![1.0, 1.0, 1.0]);
        let rows_named = named(&[], &[2], true);
        assert_eq!(
            scores_named(&slice, &facts(16), &rows(&pool), rows_named),
            vec![1.0, 1.0, 1.0]
        );
        let drawn = AffinityRows {
            mean_in_flight: Some(busy as f32 / 3.0),
            ..rows_named
        };
        assert_eq!(
            scores_named(&slice, &facts(16), &rows(&pool), drawn),
            vec![1.0, 1.0, 1.0]
        );
    }
    let lighter = [sized(0, 1, 0, 64), sized(1, 4, 0, 64), sized(2, 3, 0, 0)];
    assert_eq!(scores(&slice, &facts(16), &lighter), vec![1.0, 1.0, 1.0]);
    // 40 of the level's 64 is not thin: this row warms by the young rule alone.
    let young = |in_flight: u32| {
        let (row, held) = sized(2, in_flight, 0, 40);
        (
            row,
            AffinityFacts {
                admitted_age_ms: 1_000,
                indexed_growth: 2,
                ..held
            },
        )
    };
    let young_pool = [sized(0, 1, 0, 64), sized(1, 3, 0, 64), young(2)];
    assert_eq!(scores(&slice, &facts(16), &young_pool), vec![1.0, 1.0, 1.0]);
    let shallow_on_idle = [sized(0, 0, 3, 64), sized(1, 1, 0, 64), sized(2, 1, 0, 0)];
    assert_eq!(
        scores(&slice, &facts(16), &shallow_on_idle),
        vec![1.0, 1.0, 1.0]
    );
    assert_eq!(slice.misses.load(Ordering::Relaxed), 0);
    let tied_idle = [sized(0, 0, 0, 64), sized(1, 0, 0, 64), sized(2, 0, 0, 0)];
    assert_eq!(scores(&slice, &facts(16), &tied_idle), vec![0.0, 0.0, 1.0]);
    let tied_busy = [sized(0, 2, 0, 64), sized(1, 4, 0, 64), sized(2, 2, 0, 0)];
    assert_eq!(scores(&slice, &facts(16), &tied_busy), vec![0.0, 0.0, 1.0]);
    let tied_young = [sized(0, 1, 0, 64), sized(1, 3, 0, 64), young(1)];
    assert_eq!(scores(&slice, &facts(16), &tied_young), vec![0.0, 0.0, 1.0]);
    let lighter_thin = [sized(0, 3, 0, 64), sized(1, 4, 0, 64), sized(2, 0, 0, 0)];
    assert_eq!(
        scores(&slice, &facts(16), &lighter_thin),
        vec![0.0, 0.0, 1.0]
    );
    assert_eq!(slice.misses.load(Ordering::Relaxed), 4);
}

#[test]
fn two_warming_workers_tied_at_least_load_share_misses_uniformly() {
    let slice = warmup(1.0, 0);
    let pool = [
        sized(0, 2, 0, 64),
        sized(1, 3, 0, 64),
        sized(2, 4, 0, 64),
        sized(3, 5, 0, 64),
        sized(4, 3, 0, 0),
        sized(5, 2, 0, 0),
        sized(6, 2, 0, 0),
    ];
    let mut picks = [0usize; 7];
    for seed in 0..200u64 {
        let mut req = facts(16);
        req.seed = seed;
        let out = scores(&slice, &req, &pool);
        assert_eq!(out.iter().filter(|&&v| v == 1.0).count(), 1, "{out:?}");
        let winner = out.iter().position(|&v| v == 1.0).expect("one winner");
        picks[winner] += 1;
    }
    assert_eq!(picks[..5], [0, 0, 0, 0, 0]);
    assert!(picks[5] >= 70 && picks[6] >= 70, "{picks:?}");
}

#[test]
fn cache_aware_preset_skips_busy_thin_worker_for_idle_peers_and_warms_when_idle() {
    let engine = PolicySpec::preset("cache_aware")
        .expect("cache_aware preset")
        .validate()
        .expect("cache_aware validates");
    let mut scratch = Scratch::new();
    let decide = |engine: &Engine, scratch: &mut Scratch, pool: &[Held], seed: u64| {
        let cands = rows(pool);
        let col = column(pool);
        let req = RequestFacts {
            model: "m",
            affinity: &col,
            seed,
            ..facts(16)
        };
        let decision = engine.decide(
            &req,
            &PoolFacts::default(),
            &cands,
            &Constraints::default(),
            scratch,
        );
        decision
            .pick()
            .expect("a pick")
            .targets
            .first()
            .expect("a target")
            .position
    };
    let busy_thin = [
        sized(0, 0, 0, 2048),
        sized(1, 0, 0, 2048),
        sized(2, 1, 0, 0),
    ];
    for seed in 0..17u64 {
        let picked = decide(&engine, &mut scratch, &busy_thin, seed);
        assert_ne!(picked, 2, "seed {seed} piled onto busy thin worker");
    }
    let idle_thin = [
        sized(0, 0, 0, 2048),
        sized(1, 0, 0, 2048),
        sized(2, 0, 0, 0),
    ];
    let picks: Vec<u32> = (0..16u64)
        .map(|seed| decide(&engine, &mut scratch, &idle_thin, seed))
        .collect();
    for due in (0..16).step_by(4) {
        assert_eq!(
            picks[due], 2,
            "due turn {due} missed idle thin worker: {picks:?}"
        );
    }
    let hit_on_idle = [
        sized(0, 0, 12, 2048),
        sized(1, 0, 0, 2048),
        sized(2, 0, 0, 0),
    ];
    for seed in 0..16u64 {
        let picked = decide(&engine, &mut scratch, &hit_on_idle, seed);
        assert_eq!(
            picked, 0,
            "seed {seed} diverted prefix hit from idle holder"
        );
    }
}

#[test]
fn warmup_slice_skips_externally_loaded_thin_worker_and_warms_when_idle() {
    let slice = warmup(1.0, 0);
    let complete = |running, queued| {
        Some(LoadRow {
            running,
            queued,
            queue_state: QueueState::COMPLETE,
            ..LoadRow::default()
        })
    };
    let mut busy_thin = [
        sized(0, 0, 0, 2048),
        sized(1, 0, 0, 2048),
        sized(2, 0, 0, 0),
    ];
    busy_thin[0].0.load = complete(0, 0);
    busy_thin[1].0.load = complete(0, 0);
    busy_thin[2].0.load = complete(10, 0);
    assert_eq!(
        scores(&slice, &facts(16), &busy_thin),
        vec![1.0, 1.0, 1.0],
        "externally loaded thin worker must not take warmup slice"
    );

    busy_thin[2].0.load = complete(0, 0);
    assert_eq!(
        scores(&slice, &facts(16), &busy_thin),
        vec![0.0, 0.0, 1.0],
        "idle thin worker takes warmup slice once external load clears"
    );
}

#[test]
fn warmup_slice_preserves_local_least_loaded_over_partial_and_missing_reports() {
    let slice = warmup(1.0, 0);
    let report = |running, complete| {
        Some(LoadRow {
            running,
            queue_state: if complete {
                QueueState::COMPLETE
            } else {
                QueueState::default()
            },
            ..LoadRow::default()
        })
    };
    let mut partial_busy = [
        sized(0, 0, 0, 2048),
        sized(1, 0, 0, 2048),
        sized(2, 1, 0, 0),
    ];
    partial_busy[0].0.load = report(2, true);
    partial_busy[1].0.load = report(2, true);
    partial_busy[2].0.load = report(30, false);
    assert_eq!(
        scores(&slice, &facts(16), &partial_busy),
        vec![1.0, 1.0, 1.0],
        "busy thin worker with partial report must not undercut idle mature peers"
    );

    partial_busy[2].0.load = None;
    assert_eq!(
        scores(&slice, &facts(16), &partial_busy),
        vec![1.0, 1.0, 1.0],
        "locally busier unreported thin worker must not undercut locally idle peers"
    );

    partial_busy[2].0.in_flight = 0;
    partial_busy[2].0.load = report(30, false);
    assert_eq!(
        scores(&slice, &facts(16), &partial_busy),
        vec![1.0, 1.0, 1.0],
        "partial report showing 30 running must still skip warmup beside complete peers at 2"
    );

    let mut deep_divert = [sized(0, 0, 12, 64), sized(1, 0, 0, 64), sized(2, 1, 0, 0)];
    deep_divert[0].0.load = report(2, true);
    deep_divert[1].0.load = report(2, true);
    deep_divert[2].0.load = report(30, false);
    let mut now = facts(16);
    now.now_micros = 5_000_000;
    assert_eq!(
        scores(&warmup(0.25, 1), &now, &deep_divert),
        vec![1.0, 1.0, 1.0],
        "deep hit must not divert to locally busier partial-report thin worker"
    );
}

#[test]
fn deep_hit_does_not_divert_to_busier_thin_worker_when_holder_report_is_partial_or_missing() {
    let report = |running, complete| {
        Some(LoadRow {
            running,
            queue_state: if complete {
                QueueState::COMPLETE
            } else {
                QueueState::default()
            },
            ..LoadRow::default()
        })
    };
    let mut now = facts(16);
    now.now_micros = 5_000_000;

    for holder_load in [report(1, false), None] {
        let mut pool = [sized(0, 1, 12, 64), sized(1, 1, 0, 64), sized(2, 0, 0, 0)];
        pool[0].0.load = holder_load;
        pool[1].0.load = report(1, true);
        pool[2].0.load = report(30, true);
        assert_eq!(
            scores(&warmup(0.25, 1), &now, &pool),
            vec![1.0, 1.0, 1.0],
            "deep hit must not divert to thin worker reporting 30 running when holder report is {holder_load:?}"
        );
    }

    let mut idle_thin = [sized(0, 1, 12, 64), sized(1, 1, 0, 64), sized(2, 0, 0, 0)];
    idle_thin[0].0.load = report(1, false);
    idle_thin[1].0.load = report(1, true);
    idle_thin[2].0.load = report(0, true);
    assert_eq!(
        scores(&warmup(0.25, 1), &now, &idle_thin),
        vec![0.0, 0.0, 1.0],
        "idle thin worker still diverts when holder has higher local load"
    );
}

#[test]
fn warmup_slice_counts_local_growth_in_effective_requests() {
    use std::num::NonZeroU32;

    let report = |running| {
        Some(LoadRow {
            running,
            queue_state: QueueState::COMPLETE,
            ..LoadRow::default()
        })
    };
    let mut pool = [sized(0, 8, 0, 64), sized(1, 8, 0, 0)];
    pool[0].0.load = report(10);
    pool[0].0.load_local_at_sample = NonZeroU32::new(9);
    pool[1].0.load = report(10);
    pool[1].0.load_local_at_sample = NonZeroU32::new(1);
    assert_eq!(
        scores(&warmup(1.0, 0), &facts(16), &pool),
        vec![1.0, 1.0],
        "thin worker with 8 post-sample local arrivals (eff 18) must not beat peer at eff 10"
    );
}

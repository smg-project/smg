//! The `warmup-slice` stage: the misses it slices to a worker with a thin
//! or young cache, and the hits it diverts to a thin one.

use super::*;

#[test]
fn one_thin_miss_in_a_period_goes_to_the_least_loaded_thin_worker() {
    let slice = warmup(0.25, 0);
    // Level 64 (the upper median of 64, 64, 0): the empty worker is thin;
    // nobody holds the request.
    let pool = [sized(0, 3, 0, 64), sized(1, 2, 0, 64), sized(2, 2, 0, 0)];
    let taken: Vec<bool> = (0..8)
        .map(|_| scores(&slice, &facts(16), &pool) == vec![0.0, 0.0, 1.0])
        .collect();
    assert_eq!(
        taken,
        vec![true, false, false, false, true, false, false, false]
    );
    // A settled fleet moves no counter and scores alike.
    let settled = [sized(0, 3, 0, 64), sized(1, 2, 0, 64)];
    assert_eq!(scores(&slice, &facts(16), &settled), vec![1.0, 1.0]);
    assert_eq!(slice.misses.load(Ordering::Relaxed), 8);
}

/// Two thin workers part by their requests in flight: a sliced miss
/// goes to the thin worker that holds the fewest.
#[test]
fn a_thin_miss_goes_to_the_thin_worker_with_the_fewest_requests() {
    let slice = warmup(0.25, 0);
    // Level 64 (the median of 64, 64, 64, 0, 0): rows 3 and 4 are thin,
    // and row 4 has the fewer requests.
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

/// A few-block hit on a long request is a miss for the slice: at most
/// four blocks held that cover less than half the request. A fifth
/// block, or half the request, is a hit the slice leaves alone.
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
    // Three of sixteen blocks: a miss, the thin worker takes it.
    assert_eq!(scores(&slice, &facts(16), &held(3)), vec![0.0, 0.0, 1.0]);
    // Five blocks: over the few-block bound, a hit.
    assert_eq!(scores(&slice, &facts(16), &held(5)), vec![1.0, 1.0, 1.0]);
    // Four of eight blocks cover half the request: a hit; three of
    // eight do not: a miss.
    assert_eq!(scores(&slice, &facts(8), &held(4)), vec![1.0, 1.0, 1.0]);
    assert_eq!(scores(&slice, &facts(8), &held(3)), vec![0.0, 0.0, 1.0]);
}

/// The host caps the hash list it sends: a request past the cap keeps
/// its token size, so a few-block match on it is not read as half of it.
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
    // Eight hashes of a sixteen-block request: four blocks are a
    // quarter of it, a miss; of the hashes alone they would read half.
    let mut capped = facts(8);
    capped.prompt_tokens = 16 * 16;
    assert_eq!(scores(&slice, &capped, &held(4)), vec![0.0, 0.0, 1.0]);
    assert_eq!(scores(&slice, &capped, &held(8)), vec![1.0, 1.0, 1.0]);
    // A text-kind request takes no turn, whatever blocks a host's column
    // states of it: the stage warms on token ids alone.
    let mut text = facts(8);
    text.hash_kind = HashKind::Text;
    (text.prompt_tokens, text.prompt_chars, text.prompt_bytes) = (0, 128, 256);
    assert_eq!(scores(&slice, &text, &held(4)), vec![1.0, 1.0, 1.0]);
}

/// A diverting hit reserves its thin worker on the lock turn that found
/// it eligible: the window is on the slot before the lock is let go.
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
    // No size fed (a fleet below the level that makes anyone thin), one
    // young worker: the age rule alone picks it on every miss at share 1.
    let mixed = [sized(0, 1, 0, 0), sized(1, 1, 0, 0), young];
    assert_eq!(scores(&slice, &facts(16), &mixed), vec![0.0, 0.0, 1.0]);
    // A hit (a deep match on another worker) is not sliced.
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
    // A deep hit on worker 0 (12 of 16 blocks); worker 2 is thin and idle.
    let pool = [sized(0, 2, 12, 64), sized(1, 1, 0, 64), sized(2, 0, 0, 0)];
    let mut now = facts(16);
    now.now_micros = 1_000;
    let diverted: Vec<bool> = (0..8)
        .map(|_| scores(&slice, &now, &pool) == vec![0.0, 0.0, 1.0])
        .collect();
    // A deep hit is due once a window of divert_every hits passed
    // without a shallow one: the fourth hit diverts, and the fourth
    // after it.
    assert_eq!(
        diverted,
        vec![false, false, false, true, false, false, false, true]
    );
    // Within the window a thin worker with a request in flight takes no
    // second hit; past the window it does.
    let busy = [sized(0, 2, 12, 64), sized(1, 1, 0, 64), sized(2, 1, 0, 0)];
    for _ in 0..8 {
        assert_eq!(scores(&slice, &now, &busy), vec![1.0, 1.0, 1.0]);
    }
    now.now_micros = 1_000 + DIVERT_WINDOW_MICROS;
    let later: Vec<bool> = (0..8)
        .map(|_| scores(&slice, &now, &busy) == vec![0.0, 0.0, 1.0])
        .collect();
    assert!(later.iter().any(|&d| d), "{later:?}");
    // A shallow hit (7 of 16: over the miss share, at most half) diverts
    // at divert_every hits.
    let fresh = warmup(0.25, 4);
    let shallow = [sized(0, 2, 7, 64), sized(1, 1, 0, 64), sized(2, 0, 0, 0)];
    let hits: Vec<bool> = (0..4)
        .map(|_| scores(&fresh, &now, &shallow) == vec![0.0, 0.0, 1.0])
        .collect();
    assert_eq!(hits, vec![false, false, false, true]);
    // The worker's window leaves with it.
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
    // The holder has nothing in flight; the thin worker has one: a deep
    // hit stays, a shallow one moves.
    let deep = [sized(0, 0, 12, 64), sized(1, 0, 0, 64), sized(2, 1, 0, 0)];
    let mut now = facts(16);
    now.now_micros = 5_000_000;
    for _ in 0..3 {
        assert_eq!(scores(&slice, &now, &deep), vec![1.0, 1.0, 1.0]);
    }
    let shallow = [sized(0, 0, 7, 64), sized(1, 0, 0, 64), sized(2, 1, 0, 0)];
    assert_eq!(scores(&slice, &now, &shallow), vec![0.0, 0.0, 1.0]);
    // A holder with more in flight than the thin worker gives its due
    // deep hit up: the holder's count is read as the thin worker's is.
    let busier = [sized(0, 4, 12, 64), sized(1, 0, 0, 64), sized(2, 1, 0, 0)];
    assert_eq!(scores(&warmup(0.25, 1), &now, &busier), vec![0.0, 0.0, 1.0]);
}

/// A thin worker among a deep hit's deepest holders recomputes nothing:
/// the due hit goes to it however busy it stands beside the other
/// holders, on either feed.
#[test]
fn a_thin_worker_among_the_deepest_holders_takes_a_due_hit_however_busy() {
    // Rows 0 and 2 hold the deepest match; row 2 is thin and the busier.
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

/// Two arms of the rule that tells who warms and who takes a miss: over a
/// column of no index size nobody warms, a young worker among old ones
/// neither, and a warming worker over the load gate takes no miss.
///
/// A column says nothing of its model's index. A list whose model's index
/// holds no block is on the classic policy's tree roads, and that policy
/// warms on its road of cache events alone: the roads part in
/// `select_worker_scanned`, and `warmup_slice` is called in
/// `select_worker_event_driven` alone
/// (`model_gateway/src/policies/cache_aware.rs`). A pair's side reads such
/// a column. The same young worker beside one worker that holds a block
/// takes every miss.
///
/// The corner, by name: a list whose workers hold no block while workers
/// outside it do reads as the column of no size. The classic policy is on
/// its road of cache events there and slices a miss to the young worker,
/// and the stage's pass over a column does not.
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
    // A pair's side under an index that holds no block, and the corner:
    // one column for both.
    let unfed = [sized(0, 1, 0, 0), sized(1, 1, 0, 0), young];
    let slice = warmup(1.0, 0);
    assert_eq!(scores(&slice, &facts(16), &unfed), vec![1.0, 1.0, 1.0]);
    assert_eq!(slice.misses.load(Ordering::Relaxed), 0, "no counter moves");
    // One worker of the list holds a block: the young one takes the miss.
    let fed = [sized(0, 1, 0, 1), sized(1, 1, 0, 0), young];
    assert_eq!(
        scores(&warmup(1.0, 0), &facts(16), &fed),
        vec![0.0, 0.0, 1.0]
    );
    // One thin worker beside nine warm ones: level with them it takes
    // the miss alone, far over the load gate it takes none.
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

/// A host that names no warming row ruled that nobody warms: the stage
/// is neutral before any counter moves, hit or miss.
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

/// A request that gives no token ids takes no turn and moves no counter:
/// one hashed by its text, and one that states no prompt, neither a size
/// nor a block. The stage tells a miss by the blocks the index's events
/// state, and such a request states none on any row: it would be a miss
/// whatever was sent. Token ids under one block state their size and keep
/// their turn. A column and the rows a host named answer alike.
///
/// The classic policy sends a request with no token ids to its string
/// tree, with an empty text where it states no prompt, and calls its
/// warm-up on its road of cache events alone. Token ids under one block
/// are a miss it slices there (`select_worker_scanned` and
/// `select_worker_event_driven` in
/// `model_gateway/src/policies/cache_aware.rs`).
#[test]
fn a_request_with_no_token_ids_takes_no_turn_and_moves_no_counter() {
    // Level 64: the empty worker is thin, and nobody holds the request.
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
    // Token ids, of whole blocks and under one block: a miss the slice
    // takes, each.
    let short = RequestFacts {
        prompt_tokens: 5,
        ..facts(0)
    };
    for request in [&facts(16), &short] {
        assert_eq!(scores(&slice, request, &pool), vec![0.0, 0.0, 1.0]);
    }
    assert_eq!(moved(&slice), (2, 0));
}

/// A hit the slice diverts behind a draw reads the rows named as the
/// walk of a whole read asked in that order reads them: its holders'
/// load, its warming rows and a busy warming row's entry, and the two
/// divert to the same row. That a read behind a draw keeps no cursor is
/// the feed's own case.
#[test]
fn behind_a_draw_a_diverted_hit_reads_the_rows_named_as_a_whole_read_does() {
    // Rows 1 and 4 hold the request deep. Of the thin rows 3 and 0 are
    // busier than the holders, so the entry of each is read, and row 2
    // takes the hit.
    let pool: Vec<Held> = (0..)
        .zip([6, 5, 1, 6, 5, 1])
        .map(|(row, busy)| candidate(row, busy, 0))
        .collect();
    let pool = rows(&pool);
    // A draw's order: each of the three reads meets a row behind the
    // one before it.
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
        // A stage of its own a read: a diversion reserves its row's
        // window. Its first hit is due.
        warmup(0.25, 1).score(&facts, &pool, &order, &mut out);
        out
    });
    assert_eq!(by_walk, [0.0, 0.0, 0.0, 0.0, 0.0, 1.0]);
    assert_eq!(by_search, by_walk);
}

/// A host that names a pool's warming rows enters the stage's own
/// ruling: for fleets of every kind the rows it is handed, and the bit,
/// are what the stage's pass rules over a column of the same sizes and
/// ages, but over a pool of no size; a young row leaves the rows named
/// with its window; and a parameter of the stage moves the rows named.
#[test]
fn a_host_that_names_warming_rows_enters_the_stages_own_ruling() {
    const NOW: u64 = 600_000_000;
    let stage = warmup(0.25, 8);
    let rule = stage.warm_up_rule().expect("the stage rules who warms");
    // A row: its index size and how many seconds ago it was admitted.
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
    // The rows a host names at `now` from the ruling's entry at `read`.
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
    // The fleets hold each kind: the thin, the young, and nobody.
    assert_eq!(seen[0], (vec![2], true));
    assert_eq!(seen[2], (vec![1, 3], false));
    assert_eq!(seen[3], (vec![], false));
    // The two part over a pool of no size, one young among old. The
    // ruling a host is handed names the young row, and the stage's pass
    // over a column of the same sizes and ages rules nobody: a column
    // says nothing of its model's index, where a host asks the ruling
    // only while its index holds a block.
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
    // A young row is named until its window ends: sixty seconds from its
    // admission.
    assert_eq!(named_by(&rule, fleets[2], 639_999_999).0, vec![1, 3]);
    assert_eq!(named_by(&rule, fleets[2], 640_000_000).0, vec![1]);
    // The rows of one entry stand for every later instant while the
    // sizes do: read then, they are the ruling's own of that instant.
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
    // A fleet that is all young names nobody until its first row is
    // young no more, then the rest, each until its own end.
    let all_young = |later: u64| read_at(&rule, fleets[3], NOW, NOW + later).0;
    assert_eq!(all_young(29_999_999), Vec::<u32>::new());
    assert_eq!(all_young(30_000_000), vec![0, 1]);
    assert_eq!(all_young(40_000_000), vec![0]);
    assert_eq!(all_young(50_000_000), Vec::<u32>::new());
    // A parameter of the stage moves the rows named.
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

/// A warming worker busier than any kept peer takes no miss and leaves the miss counter still.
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

/// Warming workers tied at the pool's minimum load share misses uniformly while busier ones take none.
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

/// Under the cache_aware preset a busy thin worker takes no miss while peers are idle, warms once idle, and never overrides a hit on an idle holder.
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

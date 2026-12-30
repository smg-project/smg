use super::*;

/// What the case is, each worker's usage in permille and blocks held, and the scores.
type Case<'a> = (&'a str, &'a [(u16, u32)], &'a [f32]);

fn limits(ceiling: Option<f32>, spread: Option<f32>) -> KvPressureParams {
    KvPressureParams {
        spread,
        ceiling,
        ..KvPressureParams::default()
    }
}

fn limited(params: &PrefixAffinityParams, kv: &KvPressureParams) -> PrefixAffinity<true> {
    PrefixAffinity::tempered(params, Gates::of(Some(params), Some(kv), Some(16)))
}

fn pool(rows: &[(u16, u32)]) -> Vec<Held> {
    (0..)
        .zip(rows)
        .map(|(position, &(usage, blocks))| reporting(position, 0, blocks, usage))
        .collect()
}

/// The scores by each way a request's holders reach the stage: a column, the holders named, the
/// same behind a draw, a front of either, and under a decay.
fn every_way(kv: &KvPressureParams, held: &[Held]) -> [Vec<f32>; 6] {
    let plain = PrefixAffinityParams::default();
    let decayed = PrefixAffinityParams {
        decay: Some(1.0),
        ..PrefixAffinityParams::default()
    };
    let holders: Vec<AffinityHolder> = held
        .iter()
        .filter(|(_, facts)| facts.overlap_blocks > 0)
        .map(|(row, facts)| holder(row.position, facts.overlap_blocks))
        .collect();
    let whole = named(&holders, &[], false);
    let drawn = AffinityRows {
        mean_in_flight: Some(0.0),
        ..whole
    };
    let (stage, rows, column) = (limited(&plain, kv), rows(held), column(held));
    let front = |facts: RequestFacts<'_>| {
        let kept = kept(rows.len() as u32);
        let mut out = vec![0.0; rows.len()];
        stage.score_front(&facts, &rows, &kept, &kept, &mut out);
        out
    };
    [
        scores(&stage, &facts(16), held),
        scores_named(&stage, &facts(16), &rows, whole),
        scores_named(&stage, &facts(16), &rows, drawn),
        front(RequestFacts {
            affinity: &column,
            ..facts(16)
        }),
        front(RequestFacts {
            named: Some(whole),
            ..facts(16)
        }),
        scores(&limited(&decayed, kv), &facts(16), held),
    ]
}

#[test]
fn only_a_request_whose_leading_holder_is_past_a_limit_is_left_to_load() {
    let ceiling = || limits(Some(0.82), None);
    let spread = || limits(None, Some(0.25));
    let both = || limits(Some(0.82), Some(0.25));
    let cases: [(&[KvPressureParams], Case<'_>); 9] = [
        (
            &[ceiling(), spread(), both()],
            (
                "a hot worker holds nothing",
                &[(900, 0), (400, 8), (400, 0)],
                &[0.5, 1.0, 0.5],
            ),
        ),
        (
            &[ceiling(), spread(), both()],
            (
                "the one holder is hot",
                &[(900, 8), (400, 0), (400, 0)],
                &[1.0; 3],
            ),
        ),
        (
            &[ceiling(), spread(), both()],
            (
                "one of two holders is hot",
                &[(900, 8), (400, 8), (400, 0)],
                &[1.0; 3],
            ),
        ),
        (
            &[ceiling(), spread(), both()],
            (
                "a hot holder is the shallower",
                &[(900, 8), (400, 12), (400, 0)],
                &[0.5, 1.0, 0.5],
            ),
        ),
        (
            &[ceiling(), spread(), both()],
            (
                "all but one are hot and all hold the system prompt",
                &[(900, 8), (900, 8), (900, 8), (50, 8)],
                &[1.0; 4],
            ),
        ),
        (
            &[ceiling(), spread(), both()],
            (
                "all but one are hot and nobody holds the text",
                &[(900, 0), (900, 0), (900, 0), (50, 0)],
                &[0.5; 4],
            ),
        ),
        (
            &[ceiling(), spread(), both()],
            (
                "all but one are hot and that one holds its own",
                &[(900, 8), (900, 8), (900, 8), (50, 12)],
                &[0.5, 0.5, 0.5, 1.0],
            ),
        ),
        (
            &[spread(), both()],
            (
                "under the ceiling, far above the coldest",
                &[(400, 8), (400, 0), (50, 0)],
                &[1.0; 3],
            ),
        ),
        (
            &[ceiling()],
            (
                "the same with the ceiling alone",
                &[(400, 8), (400, 0), (50, 0)],
                &[1.0, 0.5, 0.5],
            ),
        ),
    ];
    for (limits, (case, rows, want)) in cases {
        for kv in limits {
            for got in every_way(kv, &pool(rows)) {
                assert_eq!(got, want, "{case}, {kv:?}");
            }
        }
    }
}

#[test]
fn a_followed_trees_holders_yield_by_the_same_limits() {
    let rows = rows(&pool(&[(900, 0), (400, 0), (400, 0)]));
    let (both, cool) = ([holder(0, 8), holder(1, 8)], [holder(1, 8)]);
    for kv in [limits(Some(0.82), None), limits(None, Some(0.25))] {
        let stage = limited(&PrefixAffinityParams::default(), &kv);
        let scored = |holders: &[AffinityHolder]| {
            let tree = AffinityRows {
                tree: Some(TreeMatch::new(8, 16)),
                ..named(holders, &[], false)
            };
            scores_named(&stage, &facts(16), &rows, tree)
        };
        assert_eq!(scored(&both), [1.0; 3]);
        assert_eq!(scored(&cool), [0.5, 1.0, 0.5]);
    }
}

#[test]
fn a_hot_runner_up_of_a_proportional_stage_changes_nothing() {
    let params = PrefixAffinityParams {
        proportional: Some(true),
        ..PrefixAffinityParams::default()
    };
    let stage = limited(&params, &limits(Some(0.82), None));
    let scored = |rows: &[(u16, u32)]| scores(&stage, &facts(16), &pool(rows));
    assert_eq!(scored(&[(900, 8), (400, 16), (400, 0)]), [0.75, 1.0, 0.5]);
    assert_eq!(scored(&[(400, 8), (900, 16), (400, 0)]), [1.0; 3]);
}

/// Requests, blocks of the match, blocks indexed and usage in permille, a worker each.
fn cached(rows: &[(u32, u32, u32, u16)]) -> Vec<Held> {
    (0..)
        .zip(rows)
        .map(|(position, &(requests, matched, indexed, usage))| {
            let (row, held) = sized(position, requests, matched, indexed);
            let load = reporting(position, requests, matched, usage).0.load;
            (Candidate { load, ..row }, held)
        })
        .collect()
}

fn slicing(share: f32, divert_every: u64) -> WarmupSlice {
    let params = WarmupSliceParams {
        share: Some(share),
        divert_every: Some(divert_every),
        blocks: Some(8),
        ..WarmupSliceParams::default()
    };
    let kv = limits(Some(0.82), Some(0.25));
    WarmupSlice::new(&params, Gates::of(None, Some(&kv), Some(16)))
}

#[test]
fn a_hot_worker_neither_ends_warm_up_nor_takes_its_share() {
    let slice = slicing(1.0, 0);
    let miss = |hot: (u32, u32, u32, u16), warming: u16| {
        let rows = [hot, (1, 0, 64, 300), (1, 0, 0, warming)];
        scores(&slice, &facts(16), &cached(&rows))
    };
    let warmed = [0.0, 0.0, 1.0];
    assert_eq!(miss((1, 0, 64, 900), 300), warmed);
    assert_eq!(miss((0, 0, 64, 900), 300), warmed, "the fewest requests");
    assert_eq!(miss((0, 0, 64, 300), 300), [1.0; 3], "a cool one with less");
    assert_eq!(
        miss((1, 0, 64, 300), 900),
        [1.0; 3],
        "the warming one is hot"
    );
}

#[test]
fn a_divert_reads_neither_a_hot_holder_nor_a_hot_thin_worker() {
    let diverted = |rows: [(u32, u32, u32, u16); 3]| {
        let slice = slicing(0.25, 1);
        let taken = [(); 2].map(|()| scores(&slice, &facts(16), &cached(&rows)));
        assert!(taken
            .iter()
            .all(|s| *s == [1.0; 3] || *s == [0.0, 0.0, 1.0]));
        taken.iter().any(|scored| scored[0] == 0.0)
    };
    let thin = (5, 0, 0, 300);
    let deep = (10, 12, 64, 300);
    assert!(diverted([deep, (8, 12, 64, 300), thin]));
    assert!(!diverted([deep, (0, 12, 64, 300), thin]), "an idle holder");
    assert!(diverted([deep, (0, 12, 64, 900), thin]), "idle, but hot");
    assert!(
        !diverted([(10, 12, 64, 900), (0, 10, 64, 300), thin]),
        "hot and deepest"
    );
    assert!(
        !diverted([deep, (8, 12, 64, 300), (5, 0, 0, 900)]),
        "a hot thin one"
    );
}

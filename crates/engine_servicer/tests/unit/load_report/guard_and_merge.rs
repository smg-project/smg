use engine_zmq_client::{
    mock_engine::default_ready_response, protocol::handshake::EngineCoreReadyResponse, EngineId,
};

use super::*;

fn snapshot_row(dp_rank: i32, running: i32, waiting: i32, usage: f64) -> SchedulerLoadSnapshot {
    SchedulerLoadSnapshot {
        dp_rank,
        num_running_reqs: running,
        num_waiting_reqs: waiting,
        token_usage: usage,
        ..Default::default()
    }
}

fn engine_with(index: Option<u32>, dp_rank: u32, max_num_seqs: u64) -> ConnectedEngine {
    let engine_id = match index {
        Some(i) => EngineId::from_engine_index(i),
        None => EngineId::from(format!("opaque-{dp_rank}-{max_num_seqs}").into_bytes()),
    };
    ConnectedEngine {
        engine_id,
        ready_response: EngineCoreReadyResponse {
            data_parallel_rank: dp_rank,
            max_num_seqs,
            ..default_ready_response()
        },
    }
}

#[test]
fn rank_windows_with_zero_width_does_not_divide_by_zero() {
    let engines = [
        engine_with(Some(0), 0, 48),
        engine_with(Some(1), 1, 0),
        engine_with(None, 2, 32),
    ];
    assert_eq!(
        rank_windows(&engines, 64, 0),
        BTreeMap::from([(0, 64), (1, 64), (2, 64)])
    );
    assert_eq!(
        rank_windows(&engines, 0, 0),
        BTreeMap::from([(0, 48), (1, 0), (2, 32)])
    );
    assert_eq!(rank_windows(&engines, 64, 0), rank_windows(&engines, 64, 1));
    assert_eq!(rank_windows(&engines, 0, 0), rank_windows(&engines, 0, 1));
}

#[test]
fn mean_and_aggregate_filter_non_finite_while_preserving_per_rank_usage() {
    for bad in [f64::NAN, -f64::NAN] {
        let figures = RankFigures::of(&snapshot_row(0, 2, 3, bad), 1_000);
        assert!(figures.usage.is_nan());
        assert_eq!(figures.used_tokens, 0);
        assert_eq!((figures.running, figures.waiting, figures.total), (2, 3, 5));
    }
    let neg_inf = RankFigures::of(&snapshot_row(0, 2, 3, f64::NEG_INFINITY), 1_000);
    assert_eq!(neg_inf.usage, f64::NEG_INFINITY);
    assert_eq!(neg_inf.used_tokens, 0);

    let pos_inf = RankFigures::of(&snapshot_row(0, 2, 3, f64::INFINITY), 1_000);
    assert_eq!(pos_inf.usage, f64::INFINITY);
    assert_eq!(pos_inf.used_tokens, i32::MAX);
    assert_eq!((pos_inf.running, pos_inf.waiting, pos_inf.total), (2, 3, 5));
    let pos_inf_zero_cap = RankFigures::of(&snapshot_row(0, 2, 3, f64::INFINITY), 0);
    assert_eq!(pos_inf_zero_cap.usage, f64::INFINITY);
    assert_eq!(pos_inf_zero_cap.used_tokens, 0);

    assert_eq!(mean([1.0, f64::NAN, 3.0].into_iter()), 2.0);
    assert_eq!(
        mean([f64::INFINITY, 4.0, f64::NEG_INFINITY, 8.0].into_iter()),
        6.0
    );
    assert_eq!(
        mean([f64::NAN, f64::INFINITY, f64::NEG_INFINITY].into_iter()),
        0.0
    );
    assert_eq!(mean([f64::MAX, f64::MAX].into_iter()), 0.0);

    let mixed = Aggregate::of([
        RankLoad {
            running: 2,
            waiting: 1,
            usage: f64::NAN,
        },
        RankLoad {
            running: 3,
            waiting: 4,
            usage: 0.6,
        },
        RankLoad {
            running: 1,
            waiting: 0,
            usage: f64::INFINITY,
        },
    ]);
    assert_eq!((mixed.running, mixed.waiting, mixed.total), (6, 5, 11));
    assert_eq!(mixed.avg_usage, 0.6);

    let all_bad = Aggregate::of([
        RankLoad {
            running: 1,
            waiting: 0,
            usage: f64::NAN,
        },
        RankLoad {
            running: 2,
            waiting: 1,
            usage: f64::NEG_INFINITY,
        },
    ]);
    assert_eq!((all_bad.running, all_bad.waiting, all_bad.total), (3, 1, 4));
    assert_eq!(all_bad.avg_usage, 0.0);

    let overflow_sum = Aggregate::of([
        RankLoad {
            running: 1,
            waiting: 0,
            usage: f64::MAX,
        },
        RankLoad {
            running: 1,
            waiting: 0,
            usage: f64::MAX,
        },
    ]);
    assert_eq!(overflow_sum.avg_usage, 0.0);

    // `Aggregate.avg_usage` and `mean` over emitted row usages both filter non-finite values
    // identically while keeping unreported idle ranks (`0.0`) in the denominator.
    let (rows, agg) = rank_entries(
        vec![
            snapshot_row(0, 2, 1, f64::NAN),
            snapshot_row(2, 4, 0, 0.6),
            snapshot_row(3, 1, 1, f64::INFINITY),
        ],
        |_| 1_000,
        &[0, 1, 2, 3],
        None,
        |_, f| (f.dp_rank, f.usage, f.used_tokens, false),
        |r, _| (r, 0.0, 0, true),
    );
    assert_eq!(rows.len(), 4);
    assert_eq!((rows[0].0, rows[0].2, rows[0].3), (0, 0, false));
    assert!(rows[0].1.is_nan());
    assert_eq!(rows[1], (1, 0.0, 0, true));
    assert_eq!(rows[2], (2, 0.6, 600, false));
    assert_eq!(rows[3], (3, f64::INFINITY, i32::MAX, false));
    assert_eq!((agg.running, agg.waiting, agg.total), (7, 2, 9));
    let row_mean = mean(rows.iter().map(|&(_, u, _, _)| u));
    assert!((agg.avg_usage - 0.3).abs() < 1e-12, "got {}", agg.avg_usage);
    assert!((agg.avg_usage - row_mean).abs() < 1e-12);
}

#[test]
fn rank_entries_verified_preserves_siblings_and_explicit_active_usage() {
    // Unpinned multi-rank poll `[0.5, +Inf]`: coverage stays verified so healthy sibling rank 0
    // keeps its verified `0.5` / 500-token reading, while rank 1's raw `+Inf` lets downstream
    // per-rank consumers reject active-KV booking and keep the overload veto.
    let sibling_bad = WorkerLoadResponse {
        dp_rank_count: 2,
        dp_rank_count_unverified: false,
        loads: vec![
            snapshot_row(0, 1, 0, 0.5),
            snapshot_row(1, 2, 0, f64::INFINITY),
        ],
        ..Default::default()
    };
    let (rows, agg, unpinned_verified) = rank_entries_verified(
        sibling_bad,
        |_| 1_000,
        &[0, 1],
        None,
        |_, f| (f.dp_rank, f.usage, f.used_tokens),
        |r, _| (r, 0.0, 0),
    );
    assert!(
        unpinned_verified,
        "one non-finite sibling must not invalidate rank coverage for healthy siblings"
    );
    assert_eq!(rows, vec![(0, 0.5, 500), (1, f64::INFINITY, i32::MAX)]);
    assert_eq!(agg.avg_usage, 0.5);
    assert_eq!(agg.avg_usage, mean(rows.iter().map(|&(_, u, _)| u)));

    // Confirmed-idle rank with explicit `active_token_usage = Some(0.0)` and non-finite fallback
    // `token_usage = NaN` stays verified and forwards `active_token_usage` intact.
    let mut idle_explicit = snapshot_row(0, 0, 0, f64::NAN);
    idle_explicit.active_token_usage = Some(0.0);
    let resp = WorkerLoadResponse {
        dp_rank_count: 1,
        dp_rank_count_unverified: false,
        loads: vec![idle_explicit],
        ..Default::default()
    };
    for dp_rank in [None, Some(0)] {
        let (rows, agg, verified) = rank_entries_verified(
            resp.clone(),
            |_| 1_000,
            &[0],
            dp_rank,
            |l, f| (l.active_token_usage, f.usage),
            |_, _| (None, 0.0),
        );
        assert!(verified, "explicit active_token_usage must stay verified");
        assert_eq!(rows.len(), 1);
        assert_eq!(rows[0].0, Some(0.0));
        assert!(rows[0].1.is_nan());
        assert_eq!(agg.avg_usage, 0.0);
    }
}

#[derive(Clone, Debug, PartialEq)]
struct Row {
    rank: i32,
    running: i32,
    waiting: i32,
    cap: i32,
    usage: f64,
    placeholder: bool,
}

fn reference_rank_entries(
    snapshot: &[SchedulerLoadSnapshot],
    ranks: &[i32],
    dp_rank: Option<i32>,
) -> (Vec<Row>, (i32, i32, i32, f64)) {
    let asked = |r: i32| dp_rank.is_none_or(|w| w == r);
    let cap = |r: i32| (r + 1) * 100;
    let mut rows: Vec<(i32, Row)> = Vec::new();
    let mut seen: Vec<i32> = Vec::new();
    let (mut running, mut waiting, mut usage_sum, mut usage_count) =
        (0_i32, 0_i32, 0.0_f64, 0_usize);
    for load in snapshot.iter().filter(|l| asked(l.dp_rank)) {
        let f = RankFigures::of(load, cap(load.dp_rank));
        running = running.saturating_add(f.running);
        waiting = waiting.saturating_add(f.waiting);
        if f.usage.is_finite() {
            usage_sum += f.usage;
            usage_count += 1;
        }
        seen.push(f.dp_rank);
        rows.push((
            f.dp_rank,
            Row {
                rank: f.dp_rank,
                running: f.running,
                waiting: f.waiting,
                cap: f.max_total_num_tokens,
                usage: f.usage,
                placeholder: false,
            },
        ));
    }
    for &r in ranks.iter().filter(|&&r| asked(r) && !seen.contains(&r)) {
        usage_count += 1;
        rows.push((
            r,
            Row {
                rank: r,
                running: 0,
                waiting: 0,
                cap: cap(r),
                usage: 0.0,
                placeholder: true,
            },
        ));
    }
    rows.sort_by_key(|(r, _)| *r);
    let avg = if usage_count == 0 || !usage_sum.is_finite() {
        0.0
    } else {
        usage_sum / usage_count as f64
    };
    (
        rows.into_iter().map(|(_, row)| row).collect(),
        (running, waiting, running.saturating_add(waiting), avg),
    )
}

#[test]
fn rank_entries_matches_reference_across_edge_cases_and_large_rank_counts() {
    let cases: Vec<(Vec<SchedulerLoadSnapshot>, Vec<i32>, Option<i32>)> = vec![
        // Empty
        (vec![], vec![], None),
        // Single rank reported & unreported
        (vec![snapshot_row(0, 5, 2, 0.4)], vec![0], None),
        (vec![], vec![0], None),
        (vec![], vec![0], Some(0)),
        (vec![], vec![0], Some(1)),
        // Duplicate reported rank preserves stable order; out-of-order + duplicate managed ranks
        (
            vec![
                snapshot_row(2, 10, 1, 0.5),
                snapshot_row(2, 20, 2, 0.75),
                snapshot_row(-1, 3, 0, 0.25),
            ],
            vec![3, 1, 1, 0, 2, 2],
            None,
        ),
        // Unmanaged rank both below and above managed ranks
        (
            vec![snapshot_row(0, 1, 0, 0.2), snapshot_row(5, 2, 1, 0.8)],
            vec![1, 3],
            None,
        ),
        // Pinned dp_rank on reported, unreported, and duplicate managed rank
        (
            vec![snapshot_row(0, 1, 0, 0.2), snapshot_row(2, 3, 1, 0.6)],
            vec![2, 1, 1, 0],
            Some(1),
        ),
        (
            vec![snapshot_row(0, 1, 0, 0.2), snapshot_row(2, 3, 1, 0.6)],
            vec![2, 1, 0],
            Some(2),
        ),
    ];

    for (snapshot, ranks, dp_rank) in cases {
        let (exp_rows, exp_agg) = reference_rank_entries(&snapshot, &ranks, dp_rank);
        let (got_rows, got_agg) = rank_entries(
            snapshot,
            |r| (r + 1) * 100,
            &ranks,
            dp_rank,
            |_, f| Row {
                rank: f.dp_rank,
                running: f.running,
                waiting: f.waiting,
                cap: f.max_total_num_tokens,
                usage: f.usage,
                placeholder: false,
            },
            |r, cap| Row {
                rank: r,
                running: 0,
                waiting: 0,
                cap,
                usage: 0.0,
                placeholder: true,
            },
        );
        assert_eq!(got_rows, exp_rows);
        assert_eq!(
            (got_agg.running, got_agg.waiting, got_agg.total),
            (exp_agg.0, exp_agg.1, exp_agg.2)
        );
        assert!(
            (got_agg.avg_usage - exp_agg.3).abs() < 1e-12,
            "got {} expected {}",
            got_agg.avg_usage,
            exp_agg.3
        );
    }

    // Large 512-rank multi-rank polls: both already-sorted (sort-skip fast path) and reversed.
    let large_ranks: Vec<i32> = (0..512).collect();
    let large_sorted: Vec<SchedulerLoadSnapshot> = (0..512)
        .filter(|r| r % 5 != 0)
        .map(|r| snapshot_row(r, r % 7, r % 3, f64::from(r % 10) / 10.0))
        .collect();
    let mut large_reversed = large_sorted.clone();
    large_reversed.reverse();
    for large_snap in [large_sorted, large_reversed] {
        let (exp_rows, exp_agg) = reference_rank_entries(&large_snap, &large_ranks, None);
        let (got_rows, got_agg) = rank_entries(
            large_snap,
            |r| (r + 1) * 100,
            &large_ranks,
            None,
            |_, f| Row {
                rank: f.dp_rank,
                running: f.running,
                waiting: f.waiting,
                cap: f.max_total_num_tokens,
                usage: f.usage,
                placeholder: false,
            },
            |r, cap| Row {
                rank: r,
                running: 0,
                waiting: 0,
                cap,
                usage: 0.0,
                placeholder: true,
            },
        );
        assert_eq!(got_rows, exp_rows);
        assert_eq!(
            (got_agg.running, got_agg.waiting, got_agg.total),
            (exp_agg.0, exp_agg.1, exp_agg.2)
        );
        assert!((got_agg.avg_usage - exp_agg.3).abs() < 1e-12);
    }
}

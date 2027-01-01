use super::*;
use crate::load::signals::{SignalCell, SignalCells, SignalColumn};

#[test]
fn score_costs_overflowing_span_preserves_exact_normalized_order() {
    let mut out = [0.0f32; 4];
    score_costs(&mut out, CostMargin::default(), |i| {
        [-1e308, 0.0, 0.5e308, 1e308][i]
    });
    assert_eq!(out, [1.0, 0.5, 0.25, 0.0]);

    let mut extremes = [0.0f32; 3];
    score_costs(&mut extremes, CostMargin::default(), |i| {
        [-f64::MAX, 0.0, f64::MAX][i]
    });
    assert_eq!(extremes, [1.0, 0.5, 0.0]);

    let mut with_margin = [0.0f32; 4];
    score_costs(
        &mut with_margin,
        CostMargin {
            absolute: 0.0,
            relative: 0.1,
        },
        |i| [-1e308, -0.9e308, 0.0, 1e308][i],
    );
    assert_eq!(with_margin, [1.0, 1.0, 0.5, 0.0]);

    let mut normal = [0.0f32; 3];
    score_costs(&mut normal, CostMargin::default(), |i| {
        [10.0, 20.0, 30.0][i]
    });
    assert_eq!(normal, [1.0, 0.5, 0.0]);

    // Near-tie rounding to 1.0f32 stays strictly below 1.0 (1.0_f32.next_down()).
    let mut near_tie = [0.0f32; 3];
    score_costs(&mut near_tie, CostMargin::default(), |i| {
        [0.0, 1e-12, 1.0][i]
    });
    assert_eq!(near_tie, [1.0, 1.0_f32.next_down(), 0.0]);

    let mut tied = [0.0f32; 2];
    score_costs(&mut tied, CostMargin::default(), |_| 5.0);
    assert_eq!(tied, [1.0, 1.0]);
}

#[test]
fn least_cost_signals_maps_overflow_pos_inf_neg_inf_and_nan_to_zero() {
    const NOW: u64 = 1_000_000;
    let col0 = SignalColumn::new("s", "a", 0, None);
    let col1 = SignalColumn::new("s", "b", 1, None);
    let fresh = |v: f64| SignalCell::of(v, NOW);

    {
        let scorer = LeastCostSignals::new(
            LeastCost::new(Box::new([]), CostMargin::default(), None),
            None,
            Box::new([(col0.clone(), 1e10)]),
        );
        let pool = [
            candidate(0, 0),
            candidate(1, 0),
            candidate(2, 0),
            candidate(3, 0),
        ];
        let cells = SignalCells::new(vec![fresh(10.0), fresh(20.0), fresh(30.0), fresh(1e300)], 1);
        let facts = RequestFacts {
            now_micros: NOW,
            signal_cells: Some(&cells),
            ..RequestFacts::default()
        };
        let mut out = [0.0f32; 4];
        scorer.score(&facts, &pool, &kept(4), &mut out);
        assert_eq!(out, [1.0, 0.5, 0.0, 0.0]);
    }

    {
        let scorer = LeastCostSignals::new(
            LeastCost::new(Box::new([]), CostMargin::default(), None),
            None,
            Box::new([(col0.clone(), 1e10)]),
        );
        let pool = [candidate(0, 0), candidate(1, 0)];
        let cells = SignalCells::new(vec![fresh(10.0), fresh(1e300)], 1);
        let facts = RequestFacts {
            now_micros: NOW,
            signal_cells: Some(&cells),
            ..RequestFacts::default()
        };
        let mut out = [0.0f32; 2];
        scorer.score(&facts, &pool, &kept(2), &mut out);
        assert_eq!(out, [1.0, 0.0]);
    }

    {
        let scorer = LeastCostSignals::new(
            LeastCost::new(Box::new([]), CostMargin::default(), None),
            None,
            Box::new([(col0.clone(), -1e10)]),
        );
        let pool = [candidate(0, 0), candidate(1, 0), candidate(2, 0)];
        let cells = SignalCells::new(vec![fresh(20.0), fresh(10.0), fresh(1e300)], 1);
        let facts = RequestFacts {
            now_micros: NOW,
            signal_cells: Some(&cells),
            ..RequestFacts::default()
        };
        let mut out = [0.0f32; 3];
        scorer.score(&facts, &pool, &kept(3), &mut out);
        assert_eq!(out, [1.0, 0.0, 0.0]);
    }

    // NaN from (+Inf) + (-Inf) with multiple finite peers and with a single finite peer (span == 0).
    {
        let scorer = LeastCostSignals::new(
            LeastCost::new(Box::new([]), CostMargin::default(), None),
            None,
            Box::new([(col0.clone(), 1e10), (col1.clone(), -1e10)]),
        );
        let pool = [candidate(0, 0), candidate(1, 0), candidate(2, 0)];
        let cells = SignalCells::new(
            vec![
                fresh(10.0),
                fresh(0.0),
                fresh(20.0),
                fresh(0.0),
                fresh(1e300),
                fresh(1e300),
            ],
            2,
        );
        let facts = RequestFacts {
            now_micros: NOW,
            signal_cells: Some(&cells),
            ..RequestFacts::default()
        };
        let mut out = [0.0f32; 3];
        scorer.score(&facts, &pool, &kept(3), &mut out);
        assert_eq!(out, [1.0, 0.0, 0.0]);
    }

    {
        let scorer = LeastCostSignals::new(
            LeastCost::new(Box::new([]), CostMargin::default(), None),
            None,
            Box::new([(col0, 1e10), (col1, -1e10)]),
        );
        let pool = [candidate(0, 0), candidate(1, 0)];
        let cells = SignalCells::new(vec![fresh(10.0), fresh(0.0), fresh(1e300), fresh(1e300)], 2);
        let facts = RequestFacts {
            now_micros: NOW,
            signal_cells: Some(&cells),
            ..RequestFacts::default()
        };
        let mut out = [0.0f32; 2];
        scorer.score(&facts, &pool, &kept(2), &mut out);
        assert_eq!(out, [1.0, 0.0]);
    }
}

#[test]
fn write_cost_scores_all_non_finite_and_mixed_overflowing_span_never_promote_invalid_rows() {
    let score_raw = |values: &[f64]| -> Vec<f32> {
        let costs: Vec<RowCost> = values.iter().copied().map(RowCost::Sum).collect();
        let mut bounds = CostBounds::EMPTY;
        for &v in values {
            bounds.include(v);
        }
        let mut out = vec![-1.0f32; values.len()];
        write_cost_scores(&mut out, CostMargin::default(), &costs, bounds);
        out
    };

    assert_eq!(score_raw(&[f64::INFINITY, f64::INFINITY]), [0.0, 0.0]);
    assert_eq!(score_raw(&[f64::NEG_INFINITY, f64::NAN]), [0.0, 0.0]);
    assert_eq!(score_raw(&[f64::NAN, f64::NAN]), [0.0, 0.0]);
    assert_eq!(
        score_raw(&[f64::INFINITY, f64::NEG_INFINITY, f64::NAN]),
        [0.0, 0.0, 0.0]
    );

    let mixed = score_raw(&[
        -1e308,
        0.0,
        0.5e308,
        1e308,
        f64::INFINITY,
        f64::NEG_INFINITY,
        f64::NAN,
    ]);
    assert_eq!(mixed, [1.0, 0.5, 0.25, 0.0, 0.0, 0.0, 0.0]);

    // Non-zero absolute margin on the non-finite slow path keeps rows within margin tied at 1.0.
    let abs_costs = [
        RowCost::Sum(10.0),
        RowCost::Sum(12.0),
        RowCost::Sum(20.0),
        RowCost::Sum(f64::INFINITY),
    ];
    let mut abs_bounds = CostBounds::EMPTY;
    for &c in &abs_costs {
        abs_bounds.include(c.value());
    }
    let mut abs_out = [0.0f32; 4];
    write_cost_scores(
        &mut abs_out,
        CostMargin {
            absolute: 2.0,
            relative: 0.0,
        },
        &abs_costs,
        abs_bounds,
    );
    assert_eq!(abs_out, [1.0, 1.0, 0.0, 0.0]);

    let stage = LeastCost::new(
        Box::new([]),
        CostMargin::default(),
        Some(Unreported::OverLeast { request_cost: 5.0 }),
    );
    let mut costs = [RowCost::Sum(f64::INFINITY), RowCost::OverLeast(5.0)];
    let mut bounds = CostBounds::EMPTY;
    bounds.include(f64::INFINITY);
    let mut out = [0.0f32; 2];
    stage.price_and_score(&mut out, &mut costs, bounds, true);
    assert_eq!(out, [0.0, 1.0]);

    // A -Inf reported row leaves the OverLeast baseline at the least finite cost.
    let mut costs = [
        RowCost::Sum(f64::NEG_INFINITY),
        RowCost::Sum(100.0),
        RowCost::Sum(200.0),
        RowCost::OverLeast(50.0),
    ];
    let mut bounds = CostBounds::EMPTY;
    for cost in [f64::NEG_INFINITY, 100.0, 200.0] {
        bounds.include(cost);
    }
    let mut out = [0.0f32; 4];
    stage.price_and_score(&mut out, &mut costs, bounds, true);
    assert_eq!(out, [0.0, 1.0, 0.0, 0.5]);
}

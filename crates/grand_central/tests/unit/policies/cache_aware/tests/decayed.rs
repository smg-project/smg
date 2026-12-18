//! The `prefix-affinity` stage under a decay: what a holder's backlog takes
//! from its match, which holders lead then, and what the decay leaves as
//! it was.

use super::*;

/// The stage under `decay`, with the temperature and the spill gate a case
/// writes: the stage's second type, which a decay or a temperature above
/// zero builds.
fn decayed(
    decay: f32,
    temperature: Option<f32>,
    spill: Option<SpillParams>,
) -> PrefixAffinity<true> {
    let params = PrefixAffinityParams {
        decay: Some(decay),
        temperature,
        spill,
        ..PrefixAffinityParams::default()
    };
    PrefixAffinity::tempered(&params, Gates::of(Some(&params), None, Some(16)))
}

/// The stage that draws under `temperature` and decays nothing.
fn tempered(temperature: f32, spill: Option<SpillParams>) -> PrefixAffinity<true> {
    let params = PrefixAffinityParams {
        temperature: Some(temperature),
        spill,
        ..PrefixAffinityParams::default()
    };
    PrefixAffinity::tempered(&params, Gates::of(Some(&params), None, Some(16)))
}

/// A row that holds `blocks` and reports `waiting` uncached tokens in its
/// queue.
fn waiting(position: u32, in_flight: u32, blocks: u32, waiting: u32) -> Held {
    let (row, held) = candidate(position, in_flight, blocks);
    let load = LoadRow {
        waiting_uncached_tokens: waiting,
        live_rate: 1000,
        ..LoadRow::default()
    };
    (
        Candidate {
            load: Some(load),
            ..row
        },
        held,
    )
}

/// A holder's match is divided by `1 + decay * x`: `x` is the holder's
/// waiting uncached tokens above the least among the holders that report,
/// in blocks, over the request's blocks. It is the classic policy's decay
/// (`apply_overlap_decay`, `model_gateway/src/policies/cache_aware.rs`).
/// The holders of the highest decayed match lead. The request is sixteen
/// blocks of sixteen tokens: 256 tokens of backlog are one request's size.
#[test]
fn a_backlog_divides_a_holders_match_and_the_highest_decayed_match_leads() {
    let request = facts(16);
    // Two request's sizes over the floor: at a decay of 0.5 the eight
    // blocks stand at four, under the six blocks of the holder at the
    // floor. With no decay the eight lead.
    let pool = [
        waiting(0, 0, 8, 512),
        waiting(1, 0, 6, 0),
        waiting(2, 0, 0, 0),
    ];
    let half = decayed(0.5, None, None);
    assert_eq!(scores(&half, &request, &pool), [0.5, 1.0, 0.5]);
    assert_eq!(scores(&affinity(None), &request, &pool), [1.0, 0.5, 0.5]);
    // At a decay of 0.1 the eight stand at 8 / 1.2, over the six.
    let tenth = decayed(0.1, None, None);
    assert_eq!(scores(&tenth, &request, &pool), [1.0, 0.5, 0.5]);
    // The floor is the least backlog among the holders: one backlog on
    // every holder decays nobody, whatever a row that holds nothing waits
    // on.
    let level = [
        waiting(0, 0, 8, 4_096),
        waiting(1, 0, 6, 4_096),
        waiting(2, 0, 0, 0),
    ];
    assert_eq!(scores(&half, &request, &level), [1.0, 0.5, 0.5]);
    // A lone holder is its own floor.
    let lone = [waiting(0, 0, 8, u32::MAX), waiting(1, 0, 0, 0)];
    assert_eq!(
        scores(&decayed(8.0, None, None), &request, &lone),
        [1.0, 0.5]
    );
    // Two matches that stand alike lead together: at a decay of 1, eight
    // blocks one request's size over the floor stand at four.
    let tied = [
        waiting(0, 0, 8, 256),
        waiting(1, 0, 4, 0),
        waiting(2, 0, 2, 0),
    ];
    let whole = decayed(1.0, None, None);
    assert_eq!(scores(&whole, &request, &tied), [1.0, 1.0, 0.5]);
}

/// A holder with no report is not decayed and sets no floor, as the
/// classic policy leaves a candidate with no load entry.
#[test]
fn a_holder_with_no_report_is_not_decayed() {
    let request = facts(16);
    let half = decayed(0.5, None, None);
    // The eight blocks stand at four, the four at the floor stand whole,
    // and the six of the holder with no report stand whole: it leads.
    let pool = [
        waiting(0, 0, 8, 512),
        candidate(1, 0, 6),
        waiting(2, 0, 4, 0),
    ];
    assert_eq!(scores(&half, &request, &pool), [0.5, 1.0, 0.5]);
    // The one holder that reports is its own floor.
    let one = [waiting(0, 0, 8, 512), candidate(1, 0, 6)];
    assert_eq!(scores(&half, &request, &one), [1.0, 0.5]);
}

/// Where no holder reports, and where every holder reports one backlog,
/// nothing is decayed: the stage scores as the one with no decay, and
/// under a temperature as the one that draws, seed for seed. Over pools,
/// holders, loads and seeds drawn at random, under a plain gate and one
/// that prices the held prefix, by a column, over the rows a host named
/// and behind a draw.
#[test]
fn with_no_backlog_to_tell_holders_apart_the_stage_scores_as_it_did() {
    let spill = |prefix_margin_tokens| {
        Some(SpillParams {
            rel: Some(1.1),
            prefix_margin_tokens,
            ..SpillParams::default()
        })
    };
    let gates = [None, spill(None), spill(Some(8))];
    let mut draw = Draw::new(0xdeca);
    let mut drew_another = 0u32;
    for round in 0..3_000u64 {
        let n = 1 + draw.below(24) as u32;
        // Every third round each row reports one backlog.
        let common = (round % 3 == 0).then(|| draw.below(100_000) as u32);
        let held: Vec<u32> = (0..n)
            .map(|_| [0, 0, 1 + draw.below(16) as u32][draw.below(3)])
            .collect();
        let pool: Vec<Held> = (0u32..)
            .zip(&held)
            .map(|(row, &blocks)| {
                let in_flight = draw.below(40) as u32;
                match common {
                    Some(backlog) => waiting(row, in_flight, blocks, backlog),
                    None => candidate(row, in_flight, blocks),
                }
            })
            .collect();
        let (rows, column) = (rows(&pool), column(&pool));
        let holders: Vec<AffinityHolder> = (0u32..)
            .zip(&held)
            .filter(|(_, blocks)| **blocks > 0)
            .map(|(row, &blocks)| holder(row, blocks))
            .collect();
        let order: Vec<u32> = (0..n)
            .filter(|&row| row == 0 || draw.below(4) != 0)
            .collect();
        let whole = named(&holders, &[], false);
        let drawn = AffinityRows {
            mean_in_flight: Some(mean_in_flight(&RequestFacts::default(), &rows, &order)),
            ..whole
        };
        let gate = &gates[round as usize % gates.len()];
        let scored = |stage: &dyn Scorer, named: Option<AffinityRows<'_>>| {
            let facts = RequestFacts {
                affinity: if named.is_some() { &[] } else { &column },
                named,
                seed: round,
                ..facts(16)
            };
            let mut out = vec![0.0; order.len()];
            stage.score(&facts, &rows, &order, &mut out);
            out
        };
        for named in [None, Some(whole), Some(drawn)] {
            let plain = scored(&affinity(gate.clone()), named);
            let under_a_decay = scored(&decayed(0.5, None, gate.clone()), named);
            assert_eq!(under_a_decay, plain, "round {round}");
            let drew = scored(&tempered(1.0, gate.clone()), named);
            let both = scored(&decayed(0.5, Some(1.0), gate.clone()), named);
            assert_eq!(both, drew, "round {round}: under a temperature");
            drew_another += u32::from(drew != plain);
        }
    }
    // The rounds hold draws that left the deepest match: the stage under
    // both follows the one that draws, not the plain one alone.
    assert!(drew_another > 200, "{drew_another}");
}

/// Each holder that leads is held to the spill gate at the price of its
/// own match, as the classic policy gates each holder of the group it
/// took. Eight blocks one request's size over the floor stand at four,
/// beside four blocks at the floor: both lead, each at seven in flight
/// over a mean of 1.75. The eight blocks' price widens the margin to
/// eight requests and their holder keeps the request. The four blocks'
/// price leaves the margin at four, and their holder is over it.
#[test]
fn each_holder_that_leads_is_gated_at_the_price_of_its_own_match() {
    let gate = Some(SpillParams {
        rel: Some(1.1),
        prefix_margin_tokens: Some(16),
        ..SpillParams::default()
    });
    let mut pool = vec![waiting(0, 7, 8, 256), waiting(1, 7, 4, 0)];
    pool.extend((2..8).map(|row| candidate(row, 0, 0)));
    let scored = scores(&decayed(1.0, None, gate), &facts(16), &pool);
    assert_eq!(scored[..2], [1.0, 0.0]);
    assert!(scored[2..].iter().all(|&score| score == 0.5), "{scored:?}");
}

/// Under a temperature a holder weighs by its decayed match: the eight
/// blocks that stand at four weigh `exp(-1)` against the six at the
/// floor, which they would outweigh with no decay.
#[test]
fn under_a_temperature_a_holder_weighs_by_its_decayed_match() {
    const SEEDS: u64 = 40_000;
    let pool = [
        waiting(0, 0, 8, 512),
        waiting(1, 0, 6, 0),
        waiting(2, 0, 0, 0),
    ];
    let stage = decayed(0.5, Some(1.0), None);
    let mut led = [0u64; 2];
    for seed in 0..SEEDS {
        let request = RequestFacts { seed, ..facts(16) };
        let scored = scores(&stage, &request, &pool);
        let eight = scored == [1.0, 0.5, 0.5];
        assert!(
            eight || scored == [0.5, 1.0, 0.5],
            "seed {seed}: {scored:?}"
        );
        led[usize::from(eight)] += 1;
    }
    let share = led[1] as f64 / SEEDS as f64;
    assert!((share - 0.269).abs() < 0.01, "{share}");
}

/// The rows a lent tree's match named stand at one each before the decay,
/// as the classic policy stands the tenants of a tree's match. The holder
/// at the floor leads, and with it a holder that reports nothing. The
/// request is eight blocks: 512 tokens of backlog are four of its sizes.
#[test]
fn the_rows_a_trees_match_named_decay_from_one_standing() {
    let pool = rows(&[
        waiting(0, 0, 0, 512),
        waiting(1, 0, 0, 0),
        waiting(2, 0, 0, 0),
        candidate(3, 0, 0),
    ]);
    let holders = [holder(0, 0), holder(1, 0), holder(3, 0)];
    let in_tree = AffinityRows {
        tree: Some(TreeMatch::new(96, 128)),
        ..named(&holders, &[], false)
    };
    let request = facts(8);
    let scored = scores_named(&decayed(0.5, None, None), &request, &pool, in_tree);
    assert_eq!(scored, [0.5, 1.0, 0.5, 1.0]);
    let plain = scores_named(&affinity(None), &request, &pool, in_tree);
    assert_eq!(plain, [1.0, 1.0, 0.5, 1.0]);
}

/// The stage under a decay reads each holder's report, and says so. The
/// stage with none reads no report where no KV gate is configured.
#[test]
fn a_stage_under_a_decay_declares_the_loads_it_reads() {
    assert!(decayed(0.5, None, None).needs().loads);
    assert!(!decayed(0.0, None, None).needs().loads);
    assert!(!affinity(None).needs().loads);
    assert!(!tempered(1.0, None).needs().loads);
}

/// A decay weighs every holder of the request, as the classic policy
/// decays each holder where a decay and a snapshot stand (`Gather::All`,
/// `model_gateway/src/policies/cache_aware.rs`). So a stage that decays
/// says that it weighs every holder: a sample's cap names the deepest
/// holders alone, and under the word its profile is named each one. The
/// stage answers row by row as it did, so that profile keeps its sample.
/// With no decay, or one of zero, the stage says no such word.
#[test]
fn a_stage_that_decays_says_that_it_weighs_every_holder() {
    assert!(decayed(0.5, None, None).weighs_every_holder());
    assert!(decayed(f32::from_bits(1), None, None).weighs_every_holder());
    assert!(!decayed(0.0, None, None).weighs_every_holder());
    assert!(!affinity(None).weighs_every_holder());
    assert!(decayed(0.5, None, None).row_wise());
    assert!(decayed(0.0, None, None).row_wise());
    // Sixteen holders of eight blocks, two request's sizes over the floor,
    // and sixteen of six at the floor: more holders than the preset's
    // sample. The eight stand at four, and every holder of six leads.
    let pool: Vec<Held> = (0..32)
        .map(|row| {
            if row < 16 {
                waiting(row, 0, 8, 512)
            } else {
                waiting(row, 0, 6, 0)
            }
        })
        .collect();
    let scored = scores(&decayed(0.5, None, None), &facts(16), &pool);
    assert!(scored[..16].iter().all(|&score| score == 0.5), "{scored:?}");
    assert!(scored[16..].iter().all(|&score| score == 1.0), "{scored:?}");
}

/// Behind a draw the stage is handed the rows drawn and every holder, so
/// the decay's floor is the least backlog among all of them, as over a
/// pool read whole. The eight blocks stand at four, two request's sizes
/// over the floor, and the holder of six at the floor leads. Handed the
/// holder of eight alone, as a cap of one holder names it, that holder is
/// its own floor and leads: so the stage is named every holder.
#[test]
fn behind_a_draw_the_floor_is_the_least_backlog_of_every_holder() {
    let pool = [
        waiting(0, 0, 8, 512),
        waiting(1, 0, 6, 0),
        waiting(2, 0, 0, 0),
        waiting(3, 0, 0, 0),
        waiting(4, 0, 0, 0),
    ];
    let stage = decayed(0.5, None, None);
    let request = facts(16);
    assert_eq!(scores(&stage, &request, &pool), [0.5, 1.0, 0.5, 0.5, 0.5]);
    let rows = rows(&pool);
    let holders = [holder(0, 8), holder(1, 6)];
    let behind = |holders: &[AffinityHolder], asked: &[u32]| {
        let drawn = AffinityRows {
            mean_in_flight: Some(0.0),
            ..named(holders, &[], false)
        };
        let facts = RequestFacts {
            named: Some(drawn),
            ..request
        };
        let mut out = vec![0.0; asked.len()];
        stage.score(&facts, &rows, asked, &mut out);
        out
    };
    // The draw landed on rows 4 and 2, and both holders joined it.
    assert_eq!(behind(&holders, &[4, 2, 0, 1]), [0.5, 0.5, 0.5, 1.0]);
    // The deepest holder alone, as a cap of one names it.
    assert_eq!(behind(&holders[..1], &[4, 2, 0]), [0.5, 0.5, 1.0]);
}

/// A decay past every number stands at the largest one, so the division
/// stays a number for the holder at the floor: it leads, and a holder over
/// the floor stands at nothing.
#[test]
fn a_decay_past_every_number_leaves_the_floors_holder_in_front() {
    let pool = [waiting(0, 0, 8, 512), waiting(1, 0, 6, 0)];
    let request = facts(16);
    for decay in [f32::MAX, f32::INFINITY] {
        let scored = scores(&decayed(decay, None, None), &request, &pool);
        assert_eq!(scored, [0.5, 1.0], "decay {decay}");
    }
}

/// Under `proportional: true`, backlog decay scores non-leading holders by
/// their decayed standing (`0.5 + 0.5 * stands / lead`) clamped strictly inside
/// `(0.5, 1.0)`, covering unequal backlogs, rounding near both `1.0` and `0.5`,
/// spilled leaders, and tree-backed standings capped at `1.0`.
#[test]
fn proportional_decayed_runner_ups_stay_strictly_inside_open_unit_half_interval() {
    let stage = |decay: f32, spill: Option<SpillParams>| {
        let params = PrefixAffinityParams {
            decay: Some(decay),
            proportional: Some(true),
            spill,
            ..PrefixAffinityParams::default()
        };
        PrefixAffinity::<true>::tempered(&params, Gates::of(Some(&params), None, Some(16)))
    };

    // 1. Unequal reported backlogs: 16-block (256-token) prompt, decay=0.5.
    //    Worker 0 has 8 blocks and 0 waiting (standing = 8.0, leads).
    //    Worker 1 has 8 blocks and 512 waiting (2 request sizes -> standing = 8 / 2 = 4.0 -> 0.75).
    //    Worker 2 is cold (0.5).
    let unequal = [
        waiting(0, 0, 8, 0),
        waiting(1, 0, 8, 512),
        waiting(2, 0, 0, 0),
    ];
    let scored = scores(&stage(0.5, None), &facts(16), &unequal);
    assert_eq!(scored[0], 1.0);
    assert!((scored[1] - 0.75).abs() < 1e-6, "got {scored:?}");
    assert_eq!(scored[2], 0.5);

    // 2. Rounding near 1.0: two 8-block holders, backlogs [0, 1], decay = 1e-6.
    //    Raw f64 score is 1 - 1.95e-9 which rounds to 1.0 in f32 without clamping;
    //    the runner-up must stay strictly below 1.0 so it never ties the leader.
    let near_one = [
        waiting(0, 0, 8, 0),
        waiting(1, 0, 8, 1),
        waiting(2, 0, 0, 0),
    ];
    let scored_near_one = scores(&stage(1e-6, None), &facts(16), &near_one);
    assert_eq!(scored_near_one[0], 1.0);
    assert!(
        scored_near_one[1] > 0.5 && scored_near_one[1] < 1.0,
        "busier holder must stay strictly in (0.5, 1.0): {scored_near_one:?}"
    );
    assert_eq!(scored_near_one[2], 0.5);

    // 3. Rounding near 0.5: extreme decay with positive standing must stay strictly above 0.5.
    let near_half = [
        waiting(0, 0, 10, 0),
        waiting(1, 0, 10, 65_536),
        waiting(2, 0, 0, 0),
    ];
    let scored_near_half = scores(&stage(1e6, None), &facts(16), &near_half);
    assert_eq!(scored_near_half[0], 1.0);
    assert!(
        scored_near_half[1] > 0.5 && scored_near_half[1] < 1.0,
        "decayed runner-up must stay strictly above 0.5: {scored_near_half:?}"
    );
    assert_eq!(scored_near_half[2], 0.5);

    // 4. Leader spills over the gate while decayed runner-up stays eligible:
    //    Worker 0 has 10 blocks, in_flight=20, waiting=0 (standing=10.0, spills -> 0.0).
    //    Worker 1 has 8 blocks, in_flight=2, waiting=256 (standing=8 / (1 + 1*1) = 4.0 -> 0.70).
    let spill = Some(SpillParams {
        rel: Some(1.5),
        abs: Some(8),
        ..SpillParams::default()
    });
    let spill_pool = [
        waiting(0, 20, 10, 0),
        waiting(1, 2, 8, 256),
        waiting(2, 2, 0, 0),
    ];
    let scored_spill = scores(&stage(1.0, spill), &facts(16), &spill_pool);
    assert_eq!(
        scored_spill[0], 0.0,
        "leader should spill: {scored_spill:?}"
    );
    assert!(
        (scored_spill[1] - 0.7).abs() < 1e-6,
        "decayed runner-up should score 0.7, got {scored_spill:?}"
    );
    assert_eq!(scored_spill[2], 0.5);

    // 5. Tree-backed standings capped at 1.0:
    //    8-block (128-token) prompt, decay=0.5.
    //    Worker 0 waits 512 tokens (4 request sizes -> standing = 1 / 3 -> 0.5 + 0.5/3 = 2/3).
    //    Worker 1 waits 0 (standing = 1.0 -> 1.0); worker 2 cold (0.5); worker 3 no report (1.0).
    let tree_pool = rows(&[
        waiting(0, 0, 0, 512),
        waiting(1, 0, 0, 0),
        waiting(2, 0, 0, 0),
        candidate(3, 0, 0),
    ]);
    let holders = [holder(0, 0), holder(1, 0), holder(3, 0)];
    let in_tree = AffinityRows {
        tree: Some(TreeMatch::new(96, 128)),
        ..named(&holders, &[], false)
    };
    let tree_scored = scores_named(&stage(0.5, None), &facts(8), &tree_pool, in_tree);
    assert!(
        (tree_scored[0] - (2.0 / 3.0)).abs() < 1e-6,
        "tree runner-up should score 2/3, got {tree_scored:?}"
    );
    assert_eq!(tree_scored[1], 1.0);
    assert_eq!(tree_scored[2], 0.5);
    assert_eq!(tree_scored[3], 1.0);
}

//! For positive temperature T, `prefix-affinity` uses the classic `sample_by_score_temperature`
//! weights. If the deepest and shallowest positive matches differ, each holder weighs
//! `exp((held - deepest) / ((deepest - shallowest) * T))`. Zero depths add no weight or spread.

use super::*;

fn tempered(temperature: f32, spill: Option<SpillParams>) -> PrefixAffinity<true> {
    let params = PrefixAffinityParams {
        temperature: Some(temperature),
        spill,
        ..PrefixAffinityParams::default()
    };
    PrefixAffinity::tempered(&params, Gates::of(Some(&params), None, Some(16)))
}

/// The request of sixteen blocks under `seed`.
fn seeded(seed: u64) -> RequestFacts<'static> {
    RequestFacts { seed, ..facts(16) }
}

/// Share of seeds won by each depth. As in `AffinityGroupPicker`, the chosen holder selects
/// its entire group. Here all rows are idle, so exactly that group must reach the ceiling.
fn led(stage: &dyn Scorer, held: &[u32], depths: &[u32], seeds: u64) -> Vec<f64> {
    let pool: Vec<Held> = (0u32..)
        .zip(held)
        .map(|(row, &blocks)| candidate(row, 0, blocks))
        .collect();
    let mut counts = vec![0u64; depths.len()];
    for seed in 0..seeds {
        let scored = scores(stage, &seeded(seed), &pool);
        let leading: Vec<u32> = (held.iter().zip(&scored))
            .filter(|(_, score)| **score == 1.0)
            .map(|(&blocks, _)| blocks)
            .collect();
        let depth = *leading.first().expect("a match leads");
        assert!(depth > 0, "seed {seed}: a row that holds nothing led");
        let holders = held.iter().filter(|&&blocks| blocks == depth).count();
        assert_eq!(leading, vec![depth; holders], "seed {seed}: {scored:?}");
        let rest = scored.iter().filter(|&&score| score == 0.5).count();
        assert_eq!(rest, held.len() - holders, "seed {seed}: {scored:?}");
        let at = depths.iter().position(|&listed| listed == depth);
        counts[at.expect("a listed match")] += 1;
    }
    counts
        .iter()
        .map(|&count| count as f64 / seeds as f64)
        .collect()
}

fn assert_shares(found: &[f64], wanted: &[f64], within: f64, case: &str) {
    assert_eq!(found.len(), wanted.len(), "{case}");
    for (found, wanted) in found.iter().zip(wanted) {
        assert!(
            (found - wanted).abs() < within,
            "{case}: {found} for {wanted}"
        );
    }
}

#[test]
fn under_a_temperature_a_match_leads_by_the_weight_of_its_holders() {
    const SEEDS: u64 = 40_000;
    let one = tempered(1.0, None);
    let two = led(&one, &[8, 4, 0], &[8, 4], SEEDS);
    assert_shares(&two, &[0.731, 0.269], 0.01, "two matches");
    // The shallowest holder weighs exp(-1 / T) regardless of the gap.
    let apart = led(&one, &[0, 64, 0, 1], &[64, 1], SEEDS);
    assert_shares(&apart, &[0.731, 0.269], 0.01, "two matches far apart");
    let three = led(&one, &[8, 6, 4], &[8, 6, 4], SEEDS);
    assert_shares(&three, &[0.506, 0.307, 0.186], 0.01, "three matches");
    // Two shallow holders contribute 2 exp(-1) against 1 for the deep holder.
    let shared = led(&one, &[4, 8, 4], &[8, 4], SEEDS);
    assert_shares(&shared, &[0.576, 0.424], 0.01, "two holders of a match");
    let cool = led(&tempered(0.3, None), &[8, 4], &[8, 4], SEEDS);
    assert_shares(&cool, &[0.9656, 0.0344], 0.004, "at 0.3");
}

/// The spec limits test deepest-only and uniform draws per holder without overflow or lost weight.
#[test]
fn the_draw_runs_from_the_deepest_match_to_an_even_one() {
    let lowest = led(&tempered(f32::from_bits(1), None), &[4, 8, 2], &[8], 2_000);
    assert_eq!(lowest, vec![1.0]);
    let cold = led(&tempered(0.05, None), &[4, 8], &[8], 20_000);
    assert_eq!(cold, vec![1.0], "exp(-20) of the draws");
    let highest = led(&tempered(f32::MAX, None), &[8, 4, 4], &[8, 4], 30_000);
    assert_shares(&highest, &[0.333, 0.667], 0.01, "the highest");
}

/// Zero and omitted temperatures must match plain scoring with or without a sample's mean.
#[test]
fn with_no_temperature_the_stage_scores_as_it_did() {
    let spill = |prefix_margin_tokens| {
        Some(SpillParams {
            rel: Some(1.1),
            prefix_margin_tokens,
            ..SpillParams::default()
        })
    };
    let unwritten = |spill| {
        let params = PrefixAffinityParams {
            spill,
            ..PrefixAffinityParams::default()
        };
        PrefixAffinity::tempered(&params, Gates::of(Some(&params), None, Some(16)))
    };
    let gates = [None, spill(None), spill(Some(8))];
    let mut draw = Draw::new(0x7e3a);
    let mut differed = 0u32;
    for round in 0..3_000u64 {
        let n = 1 + draw.below(24) as u32;
        let pool: Vec<Candidate> = (0..n)
            .map(|row| candidate(row, draw.below(40) as u32, 0).0)
            .collect();
        let mut holders = Vec::new();
        for row in 0..n {
            if draw.below(3) == 0 {
                holders.push(holder(row, 1 + draw.below(16) as u32));
            }
        }
        let order: Vec<u32> = (0..n)
            .filter(|&row| row == 0 || draw.below(4) != 0)
            .collect();
        let whole = named(&holders, &[], false);
        let drawn = AffinityRows {
            mean_in_flight: Some(mean_in_flight(&RequestFacts::default(), &pool, &order)),
            drawn_count: order.len() as u16,
            ..whole
        };
        let gate = &gates[round as usize % gates.len()];
        let scored = |stage: &dyn Scorer, named| {
            let facts = RequestFacts {
                named: Some(named),
                ..seeded(round)
            };
            let mut out = vec![0.0; order.len()];
            stage.score(&facts, &pool, &order, &mut out);
            out
        };
        for named in [whole, drawn] {
            let as_it_did = scored(&affinity(gate.clone()), named);
            let at_zero = scored(&tempered(0.0, gate.clone()), named);
            assert_eq!(at_zero, as_it_did, "round {round}: at zero");
            let with_none = scored(&unwritten(gate.clone()), named);
            assert_eq!(with_none, as_it_did, "round {round}: none written");
        }
        let above = scored(&tempered(1.0, gate.clone()), whole);
        differed += u32::from(above != scored(&affinity(gate.clone()), whole));
    }
    // Positive temperature checks that the same inputs can distinguish the stages.
    assert!(differed > 150, "{differed}");
}

/// With zero or one positive depth, scoring must match the untempered stage for every seed.
#[test]
fn the_holders_of_one_match_are_one_group_whatever_the_seed() {
    let one_match = [
        candidate(0, 3, 8),
        candidate(1, 1, 8),
        candidate(2, 0, 0),
        candidate(3, 2, 8),
    ];
    let nobody = [candidate(0, 3, 0), candidate(1, 1, 0)];
    let lone = [candidate(0, 3, 4), candidate(1, 0, 0)];
    for seed in 0..512 {
        let facts = seeded(seed);
        for pool in [&one_match[..], &nobody[..], &lone[..]] {
            assert_eq!(
                scores(&tempered(1.0, None), &facts, pool),
                scores(&affinity(None), &facts, pool),
                "seed {seed}"
            );
        }
    }
    // When the fleet KV gate trips it suppresses the draw even with two positive depths.
    let kv = KvPressureParams {
        spread: Some(0.3),
        ceiling: Some(0.9),
        ..KvPressureParams::default()
    };
    let params = PrefixAffinityParams {
        temperature: Some(1.0),
        ..PrefixAffinityParams::default()
    };
    let gated = PrefixAffinity::tempered(&params, Gates::of(Some(&params), Some(&kv), Some(16)));
    let spread = [
        reporting(0, 0, 8, 800),
        reporting(1, 0, 4, 300),
        reporting(2, 0, 0, 300),
    ];
    let balanced = [
        reporting(0, 0, 8, 500),
        reporting(1, 0, 4, 450),
        reporting(2, 0, 0, 450),
    ];
    let mut seen = [0u32; 2];
    for seed in 0..512 {
        assert_eq!(scores(&gated, &seeded(seed), &spread), vec![1.0; 3]);
        let scored = scores(&gated, &seeded(seed), &balanced);
        seen[usize::from(scored == [0.5, 1.0, 0.5])] += 1;
        assert!(scored == [1.0, 0.5, 0.5] || scored == [0.5, 1.0, 0.5]);
    }
    assert!(seen[0] > 300 && seen[1] > 80, "{seen:?}");
}

/// Each holder's random draw depends only on its ID and the request seed.
#[test]
fn the_match_drawn_turns_on_no_order_and_no_feed() {
    let stages = [
        tempered(1.0, None),
        tempered(0.3, None),
        tempered(
            1.0,
            Some(SpillParams {
                rel: Some(1.1),
                prefix_margin_tokens: Some(8),
                ..SpillParams::default()
            }),
        ),
    ];
    let mut draw = Draw::new(0x51ce);
    let mut shallow = 0u32;
    for round in 0..3_000u64 {
        let n = 2 + draw.below(22) as u32;
        let held: Vec<u32> = (0..n)
            .map(|_| [0, 0, 1 + draw.below(16) as u32][draw.below(3)])
            .collect();
        let mut pool: Vec<Held> = (0u32..)
            .zip(&held)
            .map(|(row, &blocks)| candidate(row, draw.below(40) as u32, blocks))
            .collect();
        // This synthetic draw supplies the full pool's mean through the
        // public f32 field. Make it exact so both feeds use the same mean.
        let total: u32 = pool.iter().map(|(row, _)| row.in_flight).sum();
        pool[0].0.in_flight += (n - total % n) % n;
        let (rows, column) = (rows(&pool), column(&pool));
        let holders: Vec<AffinityHolder> = (0u32..)
            .zip(&held)
            .filter(|(_, blocks)| **blocks > 0)
            .map(|(row, &blocks)| holder(row, blocks))
            .collect();
        let mut order = kept(n);
        for i in (1..order.len()).rev() {
            order.swap(i, draw.below(i + 1));
        }
        let stage = &stages[round as usize % stages.len()];
        let ascending = kept(n);
        let whole = named(&holders, &[], false);
        let read = |named: Option<AffinityRows<'_>>, asked: &[u32]| {
            let facts = RequestFacts {
                affinity: if named.is_some() { &[] } else { &column },
                named,
                ..seeded(round)
            };
            let mut out = vec![0.0; asked.len()];
            stage.score(&facts, &rows, asked, &mut out);
            let mut by_row = vec![0.0; n as usize];
            for (&row, score) in asked.iter().zip(out) {
                by_row[row as usize] = score;
            }
            by_row
        };
        let by_column = read(None, &ascending);
        assert_eq!(read(None, &order), by_column, "round {round}: a column");
        for asked in [&ascending, &order] {
            let named = read(Some(whole), asked);
            assert_eq!(named, by_column, "round {round}: the rows named");
        }
        // Include every holder to preserve the draw and use the full pool's mean in flight so
        // the spill gate judges each sampled row as in the full pass.
        let mut joined = order[..order.len() / 2].to_vec();
        for holder in &holders {
            if !joined.contains(&holder.row) {
                joined.push(holder.row);
            }
        }
        let behind = AffinityRows {
            mean_in_flight: Some(mean_in_flight(&RequestFacts::default(), &rows, &ascending)),
            ..whole
        };
        let drawn = read(Some(behind), &joined);
        for &row in &joined {
            assert_eq!(
                drawn[row as usize], by_column[row as usize],
                "round {round}: row {row} behind a draw"
            );
        }
        let deepest = held.iter().copied().max().unwrap_or(0);
        let leads = (held.iter().zip(&by_column)).find(|(_, score)| **score == 1.0);
        shallow += u32::from(leads.is_some_and(|(&blocks, _)| blocks < deepest));
    }
    // A draw that always chose the deepest match could also pass the equality checks.
    assert!(shallow > 150, "{shallow}");
}

/// If the shallow winner spills, all rows under the gate tie for the load scorer, even deeper ones.
#[test]
fn the_spill_gate_stands_behind_the_match_drawn() {
    // Mean 40 / 3 in flight: the row at 40 is over the gate.
    let pool = [candidate(0, 0, 8), candidate(1, 40, 4), candidate(2, 0, 0)];
    let gate = Some(SpillParams {
        abs: Some(64),
        rel: Some(1.5),
        ..SpillParams::default()
    });
    let stage = tempered(1.0, gate);
    let mut seen = [0u32; 2];
    for seed in 0..2_000 {
        let scored = scores(&stage, &seeded(seed), &pool);
        let spilled = scored == [0.5, 0.0, 0.5];
        assert!(
            spilled || scored == [1.0, 0.0, 0.5],
            "seed {seed}: {scored:?}"
        );
        seen[usize::from(spilled)] += 1;
    }
    assert!(seen[0] > 1_200 && seen[1] > 400, "{seen:?}");
}

/// As in uncapped `Gather::All`, a draw needs shallow holders beyond the sample's deepest matches.
#[test]
fn a_stage_that_draws_says_that_it_weighs_every_holder() {
    assert!(tempered(1.0, None).weighs_every_holder());
    assert!(tempered(f32::from_bits(1), None).weighs_every_holder());
    assert!(!tempered(0.0, None).weighs_every_holder());
    assert!(!affinity(None).weighs_every_holder());
    assert!(tempered(1.0, None).row_wise());
    assert!(tempered(0.0, None).row_wise());
    assert!(affinity(None).row_wise());
    // The profile can still sample rows because the stage scores row by row here. The two
    // groups exceed the preset's sample together, with weights 16 and 16 exp(-1).
    let held: Vec<u32> = (0..32).map(|row| if row < 16 { 8 } else { 4 }).collect();
    let shares = led(&tempered(1.0, None), &held, &[8, 4], 20_000);
    assert_shares(&shares, &[0.731, 0.269], 0.01, "past a sample");
}

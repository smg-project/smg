//! `best: { sample }` over a pool over its thresholds on all but a few
//! workers: a draw that lands on no usable worker falls to the whole pass,
//! which lifts or sheds the overload veto as a pass that drew nothing does.

use super::*;

const ROWS: u32 = 64;

/// A request of the `cache_aware` preset's host, which names `holders`.
fn naming(seed: u64, holders: &[AffinityHolder]) -> RequestFacts<'_> {
    static HASHES: [u64; 16] = [0; 16];
    RequestFacts {
        block_hashes: &HASHES,
        prompt_tokens: 256,
        named: Some(AffinityRows {
            holders,
            ..AffinityRows::default()
        }),
        ..facts(seed)
    }
}

fn holding(row: u32) -> [AffinityHolder; 1] {
    [AffinityHolder {
        row,
        overlap_blocks: 12,
        predicted_blocks: 0,
    }]
}

/// `ROWS` workers over their thresholds, but `free_row`.
fn over_but(free_row: Option<u32>) -> Vec<Candidate> {
    (0..ROWS)
        .map(|i| {
            if Some(i) == free_row {
                free(i, i % 5)
            } else {
                over(i, i % 5)
            }
        })
        .collect()
}

/// Both roads are taken: a draw that lands on the usable worker, and the
/// whole pass behind one that lands on none.
fn assert_both_roads(drew: u32, seeds: u32, at: &str) {
    assert!(
        (seeds / 8..seeds * 7 / 8).contains(&drew),
        "{at}: {drew} of {seeds} drew"
    );
}

#[test]
fn a_sampled_best_over_a_pool_over_but_for_one_worker_hands_out_that_worker() {
    let pool = over_but(Some(37));
    for shed in [false, true] {
        let engine = engine_of("cache_aware", shed);
        let mut drew = 0u32;
        for seed in 0..400u64 {
            let decision = decide(&engine, &naming(seed, &holding(5)), &pool);
            let at = format!("shed {shed}, seed {seed}");
            assert_eq!(order(&decision), [37], "{at}");
            assert_eq!(decision.trace().lifted, LiftedVeto::None, "{at}");
            drew += u32::from(decision.trace().drew_first());
        }
        assert_both_roads(drew, 400, &format!("shed {shed}"));
    }
}

/// A draw that lands on no usable row hands the free holder to the whole pass.
#[test]
fn a_free_holder_among_overloaded_rows_is_picked_on_either_road() {
    let pool = over_but(Some(37));
    let engine = engine_of("cache_aware", true);
    let mut drew = 0u32;
    for seed in 0..200u64 {
        let decision = decide(&engine, &naming(seed, &holding(37)), &pool);
        assert_eq!(order(&decision), [37], "seed {seed}");
        assert_eq!(decision.trace().lifted, LiftedVeto::None, "seed {seed}");
        drew += u32::from(decision.trace().drew_first());
    }
    assert_both_roads(drew, 200, "holder 37");
}

#[test]
fn a_sampled_best_over_a_pool_over_on_every_worker_lifts_or_sheds_the_veto() {
    let pool = over_but(None);
    let (steering, shedding) = (
        engine_of("cache_aware", false),
        engine_of("cache_aware", true),
    );
    let holder = holding(5);
    for seed in 0..200u64 {
        let facts = naming(seed, &holder);
        let steered = decide(&steering, &facts, &pool);
        assert_eq!(steered.trace().lifted, LiftedVeto::Overload, "seed {seed}");
        // The profile's own scorers choose: the holder, with none in flight.
        assert_eq!(order(&steered).first(), Some(&5), "seed {seed}");
        assert_eq!(
            shed_of(&decide(&shedding, &facts, &pool)),
            (ShedReason::Saturated, "not-overloaded"),
            "seed {seed}"
        );
    }
}

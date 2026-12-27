use super::*;

fn accounted(time: Option<u64>, decay: Option<f32>) -> PrefixAffinity<true> {
    let params = PrefixAffinityParams {
        accounting_ttl_ms: time,
        decay,
        ..PrefixAffinityParams::default()
    };
    PrefixAffinity::tempered(&params, Gates::of(Some(&params), None, Some(16)))
}

fn sent(position: u32, indexed: u32, sent: u32, waiting: u32) -> Held {
    let (row, held) = candidate(position, 0, indexed);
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
        AffinityFacts {
            predicted_blocks: sent,
            ..held
        },
    )
}

#[test]
fn a_stage_under_an_accounting_time_says_that_it_weighs_every_holder() {
    assert!(accounted(Some(200), None).weighs_every_holder());
    assert!(accounted(Some(200), None).row_wise());
    assert!(accounted(Some(200), Some(0.5)).row_wise());
    assert!(!accounted(Some(0), None).weighs_every_holder());
    assert!(!accounted(None, None).weighs_every_holder());
    assert!(!affinity(None).weighs_every_holder());
    assert!(!accounted(Some(200), None).needs().loads);
}

#[test]
fn a_recorded_depth_past_the_indexs_takes_no_decay_under_an_accounting_time() {
    // The depth is a placement the engines have not reported, and the classic policy stands a
    // prediction deeper than its index's view in for both scores.
    let request = facts(16);
    let timed = accounted(Some(200), Some(0.5));
    let untimed = accounted(None, Some(0.5));
    let pool = [sent(0, 8, 0, 512), sent(1, 6, 0, 0), sent(2, 0, 5, 4_096)];
    assert_eq!(scores(&timed, &request, &pool), [0.5, 1.0, 0.5]);
    let pool = [sent(0, 8, 0, 512), sent(1, 6, 0, 0), sent(2, 0, 7, 4_096)];
    assert_eq!(scores(&timed, &request, &pool), [0.5, 0.5, 1.0]);
    assert_eq!(scores(&untimed, &request, &pool), [0.5, 1.0, 0.5]);
    let pool = [sent(0, 8, 0, 512), sent(1, 6, 0, 512), sent(2, 0, 5, 0)];
    assert_eq!(scores(&timed, &request, &pool), [1.0, 0.5, 0.5]);
    assert_eq!(scores(&untimed, &request, &pool), [0.5, 0.5, 1.0]);
    let pool = [sent(0, 8, 6, 512), sent(1, 6, 0, 0)];
    assert_eq!(scores(&timed, &request, &pool), [0.5, 1.0]);
}

#[test]
fn a_recorded_depth_counts_at_any_share_under_an_accounting_time() {
    let request = facts(16);
    let pool = [sent(0, 0, 2, 0), sent(1, 0, 0, 0)];
    assert_eq!(
        scores(&accounted(Some(200), None), &request, &pool),
        [1.0, 0.5]
    );
    assert_eq!(scores(&accounted(None, None), &request, &pool), [0.5, 0.5]);
    assert_eq!(scores(&affinity(None), &request, &pool), [0.5, 0.5]);
}

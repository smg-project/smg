//! The `prefix-affinity` stage under an accounting time: it weighs every
//! holder, and a depth the record states past the index's takes no decay.

use super::*;

/// The stage's second type (`PrefixAffinity<true>`, also built for a time above zero) with the
/// given time and decay.
fn accounted(time: Option<u64>, decay: Option<f32>) -> PrefixAffinity<true> {
    let params = PrefixAffinityParams {
        accounting_ttl_ms: time,
        decay,
        ..PrefixAffinityParams::default()
    };
    PrefixAffinity::tempered(&params, Gates::of(Some(&params), None, Some(16)))
}

/// A row with `indexed` blocks in the index, `sent` blocks in the record of sent prefixes, and
/// `waiting` uncached tokens queued.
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

/// Under an accounting time a placement not yet reported may be deeper than every holder a
/// sample's cap names, so the stage says it weighs every holder. A time of zero or none does not.
#[test]
fn a_stage_under_an_accounting_time_says_that_it_weighs_every_holder() {
    // The classic policy reads its sample beside the holders under its accounting. The stage still
    // answers row by row: its profile keeps its sample and is named each holder. A time alone reads
    // no load.
    assert!(accounted(Some(200), None).weighs_every_holder());
    assert!(accounted(Some(200), None).row_wise());
    assert!(accounted(Some(200), Some(0.5)).row_wise());
    assert!(!accounted(Some(0), None).weighs_every_holder());
    assert!(!accounted(None, None).weighs_every_holder());
    assert!(!affinity(None).weighs_every_holder());
    assert!(!accounted(Some(200), None).needs().loads);
}

/// Under an accounting time a recorded depth past the index's takes no decay, as in the classic
/// policy (`resolve_selection`, `model_gateway/src/policies/cache_aware.rs`).
#[test]
fn a_recorded_depth_past_the_indexs_takes_no_decay_under_an_accounting_time() {
    // The depth is a placement the engines have not reported, and that policy stands a prediction
    // deeper than its index's view in for both scores. The floor is the least backlog among workers
    // the index holds a block for, as that policy decays its index's candidates before it reads a
    // prediction. The request is sixteen blocks: 256 tokens of backlog are one request's size.
    let request = facts(16);
    let timed = accounted(Some(200), Some(0.5));
    let untimed = accounted(None, Some(0.5));
    // The index's eight blocks decay to four (two requests over the floor); its six at the floor
    // stay whole. The record's five stay whole despite the heaviest backlog: the six lead.
    let pool = [sent(0, 8, 0, 512), sent(1, 6, 0, 0), sent(2, 0, 5, 4_096)];
    assert_eq!(scores(&timed, &request, &pool), [0.5, 1.0, 0.5]);
    // The record's seven lead, undecayed. With no time they decay like any match and trail the six.
    let pool = [sent(0, 8, 0, 512), sent(1, 6, 0, 0), sent(2, 0, 7, 4_096)];
    assert_eq!(scores(&timed, &request, &pool), [0.5, 0.5, 1.0]);
    assert_eq!(scores(&untimed, &request, &pool), [0.5, 1.0, 0.5]);
    // A worker only the record names sets no floor: equal backlog on both index holders decays
    // neither, so the eight lead. With no time its empty queue is the floor, so its five lead.
    let pool = [sent(0, 8, 0, 512), sent(1, 6, 0, 512), sent(2, 0, 5, 0)];
    assert_eq!(scores(&timed, &request, &pool), [1.0, 0.5, 0.5]);
    assert_eq!(scores(&untimed, &request, &pool), [0.5, 0.5, 1.0]);
    // A recorded depth under the index's leaves the index's match, which is decayed.
    let pool = [sent(0, 8, 6, 512), sent(1, 6, 0, 0)];
    assert_eq!(scores(&timed, &request, &pool), [0.5, 1.0]);
}

/// Under an accounting time a recorded depth counts at any share of the request, like an index
/// hit and the classic policy's booked placement. With no time it must exceed the threshold.
#[test]
fn a_recorded_depth_counts_at_any_share_under_an_accounting_time() {
    let request = facts(16);
    // Two of sixteen blocks are under the 0.3 threshold.
    let pool = [sent(0, 0, 2, 0), sent(1, 0, 0, 0)];
    assert_eq!(
        scores(&accounted(Some(200), None), &request, &pool),
        [1.0, 0.5]
    );
    assert_eq!(scores(&accounted(None, None), &request, &pool), [0.5, 0.5]);
    assert_eq!(scores(&affinity(None), &request, &pool), [0.5, 0.5]);
}

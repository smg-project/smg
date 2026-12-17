//! The `prefix-affinity` stage under an accounting time: it weighs every
//! holder, and a depth the record states past the index's takes no decay.

use super::*;

/// The stage with the accounting time and the decay a case writes: the
/// stage's second type, which a time above zero builds too.
fn accounted(time: Option<u64>, decay: Option<f32>) -> PrefixAffinity<true> {
    let params = PrefixAffinityParams {
        accounting_ttl_ms: time,
        decay,
        ..PrefixAffinityParams::default()
    };
    PrefixAffinity::tempered(&params, Gates::of(Some(&params), None, Some(16)))
}

/// A row the index holds `indexed` blocks for and the record of sent
/// prefixes states `sent` blocks for, with `waiting` uncached tokens in
/// its queue.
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

/// Under an accounting time a placement the engines have not reported may
/// be deeper than every holder a sample's cap names, and the classic
/// policy reads its sample beside the holders under its accounting. So
/// the stage says that it weighs every holder, and answers row by row as
/// it did: its profile keeps its sample and is named each holder. A time
/// of zero, or none, says no such word. The spill gate always reads load.
#[test]
fn a_stage_under_an_accounting_time_says_that_it_weighs_every_holder() {
    assert!(accounted(Some(200), None).weighs_every_holder());
    assert!(accounted(Some(200), None).row_wise());
    assert!(accounted(Some(200), Some(0.5)).row_wise());
    assert!(!accounted(Some(0), None).weighs_every_holder());
    assert!(!accounted(None, None).weighs_every_holder());
    assert!(!affinity(None).weighs_every_holder());
    assert!(accounted(Some(200), None).needs().loads);
}

/// Under an accounting time a depth the record states past the index's is
/// a placement the engines have not reported. It takes no decay, as the
/// classic policy stands a prediction deeper than its index's view in for
/// both scores (`resolve_selection`,
/// `model_gateway/src/policies/cache_aware.rs`). The floor is the least
/// backlog among the workers the index holds a block for, as that policy
/// decays its index's candidates before it reads a prediction. The request
/// is sixteen blocks: 256 tokens of backlog are one request's size.
#[test]
fn a_recorded_depth_past_the_indexs_takes_no_decay_under_an_accounting_time() {
    let request = facts(16);
    let timed = accounted(Some(200), Some(0.5));
    let untimed = accounted(None, Some(0.5));
    // The index's eight blocks stand at four, two request's sizes over
    // the floor, and its six at the floor stand whole. The record's five
    // stand whole under the heaviest backlog of all: the six lead.
    let pool = [sent(0, 8, 0, 512), sent(1, 6, 0, 0), sent(2, 0, 5, 1_024)];
    assert_eq!(scores(&timed, &request, &pool), [0.5, 1.0, 0.5]);
    // The record's seven lead, undecayed. With no time they are decayed
    // as any match, and stand at nothing beside the six.
    let pool = [sent(0, 8, 0, 512), sent(1, 6, 0, 0), sent(2, 0, 7, 1_024)];
    assert_eq!(scores(&timed, &request, &pool), [0.5, 0.5, 1.0]);
    assert_eq!(scores(&untimed, &request, &pool), [0.5, 1.0, 0.5]);
    // A worker the record alone names sets no floor: one backlog on both
    // of the index's holders decays neither, and the eight lead. With no
    // time that worker's empty queue is the floor, and its five lead.
    let pool = [sent(0, 8, 0, 512), sent(1, 6, 0, 512), sent(2, 0, 5, 0)];
    assert_eq!(scores(&timed, &request, &pool), [1.0, 0.5, 0.5]);
    assert_eq!(scores(&untimed, &request, &pool), [0.5, 0.5, 1.0]);
    // A depth the record states under the index's leaves the index's
    // match, and that is decayed.
    let pool = [sent(0, 8, 6, 512), sent(1, 6, 0, 0)];
    assert_eq!(scores(&timed, &request, &pool), [0.5, 1.0]);
}

/// Under an accounting time a depth the record states counts at any share
/// of the request, as a hit of the index does and as the classic policy's
/// booked placement does. With no time a predicted hit must exceed the
/// stage's threshold, as it did.
#[test]
fn a_recorded_depth_counts_at_any_share_under_an_accounting_time() {
    let request = facts(16);
    // Two blocks of sixteen are under the threshold of 0.3.
    let pool = [sent(0, 0, 2, 0), sent(1, 0, 0, 0)];
    assert_eq!(
        scores(&accounted(Some(200), None), &request, &pool),
        [1.0, 0.5]
    );
    assert_eq!(scores(&accounted(None, None), &request, &pool), [0.5, 0.5]);
    assert_eq!(scores(&affinity(None), &request, &pool), [0.5, 0.5]);
}

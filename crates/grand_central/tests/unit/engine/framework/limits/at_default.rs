//! The case of a limit that states no seconds of burst: its bucket holds a
//! whole minute's amount for each tenant.

use super::*;

/// The retry hint of the limit's refusal of one request of `tokens` tokens
/// at `now`, and `None` where the request is charged. The request states
/// no tenant.
pub(super) fn hint(limit: &Limit, tokens: u32, now: u64) -> Option<u16> {
    let limits = slice::from_ref(limit);
    let refused = judge(limits, NOBODY, tokens, now);
    refused.map(|no_room| no_room.retry_after_secs)
}

/// A limit that states no burst holds a whole minute's amount in its
/// bucket. A request must fit what is left of it, one that asks more than
/// the whole amount is told that no retry helps, and a refusal's hint is
/// what the request lacks over the minute's refill.
#[test]
fn a_limit_that_states_no_burst_holds_a_whole_minutes_amount() {
    // Six requests and a hundred tokens a minute.
    let limit = Limit::new([Some(6), Some(100), None], 1.0);
    assert_eq!(hint(&limit, 101, MINUTE), Some(0), "over the whole amount");
    assert_eq!(hint(&limit, 60, MINUTE), None);
    assert_eq!(hint(&limit, 60, MINUTE), Some(12), "twenty tokens lack");
    assert_eq!(hint(&limit, 40, MINUTE), None, "what is left fits");
    assert_eq!(hint(&limit, 1, MINUTE), Some(1), "one token lacks");
    for request in 3..=6 {
        assert_eq!(hint(&limit, 0, MINUTE), None, "request {request}");
    }
    assert_eq!(hint(&limit, 0, MINUTE), Some(10), "the seventh request");
    assert_eq!(limit.tally(), ([6, 4, 0], 0));
    assert_eq!(judge(slice::from_ref(&limit), tenant(1), 100, MINUTE), None);
    assert_eq!(limit.tally(), ([7, 4, 0], 1));
    // A wave behind a quiet minute passes the whole amount again.
    let wave = Limit::new([Some(600), None, None], 1.0);
    assert_eq!(wave.passes(1_000, MINUTE), 600);
    assert_eq!(wave.passes(1_000, MINUTE + SECOND), 10);
    assert_eq!(wave.passes(1_000, 3 * MINUTE), 600);
}

//! The case of a limit that states no seconds of burst: its bucket holds a
//! whole minute's amount, and it answers as it always did.

use super::*;

/// The retry hint of the limit's refusal of one request of `tokens` tokens
/// at `now`, and `None` where the request is charged. The request states
/// no tenant.
pub(super) fn hint(limit: &Limit, tokens: u32, now: u64) -> Option<u16> {
    let limits = std::slice::from_ref(limit);
    let refused = judge(limits, limit.enforces(), NOBODY, tokens, now, |_| ());
    refused.map(|no_room| no_room.retry_after_secs)
}

/// A limit that states no burst holds a whole minute's amount in its
/// bucket. A request must fit what is left of it, one that asks more than
/// the whole amount is told that no retry helps, and a refusal's hint is
/// what the request lacks over the minute's refill.
#[test]
fn a_limit_that_states_no_burst_answers_as_before() {
    // Six requests and a hundred tokens a minute.
    let limit = Limit::new(RateLimitBy::Admission, Some(6), Some(100), 1.0).enforcing(true);
    assert_eq!(hint(&limit, 101, MINUTE), Some(0), "over the whole amount");
    assert_eq!(hint(&limit, 60, MINUTE), None);
    assert_eq!(hint(&limit, 60, MINUTE), Some(12), "twenty tokens lack");
    assert_eq!(hint(&limit, 40, MINUTE), None, "what is left fits");
    assert_eq!(hint(&limit, 1, MINUTE), Some(1), "one token lacks");
    for request in 3..=6 {
        assert_eq!(hint(&limit, 0, MINUTE), None, "request {request}");
    }
    assert_eq!(hint(&limit, 0, MINUTE), Some(10), "the seventh request");
    assert_eq!(limit.tally(), ([6, 4, 0, 0, 0], 1));
    // A wave behind a quiet minute passes the whole amount again.
    let wave = Limit::new(RateLimitBy::Admission, Some(600), None, 1.0).enforcing(true);
    let through = |now| (0..1_000).filter(|_| hint(&wave, 0, now).is_none()).count();
    assert_eq!(through(MINUTE), 600);
    assert_eq!(through(MINUTE + SECOND), 10);
    assert_eq!(through(3 * MINUTE), 600);
}

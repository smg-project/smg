//! The cases of an admission's limits: the limits of one
//! request answer together, a request that one of them refuses charges
//! none, and its refusal says how long it is kept out.

use std::thread;

use super::*;

/// What each limit of `limits` counted by the series' three results, and
/// the counters it holds.
fn read(limits: &[Limit]) -> Vec<([u64; 3], usize)> {
    limits.iter().map(Limit::tally).collect()
}

/// The retry hint of a refusal, or `None` where the request goes on.
fn judge(limits: &[Limit], tenant: u64, tokens: u32, now: u64) -> Option<u16> {
    let refused = super::judge(limits, tenant, tokens, now);
    refused.map(|no_room| no_room.retry_after_secs)
}

/// A limit refuses the request it has no room for, with the
/// seconds until it has: what the request lacks, at the budget's refill,
/// rounded up. The refused request takes nothing, so the wait runs down
/// with the clock, and the request passes once its part has come back.
#[test]
fn a_limit_refuses_the_request_it_has_no_room_for() {
    // Six requests a minute: one comes back every ten seconds.
    let limits = [Limit::new([Some(6), None, None], 1.0)];
    for _ in 0..6 {
        assert_eq!(
            judge(&limits, NOBODY, 10, MINUTE),
            None,
            "the budget holds six"
        );
    }
    assert_eq!(
        judge(&limits, NOBODY, 10, MINUTE),
        Some(10),
        "the seventh waits for one request's refill"
    );
    assert_eq!(read(&limits), [([6, 1, 0], 0)], "six passed, one refused");
    // Four and a half seconds on, five and a half are left, rounded up.
    let later = MINUTE + 4 * SECOND + SECOND / 2;
    assert_eq!(judge(&limits, NOBODY, 10, later), Some(6));
    // Ten and a half seconds on the request has room, and the next one
    // waits the nine and a half seconds that its own part lacks.
    let later = MINUTE + 10 * SECOND + SECOND / 2;
    assert_eq!(judge(&limits, NOBODY, 10, later), None);
    assert_eq!(judge(&limits, NOBODY, 10, later), Some(10));
    assert_eq!(read(&limits), [([7, 3, 0], 0)]);
}

/// A request that asks more than a whole budget is refused with a hint of
/// zero: no wait brings room for it, so no retry helps. A request that the
/// whole budget holds waits for what it lacks, one second at the least.
#[test]
fn a_request_over_a_whole_budget_is_told_that_no_retry_helps() {
    // A hundred tokens a minute.
    let limits = [Limit::new([None, Some(100), None], 1.0)];
    assert_eq!(
        judge(&limits, NOBODY, 101, MINUTE),
        Some(0),
        "over the whole budget"
    );
    assert_eq!(
        read(&limits),
        [([0, 1, 0], 0)],
        "refused, and nothing taken"
    );
    assert_eq!(
        judge(&limits, NOBODY, 100, MINUTE),
        None,
        "the whole budget fits"
    );
    // One token lacks: six tenths of a second, counted as one.
    assert_eq!(judge(&limits, NOBODY, 1, MINUTE), Some(1));
    // Fifty lack: half a minute.
    assert_eq!(judge(&limits, NOBODY, 50, MINUTE), Some(30));
    assert_eq!(
        judge(&limits, NOBODY, 101, MINUTE),
        Some(0),
        "and never for more"
    );
    assert_eq!(read(&limits), [([1, 4, 0], 0)]);
}

/// A request that one limit refuses charges none of them. The hint is
/// the longest wait among the limits that refuse. A new tenant that is
/// refused leaves no counter behind.
#[test]
fn the_limits_answer_together_and_a_refused_request_charges_none() {
    let limits = [
        Limit::new([Some(3), None, None], 1.0),
        Limit::new([None, Some(20), None], 1.0),
    ];
    assert_eq!(judge(&limits, NOBODY, 10, MINUTE), None);
    assert_eq!(judge(&limits, NOBODY, 10, MINUTE), None);
    assert_eq!(read(&limits), [([2, 0, 0], 0), ([2, 0, 0], 0)]);
    // Ten tokens need half a minute. The requests still have room for one.
    assert_eq!(judge(&limits, NOBODY, 10, MINUTE), Some(30));
    assert_eq!(read(&limits), [([2, 0, 0], 0), ([2, 1, 0], 0)]);
    assert_eq!(judge(&limits, NOBODY, 0, MINUTE), None, "the third request");
    assert_eq!(judge(&limits, NOBODY, 0, MINUTE), Some(20));
    assert_eq!(read(&limits), [([3, 1, 0], 0), ([3, 1, 0], 0)]);
    // Both refuse. The tokens take longer to refill.
    assert_eq!(judge(&limits, NOBODY, 10, MINUTE), Some(30));
    assert_eq!(read(&limits), [([3, 2, 0], 0), ([3, 2, 0], 0)]);

    let new = tenant(1);
    assert_eq!(judge(&limits, new, 21, MINUTE), Some(0));
    assert_eq!(read(&limits), [([3, 2, 0], 0), ([3, 3, 0], 0)]);
    assert_eq!(judge(&limits, new, 20, MINUTE), None);
    assert_eq!(read(&limits), [([4, 2, 0], 1), ([4, 3, 0], 1)]);
}

/// A new tenant past a full table passes uncounted, whatever it asks.
/// A tenant in the table is held to its budget.
#[test]
fn a_new_tenant_past_the_bound_passes_uncounted() {
    // One request and five tokens a minute a tenant.
    let limits = [Limit::new([Some(1), Some(5), None], 1.0)];
    let tenants = u64::try_from(TENANTS).expect("a count that fits");
    for number in 0..tenants {
        assert_eq!(judge(&limits, tenant(number), 0, MINUTE), None);
    }
    assert_eq!(limits[0].held(), TENANTS);
    let new = tenant(tenants);
    assert_eq!(judge(&limits, new, 0, MINUTE), None);
    assert_eq!(
        judge(&limits, new, 9, MINUTE),
        None,
        "over a whole budget, and not judged"
    );
    assert_eq!(limits[0].counted("past-bound"), 2);
    assert_eq!(limits[0].held(), TENANTS);
    assert!(limits[0]
        .says()
        .contains("a new tenant passes it uncounted"));
    // A tenant with a counter is held to its budget.
    assert_eq!(judge(&limits, tenant(0), 0, MINUTE), Some(60));
    assert_eq!(limits[0].counted("refused"), 1);
}

/// The limits answer together under their locks. A request that one
/// refuses spends neither budget, even when many threads ask at once.
#[test]
fn the_limits_of_one_request_are_held_together_at_many_threads() {
    // Every request shares the same two budgets. Every other request asks a token.
    let limits = [
        Limit::new([Some(1_000), None, None], 1.0),
        Limit::new([None, Some(200), None], 1.0),
    ];
    let passed: usize = thread::scope(|scope| {
        let asking = |_| {
            let limits = &limits;
            scope.spawn(move || {
                let passes = |ask: &u32| judge(limits, NOBODY, *ask % 2, MINUTE).is_none();
                (0..400).filter(passes).count()
            })
        };
        let threads: Vec<_> = (0..8).map(asking).collect();
        let passed = threads
            .into_iter()
            .map(|asked| asked.join().expect("a thread that asked"));
        passed.sum()
    });
    assert_eq!(passed, 1_000);
    let (requests, tokens) = (limits[0].read(), limits[1].read());
    assert_eq!((requests.results[0], tokens.results[0]), (1_000, 1_000));
    assert_eq!(
        (requests.counters, tokens.counters),
        (0, 0),
        "the shared counters are none of the tables'"
    );
    assert_eq!(limits[1].spent(NOBODY), Some(200.0));
    assert_eq!(tokens.results[1], 1_600 - 200, "the requests for a token");
    // Each refusal is counted by at least one limit.
    let refused = 8 * 400 - 1_000;
    assert!(requests.results[1] <= refused && tokens.results[1] <= refused);
    assert!(requests.results[1] + tokens.results[1] >= refused);
}

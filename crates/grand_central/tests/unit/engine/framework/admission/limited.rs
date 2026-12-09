//! The cases of what the engine keeps of an admission's limits: whose
//! limits a binding's requests are charged in, what the limits ask of a
//! host, how a limit goes on across a document, and the upkeep's pass. The
//! counters' own cases stand with them
//! (tests/unit/engine/framework/limits).

use std::time::{Duration, Instant};

use super::Admitted;
use crate::{
    document::spec::RateLimitBy,
    engine::{
        framework::limits::{Answer, Limit},
        records::DecisionClock,
    },
};

/// A limit of `requests` requests a minute by `by`, in a host that holds
/// the whole budget.
fn requests(by: RateLimitBy, requests: u32) -> Limit {
    Limit::new(by, Some(requests), None, 1.0)
}

/// What the limits of the admission `name` counted under `admitted`, in
/// their list's order: the requests each passed and those it would refuse,
/// and the counters it holds.
fn counted(admitted: &Admitted, name: &str) -> Vec<(u64, u64, usize)> {
    let mut limits = Vec::new();
    admitted.limit_counts(|admission, place, counts| {
        if admission == name {
            assert_eq!(place, limits.len(), "the limits in the list's order");
            let [passed, would_refuse] =
                [Answer::Passed, Answer::WouldRefuse].map(|answer| counts.results[answer as usize]);
            limits.push((passed, would_refuse, counts.counters));
        }
    });
    limits
}

/// A binding's requests are charged in the limits of the admission it
/// names, and in no other's: a binding that names none has none, and so has
/// a place past the document's bindings. An admission of rate limits alone
/// states no load limit, so no binding names a hold, and each binding that
/// names it still names an admission that is on.
#[test]
fn a_bindings_limits_are_those_of_the_admission_it_names() {
    let mut admitted = Admitted::new(3, u64::MAX);
    assert!(!admitted.has_limits() && !admitted.has_load_limits());
    let two = vec![
        requests(RateLimitBy::Admission, 3),
        requests(RateLimitBy::Admission, 9),
    ];
    admitted.limit("first", two, [0, 2]);
    admitted.limit("second", vec![requests(RateLimitBy::Admission, 1)], [1]);
    assert!(admitted.has_limits() && !admitted.has_load_limits());
    assert_eq!(admitted.limits_of(0).len(), 2);
    assert_eq!(admitted.limits_of(1).len(), 1);
    assert_eq!(
        admitted.limits_of(2).len(),
        2,
        "one admission, two bindings"
    );
    assert!(admitted.limits_of(3).is_empty(), "past the bindings");
    for at in 0..3 {
        assert!(admitted.named_at(at), "binding {at}");
        assert_eq!(admitted.of_binding(at), None, "no load limit, no hold");
    }
    assert!(!admitted.named_at(3));
    // The two bindings of one admission spend one budget.
    let charge = |at: u32| admitted.limits_of(at)[0].charge(0, 0, 0, |_| ());
    assert_eq!(
        [charge(0), charge(2), charge(0)],
        [Answer::Passed; 3],
        "three requests a minute"
    );
    assert_eq!(charge(2), Answer::WouldRefuse);
    assert_eq!(
        charge(1),
        Answer::Passed,
        "the other admission's own budget"
    );
    assert_eq!(counted(&admitted, "first"), [(3, 1, 1), (0, 0, 1)]);
    assert_eq!(counted(&admitted, "second"), [(1, 0, 1)]);
}

/// A list says in one word whether a limit of it enforces, and a binding
/// reads the word of the admission it names: a request under a list where
/// none does is charged limit by limit. One limit that enforces turns the
/// word for its whole list, wherever it stands there. The list comes with
/// its admission's name, in the one read. A binding that names no
/// admission of limits reads no list.
#[test]
fn a_lists_word_says_whether_a_limit_of_it_enforces() {
    let mut admitted = Admitted::new(4, u64::MAX);
    let counts = || requests(RateLimitBy::Admission, 3);
    let refuses = |by: RateLimitBy| requests(by, 3).enforcing(true);
    admitted.limit("counting", vec![counts(), counts()], [0]);
    admitted.limit("last", vec![counts(), refuses(RateLimitBy::Admission)], [1]);
    admitted.limit("first", vec![refuses(RateLimitBy::Tenant), counts()], [2]);
    let word = |at: u32| {
        let limited = admitted.limited_of(at);
        limited.map(|(limits, enforces, name)| (limits.len(), enforces, name))
    };
    let counting = Some((2, false, "counting"));
    assert_eq!(word(0), counting, "no limit of the list enforces");
    assert_eq!(word(1), Some((2, true, "last")), "its last limit enforces");
    assert_eq!(
        word(2),
        Some((2, true, "first")),
        "its first limit enforces"
    );
    assert_eq!(word(3), None, "it names no admission of limits");
    assert_eq!(word(4), None, "past the bindings");
}

/// The limits ask a host two things. A limit of tokens charges each
/// request's size, so the size is counted for it. A limit by tenant counts
/// by each request's tenant. A limit of requests by admission asks
/// neither, and no limit asks a load report.
#[test]
fn a_limit_of_tokens_asks_each_size_and_a_limit_by_tenant_each_tenant() {
    let asked = |limit: Limit| {
        let mut admitted = Admitted::new(1, u64::MAX);
        admitted.limit("budget", vec![limit], [0]);
        (admitted.needs(), admitted.limits_by_tenant())
    };
    let plain = requests(RateLimitBy::Admission, 600);
    assert_eq!(asked(plain), ((false, false), false));
    let sized = Limit::new(RateLimitBy::Admission, None, Some(1000), 1.0);
    assert_eq!(asked(sized), ((false, true), false));
    let by_tenant = requests(RateLimitBy::Tenant, 600);
    assert_eq!(asked(by_tenant), ((false, false), true));
}

/// A limit goes on across a document by its admission's name and its place
/// in the list, where that place keeps its key: what was spent under the
/// standing document is spent under the next, against the next one's
/// amount, and the counts go on. A place whose key changed starts full,
/// and so does a limit past the standing list and an admission of a new
/// name.
#[test]
fn a_limit_goes_on_at_its_place_under_its_admissions_name() {
    let mut standing = Admitted::new(1, u64::MAX);
    let stood = vec![
        requests(RateLimitBy::Admission, 3),
        requests(RateLimitBy::Admission, 3),
    ];
    standing.limit("budget", stood, [0]);
    for limit in standing.limits_of(0) {
        let passed = (0..4).filter(|_| limit.charge(0, 0, 0, |_| ()) == Answer::Passed);
        assert_eq!(passed.count(), 3, "three of four find room");
    }

    let mut next = Admitted::new(2, u64::MAX);
    let kept = vec![
        requests(RateLimitBy::Admission, 5),
        requests(RateLimitBy::Tenant, 3),
        requests(RateLimitBy::Admission, 3),
    ];
    next.limit("budget", kept, [0]);
    next.limit("other", vec![requests(RateLimitBy::Admission, 3)], [1]);
    next.succeed(&standing);
    assert_eq!(
        counted(&next, "budget"),
        [(3, 1, 1), (0, 0, 0), (0, 0, 1)],
        "the first place keeps its key and its counts"
    );
    let limits = next.limits_of(0);
    let passes = |limit: &Limit, tenant: u64| {
        let passed = |_: &u32| limit.charge(tenant, 0, 0, |_| ()) == Answer::Passed;
        (0..4).filter(passed).count()
    };
    assert_eq!(passes(&limits[0], 0), 2, "three of the new five were spent");
    assert_eq!(passes(&limits[1], 7), 3, "another key: a full budget");
    assert_eq!(passes(&limits[2], 0), 3, "a new place: a full budget");
    assert_eq!(passes(&next.limits_of(1)[0], 0), 3, "a new name");
    // A request under the standing document is charged in the same counter.
    assert_eq!(
        standing.limits_of(0)[0].charge(0, 0, 0, |_| ()),
        Answer::WouldRefuse,
        "one counter under both documents"
    );
    assert_eq!(counted(&next, "budget")[0], (5, 4, 1));
}

/// The upkeep's pass drops each counter of a limit by tenant that has
/// filled again, so a limit holds the tenants that spent within the last
/// minute. A counter that has not filled stays.
#[test]
fn the_upkeeps_pass_drops_the_counters_that_have_filled_again() {
    let clock = DecisionClock::new();
    let start = Instant::now();
    let mut admitted = Admitted::new(1, u64::MAX);
    admitted.limit("budget", vec![requests(RateLimitBy::Tenant, 60)], [0]);
    let limit = &admitted.limits_of(0)[0];
    let at = |seconds: u64| start + Duration::from_secs(seconds);
    for tenant in 1..=3 {
        limit.charge(tenant, 0, clock.micros(at(0)), |_| ());
    }
    admitted.swept(&clock, at(0));
    assert_eq!(
        counted(&admitted, "budget"),
        [(3, 0, 3)],
        "none has filled again at the instant it spent"
    );
    // The third tenant spends forty more half a minute on.
    for _ in 0..40 {
        limit.charge(3, 0, clock.micros(at(30)), |_| ());
    }
    admitted.swept(&clock, at(31));
    assert_eq!(
        counted(&admitted, "budget"),
        [(43, 0, 1)],
        "one request fills again in a second: the two that spent one are dropped"
    );
    admitted.swept(&clock, at(60));
    assert_eq!(
        counted(&admitted, "budget"),
        [(43, 0, 1)],
        "forty requests fill again in forty seconds"
    );
    admitted.swept(&clock, at(71));
    assert_eq!(counted(&admitted, "budget"), [(43, 0, 0)]);
}

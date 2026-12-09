//! The cases of what the engine keeps of an admission's limits: whose
//! limits a binding's requests are charged in, what the limits ask of a
//! host, how a limit goes on across a document, and the upkeep's pass. The
//! counters' own cases stand with them
//! (tests/unit/engine/framework/limits).

use std::time::{Duration, Instant};

use super::Admitted;
use crate::{
    document::spec::PolicySpec,
    engine::{
        framework::{
            limits::{judge, Limit},
            Engine,
        },
        records::DecisionClock,
    },
};

/// A limit of `requests` requests a minute, in a host that holds the whole budget.
fn requests(requests: u32) -> Limit {
    Limit::new([Some(requests), None, None], 1.0)
}

/// What the limits of the admission `name` counted under `admitted`, in
/// their list's order: the requests each passed and those it refused,
/// and the counters it holds.
fn counted(admitted: &Admitted, name: &str) -> Vec<(u64, u64, usize)> {
    let mut limits = Vec::new();
    admitted.limit_counts(|admission, place, counts| {
        if admission == name {
            assert_eq!(place, limits.len(), "the limits in the list's order");
            let [passed, refused, _] = counts.results;
            limits.push((passed, refused, counts.counters));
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
    let mut admitted = Admitted::new(4, u64::MAX);
    assert!(!admitted.has_limits() && !admitted.has_load_limits());
    let two = vec![requests(3), requests(9)];
    admitted.limit("first", two, [0, 2]);
    admitted.limit("second", vec![requests(1)], [1]);
    assert!(admitted.has_limits() && !admitted.has_load_limits());
    let list = |at| {
        admitted
            .limited_of(at)
            .map(|(limits, name)| (limits.len(), name))
    };
    assert_eq!(list(0), Some((2, "first")));
    assert_eq!(list(1), Some((1, "second")));
    assert_eq!(list(2), list(0), "one admission, two bindings");
    assert_eq!(list(3), None, "a binding with no admission");
    assert_eq!(list(4), None, "past the bindings");
    for at in 0..3 {
        assert!(admitted.named_at(at), "binding {at}");
        assert_eq!(admitted.of_binding(at), None, "no load limit, no hold");
    }
    assert!(!admitted.named_at(3));
    // The two bindings of one admission spend a tenant's one budget.
    let charge =
        |at| judge(admitted.limits_of(at), 7, 0, 0).map(|no_room| no_room.retry_after_secs);
    assert_eq!(
        [charge(0), charge(2), charge(0)],
        [None; 3],
        "three requests a minute"
    );
    assert_eq!(charge(2), Some(20));
    assert_eq!(charge(1), None, "the other admission's own budget");
    assert_eq!(counted(&admitted, "first"), [(3, 1, 1), (3, 0, 1)]);
    assert_eq!(counted(&admitted, "second"), [(1, 0, 1)]);
}

/// Each rate limit asks for the tenant. A limit of tokens asks for the
/// request's size too. Neither limit reads load reports.
#[test]
fn every_limit_asks_for_the_tenant_and_a_limit_of_tokens_asks_for_the_size() {
    let preset = PolicySpec::preset("round_robin").expect("a built-in preset");
    let mut engine = preset.validate().expect("the preset validates");
    let mut asked = |limit: Limit| {
        let mut admitted = Admitted::new(1, u64::MAX);
        admitted.limit("budget", vec![limit], [0]);
        let needs = admitted.needs();
        engine.admit(admitted);
        (needs, engine.asks_of_callers())
    };
    assert_eq!(asked(requests(600)), ((false, false), (true, false)));
    let sized = Limit::new([None, Some(1000), None], 1.0);
    assert_eq!(asked(sized), ((false, true), (true, false)));
}

/// A limit goes on at its admission's name and place in the list: what
/// was spent under the standing document is spent under the next, against
/// the next one's amount, and the counts go on. A place that gains an
/// output budget starts full, and so does a limit past the standing list
/// and an admission of a new name.
#[test]
fn a_limit_goes_on_at_its_place_under_its_admissions_name() {
    let mut standing = Admitted::new(1, u64::MAX);
    let stood = vec![requests(3), requests(3)];
    standing.limit("budget", stood, [0]);
    for limit in standing.limits_of(0) {
        assert_eq!(limit.passes(4, 0), 3, "three of four find room");
    }

    let mut next = Admitted::new(2, u64::MAX);
    let kept = vec![
        requests(5),
        Limit::new([Some(3), None, Some(30)], 1.0),
        requests(3),
    ];
    next.limit("budget", kept, [0]);
    next.limit("other", vec![requests(3)], [1]);
    next.succeed(&standing);
    assert_eq!(
        counted(&next, "budget"),
        [(3, 1, 0), (0, 0, 0), (0, 0, 0)],
        "the first place keeps its counts"
    );
    let limits = next.limits_of(0);
    assert_eq!(
        limits[0].passes(4, 0),
        2,
        "three of the new five were spent"
    );
    assert_eq!(
        limits[1].passes(4, 0),
        3,
        "an output budget that comes: a full budget"
    );
    assert_eq!(limits[2].passes(4, 0), 3, "a new place: a full budget");
    assert_eq!(next.limits_of(1)[0].passes(4, 0), 3, "a new name");
    // A request under the standing document is charged in the same counter.
    assert_eq!(
        judge(&standing.limits_of(0)[..1], 0, 0, 0).map(|refusal| refusal.retry_after_secs),
        Some(60),
        "one counter under both documents"
    );
    assert_eq!(counted(&next, "budget")[0], (5, 4, 0));
}

/// The engines' own take-over carries a limit's counters
/// (`Engine::succeed`): a host with a store of its own keeps what was
/// spent where it swaps engines, as the apply of an engine in its host's
/// process does.
#[test]
fn the_engines_own_take_over_carries_a_limits_counters() {
    let limited = |amount: u32| {
        let preset = PolicySpec::preset("round_robin").expect("a built-in preset");
        let mut engine = preset.validate().expect("the preset validates");
        let mut admitted = Admitted::new(1, u64::MAX);
        admitted.limit("budget", vec![requests(amount)], [0]);
        engine.admit(admitted);
        engine
    };
    let limit_of = |engine: &Engine| {
        let admitted = engine.admitted().expect("an admission");
        admitted.limits_of(0)[0].passes(4, 0)
    };
    let standing = limited(3);
    assert_eq!(limit_of(&standing), 3, "three of four find room");
    let next = limited(5);
    next.succeed(&standing);
    assert_eq!(limit_of(&next), 2, "three of the new five were spent");
}

/// The upkeep's pass drops each tenant's counter once it has
/// filled again, so a limit holds the tenants that spent within the last
/// minute. A counter that has not filled stays.
#[test]
fn the_upkeeps_pass_drops_the_counters_that_have_filled_again() {
    let clock = DecisionClock::new();
    let start = Instant::now();
    let mut admitted = Admitted::new(1, u64::MAX);
    admitted.limit("budget", vec![requests(60)], [0]);
    let limits = admitted.limits_of(0);
    let at = |seconds: u64| start + Duration::from_secs(seconds);
    for tenant in 1..=3 {
        assert_eq!(judge(limits, tenant, 0, clock.micros(at(0))), None);
    }
    admitted.swept(&clock, at(0));
    assert_eq!(
        counted(&admitted, "budget"),
        [(3, 0, 3)],
        "none has filled again at the instant it spent"
    );
    // The third tenant spends forty more half a minute on.
    for _ in 0..40 {
        assert_eq!(judge(limits, 3, 0, clock.micros(at(30))), None);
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

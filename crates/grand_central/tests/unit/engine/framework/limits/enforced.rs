use std::thread;

use super::*;

fn enforcing(by: RateLimitBy, requests: Option<u32>, tokens: Option<u32>) -> Limit {
    Limit::new(by, requests, tokens, 1.0).enforcing(true)
}

fn read(limits: &[Limit]) -> Vec<([u64; 5], usize)> {
    limits.iter().map(Limit::tally).collect()
}

fn judge(limits: &[Limit], tenant: u64, tokens: u32, now: u64) -> Option<u16> {
    let enforces = limits.iter().any(Limit::enforces);
    let refused = super::judge(limits, enforces, tenant, tokens, now, |_| ());
    refused.map(|no_room| no_room.retry_after_secs)
}

#[test]
fn a_limit_that_enforces_refuses_the_request_it_has_no_room_for() {
    let limits = [enforcing(RateLimitBy::Admission, Some(6), None)];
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
    assert_eq!(
        read(&limits),
        [([6, 1, 0, 0, 0], 1)],
        "six passed, one refused"
    );
    let later = MINUTE + 4 * SECOND + SECOND / 2;
    assert_eq!(judge(&limits, NOBODY, 10, later), Some(6));
    let later = MINUTE + 10 * SECOND + SECOND / 2;
    assert_eq!(judge(&limits, NOBODY, 10, later), None);
    assert_eq!(judge(&limits, NOBODY, 10, later), Some(10));
    assert_eq!(read(&limits), [([7, 3, 0, 0, 0], 1)]);
}

/// Zero means no retry can help. A temporary refusal has a minimum wait of one second.
#[test]
fn a_request_over_a_whole_budget_is_told_that_no_retry_helps() {
    let limits = [enforcing(RateLimitBy::Admission, None, Some(100))];
    assert_eq!(
        judge(&limits, NOBODY, 101, MINUTE),
        Some(0),
        "over the whole budget"
    );
    assert_eq!(
        read(&limits),
        [([0, 1, 0, 0, 0], 1)],
        "refused, and nothing taken"
    );
    assert_eq!(
        judge(&limits, NOBODY, 100, MINUTE),
        None,
        "the whole budget fits"
    );
    assert_eq!(judge(&limits, NOBODY, 1, MINUTE), Some(1));
    assert_eq!(judge(&limits, NOBODY, 50, MINUTE), Some(30));
    assert_eq!(
        judge(&limits, NOBODY, 101, MINUTE),
        Some(0),
        "and never for more"
    );
    assert_eq!(read(&limits), [([1, 4, 0, 0, 0], 1)]);
}

#[test]
fn the_limits_that_enforce_answer_together_and_a_refused_request_charges_none() {
    let limits = [
        enforcing(RateLimitBy::Admission, Some(3), None),
        enforcing(RateLimitBy::Tenant, None, Some(20)),
    ];
    let (a, b, c) = (tenant(1), tenant(2), tenant(3));
    assert_eq!(judge(&limits, a, 10, MINUTE), None);
    assert_eq!(judge(&limits, a, 10, MINUTE), None);
    assert_eq!(read(&limits), [([2, 0, 0, 0, 0], 1), ([2, 0, 0, 0, 0], 1)]);
    assert_eq!(judge(&limits, a, 10, MINUTE), Some(30));
    assert_eq!(
        read(&limits),
        [([2, 0, 0, 0, 0], 1), ([2, 1, 0, 0, 0], 1)],
        "a limit with room counts nothing for a request another refuses"
    );
    assert_eq!(judge(&limits, b, 10, MINUTE), None, "the admission's third");
    assert_eq!(judge(&limits, b, 10, MINUTE), Some(20));
    assert_eq!(read(&limits), [([3, 1, 0, 0, 0], 1), ([3, 1, 0, 0, 0], 2)]);
    assert_eq!(judge(&limits, a, 10, MINUTE), Some(30));
    assert_eq!(read(&limits), [([3, 2, 0, 0, 0], 1), ([3, 2, 0, 0, 0], 2)]);
    assert_eq!(judge(&limits, c, 10, MINUTE), Some(20));
    assert_eq!(read(&limits), [([3, 3, 0, 0, 0], 1), ([3, 2, 0, 0, 0], 2)]);
    assert_eq!(judge(&limits, c, 21, MINUTE), Some(0));
    assert_eq!(read(&limits), [([3, 4, 0, 0, 0], 1), ([3, 3, 0, 0, 0], 2)]);
}

#[test]
fn a_limit_that_does_not_enforce_judges_behind_those_that_do() {
    let limits = [
        Limit::new(RateLimitBy::Admission, Some(1), None, 1.0),
        enforcing(RateLimitBy::Admission, None, Some(30)),
        Limit::new(RateLimitBy::Tenant, None, Some(25), 1.0),
        Limit::new(RateLimitBy::Admission, Some(100), None, 1.0),
    ];
    let (a, b) = (tenant(1), tenant(2));
    assert_eq!(judge(&limits, a, 10, MINUTE), None);
    assert_eq!(
        judge(&limits, a, 10, MINUTE),
        None,
        "a counted limit refuses nothing"
    );
    assert_eq!(
        read(&limits),
        [
            ([1, 0, 1, 0, 0], 1),
            ([2, 0, 0, 0, 0], 1),
            ([2, 0, 0, 0, 0], 1),
            ([2, 0, 0, 0, 0], 1)
        ]
    );
    assert_eq!(judge(&limits, a, 20, MINUTE), Some(20));
    assert_eq!(
        read(&limits),
        [
            ([1, 0, 2, 0, 0], 1),
            ([2, 1, 0, 0, 0], 1),
            ([2, 0, 1, 0, 0], 1),
            ([2, 0, 0, 0, 0], 1)
        ]
    );
    assert_eq!(judge(&limits, a, 5, MINUTE), None);
    assert_eq!(
        read(&limits),
        [
            ([1, 0, 3, 0, 0], 1),
            ([3, 1, 0, 0, 0], 1),
            ([3, 0, 1, 0, 0], 1),
            ([3, 0, 0, 0, 0], 1)
        ]
    );
    assert_eq!(judge(&limits, b, 10, MINUTE), Some(10));
    assert_eq!(
        read(&limits),
        [
            ([1, 0, 4, 0, 0], 1),
            ([3, 2, 0, 0, 0], 1),
            ([3, 0, 1, 0, 0], 1),
            ([3, 0, 0, 0, 0], 1)
        ]
    );
    assert_eq!(judge(&limits, NOBODY, 31, MINUTE), Some(0));
    assert_eq!(
        read(&limits),
        [
            ([1, 0, 5, 0, 0], 1),
            ([3, 3, 0, 0, 0], 1),
            ([3, 0, 2, 0, 0], 1),
            ([3, 0, 0, 0, 0], 1)
        ]
    );
}

#[test]
fn a_request_that_states_no_tenant_shares_a_fallback_budget_under_an_enforced_limit() {
    let limits = [
        enforcing(RateLimitBy::Tenant, Some(1), None),
        enforcing(RateLimitBy::Admission, Some(3), None),
    ];
    assert_eq!(judge(&limits, NOBODY, 0, MINUTE), None);
    assert_eq!(judge(&limits, NOBODY, 0, MINUTE), Some(60));
    assert_eq!(read(&limits), [([0, 1, 0, 1, 0], 0), ([1, 0, 0, 0, 0], 1)]);
    assert_eq!(limits[0].says(), [Answer::NoTenant]);
    let (a, b) = (tenant(1), tenant(2));
    assert_eq!(judge(&limits, a, 0, MINUTE), None);
    assert_eq!(judge(&limits, b, 0, MINUTE), None);
    assert_eq!(read(&limits), [([2, 1, 0, 1, 0], 2), ([3, 0, 0, 0, 0], 1)]);
    assert_eq!(judge(&limits, NOBODY, 0, MINUTE), Some(60));
    assert_eq!(
        read(&limits),
        [([2, 2, 0, 1, 0], 2), ([3, 1, 0, 0, 0], 1)],
        "both the no-tenant fallback and admission budgets are spent"
    );
    assert_eq!(judge(&limits, a, 0, MINUTE), Some(60));
    assert_eq!(read(&limits), [([2, 3, 0, 1, 0], 2), ([3, 2, 0, 0, 0], 1)]);
}

#[test]
fn a_new_tenant_past_the_bound_shares_a_fallback_budget_under_an_enforced_limit() {
    let limits = [enforcing(RateLimitBy::Tenant, Some(1), Some(5))];
    let tenants = u64::try_from(TENANTS).expect("a count that fits");
    for number in 0..tenants {
        assert_eq!(judge(&limits, tenant(number), 0, MINUTE), None);
    }
    assert_eq!(limits[0].held(), TENANTS);
    let new = tenant(tenants);
    assert_eq!(
        judge(&limits, new, 9, MINUTE),
        Some(0),
        "over the fallback budget: no retry helps and nothing is taken"
    );
    assert_eq!(judge(&limits, new, 0, MINUTE), None);
    assert_eq!(judge(&limits, tenant(tenants + 1), 0, MINUTE), Some(60));
    assert_eq!(limits[0].counted("past-bound"), 1);
    assert_eq!(limits[0].counted("refused"), 2);
    assert_eq!(limits[0].held(), TENANTS);
    assert_eq!(limits[0].says(), [Answer::PastBound]);
    assert_eq!(judge(&limits, tenant(0), 0, MINUTE), Some(60));
    assert_eq!(limits[0].counted("refused"), 3);
}

#[test]
fn the_look_finds_room_exactly_where_the_charge_does() {
    let (mut with_room, mut without) = (0, 0);
    for (requests, tokens) in [(Some(3), None), (None, Some(20)), (Some(3), Some(20))] {
        let budget = Budget::of([requests, tokens, None, None, None, None], 0.5);
        for halves in 0..=4_u32 {
            for quarters in 0..=44_u32 {
                for asked in [0.0, 0.25, 1.0, 9.75, 10.0, 10.25] {
                    let stood = Counter::<PLAIN> {
                        spent: [f64::from(halves) / 2.0, f64::from(quarters) / 4.0],
                        refilled_at: 0,
                    };
                    let (mut charged, mut taken) = (stood, stood);
                    let room = charged.charge(&budget, asked, 0);
                    let looked = stood.wait(&budget, asked) == Wait::None;
                    assert_eq!(looked, room, "{stood:?} asked {asked}");
                    if room {
                        taken.take(asked);
                        assert_eq!(
                            taken.spent.map(f64::to_bits),
                            charged.spent.map(f64::to_bits),
                            "{stood:?} asked {asked}"
                        );
                        with_room += 1;
                    } else {
                        without += 1;
                    }
                }
            }
        }
    }
    assert!(with_room > 100 && without > 100, "{with_room} {without}");
}

#[test]
fn the_limits_of_one_request_are_held_together_at_many_threads() {
    let limits = [
        enforcing(RateLimitBy::Admission, Some(1_000), None),
        enforcing(RateLimitBy::Tenant, Some(200), None),
    ];
    let passed: usize = thread::scope(|scope| {
        let asking = |number: u64| {
            let limits = &limits;
            scope.spawn(move || {
                let passes = |_: &usize| judge(limits, tenant(number), 0, MINUTE).is_none();
                (0..400).filter(passes).count()
            })
        };
        let threads: Vec<_> = (0..8).map(asking).collect();
        let passed = threads
            .into_iter()
            .map(|asked| asked.join().expect("a thread that asked"));
        passed.sum()
    });
    // Tenants allow 1,600. Charging their refusals could waste part of the admission's 1,000.
    assert_eq!(passed, 1_000);
    let (by_admission, by_tenant) = (limits[0].tally(), limits[1].tally());
    assert_eq!(
        (by_admission.0[0], by_tenant.0[0]),
        (1_000, 1_000),
        "charged in both or in neither"
    );
    assert!((5..=8).contains(&by_tenant.1), "{} tenants", by_tenant.1);
    let refused = 8 * 400 - 1_000;
    let (by_admission, by_tenant) = (by_admission.0[1], by_tenant.0[1]);
    assert!(
        by_admission <= refused && by_tenant <= refused,
        "{by_admission} {by_tenant}"
    );
    assert!(
        by_admission + by_tenant >= refused,
        "{by_admission} {by_tenant}"
    );
}

#[test]
fn a_limit_takes_its_documents_mode_and_keeps_what_was_spent() {
    let standing = [Limit::new(RateLimitBy::Admission, Some(2), None, 1.0)];
    for _ in 0..3 {
        assert_eq!(judge(&standing, NOBODY, 0, MINUTE), None, "counted alone");
    }
    assert_eq!(read(&standing), [([2, 0, 1, 0, 0], 1)]);
    let enforced = [enforcing(RateLimitBy::Admission, Some(2), None)];
    enforced[0].succeed(&standing[0]);
    assert_eq!(
        judge(&enforced, NOBODY, 0, MINUTE),
        Some(30),
        "what was spent is spent"
    );
    assert_eq!(read(&enforced), [([2, 1, 1, 0, 0], 1)], "the counts go on");
    let again = [Limit::new(RateLimitBy::Admission, Some(2), None, 1.0)];
    again[0].succeed(&enforced[0]);
    assert_eq!(judge(&again, NOBODY, 0, MINUTE), None);
    assert_eq!(read(&again), [([2, 1, 2, 0, 0], 1)]);
}

#[test]
fn enforced_no_tenant_fallback_budget_refuses_requests_and_tokens_ignoring_named_overrides() {
    let vip = tenant(42);
    let limits = [Limit::new(RateLimitBy::Tenant, Some(2), Some(100), 1.0)
        .naming(
            [(vip, [Some(10), Some(1_000), None, None, None, None])],
            1.0,
        )
        .enforcing(true)];
    assert_eq!(judge(&limits, NOBODY, 60, MINUTE), None);
    assert_eq!(judge(&limits, NOBODY, 60, MINUTE), Some(12));
    assert_eq!(judge(&limits, NOBODY, 40, MINUTE), None);
    assert_eq!(judge(&limits, NOBODY, 0, MINUTE), Some(30));
    assert_eq!(judge(&limits, NOBODY, 101, MINUTE), Some(0));
    assert_eq!(limits[0].counted("no-tenant"), 2);
    assert_eq!(limits[0].counted("refused"), 3);
    assert_eq!(limits[0].read().refused, [2, 1, 0, 0, 0, 0]);
    assert_eq!(limits[0].held(), 0);
    assert_eq!(limits[0].says(), [Answer::NoTenant]);
    assert_eq!(judge(&limits, vip, 500, MINUTE), None);
    assert_eq!(judge(&limits, tenant(1), 100, MINUTE), None);
}

#[test]
fn enforced_past_bound_fallback_budget_refuses_overflow_tenants_and_isolates_tracked_tenants() {
    let vip = tenant(u64::try_from(TENANTS).expect("fits"));
    let other_overflow = tenant(u64::try_from(TENANTS + 1).expect("fits"));
    let limits = [Limit::new(RateLimitBy::Tenant, Some(2), None, 1.0)
        .naming([(vip, [Some(10), None, None, None, None, None])], 1.0)
        .enforcing(true)];
    for number in 0..TENANTS as u64 {
        assert_eq!(judge(&limits, tenant(number), 0, MINUTE), None);
    }
    assert_eq!(limits[0].held(), TENANTS);
    assert_eq!(judge(&limits, vip, 0, MINUTE), None);
    assert_eq!(judge(&limits, other_overflow, 0, MINUTE), None);
    assert_eq!(judge(&limits, vip, 0, MINUTE), Some(30));
    assert_eq!(judge(&limits, other_overflow, 0, MINUTE), Some(30));
    assert_eq!(limits[0].counted("past-bound"), 2);
    assert_eq!(limits[0].counted("refused"), 2);
    assert_eq!(limits[0].held(), TENANTS);
    assert_eq!(limits[0].says(), [Answer::PastBound]);
    assert_eq!(judge(&limits, tenant(0), 0, MINUTE), None);
    assert_eq!(judge(&limits, tenant(0), 0, MINUTE), Some(30));
    assert_eq!(judge(&limits, NOBODY, 0, MINUTE), None);
    assert_eq!(judge(&limits, NOBODY, 0, MINUTE), None);
    assert_eq!(judge(&limits, NOBODY, 0, MINUTE), Some(30));
}

#[test]
fn enforced_past_bound_fallback_budget_refuses_tokens_and_trues_up_without_corrupting_tracked_slots(
) {
    let limits = [Limit::new(RateLimitBy::Tenant, None, Some(100), 1.0).enforcing(true)];
    for number in 0..TENANTS as u64 {
        assert_eq!(
            judge_marking(&limits, tenant(number), 1, MINUTE, |_| ()),
            Ok(1)
        );
    }
    let overflow = tenant(TENANTS as u64);
    let passed = judge_marking(&limits, overflow, 60, MINUTE, |_| ()).expect("fits fallback");
    let word = Charged::first(&limits, 0, passed, overflow, 60);
    assert!(word.any());
    assert_eq!(
        judge_marking(&limits, tenant(TENANTS as u64 + 1), 50, MINUTE, |_| ()),
        Err(NoRoom {
            retry_after_secs: 6,
            amount: Some(LimitAmount::Tokens),
        })
    );
    limits[0].sweep(MINUTE + 2 * SECOND);
    assert_eq!(limits[0].held(), 0);
    let tracked_word = judge_marking(&limits, overflow, 50, MINUTE + 2 * SECOND, |_| ())
        .expect("own slot after sweep");
    assert_eq!(tracked_word, 1);
    let counts = EndCounts {
        tokens_in: 10,
        tokens_out: 0,
        tokens_cached: 0,
    };
    true_up(&limits, false, word, counts, false, || MINUTE + 2 * SECOND);
    assert_eq!(
        judge_marking(&limits, overflow, 51, MINUTE + 2 * SECOND, |_| ()),
        Err(NoRoom {
            retry_after_secs: 1,
            amount: Some(LimitAmount::Tokens),
        }),
        "overflow refund must not touch the tenant's later tracked slot"
    );
}

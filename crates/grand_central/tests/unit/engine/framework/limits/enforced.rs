//! The cases of an admission's limits that enforce: the limits of one
//! request answer together, a request that one of them refuses charges
//! none, and its refusal says how long it is kept out.

use std::thread;

use super::*;

/// A limit by `by` in `enforce`, of `requests` requests and `tokens`
/// tokens a minute, in a host that holds the whole of them.
fn enforcing(by: RateLimitBy, requests: Option<u32>, tokens: Option<u32>) -> Limit {
    Limit::new(by, requests, tokens, 1.0).enforcing(true)
}

/// What each limit of `limits` counted by the series' five results, and
/// the counters it holds.
fn read(limits: &[Limit]) -> Vec<([u64; 5], usize)> {
    limits.iter().map(Limit::tally).collect()
}

/// What the limits of `limits` answer one request
/// ([`judge`](crate::engine::framework::limits::judge)), under the word
/// the engine keeps of a list: whether a limit of it enforces. The answer
/// is the retry hint of a refusal; the cases of the amount it names stand
/// beside these (`amounts`).
fn judge(limits: &[Limit], tenant: u64, tokens: u32, now: u64) -> Option<u16> {
    let enforces = limits.iter().any(Limit::enforces);
    let refused = super::judge(limits, enforces, tenant, tokens, now, |_| ());
    refused.map(|no_room| no_room.retry_after_secs)
}

/// A limit that enforces refuses the request it has no room for, with the
/// seconds until it has: what the request lacks, at the budget's refill,
/// rounded up. The refused request takes nothing, so the wait runs down
/// with the clock, and the request passes once its part has come back.
#[test]
fn a_limit_that_enforces_refuses_the_request_it_has_no_room_for() {
    // Six requests a minute: one comes back every ten seconds.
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
    // Four and a half seconds on, five and a half are left, rounded up.
    let later = MINUTE + 4 * SECOND + SECOND / 2;
    assert_eq!(judge(&limits, NOBODY, 10, later), Some(6));
    // Ten and a half seconds on the request has room, and the next one
    // waits the nine and a half seconds that its own part lacks.
    let later = MINUTE + 10 * SECOND + SECOND / 2;
    assert_eq!(judge(&limits, NOBODY, 10, later), None);
    assert_eq!(judge(&limits, NOBODY, 10, later), Some(10));
    assert_eq!(read(&limits), [([7, 3, 0, 0, 0], 1)]);
}

/// A request that asks more than a whole budget is refused with a hint of
/// zero: no wait brings room for it, so no retry helps. A request that the
/// whole budget holds waits for what it lacks, one second at the least.
#[test]
fn a_request_over_a_whole_budget_is_told_that_no_retry_helps() {
    // A hundred tokens a minute.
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
    // One token lacks: six tenths of a second, counted as one.
    assert_eq!(judge(&limits, NOBODY, 1, MINUTE), Some(1));
    // Fifty lack: half a minute.
    assert_eq!(judge(&limits, NOBODY, 50, MINUTE), Some(30));
    assert_eq!(
        judge(&limits, NOBODY, 101, MINUTE),
        Some(0),
        "and never for more"
    );
    assert_eq!(read(&limits), [([1, 4, 0, 0, 0], 1)]);
}

/// The limits of one admission that enforce answer a request together. A
/// request that one of them refuses charges none of them: a limit with
/// room for it takes nothing and counts nothing. The hint is the longest
/// wait among the limits that refused. A new tenant that is refused
/// leaves no counter behind.
#[test]
fn the_limits_that_enforce_answer_together_and_a_refused_request_charges_none() {
    // Three requests a minute for the admission, twenty tokens a tenant.
    let limits = [
        enforcing(RateLimitBy::Admission, Some(3), None),
        enforcing(RateLimitBy::Tenant, None, Some(20)),
    ];
    let (a, b, c) = (tenant(1), tenant(2), tenant(3));
    assert_eq!(judge(&limits, a, 10, MINUTE), None);
    assert_eq!(judge(&limits, a, 10, MINUTE), None);
    assert_eq!(read(&limits), [([2, 0, 0, 0, 0], 1), ([2, 0, 0, 0, 0], 1)]);
    // The tenant's twenty are spent: ten lack, half its minute. The
    // admission has room for a third request, and keeps it.
    assert_eq!(judge(&limits, a, 10, MINUTE), Some(30));
    assert_eq!(
        read(&limits),
        [([2, 0, 0, 0, 0], 1), ([2, 1, 0, 0, 0], 1)],
        "a limit with room counts nothing for a request another refuses"
    );
    assert_eq!(judge(&limits, b, 10, MINUTE), None, "the admission's third");
    // The admission's three are spent: one lacks, a third of its minute.
    // The second tenant has room for ten more, and keeps it.
    assert_eq!(judge(&limits, b, 10, MINUTE), Some(20));
    assert_eq!(read(&limits), [([3, 1, 0, 0, 0], 1), ([3, 1, 0, 0, 0], 2)]);
    // Both refuse the first tenant: the longest wait is said.
    assert_eq!(judge(&limits, a, 10, MINUTE), Some(30));
    assert_eq!(read(&limits), [([3, 2, 0, 0, 0], 1), ([3, 2, 0, 0, 0], 2)]);
    // A third tenant is refused by the admission's limit alone, and takes
    // no place in the tenants' table.
    assert_eq!(judge(&limits, c, 10, MINUTE), Some(20));
    assert_eq!(read(&limits), [([3, 3, 0, 0, 0], 1), ([3, 2, 0, 0, 0], 2)]);
    // Over the whole of a tenant's budget no retry helps, whoever asks.
    assert_eq!(judge(&limits, c, 21, MINUTE), Some(0));
    assert_eq!(read(&limits), [([3, 4, 0, 0, 0], 1), ([3, 3, 0, 0, 0], 2)]);
}

/// A limit that does not enforce judges alone, behind those that do. A
/// request that goes on is charged in it where it has room. One that a
/// limit refuses takes nothing of it: it is counted as one this limit
/// would refuse where it has no room for it either, and as nothing where
/// it has, by admission and by tenant alike.
#[test]
fn a_limit_that_does_not_enforce_judges_behind_those_that_do() {
    // One request a minute is counted, thirty tokens a minute are
    // enforced, twenty-five tokens a tenant are counted, and so are a
    // hundred requests a minute, which no request of the case lacks.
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
    // Twenty more are ten over the enforced thirty: a third of a minute.
    // The first two counted limits have no room for the request, and each
    // says so. The last has room, and counts nothing.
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
    // The refused request took nothing: five more fit the tenant's
    // twenty-five exactly.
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
    // Another tenant is refused by the enforced limit. Its own limit has
    // room: it counts nothing, and keeps no counter for the tenant.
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
    // A refused request that states no tenant is nothing to a limit by
    // tenant: no limit passed it.
    assert_eq!(judge(&limits, NOBODY, 31, MINUTE), Some(0));
    assert_eq!(
        read(&limits),
        [
            ([1, 0, 5, 0, 0], 1),
            ([3, 3, 0, 0, 0], 1),
            ([3, 0, 1, 0, 0], 1),
            ([3, 0, 0, 0, 0], 1)
        ]
    );
}

/// A request that states no tenant passes a limit by tenant that enforces
/// uncounted, as it passes one that does not, and the limit says so once.
/// It is counted so where the request goes on: a request that another
/// limit refuses was passed by no limit.
#[test]
fn a_request_that_states_no_tenant_passes_a_limit_by_tenant_that_enforces() {
    // One request a minute a tenant, three for the admission.
    let limits = [
        enforcing(RateLimitBy::Tenant, Some(1), None),
        enforcing(RateLimitBy::Admission, Some(3), None),
    ];
    assert_eq!(judge(&limits, NOBODY, 0, MINUTE), None);
    assert_eq!(judge(&limits, NOBODY, 0, MINUTE), None);
    assert_eq!(read(&limits), [([0, 0, 0, 2, 0], 0), ([2, 0, 0, 0, 0], 1)]);
    assert_eq!(limits[0].says(), [Answer::NoTenant]);
    // A tenant that states itself is held to its one request.
    let a = tenant(1);
    assert_eq!(judge(&limits, a, 0, MINUTE), None);
    assert_eq!(read(&limits), [([1, 0, 0, 2, 0], 1), ([3, 0, 0, 0, 0], 1)]);
    // The admission's three are spent: one lacks, a third of its minute.
    assert_eq!(judge(&limits, NOBODY, 0, MINUTE), Some(20));
    assert_eq!(
        read(&limits),
        [([1, 0, 0, 2, 0], 1), ([3, 1, 0, 0, 0], 1)],
        "refused: the limit by tenant passed nothing"
    );
    // The tenant's own one is spent too: its whole minute is the longest.
    assert_eq!(judge(&limits, a, 0, MINUTE), Some(60));
    assert_eq!(read(&limits), [([1, 1, 0, 2, 0], 1), ([3, 2, 0, 0, 0], 1)]);
}

/// A limit by tenant that enforces counts its most tenants, and a new
/// tenant past them passes it uncounted, as under a limit that does not
/// enforce: it is not judged, whatever it asks. A tenant that the table
/// holds is judged on.
#[test]
fn a_new_tenant_past_the_bound_passes_a_limit_that_enforces_uncounted() {
    // One request and five tokens a minute a tenant.
    let limits = [enforcing(RateLimitBy::Tenant, Some(1), Some(5))];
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
    assert_eq!(limits[0].says(), [Answer::PastBound]);
    // A tenant with a counter is held to its budget.
    assert_eq!(judge(&limits, tenant(0), 0, MINUTE), Some(60));
    assert_eq!(limits[0].counted("refused"), 1);
}

/// The look says no wait exactly where the charge finds room, and what a
/// request takes behind a look is what a charge takes: one rule of room,
/// whichever road a limit judges by.
#[test]
fn the_look_finds_room_exactly_where_the_charge_does() {
    let (mut with_room, mut without) = (0, 0);
    for (requests, tokens) in [(Some(3), None), (None, Some(20)), (Some(3), Some(20))] {
        // At a share of a half: a request and a half, and ten tokens.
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

/// One request's limits are looked at and charged under their locks held
/// together, at many threads too. A request is charged in each limit that
/// enforces or in none: no budget is spent on a request that another
/// limit refused, and none is overspent.
#[test]
fn the_limits_of_one_request_are_held_together_at_many_threads() {
    // A thousand requests a minute for the admission, two hundred a
    // tenant. Eight tenants ask four hundred each, at one instant.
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
    // The tenants' limit alone would pass sixteen hundred, and the
    // admission's passes a thousand of them. Had a request that a tenant's
    // limit refused been charged there, fewer would have passed.
    assert_eq!(passed, 1_000);
    let (by_admission, by_tenant) = (limits[0].tally(), limits[1].tally());
    assert_eq!(
        (by_admission.0[0], by_tenant.0[0]),
        (1_000, 1_000),
        "charged in both or in neither"
    );
    assert!((5..=8).contains(&by_tenant.1), "{} tenants", by_tenant.1);
    // Each refused request was refused by one limit or by both.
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

/// A pushed document's limit takes its own mode at once and keeps what the
/// standing limit spent: a limit that was counted enforces from its next
/// request on, and one that enforced is counted again.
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

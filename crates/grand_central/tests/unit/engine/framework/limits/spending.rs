use super::{
    super::spending::{sample, sample_delta, Replacement},
    *,
};

#[test]
fn copies_bind_the_budget_for_the_whole_time_between_sampling_and_installation() {
    let make = |tokens, share, seconds| {
        Limit::new(RateLimitBy::Admission, None, Some(tokens), share).bursting(seconds)
    };
    let full = make(60, 1.0, 60).fixed_budget_digest();
    assert!(full.is_some());
    for (tokens, share, seconds, same) in [
        (60, 1.0, 60, true),
        (60, 0.5, 60, false),
        (60, 1.0, 30, false),
        // The same bucket, but one request may ask up to 120 tokens of it.
        (120, 0.5, 60, false),
    ] {
        let digest = make(tokens, share, seconds).fixed_budget_digest();
        assert_eq!(digest == full, same, "{tokens} tokens at share {share}");
    }
    let moving = make(60, 1.0, 60).following();
    moving.turn(1, SECOND);
    assert!(moving.fixed_budget_digest().is_none());
}

#[test]
fn a_copy_pays_the_age_once_and_keeps_only_the_receivers_totals() {
    let make = || Limit::new(RateLimitBy::Admission, Some(240), None, 1.0);
    let leader = make();
    assert_eq!(leader.passes(241, MINUTE), 240);
    let before = leader.tally();
    let (keys, spent, blocked, _) = sample(&leader, MINUTE + SECOND).expect("one admission");
    assert!(keys.is_empty());
    assert_eq!(blocked, 0);
    assert_eq!(spent, [236.0]);
    assert_eq!(leader.tally(), before);
    assert_eq!(
        leader.passes(1, MINUTE),
        0,
        "sampling left the bucket alone"
    );

    let standby = make();
    assert_eq!(standby.passes(3, 0), 3);
    let replacement =
        Replacement::prepare(&standby, &[], &spent, 0, SECOND, 10, false).expect("one row");
    assert!(replacement.install(&standby, 10));
    assert_eq!(standby.tally(), ([3, 0, 0, 0, 0], 1));
    assert_eq!(standby.passes(20, 10 + 2 * SECOND), 16);
}

#[test]
fn a_charge_during_the_scan_dates_the_whole_sample_at_its_refill() {
    let limit = Limit::new(RateLimitBy::Tenant, Some(1), None, 1.0);
    assert_eq!(limit.charge(7, 0, 0, |_| ()), Answer::Passed);
    // A scan that began at one second reads a tenant charged at two.
    assert_eq!(limit.charge(9, 0, 2 * SECOND, |_| ()), Answer::Passed);
    let (keys, spent, blocked, at) = sample(&limit, SECOND).expect("two tenants");
    assert_eq!(at, 2 * SECOND);
    assert_eq!(
        Some((keys, spent, blocked, at)),
        sample(&limit, 2 * SECOND),
        "every counter is projected to the charge's refill"
    );
}

#[test]
fn a_sample_distinguishes_refill_rounding_from_spending() {
    for steps in [1, 2, 100, 1_000, 10_000] {
        let limit = Limit::new(RateLimitBy::Tenant, Some(1), None, 1.0);
        assert_eq!(limit.charge(7, 0, 0, |_| ()), Answer::Passed);
        let (_, first, ..) = sample(&limit, 0).expect("one tenant");
        for tick in 1..=steps {
            let now = tick * SECOND / steps;
            assert_eq!(limit.charge(7, 0, now, |_| ()), Answer::WouldRefuse);
        }
        let (_, later, ..) = sample(&limit, SECOND).expect("the same tenant");
        assert!(
            limit.refilled_to(&[7], &first, SECOND, &later),
            "{steps} refills"
        );
        assert!(!limit.refilled_to(&[7], &first, SECOND, &[0.0]));
        assert!(!limit.refilled_to(&[7], &first, SECOND, &[later[0] + 1.0]));
    }

    let limit = Limit::new(RateLimitBy::Admission, None, Some(60), 1.0);
    let debt = 4_000_000_000.0;
    for change in [-1.0, 0.0, 1.0] {
        let later = debt - 60.0 + change;
        assert_eq!(
            limit.refilled_to(&[], &[debt], MINUTE, &[later]),
            change == 0.0
        );
    }
}

#[test]
fn refilling_in_two_steps_does_not_look_like_a_new_charge_or_a_refund() {
    let limit = Limit::new(RateLimitBy::Tenant, Some(1), None, 1.0);
    assert_eq!(limit.charge(7, 0, 0, |_| ()), Answer::Passed);
    let (_, first, ..) = sample(&limit, SECOND).expect("one tenant");
    for second in 2..60 {
        let at = second * SECOND;
        let (_, next, ..) = sample(&limit, at).expect("one tenant");
        assert!(
            limit.refilled_to(&[7], &first, at - SECOND, &next),
            "second {second}"
        );
    }
    for changed in [[1.0], [0.5], [0.0]] {
        assert!(!limit.refilled_to(&[7], &first, SECOND, &changed));
    }
}

#[test]
fn a_tenants_copy_keeps_debt_and_blocks_unsafe_refunds_even_after_a_second_take() {
    let make = || Limit::new(RateLimitBy::Tenant, None, Some(60), 1.0);
    let key = (3_u64 << 32) + 1;
    let limit = make();
    let replacement =
        Replacement::prepare(&limit, &[key], &[90.5], 1 << 3, 0, SECOND, false).expect("a debt");
    assert!(replacement.install(&limit, SECOND));
    limit.true_up(key, -60.0, SECOND, true);
    let (keys, spent, blocked, _) = sample(&limit, 2 * SECOND).expect("one tenant");
    assert_eq!(blocked, 1 << 3);
    assert_eq!(keys, [key]);
    assert_eq!(spent, [89.5]);
    assert_eq!(limit.counted("past-bound"), 0);

    let next = make();
    assert!(
        Replacement::prepare(&next, &keys, &spent, 1 << 3, 0, 0, false)
            .expect("one tenant")
            .install(&next, 0)
    );
    assert_eq!(next.charge(key, 1, 0, |_| ()), Answer::WouldRefuse);
    assert_eq!(next.charge(tenant(1), 1, 0, |_| ()), Answer::Passed);
    assert_eq!(next.held(), 2);
    assert!(Replacement::prepare(&next, &[], &[], 0, 0, 0, false)
        .expect("an empty copy")
        .install(&next, 0));
    assert_eq!(next.held(), 0);
    assert_eq!(next.charge(key, 60, 0, |_| ()), Answer::Passed);
}

#[test]
fn a_tenant_passed_past_the_bound_blocks_refunds_in_its_shard_alone() {
    let limit = Limit::new(RateLimitBy::Tenant, Some(1), None, 1.0);
    for number in 0..TENANTS as u64 {
        assert_eq!(limit.charge(tenant(number), 0, 0, |_| ()), Answer::Passed);
    }
    let shard = 5;
    assert_eq!(
        limit.charge((shard << 32) + 1, 0, 0, |_| ()),
        Answer::PastBound
    );
    let (_, _, blocked, _) = sample(&limit, SECOND).expect("a full table");
    assert_eq!(blocked, 1 << shard);
}

#[test]
fn a_copy_keeps_the_configured_amounts_in_order_and_drops_a_refilled_tenant() {
    let limit = Limit::new(RateLimitBy::Tenant, Some(60), None, 1.0)
        .with_kinds([Some(60), None, Some(60), Some(60)], 1.0);
    assert_eq!(limit.amount_mask(), 0b11_0101);
    let row = [1.0, 2.0, 3.0, 4.0];
    assert!(Replacement::prepare(&limit, &[7], &row, 0, 0, 0, false)
        .expect("a sparse row")
        .install(&limit, 0));
    for (at, expected) in [(0, row.as_slice()), (MINUTE, &[][..])] {
        let (keys, spent, blocked, _) = sample(&limit, at).expect("a tenant table");
        assert_eq!(blocked, 0);
        assert_eq!(spent, expected);
        assert_eq!(keys.len(), usize::from(at == 0));
    }
    assert_eq!(limit.held(), 1, "sampling is not a sweep");
    limit.sweep(MINUTE);
    assert_eq!(limit.held(), 0);
}

#[test]
fn an_upkeep_pass_under_the_document_before_pays_an_installed_copy_nothing() {
    let requests = Limit::new(RateLimitBy::Tenant, Some(60), None, 1.0);
    let tokens = Limit::new(RateLimitBy::Tenant, None, Some(60), 1.0);
    tokens.succeed(&requests);
    let ready =
        Replacement::prepare(&tokens, &[7], &[60.0], 0, 0, SECOND, false).expect("one tenant");
    assert!(ready.install(&tokens, 3 * SECOND));
    requests.sweep(2 * SECOND);
    assert_eq!(tokens.held(), 1);
    assert_eq!(
        sample(&tokens, 3 * SECOND),
        Some((vec![7], vec![58.0], 0, 3 * SECOND))
    );
}

#[test]
fn a_sweep_overlapping_an_install_cannot_return_places_from_the_new_table() {
    let limit = Limit::new(RateLimitBy::Tenant, Some(60), None, 1.0);
    assert_eq!(limit.charge(1, 0, 0, |_| ()), Answer::Passed);
    let Slot::Plain(Counters::Tenants(tenants)) = &limit.state().counters else {
        panic!("the tenant table");
    };
    let keys = [2, (1 << 32) + 1];
    let ready = Replacement::prepare(&limit, &keys, &[1.0, 1.0], 0, 0, MINUTE, false)
        .expect("two tenants in different shards");
    thread::scope(|scope| {
        let second = tenants.hold_shard(1);
        let sweep = scope.spawn(|| limit.sweep(MINUTE));
        spin_until(&sweep, || tenants.shard_is_empty(0));
        assert_eq!(tenants.places(), 0, "the first shard gave its place back");
        let install = scope.spawn(|| assert!(ready.install(&limit, MINUTE)));
        spin_until(&install, || tenants.shard_is_locked(0));
        drop(second);
    });
    let (sampled, ..) = sample(&limit, MINUTE).expect("the installed table");
    assert_eq!(sampled, keys);
    assert_eq!(tenants.places(), sampled.len());
}

fn spin_until(worker: &thread::ScopedJoinHandle<'_, ()>, done: impl Fn() -> bool) {
    loop {
        let ended = worker.is_finished();
        if done() {
            return;
        }
        assert!(!ended, "the worker ended first");
        thread::yield_now();
    }
}

#[test]
fn a_tenant_refilled_before_installation_gives_its_place_back() {
    let limit = Limit::new(RateLimitBy::Tenant, Some(60), None, 1.0);
    for age in [SECOND, SECOND / 2, 0] {
        let ready = Replacement::prepare(&limit, &[7, 8], &[0.75, 1.5], 0, age, SECOND, false)
            .expect("two tenants");
        let installed = 2 * SECOND - age;
        assert!(ready.install(&limit, installed));
        assert_eq!(limit.held(), 1, "age on receipt {age}");
        assert_eq!(
            sample(&limit, installed),
            Some((vec![8], vec![0.5], 0, installed))
        );
    }
    assert!(Replacement::prepare(&limit, &[7, 7], &[0.5, 0.5], 0, SECOND, 50, false).is_none());
}

#[test]
fn a_bad_replacement_leaves_the_last_spending_in_place() {
    let limit = Limit::new(RateLimitBy::Tenant, Some(1), None, 1.0);
    assert_eq!(limit.charge(7, 0, 0, |_| ()), Answer::Passed);
    for (keys, spent, refunds) in [
        (vec![0], vec![1.0], 0),
        (vec![7, 7], vec![1.0, 1.0], 0),
        (vec![7], vec![], 0),
        (vec![7], vec![1.0, 1.0], 0),
        (vec![7], vec![f64::NAN], 0),
        (vec![7], vec![f64::INFINITY], 0),
        (vec![7], vec![-1.0], 0),
        (vec![], vec![], 1 << SHARDS),
    ] {
        assert!(Replacement::prepare(&limit, &keys, &spent, refunds, 0, 0, false).is_none());
    }
    assert_eq!(limit.charge(7, 0, 0, |_| ()), Answer::WouldRefuse);
}

#[test]
fn named_tenant_overrides_bind_the_fixed_budget_digest() {
    let amounts = |rpm| [Some(rpm), None, None, None, None, None];
    let make = |rpm, share, seconds, named: &[(u64, [Option<u32>; EVERY])]| {
        Limit::new(RateLimitBy::Tenant, Some(rpm), None, share)
            .bursting(seconds)
            .naming(named.iter().copied(), share)
    };
    let plain = Limit::new(RateLimitBy::Tenant, Some(60), None, 1.0).fixed_budget_digest();
    let named = make(60, 1.0, 60, &[(7, amounts(300))]).fixed_budget_digest();
    assert_ne!(named, plain);
    assert_eq!(
        make(60, 1.0, 60, &[(7, amounts(60))]).fixed_budget_digest(),
        plain
    );
    assert_ne!(
        make(60, 1.0, 60, &[(7, amounts(600))]).fixed_budget_digest(),
        named
    );
    assert_ne!(
        make(60, 1.0, 60, &[(8, amounts(300))]).fixed_budget_digest(),
        named
    );
    assert_ne!(
        make(60, 0.5, 60, &[(7, amounts(300))]).fixed_budget_digest(),
        named
    );
    assert_ne!(
        make(60, 1.0, 30, &[(7, amounts(300))]).fixed_budget_digest(),
        named
    );
    let forward = make(60, 1.0, 60, &[(7, amounts(300)), (11, amounts(120))]).fixed_budget_digest();
    let reverse = make(60, 1.0, 60, &[(11, amounts(120)), (7, amounts(300))]).fixed_budget_digest();
    assert_eq!(forward, reverse);

    let by_kind = |output| {
        Limit::new(RateLimitBy::Tenant, Some(60), None, 1.0)
            .with_kinds([Some(60), None, None, None], 1.0)
            .naming([(7, [Some(60), None, Some(output), None, None, None])], 1.0)
            .fixed_budget_digest()
    };
    assert_ne!(by_kind(120), by_kind(240));

    let moving = Limit::new(RateLimitBy::Tenant, Some(60), None, 1.0)
        .following()
        .naming([(7, amounts(300))], 1.0);
    moving.turn(1, SECOND);
    assert!(moving.fixed_budget_digest().is_none());
}

#[test]
fn sampling_and_unpacking_a_named_tenant_use_its_own_refill_rate() {
    let fast = || {
        Limit::new(RateLimitBy::Tenant, Some(60), None, 1.0)
            .naming([(7, [Some(600), None, None, None, None, None])], 1.0)
    };
    let leader = fast();
    for _ in 0..10 {
        assert_eq!(leader.charge(7, 0, 0, |_| ()), Answer::Passed);
        assert_eq!(leader.charge(8, 0, 0, |_| ()), Answer::Passed);
    }
    let (keys, spent, ..) = sample(&leader, SECOND / 2).expect("two tenants");
    assert_eq!(keys, [7, 8]);
    assert_eq!(spent, [5.0, 9.5]);
    let (keys, spent, ..) = sample(&leader, SECOND).expect("the unnamed tenant alone");
    assert_eq!(keys, [8]);
    assert_eq!(spent, [9.0]);

    let standby = fast();
    assert!(Replacement::prepare(
        &standby,
        &[7, 8],
        &[10.0, 10.0],
        0,
        SECOND / 2,
        SECOND,
        false
    )
    .expect("half a second old")
    .install(&standby, SECOND));
    assert_eq!(
        sample(&standby, SECOND),
        Some((vec![7, 8], vec![5.0, 9.5], 0, SECOND))
    );
    assert!(
        Replacement::prepare(&standby, &[7, 8], &[10.0, 10.0], 0, SECOND, SECOND, false)
            .expect("one second old")
            .install(&standby, SECOND)
    );
    assert_eq!(standby.held(), 1);
    assert_eq!(
        sample(&standby, SECOND),
        Some((vec![8], vec![9.0], 0, SECOND))
    );

    let slow = || {
        Limit::new(RateLimitBy::Tenant, Some(600), None, 1.0)
            .naming([(7, [Some(60), None, None, None, None, None])], 1.0)
    };
    let leader = slow();
    for _ in 0..10 {
        assert_eq!(leader.charge(7, 0, 0, |_| ()), Answer::Passed);
    }
    assert_eq!(
        sample(&leader, SECOND),
        Some((vec![7], vec![9.0], 0, SECOND))
    );
    let standby = slow();
    assert!(
        Replacement::prepare(&standby, &[7], &[10.0], 0, SECOND, SECOND, false)
            .expect("slow tenant")
            .install(&standby, SECOND)
    );
    assert_eq!(standby.held(), 1);
    assert_eq!(
        sample(&standby, SECOND),
        Some((vec![7], vec![9.0], 0, SECOND))
    );

    let mixed = Limit::new(RateLimitBy::Tenant, Some(60), None, 1.0)
        .with_kinds([Some(60), None, None, None], 1.0)
        .naming([(7, [Some(60), None, Some(600), None, None, None])], 1.0);
    assert!(
        Replacement::prepare(&mixed, &[7], &[10.0, 10.0], 0, SECOND / 2, SECOND, false)
            .expect("mixed amounts")
            .install(&mixed, SECOND)
    );
    assert_eq!(
        sample(&mixed, SECOND),
        Some((vec![7], vec![9.5, 5.0], 0, SECOND))
    );
}

#[test]
fn delta_sampling_tracks_changes_sweeps_and_applies_atomically() {
    let make = || Limit::new(RateLimitBy::Tenant, Some(60), Some(600), 1.0);
    let leader = make();
    assert_eq!(leader.charge(7, 100, 0, |_| ()), Answer::Passed);
    assert_eq!(leader.charge(8, 200, 0, |_| ()), Answer::Passed);

    let ((keys, spent, mask, _), is_delta) = sample_delta(&leader, 0, Some(None))
        .expect("baseline sample")
        .expect("non-empty baseline");
    assert!(!is_delta);
    assert_eq!(keys, [7, 8]);
    assert_eq!(mask, 0);

    let standby = make();
    assert!(
        Replacement::prepare(&standby, &keys, &spent, mask, 0, 0, false)
            .expect("full baseline")
            .install(&standby, 0)
    );
    assert_eq!(
        sample_delta(&leader, SECOND, Some(Some(mask))),
        Some(None),
        "no dirty tenants produces no work"
    );

    assert_eq!(leader.charge(9, 300, SECOND, |_| ()), Answer::Passed);
    let ((d_keys, d_spent, d_mask, _), is_delta) = sample_delta(&leader, SECOND, Some(Some(mask)))
        .expect("delta sample")
        .expect("one changed tenant");
    assert!(is_delta);
    assert_eq!(d_keys, [9]);
    assert_eq!(d_spent, [1.0, 300.0]);
    assert!(
        Replacement::prepare(&standby, &d_keys, &d_spent, d_mask, 0, SECOND, true)
            .expect("one-row delta")
            .install(&standby, SECOND)
    );
    assert_eq!(standby.held(), 3);
    assert_eq!(sample(&standby, SECOND), sample(&leader, SECOND));

    leader.sweep(MINUTE + SECOND);
    let ((s_keys, s_spent, s_mask, _), is_delta) =
        sample_delta(&leader, MINUTE + SECOND, Some(Some(d_mask)))
            .expect("sweep sample")
            .expect("swept keys");
    assert!(is_delta);
    assert_eq!(s_keys, [7, 8, 9]);
    assert!(s_spent.iter().all(|&v| v == 0.0));
    assert!(Replacement::prepare(
        &standby,
        &s_keys,
        &s_spent,
        s_mask,
        0,
        MINUTE + SECOND,
        true
    )
    .expect("deletion delta")
    .install(&standby, MINUTE + SECOND));
    assert_eq!(standby.held(), 0);

    let admission = Limit::new(RateLimitBy::Admission, Some(60), None, 1.0);
    assert!(Replacement::prepare(&admission, &[], &[1.0], 0, 0, 0, true).is_none());
    assert!(
        Replacement::prepare(&standby, &[7, 7], &[1.0, 1.0, 1.0, 1.0], 0, 0, 0, true).is_none()
    );
}

#[test]
fn refilled_to_checks_each_tenant_against_its_own_budget() {
    let limit = Limit::new(RateLimitBy::Tenant, Some(60), None, 1.0)
        .naming([(7, [Some(600), None, None, None, None, None])], 1.0);
    for _ in 0..20 {
        assert_eq!(limit.charge(7, 0, 0, |_| ()), Answer::Passed);
    }
    for _ in 0..10 {
        assert_eq!(limit.charge(8, 0, 0, |_| ()), Answer::Passed);
    }
    let (keys, first, ..) = sample(&limit, 0).expect("two tenants");
    let (_, half, ..) = sample(&limit, SECOND / 2).expect("half a second later");
    assert!(limit.refilled_to(&keys, &first, SECOND / 2, &half));
    assert!(!limit.refilled_to(&keys, &first, SECOND / 2, &[19.5, 9.5]));
    assert!(!limit.refilled_to(&[7], &[20.0], SECOND, &[19.0]));
    assert!(limit.refilled_to(&[7], &[20.0], SECOND, &[10.0]));
    assert!(!limit.refilled_to(&[], &[20.0], SECOND, &[10.0]));
    assert!(limit.refilled_to(&[], &[], SECOND, &[]));
}

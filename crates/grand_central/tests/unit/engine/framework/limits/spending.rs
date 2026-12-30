use super::{
    super::spending::{sample, sample_delta, Replacement, Sampled, Track},
    *,
};

fn since(base_seq: u64, refund_mask: u32, at: u64, fallbacks: &[f64]) -> Track<'_> {
    Track::Since {
        base_seq,
        refund_mask,
        at,
        fallbacks,
    }
}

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

    let Sampled::Whole((keys, spent, mask, _)) =
        sample_delta(&leader, 0, Track::Restart).expect("baseline sample")
    else {
        panic!("expected whole baseline");
    };
    assert_eq!(keys, [7, 8]);
    assert_eq!(mask, 0);

    let standby = make();
    assert!(
        Replacement::prepare(&standby, &keys, &spent, mask, 0, 0, false)
            .expect("full baseline")
            .install(&standby, 0)
    );
    assert_eq!(
        sample_delta(&leader, SECOND, since(1, mask, 0, &[])),
        Some(Sampled::Unchanged),
        "no dirty tenants produces no work"
    );

    assert_eq!(leader.charge(9, 300, SECOND, |_| ()), Answer::Passed);
    let Sampled::Delta(base, (d_keys, d_spent, d_mask, _)) =
        sample_delta(&leader, SECOND, since(1, mask, 0, &[])).expect("delta sample")
    else {
        panic!("expected delta");
    };
    assert_eq!(base, 1);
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
    let Sampled::Delta(base2, (s_keys, s_spent, s_mask, _)) =
        sample_delta(&leader, MINUTE + SECOND, since(2, d_mask, SECOND, &[]))
            .expect("sweep sample")
    else {
        panic!("expected sweep delta");
    };
    assert_eq!(base2, 2);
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

#[test]
fn drain_dirty_falls_back_to_full_sample_on_concurrent_turnover_at_capacity() {
    let make = || Limit::new(RateLimitBy::Tenant, Some(60), None, 1.0);
    let leader = make();
    let expired = 1u64;
    let sentinel = 2u64;
    assert_eq!(leader.charge(expired, 0, 0, |_| ()), Answer::Passed);
    assert_eq!(
        leader.charge(sentinel, 0, SECOND / 2, |_| ()),
        Answer::Passed
    );
    for k in 1..=(TENANTS - 2) as u64 {
        let key = (3u64 << 32) | k;
        assert_eq!(leader.charge(key, 0, SECOND / 2, |_| ()), Answer::Passed);
    }
    assert_eq!(leader.held(), TENANTS);

    let Sampled::Whole((base_keys, base_spent, base_mask, _)) =
        sample_delta(&leader, SECOND / 2, Track::Restart).expect("baseline sample")
    else {
        panic!("expected whole baseline");
    };
    assert_eq!(base_keys.len(), TENANTS);

    let standby = make();
    assert!(Replacement::prepare(
        &standby,
        &base_keys,
        &base_spent,
        base_mask,
        0,
        SECOND / 2,
        false
    )
    .expect("full baseline")
    .install(&standby, SECOND / 2));
    assert_eq!(standby.held(), TENANTS);

    assert_eq!(leader.charge(sentinel, 0, SECOND, |_| ()), Answer::Passed);
    let Slot::Plain(Counters::Tenants(tenants)) = &leader.state().counters else {
        panic!("plain tenant table");
    };
    let result = thread::scope(|scope| {
        let hold = tenants.hold_shard(2);
        let drain =
            scope.spawn(|| sample_delta(&leader, SECOND, since(1, base_mask, SECOND / 2, &[])));
        loop {
            if tenants.dirty_is_empty(0) {
                break;
            }
            assert!(!drain.is_finished(), "drain finished before shard 2");
            thread::yield_now();
        }
        let sweep = scope.spawn(|| leader.sweep(SECOND));
        spin_until(&sweep, || tenants.places() == TENANTS - 1);
        let newcomer = (4u64 << 32) | 1;
        assert_eq!(leader.charge(newcomer, 0, SECOND, |_| ()), Answer::Passed);
        drop(hold);
        sweep.join().expect("sweep joins");
        drain.join().expect("drain joins")
    });
    let Sampled::Whole((keys, spent, mask, _)) = result.expect("fallback sample succeeds") else {
        panic!("concurrent turnover past TENANTS must fall back to a full sample");
    };
    assert!(
        Replacement::prepare(&standby, &keys, &spent, mask, 0, SECOND, false)
            .expect("fallback prepares")
            .install(&standby, SECOND),
        "standby at capacity must install the fallback sample"
    );
    assert_eq!(standby.held(), TENANTS);
}

#[test]
fn deletion_deltas_shrink_emptied_standby_shard_maps() {
    let standby = Limit::new(RateLimitBy::Tenant, Some(60), None, 1.0);
    let keys: Vec<u64> = (0..TENANTS as u64).map(tenant).collect();
    let ones = vec![1.0; TENANTS];
    assert!(Replacement::prepare(&standby, &keys, &ones, 0, 0, 0, false)
        .expect("full baseline")
        .install(&standby, 0));
    assert_eq!(standby.held(), TENANTS);
    let Slot::Plain(Counters::Tenants(tenants)) = &standby.state().counters else {
        panic!("plain tenant table");
    };
    assert!(tenants.capacities().sum::<usize>() >= TENANTS);

    let zeros = vec![0.0; TENANTS];
    assert!(
        Replacement::prepare(&standby, &keys, &zeros, 0, 0, SECOND, true)
            .expect("deletion delta")
            .install(&standby, SECOND)
    );
    assert_eq!(standby.held(), 0);
    assert_eq!(
        tenants.capacities().sum::<usize>(),
        0,
        "deleting a full baseline via delta must reclaim shard map capacity"
    );
}

#[test]
fn standby_near_capacity_rejects_net_insert_delta_atomically() {
    let standby = Limit::new(RateLimitBy::Tenant, Some(60), None, 1.0);
    let keys: Vec<u64> = (1..TENANTS as u64).collect();
    let ones = vec![1.0; keys.len()];
    assert!(Replacement::prepare(&standby, &keys, &ones, 0, 0, 0, false)
        .expect("baseline near TENANTS")
        .install(&standby, 0));
    assert_eq!(standby.held(), TENANTS - 1);

    let delta_keys = [
        1u64,
        2,
        TENANTS as u64,
        TENANTS as u64 + 1,
        TENANTS as u64 + 2,
    ];
    let delta_spent = [5.0, 0.0, 1.0, 1.0, 1.0];
    let ready = Replacement::prepare(&standby, &delta_keys, &delta_spent, 1 << 3, 0, 0, true)
        .expect("net-insert delta prepares");
    assert!(
        !ready.install(&standby, 0),
        "net +2 insert at TENANTS - 1 must be refused"
    );
    assert_eq!(standby.held(), TENANTS - 1);
    let (after_keys, after_spent, after_mask, _) = sample(&standby, 0).expect("standby sample");
    assert_eq!(after_keys, keys);
    assert_eq!(after_spent[0], 1.0);
    assert_eq!(after_spent[1], 1.0);
    assert_eq!(after_mask, 0);
}

#[test]
fn dirty_list_overflow_in_mark_and_drain_dirty_falls_back_to_whole_sample() {
    let leader = Limit::new(RateLimitBy::Tenant, Some(60), None, 1.0);
    assert!(matches!(
        sample_delta(&leader, 0, Track::Restart),
        Some(Sampled::Whole(_))
    ));
    for k in 1..=TENANTS as u64 {
        assert_eq!(leader.charge(k, 0, 0, |_| ()), Answer::Passed);
    }
    leader.sweep(MINUTE);
    assert_eq!(
        leader.charge(TENANTS as u64 + 1, 0, MINUTE, |_| ()),
        Answer::Passed
    );
    let Sampled::Whole((keys, ..)) =
        sample_delta(&leader, MINUTE, since(1, 0, 0, &[])).expect("mark overflow fallback")
    else {
        panic!("mark overflow must fall back to whole sample");
    };
    assert_eq!(keys, [TENANTS as u64 + 1]);

    let leader2 = Limit::new(RateLimitBy::Tenant, Some(60), None, 1.0);
    assert!(matches!(
        sample_delta(&leader2, 0, Track::Restart),
        Some(Sampled::Whole(_))
    ));
    for k in 1..=(TENANTS / 2 + 1) as u64 {
        assert_eq!(leader2.charge(k, 0, 0, |_| ()), Answer::Passed);
    }
    leader2.sweep(MINUTE);
    for k in 1..=(TENANTS / 2) as u64 {
        assert_eq!(
            leader2.charge((1u64 << 32) | k, 0, MINUTE, |_| ()),
            Answer::Passed
        );
    }
    let Sampled::Whole((keys2, ..)) =
        sample_delta(&leader2, MINUTE, since(1, 0, 0, &[])).expect("drain_dirty overflow fallback")
    else {
        panic!("drain_dirty overflow must fall back to whole sample");
    };
    assert_eq!(keys2.len(), TENANTS / 2);
}

#[test]
fn refund_only_true_up_marks_tenant_dirty_for_next_delta() {
    let make = || Limit::new(RateLimitBy::Tenant, None, Some(600), 1.0);
    let leader = make();
    assert_eq!(leader.charge(7, 200, 0, |_| ()), Answer::Passed);
    let Sampled::Whole((keys, spent, mask, _)) =
        sample_delta(&leader, 0, Track::Restart).expect("baseline")
    else {
        panic!("expected whole baseline");
    };
    let standby = make();
    assert!(
        Replacement::prepare(&standby, &keys, &spent, mask, 0, 0, false)
            .expect("baseline")
            .install(&standby, 0)
    );
    assert_eq!(
        sample_delta(&leader, SECOND, since(1, mask, 0, &[])),
        Some(Sampled::Unchanged)
    );

    leader.true_up(7, -100.0, SECOND, false);
    let Sampled::Delta(base, (d_keys, d_spent, d_mask, _)) =
        sample_delta(&leader, SECOND, since(1, mask, 0, &[])).expect("refund delta")
    else {
        panic!("refund-only true_up must produce a delta");
    };
    assert_eq!(base, 1);
    assert_eq!(d_keys, [7]);
    assert_eq!(d_spent, [90.0]);
    assert!(
        Replacement::prepare(&standby, &d_keys, &d_spent, d_mask, 0, SECOND, true)
            .expect("refund delta")
            .install(&standby, SECOND)
    );
    assert_eq!(sample(&standby, SECOND), sample(&leader, SECOND));
}

#[test]
fn zero_row_delta_propagates_refund_mask_without_clearing_tenants() {
    let make = || Limit::new(RateLimitBy::Tenant, Some(60), None, 1.0);
    let leader = make();
    assert_eq!(leader.charge(7, 0, 0, |_| ()), Answer::Passed);
    let Sampled::Whole((keys, spent, mask, _)) =
        sample_delta(&leader, 0, Track::Restart).expect("baseline")
    else {
        panic!("expected whole baseline");
    };
    let standby = make();
    assert!(
        Replacement::prepare(&standby, &keys, &spent, mask, 0, 0, false)
            .expect("baseline")
            .install(&standby, 0)
    );

    let Slot::Plain(Counters::Tenants(tenants)) = &leader.state().counters else {
        panic!("plain tenant table");
    };
    tenants.pass_uncounted_beside(3u64 << 32);
    let Sampled::Delta(base, (d_keys, d_spent, d_mask, _)) =
        sample_delta(&leader, SECOND / 2, since(1, mask, 0, &[])).expect("mask-only delta")
    else {
        panic!("refund_mask change alone must emit a delta");
    };
    assert_eq!(base, 1);
    assert!(d_keys.is_empty());
    assert!(d_spent.is_empty());
    assert_eq!(d_mask, 1 << 3);
    assert!(
        Replacement::prepare(&standby, &d_keys, &d_spent, d_mask, 0, SECOND / 2, true)
            .expect("zero-row delta")
            .install(&standby, SECOND / 2)
    );
    assert_eq!(standby.held(), 1);
    let (after_keys, _, after_mask, _) = sample(&standby, SECOND / 2).expect("standby sample");
    assert_eq!(after_keys, [7]);
    assert_eq!(after_mask, 1 << 3);
}

#[test]
fn fallback_buckets_sample_refill_and_install_under_the_parent_default_budget() {
    let make = || {
        Limit::new(RateLimitBy::Tenant, Some(60), None, 1.0)
            .naming([(7, [Some(600), None, None, None, None, None])], 1.0)
            .enforcing(true)
    };
    let leader = make();
    for _ in 0..10 {
        assert_eq!(leader.charge(NOBODY, 0, 0, |_| ()), Answer::NoTenant);
    }
    let (keys, spent, blocked, _) = sample(&leader, SECOND).expect("fallback alone");
    assert!(keys.is_empty());
    assert_eq!(blocked, 0);
    assert_eq!(spent, [9.0, 0.0]);
    assert!(leader.refilled_to(&[], &[10.0, 0.0], SECOND, &[9.0, 0.0]));
    assert!(!leader.refilled_to(&[], &[10.0, 0.0], SECOND, &[0.0, 0.0]));
    assert!(sample(&leader, 10 * SECOND)
        .expect("refilled fallback drops tail")
        .1
        .is_empty());

    let standby = make();
    assert!(
        Replacement::prepare(&standby, &[], &[60.0, 60.0], 0, 0, 0, false)
            .expect("both fallbacks full")
            .install(&standby, 0)
    );
    assert_eq!(standby.charge(NOBODY, 0, 0, |_| ()), Answer::WouldRefuse);
    assert_eq!(standby.charge(8, 0, 0, |_| ()), Answer::Passed);
    assert!(Replacement::prepare(&standby, &[], &[1.0], 0, 0, 0, false).is_none());
    assert!(Replacement::prepare(&standby, &[], &[], 0, 0, 0, false)
        .expect("empty copy clears fallbacks")
        .install(&standby, 0));
    assert_eq!(standby.charge(NOBODY, 0, 0, |_| ()), Answer::NoTenant);
}

#[test]
fn fallback_buckets_replicate_via_deltas_and_preserve_tracked_tenants() {
    let make = || Limit::new(RateLimitBy::Tenant, Some(60), Some(600), 1.0).enforcing(true);
    let leader = make();
    assert_eq!(leader.charge(7, 100, 0, |_| ()), Answer::Passed);
    let Sampled::Whole((keys, spent, mask, _)) =
        sample_delta(&leader, 0, Track::Restart).expect("baseline")
    else {
        panic!("expected whole baseline");
    };
    let standby = make();
    assert!(
        Replacement::prepare(&standby, &keys, &spent, mask, 0, 0, false)
            .expect("baseline")
            .install(&standby, 0)
    );
    assert_eq!(
        sample_delta(&leader, SECOND, since(1, mask, 0, &[])),
        Some(Sampled::Unchanged)
    );

    assert_eq!(leader.charge(NOBODY, 200, SECOND, |_| ()), Answer::NoTenant);
    let Sampled::Delta(base, (d_keys, d_spent, d_mask, _)) =
        sample_delta(&leader, SECOND, since(1, mask, 0, &[])).expect("fallback delta")
    else {
        panic!("no-tenant fallback charge must emit a delta");
    };
    assert_eq!(base, 1);
    assert!(d_keys.is_empty());
    assert_eq!(d_spent, [1.0, 200.0, 0.0, 0.0]);
    assert!(
        Replacement::prepare(&standby, &d_keys, &d_spent, d_mask, 0, SECOND, true)
            .expect("fallback delta")
            .install(&standby, SECOND)
    );
    assert_eq!(standby.held(), 1);
    assert_eq!(sample(&standby, SECOND), sample(&leader, SECOND));
    assert_eq!(
        sample_delta(&leader, 2 * SECOND, since(2, d_mask, SECOND, &d_spent)),
        Some(Sampled::Unchanged)
    );

    leader.true_up(NOBODY, -200.0, 2 * SECOND, false);
    let Sampled::Delta(base2, (r_keys, r_spent, r_mask, _)) =
        sample_delta(&leader, 2 * SECOND, since(2, d_mask, SECOND, &d_spent))
            .expect("refund delta")
    else {
        panic!("fallback true-up must emit a delta");
    };
    assert_eq!(base2, 2);
    assert!(r_keys.is_empty());
    assert!(r_spent.is_empty());
    assert!(
        Replacement::prepare(&standby, &r_keys, &r_spent, r_mask, 0, 2 * SECOND, true)
            .expect("fallback refund delta")
            .install(&standby, 2 * SECOND)
    );
    assert_eq!(standby.held(), 1);
    assert_eq!(sample(&standby, 2 * SECOND), sample(&leader, 2 * SECOND));
}

#[test]
fn delayed_old_policy_refusal_after_rate_cut_emits_fallback_delta() {
    let old = [Limit::new(RateLimitBy::Tenant, None, Some(60_000), 1.0).enforcing(true)];
    let new = [Limit::new(RateLimitBy::Tenant, None, Some(1), 1.0).enforcing(true)];
    assert!(judge(&old, true, NOBODY, 1, 0, |_| ()).is_none());

    new[0].succeed(&old[0]);
    old[0].settle(0);

    let Sampled::Whole((keys, spent, mask, base_at)) =
        sample_delta(&new[0], 0, Track::Restart).expect("new-policy baseline")
    else {
        panic!("expected whole baseline");
    };
    assert!(keys.is_empty());
    assert_eq!(spent, [1.0, 0.0]);
    assert_eq!(base_at, 0);

    let standby = Limit::new(RateLimitBy::Tenant, None, Some(1), 1.0).enforcing(true);
    assert!(
        Replacement::prepare(&standby, &keys, &spent, mask, 0, 0, false)
            .expect("baseline")
            .install(&standby, 0)
    );

    assert!(judge(&old, true, NOBODY, 60_001, 1_000, |_| ()).is_some());

    let Sampled::Delta(base, (d_keys, d_spent, d_mask, at)) =
        sample_delta(&new[0], SECOND, since(1, mask, base_at, &spent)).expect("resync delta")
    else {
        panic!("refusal repaying fallback under older policy must emit a delta, not Unchanged");
    };
    assert_eq!(base, 1);
    assert!(d_keys.is_empty());
    assert!(d_spent.is_empty());
    assert!(
        Replacement::prepare(&standby, &d_keys, &d_spent, d_mask, 0, at, true)
            .expect("resync delta")
            .install(&standby, at)
    );
    assert_eq!(sample(&standby, at), sample(&new[0], at));
    assert_eq!(
        sample_delta(&new[0], 2 * SECOND, since(2, d_mask, at, &d_spent)),
        Some(Sampled::Unchanged)
    );
    assert!(judge(&[standby], true, NOBODY, 1, at, |_| ()).is_none());

    let old_pb = [Limit::new(RateLimitBy::Tenant, None, Some(60_000), 1.0).enforcing(true)];
    let new_pb = [Limit::new(RateLimitBy::Tenant, None, Some(1), 1.0).enforcing(true)];
    let filled_keys: Vec<u64> = (0..TENANTS as u64).map(tenant).collect();
    let filled_spent = vec![1.0; TENANTS];
    assert!(
        Replacement::prepare(&old_pb[0], &filled_keys, &filled_spent, 0, 0, 0, false)
            .expect("full tenant table")
            .install(&old_pb[0], 0)
    );
    let overflow = tenant(TENANTS as u64 + 1);
    assert!(judge(&old_pb, true, overflow, 1, 0, |_| ()).is_none());

    new_pb[0].succeed(&old_pb[0]);
    old_pb[0].settle(0);

    let Sampled::Whole((pb_keys, pb_spent, pb_mask, pb_base_at)) =
        sample_delta(&new_pb[0], 0, Track::Restart).expect("past-bound baseline")
    else {
        panic!("expected whole baseline");
    };
    assert_eq!(pb_keys.len(), TENANTS);
    assert_eq!(&pb_spent[TENANTS..], [0.0, 1.0]);

    let standby_pb = Limit::new(RateLimitBy::Tenant, None, Some(1), 1.0).enforcing(true);
    assert!(
        Replacement::prepare(&standby_pb, &pb_keys, &pb_spent, pb_mask, 0, 0, false)
            .expect("past-bound baseline")
            .install(&standby_pb, 0)
    );

    assert!(judge(&old_pb, true, overflow, 60_001, 1_000, |_| ()).is_some());

    let Sampled::Delta(pb_base, (pbd_keys, pbd_spent, pbd_mask, pb_at)) = sample_delta(
        &new_pb[0],
        SECOND,
        since(1, pb_mask, pb_base_at, &pb_spent[TENANTS..]),
    )
    .expect("past-bound resync delta") else {
        panic!("refusal repaying past-bound fallback under older policy must emit a delta");
    };
    assert_eq!(pb_base, 1);
    assert!(pbd_keys.is_empty());
    assert!(pbd_spent.is_empty());
    assert!(
        Replacement::prepare(&standby_pb, &pbd_keys, &pbd_spent, pbd_mask, 0, pb_at, true)
            .expect("past-bound resync delta")
            .install(&standby_pb, pb_at)
    );
    assert_eq!(standby_pb.held(), TENANTS);
    assert_eq!(sample(&standby_pb, pb_at), sample(&new_pb[0], pb_at));
    assert!(judge(&[standby_pb], true, overflow, 1, pb_at, |_| ()).is_none());
}

#[test]
fn delayed_old_policy_refill_after_rate_cut_emits_tenant_delta() {
    type Refill = fn(&[Limit], u64);
    let key = tenant(1);
    let cases: [(&str, bool, Refill, Refill); 3] = [
        (
            "enforce refusal",
            true,
            |limits, k| assert!(judge(limits, true, k, 1, 500, |_| ()).is_some()),
            |limits, k| assert!(judge(limits, true, k, 60_001, 2_000, |_| ()).is_some()),
        ),
        (
            "charge refusal",
            false,
            |limits, k| {
                assert_eq!(limits[0].charge(k, 1, 500, |_| ()), Answer::WouldRefuse);
            },
            |limits, k| {
                assert_eq!(
                    limits[0].charge(k, 60_001, 2_000, |_| ()),
                    Answer::WouldRefuse
                );
            },
        ),
        (
            "inspect",
            true,
            |limits, k| assert!(look_ahead(limits, k, 1, 500).is_some()),
            |limits, k| assert!(look_ahead(limits, k, 60_001, 2_000).is_some()),
        ),
    ];
    for (label, enforces, active_refill, old_refill) in cases {
        let old = [Limit::new(RateLimitBy::Tenant, None, Some(60_000), 1.0).enforcing(enforces)];
        let new = [Limit::new(RateLimitBy::Tenant, None, Some(1), 1.0).enforcing(enforces)];
        if enforces {
            assert!(judge(&old, true, key, 1, 0, |_| ()).is_none());
        } else {
            assert_eq!(old[0].charge(key, 1, 0, |_| ()), Answer::Passed);
        }

        new[0].succeed(&old[0]);
        old[0].settle(0);

        let Sampled::Whole((keys, spent, mask, base_at)) =
            sample_delta(&new[0], 0, Track::Restart).expect("new-policy baseline")
        else {
            panic!("{label}: expected whole baseline");
        };
        assert_eq!(keys, [key]);
        assert_eq!(spent, [1.0]);
        assert_eq!(base_at, 0);

        let standby = Limit::new(RateLimitBy::Tenant, None, Some(1), 1.0).enforcing(true);
        assert!(
            Replacement::prepare(&standby, &keys, &spent, mask, 0, 0, false)
                .expect("baseline")
                .install(&standby, 0)
        );

        active_refill(&new, key);
        assert_eq!(
            sample_delta(&new[0], 500, since(1, mask, base_at, &[])),
            Some(Sampled::Unchanged),
            "{label}: active limit refill must not mark dirty"
        );

        old_refill(&old, key);

        let Sampled::Delta(base, (d_keys, d_spent, d_mask, at)) =
            sample_delta(&new[0], SECOND, since(1, mask, base_at, &[])).expect("resync delta")
        else {
            panic!("{label}: delayed old-policy refill must emit a tenant delta, not Unchanged");
        };
        assert_eq!(base, 1);
        assert_eq!(d_keys, [key]);
        assert_eq!(d_spent, [0.0]);
        assert!(
            Replacement::prepare(&standby, &d_keys, &d_spent, d_mask, 0, at, true)
                .expect("resync delta")
                .install(&standby, at)
        );
        assert_eq!(standby.held(), 0);
        assert_eq!(sample(&standby, at), sample(&new[0], at));
        assert_eq!(
            sample_delta(&new[0], 2 * SECOND, since(2, d_mask, at, &[])),
            Some(Sampled::Unchanged)
        );
        assert!(judge(&[standby], true, key, 1, at, |_| ()).is_none());
        if enforces {
            assert!(judge(&new, true, key, 1, at, |_| ()).is_none());
        } else {
            assert_eq!(new[0].charge(key, 1, at, |_| ()), Answer::Passed);
        }
    }
}

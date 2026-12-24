use std::time::{Duration, Instant};

use smg_grand_central::{
    engine::{Constraints, Identity, Scratch, Target},
    stages::Lifecycle,
    store::{GatewayId, LeaseRecord, LeaseState, MemoryStore, PickRecord},
    tracking::{Lease, LeaseId, Side},
};

use super::{bytes_held, engine_of, facts, fleet, pool, store_of};

#[test]
fn a_file_that_remembers_4096_leases_holds_under_two_mebibytes_for_them() {
    const LEASES: u64 = 4_096;
    const SPAN: Duration = Duration::from_secs(5);
    let (store, ids) = store_of(8);
    let (began, gateway) = (Instant::now(), GatewayId(7));
    let term = MemoryStore::term(&store);
    for (request, &worker) in (0..LEASES).zip(ids.iter().cycle()) {
        let filed = store.issue(LeaseRecord {
            lease: {
                let mut held_lease = Lease::default();
                held_lease.id = LeaseId(1 << 63 | request);
                held_lease
            },
            gateway,
            request,
            target: worker,
            picked: PickRecord::default(),
            decode: None,
            untold: false,
            term,
            issued_at: began,
            dispatch_deadline: began + SPAN,
            state: LeaseState::ISSUED,
        });
        assert_eq!(filed, Ok(()), "the store files the lease");
    }
    let before = bytes_held();
    let ended = store.expire(began + SPAN).len();
    let held = bytes_held() - before;
    assert_eq!(u64::try_from(ended), Ok(LEASES), "each waited out its span");
    assert_eq!(store.live(gateway), 0, "an ended lease left the file");
    let a_lease = u64::try_from(held).expect("a count of bytes") / LEASES;
    assert!(
        (256..416).contains(&a_lease) && held < 2 * 1024 * 1024,
        "a full file holds {held} bytes for the leases it remembers, {a_lease} a lease"
    );
}

#[test]
#[expect(clippy::print_stdout, reason = "the byte count is the test's report")]
fn a_file_holding_4096_live_leases_stays_within_its_byte_bound() {
    const LEASES: u64 = 4_096;
    const SPAN: Duration = Duration::from_secs(5);
    let (store, ids) = store_of(8);
    let (began, gateway) = (Instant::now(), GatewayId(7));
    let term = MemoryStore::term(&store);
    let before = bytes_held();
    for (request, &worker) in (0..LEASES).zip(ids.iter().cycle()) {
        let filed = store.issue(LeaseRecord {
            lease: {
                let mut held_lease = Lease::default();
                held_lease.id = LeaseId(1 << 63 | request);
                held_lease
            },
            gateway,
            request,
            target: worker,
            picked: PickRecord::default(),
            decode: None,
            untold: false,
            term,
            issued_at: began,
            dispatch_deadline: began + SPAN,
            state: LeaseState::ISSUED,
        });
        assert_eq!(filed, Ok(()), "the store files the lease");
    }
    let held = bytes_held() - before;
    assert_eq!(
        u64::try_from(store.live(gateway)),
        Ok(LEASES),
        "each lease stays live"
    );
    let a_lease = u64::try_from(held).expect("a count of bytes") / LEASES;
    println!("RESULT metric=gc_live_lease_bytes value={a_lease} unit=bytes spread=0 total={held}");
    assert!(
        (500..=520).contains(&a_lease),
        "a file holds {held} bytes for {LEASES} live leases, {a_lease} a lease"
    );

    let (store2, ids2) = store_of(8);
    let store2 = store2.with_decision_slots(2);
    let term2 = MemoryStore::term(&store2);
    let before2 = bytes_held();
    for (request, &worker) in (0..LEASES).zip(ids2.iter().cycle()) {
        let filed = store2.issue(LeaseRecord {
            lease: {
                let mut held_lease = Lease::default();
                held_lease.id = LeaseId(1 << 63 | request);
                held_lease
            },
            gateway,
            request,
            target: worker,
            picked: PickRecord::default(),
            decode: None,
            untold: false,
            term: term2,
            issued_at: began,
            dispatch_deadline: began + SPAN,
            state: LeaseState::ISSUED,
        });
        assert_eq!(filed, Ok(()), "the two-decider store files the lease");
    }
    let held2 = bytes_held() - before2;
    assert_eq!(u64::try_from(store2.live(gateway)), Ok(LEASES));
    let a_lease2 = u64::try_from(held2).expect("a count of bytes") / LEASES;
    println!(
        "RESULT metric=gc_two_decider_live_lease_bytes value={a_lease2} unit=bytes spread=0 total={held2}"
    );
    assert!(
        (500..=520).contains(&a_lease2),
        "a two-decider store holds {held2} bytes for {LEASES} live leases, {a_lease2} a lease"
    );
    let (warm, ids3) = store_of(8);
    let warm = warm.with_decision_slots(2);
    let term3 = MemoryStore::term(&warm);
    let step = |at: Instant, req: u64| {
        let id = LeaseId(1 << 63 | req);
        assert_eq!(
            warm.issue(LeaseRecord {
                lease: {
                    let mut held_lease = Lease::default();
                    held_lease.id = id;
                    held_lease
                },
                gateway,
                request: req,
                target: ids3[0],
                picked: PickRecord::default(),
                decode: None,
                untold: false,
                term: term3,
                issued_at: at,
                dispatch_deadline: at + SPAN,
                state: LeaseState::ISSUED,
            }),
            Ok(())
        );
        assert!(warm.dispatched(
            gateway,
            id,
            smg_grand_central::tracking::Dispatch::default(),
            at
        ));
        assert!(warm.released(
            gateway,
            id,
            None,
            smg_grand_central::tracking::ReleaseReason::ClientGone
        ));
    };
    for req in 0..64_u64 {
        step(began, req);
    }
    let _ = warm.expire(began + SPAN);
    let ((), allocs) = super::allocations_during(|| {
        for req in 0..64_u64 {
            step(began + SPAN, req);
        }
    });
    assert_eq!(
        allocs, 0,
        "steady-state issue/dispatch/release on a two-decider store allocates nothing"
    );
}

#[test]
#[expect(clippy::print_stdout, reason = "the byte count is the test's report")]
fn a_pinned_session_key_stays_within_its_byte_bound() {
    // Midpoint of a 256-bucket FxHashMap's 113..=224 window: steady across core counts.
    const KEYS_A_SHARD: usize = 168;
    let engine = engine_of("manual");
    let view = fleet(8);
    let pool = pool(8);
    let cx = Constraints::default();
    let mut scratch = Scratch::new();
    engine
        .decide(&facts(0), &pool, &view, &cx, &mut scratch)
        .pick()
        .expect("a keyless request routes");
    assert!(engine.sessions().is_empty(), "a keyless request pins none");
    let keys = engine.sessions().shards() * KEYS_A_SHARD;
    let mut lease = Lease::default();
    let mut alternate = Target::default();
    let before = bytes_held();
    for index in 1..=keys as u64 {
        let mut request = facts(index);
        request.session_key = Identity::hashed(index);
        let decision = engine.decide(&request, &pool, &view, &cx, &mut scratch);
        let pick = decision.pick().expect("a keyed request routes");
        let targets = pick.targets.as_slice();
        let primary = *targets.first().expect("a pick names a target");
        let (target_index, dispatched) = if index == keys as u64 {
            alternate = *targets.get(1).expect("a pick names an alternate target");
            (1, alternate)
        } else {
            (0, primary)
        };
        lease.booked = primary.id;
        lease.target_index = target_index;
        lease.session = request.session();
        lease.session_verdict = pick.session_verdict;
        lease.issued_micros = request.now_micros;
        engine.on_dispatched(&lease, &dispatched, Side::Single, 0);
    }
    let held = bytes_held() - before;
    assert_eq!(engine.sessions().len(), keys, "each key stands pinned");
    assert_eq!(
        engine.sessions().pins(lease.session).map(|pins| pins[0]),
        Some(alternate.id),
        "the dispatch replaced the claim with its target"
    );
    let a_key = held / keys;
    println!(
        "RESULT metric=gc_pinned_session_key_bytes value={a_key} unit=bytes spread=0 total={held}"
    );
    assert!(
        (104..=118).contains(&a_key),
        "the session table holds {held} bytes for {keys} pinned keys, {a_key} a key"
    );
}

#[cfg(feature = "in-process")]
mod in_process {
    use smg_grand_central::{
        document::{AppliedSpec, PolicySpec, TenantSpec},
        engine::{fingerprint, InProcess, LentList, ListCell, PlaceRequest, WorkerLists},
        stages::StageRegistry,
    };

    use crate::{
        allocations_during, bytes_held,
        in_process::{ready_list, MODEL},
    };

    #[test]
    #[expect(clippy::print_stdout, reason = "the byte count is the test's report")]
    fn a_full_tenant_rate_limit_stays_within_its_byte_bound() {
        const TENANTS: u64 = 65_536;
        const WARM: usize = 512;
        let list = ready_list(2);
        let cases = [
            (
                "gc_tenant_counter_plain_bytes",
                r#"{"by":"tenant","requests_per_minute":1000}"#,
                60..=72,
            ),
            (
                "gc_tenant_counter_by_kind_bytes",
                r#"{"by":"tenant","requests_per_minute":1000,"output_tokens_per_minute":600000}"#,
                124..=138,
            ),
        ];
        let mut outside = Vec::new();
        for (metric, limit, bound) in cases {
            let mut document = PolicySpec::preset("round_robin").expect("a preset of this build");
            let admission =
                serde_json::from_str(&format!(r#"{{"share":1.0,"rate_limits":[{limit}]}}"#))
                    .expect("a tenant rate limit admission");
            document.admissions.insert("batch".to_owned(), admission);
            document.bindings[0].admission = Some("batch".to_owned());
            let stages = StageRegistry::builtin().stating_tenants();
            let spec = AppliedSpec::validate_in(&document, &stages, &[])
                .expect("the tenant rate limit validates");
            let engine: &'static InProcess = Box::leak(Box::new(InProcess::new(spec)));
            let cell = ListCell::default();
            let lent = LentList::of(&list, &cell);
            let mut request = PlaceRequest::of(MODEL, WorkerLists::Single(lent));
            let hash_of = |tenant: u64| tenant.wrapping_mul(0x9E37_79B9_7F4A_7C15);
            request.tenant_hash = hash_of(1);
            for _ in 0..WARM {
                drop(engine.place(&request).expect("warm-up places"));
            }
            let added = TENANTS - 1;
            let before = bytes_held();
            for tenant in 2..=TENANTS {
                request.tenant_hash = hash_of(tenant);
                drop(engine.place(&request).expect("tenant places"));
            }
            let held = bytes_held() - before;
            let mut series = String::new();
            engine.render_series(&mut series);
            let expected = format!(
                r#"smg_policy_admission_rate_limit_counters{{admission="batch",rate_limit="0"}} {TENANTS}"#
            );
            assert!(series.contains(&expected), "{metric}: expected {expected}");
            let a_tenant = u64::try_from(held).expect("a count of bytes") / added;
            println!("RESULT metric={metric} value={a_tenant} unit=bytes spread=0 total={held}");
            if !bound.contains(&a_tenant) {
                outside.push(format!(
                    "{metric}: {held} bytes for {added} added tenants, {a_tenant} a tenant"
                ));
            }
        }
        assert!(outside.is_empty(), "{}", outside.join("; "));
    }

    /// A limit keeps the amounts of the tenants it names beside its counters: a full limit that
    /// names a tenant holds each counter within the plain bound, and the named tenant's request
    /// allocates as another tenant's does.
    #[test]
    #[expect(clippy::print_stdout, reason = "the byte count is the test's report")]
    fn a_limit_that_names_a_tenant_keeps_each_counter_within_the_plain_bound() {
        const TENANTS: u64 = 65_536;
        const WARM: usize = 512;
        let list = ready_list(2);
        let limit =
            r#"{"requests_per_minute":1000,"tenants":{"team-a":{"requests_per_minute":2000}}}"#;
        let mut document = PolicySpec::preset("round_robin").expect("a preset of this build");
        let admission =
            serde_json::from_str(&format!(r#"{{"share":1.0,"rate_limits":[{limit}]}}"#))
                .expect("an admission whose limit names a tenant");
        document.admissions.insert("batch".to_owned(), admission);
        document.bindings[0].admission = Some("batch".to_owned());
        let listed = ("team-a".to_owned(), TenantSpec::default());
        document.tenants.extend([listed]);
        let stages = StageRegistry::builtin().stating_tenants();
        let spec = AppliedSpec::validate_in(&document, &stages, &[])
            .expect("the limit that names a tenant validates");
        let engine: &'static InProcess = Box::leak(Box::new(InProcess::new(spec)));
        let cell = ListCell::default();
        let lent = LentList::of(&list, &cell);
        let mut request = PlaceRequest::of(MODEL, WorkerLists::Single(lent));
        let named = fingerprint(b"team-a");
        let hash_of = |tenant: u64| tenant.wrapping_mul(0x9E37_79B9_7F4A_7C15);
        request.tenant_hash = named;
        for _ in 0..WARM {
            drop(engine.place(&request).expect("warm-up places"));
        }
        let added = TENANTS - 1;
        let before = bytes_held();
        for tenant in 2..=TENANTS {
            request.tenant_hash = hash_of(tenant);
            drop(engine.place(&request).expect("tenant places"));
        }
        let held = bytes_held() - before;
        let a_tenant = u64::try_from(held).expect("a count of bytes") / added;
        println!(
            "RESULT metric=gc_tenant_counter_beside_named_bytes value={a_tenant} unit=bytes spread=0 total={held}"
        );
        assert!(
            (60..=72).contains(&a_tenant),
            "{held} bytes for {added} added tenants, {a_tenant} a tenant"
        );
        let mut allocations = |tenant: u64| {
            request.tenant_hash = tenant;
            allocations_during(|| drop(engine.place(&request).expect("a placement"))).1
        };
        assert_eq!(
            allocations(named),
            allocations(hash_of(2)),
            "the named tenant's amounts are found with no allocation"
        );
    }
}

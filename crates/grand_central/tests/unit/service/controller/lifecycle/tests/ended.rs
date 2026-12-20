use std::{
    mem::size_of,
    sync::Arc,
    time::{Duration, Instant},
};

use smg_worker::load::state::{one_rank_load, LoadSnapshot};

use super::{
    super::{dispatched, tells},
    a_completed, a_dispatched, completed,
    restored::{listed, sent},
};
use crate::{
    document::spec::{AppliedSpec, PolicySpec},
    engine::{
        decision::{Pair, Target, Targets},
        view::{RequestFacts, Role, WireModes, WorkerId},
    },
    service::{
        controller::{
            decision_slots::tests::{holder, holding_with, ready},
            frame_loads, hello_pages,
        },
        proto,
    },
    stages::registry::StageRegistry,
    store::{
        DecodeMark, DecodeSide, GatewayId, Hand, LeaseRecord, LeaseState, MemoryStore, PickRecord,
    },
    tracking::lease::{Lease, LeaseId, LeaseKind, Side, DISPATCH_TTL},
};

const GW: GatewayId = GatewayId(19);
const MODEL: &str = "m";

fn least_load_doc(generation: u64, with_load_limit: bool) -> AppliedSpec {
    let mut doc = PolicySpec::preset("least_load").expect("least_load preset");
    doc.generation = generation;
    if with_load_limit {
        holding_with(
            doc,
            serde_json::json!({
                "single": [{ "limit": 8, "metrics": [{ "name": "sent.requests" }] }]
            }),
            StageRegistry::builtin(),
        )
    } else {
        AppliedSpec::validate(&doc).expect("valid least_load spec")
    }
}

fn single_record(
    store: &MemoryStore,
    id: u64,
    target: WorkerId,
    issued_at: Instant,
) -> LeaseRecord {
    let mut targets = Targets::new();
    targets.push(Target {
        id: target,
        ..Target::default()
    });
    LeaseRecord {
        lease: Lease {
            id: LeaseId(id),
            kind: LeaseKind::Credit,
            side: Side::Single,
            booked: target,
            generation: 1,
            issued_micros: store.micros(issued_at),
            tokens: 512,
            ..Lease::default()
        },
        gateway: GW,
        request: id,
        target,
        picked: PickRecord::of(&targets),
        decode: None,
        untold: false,
        term: 1,
        issued_at,
        dispatch_deadline: issued_at + DISPATCH_TTL,
        state: LeaseState::ISSUED,
    }
}

fn ended_on(store: &MemoryStore, rank: (WorkerId, u16), at: Instant, publication: u64) -> u32 {
    store.deciding(|world| {
        let (count, _) = world
            .spec()
            .engine()
            .counting_ended()
            .next()
            .expect("count");
        let tally = count.credits().tally.load();
        tally
            .get(&rank)
            .map_or(0, |row| row.release_counting(world.micros(at), publication))
    })
}

fn holds_any(store: &MemoryStore) -> bool {
    store.deciding(|world| {
        let (count, _) = world
            .spec()
            .engine()
            .counting_ended()
            .next()
            .expect("count");
        count.pass(&RequestFacts::default()).holds_any()
    })
}

fn snap_for(url: &str, running: i32, sampled_at: Instant) -> Arc<LoadSnapshot> {
    let mut report = one_rank_load(running, 0.1, 10.0);
    report.sampled_at = Some(sampled_at);
    report.loads[0].sampled_at = Some(sampled_at);
    LoadSnapshot::from_loads_for_test(vec![(url.to_owned(), report)])
}

#[test]
fn delayed_dispatch_receipt_does_not_discount_already_finished_request() {
    let store = Arc::new(MemoryStore::new());
    let objects = holder(&store);
    assert!(tells(&store, &objects));
    store.apply(least_load_doc(1, false)).expect("apply");
    store.set_term(1);
    let w = ready(
        &store,
        &objects,
        "w-delay",
        MODEL,
        Role::Single,
        WireModes::HTTP,
    );
    let url = objects.object_of(w).expect("worker").url().to_owned();
    let hand = Hand::new(GW);
    let t0 = Instant::now();

    // GlnCm: issued at t0 (0 ms), Dispatched received late at 8 ms, duration 10 ms (ended <= 10 ms).
    // Report sampled at 11 ms, told at 12 ms: already reflects completion, so ended must stay 0.
    let rec1 = single_record(&store, 1, w, t0);
    store.issue(rec1).expect("issue 1");
    dispatched(
        &store,
        &hand,
        &a_dispatched(1),
        t0 + Duration::from_millis(8),
    )
    .expect("disp 1");

    let rec2 = single_record(&store, 2, w, t0);
    store.issue(rec2).expect("issue 2");
    dispatched(
        &store,
        &hand,
        &a_dispatched(2),
        t0 + Duration::from_millis(8),
    )
    .expect("disp 2");

    let snap = snap_for(&url, 2, t0 + Duration::from_millis(11));
    let worker = objects.object_of(w).expect("worker");
    let publication = snap
        .scored_for(worker.as_ref())
        .expect("sample")
        .0
        .publication;
    store.deciding(|world| {
        frame_loads::tell(world, &objects, &snap, t0 + Duration::from_millis(12));
    });

    // Lease 1 finished at <= 10 ms (before report told at 12 ms): must NOT count!
    let mut c1 = a_completed(1, w);
    c1.duration_micros = 10_000;
    completed(&store, &hand, &c1).expect("complete 1");
    assert_eq!(
        ended_on(&store, (w, 0), t0 + Duration::from_millis(11), publication),
        0,
        "GlnCm: delayed Dispatched receipt + duration must not discount an already-finished request"
    );

    // Converse: Lease 2 has issued_at (0 ms) + duration (15 ms) = 15 ms > told (12 ms): MUST count!
    let mut c2 = a_completed(2, w);
    c2.duration_micros = 15_000;
    completed(&store, &hand, &c2).expect("complete 2");
    assert_eq!(
        ended_on(&store, (w, 0), t0 + Duration::from_millis(11), publication),
        1,
        "request with issued_at + duration > told must count"
    );
}

#[test]
fn hello_restored_single_and_decode_leases_are_excluded_from_ended_counts() {
    assert_eq!(size_of::<PickRecord>(), 40);

    let store = Arc::new(MemoryStore::new());
    let objects = holder(&store);
    assert!(tells(&store, &objects));
    store.apply(least_load_doc(1, false)).expect("apply");
    store.set_term(1);
    let single_w = ready(
        &store,
        &objects,
        "w-rest-s",
        MODEL,
        Role::Single,
        WireModes::HTTP,
    );
    let decode_w = ready(
        &store,
        &objects,
        "w-rest-d",
        MODEL,
        Role::Decode,
        WireModes::HTTP,
    );
    let s_url = objects.object_of(single_w).expect("w").url().to_owned();
    let d_url = objects.object_of(decode_w).expect("w").url().to_owned();
    let hand = Hand::new(GW);
    let t_hello = Instant::now() + Duration::from_millis(20);

    let mut s_assert = sent(10);
    s_assert.worker_id = single_w.0;
    let mut d_assert = sent(11);
    d_assert.worker_id = decode_w.0;
    d_assert.lease.as_mut().expect("lease").side = proto::Side::Decode.into();
    let pages = listed(vec![s_assert, d_assert]);
    let restored: u32 = pages
        .steps()
        .map(|step| {
            hello_pages::restore(
                &store,
                &hand,
                |id, rank| objects.lists_rank(id, rank),
                step,
                t_hello,
            )
        })
        .sum();
    assert_eq!(restored, 2);

    // Tell reports sampled at t_hello + 5 ms, told at t_hello + 6 ms.
    let mut s_rep = one_rank_load(1, 0.1, 10.0);
    s_rep.sampled_at = Some(t_hello + Duration::from_millis(5));
    s_rep.loads[0].sampled_at = Some(t_hello + Duration::from_millis(5));
    let mut d_rep = one_rank_load(1, 0.1, 10.0);
    d_rep.sampled_at = Some(t_hello + Duration::from_millis(5));
    d_rep.loads[0].sampled_at = Some(t_hello + Duration::from_millis(5));
    let snap = LoadSnapshot::from_loads_for_test(vec![(s_url, s_rep), (d_url, d_rep)]);
    let s_pub = snap
        .scored_for(objects.object_of(single_w).expect("w").as_ref())
        .expect("s")
        .0
        .publication;
    let d_pub = snap
        .scored_for(objects.object_of(decode_w).expect("w").as_ref())
        .expect("d")
        .0
        .publication;
    store.deciding(|world| {
        frame_loads::tell(world, &objects, &snap, t_hello + Duration::from_millis(6));
    });

    // Both restored leases complete with duration 10 ms (synthesized issued_at + 10 ms > told):
    // without PickRecord::RESTORED they would falsely count as 1.
    let mut s_done = a_completed(10, single_w);
    s_done.duration_micros = 10_000;
    completed(&store, &hand, &s_done).expect("complete restored single");

    let mut d_done = a_completed(11, decode_w);
    d_done.side = proto::Side::Decode.into();
    d_done.duration_micros = 10_000;
    completed(&store, &hand, &d_done).expect("complete restored decode");

    assert_eq!(
        ended_on(
            &store,
            (single_w, 0),
            t_hello + Duration::from_millis(5),
            s_pub
        ),
        0,
        "GlnCm: Hello-restored single lease must be excluded from ended counts"
    );
    assert_eq!(
        ended_on(
            &store,
            (decode_w, 0),
            t_hello + Duration::from_millis(5),
            d_pub
        ),
        0,
        "GlnCm: Hello-restored decode lease must be excluded from ended counts"
    );

    // Converse: a normally issued pair's decode side DOES count on completion.
    let mut pair_targets = Targets::new();
    pair_targets.push(Target {
        id: single_w,
        pair: Some(Pair {
            decode_id: decode_w,
            decode_dp_rank: 0,
            ..Pair::default()
        }),
        ..Target::default()
    });
    let t_pair = t_hello;
    let prefill = LeaseRecord {
        lease: Lease {
            id: LeaseId(12),
            kind: LeaseKind::Credit,
            side: Side::Prefill,
            booked: single_w,
            generation: 1,
            issued_micros: store.micros(t_pair),
            tokens: 512,
            ..Lease::default()
        },
        gateway: GW,
        request: 12,
        target: single_w,
        picked: PickRecord::of(&pair_targets),
        decode: Some(DecodeMark),
        untold: false,
        term: 1,
        issued_at: t_pair,
        dispatch_deadline: t_pair + DISPATCH_TTL,
        state: LeaseState::ISSUED,
    };
    let decode = DecodeSide {
        target: decode_w,
        picked: PickRecord::of_decodes(&pair_targets),
        session: Default::default(),
        session_verdict: Default::default(),
        state: LeaseState::ISSUED,
        tokens: 512,
        target_index: 0,
        untold: false,
    };
    store.issue_pair(prefill, decode).expect("issue pair");
    let d_disp = proto::Dispatched {
        side: proto::Side::Decode.into(),
        ..a_dispatched(12)
    };
    dispatched(&store, &hand, &d_disp, t_hello + Duration::from_millis(1)).expect("disp decode");
    let mut d_real = a_completed(12, decode_w);
    d_real.side = proto::Side::Decode.into();
    d_real.duration_micros = 10_000;
    completed(&store, &hand, &d_real).expect("complete normal decode");
    assert_eq!(
        ended_on(
            &store,
            (decode_w, 0),
            t_hello + Duration::from_millis(5),
            d_pub
        ),
        1,
        "non-restored decode lease completion must count"
    );
}

#[test]
fn report_before_queued_dispatch_drains_seeds_row_on_completion_without_precreating_rows() {
    let store = Arc::new(MemoryStore::new());
    let objects = holder(&store);
    assert!(tells(&store, &objects));
    // Admission load limit on single: singles enter tally at Dispatched, not at issue.
    store.apply(least_load_doc(1, true)).expect("apply");
    store.set_term(1);
    let w = ready(
        &store,
        &objects,
        "w-glncp",
        MODEL,
        Role::Single,
        WireModes::HTTP,
    );
    let url = objects.object_of(w).expect("worker").url().to_owned();
    let hand = Hand::new(GW);
    let t0 = Instant::now();

    store.issue(single_record(&store, 1, w, t0)).expect("issue");
    assert!(
        !holds_any(&store),
        "single under load limit has no row at issue"
    );

    // Hold the lease file as watched so Dispatched stays queued in its ring while tell() runs.
    let mut work = store.at_work();
    work.work();
    dispatched(
        &store,
        &hand,
        &a_dispatched(1),
        t0 + Duration::from_millis(2),
    )
    .expect("queued disp");
    assert!(
        !holds_any(&store),
        "queued Dispatched has not created a row yet"
    );

    // Load report arrives and runs frame_loads::tell BEFORE the queued Dispatched drains.
    let snap = snap_for(&url, 1, t0 + Duration::from_millis(5));
    let worker = objects.object_of(w).expect("worker");
    let publication = snap
        .scored_for(worker.as_ref())
        .expect("sample")
        .0
        .publication;
    store.deciding(|world| {
        frame_loads::tell(world, &objects, &snap, t0 + Duration::from_millis(6));
    });
    assert!(
        !holds_any(&store),
        "GlnCp: frame_loads::tell must leave holds_any() false (no precreated rows)"
    );

    // Drain Dispatched: row is created with done == 0.
    work.apply();
    assert!(holds_any(&store), "drained Dispatched created the rank row");

    // Completed arrives (issued_at + 10 ms > told 6 ms): count_ended seeds row once and counts it.
    let mut done = a_completed(1, w);
    done.duration_micros = 10_000;
    completed(&store, &hand, &done).expect("queued complete");
    work.rest();
    assert_eq!(
        ended_on(&store, (w, 0), t0 + Duration::from_millis(5), publication),
        1,
        "GlnCp: row created after tell() must be seeded from last_loads and count completion"
    );

    // Removing the worker leaves zero zombie rows even if tell() runs again.
    let rev = objects.read_row(w).expect("row").revision;
    objects.remove(&store, w, rev);
    assert!(!holds_any(&store), "removed worker must leave tally empty");
    store.deciding(|world| {
        frame_loads::tell(world, &objects, &snap, t0 + Duration::from_millis(12));
    });
    assert!(
        !holds_any(&store),
        "tell() after removal must leave zero zombie rows"
    );
}

use std::{
    mem::size_of,
    sync::Arc,
    time::{Duration, Instant},
};

use smg_worker::load::state::{one_rank_load, LoadSnapshot};
use tokio::sync::watch;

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
        let (count, delay) = world
            .spec()
            .engine()
            .counting_ended()
            .next()
            .expect("count");
        let tally = count.credits().tally.load();
        tally.get(&rank).map_or(0, |row| {
            row.release_counting(world.micros(at), publication, delay)
        })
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
    let (tx, rx) = watch::channel(Arc::new(LoadSnapshot::default()));
    assert!(tells(&store, &objects, rx));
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

    // Issued at t0 (0 ms), Dispatched received late at 8 ms, duration 10 ms (ended <= 10 ms).
    // Report sampled and published at 11 ms: already reflects completion, so ended must stay 0.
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
    tx.send_replace(Arc::clone(&snap));
    store.deciding(|world| {
        frame_loads::tell(world, &objects, &snap, t0 + Duration::from_millis(12));
    });

    // Lease 1 finished at <= 10 ms (before report published_at 11 ms): must NOT count!
    let mut c1 = a_completed(1, w);
    c1.duration_micros = 10_000;
    completed(&store, &hand, &c1).expect("complete 1");
    assert_eq!(
        ended_on(&store, (w, 0), t0 + Duration::from_millis(11), publication),
        0,
        "delayed Dispatched receipt + duration must not discount an already-finished request"
    );

    // Converse: Lease 2 has issued_at (0 ms) + duration (15 ms) = 15 ms > published_at (11 ms): MUST count!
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
    let (tx, rx) = watch::channel(Arc::new(LoadSnapshot::default()));
    assert!(tells(&store, &objects, rx));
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

    // Tell reports sampled and published at t_hello + 5 ms.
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
    tx.send_replace(Arc::clone(&snap));
    store.deciding(|world| {
        frame_loads::tell(world, &objects, &snap, t_hello + Duration::from_millis(6));
    });

    // Both restored leases complete with duration 10 ms (synthesized issued_at + 10 ms > published_at 5 ms):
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
        "Hello-restored single lease must be excluded from ended counts"
    );
    assert_eq!(
        ended_on(
            &store,
            (decode_w, 0),
            t_hello + Duration::from_millis(5),
            d_pub
        ),
        0,
        "Hello-restored decode lease must be excluded from ended counts"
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
    let (tx, rx) = watch::channel(Arc::new(LoadSnapshot::default()));
    assert!(tells(&store, &objects, rx));
    // Admission load limit on single: singles enter tally at Dispatched, not at issue.
    store.apply(least_load_doc(1, true)).expect("apply");
    store.set_term(1);
    let w = ready(
        &store,
        &objects,
        "w-queued",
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
    tx.send_replace(Arc::clone(&snap));
    store.deciding(|world| {
        frame_loads::tell(world, &objects, &snap, t0 + Duration::from_millis(6));
    });
    assert!(
        !holds_any(&store),
        "frame_loads::tell must leave holds_any() false (no precreated rows)"
    );

    // Drain Dispatched: row is created with done == 0.
    work.apply();
    assert!(holds_any(&store), "drained Dispatched created the rank row");

    // Completed arrives (issued_at + 10 ms > published_at 5 ms): completed seeds row once and counts it.
    let mut done = a_completed(1, w);
    done.duration_micros = 10_000;
    completed(&store, &hand, &done).expect("queued complete");
    work.rest();
    assert_eq!(
        ended_on(&store, (w, 0), t0 + Duration::from_millis(5), publication),
        1,
        "row created after tell() must be seeded from monitor snapshot and count completion"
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

#[test]
fn completion_naming_wrong_worker_does_not_discount_booked_worker() {
    let store = Arc::new(MemoryStore::new());
    let objects = holder(&store);
    let (tx, rx) = watch::channel(Arc::new(LoadSnapshot::default()));
    assert!(tells(&store, &objects, rx));
    store.apply(least_load_doc(1, false)).expect("apply");
    store.set_term(1);
    let w1 = ready(
        &store,
        &objects,
        "w-b1",
        MODEL,
        Role::Single,
        WireModes::HTTP,
    );
    let w2 = ready(
        &store,
        &objects,
        "w-b2",
        MODEL,
        Role::Single,
        WireModes::HTTP,
    );
    let d1 = ready(
        &store,
        &objects,
        "d-b1",
        MODEL,
        Role::Decode,
        WireModes::HTTP,
    );
    let d2 = ready(
        &store,
        &objects,
        "d-b2",
        MODEL,
        Role::Decode,
        WireModes::HTTP,
    );
    let w1_url = objects.object_of(w1).expect("w1").url().to_owned();
    let d1_url = objects.object_of(d1).expect("d1").url().to_owned();
    let hand = Hand::new(GW);
    let t0 = Instant::now();

    store
        .issue(single_record(&store, 1, w1, t0))
        .expect("issue single");
    dispatched(
        &store,
        &hand,
        &a_dispatched(1),
        t0 + Duration::from_millis(1),
    )
    .expect("disp w1");

    let mut targets = Targets::new();
    targets.push(Target {
        id: w1,
        pair: Some(Pair {
            decode_id: d1,
            decode_dp_rank: 0,
            ..Pair::default()
        }),
        ..Target::default()
    });
    let prefill = LeaseRecord {
        lease: Lease {
            id: LeaseId(2),
            kind: LeaseKind::Credit,
            side: Side::Prefill,
            booked: w1,
            generation: 1,
            issued_micros: store.micros(t0),
            tokens: 512,
            ..Lease::default()
        },
        gateway: GW,
        request: 2,
        target: w1,
        picked: PickRecord::of(&targets),
        decode: Some(DecodeMark),
        untold: false,
        term: 1,
        issued_at: t0,
        dispatch_deadline: t0 + DISPATCH_TTL,
        state: LeaseState::ISSUED,
    };
    let decode = DecodeSide {
        target: d1,
        picked: PickRecord::of_decodes(&targets),
        session: Default::default(),
        session_verdict: Default::default(),
        state: LeaseState::ISSUED,
        tokens: 512,
        target_index: 0,
        untold: false,
    };
    store.issue_pair(prefill, decode).expect("issue pair");
    store.deciding(|world| {
        world.spec().engine().decode_issued(
            &decode.lease(&prefill.lease),
            &Target {
                id: d1,
                ..Target::default()
            },
            || objects.lists_rank(d1, 0),
        );
    });
    let d_disp = proto::Dispatched {
        side: proto::Side::Decode.into(),
        ..a_dispatched(2)
    };
    dispatched(&store, &hand, &d_disp, t0 + Duration::from_millis(1)).expect("disp d1");

    let mut s_rep = one_rank_load(1, 0.1, 10.0);
    s_rep.sampled_at = Some(t0 + Duration::from_millis(5));
    s_rep.loads[0].sampled_at = Some(t0 + Duration::from_millis(5));
    let mut d_rep = one_rank_load(1, 0.1, 10.0);
    d_rep.sampled_at = Some(t0 + Duration::from_millis(5));
    d_rep.loads[0].sampled_at = Some(t0 + Duration::from_millis(5));
    let snap = LoadSnapshot::from_loads_for_test(vec![(w1_url, s_rep), (d1_url, d_rep)]);
    let w1_pub = snap
        .scored_for(objects.object_of(w1).expect("w1").as_ref())
        .expect("w1 sample")
        .0
        .publication;
    let d1_pub = snap
        .scored_for(objects.object_of(d1).expect("d1").as_ref())
        .expect("d1 sample")
        .0
        .publication;
    tx.send_replace(Arc::clone(&snap));
    store.deciding(|world| {
        frame_loads::tell(world, &objects, &snap, t0 + Duration::from_millis(6));
    });

    let mut bad_single = a_completed(1, w2);
    bad_single.duration_micros = 10_000;
    completed(&store, &hand, &bad_single).expect("complete wrong single");

    let mut bad_decode = a_completed(2, d2);
    bad_decode.side = proto::Side::Decode.into();
    bad_decode.duration_micros = 10_000;
    completed(&store, &hand, &bad_decode).expect("complete wrong decode");

    assert_eq!(
        ended_on(&store, (w1, 0), t0 + Duration::from_millis(5), w1_pub),
        0,
        "completion naming another worker must not discount the booked single worker"
    );
    assert_eq!(
        ended_on(&store, (d1, 0), t0 + Duration::from_millis(5), d1_pub),
        0,
        "completion naming another worker must not discount the booked decode worker"
    );
}

#[test]
fn separately_issued_decode_dates_completion_from_decode_issue_time() {
    let store = Arc::new(MemoryStore::new());
    let objects = holder(&store);
    let (tx, rx) = watch::channel(Arc::new(LoadSnapshot::default()));
    assert!(tells(&store, &objects, rx));
    store.apply(least_load_doc(1, false)).expect("apply");
    store.set_term(1);
    let prefill_w = ready(
        &store,
        &objects,
        "p-lat",
        MODEL,
        Role::Prefill,
        WireModes::HTTP,
    );
    let decode_w = ready(
        &store,
        &objects,
        "d-lat",
        MODEL,
        Role::Decode,
        WireModes::HTTP,
    );
    let d_url = objects.object_of(decode_w).expect("d").url().to_owned();
    let hand = Hand::new(GW);
    let t0 = Instant::now();

    let mut targets = Targets::new();
    targets.push(Target {
        id: prefill_w,
        pair: Some(Pair {
            decode_id: decode_w,
            decode_dp_rank: 0,
            ..Pair::default()
        }),
        ..Target::default()
    });
    let pair_prefill = |id| LeaseRecord {
        lease: Lease {
            id: LeaseId(id),
            kind: LeaseKind::Credit,
            side: Side::Prefill,
            booked: prefill_w,
            generation: 1,
            issued_micros: store.micros(t0),
            tokens: 512,
            ..Lease::default()
        },
        gateway: GW,
        request: id,
        target: prefill_w,
        picked: PickRecord::of(&targets),
        decode: Some(DecodeMark),
        untold: false,
        term: 1,
        issued_at: t0,
        dispatch_deadline: t0 + DISPATCH_TTL,
        state: LeaseState::ISSUED,
    };
    let chosen_decode = || DecodeSide {
        target: decode_w,
        picked: PickRecord::of_decodes(&targets),
        session: Default::default(),
        session_verdict: Default::default(),
        state: LeaseState::Chosen,
        tokens: 512,
        target_index: 0,
        untold: false,
    };
    let issued_decode = || DecodeSide {
        state: LeaseState::ISSUED,
        ..chosen_decode()
    };

    for id in [1u64, 2] {
        store
            .issue_pair(pair_prefill(id), chosen_decode())
            .expect("issue chosen pair");
        let p_disp = proto::Dispatched {
            side: proto::Side::Prefill.into(),
            ..a_dispatched(id)
        };
        dispatched(&store, &hand, &p_disp, t0 + Duration::from_millis(1)).expect("disp prefill");
        let decode_at = t0 + Duration::from_millis(100);
        store
            .issue_decided_decode(GW, LeaseId(id), issued_decode(), decode_at, |lease| {
                store.deciding(|world| {
                    let issued = Lease {
                        issued_micros: world.micros(decode_at),
                        ..*lease
                    };
                    world.spec().engine().decode_issued(
                        &issued,
                        &Target {
                            id: decode_w,
                            ..Target::default()
                        },
                        || objects.lists_rank(decode_w, 0),
                    );
                });
            })
            .expect("issue decode at 100 ms");
        let d_disp = proto::Dispatched {
            side: proto::Side::Decode.into(),
            ..a_dispatched(id)
        };
        dispatched(&store, &hand, &d_disp, t0 + Duration::from_millis(101)).expect("disp decode");
    }

    let snap = snap_for(&d_url, 2, t0 + Duration::from_millis(105));
    let d_pub = snap
        .scored_for(objects.object_of(decode_w).expect("d").as_ref())
        .expect("d sample")
        .0
        .publication;
    tx.send_replace(Arc::clone(&snap));
    store.deciding(|world| {
        frame_loads::tell(world, &objects, &snap, t0 + Duration::from_millis(106));
    });

    // Issued at 100 ms, duration 20 ms -> ended at 120 ms > published_at 105 ms: must count 1.
    let mut c1 = a_completed(1, decode_w);
    c1.side = proto::Side::Decode.into();
    c1.duration_micros = 20_000;
    completed(&store, &hand, &c1).expect("complete decode 1");
    assert_eq!(
        ended_on(
            &store,
            (decode_w, 0),
            t0 + Duration::from_millis(105),
            d_pub
        ),
        1,
        "separately issued decode must date completion from decode issue time"
    );

    // Converse: issued at 100 ms, duration 5 ms -> ended at 105 ms == published_at 105 ms: must not count.
    let mut c2 = a_completed(2, decode_w);
    c2.side = proto::Side::Decode.into();
    c2.duration_micros = 5_000;
    completed(&store, &hand, &c2).expect("complete decode 2");
    assert_eq!(
        ended_on(
            &store,
            (decode_w, 0),
            t0 + Duration::from_millis(105),
            d_pub
        ),
        1,
        "decode whose conservative end precedes report observation must not count"
    );
}

#[test]
fn completion_racing_newer_load_publication_reconciles_row_before_counting() {
    let store = Arc::new(MemoryStore::new());
    let objects = holder(&store);
    let (tx, rx) = watch::channel(Arc::new(LoadSnapshot::default()));
    assert!(tells(&store, &objects, rx));
    store.apply(least_load_doc(1, false)).expect("apply");
    store.set_term(1);
    let w = ready(
        &store,
        &objects,
        "w-race",
        MODEL,
        Role::Single,
        WireModes::HTTP,
    );
    let url = objects.object_of(w).expect("w").url().to_owned();
    let hand = Hand::new(GW);
    let t0 = Instant::now();

    store.issue(single_record(&store, 1, w, t0)).expect("issue");
    dispatched(
        &store,
        &hand,
        &a_dispatched(1),
        t0 + Duration::from_millis(10),
    )
    .expect("disp");

    let snap1 = snap_for(&url, 1, t0 + Duration::from_millis(5));
    tx.send_replace(Arc::clone(&snap1));
    store.deciding(|world| {
        frame_loads::tell(world, &objects, &snap1, t0 + Duration::from_millis(6));
    });

    // Expose a newer publication on the monitor channel before tell() runs for snap2.
    let snap2 = snap_for(&url, 1, t0 + Duration::from_millis(15));
    let pub2 = snap2
        .scored_for(objects.object_of(w).expect("w").as_ref())
        .expect("sample")
        .0
        .publication;
    tx.send_replace(Arc::clone(&snap2));

    let mut done = a_completed(1, w);
    done.duration_micros = 25_000;
    completed(&store, &hand, &done).expect("complete racing tell");

    store.deciding(|world| {
        frame_loads::tell(world, &objects, &snap2, t0 + Duration::from_millis(16));
    });
    assert_eq!(
        ended_on(&store, (w, 0), t0 + Duration::from_millis(15), pub2),
        1,
        "completion racing a newer load publication must survive tell() updating the row"
    );
}

#[tokio::test]
async fn unrelated_worker_publication_keeps_queued_dispatch_observation_instant() {
    use smg_worker::{
        common_proto::EngineLoad, load::monitor::WorkerMonitor, test_support::LoadReaders,
    };

    let store = Arc::new(MemoryStore::new());
    let objects = holder(&store);
    let monitor = Arc::new(WorkerMonitor::new(
        Arc::clone(objects.registry()),
        Arc::new(LoadReaders::Aware),
        1,
        false,
        false,
    ));
    assert!(tells(&store, &objects, monitor.subscribe()));
    store.apply(least_load_doc(1, true)).expect("apply");
    store.set_term(1);
    let wa = ready(
        &store,
        &objects,
        "w-qa",
        MODEL,
        Role::Single,
        WireModes::HTTP,
    );
    let wb = ready(
        &store,
        &objects,
        "w-qb",
        MODEL,
        Role::Single,
        WireModes::HTTP,
    );
    let wc = ready(
        &store,
        &objects,
        "w-qc",
        MODEL,
        Role::Single,
        WireModes::HTTP,
    );
    let obj_a = objects.object_of(wa).expect("wa");
    let obj_b = objects.object_of(wb).expect("wb");
    let obj_c = objects.object_of(wc).expect("wc");
    let hand = Hand::new(GW);
    let t0 = Instant::now();

    store
        .issue(single_record(&store, 1, wa, t0))
        .expect("issue wa");
    store
        .issue(single_record(&store, 2, wc, t0))
        .expect("issue wc");
    let mut work = store.at_work();
    work.work();
    dispatched(&store, &hand, &a_dispatched(1), t0 + Duration::from_secs(2)).expect("disp wa");
    dispatched(&store, &hand, &a_dispatched(2), t0 + Duration::from_secs(2)).expect("disp wc");

    let busy = EngineLoad {
        running_requests: 1,
        ..EngineLoad::default()
    };
    // Workers A and C publish first (at ~6 s) before their tally rows exist.
    monitor.apply_pushed_load(&obj_a, 0, &busy, t0 + Duration::from_secs(6));
    monitor.apply_pushed_load(&obj_c, 0, &busy, t0 + Duration::from_secs(6));
    monitor.flush_pushed_for_test();
    let snap_ac = monitor.load_snapshot();
    let pub_a = snap_ac.scored_for(obj_a.as_ref()).expect("a").0.publication;
    let pub_c = snap_ac.scored_for(obj_c.as_ref()).expect("c").0.publication;
    store.deciding(|world| {
        frame_loads::tell(world, &objects, &snap_ac, t0 + Duration::from_secs(6));
    });

    // Unrelated worker B publishes later at 16 s while A and C keep their publications.
    monitor.apply_pushed_load(&obj_b, 0, &busy, t0 + Duration::from_secs(16));
    monitor.flush_pushed_for_test();
    let snap_abc = monitor.load_snapshot();
    assert_eq!(
        snap_abc
            .scored_for(obj_a.as_ref())
            .expect("a kept")
            .0
            .publication,
        pub_a
    );
    assert_eq!(
        snap_abc
            .scored_coverage_for(obj_a.as_ref())
            .map(|(_, at, _)| at),
        snap_ac
            .scored_coverage_for(obj_a.as_ref())
            .map(|(_, at, _)| at),
        "unrelated publish must keep worker A's snapshot observation instant"
    );
    store.deciding(|world| {
        frame_loads::tell(world, &objects, &snap_abc, t0 + Duration::from_secs(16));
    });

    // Drain Dispatched, then apply A's Completed before the second tell() so A exercises lazy
    // seeding while C is seeded eagerly by tell().
    work.apply();
    let mut done_a = a_completed(1, wa);
    done_a.duration_micros = 10_000_000;
    completed(&store, &hand, &done_a).expect("complete wa");
    work.apply();
    assert_eq!(
        ended_on(&store, (wa, 0), t0 + Duration::from_secs(6), pub_a),
        1,
        "unrelated worker publication must not overwrite A's earlier observation instant"
    );

    store.deciding(|world| {
        frame_loads::tell(world, &objects, &snap_abc, t0 + Duration::from_secs(16));
    });
    let mut done_c = a_completed(2, wc);
    done_c.duration_micros = 10_000_000;
    completed(&store, &hand, &done_c).expect("complete wc");
    work.rest();
    monitor.stop().await;

    assert_eq!(
        ended_on(&store, (wc, 0), t0 + Duration::from_secs(6), pub_c),
        1,
        "tell() loop after row creation must also keep C's earlier observation instant"
    );
}

#[test]
fn unpaired_decode_completed_with_decode_side_credits_booked_worker() {
    let store = Arc::new(MemoryStore::new());
    let objects = holder(&store);
    let (tx, rx) = watch::channel(Arc::new(LoadSnapshot::default()));
    assert!(tells(&store, &objects, rx));
    store.apply(least_load_doc(1, false)).expect("apply");
    store.set_term(1);
    let d1 = ready(
        &store,
        &objects,
        "d-alone-1",
        MODEL,
        Role::Decode,
        WireModes::HTTP,
    );
    let d2 = ready(
        &store,
        &objects,
        "d-alone-2",
        MODEL,
        Role::Decode,
        WireModes::HTTP,
    );
    let p1 = ready(
        &store,
        &objects,
        "p-only-1",
        MODEL,
        Role::Prefill,
        WireModes::HTTP,
    );
    let d1_url = objects.object_of(d1).expect("d1").url().to_owned();
    let p1_url = objects.object_of(p1).expect("p1").url().to_owned();
    let hand = Hand::new(GW);
    let t0 = Instant::now();

    // Standalone decode lease: single LeaseRecord (decode: None, side: Side::Single).
    store
        .issue(single_record(&store, 1, d1, t0))
        .expect("issue standalone decode 1");
    dispatched(
        &store,
        &hand,
        &a_dispatched(1),
        t0 + Duration::from_millis(2),
    )
    .expect("disp standalone decode 1");
    store
        .issue(single_record(&store, 2, d1, t0))
        .expect("issue standalone decode 2");
    dispatched(
        &store,
        &hand,
        &a_dispatched(2),
        t0 + Duration::from_millis(2),
    )
    .expect("disp standalone decode 2");

    // Prefill-only lease (decode not yet issued) must not match a Side::Decode completion.
    let mut prefill_rec = single_record(&store, 3, p1, t0);
    prefill_rec.lease.side = Side::Prefill;
    store.issue(prefill_rec).expect("issue prefill-only");
    let mut p_disp = a_dispatched(3);
    p_disp.side = proto::Side::Prefill.into();
    dispatched(&store, &hand, &p_disp, t0 + Duration::from_millis(2)).expect("disp prefill");

    let mut d_rep = one_rank_load(2, 0.1, 10.0);
    d_rep.sampled_at = Some(t0 + Duration::from_millis(5));
    d_rep.loads[0].sampled_at = Some(t0 + Duration::from_millis(5));
    let mut p_rep = one_rank_load(1, 0.1, 10.0);
    p_rep.sampled_at = Some(t0 + Duration::from_millis(5));
    p_rep.loads[0].sampled_at = Some(t0 + Duration::from_millis(5));
    let snap = LoadSnapshot::from_loads_for_test(vec![(d1_url, d_rep), (p1_url, p_rep)]);
    let d_pub = snap
        .scored_for(objects.object_of(d1).expect("d1").as_ref())
        .expect("d1 sample")
        .0
        .publication;
    let p_pub = snap
        .scored_for(objects.object_of(p1).expect("p1").as_ref())
        .expect("p1 sample")
        .0
        .publication;
    tx.send_replace(Arc::clone(&snap));
    store.deciding(|world| {
        frame_loads::tell(world, &objects, &snap, t0 + Duration::from_millis(6));
    });

    // Wrong served worker on standalone decode still deducts 0.
    let mut wrong = a_completed(1, d2);
    wrong.side = proto::Side::Decode.into();
    wrong.duration_micros = 10_000;
    completed(&store, &hand, &wrong).expect("complete wrong worker");
    assert_eq!(
        ended_on(&store, (d1, 0), t0 + Duration::from_millis(5), d_pub),
        0
    );

    // Prefill-only lease completed with Side::Decode still deducts 0.
    let mut prefill_as_decode = a_completed(3, p1);
    prefill_as_decode.side = proto::Side::Decode.into();
    prefill_as_decode.duration_micros = 10_000;
    completed(&store, &hand, &prefill_as_decode).expect("complete prefill with decode side");
    assert_eq!(
        ended_on(&store, (p1, 0), t0 + Duration::from_millis(5), p_pub),
        0
    );

    // Standalone decode completed with Side::Decode and matching served worker must count 1.
    let mut ok = a_completed(2, d1);
    ok.side = proto::Side::Decode.into();
    ok.duration_micros = 10_000;
    completed(&store, &hand, &ok).expect("complete standalone decode");
    assert_eq!(
        ended_on(&store, (d1, 0), t0 + Duration::from_millis(5), d_pub),
        1,
        "unpaired decode completed with Side::Decode must credit the booked worker"
    );
}

#[test]
fn completion_between_monitor_send_replace_and_tell_keeps_credit() {
    let store = Arc::new(MemoryStore::new());
    let objects = holder(&store);
    let (tx, rx) = watch::channel(Arc::new(LoadSnapshot::default()));
    assert!(tells(&store, &objects, rx));
    store.apply(least_load_doc(1, false)).expect("apply");
    store.set_term(1);
    let w = ready(
        &store,
        &objects,
        "w-gap",
        MODEL,
        Role::Single,
        WireModes::HTTP,
    );
    let url = objects.object_of(w).expect("w").url().to_owned();
    let hand = Hand::new(GW);
    let t0 = Instant::now();

    store.issue(single_record(&store, 1, w, t0)).expect("issue");
    dispatched(
        &store,
        &hand,
        &a_dispatched(1),
        t0 + Duration::from_millis(2),
    )
    .expect("disp");

    let snap1 = snap_for(&url, 1, t0 + Duration::from_millis(5));
    tx.send_replace(Arc::clone(&snap1));
    store.deciding(|world| {
        frame_loads::tell(world, &objects, &snap1, t0 + Duration::from_millis(5));
    });

    // Monitor publishes snap2 (sampled at 6 ms) via send_replace, BEFORE tell_engine wakes up.
    let snap2 = snap_for(&url, 1, t0 + Duration::from_millis(6));
    let pub2 = snap2
        .scored_for(objects.object_of(w).expect("w").as_ref())
        .expect("snap2")
        .0
        .publication;
    tx.send_replace(Arc::clone(&snap2));

    // Completion arrives at 10 ms between send_replace and tell.
    let mut done = a_completed(1, w);
    done.duration_micros = 10_000;
    completed(&store, &hand, &done).expect("complete before tell");
    assert_eq!(
        ended_on(&store, (w, 0), t0 + Duration::from_millis(6), pub2),
        1,
        "completion between send_replace and tell must reconcile against the monitor's snapshot"
    );

    // Delayed tell_engine catches up with snap2 and must preserve the credit.
    store.deciding(|world| {
        frame_loads::tell(world, &objects, &snap2, t0 + Duration::from_millis(12));
    });
    assert_eq!(
        ended_on(&store, (w, 0), t0 + Duration::from_millis(6), pub2),
        1,
        "subsequent tell for snap2 must keep credit earned between send_replace and tell"
    );
}

#[test]
fn stale_generation_teller_does_not_invalidate_reloaded_completion_credit() {
    use crate::document::spec::API_VERSION;

    let doc_with_delay = |generation: u64, delay_ms: Option<u32>| {
        let mut profile = serde_json::json!({
            "score": ["least-load"],
            "pick": "best",
        });
        if let Some(delay) = delay_ms {
            profile["sent_report_delay_ms"] = serde_json::json!(delay);
        }
        let spec: PolicySpec = serde_json::from_value(serde_json::json!({
            "apiVersion": API_VERSION,
            "generation": generation,
            "profiles": { "p": profile },
            "admissions": {
                "batch": {
                    "load_limits": {
                        "single": [{ "limit": 8, "metrics": [{ "name": "sent.requests" }] }]
                    },
                    "scheduler": {
                        "retry_after_s": { "min": 1, "max": 2 },
                        "queues": [{ "priority": -1, "size": 8, "timeout_ms": 1000 }]
                    }
                }
            },
            "bindings": [{ "profile": "p", "admission": "batch" }]
        }))
        .expect("valid spec");
        AppliedSpec::validate(&spec).expect("valid")
    };

    let store = Arc::new(MemoryStore::new());
    let objects = holder(&store);
    let (tx, rx) = watch::channel(Arc::new(LoadSnapshot::default()));
    assert!(tells(&store, &objects, rx));
    store.apply(doc_with_delay(1, None)).expect("apply gen 1");
    store.set_term(1);
    let w = ready(
        &store,
        &objects,
        "w-stale-gen",
        MODEL,
        Role::Single,
        WireModes::HTTP,
    );
    let url = objects.object_of(w).expect("w").url().to_owned();
    let hand = Hand::new(GW);
    let t0 = Instant::now();

    store.issue(single_record(&store, 1, w, t0)).expect("issue");
    dispatched(
        &store,
        &hand,
        &a_dispatched(1),
        t0 + Duration::from_millis(4),
    )
    .expect("disp");

    // Capture gen-1 snapshot as a teller paused before updating rank rows.
    let gen1_world = store.snapshot();

    // Reload raises sent_report_delay_ms to 5 ms, reusing the sent.requests tally.
    store
        .apply(doc_with_delay(2, Some(5)))
        .expect("apply gen 2");

    // Report sampled at 10 ms; under gen 2 (delay 5 ms -> through 5 ms), the 4 ms send qualifies.
    let snap = snap_for(&url, 1, t0 + Duration::from_millis(10));
    let pub_no = snap
        .scored_for(objects.object_of(w).expect("w").as_ref())
        .expect("sample")
        .0
        .publication;
    tx.send_replace(Arc::clone(&snap));
    store.deciding(|world| {
        frame_loads::tell(world, &objects, &snap, t0 + Duration::from_millis(10));
    });
    let mut done = a_completed(1, w);
    done.duration_micros = 15_000;
    completed(&store, &hand, &done).expect("complete under gen 2");
    assert_eq!(
        ended_on(&store, (w, 0), t0 + Duration::from_millis(10), pub_no),
        1,
        "gen 2 completion must earn credit under 5 ms delay"
    );

    // Paused gen-1 (0 ms delay) teller resumes on the same snapshot.
    frame_loads::tell(&gen1_world, &objects, &snap, t0 + Duration::from_millis(10));
    assert_eq!(
        ended_on(&store, (w, 0), t0 + Duration::from_millis(10), pub_no),
        1,
        "older-generation teller must not overwrite told_delay and invalidate reloaded credit"
    );
}

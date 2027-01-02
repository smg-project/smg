//! What a gateway sends of a lease is counted, whatever it asked again before.

use super::{super::super::super::decider_of, *};
use crate::{
    document::spec::{AppliedSpec, PolicySpec},
    engine::{
        decision::{Pair, Target, Targets},
        view::{Candidate, RequestFacts},
        Session, SessionVerdict,
    },
    service::controller::{
        gateways,
        hello_pages::{self, tests as pages},
        lifecycle,
    },
    stages::StageRegistry,
    store::{memory::seam, DecodeSide, LeaseRecord, Listed, PickRecord, Sides},
    tracking::lease::{REMEMBERED, REMEMBERED_FOR},
};

fn say(store: &MemoryStore, lease: LeaseId, side: Side, at: Instant) {
    let hand = Hand::new(GATEWAY);
    store.hand(&hand, lease, Said::Dispatched(sent(side), at));
    store.hand_back(hand);
}

fn issued(store: &MemoryStore, gateway: GatewayId, request: u64, at: Instant) -> LeaseId {
    let record = LeaseRecord {
        term: 1,
        ..gateways::tests::lease(gateway, request, at)
    };
    store.issue_decided(record, |_| {}).expect("a lease").id
}

fn repeated(store: &MemoryStore, gateway: GatewayId, request: u64, at: Instant) -> LeaseId {
    let lease = issued(store, gateway, request, at);
    assert!(
        store.asked_again(gateway, request, at),
        "it ended the lease"
    );
    lease
}

#[tokio::test]
async fn a_pair_asked_again_behind_its_encode_is_counted_when_its_sides_are_sent() {
    let (mut bed, _told, _) = later_bed();
    let (_, sides) = pair_of(&bed.ask(pair_frame(1, false)).await);
    let (lease, at) = (LeaseId(sides[0].0), bed.script.taken);
    say(&bed.store, lease, Side::Encode, at);
    settled(|| bed.store.working() == 0).await;
    let _ = bed.ask(again(pair_frame(1, false))).await;
    assert_eq!(bed.store.sides(GATEWAY, lease), None, "the repeat ended it");

    say(&bed.store, lease, Side::Prefill, at);
    say(&bed.store, lease, Side::Decode, at);
    settled(|| bed.store.working() == 0).await;
    let pair = bed.store.sides(GATEWAY, lease).expect("on file again");
    let states = [pair.record.state, pair.decode.expect("a pair").state];
    assert_eq!(states, [LeaseState::Dispatched { at }; 2]);
}

#[test]
fn a_dispatch_handed_while_a_repeat_ends_its_lease_is_counted() {
    // The bed's decider takes no job: this thread works at the file, as a decider does, so what
    // another one hands waits in the ring.
    let (bed, _told, _) = later_bed();
    let (store, at, worker) = (Arc::clone(&bed.store), bed.script.taken, bed.workers[0]);
    let record = LeaseRecord {
        term: 1,
        target: worker,
        ..gateways::tests::lease(GATEWAY, 5, at)
    };
    let id = store.issue_decided(record, |_| {}).expect("a lease").id;
    assert_eq!(booked(&bed, [worker]), [1], "issued books the worker");
    let beside = Arc::clone(&store);
    seam::on_turn(move || {
        let handing = thread::spawn(move || {
            let sent = Said::Dispatched(Dispatch::default(), at);
            beside.hand(&Hand::new(GATEWAY), id, sent);
        });
        handing.join().expect("the dispatch waits in the ring");
    });
    let working = store.at_work();
    assert!(store.asked_again(GATEWAY, 5, at), "it ended the lease");
    assert_eq!(
        booked(&bed, [worker]),
        [0],
        "abandonment unbooks while the dispatch waits"
    );
    drop(working);
    let lease = store.get(GATEWAY, id).expect("on file again");
    assert_eq!(lease.state, LeaseState::Dispatched { at });
    assert_eq!(booked(&bed, [worker]), [1], "recovery rebooks the worker");
    assert!(store.released(GATEWAY, id, None, ReleaseReason::ClientGone));
    assert_eq!(booked(&bed, [worker]), [0], "release unbooks the worker");
}

#[test]
fn a_gateway_that_repeats_pushes_out_no_lease_another_one_left() {
    let (bed, _told, _) = later_bed();
    let (store, issued_at) = (&bed.store, bed.script.taken);
    let [quiet, busy] = [1, 2].map(GatewayId);
    let by_deadline = issued(store, quiet, 1, issued_at);
    let at = issued_at + DISPATCH_TTL;
    assert_eq!(store.expire(at).len(), 1);
    let by_repeat = repeated(store, quiet, 2, at);
    let of_busy = (0..=REMEMBERED).map(|_| repeated(store, busy, 3, at));
    let of_busy = of_busy.collect::<Vec<_>>();

    let counted = |gateway: GatewayId, leases: &[LeaseId]| {
        let sent = |&&id: &&LeaseId| store.dispatched(gateway, id, Dispatch::default(), at);
        leases.iter().filter(sent).count()
    };
    assert_eq!(counted(quiet, &[by_deadline, by_repeat]), 2);
    assert_eq!(counted(busy, &of_busy[..3]), 0, "it gave up its own oldest");
    assert_eq!(counted(busy, &of_busy[3..]), REMEMBERED - 2);
}

#[test]
fn a_repeat_pushes_out_no_lease_a_deadline_ended() {
    let (bed, _told, _) = later_bed();
    let (store, issued_at) = (&bed.store, bed.script.taken);
    let first = issued(store, GATEWAY, 1, issued_at);
    for request in 2..=REMEMBERED as u64 {
        issued(store, GATEWAY, request, issued_at);
    }
    let at = issued_at + DISPATCH_TTL;
    assert_eq!(store.expire(at).len(), REMEMBERED);
    let beside = GatewayId(GATEWAY.0 + 1);
    let lease = repeated(store, beside, 1, at);
    assert!(!store.dispatched(beside, lease, Dispatch::default(), at));
    assert!(store.dispatched(GATEWAY, first, Dispatch::default(), at));
}

#[test]
fn dead_deadline_slots_do_not_block_a_repeat_at_the_bound() {
    let (bed, _told, _) = later_bed();
    let (store, issued_at) = (&bed.store, bed.script.taken);
    let leases = (1..=REMEMBERED as u64)
        .map(|request| issued(store, GATEWAY, request, issued_at))
        .collect::<Vec<_>>();
    let at = issued_at + DISPATCH_TTL;
    assert_eq!(store.expire(at).len(), REMEMBERED);
    for lease in leases {
        assert!(!store.released(GATEWAY, lease, None, ReleaseReason::ClientGone));
    }
    let beside = GatewayId(GATEWAY.0 + 1);
    let lease = repeated(store, beside, 1, at);
    assert!(store.dispatched(beside, lease, Dispatch::default(), at));
}

#[test]
fn a_page_promotes_a_repeat_at_the_bound_without_evicting_another_gateway() {
    let (bed, _told, _) = later_bed();
    let (store, t0) = (&bed.store, bed.script.taken);
    let [gw_a, gw_b, gw_dl] = [1, 2, 3].map(GatewayId);
    let first_dl = issued(store, gw_dl, 1, t0);
    for request in 2..=REMEMBERED as u64 - 3 {
        issued(store, gw_dl, request, t0);
    }
    let at = t0 + DISPATCH_TTL;
    assert_eq!(store.expire(at).len(), REMEMBERED - 3);
    let a1 = repeated(store, gw_a, 10_001, at);
    let a2 = repeated(store, gw_a, 10_002, at);
    let b1 = issued(store, gw_b, 20_001, at);
    let b1_sides = store.sides(gw_b, b1).expect("on file");
    assert!(store.asked_again(gw_b, 20_001, at));
    assert_eq!(store.remember(b1_sides, [false; 2], at), Listed::Laid);
    for (gw, id) in [(gw_a, a1), (gw_a, a2), (gw_b, b1), (gw_dl, first_dl)] {
        assert!(store.dispatched(gw, id, Dispatch::default(), at));
    }
}

#[test]
fn a_page_replay_of_a_repeat_dates_send_credit_at_restoration() {
    let store = Arc::new(MemoryStore::new());
    MemoryStore::set_term(&store, 1);
    let objects = holder(&store);
    let primary = ready(&store, &objects, "a", "m", Role::Single, WireModes::HTTP);
    let fallback = ready(&store, &objects, "b", "m", Role::Single, WireModes::HTTP);
    let mut doc = PolicySpec::preset("least_load").expect("preset");
    doc.generation = 1;
    doc.profiles
        .get_mut("least_load")
        .expect("profile")
        .sent_ttl_ms = Some(3_000);
    let digest = doc.digest().expect("digest");
    let spec =
        AppliedSpec::validate_digested(&doc, digest, &StageRegistry::builtin(), &[]).expect("spec");
    store.apply(spec).expect("apply");
    let credit = store.deciding(|world| Arc::clone(&world.spec().engine().sent_credits[0]));
    let t0 = Instant::now();
    let t0_us = store.with_snapshot(|world| world.micros(t0));
    let mut record = gateways::tests::lease(GATEWAY, 1, t0);
    record.term = 1;
    record.target = primary;
    let mut targets = Targets::new();
    targets.push(Target {
        id: primary,
        ..Target::default()
    });
    targets.push(Target {
        id: fallback,
        ..Target::default()
    });
    record.picked = PickRecord::of(&targets);
    record.lease.generation = 1;
    record.lease.issued_micros = t0_us;
    record.dispatch_deadline = t0 + DISPATCH_TTL;
    let id = store.issue_decided(record, |_| {}).expect("lease").id;
    assert!(store.asked_again(GATEWAY, 1, t0));

    let t4 = t0 + Duration::from_secs(4);
    let t4_us = store.with_snapshot(|world| world.micros(t4));
    let row = proto::LeaseAssertion {
        lease: Some(proto::Lease {
            id: id.0,
            kind: proto::LeaseKind::Credit.into(),
            side: proto::Side::Single.into(),
            term: 1,
            origin: proto::LeaseOrigin::Controller.into(),
            ..proto::Lease::default()
        }),
        request_id: 1_u64.to_le_bytes().to_vec(),
        worker_id: fallback.0,
        dispatched: true,
        ..proto::LeaseAssertion::default()
    };
    let mut hello = pages::counted(1, 0);
    hello.page(&pages::page(vec![row], true)).expect("reads");
    let hand = lifecycle::tests::open(&store, GATEWAY);
    for step in hello.steps() {
        hello_pages::restore(&store, &hand, |_, _| true, step, t4);
    }
    store.hand_back(hand);
    let restored = store.get(GATEWAY, id).expect("restored");
    assert_eq!(restored.state, LeaseState::Dispatched { at: t4 });
    assert_eq!(restored.lease.target_index, 1, "original pick preserved");
    assert_eq!(restored.lease.issued_micros, t0_us, "issue date preserved");
    let candidate = Candidate {
        id: fallback,
        ..Candidate::default()
    };
    let read_at = |us| {
        let facts = RequestFacts {
            now_micros: us,
            ..RequestFacts::default()
        };
        credit.read(&facts, &candidate).requests
    };
    assert_eq!(read_at(t4_us), 1, "fresh credit at restoration");
    assert_eq!(read_at(t4_us + 2_999_000), 1, "inside sent_ttl_ms");
    assert_eq!(read_at(t4_us + 3_001_000), 0, "expired past sent_ttl_ms");

    let fallback2 = ready(&store, &objects, "c", "m", Role::Single, WireModes::HTTP);
    let mut rec2 = gateways::tests::lease(GATEWAY, 2, t0);
    rec2.term = 1;
    rec2.target = primary;
    let mut targets2 = Targets::new();
    targets2.push(Target {
        id: primary,
        ..Target::default()
    });
    targets2.push(Target {
        id: fallback2,
        ..Target::default()
    });
    rec2.picked = PickRecord::of(&targets2);
    rec2.lease.generation = 1;
    rec2.lease.issued_micros = t0_us;
    rec2.dispatch_deadline = t0 + DISPATCH_TTL;
    let id2 = store.issue_decided(rec2, |_| {}).expect("lease").id;
    assert!(store.asked_again(GATEWAY, 2, t0));
    let row2 = |dispatched| proto::LeaseAssertion {
        lease: Some(proto::Lease {
            id: id2.0,
            kind: proto::LeaseKind::Credit.into(),
            side: proto::Side::Single.into(),
            term: 1,
            origin: proto::LeaseOrigin::Controller.into(),
            ..proto::Lease::default()
        }),
        request_id: 2_u64.to_le_bytes().to_vec(),
        worker_id: fallback2.0,
        dispatched,
        ..proto::LeaseAssertion::default()
    };
    let hand = lifecycle::tests::open(&store, GATEWAY);
    let mut waiting = pages::counted(1, 0);
    waiting
        .page(&pages::page(vec![row2(false)], true))
        .expect("reads");
    let promoted: u32 = waiting
        .steps()
        .map(|step| hello_pages::restore(&store, &hand, |_, _| true, step, t0))
        .sum();
    assert_eq!(promoted, 1, "waiting Hello promotes repeat to order");
    let mut sent_hello = pages::counted(1, 0);
    sent_hello
        .page(&pages::page(vec![row2(true)], true))
        .expect("reads");
    let replayed: u32 = sent_hello
        .steps()
        .map(|step| hello_pages::restore(&store, &hand, |_, _| true, step, t4))
        .sum();
    assert_eq!(replayed, 1);
    let restored2 = store.get(GATEWAY, id2).expect("restored");
    assert_eq!(restored2.state, LeaseState::Dispatched { at: t4 });
    assert_eq!(restored2.lease.target_index, 1);
    assert_eq!(restored2.lease.issued_micros, t0_us);
    let read_on = |worker, us| {
        let facts = RequestFacts {
            now_micros: us,
            ..RequestFacts::default()
        };
        credit
            .read(
                &facts,
                &Candidate {
                    id: worker,
                    ..Candidate::default()
                },
            )
            .requests
    };
    assert_eq!(read_on(fallback2, t4_us), 1, "order-promoted replay credit");
    assert_eq!(read_on(fallback2, t4_us + 2_999_000), 1);
    assert_eq!(read_on(fallback2, t4_us + 3_001_000), 0);

    let prefill = ready(&store, &objects, "p", "m", Role::Prefill, WireModes::HTTP);
    let decode = ready(&store, &objects, "d", "m", Role::Decode, WireModes::HTTP);
    let mut pair_targets = Targets::new();
    pair_targets.push(Target {
        id: prefill,
        pair: Some(Pair {
            decode_id: decode,
            ..Pair::default()
        }),
        ..Target::default()
    });
    let mut prefill_rec = gateways::tests::lease(GATEWAY, 3, t0);
    prefill_rec.term = 1;
    prefill_rec.target = prefill;
    prefill_rec.picked = PickRecord::of(&pair_targets);
    prefill_rec.lease.generation = 1;
    prefill_rec.lease.issued_micros = t0_us;
    prefill_rec.dispatch_deadline = t0 + DISPATCH_TTL;
    let decode_side = DecodeSide {
        target: decode,
        picked: PickRecord::of_decodes(&pair_targets),
        session: Session::NONE,
        session_verdict: SessionVerdict::None,
        state: LeaseState::ISSUED,
        tokens: 0,
        target_index: 0,
        untold: false,
    };
    let pair_id = store
        .issue_decided_pair(prefill_rec, decode_side, (false, 0, 0, false), |_| {})
        .expect("pair")
        .id;
    assert!(store.asked_again(GATEWAY, 3, t0));
    assert!(store.dispatched(GATEWAY, pair_id, sent(Side::Decode), t0));
    let pair_rows = vec![
        proto::LeaseAssertion {
            lease: Some(proto::Lease {
                id: pair_id.0,
                kind: proto::LeaseKind::Credit.into(),
                side: proto::Side::Prefill.into(),
                term: 1,
                origin: proto::LeaseOrigin::Controller.into(),
                ..proto::Lease::default()
            }),
            request_id: 3_u64.to_le_bytes().to_vec(),
            worker_id: prefill.0,
            dispatched: true,
            ..proto::LeaseAssertion::default()
        },
        proto::LeaseAssertion {
            lease: Some(proto::Lease {
                id: pair_id.0,
                kind: proto::LeaseKind::Credit.into(),
                side: proto::Side::Decode.into(),
                term: 1,
                origin: proto::LeaseOrigin::Controller.into(),
                ..proto::Lease::default()
            }),
            request_id: 3_u64.to_le_bytes().to_vec(),
            worker_id: decode.0,
            dispatched: true,
            ..proto::LeaseAssertion::default()
        },
    ];
    let mut pair_hello = pages::counted(2, 0);
    pair_hello
        .page(&pages::page(pair_rows, true))
        .expect("reads");
    let pair_restored: u32 = pair_hello
        .steps()
        .map(|step| hello_pages::restore(&store, &hand, |_, _| true, step, t4))
        .sum();
    store.hand_back(hand);
    assert_eq!(pair_restored, 2);
    assert_eq!(read_on(prefill, t4_us), 1, "on-file pair replay credit");
    assert_eq!(read_on(prefill, t4_us + 2_999_000), 1);
    assert_eq!(read_on(prefill, t4_us + 3_001_000), 0);

    let make_pair = |req: u64, decode_state: LeaseState| {
        let mut r = gateways::tests::lease(GATEWAY, req, t0);
        r.term = 1;
        r.target = prefill;
        r.picked = PickRecord::of(&pair_targets);
        r.lease.generation = 1;
        r.lease.issued_micros = t0_us;
        r.dispatch_deadline = t0 + DISPATCH_TTL;
        let d = DecodeSide {
            target: decode,
            picked: PickRecord::of_decodes(&pair_targets),
            session: Session::NONE,
            session_verdict: SessionVerdict::None,
            state: decode_state,
            tokens: 0,
            target_index: 0,
            untold: false,
        };
        store
            .issue_decided_pair(r, d, (false, 0, 0, false), |_| {})
            .expect("pair")
            .id
    };
    let page_at = |id: LeaseId, prefill_state: LeaseState, decode_state: LeaseState, us: u64| {
        let mut sides = store.sides(GATEWAY, id).expect("on file");
        sides.record.state = prefill_state;
        sides.record.lease.issued_micros = us;
        sides.decode.as_mut().expect("pair").state = decode_state;
        sides
    };
    let t6 = t0 + DISPATCH_TTL + Duration::from_secs(1);
    let t6_us = store.with_snapshot(|world| world.micros(t6));
    let elapsed_us = u32::try_from(t6_us - t0_us).expect("u32");

    let dl_chosen_dec = make_pair(4, LeaseState::Chosen);
    let p4 = page_at(
        dl_chosen_dec,
        LeaseState::Completed,
        LeaseState::ISSUED,
        t6_us,
    );
    let dl_chosen_pre = make_pair(5, LeaseState::Chosen);
    let p5 = page_at(dl_chosen_pre, LeaseState::ISSUED, LeaseState::Chosen, t6_us);
    let dl_issued_dec = make_pair(6, LeaseState::ISSUED);
    let p6 = page_at(
        dl_issued_dec,
        LeaseState::Completed,
        LeaseState::ISSUED,
        t6_us,
    );
    assert_eq!(store.expire(t6).len(), 3);
    assert_eq!(
        store.remember(p4, [false, true], t6),
        Listed::Sent([None, Some(0)], [elapsed_us, 0]),
        "deadline-ended Chosen decode keeps original issue time"
    );
    assert_eq!(
        store.remember(p5, [true, false], t6),
        Listed::Sent([Some(0), None], [elapsed_us, 0]),
        "deadline-ended prefill beside Chosen decode dates at restoration"
    );
    assert_eq!(
        store.remember(p6, [false, true], t6),
        Listed::Sent([None, Some(0)], [elapsed_us; 2]),
        "deadline-ended Issued decode dates at restoration"
    );

    let dl_chosen_both = make_pair(10, LeaseState::Chosen);
    let p10 = page_at(
        dl_chosen_both,
        LeaseState::ISSUED,
        LeaseState::ISSUED,
        t6_us,
    );
    assert_eq!(store.expire(t6).len(), 1);
    assert_eq!(
        store.remember(p10, [true, true], t6),
        Listed::Sent([Some(0), Some(0)], [elapsed_us, 0]),
        "off-file [true, true] on Chosen pair dates prefill at restoration and Chosen decode at issue"
    );

    let rep_chosen = make_pair(7, LeaseState::Chosen);
    let p7 = page_at(rep_chosen, LeaseState::Completed, LeaseState::ISSUED, t6_us);
    assert!(store.asked_again(GATEWAY, 7, t0));
    assert_eq!(
        store.remember(p7, [false, true], t6),
        Listed::Sent([None, Some(0)], [elapsed_us, 0]),
        "repeat-ended Chosen decode matches deadline-ended Chosen decode"
    );

    let promoted_chosen = make_pair(8, LeaseState::Chosen);
    let p8_wait = page_at(
        promoted_chosen,
        LeaseState::ISSUED,
        LeaseState::Chosen,
        t0_us,
    );
    let p8_sent = page_at(
        promoted_chosen,
        LeaseState::ISSUED,
        LeaseState::ISSUED,
        t6_us,
    );
    assert!(store.asked_again(GATEWAY, 8, t0));
    assert_eq!(store.remember(p8_wait, [false; 2], t0), Listed::Laid);
    assert_eq!(
        store.remember(p8_sent, [true, true], t6),
        Listed::Sent([Some(0), Some(0)], [elapsed_us, 0]),
        "waiting-Hello-promoted decode_later pair keeps per-side [elapsed, 0] independent of again"
    );

    let on_file_chosen = make_pair(9, LeaseState::Chosen);
    let p9 = page_at(
        on_file_chosen,
        LeaseState::ISSUED,
        LeaseState::ISSUED,
        t6_us,
    );
    assert!(store.dispatched(GATEWAY, on_file_chosen, sent(Side::Prefill), t0));
    assert_eq!(
        store.remember(p9, [true, true], t6),
        Listed::Sent([None, Some(0)], [elapsed_us, 0]),
        "on-file Chosen decode matches off-file Chosen decode"
    );

    let p2 = ready(&store, &objects, "p2", "m", Role::Prefill, WireModes::HTTP);
    let d2 = ready(&store, &objects, "d2", "m", Role::Decode, WireModes::HTTP);
    let mut pair2_targets = Targets::new();
    pair2_targets.push(Target {
        id: p2,
        pair: Some(Pair {
            decode_id: d2,
            ..Pair::default()
        }),
        ..Target::default()
    });
    let mut rec11 = gateways::tests::lease(GATEWAY, 11, t0);
    rec11.term = 1;
    rec11.target = p2;
    rec11.picked = PickRecord::of(&pair2_targets);
    rec11.lease.generation = 1;
    rec11.lease.issued_micros = t0_us;
    rec11.dispatch_deadline = t0 + DISPATCH_TTL;
    let dec11 = DecodeSide {
        target: d2,
        picked: PickRecord::of_decodes(&pair2_targets),
        session: Session::NONE,
        session_verdict: SessionVerdict::None,
        state: LeaseState::Chosen,
        tokens: 0,
        target_index: 0,
        untold: false,
    };
    let id11 = store
        .issue_decided_pair(rec11, dec11, (false, 0, 0, false), |_| {})
        .expect("pair")
        .id;
    assert!(store.asked_again(GATEWAY, 11, t0));
    let both_rows = vec![
        proto::LeaseAssertion {
            lease: Some(proto::Lease {
                id: id11.0,
                kind: proto::LeaseKind::Credit.into(),
                side: proto::Side::Prefill.into(),
                term: 1,
                origin: proto::LeaseOrigin::Controller.into(),
                ..proto::Lease::default()
            }),
            request_id: 11_u64.to_le_bytes().to_vec(),
            worker_id: p2.0,
            dispatched: true,
            ..proto::LeaseAssertion::default()
        },
        proto::LeaseAssertion {
            lease: Some(proto::Lease {
                id: id11.0,
                kind: proto::LeaseKind::Credit.into(),
                side: proto::Side::Decode.into(),
                term: 1,
                origin: proto::LeaseOrigin::Controller.into(),
                ..proto::Lease::default()
            }),
            request_id: 11_u64.to_le_bytes().to_vec(),
            worker_id: d2.0,
            dispatched: true,
            ..proto::LeaseAssertion::default()
        },
    ];
    let mut wait11 = pages::counted(2, 0);
    let mut wait_rows = both_rows.clone();
    wait_rows[0].dispatched = false;
    wait_rows[1].dispatched = false;
    wait_rows[1].chosen = true;
    wait11.page(&pages::page(wait_rows, true)).expect("reads");
    let hand = lifecycle::tests::open(&store, GATEWAY);
    let promoted11: u32 = wait11
        .steps()
        .map(|step| hello_pages::restore(&store, &hand, |_, _| true, step, t0))
        .sum();
    assert_eq!(promoted11, 2);
    let mut both_hello = pages::counted(2, 0);
    both_hello
        .page(&pages::page(both_rows, true))
        .expect("reads");
    let restored11: u32 = both_hello
        .steps()
        .map(|step| hello_pages::restore(&store, &hand, |_, _| true, step, t4))
        .sum();
    store.hand_back(hand);
    assert_eq!(restored11, 2);
    assert_eq!(
        read_on(p2, t4_us),
        1,
        "prefill gets fresh restoration credit on [true, true] Chosen pair"
    );
    assert_eq!(read_on(p2, t4_us + 2_999_000), 1);
    assert_eq!(read_on(p2, t4_us + 3_001_000), 0);
    assert_eq!(
        read_on(d2, t4_us),
        0,
        "Chosen decode stays dated at t0 past sent_ttl_ms"
    );
}

#[tokio::test]
async fn a_repeat_ends_the_newer_lease_and_not_the_one_sent_in_part() {
    let (mut bed, _told, _) = later_bed();
    let at = bed.script.taken;
    let lease = |answer: &proto::DecideAnswer| LeaseId(pair_of(answer).1[0].0);
    let first = lease(&bed.ask(pair_frame(1, false)).await);
    let second = lease(&bed.ask(again(pair_frame(1, false))).await);
    say(&bed.store, first, Side::Prefill, at);
    settled(|| bed.store.working() == 0).await;
    let third = lease(&bed.ask(again(pair_frame(1, false))).await);
    let _ = bed.ask(again(pair_frame(1, false))).await;
    // The third was queued behind the first, which its dispatch filed again.
    let newer = [second, third].map(|lease| bed.store.sides(GATEWAY, lease));
    assert_eq!(newer, [None; 2], "each repeat ended the one before it");
    let pair = bed.store.sides(GATEWAY, first).expect("on file again");
    let states = [pair.record.state, pair.decode.expect("a pair").state];
    assert_eq!(states, [LeaseState::Dispatched { at }, LeaseState::ISSUED]);
}

/// The file is one place short of full with leases their deadline ended, and one more ends so.
#[tokio::test]
async fn a_lease_filed_again_behind_a_repeat_takes_no_place_from_a_deadlines() {
    let (mut bed, _told, _) = later_bed();
    let at = bed.script.taken;
    let (_, sides) = pair_of(&bed.ask(pair_frame(1, false)).await);
    let pair = LeaseId(sides[0].0);
    let (_, sides) = pair_of(&bed.ask(again(pair_frame(1, false))).await);
    let hand = Hand::new(GATEWAY);
    let end = |side| Said::Released(side, ReleaseReason::ClientGone);
    bed.store.hand(&hand, LeaseId(sides[0].0), end(None));
    say(&bed.store, pair, Side::Prefill, at);
    bed.store.hand(&hand, pair, end(Some(Side::Prefill)));
    bed.store.hand_back(hand);
    settled(|| bed.store.working() == 0).await;

    let store = &bed.store;
    let first = issued(store, GATEWAY, 1, at);
    for request in 2..REMEMBERED as u64 {
        issued(store, GATEWAY, request, at);
    }
    let after = |spans: u32| at + spans * DISPATCH_TTL;
    assert_eq!(store.expire(after(1)).len(), REMEMBERED - 1);
    let ended = store.expire(after(2));
    assert_eq!(ended.len(), 1, "the decode had a deadline of its own");
    issued(store, GATEWAY, 1, after(2));
    assert_eq!(store.expire(after(3)).len(), 1);
    assert!(store.dispatched(GATEWAY, first, Dispatch::default(), after(3)));
}

#[test]
fn a_page_that_lists_a_lease_a_repeat_ended_gives_it_a_place_among_the_deadlines() {
    let (bed, _told, _) = later_bed();
    let (store, issued_at) = (&bed.store, bed.script.taken);
    let _oldest = issued(store, GATEWAY, 1, issued_at);
    let at = issued_at + DISPATCH_TTL;
    assert_eq!(store.expire(at).len(), 1);
    let lease = issued(store, GATEWAY, 2, at);
    let listed = store.sides(GATEWAY, lease).expect("on file");
    assert!(store.asked_again(GATEWAY, 2, at));
    assert_eq!(store.remember(listed, [false; 2], at), Listed::Laid);
    for request in 3..=REMEMBERED as u64 + 1 {
        issued(store, GATEWAY, request, at);
    }
    let later = at + DISPATCH_TTL;
    assert_eq!(store.expire(later).len(), REMEMBERED - 1);
    assert!(store.dispatched(GATEWAY, lease, Dispatch::default(), later));

    let (bed, _told, _) = later_bed();
    let (store, t0) = (&bed.store, bed.script.taken);
    let listed_at = t0 + Duration::from_secs(10);
    let [kept, expired] = [10, 11].map(|request| {
        let id = issued(store, GATEWAY, request, t0);
        let sides = store.sides(GATEWAY, id).expect("on file");
        assert!(store.asked_again(GATEWAY, request, t0));
        assert_eq!(store.remember(sides, [false; 2], listed_at), Listed::Laid);
        id
    });
    let past_original = t0 + REMEMBERED_FOR + Duration::from_secs(5);
    assert_eq!(store.expire(past_original).len(), 0);
    assert!(
        store.dispatched(GATEWAY, kept, Dispatch::default(), past_original),
        "re-aged repeat survives past original expiry"
    );
    assert!(!store.dispatched(
        GATEWAY,
        expired,
        Dispatch::default(),
        listed_at + REMEMBERED_FOR
    ));
}

/// A pair that its repeat ended and whose `side` was sent late, as its gateway's page lists it.
async fn sent_in_part(bed: &mut Bed, id: u8, later: bool, side: Side) -> (LeaseId, Sides, Instant) {
    let at = bed.script.taken;
    let (_, sides) = pair_of(&bed.ask(pair_frame(id, later)).await);
    let pair = LeaseId(sides[0].0);
    let _ = bed.ask(again(pair_frame(id, later))).await;
    say(&bed.store, pair, side, at);
    settled(|| bed.store.working() == 0).await;
    let mut listed = bed.store.sides(GATEWAY, pair).expect("on file again");
    listed.record.state = LeaseState::ISSUED;
    listed.decode.as_mut().expect("a pair").state = LeaseState::ISSUED;
    (pair, listed, at)
}

fn states(store: &MemoryStore, pair: LeaseId) -> [LeaseState; 2] {
    let found = store.sides(GATEWAY, pair).expect("on file");
    [found.record.state, found.decode.expect("a pair").state]
}

#[tokio::test]
async fn a_page_that_lists_a_pair_sent_in_part_behind_a_repeat_has_its_other_side_wait_again() {
    let (mut bed, told, _) = later_bed();
    let (pair, listed, at) = sent_in_part(&mut bed, 1, false, Side::Decode).await;
    let store = &bed.store;
    let later = at + DISPATCH_TTL;
    assert_eq!(store.expire(later).len(), 2, "its prefill and the repeat's");
    assert_eq!(store.remember(listed, [false, true], later), Listed::OnFile);
    let flies = LeaseState::Dispatched { at };
    assert!(!states(store, pair)[0].is_live() && states(store, pair)[1] == flies);
    say(store, pair, Side::Prefill, later);
    let took = LeaseState::Dispatched { at: later };
    assert_eq!(states(store, pair), [took, flies]);

    let hand = Hand::new(GATEWAY);
    let gone = |side| Said::Released(side, ReleaseReason::ClientGone);
    store.hand(&hand, pair, gone(None));
    store.hand_back(hand);
    {
        let told = told.lock();
        let ends = told.iter().filter(|(.., end)| end.is_some()).count();
        assert_eq!(told.len(), 2 * ends, "a stage heard an end of each issue");
    }

    // Both sent ([true, true]) after due_ended: takes up the ended side in place.
    let (mut bed, _, _) = later_bed();
    let (pair, listed, at) = sent_in_part(&mut bed, 2, false, Side::Decode).await;
    let store = &bed.store;
    let past = at + DISPATCH_TTL + REMEMBERED_FOR;
    assert_eq!(store.expire(at + DISPATCH_TTL).len(), 2);
    assert_eq!(
        store.remember(listed, [true; 2], past),
        Listed::Sent([Some(0), None], [0; 2])
    );
    say(store, pair, Side::Prefill, past);
    assert!(states(store, pair)
        .iter()
        .all(|s| matches!(s, LeaseState::Dispatched { .. })));

    // Chosen decode stays on file, its call works, and a repeat after the page ends it.
    let (mut bed, _, _) = later_bed();
    let (pair, mut listed, at) = sent_in_part(&mut bed, 3, true, Side::Prefill).await;
    listed.decode.as_mut().expect("a pair").state = LeaseState::Chosen;
    assert_eq!(
        bed.store.remember(listed, [true, false], at),
        Listed::OnFile
    );
    let _ = bed.ask(call(9, pair.0)).await;
    assert!(states(&bed.store, pair)[1].is_issued(), "its call finds it");
    // First repeat ends sent_in_part's waiting repeat lease; the second reaches pair.
    let _ = bed.ask(again(pair_frame(3, true))).await;
    let _ = bed.ask(again(pair_frame(3, true))).await;
    assert!(
        !states(&bed.store, pair)[1].is_live(),
        "page ended repeat mark"
    );

    // Releasing a relisted due_ended pair clears its held entry.
    let (mut bed, _, _) = later_bed();
    let (pair, listed, at) = sent_in_part(&mut bed, 4, false, Side::Decode).await;
    let store = &bed.store;
    let later = at + DISPATCH_TTL;
    assert_eq!(store.expire(later).len(), 2);
    assert_eq!(store.remember(listed, [false, true], later), Listed::OnFile);
    assert!(store.released(GATEWAY, pair, None, ReleaseReason::ClientGone));
    assert_eq!(store.remember(listed, [false; 2], later), Listed::Laid);
    assert!(store.dispatched(GATEWAY, pair, sent(Side::Prefill), later));

    // Hello([true, true]) past 120 s (DueEnded::Held) leaves no orphan on Released(None)
    // or when the live side ends first.
    let (mut bed, _, _) = later_bed();
    let (pair, listed, at) = sent_in_part(&mut bed, 5, false, Side::Decode).await;
    let store = &bed.store;
    let later = at + DISPATCH_TTL;
    let past = later + REMEMBERED_FOR + Duration::from_secs(10);
    assert_eq!(store.expire(later).len(), 2);
    assert_eq!(store.expire(past).len(), 0);
    assert_eq!(
        store.remember(listed, [true; 2], past),
        Listed::Sent([Some(0), None], [0; 2])
    );
    assert!(store.released(GATEWAY, pair, None, ReleaseReason::ClientGone));
    assert_eq!(store.remember(listed, [false; 2], past), Listed::Laid);
    assert!(store.dispatched(GATEWAY, pair, sent(Side::Prefill), past));

    let (mut bed, _, _) = later_bed();
    let (pair, listed, at) = sent_in_part(&mut bed, 6, false, Side::Decode).await;
    let store = &bed.store;
    let later = at + DISPATCH_TTL;
    let past = later + REMEMBERED_FOR + Duration::from_secs(10);
    assert_eq!(store.expire(later).len(), 2);
    assert_eq!(store.expire(past).len(), 0);
    assert_eq!(
        store.remember(listed, [true; 2], past),
        Listed::Sent([Some(0), None], [0; 2])
    );
    assert!(store.released(GATEWAY, pair, Some(Side::Decode), ReleaseReason::ClientGone));
    for request in 0..REMEMBERED as u64 {
        issued(store, GATEWAY, 700 + request, past);
    }
    let after = past + DISPATCH_TTL;
    assert_eq!(store.expire(after).len(), REMEMBERED);
    assert!(
        !store.dispatched(GATEWAY, pair, sent(Side::Prefill), after),
        "held entry entered order and was evicted, not leaked"
    );

    // A second side-end or drop_gateways on a zero-live Relisted pair clears records cleanly.
    for second in [Side::Prefill, Side::Decode] {
        let (mut bed, _, _) = later_bed();
        let (pair, listed, at) = sent_in_part(&mut bed, 7, false, Side::Decode).await;
        let store = &bed.store;
        let later = at + DISPATCH_TTL;
        assert_eq!(store.expire(later).len(), 2);
        assert_eq!(store.remember(listed, [false, true], later), Listed::OnFile);
        assert!(store.released(GATEWAY, pair, Some(Side::Decode), ReleaseReason::ClientGone));
        assert_eq!(store.live(GATEWAY), 0);
        assert!(store.released(GATEWAY, pair, Some(second), ReleaseReason::ClientGone));
        assert!(
            store.sides(GATEWAY, pair).is_none(),
            "no dead record left ({second:?})"
        );
        assert_eq!(store.expire(later + Duration::from_secs(1_000)).len(), 0);
    }
    let (mut bed, told, _) = later_bed();
    let (pair, listed, at) = sent_in_part(&mut bed, 8, false, Side::Decode).await;
    let store = &bed.store;
    let later = at + DISPATCH_TTL;
    assert_eq!(store.expire(later).len(), 2);
    assert_eq!(store.remember(listed, [false, true], later), Listed::OnFile);
    assert!(store.released(GATEWAY, pair, Some(Side::Decode), ReleaseReason::ClientGone));
    assert_eq!(store.live(GATEWAY), 0);
    let heard = told.lock().len();
    assert_eq!(
        store.drop_gateways(&[GATEWAY]),
        [0],
        "zero-live relisted not counted"
    );
    assert!(
        store.sides(GATEWAY, pair).is_none(),
        "removed on drop_gateways"
    );
    assert_eq!(told.lock().len(), heard, "no duplicate stage release");
}

#[tokio::test]
async fn a_page_keeps_a_decode_calls_slot_for_take_back_and_its_own_deadline() {
    let (mut bed, _told, _) = later_bed();
    let (pair, listed, at) = sent_in_part(&mut bed, 1, true, Side::Prefill).await;
    let _ = bed.ask(call(2, pair.0)).await;
    assert!(states(&bed.store, pair)[1].is_issued(), "decode called");
    let page = at + Duration::from_secs(2);
    assert_eq!(
        bed.store.remember(listed, [true, false], page),
        Listed::OnFile
    );
    assert_eq!(
        busy(&bed.ask(call(8, pair.0)).await),
        Reason::DecodeStands,
        "filed_chosen kept for unmarked call"
    );
    let answer = bed.ask(again(call(3, pair.0))).await;
    assert_eq!(sides_of(&answer), [(pair.0, proto::Side::Decode, 0)]);
    assert!(states(&bed.store, pair)[1].is_issued());

    // Without a second call, its 5 s deadline expires while prefill flies (filed_chosen kept).
    let (mut bed, _told, _) = later_bed();
    let (pair, listed, at) = sent_in_part(&mut bed, 4, true, Side::Prefill).await;
    let _ = bed.ask(call(5, pair.0)).await;
    settled(|| bed.store.working() == 0).await;
    let page = at + Duration::from_secs(2);
    assert_eq!(
        bed.store.remember(listed, [true, false], page),
        Listed::OnFile
    );
    assert_eq!(
        bed.store.expire(page + DISPATCH_TTL).len(),
        2,
        "decode and repeat expire"
    );
    assert!(!states(&bed.store, pair)[1].is_live(), "filed_chosen kept");

    // A decode_later pair whose decode expired before the page takes it up in place too.
    let (mut bed, _told, _) = later_bed();
    let (pair, _, _) = sent_in_part(&mut bed, 6, true, Side::Prefill).await;
    let _ = bed.ask(call(7, pair.0)).await;
    settled(|| bed.store.working() == 0).await;
    let mut listed = bed.store.sides(GATEWAY, pair).expect("on file");
    listed.record.state = LeaseState::ISSUED;
    let later = listed.record.dispatch_deadline;
    assert_eq!(bed.store.expire(later).len(), 2);
    assert_eq!(
        bed.store.remember(listed, [true, true], later),
        Listed::Sent([None, Some(0)], [0; 2])
    );
    say(&bed.store, pair, Side::Decode, later);
    assert!(states(&bed.store, pair)
        .iter()
        .all(|s| matches!(s, LeaseState::Dispatched { .. })));
}

#[tokio::test]
async fn a_page_keeps_a_fallback_targets_pick_intact() {
    let (mut bed, told, _) = later_bed();
    let at = bed.script.taken;
    let (_, sides) = pair_of(&bed.ask(pair_frame(1, false)).await);
    let pair = LeaseId(sides[0].0);
    let _ = bed.ask(again(pair_frame(1, false))).await;
    let fallback = Dispatch {
        target_index: 1,
        side: Side::Decode,
        ..Dispatch::default()
    };
    let hand = Hand::new(GATEWAY);
    bed.store.hand(&hand, pair, Said::Dispatched(fallback, at));
    bed.store.hand_back(hand);
    settled(|| bed.store.working() == 0).await;
    let mut listed = bed.store.sides(GATEWAY, pair).expect("on file");
    listed.record.state = LeaseState::ISSUED;
    listed.decode.as_mut().expect("a pair").state = LeaseState::ISSUED;
    let heard = told.lock().len();
    assert_eq!(
        bed.store.remember(listed, [false, true], at),
        Listed::OnFile
    );
    assert_eq!(told.lock().len(), heard, "no extra issue or release");
    say(&bed.store, pair, Side::Prefill, at);
    assert!(states(&bed.store, pair)
        .iter()
        .all(|s| matches!(s, LeaseState::Dispatched { .. })));

    // Single dispatched to fallback target_index = 1 stays on file across Hello([false, false]).
    let (mut bed, _, _) = later_bed();
    ready(
        &bed.store,
        &bed.reads.objects,
        "s2",
        MODEL,
        Role::Single,
        WireModes::NONE,
    );
    let at = bed.script.taken;
    let single = LeaseId(lease_of(&bed.ask(frame(2, 77)).await).id);
    let _ = bed.ask(again(frame(2, 77))).await;
    let fallback = Dispatch {
        target_index: 1,
        side: Side::Single,
        ..Dispatch::default()
    };
    let hand = Hand::new(GATEWAY);
    bed.store
        .hand(&hand, single, Said::Dispatched(fallback, at));
    bed.store.hand_back(hand);
    settled(|| bed.store.working() == 0).await;
    let mut listed = bed.store.sides(GATEWAY, single).expect("on file");
    listed.record.state = LeaseState::ISSUED;
    assert_eq!(bed.store.remember(listed, [false; 2], at), Listed::OnFile);
    assert!(matches!(
        bed.store
            .sides(GATEWAY, single)
            .expect("still live")
            .record
            .state,
        LeaseState::Dispatched { .. }
    ));
}

#[tokio::test]
async fn a_page_gives_a_side_that_waits_behind_a_repeat_its_whole_wait_again() {
    let (mut bed, _told, _) = later_bed();
    let (pair, listed, at) = sent_in_part(&mut bed, 1, false, Side::Decode).await;
    let store = &bed.store;
    let page = at + DISPATCH_TTL - Duration::from_secs(1);
    assert_eq!(store.remember(listed, [false, true], page), Listed::OnFile);
    assert_eq!(
        store.expire(at + DISPATCH_TTL).len(),
        1,
        "only the repeat's"
    );
    assert!(
        states(store, pair)[0].is_issued(),
        "prefill keeps its whole wait"
    );

    // At the same instant, a relisted lease's earlier queue entry leaves so later issues expire ahead.
    let (mut bed, _told, _) = later_bed();
    let (pair, listed, at) = sent_in_part(&mut bed, 1, false, Side::Decode).await;
    let store = &bed.store;
    let middle = issued(store, GATEWAY, 2, at);
    assert_eq!(store.remember(listed, [false, true], at), Listed::OnFile);
    for request in 3..=REMEMBERED as u64 + 1 {
        issued(store, GATEWAY, request, at);
    }
    let end = at + DISPATCH_TTL;
    assert_eq!(store.expire(end).len(), REMEMBERED + 2);
    assert!(!store.dispatched(GATEWAY, middle, Dispatch::default(), end));
    assert!(store.dispatched(GATEWAY, pair, sent(Side::Prefill), end));
    assert!(matches!(
        states(store, pair)[0],
        LeaseState::Dispatched { .. }
    ));
}

#[tokio::test]
async fn a_page_that_lists_the_decode_alone_behind_a_repeat_remembers_it_from_the_page_on() {
    let (mut bed, _told, _) = later_bed();
    let (pair, mut listed, at) = sent_in_part(&mut bed, 1, false, Side::Prefill).await;
    let store = &bed.store;
    let expired = ReleaseReason::Expired;
    assert!(store.released(GATEWAY, pair, Some(Side::Prefill), expired));
    listed.record.state = LeaseState::Released(expired);
    assert_eq!(store.remember(listed, [false; 2], at), Listed::Laid);
    assert!(store.sides(GATEWAY, pair).is_none(), "remembered from page");
    let last = at + REMEMBERED_FOR - Duration::from_secs(1);
    let dispatch = Dispatch {
        side: Side::Decode,
        ..Dispatch::default()
    };
    assert!(store.dispatched(GATEWAY, pair, dispatch, last));

    let (mut bed, _told, _) = later_bed();
    // A page omitting a due_ended prefill leaves it ended; a live decode ending keeps a relisted prefill.
    let (pair, mut listed, at) = sent_in_part(&mut bed, 2, false, Side::Decode).await;
    let store = &bed.store;
    let later = at + DISPATCH_TTL;
    let inside = later + Duration::from_secs(1);
    assert_eq!(store.expire(later).len(), 2);
    listed.record.state = LeaseState::Released(expired);
    assert_eq!(
        store.remember(listed, [false, true], inside),
        Listed::OnFile
    );
    assert!(store.dispatched(GATEWAY, pair, sent(Side::Prefill), inside));
    assert!(
        !states(store, pair)[0].is_live(),
        "omitted prefill stays ended inside 120 s"
    );

    // While the owning decider is at work, a decode-only Hello defers abandoning the decode
    // instead of running lifecycle callbacks concurrently with that decider.
    let (mut bed, told, _) = later_bed();
    let (pair, mut listed, at) = sent_in_part(&mut bed, 4, false, Side::Prefill).await;
    let store = &bed.store;
    assert!(store.released(GATEWAY, pair, Some(Side::Prefill), expired));
    listed.record.state = LeaseState::Released(expired);
    let heard = told.lock().len();
    let (hold_tx, hold_rx) = std_mpsc::sync_channel::<()>(0);
    let (drop_tx, drop_rx) = std_mpsc::sync_channel::<()>(0);
    let worker_store = Arc::clone(store);
    let holder = thread::spawn(move || {
        let _at_work = worker_store.at_work();
        hold_tx.send(()).expect("main waits");
        drop_rx.recv().expect("main releases");
    });
    hold_rx.recv().expect("worker holds at_work");
    assert_eq!(store.remember(listed, [false; 2], at), Listed::OnFile);
    assert_eq!(
        told.lock().len(),
        heard,
        "no concurrent callback while working"
    );
    drop_tx.send(()).expect("worker exits");
    holder.join().expect("worker joined");
    assert_eq!(
        store.expire(at).len(),
        1,
        "deferred decode expires at page time"
    );
    let dispatch = Dispatch {
        side: Side::Decode,
        ..Dispatch::default()
    };
    assert!(store.dispatched(
        GATEWAY,
        pair,
        dispatch,
        at + REMEMBERED_FOR - Duration::from_secs(1)
    ));

    // A Hello([true, true]) listing protects a waiting side from an intervening marked retry
    // until the reported dispatch lands, even when deadlines hold every remembered place.
    for first in [Side::Prefill, Side::Decode] {
        let (mut bed, _, _) = later_bed();
        let at = bed.script.taken;
        let (_, sides) = pair_of(&bed.ask(pair_frame(5, false)).await);
        let pair = LeaseId(sides[0].0);
        let (_, rep) = pair_of(&bed.ask(again(pair_frame(5, false))).await);
        let store = &bed.store;
        assert!(store.released(GATEWAY, LeaseId(rep[0].0), None, ReleaseReason::ClientGone));
        say(store, pair, first, at);
        settled(|| bed.store.working() == 0).await;
        let mut listed = store.sides(GATEWAY, pair).expect("on file");
        listed.record.state = LeaseState::ISSUED;
        listed.decode.as_mut().expect("a pair").state = LeaseState::ISSUED;
        let later = at + DISPATCH_TTL - Duration::from_secs(1);
        for request in 0..REMEMBERED as u64 {
            issued(store, GatewayId(2), 20_000 + request, at - DISPATCH_TTL);
        }
        assert_eq!(store.expire(at).len(), REMEMBERED);
        let want = if first == Side::Prefill {
            Listed::Sent([None, Some(0)], [0; 2])
        } else {
            Listed::Sent([Some(0), None], [0; 2])
        };
        assert_eq!(store.remember(listed, [true; 2], later), want);
        assert!(
            !store.asked_again(GATEWAY, listed.record.request, later),
            "reported side stays protected until dispatch lands"
        );
        let other = if first == Side::Prefill {
            Side::Decode
        } else {
            Side::Prefill
        };
        say(store, pair, other, later);
        assert!(states(store, pair)
            .iter()
            .all(|s| matches!(s, LeaseState::Dispatched { .. })));
    }

    let (mut bed, _told, _) = later_bed();
    let (pair, listed, at) = sent_in_part(&mut bed, 3, false, Side::Decode).await;
    let store = &bed.store;
    let later = at + DISPATCH_TTL;
    assert_eq!(store.expire(later).len(), 2);
    assert_eq!(store.remember(listed, [false, true], later), Listed::OnFile);
    let older = issued(store, GATEWAY, 499, at);
    assert_eq!(store.expire(later).len(), 1);
    assert!(store.released(GATEWAY, pair, Some(Side::Decode), ReleaseReason::ClientGone));
    assert!(
        store.sides(GATEWAY, pair).is_some(),
        "waits out its deadline"
    );
    for request in 0..REMEMBERED as u64 - 2 {
        issued(
            store,
            GATEWAY,
            500 + request,
            later - Duration::from_secs(2),
        );
    }
    let mid = later + Duration::from_secs(3);
    assert_eq!(store.expire(mid).len(), REMEMBERED - 2);
    assert!(
        store.dispatched(GATEWAY, older, Dispatch::default(), mid),
        "no order place taken before deadline"
    );
    assert_eq!(store.expire(later + DISPATCH_TTL).len(), 0);
    assert!(store.sides(GATEWAY, pair).is_none(), "left at its deadline");
    assert!(store.dispatched(GATEWAY, pair, sent(Side::Prefill), later + DISPATCH_TTL));
}

#[tokio::test]
async fn a_page_makes_no_place_for_a_side_that_waits_again() {
    let (mut bed, _told, _) = later_bed();
    let oldest = issued(&bed.store, GATEWAY, 7, bed.script.taken - DISPATCH_TTL);
    assert_eq!(bed.store.expire(bed.script.taken).len(), 1);
    let (pair, listed, at) = sent_in_part(&mut bed, 1, false, Side::Decode).await;
    let later = at + DISPATCH_TTL;
    assert_eq!(bed.store.expire(later).len(), 2);
    assert_eq!(
        bed.store.remember(listed, [false, true], later),
        Listed::OnFile
    );
    let store = &bed.store;
    for request in 0..REMEMBERED as u64 - 2 {
        issued(
            store,
            GATEWAY,
            100 + request,
            later - Duration::from_secs(2),
        );
    }
    let mid = later + Duration::from_secs(3);
    assert_eq!(store.expire(mid).len(), REMEMBERED - 2);
    assert!(
        store.dispatched(GATEWAY, oldest, Dispatch::default(), mid),
        "no place taken at page"
    );
    assert_eq!(store.expire(later + DISPATCH_TTL).len(), 0);
    for request in 0..REMEMBERED as u64 {
        issued(store, GatewayId(2), 10_000 + request, later + DISPATCH_TTL);
        assert!(store.asked_again(GatewayId(2), 10_000 + request, later + DISPATCH_TTL));
    }
    assert!(store.dispatched(GATEWAY, pair, sent(Side::Prefill), later + DISPATCH_TTL));
    assert!(matches!(
        states(store, pair)[0],
        LeaseState::Dispatched { .. }
    ));

    let (mut bed, _told, _) = later_bed();
    let oldest = issued(&bed.store, GATEWAY, 7, bed.script.taken - DISPATCH_TTL);
    assert_eq!(bed.store.expire(bed.script.taken).len(), 1);
    let (pair, listed, at) = sent_in_part(&mut bed, 1, false, Side::Decode).await;
    let later = at + DISPATCH_TTL;
    assert_eq!(bed.store.expire(later).len(), 2);
    assert_eq!(
        bed.store.remember(listed, [false, true], later),
        Listed::OnFile
    );
    let _ = bed.ask(again(pair_frame(1, false))).await;
    let store = &bed.store;
    for request in 0..REMEMBERED as u64 - 3 {
        issued(store, GATEWAY, 100 + request, later);
    }
    let end = later + DISPATCH_TTL;
    assert_eq!(store.expire(end).len(), REMEMBERED - 3);
    assert!(store.dispatched(GATEWAY, oldest, Dispatch::default(), end));
    assert!(store.dispatched(GATEWAY, pair, sent(Side::Prefill), end));
    assert!(
        !states(store, pair)[0].is_live(),
        "repeat pushed out at bound"
    );
}

#[tokio::test]
async fn a_decode_only_page_clears_an_omitted_prefill_a_repeat_ended_on_file() {
    let (mut bed, _, _) = later_bed();
    let at = bed.script.taken;
    let (_, sides) = pair_of(&bed.ask(pair_frame(1, false)).await);
    let pair = LeaseId(sides[0].0);
    say(&bed.store, pair, Side::Decode, at);
    settled(|| bed.store.working() == 0).await;
    let _ = bed.ask(again(pair_frame(1, false))).await;
    let store = &bed.store;
    let mut listed = store.sides(GATEWAY, pair).expect("on file");
    listed.record.state = LeaseState::Released(ReleaseReason::Expired);
    listed.decode.as_mut().expect("a pair").state = LeaseState::ISSUED;
    let inside = at + Duration::from_secs(1);
    assert_eq!(
        store.remember(listed, [false, true], inside),
        Listed::OnFile
    );
    assert!(store.dispatched(GATEWAY, pair, sent(Side::Prefill), inside));
    assert!(
        !states(store, pair)[0].is_live(),
        "omitted prefill stays ended even when held.again is false"
    );

    // Zero-live Relisted pair whose second Hello omits prefill leaves records without re-filing decode.
    let (mut bed, _, _) = later_bed();
    let (pair, mut listed, at) = sent_in_part(&mut bed, 2, false, Side::Decode).await;
    let store = &bed.store;
    let later = at + DISPATCH_TTL;
    assert_eq!(store.expire(later).len(), 2);
    assert_eq!(store.remember(listed, [false, true], later), Listed::OnFile);
    assert!(store.released(GATEWAY, pair, Some(Side::Decode), ReleaseReason::ClientGone));
    assert_eq!(store.live(GATEWAY), 0);
    assert!(
        store.sides(GATEWAY, pair).is_some(),
        "zero-live Relisted stays until deadline"
    );
    listed.record.state = LeaseState::Released(ReleaseReason::Expired);
    assert_eq!(
        store.remember(listed, [false, true], later),
        Listed::Refused
    );
    assert!(
        store.sides(GATEWAY, pair).is_none(),
        "zero-live record freed"
    );
    assert_eq!(store.live(GATEWAY), 0);
    assert!(!store.dispatched(GATEWAY, pair, sent(Side::Prefill), later));

    let (mut bed, _, _) = later_bed();
    let (pair, listed, at) = sent_in_part(&mut bed, 3, false, Side::Decode).await;
    let store = &bed.store;
    let later = at + DISPATCH_TTL;
    assert_eq!(store.expire(later).len(), 2);
    assert_eq!(store.remember(listed, [false, true], later), Listed::OnFile);
    assert!(store.released(GATEWAY, pair, Some(Side::Decode), ReleaseReason::ClientGone));
    let decode_worker = listed.decode.expect("a pair").target.0;
    let row = proto::LeaseAssertion {
        lease: Some(proto::Lease {
            id: pair.0,
            kind: proto::LeaseKind::Credit.into(),
            side: proto::Side::Decode.into(),
            term: 1,
            origin: proto::LeaseOrigin::Controller.into(),
            ..proto::Lease::default()
        }),
        request_id: listed.record.request.to_le_bytes().to_vec(),
        worker_id: decode_worker,
        dispatched: true,
        ..proto::LeaseAssertion::default()
    };
    let mut hello = pages::counted(1, 0);
    hello.page(&pages::page(vec![row], true)).expect("reads");
    let hand = Hand::new(GATEWAY);
    let count: u32 = hello
        .steps()
        .map(|step| hello_pages::restore(store, &hand, |_, _| true, step, later))
        .sum();
    store.hand_back(hand);
    assert_eq!(count, 0, "dropped zero-live relisted pair restores nothing");
    assert!(store.sides(GATEWAY, pair).is_none());
    assert_eq!(store.live(GATEWAY), 0);
    assert!(!store.dispatched(GATEWAY, pair, sent(Side::Prefill), later));
}

#[tokio::test]
async fn a_second_page_protects_a_relisted_side_from_an_intervening_retry() {
    let (mut bed, _, _) = later_bed();
    let at = bed.script.taken;
    let (_, sides) = pair_of(&bed.ask(pair_frame(1, false)).await);
    let pair = LeaseId(sides[0].0);
    let (_, rep) = pair_of(&bed.ask(again(pair_frame(1, false))).await);
    let store = &bed.store;
    assert!(store.released(GATEWAY, LeaseId(rep[0].0), None, ReleaseReason::ClientGone));
    say(store, pair, Side::Decode, at);
    settled(|| bed.store.working() == 0).await;
    let mut listed = store.sides(GATEWAY, pair).expect("on file");
    listed.record.state = LeaseState::ISSUED;
    listed.decode.as_mut().expect("a pair").state = LeaseState::ISSUED;
    let later = at + DISPATCH_TTL;
    assert_eq!(store.expire(later).len(), 1);
    for request in 0..REMEMBERED as u64 {
        issued(store, GatewayId(2), 30_000 + request, at);
    }
    assert_eq!(store.expire(later).len(), REMEMBERED);
    assert_eq!(store.remember(listed, [false, true], later), Listed::OnFile);
    assert_eq!(
        store.remember(listed, [true; 2], later),
        Listed::Sent([Some(0), None], [0; 2])
    );
    assert!(
        !store.asked_again(GATEWAY, listed.record.request, later),
        "second page promoted Relisted to Held before dispatch"
    );
    assert_eq!(store.expire(later + DISPATCH_TTL).len(), 0);
    say(store, pair, Side::Prefill, later);
    assert!(matches!(
        states(store, pair)[0],
        LeaseState::Dispatched { .. }
    ));
}

#[tokio::test]
async fn a_decode_only_page_while_working_schedules_immediate_expiry_ahead_of_queued_release() {
    let (mut bed, told, _) = later_bed();
    let at = bed.script.taken;
    let (_, sides) = pair_of(&bed.ask(pair_frame(1, false)).await);
    let pair = LeaseId(sides[0].0);
    let (_, rep) = pair_of(&bed.ask(again(pair_frame(1, false))).await);
    let store = &bed.store;
    assert!(store.released(GATEWAY, LeaseId(rep[0].0), None, ReleaseReason::ClientGone));
    say(store, pair, Side::Prefill, at);
    settled(|| bed.store.working() == 0).await;
    let mut listed = store.sides(GATEWAY, pair).expect("on file");
    let expired = ReleaseReason::Expired;
    listed.record.state = LeaseState::Released(expired);
    listed.decode.as_mut().expect("a pair").state = LeaseState::ISSUED;

    let (hold_tx, hold_rx) = std_mpsc::sync_channel::<()>(0);
    let (drop_tx, drop_rx) = std_mpsc::sync_channel::<()>(0);
    let worker_store = Arc::clone(store);
    let holder = thread::spawn(move || {
        let _at_work = worker_store.at_work();
        hold_tx.send(()).expect("main waits");
        drop_rx.recv().expect("main releases");
    });
    hold_rx.recv().expect("worker holds at_work");
    let hand = Hand::new(GATEWAY);
    store.hand(&hand, pair, Said::Released(Some(Side::Prefill), expired));
    store.hand_back(hand);
    let heard = told.lock().len();
    assert_eq!(store.remember(listed, [false; 2], at), Listed::OnFile);
    assert_eq!(
        told.lock().len(),
        heard,
        "no concurrent callback while working"
    );
    drop_tx.send(()).expect("worker exits");
    holder.join().expect("worker joined");
    assert_eq!(
        store.expire(at).len(),
        1,
        "decode expires at page time without extra deadlines"
    );
    assert!(store.sides(GATEWAY, pair).is_none());
    let dispatch = Dispatch {
        side: Side::Decode,
        ..Dispatch::default()
    };
    assert!(store.dispatched(
        GATEWAY,
        pair,
        dispatch,
        at + REMEMBERED_FOR - Duration::from_secs(1)
    ));
}

#[test]
fn a_lease_is_remembered_from_its_repeat_on() {
    let (bed, _told, _) = later_bed();
    let (store, issued_at) = (&bed.store, bed.script.taken);
    let at = issued_at + Duration::from_secs(4);
    let [inside, aged] = [1, 2].map(|request| {
        let lease = issued(store, GATEWAY, request, issued_at);
        assert!(store.asked_again(GATEWAY, request, at));
        lease
    });
    let sent = |lease, late| store.dispatched(GATEWAY, lease, Dispatch::default(), at + late);
    assert!(sent(inside, REMEMBERED_FOR - Duration::from_secs(1)));
    assert!(!sent(aged, REMEMBERED_FOR));
}

const GATEWAYS: u64 = 4;
const LEASES: u64 = 250;

/// What runs beside the marked asks, and when they start.
#[derive(Clone, Copy, Debug)]
struct Run {
    deciders: usize,
    encodes: bool,
    behind_a_word: bool,
}

/// What the gateways' accounts show of a run.
#[derive(Clone, Copy, Debug, Default)]
struct Found {
    /// Sides sent and not counted.
    lost: usize,
    /// Decode calls shed.
    shed: usize,
    /// Leases that stay behind their end.
    stays: usize,
    /// Singles, pairs and pairs decoded later.
    kinds: [usize; 3],
    /// Each of [`WORDS`] that was said beside or behind a marked ask.
    said: [usize; 5],
}

/// A side sent, the other, a decode call, a page, an encode sent.
const WORDS: &str = "PDCHE";

impl Found {
    fn and(mut self, other: Self) -> Self {
        self.lost += other.lost;
        self.shed += other.shed;
        self.stays += other.stays;
        for (sum, one) in self.kinds.iter_mut().zip(other.kinds) {
            *sum += one;
        }
        for (sum, one) in self.said.iter_mut().zip(other.said) {
            *sum += one;
        }
        self
    }
}

/// A gateway's own account of one lease: the store is held to it.
struct Account {
    id: Vec<u8>,
    lease: LeaseId,
    model: usize,
    single: bool,
    later: bool,
    workers: [u64; 2],
    sent: [bool; 2],
    called: bool,
    /// A decode call was shed: the controller knew the pair no more.
    shed: bool,
}

struct Seeded(u64);

impl Seeded {
    fn below(&mut self, bound: usize) -> usize {
        for (left, by) in [(true, 13), (false, 7), (true, 17)] {
            self.0 ^= if left { self.0 << by } else { self.0 >> by };
        }
        usize::try_from(self.0 >> 33).expect("31 bits") % bound
    }

    fn pause(&mut self) {
        for _ in 0..self.below(4) {
            thread::yield_now();
        }
    }
}

#[derive(Clone, Copy)]
struct Controller<'a> {
    store: &'a MemoryStore,
    deciders: &'a DecisionSlots,
    models: &'a [String],
    at: Instant,
}

impl Controller<'_> {
    fn ask(
        self,
        gateway: GatewayId,
        id: &[u8],
        mut frame: proto::DecideRequest,
    ) -> proto::DecideAnswer {
        frame.request_id = id.to_vec();
        let (answers, mut heard) = mpsc::channel(1);
        let mut job = Job {
            request: checked(frame),
            gateway,
            received: self.at,
            answers,
        };
        while let Some((refused, back)) = self.deciders.submit(job) {
            assert!(matches!(refused, Refused::Full), "the decider runs");
            job = back;
            thread::yield_now();
        }
        heard.blocking_recv().expect("the decider answers").frame()
    }

    fn issued(self, gateway: GatewayId, id: Vec<u8>, seed: &mut Seeded) -> Account {
        let (model, kind) = (seed.below(self.models.len()), seed.below(3));
        let mut frame = frame_for(&self.models[model], 1, 7);
        if kind != 0 {
            frame = phased(frame, proto::Phase::Prefill);
            frame.decode_later = kind == 2;
        }
        let answer = self.ask(gateway, &id, frame);
        let Outcome::Pick(pick) = outcome(&answer) else {
            panic!("a pick: {answer:?}");
        };
        let first = &pick.targets[0];
        let decode = first.pair.as_ref().map_or(0, |pair| pair.decode_id);
        Account {
            id,
            lease: LeaseId(sides_of(&answer)[0].0),
            model,
            single: kind == 0,
            later: kind == 2,
            workers: [first.id, decode],
            sent: [false, kind == 0],
            called: false,
            shed: false,
        }
    }

    fn send(self, hand: &Hand, held: &mut Account, at: usize) {
        let side = match (held.single, at) {
            (true, _) => Side::Single,
            (false, 0) => Side::Prefill,
            (false, _) => Side::Decode,
        };
        let sent = Said::Dispatched(sent(side), self.at);
        self.store.hand(hand, held.lease, sent);
        held.sent[at] = true;
    }

    /// `false` where the word cannot be said of this lease now.
    fn word(self, gateway: GatewayId, hand: &Hand, held: &mut Account, word: char) -> bool {
        match word {
            'P' if !held.sent[0] => self.send(hand, held, 0),
            'D' if !held.sent[1] => self.send(hand, held, 1),
            'E' if !held.single && !held.sent[0] => {
                let out = Said::Dispatched(sent(Side::Encode), self.at);
                self.store.hand(hand, held.lease, out);
            }
            'H' => self.listed(hand, held),
            'C' if held.later && !held.called && !held.sent[1] => {
                let model = &self.models[held.model];
                let mut frame = phased(frame_for(model, 1, 7), proto::Phase::Prefill);
                frame.decode_of = Some(held.lease.0);
                let answer = self.ask(gateway, &held.id, frame);
                let Some(Answer::Decision(_)) = &answer.answer else {
                    if held.sent[0] {
                        held.shed = true;
                    }
                    return false;
                };
                let Outcome::Pick(pick) = outcome(&answer) else {
                    held.shed = true;
                    return false;
                };
                held.workers[1] = pick.targets[0].pair.as_ref().expect("a decode").decode_id;
                held.called = true;
            }
            _ => return false,
        }
        true
    }

    fn listed(self, hand: &Hand, held: &Account) {
        let side = |at: usize, side: proto::Side| proto::LeaseAssertion {
            lease: Some(proto::Lease {
                id: held.lease.0,
                kind: proto::LeaseKind::Credit.into(),
                side: side.into(),
                term: 1,
                origin: proto::LeaseOrigin::Controller.into(),
                ..proto::Lease::default()
            }),
            request_id: held.id.clone(),
            worker_id: held.workers[at],
            dispatched: held.sent[at],
            chosen: at == 1 && held.later && !held.called && !held.sent[1],
            ..proto::LeaseAssertion::default()
        };
        let sides = if held.single {
            vec![side(0, proto::Side::Single)]
        } else {
            vec![side(0, proto::Side::Prefill), side(1, proto::Side::Decode)]
        };
        let expected = u32::try_from(sides.len()).expect("two at most");
        let mut hello = pages::counted(expected, 0);
        hello
            .page(&pages::page(sides, true))
            .expect("the page reads");
        let restored: u32 = hello
            .steps()
            .map(|step| hello_pages::restore(self.store, hand, |_, _| true, step, self.at))
            .sum();
        assert_eq!(restored, expected, "live Hello page must be accepted");
    }

    fn all_applied(self) {
        let mut marks = Vec::new();
        let applied = (0..50_000_000).any(|_| {
            thread::yield_now();
            self.store.applied_through(&mut marks)
        });
        assert!(applied, "each handed frame is applied");
    }

    /// The marked asks of each request it is told, each for a model of any decider.
    fn asks_again(
        self,
        gateway: GatewayId,
        mut seed: Seeded,
        requests: &std_mpsc::Receiver<Vec<u8>>,
        ran: &std_mpsc::SyncSender<()>,
    ) {
        let hand = Hand::new(gateway);
        while let Ok(id) = requests.recv() {
            for _ in 0..=seed.below(3) {
                seed.pause();
                let model = &self.models[seed.below(self.models.len())];
                let answer = self.ask(gateway, &id, again(frame_for(model, 1, 7)));
                let given_up = Said::Released(None, ReleaseReason::ClientGone);
                let lease = LeaseId(lease_of(&answer).id);
                self.store.hand(&hand, lease, given_up);
            }
            ran.send(()).expect("the gateway waits");
        }
        self.store.hand_back(hand);
    }

    fn gateway(self, gateway: GatewayId, run: Run) -> Found {
        let mut seed = Seeded(gateway.0 * 0x9E37_79B9 + run.deciders as u64);
        let (request, requests) = std_mpsc::sync_channel(1);
        let (ran, done) = std_mpsc::sync_channel(1);
        thread::scope(|threads| {
            let beside = Seeded(seed.0 | 1 << 40);
            threads.spawn(move || self.asks_again(gateway, beside, &requests, &ran));
            let hand = Hand::new(gateway);
            let mut found = Found::default();
            let words_of = if run.encodes { WORDS } else { &WORDS[..4] };
            for n in 1..=LEASES {
                let id = (gateway.0 << 32 | n).to_le_bytes().to_vec();
                let mut held = self.issued(gateway, id, &mut seed);
                found.kinds[usize::from(!held.single) + usize::from(held.later)] += 1;
                let mut words = words_of.char_indices().collect::<Vec<_>>();
                for at in (1..words.len()).rev() {
                    words.swap(at, seed.below(at + 1));
                }
                words.truncate(1 + seed.below(words.len()));
                let mut asked = !run.behind_a_word;
                if asked {
                    request.send(held.id.clone()).expect("the asks run");
                }
                for (at, word) in words {
                    let said = self.word(gateway, &hand, &mut held, word);
                    found.said[at] += usize::from(said && asked);
                    if said && !asked {
                        request.send(held.id.clone()).expect("the asks run");
                        asked = true;
                    }
                    seed.pause();
                }
                if asked {
                    done.recv().expect("they ran");
                }
                found.shed += usize::from(held.shed);
                for at in 0..2 {
                    if !held.sent[at] {
                        self.send(&hand, &mut held, at);
                    }
                }
                self.all_applied();
                let on_file = self.store.sides(gateway, held.lease);
                let states = on_file.map_or([None; 2], |pair| {
                    [Some(pair.record.state), pair.decode.map(|side| side.state)]
                });
                let sides = if held.single { 1 } else { 2 };
                let counted = |state: &&Option<LeaseState>| {
                    matches!(state, Some(LeaseState::Dispatched { .. }))
                };
                found.lost += sides - states[..sides].iter().filter(counted).count();

                // Its end, and each dispatch once more: neither leaves the lease on file.
                let ended = Said::Released(None, ReleaseReason::ClientGone);
                self.store.hand(&hand, held.lease, ended);
                for at in 0..sides {
                    self.send(&hand, &mut held, at);
                }
                self.all_applied();
                found.stays += self.store.live(gateway);
            }
            drop(request);
            self.store.hand_back(hand);
            found
        })
    }
}

/// What was found, and the marked asks that ended no lease and that ended one.
fn ran(run: Run) -> (Found, [u64; 2]) {
    let told = Arc::new(Mutex::new(Vec::new()));
    let bed = bed(Some(later_spec(1, &told)), true, (run.deciders, 16), []);
    let models: Vec<String> = (0..run.deciders)
        .map(|decider| {
            let names = (0..).map(|n| format!("asked-{n}"));
            let mut of_it = names.filter(|name| decider_of(name, run.deciders) == decider);
            let model = of_it.next().expect("a name of each decider");
            for role in [Role::Single, Role::Prefill, Role::Decode] {
                let worker = format!("{model}-{role:?}").to_lowercase();
                let (store, objects) = (&bed.store, &bed.reads.objects);
                ready(store, objects, &worker, &model, role, WireModes::NONE);
            }
            model
        })
        .collect();
    let controller = Controller {
        store: &bed.store,
        deciders: &bed.deciders,
        models: &models,
        at: bed.script.taken,
    };
    let found = thread::scope(|threads| {
        let gateways = (1..=GATEWAYS)
            .map(|gateway| threads.spawn(move || controller.gateway(GatewayId(gateway), run)));
        let gateways = gateways.collect::<Vec<_>>().into_iter();
        let each = gateways.map(|gateway| gateway.join().expect("the gateway ran"));
        each.fold(Found::default(), Found::and)
    });
    (found, asked_again(&bed))
}

#[test]
fn what_a_gateway_sends_is_counted_whatever_it_asked_again_beside_it() {
    let mut runs = Vec::new();
    for deciders in [2, 4] {
        for (encodes, behind_a_word) in [(false, true), (true, true), (false, false)] {
            let run = Run {
                deciders,
                encodes,
                behind_a_word,
            };
            runs.push((run, ran(run)));
        }
    }
    for (run, (found, asked)) in &runs {
        let wrong = [found.lost, found.shed, found.stays];
        assert_eq!(wrong, [0; 3], "{run:?} of {runs:#?}");
        let said = &found.said[..if run.encodes { 5 } else { 4 }];
        let met = found.kinds.iter().chain(said).all(|&times| times > 0);
        assert!(
            met && !asked.contains(&0),
            "each is met: {found:?} {asked:?}"
        );
    }
}

#[test]
fn a_mirror_hello_page_is_refused_and_preserves_a_remembered_repeat_lease() {
    let told = Arc::new(Mutex::new(Vec::new()));
    let bed = bed(Some(later_spec(1, &told)), true, (1, 16), []);
    let model = "asked-0".to_string();
    ready(
        &bed.store,
        &bed.reads.objects,
        "asked-0-single",
        &model,
        Role::Single,
        WireModes::NONE,
    );
    let controller = Controller {
        store: &bed.store,
        deciders: &bed.deciders,
        models: std::slice::from_ref(&model),
        at: bed.script.taken,
    };
    let gateway = GatewayId(1);
    let hand = Hand::new(gateway);
    let issue_single = |id: &[u8]| {
        let answer = controller.ask(gateway, id, frame_for(&model, 1, 7));
        let Outcome::Pick(pick) = outcome(&answer) else {
            panic!("a pick: {answer:?}");
        };
        Account {
            id: id.to_vec(),
            lease: LeaseId(sides_of(&answer)[0].0),
            model: 0,
            single: true,
            later: false,
            workers: [pick.targets[0].id, 0],
            sent: [false, true],
            called: false,
            shed: false,
        }
    };

    // 1) Repeat-ended live single lease + mismatched mirror Hello page (chosen=true, dispatched=true):
    // must be refused (restored == 0) and preserve the remembered live repeat for a late Dispatched.
    let first = issue_single(b"repeat-mirror-refused");
    let _replacement = controller.ask(gateway, &first.id, again(frame_for(&model, 1, 7)));
    controller.all_applied();
    assert!(bed.store.get(gateway, first.lease).is_none());

    let mirror_row = proto::LeaseAssertion {
        lease: Some(proto::Lease {
            id: first.lease.0,
            kind: proto::LeaseKind::Credit.into(),
            side: proto::Side::Single.into(),
            term: 1,
            origin: proto::LeaseOrigin::Controller.into(),
            ..proto::Lease::default()
        }),
        request_id: first.id.clone(),
        worker_id: first.workers[0],
        chosen: true,
        dispatched: true,
        ..proto::LeaseAssertion::default()
    };
    let mut mirror_hello = pages::counted(1, 0);
    mirror_hello
        .page(&pages::page(vec![mirror_row], true))
        .expect("mirror page reads");
    let mirror_restored: u32 = mirror_hello
        .steps()
        .map(|step| hello_pages::restore(&bed.store, &hand, |_, _| true, step, controller.at))
        .sum();
    assert_eq!(
        mirror_restored, 0,
        "mirror Hello page must be refused against a remembered live repeat lease"
    );
    assert!(
        bed.store.get(gateway, first.lease).is_none(),
        "refused mirror Hello page must not file a mirror lease"
    );

    let mut late = first;
    controller.send(&hand, &mut late, 0);
    controller.all_applied();
    let filed = bed
        .store
        .get(gateway, late.lease)
        .expect("late Dispatched must still restore the preserved live repeat lease");
    assert!(matches!(filed.state, LeaseState::Dispatched { .. }));
    assert!(
        !filed.picked.is_mirror(),
        "restored lease must remain a live lease, not a mirror"
    );

    // 2) Matching live Hello page (chosen=false, dispatched=true) on a repeat-ended live lease:
    // must forget the repeat copy and restore cleanly (restored == 1).
    let second = issue_single(b"repeat-live-restored");
    let _replacement2 = controller.ask(gateway, &second.id, again(frame_for(&model, 1, 7)));
    controller.all_applied();
    assert!(bed.store.get(gateway, second.lease).is_none());

    let live_row = proto::LeaseAssertion {
        lease: Some(proto::Lease {
            id: second.lease.0,
            kind: proto::LeaseKind::Credit.into(),
            side: proto::Side::Single.into(),
            term: 1,
            origin: proto::LeaseOrigin::Controller.into(),
            ..proto::Lease::default()
        }),
        request_id: second.id.clone(),
        worker_id: second.workers[0],
        chosen: false,
        dispatched: true,
        ..proto::LeaseAssertion::default()
    };
    let mut live_hello = pages::counted(1, 0);
    live_hello
        .page(&pages::page(vec![live_row], true))
        .expect("live page reads");
    let live_restored: u32 = live_hello
        .steps()
        .map(|step| hello_pages::restore(&bed.store, &hand, |_, _| true, step, controller.at))
        .sum();
    assert_eq!(live_restored, 1, "matching live Hello page must restore");
    let restored_live = bed
        .store
        .get(gateway, second.lease)
        .expect("live Hello page must file the lease");
    assert!(!restored_live.picked.is_mirror());

    bed.store.hand_back(hand);
}

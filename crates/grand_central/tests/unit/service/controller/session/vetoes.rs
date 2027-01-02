use super::*;

const NO_KIND: &str = "GatewayVeto names no kind: KIND_UNSPECIFIED is not a veto";

#[tokio::test]
async fn a_veto_frame_sets_its_kinds_veto_and_a_clear_or_a_zero_duration_lifts_it() {
    let mut bed = bed(PATIENT).await;
    bed.leads(1);
    let w = worker(&bed.store, "http://a:8000");
    let mut session = open(bed.addr).await;
    assert_eq!(session.welcomed(1).await.vetoes_restored, 0);

    session.send(veto(w, 1, MINUTE, false)).await;
    shows(&bed, w, true).await;
    session.send(veto(w, 1, MINUTE, true)).await;
    shows(&bed, w, false).await;
    session.send(veto(w, 9, MINUTE, false)).await;
    shows(&bed, w, true).await;
    session.send(veto(w, 9, 0, false)).await;
    shows(&bed, w, false).await;

    session.send(veto(w, 0, MINUTE, false)).await;
    assert_eq!(
        session.status().await,
        (Code::InvalidArgument, NO_KIND.to_owned())
    );
    assert!(!vetoed(&bed, w), "a veto of no kind is not kept");
}

#[tokio::test]
async fn a_veto_that_meets_a_closed_fence_is_not_applied() {
    let mut bed = bed(PATIENT).await;
    bed.leads(1);
    let w = worker(&bed.store, "http://a:8000");
    let mut session = open(bed.addr).await;
    session.welcomed(1).await;

    assert!(bed.elector.release().expect("the release"));
    session.send(veto(w, 1, MINUTE, false)).await;
    assert_eq!(session.frame().await, not_leader(2, 1, ""));
    assert_eq!(session.status().await, (Code::Aborted, ENDED.to_owned()));
    assert!(!vetoed(&bed, w));
}

#[tokio::test]
async fn a_hellos_vetoes_are_held_before_the_welcome_and_a_malformed_list_refuses_it() {
    let mut bed = bed(PATIENT).await;
    bed.leads(1);
    let w = worker(&bed.store, "http://a:8000");
    let assertion = |worker: WorkerId, kind: i32, remaining_micros: u32| proto::VetoAssertion {
        worker_id: worker.0,
        kind,
        remaining_micros,
    };
    let listing = |veto_count: u32, vetoes: Vec<proto::VetoAssertion>| {
        frame(
            0,
            Some(Frame::Hello(proto::Hello {
                gateway_id: GATEWAY.to_owned(),
                protocol_min: PROTOCOL_VERSION,
                protocol_max: PROTOCOL_VERSION,
                veto_count,
                vetoes,
                ..proto::Hello::default()
            })),
        )
    };

    let over = u32::try_from(LISTED_MAX + 1).expect("a small number");
    let long = (0..u64::from(over))
        .map(|n| assertion(WorkerId(1_000 + n), 1, MINUTE))
        .collect();
    let kinds = i32::try_from(KINDS_MAX + 1).expect("a small number");
    let many = (1..=kinds).map(|kind| assertion(w, kind, MINUTE)).collect();
    let refused = [
        (
            listing(2, vec![assertion(w, 1, MINUTE)]),
            Code::InvalidArgument,
            "Hello counts 2 vetoes and lists 1".to_owned(),
        ),
        (
            listing(2, vec![assertion(w, 1, MINUTE), assertion(w, 0, MINUTE)]),
            Code::InvalidArgument,
            "Hello lists a veto of no kind: KIND_UNSPECIFIED is not a veto".to_owned(),
        ),
        (
            listing(over, long),
            Code::ResourceExhausted,
            format!("Hello lists {over} vetoes: a list holds {LISTED_MAX} at most"),
        ),
        (
            listing(u32::try_from(kinds).expect("a small number"), many),
            Code::ResourceExhausted,
            format!("Hello lists more than {KINDS_MAX} kinds of veto on one worker"),
        ),
    ];
    for (hello, code, message) in refused {
        let mut session = open(bed.addr).await;
        session.send(hello).await;
        assert_eq!(session.status().await, (code, message));
        assert!(!vetoed(&bed, w), "nothing of a refused list is applied");
        assert!(!bed.present(Instant::now()), "and no presence is made");
    }

    let mut session = open(bed.addr).await;
    let list = vec![
        assertion(w, 1, MINUTE),
        assertion(WorkerId(77), 1, MINUTE),
        assertion(w, 2, 0),
    ];
    session.send(listing(3, list)).await;
    let welcome = match session.frame().await.frame {
        Some(controller_frame::Frame::Welcome(welcome)) => welcome,
        other => panic!("a Welcome answers a Hello: {other:?}"),
    };
    assert_eq!(welcome.vetoes_restored, 1);
    assert!(vetoed(&bed, w));
}

fn hello_listing(vetoes: Vec<proto::VetoAssertion>) -> proto::GatewayFrame {
    frame(
        0,
        Some(Frame::Hello(proto::Hello {
            gateway_id: GATEWAY.to_owned(),
            protocol_min: PROTOCOL_VERSION,
            protocol_max: PROTOCOL_VERSION,
            veto_count: u32::try_from(vetoes.len()).expect("a small number"),
            vetoes,
            ..proto::Hello::default()
        })),
    )
}

#[tokio::test]
async fn a_hellos_entry_with_nothing_remaining_takes_no_place_among_a_workers_kinds() {
    let mut bed = bed(PATIENT).await;
    bed.leads(1);
    let w = worker(&bed.store, "http://a:8000");
    let kinds = i32::try_from(KINDS_MAX).expect("a small number");
    let mut vetoes: Vec<proto::VetoAssertion> = (1..=kinds)
        .map(|kind| proto::VetoAssertion {
            worker_id: w.0,
            kind,
            remaining_micros: MINUTE,
        })
        .collect();
    vetoes.push(proto::VetoAssertion {
        worker_id: w.0,
        kind: kinds + 1,
        remaining_micros: 0,
    });
    let mut session = open(bed.addr).await;
    session.send(hello_listing(vetoes)).await;
    let welcome = match session.frame().await.frame {
        Some(controller_frame::Frame::Welcome(welcome)) => welcome,
        other => panic!("a Welcome answers a Hello: {other:?}"),
    };
    assert_eq!(
        usize::try_from(welcome.vetoes_restored).ok(),
        Some(KINDS_MAX)
    );
}

#[tokio::test]
async fn a_veto_of_one_more_than_a_gateway_holds_ends_the_session_by_name() {
    let mut bed = bed(PATIENT).await;
    bed.leads(1);
    let kinds = i32::try_from(KINDS_MAX).expect("a small number");
    let vetoes: Vec<proto::VetoAssertion> = (0..VETOES_MAX / KINDS_MAX)
        .flat_map(|n| {
            let w = worker(&bed.store, &format!("http://w{n}:8000"));
            (1..=kinds).map(move |kind| proto::VetoAssertion {
                worker_id: w.0,
                kind,
                remaining_micros: MINUTE,
            })
        })
        .collect();
    let one_more = worker(&bed.store, "http://one-more:8000");
    let mut session = open(bed.addr).await;
    session.send(hello_listing(vetoes)).await;
    let welcome = match session.frame().await.frame {
        Some(controller_frame::Frame::Welcome(welcome)) => welcome,
        other => panic!("a Welcome answers a Hello: {other:?}"),
    };
    assert_eq!(
        usize::try_from(welcome.vetoes_restored).ok(),
        Some(VETOES_MAX)
    );

    session.send(veto(one_more, 1, MINUTE, false)).await;
    assert_eq!(
        session.status().await,
        (
            Code::ResourceExhausted,
            format!("GatewayVeto would stand one veto more than the {VETOES_MAX} a gateway holds")
        )
    );
    assert!(!vetoed(&bed, one_more), "the refused veto is not written");
}

#[tokio::test]
async fn a_veto_of_one_kind_more_than_a_worker_holds_ends_the_session_by_name() {
    let mut bed = bed(PATIENT).await;
    bed.leads(1);
    let w = worker(&bed.store, "http://a:8000");
    let mut session = open(bed.addr).await;
    session.welcomed(1).await;
    let kinds = i32::try_from(KINDS_MAX).expect("a small number");
    for kind in 1..=kinds {
        session.send(veto(w, kind, MINUTE, false)).await;
    }
    session.send(veto(w, kinds + 1, MINUTE, false)).await;
    assert_eq!(
        session.status().await,
        (
            Code::ResourceExhausted,
            format!(
                "GatewayVeto would stand one kind more than the {KINDS_MAX} a worker holds for one gateway"
            )
        )
    );
    assert!(vetoed(&bed, w), "the kinds that stood stand");
}

#[tokio::test]
async fn second_gateway_hello_veto_keeps_all_vetoed_worker_closed_and_ticket_queued() {
    use smg_worker::load::state::LoadSnapshot;

    use crate::{
        engine::decision::Decision,
        service::controller::{
            decision_slots::{
                tests::{frame_for, holding_under, taken_at},
                Part,
            },
            frame_decision::{self, filing::issue, FrameBuffers},
            wire::Checked,
        },
    };

    const MODEL: &str = "model-http";
    let mut bed = bed(PATIENT).await;
    bed.leads(1);
    bed.store.set_term(1);
    bed.store
        .apply(holding_under("round_robin", 1))
        .expect("enforced load_limits spec applies");
    let _w0 = ready(
        &bed.store,
        &bed.shared.objects,
        "h0",
        MODEL,
        Role::Single,
        WireModes::HTTP,
    );
    let _w1 = ready(
        &bed.store,
        &bed.shared.objects,
        "h1",
        MODEL,
        Role::Single,
        WireModes::HTTP,
    );

    let mut gw_a = open_as(bed.addr, "gw-a").await;
    gw_a.welcomed_as("gw-a", 1).await;
    let id_a = told("gw-a").gateway();
    let mut hand_a = bed.shared.hand(id_a);
    let now = Instant::now();

    let dispatch = |n: u8| {
        let mut req = frame_for(MODEL, n, u64::from(n));
        req.facts.as_mut().expect("facts").priority = -100;
        req.holds_requests = true;
        let checked = Checked::new(req).expect("checked");
        let taken = taken_at(&checked, id_a, (now, now), None);
        let (mut frames, own) = (FrameBuffers::default(), Part::default());
        let loads = Arc::new(LoadSnapshot::default());
        let lease = bed
            .store
            .deciding(|world| {
                let (decision, booked) = frame_decision::decide(
                    &bed.store,
                    world,
                    &bed.shared.objects,
                    &taken,
                    &mut frames,
                    &loads,
                    &own,
                )
                .expect("decide");
                issue(
                    &bed.store,
                    world,
                    &bed.shared.objects,
                    &taken,
                    1,
                    &decision,
                    booked,
                )
            })
            .expect("issue")
            .expect("pick");
        hand_a
            .dispatched(&a_dispatched(lease.id.0), now)
            .expect("dispatched");
        lease
    };

    let first = dispatch(1);
    let second = dispatch(2);
    assert_ne!(first.booked, second.booked);
    let dead = first.booked;

    // Queue ticket T3 on gw-a while both workers are at limit 1/1.
    let mut ask3 = frame_for(MODEL, 3, 3);
    ask3.facts.as_mut().expect("facts").priority = -100;
    ask3.holds_requests = true;
    let checked3 = Checked::new(ask3).expect("checked");
    let taken3 = taken_at(&checked3, id_a, (now, now), None);
    let (mut frames, own) = (FrameBuffers::default(), Part::default());
    let loads = Arc::new(LoadSnapshot::default());
    let _ticket = match bed
        .store
        .deciding(|world| {
            frame_decision::decide(
                &bed.store,
                world,
                &bed.shared.objects,
                &taken3,
                &mut frames,
                &loads,
                &own,
            )
        })
        .expect("decide")
        .0
    {
        Decision::Queue(q) => q.ticket,
        other => panic!("expected queued ticket: {other:?}"),
    };

    let counted = || {
        let mut total = 0;
        bed.store
            .with_snapshot(|w| w.front().admission_load_limits(|l| total += l.workers));
        total
    };
    assert_eq!(counted(), 2);

    // gw-a vetoes dead worker and its in-flight request fails: dead worker leaves room, T3 stays queued.
    gw_a.send(veto(dead, 1, MINUTE, false)).await;
    let deadline = Instant::now() + Duration::from_secs(5);
    while counted() != 1 && Instant::now() < deadline {
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
    assert_eq!(counted(), 1);
    let fail = proto::Completed {
        status: 502,
        class: Class::ConnectFailed.into(),
        ..a_completed(first.id.0, dead)
    };
    hand_a.completed(&fail).expect("completed");
    assert!(
        bed.store
            .with_snapshot(|w| w.front().turned_of(id_a).take().is_empty()),
        "T3 must wait while dead worker is all-vetoed"
    );

    // gw-b joins carrying Hello.vetoes for the same dead worker (leader failover / 2nd gateway join):
    // dead worker must stay closed throughout with zero transient reopen waking T3 onto survivor.
    let mut gw_b = open_as(bed.addr, "gw-b").await;
    gw_b.send(frame(
        0,
        Some(Frame::Hello(proto::Hello {
            gateway_id: "gw-b".to_owned(),
            protocol_min: PROTOCOL_VERSION,
            protocol_max: PROTOCOL_VERSION,
            veto_count: 1,
            vetoes: vec![proto::VetoAssertion {
                worker_id: dead.0,
                kind: 1,
                remaining_micros: MINUTE,
            }],
            ..proto::Hello::default()
        })),
    ))
    .await;
    let welcome = match gw_b.frame().await.frame {
        Some(controller_frame::Frame::Welcome(w)) => w,
        other => panic!("expected Welcome for gw-b: {other:?}"),
    };
    assert_eq!(welcome.vetoes_restored, 1);
    assert_eq!(counted(), 1, "dead worker stays excluded across gw-b Hello");
    assert!(
        bed.store
            .with_snapshot(|w| w.front().turned_of(id_a).take().is_empty()),
        "gw-b Hello carrying veto for dead worker must not transiently wake T3 onto survivor"
    );
}

async fn all_vetoed_session_bed() -> (
    Bed,
    Opened,
    crate::store::GatewayId,
    WorkerId,
    WorkerId,
    Instant,
) {
    use smg_worker::load::state::LoadSnapshot;

    use crate::{
        engine::decision::Decision,
        service::controller::{
            decision_slots::{
                tests::{frame_for, holding_under, taken_at},
                Part,
            },
            frame_decision::{self, filing::issue, FrameBuffers},
            wire::Checked,
        },
    };

    const MODEL: &str = "model-http";
    let mut bed = bed(PATIENT).await;
    bed.leads(1);
    bed.store.set_term(1);
    bed.store
        .apply(holding_under("round_robin", 1))
        .expect("enforced load_limits spec applies");
    for name in ["h0", "h1"] {
        ready(
            &bed.store,
            &bed.shared.objects,
            name,
            MODEL,
            Role::Single,
            WireModes::HTTP,
        );
    }

    let mut gw_a = open_as(bed.addr, "gw-a").await;
    gw_a.welcomed_as("gw-a", 1).await;
    let id_a = told("gw-a").gateway();
    let mut hand_a = bed.shared.hand(id_a);
    let now = Instant::now();

    let dispatch = |n: u8| {
        let mut req = frame_for(MODEL, n, u64::from(n));
        req.facts.as_mut().expect("facts").priority = -100;
        req.holds_requests = true;
        let checked = Checked::new(req).expect("checked");
        let taken = taken_at(&checked, id_a, (now, now), None);
        let (mut frames, own) = (FrameBuffers::default(), Part::default());
        let loads = Arc::new(LoadSnapshot::default());
        let lease = bed
            .store
            .deciding(|world| {
                let (decision, booked) = frame_decision::decide(
                    &bed.store,
                    world,
                    &bed.shared.objects,
                    &taken,
                    &mut frames,
                    &loads,
                    &own,
                )
                .expect("decide");
                issue(
                    &bed.store,
                    world,
                    &bed.shared.objects,
                    &taken,
                    1,
                    &decision,
                    booked,
                )
            })
            .expect("issue")
            .expect("pick");
        hand_a
            .dispatched(&a_dispatched(lease.id.0), now)
            .expect("dispatched");
        lease
    };

    let first = dispatch(1);
    let second = dispatch(2);
    assert_ne!(first.booked, second.booked);
    let dead = first.booked;

    let mut ask3 = frame_for(MODEL, 3, 3);
    ask3.facts.as_mut().expect("facts").priority = -100;
    ask3.holds_requests = true;
    let checked3 = Checked::new(ask3).expect("checked");
    let taken3 = taken_at(&checked3, id_a, (now, now), None);
    let (mut frames, own) = (FrameBuffers::default(), Part::default());
    let loads = Arc::new(LoadSnapshot::default());
    let queued = bed
        .store
        .deciding(|world| {
            frame_decision::decide(
                &bed.store,
                world,
                &bed.shared.objects,
                &taken3,
                &mut frames,
                &loads,
                &own,
            )
        })
        .expect("decide")
        .0;
    assert!(
        matches!(queued, Decision::Queue(_)),
        "expected queued ticket: {queued:?}"
    );

    gw_a.send(veto(dead, 1, MINUTE, false)).await;
    let deadline = Instant::now() + Duration::from_secs(5);
    while counted_in(&bed) != 1 && Instant::now() < deadline {
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
    assert_eq!(counted_in(&bed), 1);
    let fail = proto::Completed {
        status: 502,
        class: Class::ConnectFailed.into(),
        ..a_completed(first.id.0, dead)
    };
    hand_a.completed(&fail).expect("completed");
    assert!(bed
        .store
        .with_snapshot(|w| w.front().turned_of(id_a).take().is_empty()));
    (bed, gw_a, id_a, dead, second.booked, now)
}

fn counted_in(bed: &Bed) -> u32 {
    let mut total = 0;
    bed.store
        .with_snapshot(|w| w.front().admission_load_limits(|l| total += l.workers));
    total
}

#[tokio::test]
async fn concurrent_sync_during_second_gateway_hello_does_not_reopen_all_vetoed_worker() {
    use std::sync::atomic::{AtomicBool, Ordering};

    use crate::store::memory::seam;

    let (bed, _gw_a, id_a, dead, _other, now) = all_vetoed_session_bed().await;
    let sync_fired = Arc::new(AtomicBool::new(false));
    let store = Arc::clone(&bed.store);
    let fired = Arc::clone(&sync_fired);
    seam::on_veto_write(move || {
        fired.store(true, Ordering::SeqCst);
        store.sync_vetoes(None, &[], now);
    });

    let mut gw_b = Driven::over_as(&bed.shared, "gw-b");
    gw_b.begins(0);
    gw_b.hand(&frame(
        0,
        Some(Frame::Hello(proto::Hello {
            gateway_id: "gw-b".to_owned(),
            protocol_min: PROTOCOL_VERSION,
            protocol_max: PROTOCOL_VERSION,
            veto_count: 1,
            vetoes: vec![proto::VetoAssertion {
                worker_id: dead.0,
                kind: 1,
                remaining_micros: MINUTE,
            }],
            ..proto::Hello::default()
        })),
    ));
    let welcome = loop {
        match gw_b.poll() {
            Poll::Ready(Some(Ok(ans))) => match ans.frame {
                Some(controller_frame::Frame::Welcome(w)) => break w,
                other => panic!("expected Welcome for gw-b: {other:?}"),
            },
            Poll::Ready(other) => panic!("unexpected stream end for gw-b: {other:?}"),
            Poll::Pending => tokio::task::yield_now().await,
        }
    };
    assert!(
        sync_fired.load(Ordering::SeqCst),
        "concurrent sync seam must run during gw-b Hello"
    );
    assert_eq!(welcome.vetoes_restored, 1);
    assert_eq!(counted_in(&bed), 1);
    assert!(
        bed.store
            .with_snapshot(|w| w.front().turned_of(id_a).take().is_empty()),
        "concurrent sync during gw-b Hello must not reopen dead worker or wake T3"
    );
}

#[tokio::test]
async fn cancelled_hello_during_restore_leaves_no_ghost_gateway_through_grace() {
    let (bed, _gw_a, id_a, dead, _other, _now) = all_vetoed_session_bed().await;
    let id_b = told("gw-b").gateway();
    let mut gw_b = Driven::over_as(&bed.shared, "gw-b");
    gw_b.begins(0);
    gw_b.hand(&frame(
        0,
        Some(Frame::Hello(proto::Hello {
            gateway_id: "gw-b".to_owned(),
            protocol_min: PROTOCOL_VERSION,
            protocol_max: PROTOCOL_VERSION,
            pin_count: 1,
            ..proto::Hello::default()
        })),
    ));
    assert!(gw_b.poll().is_pending(), "Hello read; waiting for page");
    gw_b.hand(&frame(
        0,
        Some(Frame::HelloPage(proto::HelloPage {
            pins: vec![pin(41, dead.0, 30)],
            ..page(Vec::new(), true)
        })),
    ));
    assert!(
        gw_b.poll().is_pending(),
        "session paused inside restore_hello before Welcome"
    );
    assert_eq!(
        bed.shared.gateways.subject(id_b).as_deref(),
        Some("gw-b"),
        "gw-b seated in table and paused inside restore_hello"
    );
    assert!(
        bed.shared.gateways.presence(id_b, Instant::now()).is_none(),
        "unwelcomed newcomer must not be eligible for Decide before Welcome"
    );
    assert_eq!(
        counted_in(&bed),
        1,
        "unwelcomed newcomer during restore must not reopen dead worker"
    );
    assert!(
        bed.store
            .with_snapshot(|w| w.front().turned_of(id_a).take().is_empty()),
        "unwelcomed newcomer during restore must not wake T3"
    );

    drop(gw_b);
    let grace = bed.shared.gateways.grace();
    let mid_grace = Instant::now() + grace / 2;
    assert_eq!(bed.shared.gateways.sweep(mid_grace), 0);
    assert!(
        bed.shared.gateways.presence(id_b, mid_grace).is_none(),
        "cancelled newcomer must stay ineligible for Decide through grace"
    );
    assert_eq!(
        counted_in(&bed),
        1,
        "cancelled newcomer must not be counted in present through grace"
    );
    assert!(
        bed.store
            .with_snapshot(|w| w.front().turned_of(id_a).take().is_empty()),
        "cancelled newcomer must not wake T3 through grace"
    );
    assert_eq!(bed.shared.gateways.sweep(mid_grace + grace), 1);
    assert_eq!(counted_in(&bed), 1);
}

#[tokio::test]
async fn reconnecting_gateway_hello_veto_closes_worker_before_releasing_its_leases() {
    use smg_worker::load::state::LoadSnapshot;

    use crate::{
        engine::decision::Decision,
        service::controller::{
            decision_slots::{
                tests::{frame_for, holding_under, taken_at},
                Part,
            },
            frame_decision::{self, filing::issue, FrameBuffers},
            service::LeaseHand,
            wire::Checked,
        },
        store::GatewayId,
    };

    const MODEL: &str = "model-http";
    let mut bed = bed(PATIENT).await;
    bed.leads(1);
    bed.store.set_term(1);
    bed.store
        .apply(holding_under("round_robin", 1))
        .expect("enforced load_limits spec applies");
    for name in ["h0", "h1"] {
        ready(
            &bed.store,
            &bed.shared.objects,
            name,
            MODEL,
            Role::Single,
            WireModes::HTTP,
        );
    }

    let mut gw_a = open_as(bed.addr, "gw-a").await;
    gw_a.welcomed_as("gw-a", 1).await;
    let mut gw_b = open_as(bed.addr, "gw-b").await;
    gw_b.welcomed_as("gw-b", 1).await;
    let id_a = told("gw-a").gateway();
    let id_b = told("gw-b").gateway();
    let hand_a = bed.shared.hand(id_a);
    let hand_b = bed.shared.hand(id_b);
    let now = Instant::now();

    let dispatch = |hand: &LeaseHand, gw: GatewayId, n: u8| {
        let mut req = frame_for(MODEL, n, u64::from(n));
        req.facts.as_mut().expect("facts").priority = -100;
        req.holds_requests = true;
        let checked = Checked::new(req).expect("checked");
        let taken = taken_at(&checked, gw, (now, now), None);
        let (mut frames, own) = (FrameBuffers::default(), Part::default());
        let loads = Arc::new(LoadSnapshot::default());
        let lease = bed
            .store
            .deciding(|world| {
                let (decision, booked) = frame_decision::decide(
                    &bed.store,
                    world,
                    &bed.shared.objects,
                    &taken,
                    &mut frames,
                    &loads,
                    &own,
                )
                .expect("decide");
                issue(
                    &bed.store,
                    world,
                    &bed.shared.objects,
                    &taken,
                    1,
                    &decision,
                    booked,
                )
            })
            .expect("issue")
            .expect("pick");
        hand.dispatched(&a_dispatched(lease.id.0), now)
            .expect("dispatched");
        lease
    };

    let on_a = dispatch(&hand_a, id_a, 1);
    let on_b = dispatch(&hand_b, id_b, 2);
    assert_ne!(on_a.booked, on_b.booked);
    let dead = on_b.booked;

    let mut ask3 = frame_for(MODEL, 3, 3);
    ask3.facts.as_mut().expect("facts").priority = -100;
    ask3.holds_requests = true;
    let checked3 = Checked::new(ask3).expect("checked");
    let taken3 = taken_at(&checked3, id_a, (now, now), None);
    let (mut frames, own) = (FrameBuffers::default(), Part::default());
    let loads = Arc::new(LoadSnapshot::default());
    let queued = bed
        .store
        .deciding(|world| {
            frame_decision::decide(
                &bed.store,
                world,
                &bed.shared.objects,
                &taken3,
                &mut frames,
                &loads,
                &own,
            )
        })
        .expect("decide")
        .0;
    assert!(matches!(queued, Decision::Queue(_)));

    gw_a.send(veto(dead, 1, MINUTE, false)).await;
    let deadline = Instant::now() + Duration::from_secs(5);
    while !bed.store.vetoed(id_a, dead, Instant::now()) && Instant::now() < deadline {
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
    assert_eq!(counted_in(&bed), 2);

    drop(gw_b);
    let mut gw_b_re = open_as(bed.addr, "gw-b").await;
    gw_b_re
        .send(frame(
            0,
            Some(Frame::Hello(proto::Hello {
                gateway_id: "gw-b".to_owned(),
                protocol_min: PROTOCOL_VERSION,
                protocol_max: PROTOCOL_VERSION,
                resume: true,
                veto_count: 1,
                vetoes: vec![proto::VetoAssertion {
                    worker_id: dead.0,
                    kind: 1,
                    remaining_micros: MINUTE,
                }],
                ..proto::Hello::default()
            })),
        ))
        .await;
    let welcome = match gw_b_re.frame().await.frame {
        Some(controller_frame::Frame::Welcome(w)) => w,
        other => panic!("expected Welcome for reconnecting gw-b: {other:?}"),
    };
    assert_eq!(welcome.vetoes_restored, 1);
    assert_eq!(counted_in(&bed), 1);
    assert!(
        bed.store
            .with_snapshot(|w| w.front().turned_of(id_a).take().is_empty()),
        "reconnect Hello veto must close dead worker before restore_hello releases its lease"
    );
}

#[tokio::test]
async fn newcomer_stays_ineligible_for_decide_until_welcome_while_reconnect_keeps_presence() {
    let (bed, _gw_a, _id_a, dead, _other, _now) = all_vetoed_session_bed().await;
    let id_b = told("gw-b").gateway();

    let mut newcomer = Driven::over_as(&bed.shared, "gw-b");
    newcomer.begins(0);
    newcomer.hand(&frame(
        0,
        Some(Frame::Hello(proto::Hello {
            gateway_id: "gw-b".to_owned(),
            protocol_min: PROTOCOL_VERSION,
            protocol_max: PROTOCOL_VERSION,
            pin_count: 1,
            veto_count: 1,
            vetoes: vec![proto::VetoAssertion {
                worker_id: dead.0,
                kind: 1,
                remaining_micros: MINUTE,
            }],
            ..proto::Hello::default()
        })),
    ));
    assert!(newcomer.poll().is_pending());
    newcomer.hand(&frame(
        0,
        Some(Frame::HelloPage(proto::HelloPage {
            pins: vec![pin(41, dead.0, 30)],
            ..page(Vec::new(), true)
        })),
    ));
    assert!(newcomer.poll().is_pending());
    assert!(
        bed.shared.present(id_b, Instant::now()).is_err(),
        "unwelcomed newcomer must not be eligible for Decide before Welcome"
    );
    drop(newcomer);
    assert!(
        bed.shared.present(id_b, Instant::now()).is_err(),
        "cancelled first Hello must stay ineligible for Decide through grace"
    );

    let mut gw_b = open_as(bed.addr, "gw-b").await;
    gw_b.welcomed_as("gw-b", 1).await;
    assert!(bed.shared.present(id_b, Instant::now()).is_ok());
    drop(gw_b);

    let mut reconnect = Driven::over_as(&bed.shared, "gw-b");
    reconnect.begins(0);
    reconnect.hand(&frame(
        0,
        Some(Frame::Hello(proto::Hello {
            gateway_id: "gw-b".to_owned(),
            protocol_min: PROTOCOL_VERSION,
            protocol_max: PROTOCOL_VERSION,
            pin_count: 1,
            ..proto::Hello::default()
        })),
    ));
    assert!(reconnect.poll().is_pending());
    reconnect.hand(&frame(
        0,
        Some(Frame::HelloPage(proto::HelloPage {
            pins: vec![pin(42, dead.0, 30)],
            ..page(Vec::new(), true)
        })),
    ));
    assert!(reconnect.poll().is_pending());
    assert!(
        bed.shared.present(id_b, Instant::now()).is_ok(),
        "previously committed presence must remain eligible for Decide during reconnect restore"
    );
}

#[tokio::test]
async fn losing_leadership_during_welcome_veto_sync_sends_no_welcome_and_commits_no_seat() {
    use std::{sync::mpsc, thread};

    use crate::store::memory::seam;

    let (mut bed, _gw_a, id_a, _dead, other, now) = all_vetoed_session_bed().await;
    let id_b = told("gw-b").gateway();
    bed.store
        .gateway_veto(id_a, other, Some(now + Duration::from_secs(60)));

    let (entered_tx, entered_rx) = mpsc::channel();
    let (release_tx, release_rx) = mpsc::channel();
    let gateways_bg = Arc::clone(&bed.shared.gateways);
    let sweeper = thread::spawn(move || {
        seam::on_vetoes_published(move || {
            let _ = entered_tx.send(());
            let _ = release_rx.recv();
        });
        assert_eq!(gateways_bg.sweep(now), 0);
    });
    entered_rx
        .recv_timeout(Duration::from_secs(5))
        .expect("sweeper holds veto_sync");

    let shared_b = Arc::clone(&bed.shared);
    let handle = tokio::runtime::Handle::current();
    let hello_thread = thread::spawn(move || {
        let _enter = handle.enter();
        let mut gw_b = Driven::over_as(&shared_b, "gw-b");
        gw_b.begins(0);
        gw_b.hand(&frame(
            0,
            Some(Frame::Hello(proto::Hello {
                gateway_id: "gw-b".to_owned(),
                protocol_min: PROTOCOL_VERSION,
                protocol_max: PROTOCOL_VERSION,
                ..proto::Hello::default()
            })),
        ));
        loop {
            match gw_b.poll() {
                Poll::Ready(Some(Ok(ans))) => return ans.frame,
                Poll::Ready(other) => panic!("unexpected stream end for gw-b: {other:?}"),
                Poll::Pending => thread::yield_now(),
            }
        }
    });

    let deadline = Instant::now() + Duration::from_secs(5);
    loop {
        if bed.shared.gateways.table_locked() {
            thread::sleep(Duration::from_millis(20));
            if bed.shared.gateways.table_locked() {
                break;
            }
        }
        assert!(
            Instant::now() < deadline,
            "gw-b never blocked inside send_welcome"
        );
        thread::sleep(Duration::from_millis(5));
    }

    assert!(bed.elector.release().expect("release fence"));
    let _ = release_tx.send(());
    sweeper.join().expect("sweeper finished");

    match hello_thread.join().expect("hello thread finished") {
        Some(controller_frame::Frame::NotLeader(_)) => {}
        other => panic!("expected NotLeader after leadership loss during send_welcome: {other:?}"),
    }
    assert!(
        bed.shared.present(id_b, Instant::now()).is_err(),
        "leadership loss during send_welcome must not commit gw-b seat"
    );
}

#[tokio::test]
async fn shortening_veto_newcomer_losing_leadership_during_scan_sends_no_welcome() {
    use crate::store::memory::seam;

    let (bed, _gw_a, _id_a, dead, _other, _now) = all_vetoed_session_bed().await;
    let id_b = told("gw-b").gateway();
    let mut elector = bed.elector;
    seam::on_newcomer_fence(move || {
        assert!(elector.release().expect("release fence"));
    });

    let mut gw_b = Driven::over_as(&bed.shared, "gw-b");
    gw_b.begins(0);
    gw_b.hand(&frame(
        0,
        Some(Frame::Hello(proto::Hello {
            gateway_id: "gw-b".to_owned(),
            protocol_min: PROTOCOL_VERSION,
            protocol_max: PROTOCOL_VERSION,
            veto_count: 1,
            vetoes: vec![proto::VetoAssertion {
                worker_id: dead.0,
                kind: 1,
                remaining_micros: MINUTE / 6,
            }],
            ..proto::Hello::default()
        })),
    ));
    let answer = loop {
        match gw_b.poll() {
            Poll::Ready(Some(Ok(ans))) => break ans.frame,
            Poll::Ready(other) => panic!("unexpected stream end for gw-b: {other:?}"),
            Poll::Pending => tokio::task::yield_now().await,
        }
    };
    assert!(
        matches!(answer, Some(controller_frame::Frame::NotLeader(_))),
        "expected NotLeader when leadership drops during shortening-veto scan: {answer:?}"
    );
    assert!(
        bed.shared.present(id_b, Instant::now()).is_err(),
        "failed newcomer must not commit seat"
    );
}

#[tokio::test]
async fn rejected_non_vetoing_newcomer_does_not_wake_queued_ticket() {
    use crate::store::memory::seam;

    let (bed, _gw_a, id_a, _dead, _other, _now) = all_vetoed_session_bed().await;
    let id_b = told("gw-b").gateway();
    let mut elector = bed.elector;
    seam::on_newcomer_fence(move || {
        assert!(elector.release().expect("release fence"));
    });

    let mut gw_b = Driven::over_as(&bed.shared, "gw-b");
    gw_b.begins(0);
    gw_b.hand(&frame(
        0,
        Some(Frame::Hello(proto::Hello {
            gateway_id: "gw-b".to_owned(),
            protocol_min: PROTOCOL_VERSION,
            protocol_max: PROTOCOL_VERSION,
            ..proto::Hello::default()
        })),
    ));
    let answer = loop {
        match gw_b.poll() {
            Poll::Ready(Some(Ok(ans))) => break ans.frame,
            Poll::Ready(other) => panic!("unexpected stream end for gw-b: {other:?}"),
            Poll::Pending => tokio::task::yield_now().await,
        }
    };
    assert!(
        matches!(answer, Some(controller_frame::Frame::NotLeader(_))),
        "expected NotLeader for rejected newcomer: {answer:?}"
    );
    let mut counted = 0;
    bed.store
        .with_snapshot(|w| w.front().admission_load_limits(|l| counted += l.workers));
    assert_eq!(counted, 1);
    assert!(
        bed.store
            .with_snapshot(|w| w.front().turned_of(id_a).take().is_empty()),
        "rejected non-vetoing newcomer must not wake another gateway's queued ticket"
    );
    assert!(bed.shared.present(id_b, Instant::now()).is_err());
}

#[tokio::test]
async fn unwelcomed_row_with_restored_leases_logs_when_grace_ends() {
    let lines = Logged::default();
    let writer = lines.clone();
    let subscriber = tracing_subscriber::fmt()
        .with_ansi(false)
        .with_writer(move || writer.clone())
        .finish();
    let _kept = subscribe(subscriber);

    let mut bed = bed(PATIENT).await;
    bed.leads(1);
    bed.store.set_term(1);
    let served = ready(
        &bed.store,
        &bed.shared.objects,
        "a",
        "m",
        Role::Single,
        WireModes::HTTP,
    );
    let id_b = told("gw-b").gateway();
    let mut gw_b = Driven::over_as(&bed.shared, "gw-b");
    gw_b.begins(0);
    gw_b.hand(&frame(
        0,
        Some(Frame::Hello(proto::Hello {
            gateway_id: "gw-b".to_owned(),
            protocol_min: PROTOCOL_VERSION,
            protocol_max: PROTOCOL_VERSION,
            lease_count: 1,
            ..proto::Hello::default()
        })),
    ));
    assert!(gw_b.poll().is_pending());
    let assertion = proto::LeaseAssertion {
        worker_id: served.0,
        dispatched: true,
        ..single(1)
    };
    gw_b.hand(&frame(
        0,
        Some(Frame::HelloPage(page(vec![assertion], true))),
    ));
    while bed.store.live(id_b) == 0 {
        assert!(gw_b.poll().is_pending());
        tokio::task::yield_now().await;
    }
    drop(gw_b);

    let after_grace = Instant::now() + bed.shared.gateways.grace() + Duration::from_secs(1);
    assert_eq!(bed.shared.gateways.sweep(after_grace), 1);
    let text = String::from_utf8(lines.0.lock().clone()).expect("utf8 logs");
    assert!(
        text.contains("a gateway's grace period ended with no new Hello")
            && text.contains("leases=1"),
        "expiring unwelcomed row that released leases must log: {text}"
    );
}

#[tokio::test]
async fn rejected_reconnect_losing_leadership_on_veto_sync_does_not_reopen_worker() {
    use std::{sync::mpsc, thread};

    use crate::store::memory::seam;

    let (mut bed, _gw_a, id_a, dead, _other, now) = all_vetoed_session_bed().await;
    let id_b = told("gw-b").gateway();

    let mut gw_b = open_as(bed.addr, "gw-b").await;
    let mut hello_b = proto::Hello {
        gateway_id: "gw-b".to_owned(),
        protocol_min: PROTOCOL_VERSION,
        protocol_max: PROTOCOL_VERSION,
        veto_count: 1,
        vetoes: vec![proto::VetoAssertion {
            worker_id: dead.0,
            kind: 1,
            remaining_micros: MINUTE,
        }],
        ..proto::Hello::default()
    };
    gw_b.send(frame(0, Some(Frame::Hello(hello_b.clone()))))
        .await;
    let welcomed_b = gw_b.frame().await;
    assert!(matches!(
        welcomed_b.frame,
        Some(controller_frame::Frame::Welcome(_))
    ));
    drop(gw_b);

    let aux = ready(
        &bed.store,
        &bed.shared.objects,
        "h-aux",
        "other-model",
        Role::Single,
        WireModes::HTTP,
    );
    bed.store
        .gateway_veto(id_a, aux, Some(now + Duration::from_secs(60)));
    bed.store
        .gateway_veto(id_b, aux, Some(now + Duration::from_secs(60)));

    let (entered_tx, entered_rx) = mpsc::channel();
    let (release_tx, release_rx) = mpsc::channel();
    let gateways_bg = Arc::clone(&bed.shared.gateways);
    let sweeper = thread::spawn(move || {
        seam::on_vetoes_published(move || {
            let _ = entered_tx.send(());
            let _ = release_rx.recv();
        });
        assert_eq!(gateways_bg.sweep(now), 0);
    });
    entered_rx
        .recv_timeout(Duration::from_secs(5))
        .expect("sweeper holds veto_sync");

    hello_b.veto_count = 0;
    hello_b.vetoes.clear();
    let shared_b = Arc::clone(&bed.shared);
    let handle = tokio::runtime::Handle::current();
    let reconnect_thread = thread::spawn(move || {
        let _enter = handle.enter();
        let mut gw_b2 = Driven::over_as(&shared_b, "gw-b");
        gw_b2.begins(0);
        gw_b2.hand(&frame(0, Some(Frame::Hello(hello_b))));
        loop {
            match gw_b2.poll() {
                Poll::Ready(Some(Ok(ans))) => return ans.frame,
                Poll::Ready(other) => panic!("unexpected stream end for gw-b: {other:?}"),
                Poll::Pending => thread::yield_now(),
            }
        }
    });

    let deadline = Instant::now() + Duration::from_secs(5);
    loop {
        if bed.shared.gateways.table_locked() {
            thread::sleep(Duration::from_millis(20));
            if bed.shared.gateways.table_locked() {
                break;
            }
        }
        assert!(
            Instant::now() < deadline,
            "reconnecting gw-b never blocked on veto_sync inside replace_vetoes"
        );
        thread::sleep(Duration::from_millis(5));
    }

    assert!(bed.elector.release().expect("release fence"));
    let _ = release_tx.send(());
    sweeper.join().expect("sweeper finished");

    match reconnect_thread.join().expect("reconnect thread finished") {
        Some(controller_frame::Frame::NotLeader(_)) => {}
        other => panic!("expected NotLeader after leadership loss during reconnect: {other:?}"),
    }
    assert!(
        bed.store
            .with_snapshot(|w| w.front().turned_of(id_a).take().is_empty()),
        "rejected reconnect losing leadership on veto_sync must not wake queued ticket"
    );
    assert!(
        bed.store.vetoed(id_b, dead, now),
        "rejected reconnect must not clear standing veto on dead worker"
    );
    let mut counted = 0;
    bed.store
        .with_snapshot(|w| w.front().admission_load_limits(|l| counted += l.workers));
    assert_eq!(counted, 1);
}

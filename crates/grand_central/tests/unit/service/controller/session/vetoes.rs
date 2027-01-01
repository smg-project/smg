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

async fn all_vetoed_session_bed() -> (Bed, Opened, crate::store::GatewayId, WorkerId, Instant) {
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
    (bed, gw_a, id_a, dead, now)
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

    let (bed, _gw_a, id_a, dead, now) = all_vetoed_session_bed().await;
    let sync_fired = Arc::new(AtomicBool::new(false));
    let store = Arc::clone(&bed.store);
    let fired = Arc::clone(&sync_fired);
    seam::on_veto_write(move || {
        fired.store(true, Ordering::SeqCst);
        store.sync_vetoes(None, now);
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
    let (bed, _gw_a, id_a, dead, _now) = all_vetoed_session_bed().await;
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
    assert!(
        bed.shared.gateways.presence(id_b, Instant::now()).is_some(),
        "gw-b seated in table and paused inside restore_hello"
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

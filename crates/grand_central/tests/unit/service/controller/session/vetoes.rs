//! A gateway's vetoes: those a frame sets or lifts, those its hello lists, and their ceilings.

use super::*;

const NO_KIND: &str = "GatewayVeto names no kind: KIND_UNSPECIFIED is not a veto";

/// The frame's arm: a duration sets its kind's veto, `clear` or a zero
/// duration lifts it, and a veto of no kind ends the session by name.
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
    // A kind this build has no name for, lifted by a zero duration.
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

/// A frame that meets a closed fence is not applied: the session ends
/// with its `NotLeader` and the store shows no veto.
#[tokio::test]
async fn a_veto_that_meets_a_closed_fence_is_not_applied() {
    let mut bed = bed(PATIENT).await;
    bed.leads(1);
    let w = worker(&bed.store, "http://a:8000");
    let mut session = open(bed.addr).await;
    session.welcomed(1).await;

    // The lease is given up and no step is published: the frame itself
    // meets the fence.
    assert!(bed.elector.release().expect("the release"));
    session.send(veto(w, 1, MINUTE, false)).await;
    assert_eq!(session.frame().await, not_leader(2, 1, ""));
    assert_eq!(session.status().await, (Code::Aborted, ENDED.to_owned()));
    assert!(!vetoed(&bed, w));
}

/// A gateway's vetoes ride its `Hello` and are held before the
/// `Welcome` leaves. A list that miscounts, or holds a veto of no kind,
/// refuses the `Hello` whole.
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

    // One veto more than a list holds, and one kind more than a worker
    // holds: each is one more than a ceiling of the controller's.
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

    // One veto the controller holds, one on a worker it holds no row
    // for, one with nothing remaining.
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
    // No wait: the veto was held before the Welcome left.
    assert!(vetoed(&bed, w));
}

/// A `Hello` of [`GATEWAY`] that lists `vetoes`, counted right.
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

/// An entry with nothing remaining is no veto: it takes no place among
/// a worker's kinds. A ceiling of kinds that stand and one more that
/// ran out are a list the controller holds.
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

/// A gateway holds a ceiling of vetoes, what its `Hello` lists whole:
/// the frame that would set one more ends the session by name, and
/// nothing of it is written.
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

/// A worker holds a ceiling of kinds for one gateway: the frame that
/// would set one more ends the session by name, and what stands stays.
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

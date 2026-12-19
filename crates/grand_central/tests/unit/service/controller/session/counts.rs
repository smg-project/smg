//! Frames carry a gateway count, zero during the leader's grace period and on `NotLeader`.
//! The next sweep coalesces changes for sessions with `Hello.reads_counts`. A count-only frame
//! requires a change since the session's last frame and a fence still open in its term.

use super::*;

const BRIEF: Duration = Duration::from_millis(1);

/// Start past the leader's grace period so frames carry the gateway count.
async fn counting() -> Bed {
    let mut bed = bed_with(PATIENT, Some((BRIEF, PRESENT_MAX)), None).await;
    bed.leads(1);
    // The table first observes the take on this pass.
    pass(&bed);
    tokio::time::sleep(5 * BRIEF).await;
    bed
}

fn pass(bed: &Bed) -> usize {
    bed.shared.gateways.sweep(Instant::now())
}

/// A gateway counts until swept. Its grace period starts when the table learns the stream
/// ended, which can lag behind the drop.
async fn let_go(bed: &Bed, gone: usize) {
    let passes = async {
        let mut let_go = 0;
        while let_go < gone {
            tokio::time::sleep(2 * BRIEF).await;
            let_go += pass(bed);
        }
        assert_eq!(let_go, gone);
    };
    timeout(Duration::from_secs(20), passes)
        .await
        .expect("the sweep lets the gateway go");
}

/// Model a link that reads counts but has taken no document, so it states no generation.
pub(super) fn reading(name: &str) -> proto::GatewayFrame {
    let mut said = hello(name);
    if let Some(Frame::Hello(hello)) = said.frame.as_mut() {
        hello.reads_counts = true;
    }
    said
}

async fn counted_in(bed: &Bed, name: &'static str, count: u32) -> Opened {
    let mut session = open_as(bed.addr, name).await;
    session.send(reading(name)).await;
    let answer = session.frame().await;
    assert!(
        matches!(answer.frame, Some(controller_frame::Frame::Welcome(_))),
        "a Welcome answers a Hello: {answer:?}"
    );
    assert_eq!(
        (answer.seq, answer.term, answer.gateways),
        (1, 1, Some(count)),
        "{answer:?}"
    );
    session
}

fn count_alone(seq: u64, gateways: u32) -> proto::ControllerFrame {
    proto::ControllerFrame {
        seq,
        term: 1,
        gateways: Some(gateways),
        frame: None,
    }
}

/// A gateway counts itself in `Welcome` once the leader's grace period has elapsed.
#[tokio::test]
async fn a_count_of_gateways_that_moved_is_told_once_a_session_at_the_sweeps_pass() {
    let mut bed = counting().await;
    let mut first = counted_in(&bed, GATEWAY, 1).await;
    let mut second = counted_in(&bed, "gateway-b", 2).await;
    let mut third = counted_in(&bed, "gateway-c", 3).await;

    assert_eq!(pass(&bed), 0);
    assert_eq!(first.frame().await, count_alone(2, 3));
    assert_eq!(second.frame().await, count_alone(2, 3));

    // The third session already saw three in `Welcome`, so its next sequence number is still 2.
    let fourth = counted_in(&bed, "gateway-d", 4).await;
    assert_eq!(pass(&bed), 0);
    assert_eq!(first.frame().await, count_alone(3, 4));
    assert_eq!(second.frame().await, count_alone(3, 4));
    assert_eq!(third.frame().await, count_alone(2, 4));

    drop(fourth);
    let_go(&bed, 1).await;
    assert_eq!(first.frame().await, count_alone(4, 3));
    assert_eq!(second.frame().await, count_alone(4, 3));
    assert_eq!(third.frame().await, count_alone(3, 3));

    // Consecutive sequence numbers rule out a frame for the unchanged count.
    assert_eq!(pass(&bed), 0);
    let _fifth = counted_in(&bed, "gateway-e", 4).await;
    assert_eq!(pass(&bed), 0);
    assert_eq!(first.frame().await, count_alone(5, 4));

    assert!(bed.elector.release().expect("the release"));
    bed.step("", 1);
    assert_eq!(first.frame().await, not_leader(6, 1, ""));
    assert_eq!(first.status().await, (Code::Aborted, ENDED.to_owned()));
}

/// A spec push samples the count when built, even between sweeps.
#[tokio::test]
async fn a_frame_with_a_member_states_the_count_and_the_pass_behind_it_tells_nothing() {
    let bed = counting().await;
    let mut first = counted_in(&bed, GATEWAY, 1).await;
    applied(&bed, &spec(false));
    let push = first.frame().await;
    assert!(
        matches!(push.frame, Some(controller_frame::Frame::Spec(_))),
        "{push:?}"
    );
    assert_eq!((push.seq, push.gateways), (2, Some(1)));

    let _second = counted_in(&bed, "gateway-b", 2).await;
    applied(&bed, &spec(true));
    let push = first.frame().await;
    assert!(
        matches!(push.frame, Some(controller_frame::Frame::Spec(_))),
        "{push:?}"
    );
    assert_eq!((push.seq, push.gateways), (3, Some(2)));
    assert_eq!(pass(&bed), 0);

    let _third = counted_in(&bed, "gateway-c", 3).await;
    assert_eq!(pass(&bed), 0);
    assert_eq!(first.frame().await, count_alone(4, 3));
}

/// Clients predating the count field skip it and read only the term on a frame without a member.
#[tokio::test]
async fn a_session_of_the_older_version_is_stated_the_count_too() {
    let bed = counting().await;
    let mut session = open(bed.addr).await;
    let mut offered = reading(GATEWAY);
    if let Some(Frame::Hello(hello)) = offered.frame.as_mut() {
        (hello.protocol_min, hello.protocol_max) = (PROTOCOL_FLOOR, PROTOCOL_FLOOR);
    }
    session.send(offered).await;
    let welcome = session.frame().await;
    let Some(controller_frame::Frame::Welcome(welcomed)) = &welcome.frame else {
        panic!("a Welcome answers a Hello: {welcome:?}");
    };
    assert_eq!(
        (welcomed.protocol, welcome.gateways),
        (PROTOCOL_FLOOR, Some(1))
    );

    let _second = counted_in(&bed, "gateway-b", 2).await;
    assert_eq!(pass(&bed), 0);
    assert_eq!(session.frame().await, count_alone(2, 2));
}

/// Zero in `Welcome` signals count support. Gateways keep any prior count while the table fills.
#[tokio::test]
async fn a_leader_states_no_count_for_one_grace_period_behind_its_take() {
    let mut bed = bed(PATIENT).await;
    let before = Instant::now();
    bed.leads(1);
    let mut session = open(bed.addr).await;
    session.send(reading(GATEWAY)).await;
    let welcome = session.frame().await;
    assert_eq!((welcome.seq, welcome.gateways), (1, Some(0)), "{welcome:?}");

    // The table observes the take at `Hello`, after `before`, so `inside` is within grace.
    let inside = before + GRACE_PERIOD - Duration::from_millis(1);
    assert_eq!(bed.shared.gateways.sweep(inside), 0);
    assert_eq!(bed.shared.gateways.stated(), 0);
    assert_eq!(bed.shared.gateways.sweep(Instant::now() + GRACE_PERIOD), 0);
    assert_eq!(session.frame().await, count_alone(2, 1));
}

/// A session woken by a count change checks the fence before sending the count.
#[tokio::test]
async fn a_pass_under_a_later_term_ends_the_session_and_tells_it_no_count() {
    let mut bed = counting().await;
    let mut session = counted_in(&bed, GATEWAY, 1).await;

    // Without a published step, the sweep wake is the session's first notice of the new term.
    assert!(bed.elector.release().expect("the release"));
    let taken = bed.elector.tick(Instant::now()).expect("the take");
    assert_eq!(taken, TickOutcome::Acquired { term: 2 });
    assert_eq!(pass(&bed), 0);
    assert_eq!(
        session.status().await,
        (
            Code::Aborted,
            "this controller leads under term 2 now and welcomed the session under term 1: say Hello again"
                .to_owned()
        )
    );
}

/// The reference client opts out because unread count frames after `Welcome` could fill its window.
#[tokio::test]
async fn a_session_that_says_no_word_is_told_no_count_and_its_reports_run() {
    let bed = counting().await;
    let gateway = told(GATEWAY).gateway();
    let store = Arc::clone(&bed.store);
    store.set_term(1);
    let issued = lease(gateway, 1, Instant::now());
    store.issue(issued).expect("a lease");

    // Older links may state a generation without opting in to count updates.
    let mut silent = open_as(bed.addr, GATEWAY).await;
    let mut older = hello(GATEWAY);
    if let Some(Frame::Hello(hello)) = older.frame.as_mut() {
        hello.generation = 7;
    }
    silent.send(older).await;
    let welcome = silent.frame().await;
    assert_eq!((welcome.seq, welcome.gateways), (1, Some(1)), "{welcome:?}");

    let mut second = counted_in(&bed, "gateway-b", 2).await;
    assert_eq!(pass(&bed), 0);
    let _third = counted_in(&bed, "gateway-c", 3).await;
    assert_eq!(pass(&bed), 0);
    assert_eq!(second.frame().await, count_alone(2, 3));

    // The silent session still gets the count on frames with a member.
    applied(&bed, &spec(false));
    let push = silent.frame().await;
    let Some(controller_frame::Frame::Spec(pushed)) = &push.frame else {
        panic!("a push: {push:?}");
    };
    assert_eq!((push.seq, push.gateways), (2, Some(3)));
    // Read the push before admitting another gateway so the next change needs its own frame.
    let told_push = second.frame().await;
    assert!(
        matches!(told_push.frame, Some(controller_frame::Frame::Spec(_))),
        "{told_push:?}"
    );
    assert_eq!((told_push.seq, told_push.gateways), (3, Some(3)));

    // Acknowledging a spec does not opt a session into count updates.
    let ack = proto::SpecAck {
        generation: pushed.generation,
        accepted: true,
        error: String::new(),
    };
    silent.send(frame(0, Some(Frame::SpecAck(ack)))).await;
    let _fourth = counted_in(&bed, "gateway-d", 4).await;
    assert_eq!(pass(&bed), 0);
    assert_eq!(second.frame().await, count_alone(4, 4));
    applied(&bed, &spec(true));
    let next = silent.frame().await;
    assert!(
        matches!(next.frame, Some(controller_frame::Frame::Spec(_))),
        "{next:?}"
    );
    assert_eq!((next.seq, next.gateways), (3, Some(4)));

    // The refusal of the second `Hello` shows the session survived the preceding report.
    let report = frame(1, Some(Frame::Dispatched(a_dispatched(1))));
    silent.send(report).await;
    silent.send(hello(GATEWAY)).await;
    assert_eq!(silent.status().await.0, Code::FailedPrecondition);
    let state = MemoryStore::get(&store, gateway, LeaseId(1)).map(|record| record.state);
    assert!(
        matches!(state, Some(LeaseState::Dispatched { .. })),
        "{state:?}"
    );
}

/// Two gateways distinguish a pushed count from the one host a link assumes without a controller.
#[cfg(feature = "follower")]
#[tokio::test]
async fn a_fresh_link_is_told_the_first_count_under_a_controller_with_no_document() {
    use tonic::transport::Endpoint;

    use crate::service::client::Link;

    let mut bed = bed(PATIENT).await;
    bed.leads(1);
    let endpoint = Endpoint::from_shared(format!("http://{}", bed.addr)).expect("a URI");
    let link = Box::pin(Link::connect(endpoint, GATEWAY))
        .await
        .expect("the link's session opens");
    assert_eq!(link.welcome().generation, 0, "no document stands");
    let mut counts = link.gateways();
    assert_eq!(
        *counts.borrow_and_update(),
        0,
        "the Welcome states no count"
    );

    let mut second = open_as(bed.addr, "gateway-b").await;
    second.send(reading("gateway-b")).await;
    let welcome = second.frame().await;
    assert_eq!((welcome.seq, welcome.gateways), (1, Some(0)), "{welcome:?}");

    assert_eq!(bed.shared.gateways.sweep(Instant::now() + GRACE_PERIOD), 0);
    assert_eq!(second.frame().await, count_alone(2, 2));
    let told = timeout(Duration::from_secs(20), counts.wait_for(|held| *held == 2));
    let held = told.await.expect("a count within 20 s").map(|held| *held);
    assert_eq!(held.ok(), Some(2));
}

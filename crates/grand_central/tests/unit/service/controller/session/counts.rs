//! The count of gateways that each frame of a session states, and the frame
//! with no member that tells a count that moved.

use super::*;

/// A grace period that a case waits out.
const BRIEF: Duration = Duration::from_millis(1);

/// A bed that leads under term 1 and whose table read the take longer ago
/// than its grace period, which is [`BRIEF`]: its frames state a count.
async fn counting() -> Bed {
    let mut bed = bed_with(PATIENT, Some((BRIEF, PRESENT_MAX)), None).await;
    bed.leads(1);
    // The table reads the take at this pass, and the period behind it runs
    // out.
    pass(&bed);
    tokio::time::sleep(5 * BRIEF).await;
    bed
}

/// One pass of the sweep, at this instant.
fn pass(bed: &Bed) -> usize {
    bed.shared.gateways.sweep(Instant::now())
}

/// Passes of the sweep until they let `gone` gateways go: the table hears
/// the end of a dropped stream a little behind the drop, and the gateway's
/// grace period runs from there.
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

/// The `Hello` of a gateway that reads its counts, as a link's says
/// (`Hello.reads_counts`): its session is told each count that moves. It
/// states no generation, as a link that took no document states none.
fn reading(name: &str) -> proto::GatewayFrame {
    let mut said = hello(name);
    if let Some(Frame::Hello(hello)) = said.frame.as_mut() {
        hello.reads_counts = true;
    }
    said
}

/// The session of the gateway `name`, welcomed under term 1: its `Welcome`
/// is the session's first frame, and states `count` gateways. Its `Hello`
/// says that its gateway reads its counts ([`reading`]).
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

/// The frame with no member that states `gateways`, numbered `seq` under
/// term 1.
fn count_alone(seq: u64, gateways: u32) -> proto::ControllerFrame {
    proto::ControllerFrame {
        seq,
        term: 1,
        gateways: Some(gateways),
        frame: None,
    }
}

/// A `Welcome` states how many gateways are present, its own among them. A
/// gateway that comes moves the count, and the sessions that stand are
/// told at the sweep's next pass and not before: one frame with no member
/// a session, of the count that stands then, whatever came between two
/// passes. A session whose last frame stated that count is told nothing. A
/// gateway whose stream ended counts until the sweep lets it go, and the
/// count moves at that pass. A pass that finds the count as it stood tells
/// nobody. The `NotLeader` of a replica that leads no more states a count
/// of 0.
#[tokio::test]
async fn a_count_of_gateways_that_moved_is_told_once_a_session_at_the_sweeps_pass() {
    let mut bed = counting().await;
    let mut first = counted_in(&bed, GATEWAY, 1).await;
    let mut second = counted_in(&bed, "gateway-b", 2).await;
    let mut third = counted_in(&bed, "gateway-c", 3).await;

    // Two gateways came behind the first one's Welcome: its session reads
    // one frame, of the count that stands.
    assert_eq!(pass(&bed), 0);
    assert_eq!(first.frame().await, count_alone(2, 3));
    assert_eq!(second.frame().await, count_alone(2, 3));

    // The third's Welcome stated three, so that pass told it nothing: the
    // next pass's frame is its second.
    let fourth = counted_in(&bed, "gateway-d", 4).await;
    assert_eq!(pass(&bed), 0);
    assert_eq!(first.frame().await, count_alone(3, 4));
    assert_eq!(second.frame().await, count_alone(3, 4));
    assert_eq!(third.frame().await, count_alone(2, 4));

    // The fourth's stream ends: it counts until the sweep lets it go, one
    // grace period later.
    drop(fourth);
    let_go(&bed, 1).await;
    assert_eq!(first.frame().await, count_alone(4, 3));
    assert_eq!(second.frame().await, count_alone(4, 3));
    assert_eq!(third.frame().await, count_alone(3, 3));

    // A pass that finds the count as it stood tells nobody: the frame of
    // the next count that moves is numbered next.
    assert_eq!(pass(&bed), 0);
    let _fifth = counted_in(&bed, "gateway-e", 4).await;
    assert_eq!(pass(&bed), 0);
    assert_eq!(first.frame().await, count_alone(5, 4));

    assert!(bed.elector.release().expect("the release"));
    bed.step("", 1);
    assert_eq!(first.frame().await, not_leader(6, 1, ""));
    assert_eq!(first.status().await, (Code::Aborted, ENDED.to_owned()));
}

/// A frame with a member states the count as it stands where the frame is
/// made, ahead of the sweep's pass. So that pass tells its session
/// nothing: the frame of the next count that moves is numbered next.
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

    // A second gateway comes, and a generation enters ahead of the pass:
    // its push states two.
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

/// A session of the older protocol version is stated the count as any
/// session is: by its `Welcome`, and by a frame with no member at the pass
/// that finds the count moved, where its `Hello` says that its gateway
/// reads its counts. A build of that age reads past the count, and reads
/// the term alone of a frame with no member.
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

/// A leader states no count for one grace period behind its take: its
/// table fills one `Hello` at a time, and the count that the leader before
/// it told stands with each gateway meanwhile. A session welcomed inside
/// the period is stated a count of 0, by its `Welcome` and by a pass
/// inside the period. The `Welcome` writes that 0 on its frame: a gateway
/// reads there that its controller states a count, and awaits it. The
/// first pass behind the period tells the count, in a frame with no
/// member.
#[tokio::test]
async fn a_leader_states_no_count_for_one_grace_period_behind_its_take() {
    let mut bed = bed(PATIENT).await;
    let before = Instant::now();
    bed.leads(1);
    let mut session = open(bed.addr).await;
    session.send(reading(GATEWAY)).await;
    let welcome = session.frame().await;
    assert_eq!((welcome.seq, welcome.gateways), (1, Some(0)), "{welcome:?}");

    // The table read the take at the Hello, behind `before`: this pass is
    // inside the period, and the next one is past it.
    let inside = before + GRACE_PERIOD - Duration::from_millis(1);
    assert_eq!(bed.shared.gateways.sweep(inside), 0);
    assert_eq!(bed.shared.gateways.stated(), 0);
    assert_eq!(bed.shared.gateways.sweep(Instant::now() + GRACE_PERIOD), 0);
    assert_eq!(session.frame().await, count_alone(2, 1));
}

/// A pass of the sweep that finds the count moved wakes each session whose
/// gateway reads its counts, and the session asks the fence first. Under a
/// later term it ends as at an election's step, and is told no count: the
/// term's own first period states none.
#[tokio::test]
async fn a_pass_under_a_later_term_ends_the_session_and_tells_it_no_count() {
    let mut bed = counting().await;
    let mut session = counted_in(&bed, GATEWAY, 1).await;

    // The lease is given up and taken again, and no step is published:
    // the pass's wake is the session's first word of the take.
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

/// A session whose `Hello` says no word of reading counts is told no count
/// that moved, whatever else it says. The reference client of any build
/// says none, and reads no frame behind its `Welcome`. A link of a build
/// before the word says none either, though it states a generation and
/// answers each push: neither stands for the word. So no frame of a count
/// fills such a client's window, and its reports are applied on. A frame
/// with a member states the count to it, as to any session.
#[tokio::test]
async fn a_session_that_says_no_word_is_told_no_count_and_its_reports_run() {
    let bed = counting().await;
    let gateway = told(GATEWAY).gateway();
    let store = Arc::clone(&bed.store);
    store.set_term(1);
    let issued = lease(gateway, 1, Instant::now());
    store.issue(issued).expect("a lease");

    // The Hello of a build before the word: it states the generation that
    // its holder took, and no word of reading counts.
    let mut silent = open_as(bed.addr, GATEWAY).await;
    let mut older = hello(GATEWAY);
    if let Some(Frame::Hello(hello)) = older.frame.as_mut() {
        hello.generation = 7;
    }
    silent.send(older).await;
    let welcome = silent.frame().await;
    assert_eq!((welcome.seq, welcome.gateways), (1, Some(1)), "{welcome:?}");

    // Two gateways come, a pass behind each: the count moved twice, and a
    // session whose gateway reads its counts is told so.
    let mut second = counted_in(&bed, "gateway-b", 2).await;
    assert_eq!(pass(&bed), 0);
    let _third = counted_in(&bed, "gateway-c", 3).await;
    assert_eq!(pass(&bed), 0);
    assert_eq!(second.frame().await, count_alone(2, 3));

    // The silent session's second frame is the push of a document that
    // enters: no frame of a count came ahead of it, and it states the
    // count.
    applied(&bed, &spec(false));
    let push = silent.frame().await;
    let Some(controller_frame::Frame::Spec(pushed)) = &push.frame else {
        panic!("a push: {push:?}");
    };
    assert_eq!((push.seq, push.gateways), (2, Some(3)));
    // The reading session's push is read here, ahead of the next gateway:
    // it states the count that stands now, and the session owes a frame
    // for the next one that moves.
    let told_push = second.frame().await;
    assert!(
        matches!(told_push.frame, Some(controller_frame::Frame::Spec(_))),
        "{told_push:?}"
    );
    assert_eq!((told_push.seq, told_push.gateways), (3, Some(3)));

    // Its answer to the push stands for no word: a gateway comes behind
    // it, and the pass tells the reading session alone.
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

    // Its report is applied behind all of that. A second Hello is refused
    // by name: the report ahead of it was read, and ended no session.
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

/// A link that starts fresh under a controller that holds no document is
/// told the first count behind the leader's first grace period. Its
/// `Hello` states no generation, no document is pushed to it and it sends
/// no answer: its `Hello` says that it reads its counts, and that word
/// alone has its session told. The `Welcome` inside the period states no
/// count, and the link holds none until the pass behind the period. A
/// second gateway stands beside it: the count told is two, which no link
/// holds by itself, since one that hears no controller holds one host.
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

    // A second gateway comes inside the period, and is stated no count
    // either.
    let mut second = open_as(bed.addr, "gateway-b").await;
    second.send(reading("gateway-b")).await;
    let welcome = second.frame().await;
    assert_eq!((welcome.seq, welcome.gateways), (1, Some(0)), "{welcome:?}");

    // The pass behind the period finds the count moved from none to two,
    // and tells each session by a frame with no member.
    assert_eq!(bed.shared.gateways.sweep(Instant::now() + GRACE_PERIOD), 0);
    assert_eq!(second.frame().await, count_alone(2, 2));
    let told = timeout(Duration::from_secs(20), counts.wait_for(|held| *held == 2));
    let held = told.await.expect("a count within 20 s").map(|held| *held);
    assert_eq!(held.ok(), Some(2));
}

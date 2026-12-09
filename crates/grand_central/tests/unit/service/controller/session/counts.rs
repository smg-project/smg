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

/// The session of the gateway `name`, welcomed under term 1: its `Welcome`
/// is the session's first frame, and states `count` gateways.
async fn counted_in(bed: &Bed, name: &'static str, count: u32) -> Opened {
    let mut session = open_as(bed.addr, name).await;
    session.send(hello(name)).await;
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
/// that finds the count moved. A build of that age reads past the count,
/// and reads the term alone of a frame with no member.
#[tokio::test]
async fn a_session_of_the_older_version_is_stated_the_count_too() {
    let bed = counting().await;
    let mut session = open(bed.addr).await;
    let mut offered = hello(GATEWAY);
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
    session.send(hello(GATEWAY)).await;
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

/// A pass of the sweep that finds the count moved wakes each session, and
/// the session asks the fence first. Under a later term it ends as at an
/// election's step, and is told no count: the term's own first period
/// states none.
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

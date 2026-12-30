use super::{block_sizes::sizes_told, *};
use crate::{
    service::controller::gateways::SessionPlace, worker_host::tests::block_size_of_record,
};

const BRIEF: Duration = Duration::from_millis(1);

async fn counting() -> Bed {
    let mut bed = bed_with(PATIENT, Some((BRIEF, PRESENT_MAX)), None).await;
    bed.leads(1);
    pass(&bed);
    tokio::time::sleep(5 * BRIEF).await;
    bed
}

fn pass(bed: &Bed) -> usize {
    bed.shared.gateways.sweep(Instant::now())
}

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

    assert_eq!(pass(&bed), 0);
    let _fifth = counted_in(&bed, "gateway-e", 4).await;
    assert_eq!(pass(&bed), 0);
    assert_eq!(first.frame().await, count_alone(5, 4));

    assert!(bed.elector.release().expect("the release"));
    bed.step("", 1);
    assert_eq!(first.frame().await, not_leader(6, 1, ""));
    assert_eq!(first.status().await, (Code::Aborted, ENDED.to_owned()));
}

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

fn seated(bed: &Bed, count: u32) -> SessionPlace {
    let name = format!("gateway-{count}");
    let gateways = &bed.shared.gateways;
    let seat = gateways.welcome(told(&name).gateway(), &name, 1, Instant::now());
    let seat = seat.expect("the table takes the Hello");
    assert_eq!(gateways.stated(), count);
    seat
}

fn size_told(seq: u64, gateways: u32, size: u32) -> proto::ControllerFrame {
    proto::ControllerFrame {
        gateways: Some(gateways),
        ..sizes_told(seq, &[("model-a", size)])
    }
}

#[tokio::test]
async fn sizes_told_ahead_of_a_moved_count_state_it_and_it_is_told_no_more() {
    let mut bed = counting().await;
    let tables = bed.shared.objects.kv_tables().expect("KV tables");
    let mut first = counted_in(&bed, GATEWAY, 1).await;

    // This pass also spends the wake that the first Hello left for the count, so the next one wakes
    // the session for a size alone. With no await behind it, the count moves ahead of the session.
    block_size_of_record(&tables, "model-a", Some(64));
    assert_eq!(pass(&bed), 0);
    assert_eq!(first.frame().await, size_told(2, 1, 64));
    block_size_of_record(&tables, "model-a", Some(128));
    assert_eq!(pass(&bed), 0);
    let _second = seated(&bed, 2);
    assert_eq!(first.frame().await, size_told(3, 2, 128));

    // The count's own pass finds it told; the third Hello gives the session time to run.
    assert_eq!(pass(&bed), 0);
    let _third = counted_in(&bed, "gateway-c", 3).await;
    assert!(bed.elector.release().expect("the release"));
    bed.step("", 1);
    assert_eq!(first.frame().await, not_leader(4, 1, ""));
}

/// One pass wakes a session for both, and which goes first is chance: the rounds end once each did.
/// The contract has no count alone where the sizes are due too: here it is let pass, not asked for.
#[tokio::test]
async fn a_count_and_a_block_size_that_move_in_one_pass_are_both_told_once() {
    let mut bed = counting().await;
    let tables = bed.shared.objects.kv_tables().expect("KV tables");
    let mut first = counted_in(&bed, GATEWAY, 1).await;
    let (mut seq, mut seats, mut orders) = (1, Vec::new(), [false; 2]);
    for count in 2..=200 {
        seats.push(seated(&bed, count));
        block_size_of_record(&tables, "model-a", Some(count));
        assert_eq!(pass(&bed), 0);

        seq += 1;
        let mut told = first.frame().await;
        let alone = told == count_alone(seq, count);
        if alone {
            seq += 1;
            told = first.frame().await;
        }
        assert_eq!(told, size_told(seq, count, count));
        orders[usize::from(alone)] = true;
        if orders == [true; 2] {
            break;
        }
    }

    assert!(bed.elector.release().expect("the release"));
    bed.step("", 1);
    assert_eq!(first.frame().await, not_leader(seq + 1, 1, ""));
}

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

#[tokio::test]
async fn a_session_that_says_no_word_is_told_no_count_and_its_reports_run() {
    let bed = counting().await;
    let gateway = told(GATEWAY).gateway();
    let store = Arc::clone(&bed.store);
    store.set_term(1);
    let issued = lease(gateway, 1, Instant::now());
    store.issue(issued).expect("a lease");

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

#[cfg(feature = "follower")]
#[tokio::test]
async fn a_fresh_link_is_told_the_first_count_under_a_controller_with_no_document() {
    use tonic::transport::Endpoint;

    use crate::service::client::Link;

    let mut bed = bed_with(PATIENT, Some((LONG_GRACE, PRESENT_MAX)), None).await;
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

    assert_eq!(bed.shared.gateways.sweep(Instant::now() + LONG_GRACE), 0);
    assert_eq!(second.frame().await, count_alone(2, 2));
    let told = timeout(Duration::from_secs(20), counts.wait_for(|held| *held == 2));
    let held = told.await.expect("a count within 20 s").map(|held| *held);
    assert_eq!(held.ok(), Some(2));
}

use std::task::Wake;

use super::{super::spec_push, block_sizes::sizes_told, *};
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
        serving_window: Some(0),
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

/// A session polled by hand, behind its Welcome.
fn driven(bed: &Bed, protocol: u32) -> Driven {
    let mut session = Driven::over(&bed.shared);
    let mut said = reading(GATEWAY);
    if let Some(Frame::Hello(hello)) = said.frame.as_mut() {
        (hello.protocol_min, hello.protocol_max) = (protocol, protocol);
    }
    session.hand(&said);
    match session.poll() {
        Poll::Ready(Some(Ok(welcome))) => assert_eq!(welcome.seq, 1, "{welcome:?}"),
        other => panic!("a Welcome: {other:?}"),
    }
    assert!(session.poll().is_pending());
    session
}

/// A session takes its wakes in a random order. A spec's comes behind the count's in one round of
/// seven, each other kind's more often.
#[tokio::test]
async fn a_moved_count_is_told_by_the_frame_that_is_due_and_not_alone() {
    use controller_frame::Frame::{Preempt, Spec, Turns};

    for kind in ["sizes", "spec", "turn", "named"] {
        let bed = counting().await;
        let tables = bed.shared.objects.kv_tables().expect("KV tables");
        let turns = bed.shared.turned_of(told(GATEWAY).gateway());
        let mut session = driven(&bed, PROTOCOL_VERSION);
        let mut seats = Vec::new();
        for count in 2..=100 {
            seats.push(seated(&bed, count));
            let id = u64::from(count);
            let mut due = count_alone(id, count);
            due.frame = match kind {
                "sizes" => {
                    block_size_of_record(&tables, "model-a", Some(count));
                    size_told(id, count, count).frame
                }
                "spec" => {
                    applied(&bed, &spec(count % 2 == 0));
                    let document = bed.shared.generations.document(0);
                    Some(Spec(spec_push(document.expect("a document stands"))))
                }
                "turn" => {
                    turns.tell(id);
                    Some(Turns(proto::Turns { tickets: vec![id] }))
                }
                _ => {
                    assert!(turns.tell_named(id));
                    let (lease_id, reason) = (id, String::new());
                    Some(Preempt(proto::Preempt { lease_id, reason }))
                }
            };
            assert_eq!(pass(&bed), 0);
            match session.poll() {
                Poll::Ready(Some(Ok(told))) => assert_eq!(told, due, "{kind}"),
                other => panic!("{kind}, count {count}: {other:?}"),
            }
            assert!(session.poll().is_pending(), "{kind}, count {count}: once");
            // The runtime bounds what a test polls between two awaits.
            tokio::task::yield_now().await;
        }
    }
}

/// The pass wakes a session for sizes that its Welcome stated, too: no frame of them is due.
#[tokio::test]
async fn a_count_goes_alone_where_the_welcome_told_the_sizes() {
    for round in 0..8 {
        let bed = counting().await;
        let tables = bed.shared.objects.kv_tables().expect("KV tables");
        block_size_of_record(&tables, "model-a", Some(64));
        let mut session = driven(&bed, PROTOCOL_VERSION);
        let _second = seated(&bed, 2);
        assert_eq!(pass(&bed), 0);
        match session.poll() {
            Poll::Ready(Some(Ok(told))) => assert_eq!(told, count_alone(2, 2)),
            other => panic!("round {round}: {other:?}"),
        }
        assert!(session.poll().is_pending());
    }
}

/// Runs its session inside each wake, as another thread would.
struct AtWake {
    session: Mutex<Option<Driven>>,
    told: Mutex<Vec<proto::ControllerFrame>>,
}

impl Wake for AtWake {
    fn wake(self: Arc<Self>) {
        let waker = Waker::from(Arc::clone(&self));
        // A send inside the poll wakes this too: the poll that runs takes what it sent.
        let Some(mut held) = self.session.try_lock() else {
            return;
        };
        let Some(session) = held.as_mut() else {
            return;
        };
        let mut frames = Pin::new(&mut session.answers);
        while let Poll::Ready(Some(told)) =
            frames.as_mut().poll_next(&mut Context::from_waker(&waker))
        {
            self.told.lock().push(told.expect("a frame, not a status"));
        }
    }
}

#[tokio::test]
async fn a_session_that_runs_inside_the_pass_is_told_the_count_with_the_sizes() {
    let bed = counting().await;
    let tables = bed.shared.objects.kv_tables().expect("KV tables");
    let session = Arc::new(AtWake {
        session: Mutex::new(Some(driven(&bed, PROTOCOL_VERSION))),
        told: Mutex::default(),
    });
    Arc::clone(&session).wake();
    assert!(session.told.lock().is_empty());

    let moves = bed.shared.gateways.counts();
    let before = *moves.borrow();
    let _second = seated(&bed, 2);
    block_size_of_record(&tables, "model-a", Some(64));
    assert_eq!(pass(&bed), 0);
    assert_eq!(*session.told.lock(), [size_told(2, 2, 64)]);
    assert_eq!(*moves.borrow(), before + 1, "passes that found it moved");
    // The session keeps its waker, which keeps the session.
    let ended = session.session.lock().take();
    drop(ended);
    assert_eq!(Arc::strong_count(&session), 1, "its waker went with it");
}

fn replace(bed: &Bed) -> SessionPlace {
    let gateway = told(GATEWAY).gateway();
    let newer = bed
        .shared
        .gateways
        .welcome(gateway, GATEWAY, 1, Instant::now());
    newer.expect("a seat")
}

/// The count's wake comes first in four rounds of seven. The older protocol's session has no list.
#[tokio::test]
async fn a_replaced_session_that_a_count_wakes_tells_nothing_and_leaves_what_is_listed() {
    for protocol in [PROTOCOL_FLOOR, PROTOCOL_VERSION] {
        let bed = counting().await;
        let turns = bed.shared.turned_of(told(GATEWAY).gateway());
        let mut seats = Vec::new();
        for count in 2..=40 {
            let mut session = driven(&bed, protocol);
            seats.extend([replace(&bed), seated(&bed, count)]);
            turns.tell(7);
            assert!(turns.tell_named(41));
            assert_eq!(pass(&bed), 0);
            match session.poll() {
                Poll::Ready(Some(Err(ended))) => assert_eq!(ended.code(), Code::Aborted),
                other => panic!("protocol {protocol}, count {count}: {other:?}"),
            }
            assert_eq!((turns.take(), turns.take_named()), (vec![7], vec![41]));
            tokio::task::yield_now().await;
        }
    }
}

/// Of 4,097 turns, or of twenty leases, the fifth frame waits: the stream has room for four.
#[tokio::test]
async fn a_session_replaced_as_a_frame_waits_for_room_leaves_the_leases_behind_it() {
    for (listed, left) in [(4_097, 1..=20), (0, 6..=20)] {
        for moves in [false, true] {
            let bed = counting().await;
            let turns = bed.shared.turned_of(told(GATEWAY).gateway());
            let mut session = driven(&bed, PROTOCOL_VERSION);
            let _second = moves.then(|| seated(&bed, 2));
            (0..listed).for_each(|id| turns.tell(id));
            assert!((1..=20).all(|lease| turns.tell_named(lease)));
            let spare_wake = turns.told();
            spare_wake.await;
            assert_eq!(pass(&bed), 0);
            let mut frames = 0;
            let mut newer = None;
            let ended = loop {
                match session.poll() {
                    Poll::Ready(Some(Ok(_))) => frames += 1,
                    Poll::Ready(Some(Err(ended))) => break ended,
                    other => panic!("the replaced stream ends: {other:?}"),
                }
                newer.get_or_insert_with(|| replace(&bed));
            };
            assert_eq!((frames, ended.code()), (5, Code::Aborted));
            let left: Vec<_> = left.clone().collect();
            assert_eq!(turns.take_named(), left, "a count moved: {moves}");
            let woken = timeout(Duration::from_secs(5), turns.told()).await;
            woken.expect("the newer session is woken for them");
        }
    }
}

/// Five named leases are one frame more than the stream has room for: a count that moves behind
/// the last has a pass to come.
#[tokio::test]
async fn a_count_that_moves_as_the_stream_waits_goes_with_the_frame_that_came_due() {
    for round in 0..16 {
        let bed = counting().await;
        let turns = bed.shared.turned_of(told(GATEWAY).gateway());
        let mut session = driven(&bed, PROTOCOL_VERSION);
        let _second = seated(&bed, 2);
        assert!((1..=5).all(|lease| turns.tell_named(lease)));
        assert_eq!(pass(&bed), 0);

        let mut third = None;
        let mut told = Vec::new();
        while let Poll::Ready(Some(Ok(frame))) = session.poll() {
            told.push((frame.gateways, frame.frame.is_some()));
            third.get_or_insert_with(|| {
                turns.tell(9);
                seated(&bed, 3)
            });
        }
        let named = [(Some(2), true); 5];
        assert_eq!(told[..5], named, "round {round}");
        assert_eq!(told[5..], [(Some(3), true)], "round {round}");
    }
}

#[tokio::test]
async fn leases_named_as_fast_as_they_are_read_keep_no_session_past_its_lead() {
    let mut bed = counting().await;
    let turns = bed.shared.turned_of(told(GATEWAY).gateway());
    let mut session = driven(&bed, PROTOCOL_VERSION);
    assert!((1..=5).all(|lease| turns.tell_named(lease)));
    let mut told = Vec::new();
    let ended = loop {
        match session.poll() {
            Poll::Ready(Some(Ok(frame))) => told.push(frame.frame),
            Poll::Ready(Some(Err(ended))) => break ended,
            other => panic!("{} frames, no end: {other:?}", told.len()),
        }
        if told.len() == 1 {
            assert!(bed.elector.release().expect("the release"));
        }
        assert!(turns.tell_named(100));
        assert!(told.len() < 50, "the session does not look at its lead");
    };
    assert_eq!(ended.code(), Code::Aborted);
    let leases = told.iter().filter(|frame| {
        matches!(frame, Some(controller_frame::Frame::Preempt(named)) if named.lease_id <= 5)
    });
    assert_eq!((leases.count(), told.len()), (5, 6), "then a NotLeader");
}

#[tokio::test]
async fn a_named_lease_batch_returns_to_other_wakes_after_its_initial_count() {
    for round in 0..40 {
        let mut bed = bed_with(PATIENT, Some((LONG_GRACE, PRESENT_MAX)), None).await;
        bed.leads(1);
        let turns = bed.shared.turned_of(told(GATEWAY).gateway());
        let mut session = driven(&bed, PROTOCOL_VERSION);
        assert!((1..=5).all(|lease| turns.tell_named(lease)));
        assert!(matches!(
            session.poll(),
            Poll::Ready(Some(Ok(told)))
                if matches!(&told.frame, Some(controller_frame::Frame::Preempt(p)) if p.lease_id == 1)
        ));
        applied(&bed, &spec(false));
        assert!(turns.tell_named(100));
        // Frames 2..=5 finish the initial batch of 5; frame 6 is `Spec` when `entries` wins
        // `select!` ahead of `told` (4 of 7 rounds), never if batch 1 took lease 100 too.
        for id in 2..=5 {
            assert!(matches!(
                session.poll(),
                Poll::Ready(Some(Ok(told)))
                    if matches!(&told.frame, Some(controller_frame::Frame::Preempt(p)) if p.lease_id == id)
            ));
            assert!(turns.tell_named(100 + id));
        }
        match session.poll() {
            Poll::Ready(Some(Ok(told)))
                if matches!(told.frame, Some(controller_frame::Frame::Spec(_))) =>
            {
                return;
            }
            Poll::Ready(Some(Ok(told))) if matches!(&told.frame, Some(controller_frame::Frame::Preempt(p)) if p.lease_id == 100) =>
                {}
            other => panic!("round {round}: {other:?}"),
        }
        tokio::task::yield_now().await;
    }
    panic!("no round of 40 let the due spec ahead of a lease named behind the initial batch");
}

#[tokio::test]
async fn a_spec_of_a_later_term_is_not_told_by_a_session_that_waited_past_its_own() {
    for round in 0..16 {
        let mut bed = counting().await;
        let turns = bed.shared.turned_of(told(GATEWAY).gateway());
        let mut session = driven(&bed, PROTOCOL_VERSION);
        let _second = seated(&bed, 2);
        assert!((1..=5).all(|lease| turns.tell_named(lease)));
        assert_eq!(pass(&bed), 0);
        let mut later = None;
        let mut specs = 0;
        let ended = loop {
            match session.poll() {
                Poll::Ready(Some(Ok(told))) => {
                    specs +=
                        u32::from(matches!(told.frame, Some(controller_frame::Frame::Spec(_))));
                }
                Poll::Ready(Some(Err(ended))) => break ended,
                other => panic!("the session of term 1 ends: {other:?}"),
            }
            later.get_or_insert_with(|| {
                assert!(bed.elector.release().expect("the release"));
                let taken = bed.elector.tick(Instant::now()).expect("the take");
                assert_eq!(taken, TickOutcome::Acquired { term: 2 });
                applied(&bed, &spec(false));
            });
        };
        assert_eq!((specs, ended.code()), (0, Code::Aborted), "round {round}");
    }
}

#[tokio::test]
async fn a_dropped_backpressured_stream_leaves_its_named_leases_for_the_replacement() {
    for drop_first in [true, false] {
        let mut bed = bed_with(PATIENT, Some((LONG_GRACE, PRESENT_MAX)), None).await;
        bed.leads(1);
        let turns = bed.shared.turned_of(told(GATEWAY).gateway());
        let mut first = driven(&bed, PROTOCOL_VERSION);
        assert!((1..=20).all(|lease| turns.tell_named(lease)));
        let spare_wake = turns.told();
        spare_wake.await;
        assert!(matches!(
            first.poll(),
            Poll::Ready(Some(Ok(told)))
                if matches!(&told.frame, Some(controller_frame::Frame::Preempt(p)) if p.lease_id == 1)
        ));
        let mut first = Some(first);
        if drop_first {
            first.take();
        }
        let mut next = Driven::over(&bed.shared);
        next.hand(&reading(GATEWAY));
        assert!(matches!(next.poll(), Poll::Ready(Some(Ok(w))) if w.seq == 1));
        first.take();
        let mut got = Vec::new();
        while let Poll::Ready(Some(Ok(told))) = next.poll() {
            if let Some(controller_frame::Frame::Preempt(named)) = told.frame {
                got.push(named.lease_id);
            }
        }
        assert!(next.poll().is_pending());
        assert_eq!(got, (6..=20).collect::<Vec<_>>(), "drop_first={drop_first}");
    }
}

#[tokio::test]
async fn no_preempt_leaves_under_an_expired_term_after_waiting_for_room() {
    for (listed, moves) in [(4_097, false), (4_097, true), (0, false), (0, true)] {
        let rounds = if moves { 12 } else { 1 };
        for round in 0..rounds {
            let mut bed = counting().await;
            let turns = bed.shared.turned_of(told(GATEWAY).gateway());
            let mut session = driven(&bed, PROTOCOL_VERSION);
            let _second = moves.then(|| seated(&bed, 2));
            if listed > 0 {
                (0..listed).for_each(|id| turns.tell(id));
            } else {
                assert!((1..=20).all(|lease| turns.tell_named(lease)));
            }
            if moves {
                assert_eq!(pass(&bed), 0);
            }
            let mut later = None;
            let mut preempts = Vec::new();
            let ended = loop {
                match session.poll() {
                    Poll::Ready(Some(Ok(told))) => {
                        if let Some(controller_frame::Frame::Preempt(named)) = told.frame {
                            preempts.push(named.lease_id);
                        }
                    }
                    Poll::Ready(Some(Err(ended))) => break ended,
                    other => panic!("listed={listed} moves={moves} round={round}: {other:?}"),
                }
                later.get_or_insert_with(|| {
                    assert!(bed.elector.release().expect("the release"));
                    let taken = bed.elector.tick(Instant::now()).expect("the take");
                    assert_eq!(taken, TickOutcome::Acquired { term: 2 });
                    if listed > 0 {
                        assert!(turns.tell_named(5_000));
                    }
                });
            };
            let expected: Vec<_> = if listed > 0 {
                Vec::new()
            } else {
                (1..=5).collect()
            };
            assert_eq!(
                (preempts, ended.code()),
                (expected, Code::Aborted),
                "listed={listed} moves={moves} round={round}"
            );
            let left: Vec<_> = if listed > 0 {
                vec![5_000]
            } else {
                (6..=20).collect()
            };
            assert_eq!(turns.take_named(), left, "listed={listed} moves={moves}");
        }
    }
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
    let mut counts = link.serving_bounds();
    assert_eq!(
        counts.borrow_and_update().0,
        0,
        "the Welcome states no count"
    );

    let mut second = open_as(bed.addr, "gateway-b").await;
    second.send(reading("gateway-b")).await;
    let welcome = second.frame().await;
    assert_eq!((welcome.seq, welcome.gateways), (1, Some(0)), "{welcome:?}");

    assert_eq!(bed.shared.gateways.sweep(Instant::now() + LONG_GRACE), 0);
    assert_eq!(second.frame().await, count_alone(2, 2));
    let told = timeout(Duration::from_secs(30), counts.wait_for(|held| held.0 == 2));
    let held = told.await.expect("a count within 30 s").map(|held| held.0);
    assert_eq!(held.ok(), Some(2));
}

#[tokio::test]
async fn serving_window_publishes_single_model_and_clears_on_multi_model_or_holding_spec() {
    use std::collections::BTreeMap;

    use smg_worker::worker::{SchedulerLoadSnapshot, WorkerLoadResponse};

    use crate::{
        engine::view::{Role, WireModes},
        store::{HealthPolicy, Registrant, WorkerFacts},
    };

    let mut bed = bed_with_catalog(
        PATIENT,
        Some((BRIEF, PRESENT_MAX)),
        None,
        crate::stages::StageRegistry::builtin().holding_requests(),
    )
    .await;
    bed.leads(1);
    pass(&bed);
    tokio::time::sleep(5 * BRIEF).await;

    let add_worker = |url: &str, role: Role, model: &str, window: Option<u16>| {
        let mut labels = BTreeMap::new();
        if let Some(w) = window {
            labels.insert("max_running_requests".to_owned(), w.to_string());
        }
        let facts = WorkerFacts {
            key: url.to_owned(),
            engine: url.to_owned(),
            incarnation: 1,
            role,
            wire_modes: WireModes::GRPC,
            models: vec![model.to_owned()],
            dp_size: 1,
            labels,
            health: HealthPolicy {
                probes: false,
                ..HealthPolicy::default()
            },
            ..WorkerFacts::default()
        };
        let id = bed
            .shared
            .objects
            .upsert(&bed.store, facts, Registrant::Control)
            .expect("register worker")
            .id();
        let rev = bed.shared.objects.read_row(id).expect("row").revision;
        bed.shared.objects.connect_row(&bed.store, id, rev);
        id
    };

    let _reg = add_worker("grpc://127.0.0.1:29001", Role::Single, "model-a", Some(100));
    let _dec = add_worker("grpc://127.0.0.1:29002", Role::Decode, "model-a", None);
    let _pref = add_worker(
        "grpc://127.0.0.1:29003",
        Role::Prefill,
        "model-a",
        Some(500),
    );
    let dec_obj = bed
        .shared
        .objects
        .registry()
        .get_by_url("grpc://127.0.0.1:29002")
        .expect("decode worker object");
    dec_obj
        .reported_window()
        .expect("reported window")
        .record_for_term(
            &WorkerLoadResponse {
                dp_rank_count: 1,
                loads: vec![SchedulerLoadSnapshot {
                    max_running_requests: 60,
                    ..Default::default()
                }],
                ..Default::default()
            },
            1,
        );
    assert_eq!(pass(&bed), 0);
    assert_eq!(bed.shared.gateways.current_window(), 160);

    let mut first = open_as(bed.addr, GATEWAY).await;
    first.send(reading(GATEWAY)).await;
    let welcome = first.frame().await;
    assert_eq!(
        (welcome.seq, welcome.gateways, welcome.serving_window),
        (1, Some(1), Some(160))
    );

    // Live load-record move updates serving_window on next sweep.
    dec_obj
        .reported_window()
        .expect("reported window")
        .record_for_term(
            &WorkerLoadResponse {
                dp_rank_count: 1,
                loads: vec![SchedulerLoadSnapshot {
                    max_running_requests: 100,
                    ..Default::default()
                }],
                ..Default::default()
            },
            1,
        );
    let _second = seated(&bed, 2);
    assert_eq!(pass(&bed), 0);
    let moved = first.frame().await;
    assert_eq!(
        (moved.seq, moved.gateways, moved.serving_window, moved.frame),
        (2, Some(2), Some(200), None)
    );

    // Second model clears serving_window to Some(0); removing it restores Some(200).
    let second_model = add_worker("grpc://127.0.0.1:29004", Role::Single, "model-b", Some(100));
    assert_eq!(pass(&bed), 0);
    let multi = first.frame().await;
    assert_eq!((multi.gateways, multi.serving_window), (Some(2), Some(0)));

    let rev = bed
        .shared
        .objects
        .read_row(second_model)
        .expect("row")
        .revision;
    bed.shared
        .objects
        .remove(&bed.store, second_model, rev)
        .expect("remove second model");
    assert_eq!(pass(&bed), 0);
    let restored = first.frame().await;
    assert_eq!(
        (restored.gateways, restored.serving_window),
        (Some(2), Some(200))
    );

    // Holding spec carries serving_window = Some(0) on the SpecPush envelope itself.
    let holding = r#"
apiVersion: smg.policy/v1
generation: 1
profiles:
  p:
    filter: [healthy]
    pick: round-robin
admissions:
  batch:
    load_limits:
      single:
        - limit: 4
          metrics:
            - name: sent.requests
    scheduler:
      retry_after_s: { min: 1, max: 2 }
      queues:
        - priority: -1
          size: 8
          timeout_ms: 30000
bindings:
  - match: { model: "*" }
    profile: p
    admission: batch
"#;
    applied(&bed, holding);
    let push = first.frame().await;
    assert!(matches!(push.frame, Some(controller_frame::Frame::Spec(_))));
    assert_eq!(push.serving_window, Some(0));

    // Reloading to non-holding spec restores serving_window = Some(200) on SpecPush.
    applied(&bed, &spec(false));
    let push = first.frame().await;
    assert!(matches!(push.frame, Some(controller_frame::Frame::Spec(_))));
    assert_eq!(push.serving_window, Some(200));

    // NotLeader omits serving_window so failover preserves the last bound.
    assert!(bed.elector.release().expect("release"));
    bed.step("", 1);
    let nl = first.frame().await;
    assert!(matches!(
        nl.frame,
        Some(controller_frame::Frame::NotLeader(_))
    ));
    assert_eq!(nl.serving_window, None);
}

fn register_ready_worker(bed: &Bed, url: &str, model: &str, window: u16) {
    use std::collections::BTreeMap;

    use crate::{
        engine::view::{Role, WireModes},
        store::{HealthPolicy, Registrant, WorkerFacts},
    };

    let mut labels = BTreeMap::new();
    labels.insert("max_running_requests".to_owned(), window.to_string());
    let facts = WorkerFacts {
        key: url.to_owned(),
        engine: url.to_owned(),
        incarnation: 1,
        role: Role::Single,
        wire_modes: WireModes::GRPC,
        models: vec![model.to_owned()],
        dp_size: 1,
        labels,
        health: HealthPolicy {
            probes: false,
            ..HealthPolicy::default()
        },
        ..WorkerFacts::default()
    };
    let id = bed
        .shared
        .objects
        .upsert(&bed.store, facts, Registrant::Control)
        .expect("register worker")
        .id();
    let rev = bed.shared.objects.read_row(id).expect("row").revision;
    bed.shared.objects.connect_row(&bed.store, id, rev);
}

#[tokio::test]
async fn welcome_on_new_leader_publishes_serving_window_before_first_sweep() {
    let mut bed = bed_with(PATIENT, Some((BRIEF, PRESENT_MAX)), None).await;
    register_ready_worker(&bed, "grpc://127.0.0.1:29101", "model-a", 200);
    bed.leads(1);

    let mut session = open_as(bed.addr, GATEWAY).await;
    session.send(reading(GATEWAY)).await;
    let welcome = session.frame().await;
    assert_eq!(
        (welcome.seq, welcome.term, welcome.serving_window),
        (1, 1, Some(200))
    );
}

#[tokio::test]
async fn welcome_on_reelected_leader_clears_stale_window_after_multi_model_standby_change() {
    let mut bed = bed_with(PATIENT, Some((BRIEF, PRESENT_MAX)), None).await;
    register_ready_worker(&bed, "grpc://127.0.0.1:29102", "model-a", 200);
    bed.leads(1);
    assert_eq!(pass(&bed), 0);
    assert_eq!(bed.shared.gateways.current_window(), 200);

    assert!(bed.elector.release().expect("release"));
    bed.step("", 1);
    register_ready_worker(&bed, "grpc://127.0.0.1:29103", "model-b", 100);
    bed.leads(2);

    let mut session = open_as(bed.addr, GATEWAY).await;
    session.send(reading(GATEWAY)).await;
    let welcome = session.frame().await;
    assert_eq!(
        (welcome.seq, welcome.term, welcome.serving_window),
        (1, 2, Some(0))
    );
}

#[tokio::test]
async fn direct_store_apply_holding_policy_flip_wakes_count_readers_without_spec_push() {
    let mut bed = bed_with_catalog(
        PATIENT,
        Some((BRIEF, PRESENT_MAX)),
        None,
        crate::stages::StageRegistry::builtin().holding_requests(),
    )
    .await;
    let catalog = crate::stages::StageRegistry::builtin().holding_requests();
    register_ready_worker(&bed, "grpc://127.0.0.1:29111", "model-a", 200);
    bed.leads(1);
    assert_eq!(pass(&bed), 0);
    tokio::time::sleep(5 * BRIEF).await;

    let mut session = open_as(bed.addr, GATEWAY).await;
    session.send(reading(GATEWAY)).await;
    let welcome = session.frame().await;
    assert_eq!(
        (welcome.gateways, welcome.serving_window),
        (Some(1), Some(200))
    );
    assert_eq!(pass(&bed), 0);

    let holding_yaml = r#"
apiVersion: smg.policy/v1
generation: 1
profiles:
  p:
    filter: [healthy]
    pick: round-robin
admissions:
  batch:
    load_limits:
      single:
        - limit: 4
          metrics:
            - name: sent.requests
    scheduler:
      retry_after_s: { min: 1, max: 2 }
      queues:
        - priority: -1
          size: 8
          timeout_ms: 30000
bindings:
  - match: { model: "*" }
    profile: p
    admission: batch
"#;
    let holding_doc: PolicySpec = serde_yaml::from_str(holding_yaml).expect("holding doc");
    let holding_applied = AppliedSpec::validate_in(&holding_doc, &catalog, &[]).expect("valid");
    let mut counts_rx = bed.shared.gateways.counts();
    let _ = counts_rx.borrow_and_update();

    // Direct store apply (no spec source / Generations push): sweep must still wake count readers.
    bed.store.apply(holding_applied).expect("apply holding");
    assert_eq!(pass(&bed), 0);
    assert_eq!(
        counts_rx.has_changed().ok(),
        Some(true),
        "holding flip must wake count readers even with raw window unchanged"
    );
    let _ = counts_rx.borrow_and_update();
    let masked = session.frame().await;
    assert_eq!((masked.serving_window, masked.frame), (Some(0), None));

    // Flipping back to a non-holding policy directly on store wakes count readers back to 200.
    let mut plain_doc: PolicySpec = serde_yaml::from_str(&spec(false)).expect("plain doc");
    plain_doc.generation = 2;
    let plain_applied = AppliedSpec::validate_in(&plain_doc, &catalog, &[]).expect("valid");
    bed.store.apply(plain_applied).expect("apply non-holding");
    assert_eq!(pass(&bed), 0);
    assert_eq!(
        counts_rx.has_changed().ok(),
        Some(true),
        "unmasking flip must wake count readers even with raw window unchanged"
    );
    let unmasked = session.frame().await;
    assert_eq!((unmasked.serving_window, unmasked.frame), (Some(200), None));
}

#[tokio::test]
async fn reelected_leader_clears_load_derived_window_while_preserving_fixed_labels() {
    use smg_worker::worker::{SchedulerLoadSnapshot, WorkerLoadResponse};

    use crate::{
        engine::view::{Role, WireModes},
        store::{HealthPolicy, Registrant, WorkerFacts},
    };

    let mut bed = bed_with(PATIENT, Some((BRIEF, PRESENT_MAX)), None).await;
    let unlabelled_url = "grpc://127.0.0.1:29121";
    let unlabelled_facts = WorkerFacts {
        key: unlabelled_url.to_owned(),
        engine: unlabelled_url.to_owned(),
        incarnation: 1,
        role: Role::Single,
        wire_modes: WireModes::GRPC,
        models: vec!["model-a".to_owned()],
        dp_size: 1,
        health: HealthPolicy {
            probes: false,
            ..HealthPolicy::default()
        },
        ..WorkerFacts::default()
    };
    let id = bed
        .shared
        .objects
        .upsert(&bed.store, unlabelled_facts, Registrant::Control)
        .expect("register unlabelled")
        .id();
    let rev = bed.shared.objects.read_row(id).expect("row").revision;
    bed.shared.objects.connect_row(&bed.store, id, rev);
    register_ready_worker(&bed, "grpc://127.0.0.1:29122", "model-a", 80);

    let unlabelled_obj = bed
        .shared
        .objects
        .registry()
        .get_by_url(unlabelled_url)
        .expect("unlabelled object");
    let fixed_obj = bed
        .shared
        .objects
        .registry()
        .get_by_url("grpc://127.0.0.1:29122")
        .expect("fixed object");
    bed.leads(1);
    unlabelled_obj
        .reported_window()
        .expect("reported window")
        .record_for_term(
            &WorkerLoadResponse {
                dp_rank_count: 1,
                loads: vec![SchedulerLoadSnapshot {
                    max_running_requests: 120,
                    ..Default::default()
                }],
                ..Default::default()
            },
            1,
        );
    assert_eq!(pass(&bed), 0);
    assert_eq!(bed.shared.gateways.current_window(), 200);

    // Leadership loss + re-election ignores term-1 reports while keeping fixed labels intact.
    assert!(bed.elector.release().expect("release"));
    bed.step("", 1);
    bed.shared.objects.reset_overload(&bed.store, None);
    assert_eq!(fixed_obj.max_running_requests(), Some(80));

    // Re-election with no fresh term-2 scrape uses fixed label (80) + peer mean (80) = 160, not stale 200.
    bed.leads(2);
    let mut session = open_as(bed.addr, GATEWAY).await;
    session.send(reading(GATEWAY)).await;
    let welcome = session.frame().await;
    assert_eq!(
        (welcome.seq, welcome.term, welcome.serving_window),
        (1, 2, Some(160))
    );

    // A direct term jump without reset_overload also ignores term-2 load reports in term 3.
    unlabelled_obj
        .reported_window()
        .expect("reported window")
        .record_for_term(
            &WorkerLoadResponse {
                dp_rank_count: 1,
                loads: vec![SchedulerLoadSnapshot {
                    max_running_requests: 140,
                    ..Default::default()
                }],
                ..Default::default()
            },
            2,
        );
    assert_eq!(pass(&bed), 0);
    assert_eq!(bed.shared.gateways.current_window(), 220);
    assert!(bed.elector.release().expect("release 2"));
    bed.step("", 2);
    bed.leads(3);
    let mut s3 = open_as(bed.addr, "gateway-c").await;
    s3.send(reading("gateway-c")).await;
    assert_eq!(s3.frame().await.serving_window, Some(160));
    assert_eq!(fixed_obj.max_running_requests(), Some(80));
}

#[tokio::test]
async fn stale_older_term_refresh_cannot_overwrite_newer_leaders_serving_window() {
    let mut bed = bed_with(PATIENT, Some((BRIEF, PRESENT_MAX)), None).await;
    register_ready_worker(&bed, "grpc://127.0.0.1:29131", "model-a", 200);
    bed.leads(1);
    assert!(bed.elector.release().expect("release"));
    bed.step("", 1);
    // Advance elector directly to term 2 before any term-1 refresh runs.
    bed.leads(2);

    // A delayed term-1 refresh must be rejected because the fence already leads term 2.
    bed.shared.gateways.refresh_window_for_term(1);
    assert_eq!(bed.shared.gateways.current_window(), 0);

    // Term 2 Welcome now refreshes cleanly to 200.
    let mut s1 = open_as(bed.addr, GATEWAY).await;
    s1.send(reading(GATEWAY)).await;
    assert_eq!(s1.frame().await.serving_window, Some(200));

    // Step to term 3 with a multi-model fleet (window 0), then remove the second model and verify
    // a delayed term-2 refresh cannot overwrite term 3's committed window.
    assert!(bed.elector.release().expect("release 2"));
    bed.step("", 2);
    register_ready_worker(&bed, "grpc://127.0.0.1:29132", "model-b", 100);
    bed.leads(3);
    let mut s2 = open_as(bed.addr, "gateway-b").await;
    s2.send(reading("gateway-b")).await;
    assert_eq!(s2.frame().await.serving_window, Some(0));

    let b_row = bed
        .shared
        .objects
        .read_row_under("grpc://127.0.0.1:29132")
        .expect("model-b row");
    bed.shared
        .objects
        .remove(&bed.store, b_row.id, b_row.revision)
        .expect("remove model-b");
    assert!(!bed.shared.gateways.refresh_window(2, true));
    assert_eq!(bed.shared.gateways.current_window(), 0);
    assert!(bed.shared.gateways.refresh_window(3, true));
    assert_eq!(bed.shared.gateways.current_window(), 200);
}

#[tokio::test]
async fn direct_term_jump_before_first_refresh_clears_stale_load_derived_window() {
    use smg_worker::worker::{SchedulerLoadSnapshot, WorkerLoadResponse};

    use crate::{
        engine::view::{Role, WireModes},
        store::{HealthPolicy, Registrant, WorkerFacts},
    };

    let mut bed = bed_with(PATIENT, Some((BRIEF, PRESENT_MAX)), None).await;
    let unlabelled_url = "grpc://127.0.0.1:29141";
    let id = bed
        .shared
        .objects
        .upsert(
            &bed.store,
            WorkerFacts {
                key: unlabelled_url.to_owned(),
                engine: unlabelled_url.to_owned(),
                incarnation: 1,
                role: Role::Single,
                wire_modes: WireModes::GRPC,
                models: vec!["model-a".to_owned()],
                dp_size: 1,
                health: HealthPolicy {
                    probes: false,
                    ..HealthPolicy::default()
                },
                ..WorkerFacts::default()
            },
            Registrant::Control,
        )
        .expect("register unlabelled")
        .id();
    let rev = bed.shared.objects.read_row(id).expect("row").revision;
    bed.shared.objects.connect_row(&bed.store, id, rev);
    register_ready_worker(&bed, "grpc://127.0.0.1:29142", "model-a", 80);

    let unlabelled_obj = bed
        .shared
        .objects
        .registry()
        .get_by_url(unlabelled_url)
        .expect("unlabelled object");
    let fixed_obj = bed
        .shared
        .objects
        .registry()
        .get_by_url("grpc://127.0.0.1:29142")
        .expect("fixed object");

    bed.leads(1);
    unlabelled_obj
        .reported_window()
        .expect("reported window")
        .record_for_term(
            &WorkerLoadResponse {
                dp_rank_count: 1,
                loads: vec![SchedulerLoadSnapshot {
                    max_running_requests: 120,
                    ..Default::default()
                }],
                ..Default::default()
            },
            1,
        );
    assert!(bed.elector.release().expect("release term 1"));
    bed.step("", 1);
    bed.leads(2);

    let mut session = open_as(bed.addr, GATEWAY).await;
    session.send(reading(GATEWAY)).await;
    let welcome = session.frame().await;
    assert_eq!(
        (welcome.seq, welcome.term, welcome.serving_window),
        (1, 2, Some(160))
    );
    assert_eq!(fixed_obj.max_running_requests(), Some(80));
}

#[tokio::test]
async fn fresh_new_term_report_before_first_refresh_survives_reelection() {
    use smg_worker::worker::{SchedulerLoadSnapshot, WorkerLoadResponse};

    use crate::{
        engine::view::{Role, WireModes},
        store::{HealthPolicy, Registrant, WorkerFacts},
    };

    let mut bed = bed_with(PATIENT, Some((BRIEF, PRESENT_MAX)), None).await;
    let unlabelled_url = "grpc://127.0.0.1:29151";
    let id = bed
        .shared
        .objects
        .upsert(
            &bed.store,
            WorkerFacts {
                key: unlabelled_url.to_owned(),
                engine: unlabelled_url.to_owned(),
                incarnation: 1,
                role: Role::Single,
                wire_modes: WireModes::GRPC,
                models: vec!["model-a".to_owned()],
                dp_size: 1,
                health: HealthPolicy {
                    probes: false,
                    ..HealthPolicy::default()
                },
                ..WorkerFacts::default()
            },
            Registrant::Control,
        )
        .expect("register unlabelled")
        .id();
    let rev = bed.shared.objects.read_row(id).expect("row").revision;
    bed.shared.objects.connect_row(&bed.store, id, rev);
    register_ready_worker(&bed, "grpc://127.0.0.1:29152", "model-a", 80);

    let unlabelled_obj = bed
        .shared
        .objects
        .registry()
        .get_by_url(unlabelled_url)
        .expect("unlabelled object");

    bed.leads(1);
    unlabelled_obj
        .reported_window()
        .expect("reported window")
        .record_for_term(
            &WorkerLoadResponse {
                dp_rank_count: 1,
                loads: vec![SchedulerLoadSnapshot {
                    max_running_requests: 120,
                    ..Default::default()
                }],
                ..Default::default()
            },
            1,
        );
    assert_eq!(pass(&bed), 0);
    assert_eq!(bed.shared.gateways.current_window(), 200);

    assert!(bed.elector.release().expect("release"));
    bed.step("", 1);
    bed.shared.objects.reset_overload(&bed.store, None);
    bed.leads(2);

    unlabelled_obj
        .reported_window()
        .expect("reported window")
        .record_for_term(
            &WorkerLoadResponse {
                dp_rank_count: 1,
                loads: vec![SchedulerLoadSnapshot {
                    max_running_requests: 140,
                    ..Default::default()
                }],
                ..Default::default()
            },
            2,
        );

    let mut session = open_as(bed.addr, GATEWAY).await;
    session.send(reading(GATEWAY)).await;
    let welcome = session.frame().await;
    assert_eq!(
        (welcome.seq, welcome.term, welcome.serving_window),
        (1, 2, Some(220))
    );
    assert_eq!(unlabelled_obj.max_running_requests(), Some(140));
    assert_eq!(pass(&bed), 0);
    assert_eq!(bed.shared.gateways.current_window(), 220);
}

#[tokio::test]
async fn sweep_wakes_count_readers_on_raw_window_and_policy_generation_changes() {
    let mut bed = bed_with_catalog(
        PATIENT,
        Some((BRIEF, PRESENT_MAX)),
        None,
        crate::stages::StageRegistry::builtin().holding_requests(),
    )
    .await;
    let catalog = crate::stages::StageRegistry::builtin().holding_requests();
    register_ready_worker(&bed, "grpc://127.0.0.1:29161", "model-a", 200);
    bed.leads(1);
    assert_eq!(pass(&bed), 0);
    tokio::time::sleep(5 * BRIEF).await;

    let holding_yaml = |generation: u64| {
        format!(
            r#"
apiVersion: smg.policy/v1
generation: {generation}
profiles:
  p:
    filter: [healthy]
    pick: round-robin
admissions:
  batch:
    load_limits:
      single:
        - limit: 4
          metrics:
            - name: sent.requests
    scheduler:
      retry_after_s: {{ min: 1, max: 2 }}
      queues:
        - priority: -1
          size: 8
          timeout_ms: 30000
bindings:
  - match: {{ model: "*" }}
    profile: p
    admission: batch
"#
        )
    };
    let plain_yaml = |generation: u64| {
        format!(
            r#"
apiVersion: smg.policy/v1
generation: {generation}
profiles:
  p:
    filter: [healthy]
    pick: round-robin
bindings:
  - match: {{ model: "*" }}
    profile: p
"#
        )
    };

    applied(&bed, &holding_yaml(1));
    assert_eq!(pass(&bed), 0);

    let mut session = open_as(bed.addr, GATEWAY).await;
    session.send(reading(GATEWAY)).await;
    let welcome = session.frame().await;
    assert_eq!(welcome.serving_window, Some(0));
    let first_push = session.frame().await;
    assert_eq!(first_push.serving_window, Some(0));
    assert_eq!(pass(&bed), 0);

    applied(&bed, &plain_yaml(2));
    let second_push = session.frame().await;
    assert!(matches!(
        second_push.frame,
        Some(controller_frame::Frame::Spec(_))
    ));
    assert_eq!(second_push.serving_window, Some(200));

    let mut counts_rx = bed.shared.gateways.counts();
    let _ = counts_rx.borrow_and_update();
    register_ready_worker(&bed, "grpc://127.0.0.1:29162", "model-b", 100);
    assert_eq!(pass(&bed), 0);
    assert_eq!(
        counts_rx.has_changed().ok(),
        Some(true),
        "raw-window change 200 -> 0 must wake count readers even with effective 0 -> 0"
    );
    let _ = counts_rx.borrow_and_update();
    let cleared = session.frame().await;
    assert_eq!((cleared.serving_window, cleared.frame), (Some(0), None));

    let b_row = bed
        .shared
        .objects
        .read_row_under("grpc://127.0.0.1:29162")
        .expect("model-b row");
    bed.shared
        .objects
        .remove(&bed.store, b_row.id, b_row.revision)
        .expect("remove model-b");
    applied(&bed, &holding_yaml(3));
    let third_push = session.frame().await;
    assert_eq!(third_push.serving_window, Some(0));
    assert_eq!(pass(&bed), 0);

    applied(&bed, &plain_yaml(4));
    let fourth_push = session.frame().await;
    assert_eq!(fourth_push.serving_window, Some(200));

    let _ = counts_rx.borrow_and_update();
    let doc5: PolicySpec = serde_yaml::from_str(&holding_yaml(5)).expect("doc5");
    let app5 = AppliedSpec::validate_in(&doc5, &catalog, &[]).expect("valid");
    bed.store.apply(app5).expect("apply gen 5");
    assert_eq!(pass(&bed), 0);
    assert_eq!(
        counts_rx.has_changed().ok(),
        Some(true),
        "policy-generation change must wake count readers even with raw 200 and effective 0 -> 0"
    );
    let masked = session.frame().await;
    assert_eq!((masked.serving_window, masked.frame), (Some(0), None));
}

#[tokio::test]
async fn labeled_binding_masks_serving_window_to_zero() {
    let mut bed = bed_with_catalog(
        PATIENT,
        Some((BRIEF, PRESENT_MAX)),
        None,
        crate::stages::StageRegistry::builtin()
            .holding_labels()
            .sending_copies(),
    )
    .await;
    let catalog = crate::stages::StageRegistry::builtin()
        .holding_labels()
        .sending_copies();
    register_ready_worker(&bed, "grpc://127.0.0.1:29171", "model-a", 200);
    bed.leads(1);
    assert_eq!(pass(&bed), 0);
    assert_eq!(bed.shared.gateways.current_window(), 200);

    let labeled_yaml = r#"
apiVersion: smg.policy/v1
generation: 1
view:
  labels: [tier=live, tier=shadow]
profiles:
  p:
    filter: [healthy]
    pick: round-robin
bindings:
  - match: { model: "*" }
    profile: p
    labels: [tier=live]
    shadow:
      labels: [tier=shadow]
      percent: 10
"#;
    let doc: PolicySpec = serde_yaml::from_str(labeled_yaml).expect("labeled doc");
    let applied_spec = AppliedSpec::validate_in(&doc, &catalog, &[]).expect("valid");
    bed.store.apply(applied_spec).expect("apply labeled");
    assert_eq!(bed.shared.gateways.current_window(), 0);
}

#[tokio::test]
async fn elect_before_stamp_clears_reported_windows_without_sent_trees() {
    use smg_worker::{
        registry::WorkerRegistry,
        worker::{SchedulerLoadSnapshot, WorkerLoadResponse},
    };

    use crate::{
        engine::view::{Role, WireModes},
        store::{HealthPolicy, Registrant, WorkerFacts},
        worker_host::Objects,
    };

    let elector = Elector::alone(IDENTITY, PATIENT).expect("settings");
    let (standing, stood) = watch::channel(ElectionObservation::default());
    let mut journal = followed(journaled_at(&LeasePlace::Process, 0, 2));
    journal.3 = Arc::new(Objects::new(Arc::new(WorkerRegistry::new())));
    let store = Arc::clone(&journal.0);
    let shared = Arc::new(
        Shared::new(
            ID.to_owned(),
            ADDRESS.to_owned(),
            &elector,
            unserved(stood),
            journal,
            (
                Arc::new(crate::stages::StageRegistry::builtin()),
                &LeasePlace::Process,
            ),
            2,
        )
        .expect("deciders start"),
    );
    assert!(shared.objects.sent_trees().is_none());
    let url = "grpc://127.0.0.1:29181";
    let id = shared
        .objects
        .upsert(
            &store,
            WorkerFacts {
                key: url.to_owned(),
                engine: url.to_owned(),
                incarnation: 1,
                role: Role::Single,
                wire_modes: WireModes::GRPC,
                models: vec!["model-a".to_owned()],
                dp_size: 1,
                health: HealthPolicy {
                    probes: false,
                    ..HealthPolicy::default()
                },
                ..WorkerFacts::default()
            },
            Registrant::Control,
        )
        .expect("register")
        .id();
    let rev = shared.objects.read_row(id).expect("row").revision;
    shared.objects.connect_row(&store, id, rev);
    let obj = shared.objects.registry().get_by_url(url).expect("object");
    obj.record_running_window(&WorkerLoadResponse {
        dp_rank_count: 1,
        loads: vec![SchedulerLoadSnapshot {
            max_running_requests: 120,
            ..Default::default()
        }],
        ..Default::default()
    });
    assert_eq!(obj.max_running_requests(), Some(120));

    let running = shared.elect(elector, standing).expect("election runs");
    let term = timeout(Duration::from_secs(5), async {
        loop {
            if let Some(t) = shared.leading(Instant::now()) {
                return t;
            }
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
    })
    .await
    .expect("elector leads");
    shared.gateways.refresh_window_for_term(term);
    assert_eq!(shared.gateways.current_window(), 0);
    running.stop();
}
